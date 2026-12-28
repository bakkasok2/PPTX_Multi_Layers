"""Scene 3D 게슈탈트 Object Affinity Graph & 구멍 0% 매팅 모듈 (PPTX MagicLayer v7.0).

전문가 3·4 합의 명세 기반 독립 모듈:
1. `boundary_aware_fill_holes`: 화면 외곽 접촉 변만 1px 임시 True 벽으로 패딩해 경계 절단 개체도 내부 구멍 100% 채움.
2. `enforce_zero_hole_alpha` & `post_decontam_zero_hole_fix`: 4조건 True Void Test + FastSAM 내부 코어 보존 하한선 + Post-Decontam 구멍 0% 복원.
3. `is_valid_margin_prop`: 외곽 하드 컷 대체 선명도·전경 기반 정밀 게이트(상단 보케 가드 포함, 밝은 전구/램프 보존).
4. `filter_megablobs_and_collapse_parts`: Phase 0 Multi-Object Mega-Blob 기각 + 엄격한 내부 부품 흡수(색상 무관).
5. `build_gestalt_affinity_groups`: Signed Gestalt Graph(Hard Cuts E- & Typed Positive Edges E+) + 2-Phase 비추이적 결합.
6. `compute_voronoi_competitive_gate` & `pack_birefnet_rois`: Voronoi EDT 경쟁 게이트 + Spatial Cluster ROI 패킹(예산 캡).
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable

import cv2
import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)

__all__ = [
    "boundary_aware_fill_holes",
    "enforce_zero_hole_alpha",
    "post_decontam_zero_hole_fix",
    "trim_cast_shadow_and_refine_contour",
    "is_valid_margin_prop",
    "filter_megablobs_and_collapse_parts",
    "build_gestalt_affinity_groups",
    "compute_voronoi_competitive_gate",
    "pack_birefnet_rois",
]


# =============================================================================
# 내부 공통 유틸
# =============================================================================


def _to_bool_mask(mask: np.ndarray) -> np.ndarray:
    """임의 dtype(bool/uint8/float) 2D 마스크를 bool 배열로 정규화한다."""
    arr = np.asarray(mask)
    if arr.dtype == bool:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        return arr >= 0.5
    return arr > 0


def _to_unit_float(arr: np.ndarray) -> np.ndarray:
    """마스크/확률 맵을 [0.0, 1.0] float32로 정규화한다."""
    a = np.asarray(arr)
    if a.dtype == bool:
        return a.astype(np.float32)
    f = a.astype(np.float32)
    if f.size > 0 and float(f.max()) > 1.0 + 1e-3:
        f = f / 255.0
    return np.clip(f, 0.0, 1.0)


def _compute_bbox_from_mask(mask_bool: np.ndarray) -> tuple[int, int, int, int] | None:
    """bool 마스크의 포괄 bbox (x1, y1, x2, y2)를 반환한다."""
    ys, xs = np.where(mask_bool)
    if xs.size == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def _estimate_margin_bg_lab(lab_c: np.ndarray) -> np.ndarray:
    """좌·우 외곽 3% 스트립에서 책상/배경 Lab 중앙값을 추정한다."""
    h, w = lab_c.shape[:2]
    y0, y1 = int(h * 0.14), max(int(h * 0.14) + 1, int(h * 0.86))
    lx0, lx1 = int(w * 0.02), max(int(w * 0.02) + 1, int(w * 0.05))
    rx0, rx1 = int(w * 0.95), max(int(w * 0.95) + 1, int(w * 0.98))
    samples = np.concatenate(
        [
            lab_c[y0:y1, lx0:lx1].reshape(-1, 3),
            lab_c[y0:y1, rx0:rx1].reshape(-1, 3),
        ],
        axis=0,
    )
    if samples.size == 0:
        return np.array([128.0, 128.0, 128.0], dtype=np.float32)
    return np.median(samples, axis=0).astype(np.float32)


def _compute_inner_edge_density(
    mask_bool: np.ndarray,
    bbox: tuple[int, int, int, int],
    edges_map: np.ndarray,
) -> float:
    """마스크 외곽 경계 에지 간섭을 제외한 내부(2px 침식) 에지 밀도를 계산한다."""
    x1, y1, x2, y2 = bbox
    bh = y2 - y1 + 1
    bw = x2 - x1 + 1
    sub_m = mask_bool[y1 : y2 + 1, x1 : x2 + 1]
    area = int(sub_m.sum())
    if area <= 0:
        return 0.0

    em = np.asarray(edges_map)
    if em.shape[:2] == mask_bool.shape[:2]:
        sub_e = em[y1 : y2 + 1, x1 : x2 + 1]
    elif em.shape[:2] == (bh, bw):
        sub_e = em
    else:
        return float((em > 0).mean()) if em.size > 0 else 0.0

    eval_m = sub_m
    if bw >= 7 and bh >= 7:
        sub_u8 = sub_m.astype(np.uint8) * 255
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        er5 = cv2.erode(sub_u8, k5) > 127
        if int(er5.sum()) >= max(16, int(area * 0.15)):
            eval_m = er5
        else:
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            er3 = cv2.erode(sub_u8, k3) > 127
            if int(er3.sum()) >= max(12, int(area * 0.15)):
                eval_m = er3
    return float((sub_e[eval_m] > 0).mean())


def _lab_chroma_hue(lab_vec: np.ndarray) -> tuple[float, float, float]:
    """OpenCV Lab 벡터 (L, a, b)에서 (L, C_ab, hue_deg)를 반환한다."""
    l_val = float(lab_vec[0])
    a_val = float(lab_vec[1]) - 128.0
    b_val = float(lab_vec[2]) - 128.0
    chroma = math.hypot(a_val, b_val)
    hue = math.degrees(math.atan2(b_val, a_val)) % 360.0
    return l_val, chroma, hue


def _hue_diff_deg(h1: float, h2: float) -> float:
    """두 색상각(deg) 사이의 최소 원형 각도 차 [0, 180]을 반환한다."""
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def _compute_shape_metrics(mask_bool: np.ndarray, bbox: tuple[int, int, int, int]) -> dict[str, float]:
    """단일 마스크의 면적·둘레·solidity·circularity·충실도 및 회전 불변 OBB 기하 지표를 계산한다."""
    x1, y1, x2, y2 = bbox
    sub = mask_bool[y1 : y2 + 1, x1 : x2 + 1]
    bw = x2 - x1 + 1
    bh = y2 - y1 + 1
    area = float(sub.sum())
    if area <= 0.0:
        return {
            "area": 0.0,
            "perim": 1.0,
            "solidity": 0.0,
            "circularity": 0.0,
            "hull_circularity": 0.0,
            "enc_fill": 0.0,
            "extent": 0.0,
            "obb_min": 0.0,
            "obb_max": 0.0,
            "obb_extent": 0.0,
            "obb_aspect": 1.0,
            "obb_angle": 0.0,
            "eq_r": 0.0,
            "cx": float(x1),
            "cy": float(y1),
        }

    ys, xs = np.where(sub)
    cx = float(x1) + float(xs.mean())
    cy = float(y1) + float(ys.mean())
    eq_r = math.sqrt(area / math.pi)
    extent = area / float(max(1, bw * bh))

    sub_u8 = sub.astype(np.uint8) * 255
    contours, _ = cv2.findContours(sub_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        perim = float(2 * (bw + bh))
        obb_min_fb = float(min(bw, bh))
        obb_max_fb = float(max(bw, bh))
        return {
            "area": area,
            "perim": max(1.0, perim),
            "solidity": extent,
            "circularity": 0.0,
            "hull_circularity": 0.0,
            "enc_fill": 0.0,
            "extent": extent,
            "obb_min": obb_min_fb,
            "obb_max": obb_max_fb,
            "obb_extent": extent,
            "obb_aspect": float(obb_max_fb / max(1.0, obb_min_fb)),
            "obb_angle": 0.0,
            "eq_r": eq_r,
            "cx": cx,
            "cy": cy,
        }

    all_pts = np.vstack(contours)
    perim = float(sum(cv2.arcLength(c, True) for c in contours))
    hull = cv2.convexHull(all_pts)
    hull_area = float(cv2.contourArea(hull))
    hull_perim = float(cv2.arcLength(hull, True))
    (_, _), enc_r = cv2.minEnclosingCircle(all_pts)

    # 회전 불변 OBB 기하 지표 (회전된 카드·마름모 및 45° 대각선 지지대/연결봉 대응)
    (_, _), (rw_obb, rh_obb), obb_angle = cv2.minAreaRect(all_pts)
    obb_min = float(min(rw_obb, rh_obb))
    obb_max = float(max(rw_obb, rh_obb))
    obb_extent = float(np.clip(area / max(1.0, obb_min * obb_max), 0.0, 1.0))
    obb_aspect = float(obb_max / max(1.0, obb_min))

    solidity = float(np.clip(area / max(hull_area, area, 1.0), 0.0, 1.0))
    circularity = float(np.clip(4.0 * math.pi * area / max(perim * perim, 1.0), 0.0, 1.0))
    hull_circularity = float(np.clip(4.0 * math.pi * hull_area / max(hull_perim * hull_perim, 1.0), 0.0, 1.0))
    enc_fill = float(np.clip(area / max(math.pi * enc_r * enc_r, 1.0), 0.0, 1.0))

    return {
        "area": area,
        "perim": max(1.0, perim),
        "solidity": solidity,
        "circularity": circularity,
        "hull_circularity": hull_circularity,
        "enc_fill": enc_fill,
        "extent": extent,
        "obb_min": obb_min,
        "obb_max": obb_max,
        "obb_extent": obb_extent,
        "obb_aspect": obb_aspect,
        "obb_angle": float(obb_angle),
        "eq_r": eq_r,
        "cx": cx,
        "cy": cy,
    }


def _evaluate_e6_pair(
    mask_a: np.ndarray,
    bbox_a: tuple[int, int, int, int],
    lab_a: np.ndarray,
    sol_a: float,
    is_bg_a: bool,
    mask_b: np.ndarray,
    bbox_b: tuple[int, int, int, int],
    lab_b: np.ndarray,
    sol_b: float,
    is_bg_b: bool,
    ci: dict[str, Any],
    lab_c: np.ndarray,
    bg_lab: np.ndarray,
    h: int,
    w: int,
) -> tuple[bool, float, str]:
    """E6: 3D Face-Bevel Extrusion Binding (조건 A) & 금속/기계 3D 구조체 연속성 결합 (조건 B) 판별.

    Returns:
        `(is_e6, weight, mode)` — mode는 `"E6A"`, `"E6B"`, 또는 `""`.
    """
    if is_bg_a or is_bg_b:
        return False, 0.0, ""
    if not ci["touch"] or ci["d_min"] > 2.0 or ci["contact_ratio"] < 0.18:
        return False, 0.0, ""

    l_a, c_a, h_a = _lab_chroma_hue(lab_a)
    l_b, c_b, h_b = _lab_chroma_hue(lab_b)
    dl = abs(l_a - l_b)
    dc = abs(c_a - c_b)
    dh = _hue_diff_deg(h_a, h_b)
    min_c = min(c_a, c_b)

    # 국소 union bbox에서 합집합 견고도(solidity_U) 및 배경 누수 비율(bg_leak_ratio) 계산
    ux1 = max(0, min(bbox_a[0], bbox_b[0]))
    uy1 = max(0, min(bbox_a[1], bbox_b[1]))
    ux2 = min(w - 1, max(bbox_a[2], bbox_b[2]))
    uy2 = min(h - 1, max(bbox_a[3], bbox_b[3]))

    sub_u = mask_a[uy1 : uy2 + 1, ux1 : ux2 + 1] | mask_b[uy1 : uy2 + 1, ux1 : ux2 + 1]
    area_u = float(sub_u.sum())
    if area_u <= 0.0:
        return False, 0.0, ""

    # 조건 A: 3D 면-베벨 압출 결합 (g_p75 상한 제한 없음!)
    color_keep_a = (dh <= 24.0 and dc <= 24.0) or (min_c <= 15.0 and dc <= 11.0 and dl <= 68.0)
    if ci["contact_ratio"] >= 0.25 and 8.0 <= dl <= 72.0 and color_keep_a:
        contours_u, _ = cv2.findContours(
            sub_u.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if contours_u:
            hull_u = cv2.convexHull(np.vstack(contours_u))
            hull_area_u = float(cv2.contourArea(hull_u))
            solidity_u = float(np.clip(area_u / max(hull_area_u, area_u, 1.0), 0.0, 1.0))
            if solidity_u >= 0.72 and solidity_u >= min(sol_a, sol_b) - 0.06:
                w_e6a = 1.90 + ci["contact_ratio"] + 0.25 * solidity_u
                return True, w_e6a, "E6A"

    # 조건 B: 금속/기계 3D 구조체 연속성 결합 (기어 / 오러리 / 파이프)
    color_keep_b = (dh <= 28.0 and dc <= 28.0) or (min_c <= 16.0 and dc <= 14.0)
    if color_keep_b:
        sub_lab = lab_c[uy1 : uy2 + 1, ux1 : ux2 + 1]
        de_bg_u = np.linalg.norm(sub_lab - bg_lab[None, None, :], axis=2)
        bg_leak_ratio = float((sub_u & (de_bg_u < 13.0)).sum()) / max(area_u, 1.0)
        if bg_leak_ratio < 0.12:
            w_e6b = 1.80 + ci["contact_ratio"] - 0.5 * bg_leak_ratio
            return True, w_e6b, "E6B"

    return False, 0.0, ""


def _sample_line_coords(
    cx1: float,
    cy1: float,
    cx2: float,
    cy2: float,
    h: int,
    w: int,
    step_px: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """두 중심점을 잇는 직선 선분의 정수 픽셀 좌표 (ly, lx)를 샘플링한다."""
    dist = math.hypot(cx2 - cx1, cy2 - cy1)
    steps = max(8, int(math.ceil(dist / max(step_px, 0.5))) + 1)
    lx = np.clip(np.round(np.linspace(cx1, cx2, steps)).astype(np.int32), 0, w - 1)
    ly = np.clip(np.round(np.linspace(cy1, cy2, steps)).astype(np.int32), 0, h - 1)
    return ly, lx


def _pair_contact_and_interface(
    mask_a: np.ndarray,
    bbox_a: tuple[int, int, int, int],
    perim_a: float,
    mask_b: np.ndarray,
    bbox_b: tuple[int, int, int, int],
    perim_b: float,
    grad_mag: np.ndarray,
    lab_c: np.ndarray,
    h: int,
    w: int,
) -> dict[str, Any]:
    """두 마스크의 국소 union bbox 내에서 접촉 여부, contact_ratio, 경계 그래디언트 및 명도를 계산한다."""
    ax1, ay1, ax2, ay2 = bbox_a
    bx1, by1, bx2, by2 = bbox_b

    # bbox 간 최소 거리가 5px 이상이면 즉시 비접촉 반환 (고속 단축 평가)
    dx_gap = max(0, max(ax1 - bx2, bx1 - ax2))
    dy_gap = max(0, max(ay1 - by2, by1 - ay2))
    if dx_gap > 5 or dy_gap > 5:
        return {
            "touch": False,
            "d_min": float(math.hypot(dx_gap, dy_gap)),
            "contact_px": 0,
            "contact_ratio": 0.0,
            "contact_ratio_a": 0.0,
            "contact_ratio_b": 0.0,
            "g_p75": 0.0,
            "l_med_iface": None,
            "inter_px": 0,
        }

    pad = 4
    ux1 = max(0, min(ax1, bx1) - pad)
    uy1 = max(0, min(ay1, by1) - pad)
    ux2 = min(w - 1, max(ax2, bx2) + pad)
    uy2 = min(h - 1, max(ay2, by2) + pad)

    sa = mask_a[uy1 : uy2 + 1, ux1 : ux2 + 1]
    sb = mask_b[uy1 : uy2 + 1, ux1 : ux2 + 1]
    inter_px = int((sa & sb).sum())

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    sa_u8 = sa.astype(np.uint8) * 255
    sb_u8 = sb.astype(np.uint8) * 255
    dil5_a = cv2.dilate(sa_u8, k5) > 127
    dil5_b = cv2.dilate(sb_u8, k5) > 127

    iface = dil5_a & dil5_b
    touch = bool(iface.any())

    if not touch:
        # 정확한 d_min 계산 (4~7px 근접 영역)
        edt_a = ndimage.distance_transform_edt(~sa)
        d_min = float(edt_a[sb].min()) if sb.any() else 999.0
        return {
            "touch": False,
            "d_min": d_min,
            "contact_px": 0,
            "contact_ratio": 0.0,
            "contact_ratio_a": 0.0,
            "contact_ratio_b": 0.0,
            "g_p75": 0.0,
            "l_med_iface": None,
            "inter_px": inter_px,
        }

    # d_min 추정 (실제 픽셀 간 최소 거리)
    if inter_px > 0:
        d_min = 0.0
    else:
        dil3_a = cv2.dilate(sa_u8, k3) > 127
        if (dil3_a & sb).any():
            d_min = 1.0
        elif (dil5_a & sb).any() or (dil5_b & sa).any():
            d_min = 2.0
        else:
            d_min = 3.0

    # 경계 기반 접촉 길이 산출 (스케일 불변 contact_ratio)
    er3_a = cv2.erode(sa_u8, k3) > 127
    er3_b = cv2.erode(sb_u8, k3) > 127
    bnd_a = sa & (~er3_a)
    bnd_b = sb & (~er3_b)

    c_on_a = int((bnd_a & dil5_b).sum())
    c_on_b = int((bnd_b & dil5_a).sum())
    contact_px = min(c_on_a, c_on_b) if (c_on_a > 0 and c_on_b > 0) else max(c_on_a, c_on_b)

    min_perim = max(1.0, min(perim_a, perim_b))
    contact_ratio = float(contact_px) / min_perim
    contact_ratio_a = float(c_on_a) / max(1.0, perim_a)
    contact_ratio_b = float(c_on_b) / max(1.0, perim_b)

    sub_g = grad_mag[uy1 : uy2 + 1, ux1 : ux2 + 1]
    sub_l = lab_c[uy1 : uy2 + 1, ux1 : ux2 + 1, 0]

    # 인터페이스 픽셀(겹침 제외, 비어있으면 전체 iface 사용)에서 경계 강도 및 암부 그림자 측정
    iface_edge = iface & (~(sa & sb))
    if not iface_edge.any():
        iface_edge = iface
    g_p75 = float(np.percentile(sub_g[iface_edge], 75)) if iface_edge.any() else 0.0
    l_med_iface = float(np.median(sub_l[iface_edge])) if iface_edge.any() else None

    return {
        "touch": True,
        "d_min": d_min,
        "contact_px": contact_px,
        "contact_ratio": contact_ratio,
        "contact_ratio_a": contact_ratio_a,
        "contact_ratio_b": contact_ratio_b,
        "g_p75": g_p75,
        "l_med_iface": l_med_iface,
        "inter_px": inter_px,
    }


def _border_aware_erode(
    mask_bool: np.ndarray,
    radius: int,
    border_touch: tuple[bool, bool, bool, bool],
) -> np.ndarray:
    """화면 외곽에 닿은 변은 True 패딩 후 침식하여 경계 접촉 소품이 안쪽으로 오그라들지 않도록 보존한다."""
    r = max(1, int(radius))
    k = 2 * r + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    tl, tr, tt, tb = (bool(border_touch[0]), bool(border_touch[1]), bool(border_touch[2]), bool(border_touch[3]))
    pt = r if tt else 0
    pb = r if tb else 0
    pl = r if tl else 0
    pr = r if tr else 0
    if pt == 0 and pb == 0 and pl == 0 and pr == 0:
        return cv2.erode(mask_bool.astype(np.uint8) * 255, kernel) > 127
    padded = np.pad(mask_bool, ((pt, pb), (pl, pr)), mode="constant", constant_values=True)
    eroded = cv2.erode(padded.astype(np.uint8) * 255, kernel) > 127
    h, w = mask_bool.shape
    return eroded[pt : pt + h, pl : pl + w]


# =============================================================================
# 1. 경계 인식 구멍 채움 (Boundary-Aware Fill Holes)
# =============================================================================


def boundary_aware_fill_holes(
    mask_bool: np.ndarray,
    border_touch: tuple[bool, bool, bool, bool],
) -> np.ndarray:
    """화면 가장자리에 걸친 개체도 내부 구멍을 100% 채우는 경계 인식 fill-holes.

    Args:
        mask_bool: 2D 마스크(bool 또는 0/1/255).
        border_touch: `(touch_l, touch_r, touch_t, touch_b)` 4-튜플.
            True인 변에만 1px 임시 True 벽을 패딩해 `binary_fill_holes` 수행 후 벽을 제거한다.

    Returns:
        내부 구멍이 채워진 2D bool 마스크.
    """
    m = _to_bool_mask(mask_bool)
    if m.size == 0 or not m.any():
        return m.copy()

    touch_l, touch_r, touch_t, touch_b = (
        bool(border_touch[0]),
        bool(border_touch[1]),
        bool(border_touch[2]),
        bool(border_touch[3]),
    )

    # 4변이 모두 True인 극단적 경우: 전체 사각형이 막혀 ROI 전체가 True로 도배되는 것을 방지하기 위해
    # 각 단일 변 패딩 채움의 합집합을 사용한다.
    if touch_l and touch_r and touch_t and touch_b:
        out = ndimage.binary_fill_holes(m)
        for single in (
            (True, False, False, False),
            (False, True, False, False),
            (False, False, True, False),
            (False, False, False, True),
        ):
            out |= boundary_aware_fill_holes(m, single)
        return out

    pad_t = 1 if touch_t else 0
    pad_b = 1 if touch_b else 0
    pad_l = 1 if touch_l else 0
    pad_r = 1 if touch_r else 0

    if pad_t == 0 and pad_b == 0 and pad_l == 0 and pad_r == 0:
        return ndimage.binary_fill_holes(m)

    padded = np.pad(m, ((pad_t, pad_b), (pad_l, pad_r)), mode="constant", constant_values=True)
    filled_pad = ndimage.binary_fill_holes(padded)
    h, w = m.shape
    return filled_pad[pad_t : pad_t + h, pad_l : pad_l + w].copy()


# =============================================================================
# 2. 구멍 0% 매팅 (4조건 True Void Test + FastSAM Core Floor + Post-Decontam Fix)
# =============================================================================


def post_decontam_zero_hole_fix(
    rgba: np.ndarray,
    roi_rgb: np.ndarray,
    true_void_mask: np.ndarray,
    border_touch: tuple[bool, bool, bool, bool],
    alpha_thr: int = 40,
) -> np.ndarray:
    """Post-Decontamination 직후 남은 거짓 폐구멍(& ~true_void_mask)을 alpha=255, rgb=roi_rgb로 강제 복원한다."""
    out = rgba.copy()
    if out.size == 0:
        return out

    v_true = _to_bool_mask(true_void_mask)
    fg_bin = out[:, :, 3] >= int(alpha_thr)
    if not fg_bin.any():
        return out

    fg_filled = boundary_aware_fill_holes(fg_bin, border_touch)
    false_holes = fg_filled & (~fg_bin) & (~v_true)
    if false_holes.any():
        out[false_holes, :3] = roi_rgb[false_holes]
        out[false_holes, 3] = 255
    return out


def enforce_zero_hole_alpha(
    roi_rgb: np.ndarray,
    b_a: np.ndarray | None,
    roi_inst: np.ndarray,
    roi_gate: np.ndarray,
    isnet_roi: np.ndarray | None,
    border_touch: tuple[bool, bool, bool, bool],
    decontam_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    *,
    bg_lab: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """기존 `is_open_frame_3d` 오판을 완전 폐기하고 4조건 True Void Test 기반 구멍 0% 알파를 생성한다.

    Args:
        roi_rgb: (rh, rw, 3) uint8 RGB ROI.
        b_a: (rh, rw) float32 BiRefNet 알파 [0, 1] 또는 None.
        roi_inst: (rh, rw) FastSAM 인스턴스 마스크 (bool 또는 [0, 1] float).
        roi_gate: (rh, rw) 허용 게이트 마스크 (bool).
        isnet_roi: (rh, rw) float32 IS-Net 전경 확률 [0, 1] 또는 None.
        border_touch: `(touch_l, touch_r, touch_t, touch_b)` 경계 접촉 튜플.
        decontam_fn: 선택적 Post-Decontamination 콜백 `(roi_rgb, alpha_f32) -> rgba_u8`.
        bg_lab: 선택적 배경 대표 Lab 색 `(3,)` (미제공 시 ROI 외곽 확정 배경 링에서 자동 추정).

    Returns:
        `(alpha_use_f32, true_void_mask_bool)`.
    """
    rh, rw = roi_rgb.shape[:2]
    gate_b = _to_bool_mask(roi_gate)
    gate_f = gate_b.astype(np.float32)
    inst_b = _to_bool_mask(roi_inst)
    inst_f = _to_unit_float(roi_inst)
    isnet_f = _to_unit_float(isnet_roi) if isnet_roi is not None else None

    v_true = np.zeros((rh, rw), dtype=bool)
    m_inst_solid = boundary_aware_fill_holes(inst_b, border_touch)

    # BiRefNet 결과가 없으면 FastSAM solid 마스크로 안전 폴백
    if b_a is None:
        m_fb = m_inst_solid & gate_b
        alpha_fb = cv2.GaussianBlur(m_fb.astype(np.float32), (3, 3), 0.5) * gate_f
        return np.clip(alpha_fb, 0.0, 1.0).astype(np.float32), v_true

    b_a_f = _to_unit_float(b_a)
    a_bi = b_a_f * gate_f
    m_bi = (a_bi >= 0.42) & gate_b

    inst_solid_cnt = int(m_inst_solid.sum())
    survival = (
        float(((b_a_f >= 0.35) & m_inst_solid).sum()) / float(max(1, inst_solid_cnt))
        if inst_solid_cnt > 0
        else 1.0
    )

    m_bi_filled = boundary_aware_fill_holes(m_bi, border_touch)
    h_all = m_bi_filled & (~m_bi)

    # -------------------------------------------------------------------------
    # 4조건 True Void Test (4개 모두 AND 충족 시에만 진짜 관통구로 인정)
    # -------------------------------------------------------------------------
    if h_all.any():
        area_filled = float(m_bi_filled.sum())
        area_bi = float(m_bi.sum())
        global_solidity = area_bi / max(area_filled, 1.0)

        # 조건 4의 전체 충실도(< 0.72)가 충족될 때만 정밀 4조건 검사 진행 (불충족이면 즉시 100% 채움)
        if global_solidity < 0.72 and area_filled >= 450.0:
            lab_roi = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

            # 외곽 확정 배경 링: (dilate(25) \ dilate(7)) & (b_a < 0.08)
            m_filled_u8 = m_bi_filled.astype(np.uint8) * 255
            k_d25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
            k_d7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            dil25 = cv2.dilate(m_filled_u8, k_d25) > 127
            dil7 = cv2.dilate(m_filled_u8, k_d7) > 127
            bg_ring = dil25 & (~dil7) & (b_a_f < 0.08)
            if int(bg_ring.sum()) < 20:
                bg_ring = (~dil7) & (b_a_f < 0.08)

            has_bg_ref = int(bg_ring.sum()) >= 15
            if has_bg_ref:
                bg_labs = lab_roi[bg_ring]
                mu_bg = np.median(bg_labs, axis=0)
                std_bg = float(np.linalg.norm(np.std(bg_labs, axis=0)))
                std_l_bg = float(np.std(bg_labs[:, 0]))
                lab_thr = max(10.0, 1.8 * std_bg)
                std_l_thr = max(11.0, 1.6 * std_l_bg)

                k_r15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
                num_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(
                    h_all.astype(np.uint8), connectivity=8
                )
                for cid in range(1, num_h):
                    area_h = int(st_h[cid, cv2.CC_STAT_AREA])
                    # 조건 1: |h_k| >= 450 AND |h_k| / |M_bi_filled| >= 0.025
                    if area_h < 450 or (float(area_h) / area_filled) < 0.025:
                        continue

                    h_k = lbl_h == cid

                    # 조건 3: FastSAM / IS-Net / BiRefNet 3중 저신뢰도 확인
                    if float(inst_f[h_k].mean()) >= 0.30:
                        continue
                    if isnet_f is not None and float(isnet_f[h_k].mean()) >= 0.18:
                        continue
                    if float(b_a_f[h_k].mean()) >= 0.12:
                        continue

                    # 조건 2: 외곽 확정 배경 링 Lab 분포 일치성
                    h_labs = lab_roi[h_k]
                    mu_h = np.median(h_labs, axis=0)
                    dist_bg = float(np.linalg.norm(mu_h - mu_bg))
                    std_l_h = float(np.std(h_labs[:, 0]))
                    if dist_bg > lab_thr or std_l_h > std_l_thr:
                        continue

                    # 조건 4: 구멍 팽창 15px 링 내 전경비율 <= 0.78
                    h_dil15 = cv2.dilate(h_k.astype(np.uint8) * 255, k_r15) > 127
                    h_ring15 = h_dil15 & (~h_k)
                    ring_cnt = int(h_ring15.sum())
                    if ring_cnt <= 0:
                        continue
                    ring_fg_ratio = float((m_bi & h_ring15).sum()) / float(ring_cnt)
                    if ring_fg_ratio > 0.78:
                        continue

                    # 4조건 모두 충족 -> 진짜 관통구로 확정!
                    v_true |= h_k

    # -------------------------------------------------------------------------
    # shadow_or_bg 가드 계산 (개체 외부 투영 그림자/배경 삼각형 강제 복원 차단; 내부 닫힌 구멍은 유지)
    # -------------------------------------------------------------------------
    shadow_or_bg = np.zeros((rh, rw), dtype=bool)
    if roi_rgb.ndim == 3 and roi_rgb.shape[2] >= 3:
        lab_roi_guard = cv2.cvtColor(roi_rgb[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        bg_lab_use: np.ndarray | None = None
        if bg_lab is not None:
            bg_lab_use = np.asarray(bg_lab, dtype=np.float32).reshape(3)
        else:
            m_ref_u8 = (m_bi_filled if m_bi_filled.any() else m_inst_solid).astype(np.uint8) * 255
            k_g25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
            k_g7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            # [v6.8.0] 배경 링 샘플링 정화: 항상 (~m_inst_solid)를 AND 강제해 b_a≈0 동색 객체 자체 픽셀 오염 차단
            bg_ring_g = (
                (cv2.dilate(m_ref_u8, k_g25) > 127)
                & (~(cv2.dilate(m_ref_u8, k_g7) > 127))
                & (~m_inst_solid)
                & (b_a_f < 0.08)
            )
            if int(bg_ring_g.sum()) < 15:
                bg_ring_g = (~m_inst_solid) & (b_a_f < 0.08)
            if int(bg_ring_g.sum()) >= 15:
                bg_lab_use = np.median(lab_roi_guard[bg_ring_g], axis=0).astype(np.float32)

        if bg_lab_use is not None:
            gray_roi_g = cv2.cvtColor(roi_rgb[:, :, :3], cv2.COLOR_RGB2GRAY)
            gx_g = cv2.Sobel(gray_roi_g, cv2.CV_32F, 1, 0, ksize=3)
            gy_g = cv2.Sobel(gray_roi_g, cv2.CV_32F, 0, 1, ksize=3)
            edge_mag_g = np.hypot(gx_g, gy_g)

            de_bg_g = np.linalg.norm(lab_roi_guard - bg_lab_use[None, None, :], axis=2)
            c_ab_g = np.hypot(lab_roi_guard[:, :, 1] - 128.0, lab_roi_guard[:, :, 2] - 128.0)
            l_g = lab_roi_guard[:, :, 0]
            bg_l_val = float(bg_lab_use[0])

            # [v6.8.0] shadow_or_bg 적용을 외곽 8px 경계 띠에만 엄격 한정(FastSAM 내부 코어 파먹힘 원천 차단!)
            outer_8 = m_inst_solid & (~_border_aware_erode(m_inst_solid, 8, border_touch))
            raw_shadow_bg = (
                ((de_bg_g < 12.0) & (edge_mag_g < 12.0))
                | ((l_g < (bg_l_val - 8.0)) & (c_ab_g < 14.0) & (edge_mag_g < 16.0))
            ) & outer_8
            # 외곽 경계(~m_inst_solid)에 직접 연결된 성분만 허용
            if raw_shadow_bg.any():
                ext_adj = (cv2.dilate((~m_inst_solid).astype(np.uint8) * 255, np.ones((3, 3), np.uint8)) > 127) & raw_shadow_bg
                if ext_adj.any():
                    n_sh, lbl_sh = cv2.connectedComponents(raw_shadow_bg.astype(np.uint8), connectivity=8)
                    touch_ids = set(np.unique(lbl_sh[ext_adj]).tolist()) - {0}
                    if touch_ids:
                        shadow_or_bg = np.isin(lbl_sh, list(touch_ids))

    # -------------------------------------------------------------------------
    # BiRefNet 파먹힘(survival < 0.62) 0% 복원 vs 정상 FastSAM 내부 코어 보존 하한선
    # -------------------------------------------------------------------------
    if inst_solid_cnt > 0 and survival < 0.62:
        # BiRefNet이 흰 머그컵·하늘·원목 원판 등의 38% 이상을 파먹은 경우:
        # 외부 투영 그림자/배경 삼각형(shadow_or_bg)은 외곽 8px에서만 제외하되,
        # 과침식 롤백 가드(< 88% 보존)로 동색 소품 본체(예: s03 원목 램프 받침대) 파먹힘을 0% 차단!
        m_inst_no_shadow = boundary_aware_fill_holes(m_inst_solid & (~shadow_or_bg), border_touch)
        if int(m_inst_no_shadow.sum()) < int(round(inst_solid_cnt * 0.88)):
            m_inst_no_shadow = m_inst_solid
        m_inst_keep = (m_inst_no_shadow | (h_all & (~v_true))) & (~v_true) & gate_b
        a_inst_floor = cv2.GaussianBlur(m_inst_keep.astype(np.float32), (5, 5), 0.0)
        if v_true.any():
            a_inst_floor[v_true] = 0.0
        alpha_use = np.clip(np.maximum(a_bi, a_inst_floor) * gate_f, 0.0, 1.0).astype(np.float32)
    else:
        # 정상 경우(survival >= 0.62): r_core = clip(int(0.03 * min(bw, bh)), 2, 4) (min < 24 -> 1)
        m_core = np.zeros((rh, rw), dtype=bool)
        if m_inst_solid.any():
            ys_i, xs_i = np.where(m_inst_solid)
            bw = int(xs_i.max()) - int(xs_i.min()) + 1
            bh = int(ys_i.max()) - int(ys_i.min()) + 1
            min_dim = min(bw, bh)
            r_core = 1 if min_dim < 24 else int(np.clip(int(0.03 * min_dim), 2, 4))
            m_core = _border_aware_erode(m_inst_solid, r_core, border_touch) & (~v_true) & (~shadow_or_bg)

        m_fill = ((h_all & (~v_true)) | m_core) & gate_b
        a_floor = cv2.GaussianBlur(m_fill.astype(np.float32), (3, 3), 0.0)
        if v_true.any():
            a_floor[v_true] = 0.0
        alpha_use = np.clip(np.maximum(a_bi, a_floor) * gate_f, 0.0, 1.0).astype(np.float32)

    # decontam_fn이 제공되면 Decontamination 후 남을 수 있는 거짓 폐구멍까지 사전 검증·복원
    if decontam_fn is not None:
        try:
            rgba_pre = decontam_fn(roi_rgb, alpha_use)
            rgba_fixed = post_decontam_zero_hole_fix(rgba_pre, roi_rgb, v_true, border_touch)
            fixed_a = rgba_fixed[:, :, 3].astype(np.float32) / 255.0
            # 거짓 구멍 복원 픽셀(alpha=255)을 alpha_use에 반영
            alpha_use = np.clip(np.maximum(alpha_use, fixed_a) * gate_f, 0.0, 1.0).astype(np.float32)
        except Exception as exc:
            logger.warning("enforce_zero_hole_alpha 내 decontam_fn 검증 실패(무시): %s", exc)

    return alpha_use, v_true


def trim_cast_shadow_and_refine_contour(
    roi_rgb: np.ndarray,
    alpha_f: np.ndarray,
    *,
    bg_lab: np.ndarray | None = None,
) -> np.ndarray:
    """개체 최외곽 6~10px 밴드에서 반투명/짙은 바닥 투영 그림자만 선택적으로 0으로 제거한다.

    - 대상: 최외곽 8px 밴드 내 `alpha < 0.85`이면서 저채도(`C_ab < 15`), 배경보다 어둡고(`L < bg_L - 6`),
      개체 본체 색과 `ΔE > 24`, 경계 그래디언트가 낮은(`edge_mag < 22`) 투영 그림자 픽셀.
    - 보호: 얇은 3D 테두리·베벨·나뭇가지(강한 에지 또는 본체 코어와 떨어진 얇은 구조체)는 절대 침식 금지.
    - 불변식: 트리밍 후 원래 전경 내부에 새로 생긴 닫힌 구멍은 100% 복원하여 내부 구멍 0% 유지.
    """
    a = _to_unit_float(alpha_f)
    if a.size == 0 or roi_rgb.ndim < 3 or roi_rgb.shape[2] < 3:
        return a.copy()

    rh, rw = a.shape[:2]
    fg_orig = a >= 0.35
    if not fg_orig.any():
        return a.copy()

    rgb3 = roi_rgb[:, :, :3]
    lab_roi = cv2.cvtColor(rgb3, cv2.COLOR_RGB2LAB).astype(np.float32)

    # 배경 대표 Lab 추정
    bg_lab_use: np.ndarray | None = None
    if bg_lab is not None:
        bg_lab_use = np.asarray(bg_lab, dtype=np.float32).reshape(3)
    else:
        bg_sel = a < 0.05
        if int(bg_sel.sum()) < 15:
            bg_sel = a < 0.15
        if int(bg_sel.sum()) >= 15:
            bg_lab_use = np.median(lab_roi[bg_sel], axis=0).astype(np.float32)
        else:
            border_m = np.zeros((rh, rw), dtype=bool)
            border_m[:2, :] = True
            border_m[-2:, :] = True
            border_m[:, :2] = True
            border_m[:, -2:] = True
            if border_m.any():
                bg_lab_use = np.median(lab_roi[border_m], axis=0).astype(np.float32)

    if bg_lab_use is None:
        return a.copy()

    # 개체 본체 코어(불투명 영역) 추출 및 대표 Lab 계산
    core_mask = a >= 0.85
    if int(core_mask.sum()) < 25:
        core_mask = a >= 0.70
    if int(core_mask.sum()) < 15:
        # 얇은 구조체/반투명 개체만 있는 경우 침식 위험 방지를 위해 원형 보존
        return a.copy()

    fg_lab_med = np.median(lab_roi[core_mask], axis=0).astype(np.float32)

    # 최외곽 8px 밴드 정의:
    # 1) 전체 알파 외곽 8px 이내 (~erode(a > 0.05, r=8))
    # 2) 본체 코어 바로 바깥 10px 이내 (core_edt <= 10.0) -> 본체 없이 뻗은 얇은 나뭇가지/와이어 침식 차단!
    fg_any = a > 0.05
    k_band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))  # radius 8px
    inner_deep = cv2.erode(fg_any.astype(np.uint8) * 255, k_band) > 127
    core_edt = ndimage.distance_transform_edt(~core_mask)
    outer_band = fg_any & (~inner_deep) & (a < 0.85) & (core_edt <= 10.0)

    if not outer_band.any():
        return a.copy()

    # 에지 강도(얇은 3D 테두리·베벨 보호용)
    gray_roi = cv2.cvtColor(rgb3, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray_roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_roi, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.hypot(gx, gy)

    c_ab = np.hypot(lab_roi[:, :, 1] - 128.0, lab_roi[:, :, 2] - 128.0)
    l_val = lab_roi[:, :, 0]
    bg_l = float(bg_lab_use[0])
    de_fg = np.linalg.norm(lab_roi - fg_lab_med[None, None, :], axis=2)

    cast_shadow = (
        outer_band
        & (c_ab < 15.0)
        & (l_val < (bg_l - 6.0))
        & (de_fg > 24.0)
        & (edge_mag < 22.0)
    )

    if not cast_shadow.any():
        return a.copy()

    out_a = a.copy()
    out_a[cast_shadow] = 0.0

    # 경계 1px 부드러운 전환 (급격한 계단 완화, 단 0으로 깎인 그림자 영역은 재오염 방지)
    fg_after = out_a >= 0.35
    if fg_after.any():
        # 내부 구멍 0% 불변식 유지: 원래 전경 내부에 새로 생긴 닫힌 구멍은 즉시 복원
        fg_filled = ndimage.binary_fill_holes(fg_after)
        new_holes = fg_filled & (~fg_after) & fg_orig
        if new_holes.any():
            out_a[new_holes] = np.maximum(out_a[new_holes], a[new_holes])

        # [v6.8.0] 외곽 경계 국소 오목 노치(톱니 결손 15~300px, 예: s03 칼날 아래) 자동 복원
        k_close11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        fg_closed = cv2.morphologyEx((out_a >= 0.35).astype(np.uint8) * 255, cv2.MORPH_CLOSE, k_close11) > 127
        notch_cand = fg_closed & (~(out_a >= 0.35)) & fg_orig
        if notch_cand.any():
            n_nc, lbl_nc, st_nc, _ = cv2.connectedComponentsWithStats(notch_cand.astype(np.uint8), connectivity=8)
            for cid in range(1, n_nc):
                na = int(st_nc[cid, cv2.CC_STAT_AREA])
                if 15 <= na <= 300:
                    nm = lbl_nc == cid
                    out_a[nm] = np.maximum(out_a[nm], a[nm])

        # [v6.9] 그림자 트리밍 직후 외곽 2px 경계만 부드러운 1px 안티앨리어싱으로 대각선 계단 현상 제거
        fg_u8_aa = (out_a >= 0.35).astype(np.uint8)
        perim_aa = (cv2.dilate(fg_u8_aa, np.ones((3, 3), np.uint8)) ^ cv2.erode(fg_u8_aa, np.ones((3, 3), np.uint8))) > 0
        if perim_aa.any():
            out_a_soft = cv2.GaussianBlur(out_a, (3, 3), sigmaX=0.65)
            out_a = np.where(perim_aa & (~cast_shadow), out_a_soft, out_a)

    return np.clip(out_a, 0.0, 1.0).astype(np.float32)


# =============================================================================
# 3. 외곽 소품 선명도·전경 기반 정밀 게이트
# =============================================================================


def is_valid_margin_prop(
    mask_bool: np.ndarray,
    roi_rgb_or_full: np.ndarray,
    isnet_prob: np.ndarray | None,
    gray_edges: np.ndarray,
    h: int,
    w: int,
    *,
    desk_bg_lab: np.ndarray | None = None,
) -> bool:
    """외곽 하드 컷(`x1<=4`, `y2>=h-4`)을 대체하는 선명도·전경 기반 정밀 게이트.

    - 빈 평탄 바닥/벽면 탈락: `isnet_mean < 0.24 and min(edge_dens, inner_edge_dens) < 0.035`
    - 거대 책상 바닥면 탈락: `touches_edges >= 2 and area_ratio > 0.24` 또는 `area_ratio > 0.22 and isnet_mean < 0.45`
    - 평탄 배경/초록 매트 뜯김 조각 탈락: 배경 Lab 유사(`ΔE < 15.0`) + 내부 에지 밀도 `< 0.035` + `isnet_mean < 0.55`
    - 상단 보케 가드: `y1 <= 2 and y2 < 0.42*h`일 때 `lap_var < 22.0 and boundary_grad_p90 < 28.0 and max_V < 230`이면 탈락
      (어두운 녹색 램프 갓 + 밝은 전구 `max_V >= 230`은 100% 통과!).
    """
    m = _to_bool_mask(mask_bool)
    bbox = _compute_bbox_from_mask(m)
    if bbox is None:
        return False

    x1, y1, x2, y2 = bbox
    bw = x2 - x1 + 1
    bh = y2 - y1 + 1
    area = float(m.sum())
    img_area = float(max(1, h * w))
    area_ratio = area / img_area

    # isnet_mean 추출 (full 또는 ROI 크기 모두 지원)
    if isnet_prob is None:
        isnet_mean = 0.0
    else:
        ip = _to_unit_float(isnet_prob)
        if ip.shape[:2] == m.shape[:2]:
            isnet_mean = float(ip[m].mean())
        elif ip.shape[:2] == (bh, bw):
            isnet_mean = float(ip[m[y1 : y2 + 1, x1 : x2 + 1]].mean())
        else:
            isnet_mean = float(ip.mean())

    # edge_dens 및 내부 에지 밀도 추출 (full 또는 ROI 크기 모두 지원)
    ge = np.asarray(gray_edges)
    if ge.shape[:2] == m.shape[:2]:
        edge_dens = float((ge[m] > 0).mean())
    elif ge.shape[:2] == (bh, bw):
        edge_dens = float((ge[m[y1 : y2 + 1, x1 : x2 + 1]] > 0).mean())
    else:
        edge_dens = float((ge > 0).mean()) if ge.size > 0 else 0.0
    inner_edge_dens = _compute_inner_edge_density(m, bbox, ge)

    # 1) 빈 평탄 바닥/벽면 탈락
    if isnet_mean < 0.24 and min(edge_dens, inner_edge_dens) < 0.035:
        return False

    # 2) 거대 책상 바닥면 / 외곽 2변 이상 접촉 거대 마스크 탈락
    touches_edges = int(x1 <= 2) + int(x2 >= w - 3) + int(y1 <= 2) + int(y2 >= h - 3)
    if touches_edges >= 2 and (area_ratio > 0.24 or (area_ratio > 0.22 and isnet_mean < 0.45)):
        return False

    # 3) 평탄 배경 / 초록 매트 뜯김 조각 탈락
    img_in = np.asarray(roi_rgb_or_full)
    if img_in.ndim == 3 and img_in.shape[2] >= 3 and inner_edge_dens < 0.035:
        is_full_rgb = img_in.shape[:2] == (h, w)
        sub_tight_rgb: np.ndarray | None = None
        sub_m_tight = m[y1 : y2 + 1, x1 : x2 + 1]
        if is_full_rgb:
            sub_tight_rgb = img_in[y1 : y2 + 1, x1 : x2 + 1, :3]
        elif img_in.shape[:2] == (bh, bw):
            sub_tight_rgb = img_in[:, :, :3]

        if sub_tight_rgb is not None and sub_m_tight.any():
            sub_lab = cv2.cvtColor(sub_tight_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            med_lab = np.median(sub_lab[sub_m_tight], axis=0).astype(np.float32)
            if desk_bg_lab is not None:
                bg_l = np.asarray(desk_bg_lab, dtype=np.float32).reshape(3)
                if float(np.linalg.norm(med_lab - bg_l)) < 15.0 and isnet_mean < 0.55:
                    return False
            elif is_full_rgb and isnet_mean < 0.45:
                # 좌·우 외곽 스트립에서 후보 자체(~m)를 제외한 배경 픽셀로 균일 책상/매트 색 추정
                my0, my1 = int(h * 0.14), max(int(h * 0.14) + 1, int(h * 0.86))
                lx0, lx1 = int(w * 0.02), max(int(w * 0.02) + 1, int(w * 0.05))
                rx0, rx1 = int(w * 0.95), max(int(w * 0.95) + 1, int(w * 0.98))
                l_mask = ~m[my0:my1, lx0:lx1]
                r_mask = ~m[my0:my1, rx0:rx1]
                bg_rgb_parts: list[np.ndarray] = []
                if l_mask.any():
                    bg_rgb_parts.append(img_in[my0:my1, lx0:lx1, :3][l_mask])
                if r_mask.any():
                    bg_rgb_parts.append(img_in[my0:my1, rx0:rx1, :3][r_mask])
                if bg_rgb_parts:
                    bg_rgb_all = np.concatenate(bg_rgb_parts, axis=0)
                    if len(bg_rgb_all) >= 50:
                        bg_lab_all = cv2.cvtColor(
                            bg_rgb_all.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB
                        ).reshape(-1, 3).astype(np.float32)
                        if float(np.linalg.norm(np.std(bg_lab_all, axis=0))) < 18.0:
                            est_bg = np.median(bg_lab_all, axis=0)
                            if float(np.linalg.norm(med_lab - est_bg)) < 13.0:
                                return False

    # 4) 상단 보케 가드 (어두운 램프 갓 + 밝은 전구 max_V >= 230은 통과!)
    if y1 <= 2 and y2 < int(0.42 * h):
        is_full_img = img_in.shape[:2] == (h, w)
        if is_full_img:
            # 경계 그래디언트 정확한 측정을 위해 3px 패딩 크롭
            px1, py1 = max(0, x1 - 3), max(0, y1 - 3)
            px2, py2 = min(w - 1, x2 + 3), min(h - 1, y2 + 3)
            sub_rgb = img_in[py1 : py2 + 1, px1 : px2 + 1]
            sub_m = m[py1 : py2 + 1, px1 : px2 + 1]
            sub_tight = img_in[y1 : y2 + 1, x1 : x2 + 1]
        elif img_in.shape[:2] == (bh, bw):
            sub_rgb = img_in
            sub_m = m[y1 : y2 + 1, x1 : x2 + 1]
            sub_tight = img_in
        else:
            sub_rgb = img_in
            sub_m = np.ones(img_in.shape[:2], dtype=bool)
            sub_tight = img_in

        if sub_rgb.ndim == 3 and sub_rgb.shape[2] >= 3:
            rgb3 = sub_rgb[:, :, :3]
            sub_gray = cv2.cvtColor(rgb3, cv2.COLOR_RGB2GRAY)
            tight_gray = cv2.cvtColor(sub_tight[:, :, :3], cv2.COLOR_RGB2GRAY)
            v_chan = np.max(rgb3, axis=2)  # HSV V 채널과 수학적으로 동일
        else:
            sub_gray = sub_rgb
            tight_gray = sub_tight
            v_chan = sub_rgb

        lap_var = float(cv2.Laplacian(tight_gray, cv2.CV_64F).var())
        max_v = float(v_chan[sub_m].max()) if sub_m.any() else 0.0

        gx = cv2.Sobel(sub_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(sub_gray, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(gx, gy)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        sub_m_u8 = sub_m.astype(np.uint8) * 255
        bnd = (cv2.dilate(sub_m_u8, k3) > 127) ^ (cv2.erode(sub_m_u8, k3) > 127)
        # 상단 프레임 외곽 1px 경계는 실제 물체 경계가 아니므로 제외
        if y1 <= 2 and bnd.shape[0] > 2:
            bnd[0, :] = False
        boundary_grad_p90 = float(np.percentile(gmag[bnd], 90)) if bnd.any() else 0.0

        if lap_var < 22.0 and boundary_grad_p90 < 28.0 and max_v < 230.0:
            return False

    return True


# =============================================================================
# 4. Phase 0: Multi-Object Mega-Blob 기각 & 엄격한 내부 부품 흡수
# =============================================================================


def filter_megablobs_and_collapse_parts(
    raw_props: list[dict[str, Any]],
    isnet_prob: np.ndarray | None,
    lab_c: np.ndarray,
    gray_c: np.ndarray,
    desk_bg_lab: np.ndarray | None,
    hard_barriers: np.ndarray | None,
) -> list[dict[str, Any]]:
    """Phase 0 전처리: 다중 개체 Mega-Blob 기각 후 유효 전체 마스크의 내부 부품을 색상 무관 흡수한다.

    각 반환 항목은 최소 `{"mask", "area", "bbox", "score", "lab"}` 키를 보장한다.
    """
    if not raw_props:
        return []

    h, w = lab_c.shape[:2]
    img_area = float(max(1, h * w))
    isnet_f = _to_unit_float(isnet_prob) if isnet_prob is not None else None
    barriers_b = _to_bool_mask(hard_barriers) if hard_barriers is not None else None
    bg_lab = (
        np.asarray(desk_bg_lab, dtype=np.float32).reshape(3)
        if desk_bg_lab is not None
        else _estimate_margin_bg_lab(lab_c)
    )

    gx = cv2.Sobel(gray_c, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_c, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    edges_c = cv2.Canny(gray_c, 50, 140) > 0

    # 입력 항목 정규화 및 기하 지표 사전 계산
    items: list[dict[str, Any]] = []
    metrics: list[dict[str, float]] = []
    for rp in raw_props:
        m = _to_bool_mask(rp["mask"])
        bbox = _compute_bbox_from_mask(m)
        if bbox is None:
            continue
        area = int(m.sum())
        if area <= 0:
            continue
        item = dict(rp)
        item["mask"] = m
        item["area"] = area
        item["bbox"] = bbox
        item["score"] = float(rp.get("score", 0.5))
        if "lab" not in item or item["lab"] is None:
            item["lab"] = np.median(lab_c[m], axis=0).astype(np.float32)
        else:
            item["lab"] = np.asarray(item["lab"], dtype=np.float32).reshape(3)
        items.append(item)
        metrics.append(_compute_shape_metrics(m, bbox))

    if not items:
        return []

    # 면적 내림차순 정렬 (큰 후보부터 Mega-Blob 판별)
    order = sorted(range(len(items)), key=lambda idx: (items[idx]["area"], items[idx]["score"]), reverse=True)
    items = [items[i] for i in order]
    metrics = [metrics[i] for i in order]
    n = len(items)

    min_sub_area = max(60.0, 0.0035 * img_area)
    min_sub_area_large = 0.002 * img_area
    rejected = [False] * n
    flat_bg_rejected = [False] * n

    # 각 후보의 배경 유사 여부 사전 계산 (E6 3D 구조체 면제 판정용)
    is_bg_like_arr: list[bool] = []
    for i in range(n):
        de_bg_i = float(np.linalg.norm(items[i]["lab"] - bg_lab))
        ied_i = _compute_inner_edge_density(items[i]["mask"], items[i]["bbox"], edges_c)
        ar_i = float(items[i]["area"]) / img_area
        is_bg_like_arr.append((de_bg_i < 15.0 and ied_i < 0.035) or (de_bg_i < 12.0 and ar_i > 0.12))

    def _is_e6_exempt_pair(idx_a: int, idx_b: int, ci_pre: dict[str, Any] | None = None) -> bool:
        """두 서브마스크가 E6(3D 상단+베벨 / 금속 3D 구조체) 결합 쌍이면 True 반환 (Phase 0 기각 면제)."""
        ci_use = ci_pre
        if ci_use is None:
            ci_use = _pair_contact_and_interface(
                items[idx_a]["mask"],
                items[idx_a]["bbox"],
                metrics[idx_a]["perim"],
                items[idx_b]["mask"],
                items[idx_b]["bbox"],
                metrics[idx_b]["perim"],
                grad_mag,
                lab_c,
                h,
                w,
            )
        ok_e6, _, _ = _evaluate_e6_pair(
            items[idx_a]["mask"],
            items[idx_a]["bbox"],
            items[idx_a]["lab"],
            metrics[idx_a]["solidity"],
            is_bg_like_arr[idx_a],
            items[idx_b]["mask"],
            items[idx_b]["bbox"],
            items[idx_b]["lab"],
            metrics[idx_b]["solidity"],
            is_bg_like_arr[idx_b],
            ci_use,
            lab_c,
            bg_lab,
            h,
            w,
        )
        return ok_e6

    def _bbox_overlap_area(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int]) -> int:
        ix1 = max(b1[0], b2[0])
        iy1 = max(b1[1], b2[1])
        ix2 = min(b1[2], b2[2])
        iy2 = min(b1[3], b2[3])
        if ix2 < ix1 or iy2 < iy1:
            return 0
        return (ix2 - ix1 + 1) * (iy2 - iy1 + 1)

    def _mask_inter(idx1: int, idx2: int) -> int:
        b1, b2 = items[idx1]["bbox"], items[idx2]["bbox"]
        ix1 = max(b1[0], b2[0])
        iy1 = max(b1[1], b2[1])
        ix2 = min(b1[2], b2[2])
        iy2 = min(b1[3], b2[3])
        if ix2 < ix1 or iy2 < iy1:
            return 0
        return int(
            (
                items[idx1]["mask"][iy1 : iy2 + 1, ix1 : ix2 + 1]
                & items[idx2]["mask"][iy1 : iy2 + 1, ix1 : ix2 + 1]
            ).sum()
        )

    # -------------------------------------------------------------------------
    # Step 0-A0: 단일 후보 원천 기각 (초거대 >0.42, 외곽 2변+ >0.24, 평탄 배경 뜯김, 배경매트 연결 다중사물)
    # -------------------------------------------------------------------------
    for i in range(n):
        area_big = float(items[i]["area"])
        area_ratio = area_big / img_area
        b_big = items[i]["bbox"]
        x1_b, y1_b, x2_b, y2_b = b_big
        m_bool = items[i]["mask"]

        # 1) 초거대 마스크 (> 0.45, 진짜 책상 바닥/전체 배경) 무조건 기각
        if area_ratio > 0.45:
            rejected[i] = True
            logger.debug("Phase 0 초거대 Mega-Blob 기각 (>0.45): idx=%d ratio=%.3f", i, area_ratio)
            continue

        # 2) 외곽 2변 이상 접촉 + 면적 > 0.24 테이블/배경 포함 거대 마스크 무조건 기각
        touches_edges = int(x1_b <= 2) + int(x2_b >= w - 3) + int(y1_b <= 2) + int(y2_b >= h - 3)
        if touches_edges >= 2 and area_ratio > 0.24:
            rejected[i] = True
            logger.debug(
                "Phase 0 외곽 2변+ 거대 마스크 기각: idx=%d edges=%d ratio=%.3f",
                i, touches_edges, area_ratio,
            )
            continue

        # 3) 평탄 배경 뜯김 조각 원천 탈락 (desk_bg_lab 제공 시)
        if desk_bg_lab is not None:
            de_node = float(np.linalg.norm(items[i]["lab"] - bg_lab))
            if de_node < 15.0:
                isnet_mean_i = float(isnet_f[m_bool].mean()) if isnet_f is not None else 0.0
                if isnet_mean_i < 0.55:
                    inner_edge_dens = _compute_inner_edge_density(m_bool, b_big, edges_c)
                    if inner_edge_dens < 0.035:
                        rejected[i] = True
                        flat_bg_rejected[i] = True
                        logger.debug(
                            "Phase 0 평탄 배경 뜯김 조각 탈락: idx=%d dE=%.1f edge=%.4f isnet=%.2f",
                            i, de_node, inner_edge_dens, isnet_mean_i,
                        )
                        continue

            # 4) 배경 매트(ΔE<13 & isnet<0.22)가 28% 이상이면서 연결성분 분리 시 2+ 전경 덩어리로 갈라지면 기각
            sub_m = m_bool[y1_b : y2_b + 1, x1_b : x2_b + 1]
            sub_lab = lab_c[y1_b : y2_b + 1, x1_b : x2_b + 1]
            de_px = np.linalg.norm(sub_lab - bg_lab[None, None, :], axis=2)
            pure_bg = sub_m & (de_px < 13.0)
            if isnet_f is not None:
                sub_isnet = isnet_f[y1_b : y2_b + 1, x1_b : x2_b + 1]
                pure_bg = pure_bg & (sub_isnet < 0.22)
            pure_bg_ratio = float(pure_bg.sum()) / max(area_big, 1.0)
            if pure_bg_ratio >= 0.28:
                fg_rem = sub_m & (~pure_bg)
                fg_rem_area = int(fg_rem.sum())
                if fg_rem_area > 0:
                    min_fg_comp = max(50, int(0.0015 * img_area))
                    min_fg_frac = 0.08 * float(fg_rem_area)
                    num_fg, _, st_fg, _ = cv2.connectedComponentsWithStats(
                        fg_rem.astype(np.uint8), connectivity=8
                    )
                    sig_fg = sum(
                        1
                        for cid in range(1, num_fg)
                        if int(st_fg[cid, cv2.CC_STAT_AREA]) >= min_fg_comp
                        and float(st_fg[cid, cv2.CC_STAT_AREA]) >= min_fg_frac
                    )
                    if sig_fg < 2:
                        k3_fg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                        fg_er = cv2.erode(fg_rem.astype(np.uint8) * 255, k3_fg) > 127
                        fg_er_area = int(fg_er.sum())
                        if fg_er_area > 0:
                            num_fe, _, st_fe, _ = cv2.connectedComponentsWithStats(
                                fg_er.astype(np.uint8), connectivity=8
                            )
                            sig_fg_er = sum(
                                1
                                for cid in range(1, num_fe)
                                if int(st_fe[cid, cv2.CC_STAT_AREA]) >= max(80, int(0.002 * img_area))
                                and float(st_fe[cid, cv2.CC_STAT_AREA]) >= 0.10 * float(fg_er_area)
                            )
                            if sig_fg_er >= 2:
                                sig_fg = sig_fg_er
                    if sig_fg >= 2:
                        rejected[i] = True
                        logger.debug(
                            "Phase 0 배경매트 연결 다중사물 Mega-Blob 기각: idx=%d pure_bg=%.2f sig_fg=%d",
                            i, pure_bg_ratio, sig_fg,
                        )
                        continue

    # -------------------------------------------------------------------------
    # Step 0-A1: Multi-Object Mega-Blob 기각 (>0.30 무조건 규칙 + 3증거 규칙)
    # -------------------------------------------------------------------------
    for i in range(n):
        if rejected[i]:
            continue
        area_big = float(items[i]["area"])
        area_ratio = area_big / img_area
        b_big = items[i]["bbox"]

        # 거대 후보(> 0.30)는 내부에 area_ratio >= 0.002 인 독립 서브마스크가 2개 이상이면 무조건 기각
        if area_ratio > 0.30:
            subs_large: list[int] = []
            for j in range(i + 1, n):
                if flat_bg_rejected[j]:
                    continue
                area_s = float(items[j]["area"])
                if area_s < min_sub_area_large:
                    continue
                if area_s >= area_big * 0.92:
                    continue
                if _bbox_overlap_area(b_big, items[j]["bbox"]) < int(area_s * 0.75):
                    continue
                inter_ij = _mask_inter(i, j)
                if (float(inter_ij) / area_s) >= 0.75:
                    subs_large.append(j)

            has_two_indep = False
            for pa in range(len(subs_large)):
                if has_two_indep:
                    break
                a = subs_large[pa]
                aa = float(items[a]["area"])
                for pb in range(pa + 1, len(subs_large)):
                    b = subs_large[pb]
                    ab = float(items[b]["area"])
                    inter_ab = _mask_inter(a, b)
                    union_ab = aa + ab - float(inter_ab)
                    if (float(inter_ab) / max(union_ab, 1.0)) < 0.08:
                        # E6로 결합되는 3D 상단+베벨/구조체 쌍은 Phase 0 과대 블롭 기각에서 면제
                        if _is_e6_exempt_pair(a, b):
                            continue
                        has_two_indep = True
                        break
            if has_two_indep:
                rejected[i] = True
                logger.debug(
                    "Phase 0 거대 후보(>0.30) 독립 서브마스크 2+ 무조건 기각: idx=%d ratio=%.3f subs=%d",
                    i, area_ratio, len(subs_large),
                )
                continue

        # 내부 포함률 >= 0.75 이고 면적 >= 0.0035 * img_area 인 서브마스크 수집
        subs: list[int] = []
        for j in range(i + 1, n):
            if flat_bg_rejected[j]:
                continue
            area_s = float(items[j]["area"])
            if area_s < min_sub_area:
                continue
            if area_s >= area_big * 0.92:
                continue
            if _bbox_overlap_area(b_big, items[j]["bbox"]) < int(area_s * 0.75):
                continue
            inter_ij = _mask_inter(i, j)
            if (float(inter_ij) / area_s) >= 0.75:
                subs.append(j)

        if len(subs) < 2:
            continue

        is_megablob = False
        for idx_a_pos in range(len(subs)):
            if is_megablob:
                break
            a = subs[idx_a_pos]
            ma = items[a]["mask"]
            aa = float(items[a]["area"])
            ba = items[a]["bbox"]
            meta_a = metrics[a]

            for idx_b_pos in range(idx_a_pos + 1, len(subs)):
                b = subs[idx_b_pos]
                mb = items[b]["mask"]
                ab = float(items[b]["area"])
                bb = items[b]["bbox"]
                meta_b = metrics[b]

                inter_ab = _mask_inter(a, b)
                union_ab = aa + ab - float(inter_ab)
                iou_ab = float(inter_ab) / max(union_ab, 1.0)
                if iou_ab >= 0.08:
                    continue

                # E6(3D 상단면+측면 베벨 / 금속 3D 구조체) 쌍은 단일 3D 입체 개체이므로 기각 면제
                if _is_e6_exempt_pair(a, b):
                    continue

                ly, lx = _sample_line_coords(meta_a["cx"], meta_a["cy"], meta_b["cx"], meta_b["cy"], h, w, step_px=2.0)

                # 증거 ②: UI/장벽 2개 이상 관통
                if barriers_b is not None and barriers_b.any():
                    if int(barriers_b[ly, lx].sum()) >= 2:
                        is_megablob = True
                        break

                # 증거 ①: 연결 선분 40% 이상 배경 골짜기
                in_either = ma[ly, lx] | mb[ly, lx]
                between = ~in_either
                line_labs = lab_c[ly, lx]
                de_bg = np.linalg.norm(line_labs - bg_lab[None, :], axis=1)
                is_valley = between & (de_bg <= 18.0)
                if isnet_f is not None:
                    is_valley = is_valley | (between & (isnet_f[ly, lx] < 0.22))

                n_between = int(between.sum())
                n_valley = int(is_valley.sum())
                if (float(n_valley) / float(max(1, len(lx))) >= 0.40) or (
                    n_between >= 5 and n_valley >= 4 and (float(n_valley) / float(n_between)) >= 0.40
                ):
                    is_megablob = True
                    break

                # 증거 ③: 동급 컴팩트 독립 허브 2개 (min/max >= 0.25, solidity >= 0.70, contact_ratio < 0.16 + 강경계/그림자)
                size_ratio = min(aa, ab) / max(aa, ab, 1.0)
                if size_ratio >= 0.25 and meta_a["solidity"] >= 0.70 and meta_b["solidity"] >= 0.70:
                    ci = _pair_contact_and_interface(
                        ma, ba, meta_a["perim"], mb, bb, meta_b["perim"], grad_mag, lab_c, h, w
                    )
                    if ci["contact_ratio"] < 0.16:
                        la = float(items[a]["lab"][0])
                        lb = float(items[b]["lab"][0])
                        min_l = min(la, lb)
                        has_cut_signal = False
                        if ci["touch"]:
                            if ci["g_p75"] >= 34.0:
                                has_cut_signal = True
                            elif ci["l_med_iface"] is not None and ci["l_med_iface"] < (min_l - 16.0):
                                has_cut_signal = True
                        else:
                            # 아예 비접촉 상태인 두 컴팩트 허브: 사이 선분 구간에서 강경계/암부 그림자 확인
                            if n_between >= 2:
                                g_bet = float(np.percentile(grad_mag[ly[between], lx[between]], 75))
                                l_bet = float(np.median(lab_c[ly[between], lx[between], 0]))
                                if g_bet >= 34.0 or l_bet < (min_l - 16.0):
                                    has_cut_signal = True
                            # 또는 두 허브 사이가 3px 초과로 뚜렷이 떨어져 있으며 각 허브 경계가 선명한 경우
                            if not has_cut_signal and ci["d_min"] > 3.0:
                                g_line = float(np.percentile(grad_mag[ly, lx], 80))
                                if g_line >= 34.0:
                                    has_cut_signal = True
                        if has_cut_signal:
                            is_megablob = True
                            break

        if is_megablob:
            rejected[i] = True
            logger.debug("Phase 0 Mega-Blob 기각: idx=%d area=%d", i, items[i]["area"])

    # -------------------------------------------------------------------------
    # Step 0-B: 엄격한 내부 부품 흡수 (포함률 >= 0.72 -> 색상 ΔE 무관 즉시 흡수)
    # -------------------------------------------------------------------------
    surviving = [items[i] for i in range(n) if not rejected[i]]
    # 면적 내림차순 유지
    surviving.sort(key=lambda d: (d["area"], d["score"]), reverse=True)

    kept: list[dict[str, Any]] = []
    for cand in surviving:
        cm = cand["mask"]
        ca = float(cand["area"])
        cb = cand["bbox"]
        absorbed = False

        for host in kept:
            hb = host["bbox"]
            if _bbox_overlap_area(hb, cb) < int(ca * 0.72):
                continue
            ix1 = max(hb[0], cb[0])
            iy1 = max(hb[1], cb[1])
            ix2 = min(hb[2], cb[2])
            iy2 = min(hb[3], cb[3])
            inter = int(
                (host["mask"][iy1 : iy2 + 1, ix1 : ix2 + 1] & cm[iy1 : iy2 + 1, ix1 : ix2 + 1]).sum()
            )
            if (float(inter) / max(ca, 1.0)) >= 0.72:
                merged_m = host["mask"] | cm
                if (float(merged_m.sum()) / img_area) > 0.45:
                    continue
                # 색상 ΔE와 무관하게 호스트에 즉시 흡수
                host["mask"] = merged_m
                host["area"] = int(merged_m.sum())
                new_bb = _compute_bbox_from_mask(merged_m)
                if new_bb is not None:
                    host["bbox"] = new_bb
                host["score"] = max(float(host["score"]), float(cand["score"]))
                host["lab"] = np.median(lab_c[merged_m], axis=0).astype(np.float32)
                absorbed = True
                break

        if not absorbed:
            kept.append(cand)

    return kept


# =============================================================================
# 5. Signed Gestalt Affinity Graph + 2-Phase 비추이적 결합
# =============================================================================


def build_gestalt_affinity_groups(
    nodes: list[dict[str, Any]],
    img_rgb: np.ndarray,
    lab_c: np.ndarray,
    gray_c: np.ndarray,
    hsv_c: np.ndarray,
    hard_barriers: np.ndarray | None,
    *,
    hero_area_cap: float = 0.28,
    std_area_cap: float = 0.20,
) -> list[dict[str, Any]]:
    """Signed Gestalt Graph (Hard Cuts E- + Typed Positive Edges E+)와 2-Phase 비추이적 결합.

    - Phase 1: 본체(E1, E4, E5)만 Cut-Constrained Complete-Linkage (병합 쌍 중 단 하나라도 E- 존재 시 즉시 거부).
    - Phase 2: 부속물(E2, E3 — 식물 잎, 깃발, 톱니, 끈)을 `argmax_h W(a, h)`로 단 1개 호스트에만 배정.
    """
    if not nodes:
        return []

    h, w = img_rgb.shape[:2]
    img_area = float(max(1, h * w))

    if lab_c is None:
        lab_c = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    if gray_c is None:
        gray_c = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    if hsv_c is None:
        hsv_c = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

    barriers_b = _to_bool_mask(hard_barriers) if hard_barriers is not None else None
    margin_bg_lab = _estimate_margin_bg_lab(lab_c)

    gx = cv2.Sobel(gray_c, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_c, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    edges_c = cv2.Canny(gray_c, 50, 140) > 0

    core_zone = np.zeros((h, w), dtype=bool)
    core_zone[int(h * 0.20) : int(h * 0.84), int(w * 0.16) : int(w * 0.84)] = True

    def _is_hero_mask(m_b: np.ndarray) -> bool:
        cnt = int(m_b.sum())
        if cnt < 400:
            return False
        if float((m_b & core_zone).sum()) / float(cnt) < 0.45:
            return False
        return float(edges_c[m_b].mean()) > 0.04

    # 노드별 기하·색상·의미 속성 계산
    norm_nodes: list[dict[str, Any]] = []
    feats: list[dict[str, Any]] = []
    hsv_h = hsv_c[:, :, 0]
    hsv_s = hsv_c[:, :, 1]
    hsv_v = hsv_c[:, :, 2]
    green_px_map = (hsv_h >= 26) & (hsv_h <= 95) & (hsv_s >= 35) & (hsv_v >= 28)

    for idx, nd in enumerate(nodes):
        m = _to_bool_mask(nd["mask"])
        bbox = _compute_bbox_from_mask(m)
        if bbox is None:
            continue
        area = int(m.sum())
        if area <= 0:
            continue
        x1, y1, x2, y2 = bbox
        bw = x2 - x1 + 1
        bh = y2 - y1 + 1
        med_lab = (
            np.asarray(nd["lab"], dtype=np.float32).reshape(3)
            if nd.get("lab") is not None
            else np.median(lab_c[m], axis=0).astype(np.float32)
        )
        sm = _compute_shape_metrics(m, bbox)
        green_ratio = float(green_px_map[m].mean())
        area_ratio = float(area) / img_area
        aspect_min_max = float(min(bw, bh)) / float(max(1, max(bw, bh)))
        aspect_max_min = float(max(bw, bh)) / float(max(1, min(bw, bh)))

        # 원형 톱니바퀴/구체 판별 (직사각형/평면 받침대 오인 방지: 정방형 근접 + 볼록껍질 원형도 동시 확인)
        is_circular = (
            (sm["circularity"] >= 0.60 and sm["hull_circularity"] >= 0.82 and aspect_min_max >= 0.72)
            or (sm["hull_circularity"] >= 0.86 and sm["enc_fill"] >= 0.58 and aspect_min_max >= 0.75)
        )
        # 회전 불변 OBB 기반 독립 직사각형 폴라로이드/카드 판별
        is_rect = (
            (sm["obb_extent"] >= 0.78 or sm["extent"] >= 0.76)
            and sm["solidity"] >= 0.86
            and sm["obb_aspect"] <= 2.1
            and area_ratio >= 0.006
            and green_ratio < 0.18
        )
        # 회전된 마름모/사변형/아이소메트릭 평면 타일 판별
        is_diamond_or_quad = (
            sm["solidity"] >= 0.84
            and (
                (0.42 <= sm["extent"] <= 0.75 and sm["obb_extent"] >= 0.70 and sm["obb_aspect"] <= 2.6)
                or (sm["obb_extent"] >= 0.72 and sm["obb_aspect"] <= 2.4 and sm["extent"] < 0.76)
            )
            and area_ratio >= 0.004
        )
        # 독립 화분 본체 판별
        is_pot_body = (
            sm["solidity"] >= 0.75
            and green_ratio < 0.15
            and area_ratio >= 0.004
            and 0.45 <= (float(bw) / float(max(1, bh))) <= 2.2
        )
        # 회전 불변 OBB 기반 가늘고 긴 지지대/기둥/45° 대각선 연결봉 판별
        is_slender_support = (
            (min(bw, bh) <= max(28, int(0.12 * min(h, w))) and aspect_max_min >= 2.0)
            or aspect_max_min >= 3.2
            or (
                sm["obb_min"] <= max(32.0, 0.12 * float(min(h, w)))
                and sm["obb_aspect"] >= 2.4
                and sm["obb_extent"] >= 0.40
            )
            or (sm["obb_aspect"] >= 3.4 and sm["obb_extent"] >= 0.38)
        )
        # 배경 유사 조각 여부 (E6 조건 B 배경 패치 차단용)
        de_bg_node = float(np.linalg.norm(med_lab - margin_bg_lab))
        inner_edge_node = _compute_inner_edge_density(m, bbox, edges_c)
        is_bg_like = (de_bg_node < 15.0 and inner_edge_node < 0.035) or (
            de_bg_node < 12.0 and area_ratio > 0.12
        )

        norm_nodes.append(
            {
                "mask": m,
                "area": area,
                "bbox": bbox,
                "score": float(nd.get("score", 0.5)),
                "lab": med_lab,
                "orig_idx": idx,
            }
        )
        feats.append(
            {
                **sm,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "bw": bw,
                "bh": bh,
                "area_ratio": area_ratio,
                "L": float(med_lab[0]),
                "green_ratio": green_ratio,
                "aspect_min_max": aspect_min_max,
                "aspect_max_min": aspect_max_min,
                "is_circular": is_circular,
                "is_rect": is_rect,
                "is_diamond_or_quad": is_diamond_or_quad,
                "is_pot_body": is_pot_body,
                "is_slender_support": is_slender_support,
                "is_bg_like": is_bg_like,
            }
        )

    n = len(norm_nodes)
    if n == 0:
        return []
    if n == 1:
        nd0 = norm_nodes[0]
        return [
            {
                "mask": nd0["mask"].copy(),
                "area": nd0["area"],
                "bbox": nd0["bbox"],
                "score": nd0["score"],
                "lab": nd0["lab"].copy(),
                "members": [nd0["orig_idx"]],
                "is_hero": _is_hero_mask(nd0["mask"]),
            }
        ]

    # -------------------------------------------------------------------------
    # Pairwise Graph 구축: Hard Cut Edges (E-) 및 Typed Positive Edges (E+)
    # -------------------------------------------------------------------------
    # semantic_cuts: Complete-Linkage 병합 거부용 (Cut-2, Cut-3, Cut-4)
    semantic_cuts: set[tuple[int, int]] = set()
    # phase1_edges: (weight, edge_type, i, j, bridge_mask_or_None)
    phase1_edges: list[tuple[float, str, int, int, np.ndarray | None]] = []
    # phase2_edges: dict[appendage_idx, list[(weight, edge_type, host_idx)]]
    e3_links: dict[int, list[tuple[float, int]]] = {}
    e2_links: dict[int, list[tuple[float, int]]] = {}

    def _pair_key(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    def _x_overlap_ratio(fa: dict[str, Any], fb: dict[str, Any]) -> float:
        ov = max(0, min(fa["x2"], fb["x2"]) - max(fa["x1"], fb["x1"]) + 1)
        return float(ov) / float(max(1, min(fa["bw"], fb["bw"])))

    def _check_e3_pot_plant(i: int, j: int, ci: dict[str, Any]) -> tuple[int, int, float] | None:
        """E3 화분+식물 수직 결합 판별. 유효하면 (plant_idx, pot_idx, weight) 반환."""
        if not ci["touch"]:
            return None
        fi, fj = feats[i], feats[j]
        candidates: list[tuple[int, int]] = []
        if fi["green_ratio"] >= 0.22 and fj["green_ratio"] < 0.18:
            candidates.append((i, j))
        if fj["green_ratio"] >= 0.22 and fi["green_ratio"] < 0.18:
            candidates.append((j, i))
        for top_idx, bot_idx in candidates:
            ft, fb = feats[top_idx], feats[bot_idx]
            # 얇은 램프 기둥/막대는 화분이 아니라 E4 구조 지지체 대상
            if fb["is_slender_support"]:
                continue
            if ft["cy"] >= fb["cy"]:
                continue
            if ft["y2"] < fb["y1"] - 6 or ft["y1"] > fb["y1"] + int(0.45 * fb["bh"]):
                continue
            x_ov = _x_overlap_ratio(ft, fb)
            if x_ov < 0.50:
                continue
            c_top = ci["contact_ratio_a"] if top_idx == i else ci["contact_ratio_b"]
            center_align = 1.0 - min(1.0, abs(ft["cx"] - fb["cx"]) / float(max(1, fb["bw"])))
            weight = 1.5 + 2.5 * x_ov + 2.0 * c_top + 1.0 * center_align
            return (top_idx, bot_idx, weight)
        return None

    # 모든 노드의 픽셀 합집합 카운트 맵 (E4 브리지 검사 시 제3의 개체가 사이를 막고 있는 경우 오인 차단)
    node_count_map = np.zeros((h, w), dtype=np.int32)
    for nd in norm_nodes:
        node_count_map[nd["mask"]] += 1

    def _check_e4_bridge(i: int, j: int, ci: dict[str, Any], de_ij: float) -> tuple[bool, np.ndarray | None]:
        """E4 구조 지지 체인 (데스크 램프 수직 연쇄 / 수평 파이프 브리지) 판별."""
        fi, fj = feats[i], feats[j]
        mi_m, mj_m = norm_nodes[i]["mask"], norm_nodes[j]["mask"]

        # 4a) 수직 지지 체인 (데스크 램프 갓 + 기둥 + 받침)
        if fi["is_slender_support"] or fj["is_slender_support"]:
            # 상·하 정렬 확인
            top_f, bot_f = (fi, fj) if fi["cy"] <= fj["cy"] else (fj, fi)
            y_gap = bot_f["y1"] - top_f["y2"]
            x_ov = _x_overlap_ratio(top_f, bot_f)
            cx_dist = abs(top_f["cx"] - bot_f["cx"])
            x_aligned = (x_ov >= 0.20) or (cx_dist <= 0.45 * max(top_f["bw"], bot_f["bw"]))
            if x_aligned and -max(top_f["bh"], bot_f["bh"]) <= y_gap <= 14:
                if ci["touch"]:
                    return True, None
                # 4~14px 미세 갭: 제3의 개체가 아닌 순수 미분할 전경 픽셀 연속성 확인
                if 0 < y_gap <= 14:
                    gy1 = max(0, top_f["y2"] - 2)
                    gy2 = min(h, bot_f["y1"] + 3)
                    gx1 = max(0, min(top_f["x1"], bot_f["x1"]))
                    gx2 = min(w, max(top_f["x2"], bot_f["x2"]) + 1)
                    if gy2 > gy1 and gx2 > gx1:
                        other_occ = (
                            node_count_map[gy1:gy2, gx1:gx2]
                            - mi_m[gy1:gy2, gx1:gx2].astype(np.int32)
                            - mj_m[gy1:gy2, gx1:gx2].astype(np.int32)
                        ) > 0
                        cor_lab = lab_c[gy1:gy2, gx1:gx2]
                        de_cor = np.linalg.norm(cor_lab - margin_bg_lab[None, None, :], axis=2)
                        fg_cor = (de_cor > 16.0) & (~other_occ)
                        if barriers_b is not None:
                            fg_cor &= ~barriers_b[gy1:gy2, gx1:gx2]
                        row_fg = np.any(fg_cor, axis=1)
                        if row_fg.size > 0 and float(np.mean(row_fg)) >= 0.75:
                            return True, None

        # 4b) 수평 연속 파이프 브리지 (동급 높이·면적 파이프 구간이 제3의 개체 없이 미분할 전경으로 이어질 때만 허용)
        if not ci["touch"]:
            left_f, right_f = (fi, fj) if fi["x1"] <= fj["x1"] else (fj, fi)
            gap_x = right_f["x1"] - left_f["x2"]
            ov_y1, ov_y2 = max(left_f["y1"], right_f["y1"]), min(left_f["y2"], right_f["y2"])
            min_h = max(1, min(left_f["bh"], right_f["bh"]))
            max_h = max(1, max(left_f["bh"], right_f["bh"]))
            size_r = min(fi["area"], fj["area"]) / max(fi["area"], fj["area"], 1.0)
            if (
                0 < gap_x <= 240
                and (ov_y2 - ov_y1) >= int(min_h * 0.35)
                and (float(min_h) / float(max_h)) >= 0.35
                and size_r >= 0.18
                and de_ij <= 26.0
            ):
                gx1, gx2 = max(0, left_f["x2"] - 4), min(w, right_f["x1"] + 4)
                gy1, gy2 = max(0, ov_y1 - 8), min(h, ov_y2 + 8)
                if gy2 > gy1 and gx2 > gx1:
                    other_occ = (
                        node_count_map[gy1:gy2, gx1:gx2]
                        - mi_m[gy1:gy2, gx1:gx2].astype(np.int32)
                        - mj_m[gy1:gy2, gx1:gx2].astype(np.int32)
                    ) > 0
                    # 제3의 다른 개체가 브리지 통로를 가로막고 있으면 파이프 브리지 금지!
                    if float(np.mean(np.any(other_occ, axis=0))) >= 0.20:
                        return False, None
                    cor_lab = lab_c[gy1:gy2, gx1:gx2]
                    de_cor = np.linalg.norm(cor_lab - margin_bg_lab[None, None, :], axis=2)
                    fg_cor = (de_cor > 18.0) & (~other_occ)
                    if barriers_b is not None:
                        fg_cor &= ~barriers_b[gy1:gy2, gx1:gx2]
                    col_fg = np.any(fg_cor, axis=0)
                    if col_fg.size > 0 and float(np.mean(col_fg)) >= 0.85:
                        fg_u8 = cv2.morphologyEx(
                            fg_cor.astype(np.uint8) * 255,
                            cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                        )
                        b_mask = np.zeros((h, w), dtype=bool)
                        b_mask[gy1:gy2, gx1:gx2] = fg_u8 > 127
                        return True, b_mask

        return False, None

    for i in range(n):
        fi = feats[i]
        mi = norm_nodes[i]["mask"]
        bi = norm_nodes[i]["bbox"]
        ai = float(norm_nodes[i]["area"])
        lab_i = norm_nodes[i]["lab"]

        for j in range(i + 1, n):
            fj = feats[j]
            mj = norm_nodes[j]["mask"]
            bj = norm_nodes[j]["bbox"]
            aj = float(norm_nodes[j]["area"])
            lab_j = norm_nodes[j]["lab"]

            de_ij = float(np.linalg.norm(lab_i - lab_j))
            ci = _pair_contact_and_interface(
                mi, bi, fi["perim"], mj, bj, fj["perim"], grad_mag, lab_c, h, w
            )

            # Part-Whole 포함률 (E1 선제 확인)
            min_a = max(1.0, min(ai, aj))
            containment = float(ci["inter_px"]) / min_a
            is_e1 = containment >= 0.50

            # Cut-2: Hard Barrier 관통 검사 (최우선 금지)
            cut2 = False
            if barriers_b is not None and barriers_b.any():
                ly, lx = _sample_line_coords(fi["cx"], fi["cy"], fj["cx"], fj["cy"], h, w, step_px=2.0)
                if bool(barriers_b[ly, lx].any()):
                    cut2 = True
            if cut2:
                semantic_cuts.add(_pair_key(i, j))
                continue

            # E6: 3D Face-Bevel Extrusion Binding & 금속/기계 3D 구조체 연속성 결합
            # (Cut-4 / Cut-3 평가 이전에 선제 평가하여 Hard-Cut을 우회하고 동일 3D 입체 개체로 강결합)
            is_e6, w_e6, _ = _evaluate_e6_pair(
                mi,
                bi,
                lab_i,
                fi["solidity"],
                fi["is_bg_like"],
                mj,
                bj,
                lab_j,
                fj["solidity"],
                fj["is_bg_like"],
                ci,
                lab_c,
                margin_bg_lab,
                h,
                w,
            )
            if is_e6:
                phase1_edges.append((w_e6, "E6", i, j, None))
                continue

            # E3 화분+식물 수직 결합 확인 (Cut-3 대상에서 보호)
            e3_res = _check_e3_pot_plant(i, j, ci)

            # Cut-4: 동형 독립 인스턴스 경쟁 (E1 포함 관계는 제외)
            cut4 = False
            if not is_e1 and e3_res is None:
                d_center = math.hypot(fi["cx"] - fj["cx"], fi["cy"] - fj["cy"])
                r_sum = fi["eq_r"] + fj["eq_r"]

                # 4a) 맞물린 원형 톱니바퀴 / 구체
                if (
                    fi["is_circular"]
                    and fj["is_circular"]
                    and fi["area_ratio"] >= 0.0025
                    and fj["area_ratio"] >= 0.0025
                    and d_center >= 0.72 * r_sum
                ):
                    cut4 = True

                # 4b) 독립 폴라로이드 / 사각 카드 (근접 경쟁 시에만 발동)
                if not cut4 and fi["is_rect"] and fj["is_rect"] and ci["d_min"] <= 24.0:
                    union_ij = ai + aj - float(ci["inter_px"])
                    iou_ij = float(ci["inter_px"]) / max(union_ij, 1.0)
                    if iou_ij < 0.15 and d_center >= 0.65 * r_sum:
                        cut4 = True

                # 4c) 독립 화분 본체 (수평 인접 컴팩트 비녹색 본체)
                if not cut4 and fi["is_pot_body"] and fj["is_pot_body"] and ci["d_min"] <= 24.0:
                    x_ov = _x_overlap_ratio(fi, fj)
                    if x_ov < 0.45 and d_center >= 0.72 * r_sum:
                        shadow_c = (
                            ci["l_med_iface"] is not None
                            and ci["l_med_iface"] < min(fi["L"], fj["L"]) - 12.0
                        )
                        if (
                            (not ci["touch"])
                            or ci["contact_ratio"] < 0.20
                            or ci["g_p75"] >= 28.0
                            or shadow_c
                            or de_ij > 16.0
                        ):
                            cut4 = True

            if cut4:
                semantic_cuts.add(_pair_key(i, j))
                continue

            # E4 구조 지지 체인 선제 확인 (램프 기둥+갓/받침은 Cut-3 컴팩트 사물 충돌 대상이 아님!)
            is_e4, e4_bridge = _check_e4_bridge(i, j, ci, de_ij)

            # Cut-3: 동급 컴팩트 사물 얕은 접촉 + 강경계/암부 그림자 단절 (E1, E3, E4 보호)
            cut3 = False
            if (
                not is_e1
                and e3_res is None
                and not is_e4
                and not fi["is_slender_support"]
                and not fj["is_slender_support"]
                and ci["touch"]
            ):
                size_ratio = min(ai, aj) / max(ai, aj, 1.0)
                if (
                    size_ratio >= 0.28
                    and fi["solidity"] >= 0.68
                    and fj["solidity"] >= 0.68
                    and fi["area_ratio"] >= 0.004
                    and fj["area_ratio"] >= 0.004
                    and ci["contact_ratio"] < 0.18
                ):
                    min_l = min(fi["L"], fj["L"])
                    strong_edge = ci["g_p75"] >= 34.0
                    dark_shadow = (ci["l_med_iface"] is not None) and (ci["l_med_iface"] < min_l - 16.0)
                    if strong_edge or dark_shadow:
                        cut3 = True

            if cut3:
                semantic_cuts.add(_pair_key(i, j))
                continue

            # E4 구조 지지 체인 (Cut-1 예외 허용!)
            if is_e4:
                phase1_edges.append((1.6, "E4", i, j, e4_bridge))

            # Cut-1: 비접촉 (d_min > 3px). 단, E2 미세 돌출 부속물(톱니바퀴 톱니·깃발 등, d_min <= 7px & 유사 재질) 예외 허용
            if not ci["touch"]:
                s_idx_nc, l_idx_nc = (i, j) if ai <= aj else (j, i)
                ratio_nc = float(norm_nodes[s_idx_nc]["area"]) / float(max(1, norm_nodes[l_idx_nc]["area"]))
                if ratio_nc <= 0.14 and ci["d_min"] <= 7.0 and de_ij <= 26.0:
                    w_e2_nc = 1.15 - 0.04 * ci["d_min"] - 0.01 * min(de_ij, 30.0)
                    e2_links.setdefault(s_idx_nc, []).append((w_e2_nc, l_idx_nc))
                continue

            # E1: Part-Whole 포함 (색상 무관)
            if is_e1:
                phase1_edges.append((2.0 + containment, "E1", i, j, None))
                continue

            # E3: 화분 + 식물 수직 결합 (Phase 2 부속물 에지)
            if e3_res is not None:
                plant_idx, pot_idx, w_e3 = e3_res
                e3_links.setdefault(plant_idx, []).append((w_e3, pot_idx))
                continue

            # E2: 미세 부속물 고정 (area_s / area_L <= 0.18)
            s_idx, l_idx = (i, j) if ai <= aj else (j, i)
            fs, fl = feats[s_idx], feats[l_idx]
            ratio_sl = float(norm_nodes[s_idx]["area"]) / float(max(1, norm_nodes[l_idx]["area"]))
            if ratio_sl <= 0.18:
                c_s = ci["contact_ratio_a"] if s_idx == i else ci["contact_ratio_b"]
                x_ov_s = _x_overlap_ratio(fs, fl)
                is_protruding_or_thin = (
                    c_s >= 0.08
                    or (fs["cy"] < fl["cy"] and x_ov_s >= 0.25)
                    or fs["aspect_max_min"] >= 2.2
                    or fs["solidity"] < 0.72
                    or ratio_sl <= 0.08
                    or ci["contact_px"] >= 4
                )
                if is_protruding_or_thin:
                    w_e2 = (
                        1.0
                        + 2.0 * c_s
                        + 0.5 * x_ov_s
                        + (0.3 if fs["cy"] < fl["cy"] else 0.0)
                        - 0.01 * min(de_ij, 50.0)
                    )
                    e2_links.setdefault(s_idx, []).append((w_e2, l_idx))

            # E5: 동일 재질 연속체 (d_min <= 3px, contact_ratio >= 0.22, ΔE <= 22.0, G_p75 < 38.0)
            if (
                ci["d_min"] <= 3.0
                and ci["contact_ratio"] >= 0.22
                and de_ij <= 22.0
                and ci["g_p75"] < 38.0
            ):
                w_e5 = 1.0 + ci["contact_ratio"] - 0.015 * de_ij
                phase1_edges.append((w_e5, "E5", i, j, None))

    # -------------------------------------------------------------------------
    # 부속물(Phase 2 대상) vs 본체(Phase 1 대상) 분류
    # -------------------------------------------------------------------------
    # E3 식물 잎 노드는 무조건 Phase 2 부속물로 분리 (잎 A - 잎 B 연쇄 병합 원천 차단!)
    appendage_nodes: set[int] = set(e3_links.keys())

    # E2 미세 부속물 중 자신이 다른 부속물의 호스트가 아니며 E1/E4 본체 역할을 하지 않는 노드
    host_candidates: set[int] = set()
    for links in e3_links.values():
        for _, h_idx in links:
            host_candidates.add(h_idx)
    for links in e2_links.values():
        for _, h_idx in links:
            host_candidates.add(h_idx)

    e1_e4_nodes: set[int] = set()
    for _, etype, u, v, _ in phase1_edges:
        if etype in ("E1", "E4", "E6"):
            e1_e4_nodes.add(u)
            e1_e4_nodes.add(v)

    for s_idx in e2_links.keys():
        if s_idx not in host_candidates and s_idx not in e1_e4_nodes:
            appendage_nodes.add(s_idx)

    body_nodes = [i for i in range(n) if i not in appendage_nodes]

    # -------------------------------------------------------------------------
    # Phase 1: 본체(E1, E4, E5) Cut-Constrained Complete-Linkage
    # -------------------------------------------------------------------------
    clusters: dict[int, set[int]] = {i: {i} for i in body_nodes}
    cluster_mask: dict[int, np.ndarray] = {i: norm_nodes[i]["mask"].copy() for i in body_nodes}
    node_to_cluster: dict[int, int] = {i: i for i in body_nodes}

    def _exceeds_merge_caps(union_m: np.ndarray, is_phase2: bool = False) -> bool:
        """Phase 1/2 공통 상한선: bbox 면적 > 0.45 또는 픽셀 면적 > hero_area_cap(비히어로는 std_area_cap) 절대 금지."""
        u_ratio = float(union_m.sum()) / img_area
        if u_ratio > hero_area_cap:
            return True
        cap = hero_area_cap if _is_hero_mask(union_m) else min(hero_area_cap, std_area_cap + (0.03 if is_phase2 else 0.0))
        if u_ratio > cap:
            return True
        ub = _compute_bbox_from_mask(union_m)
        if ub is not None:
            u_bbox_ratio = float((ub[2] - ub[0] + 1) * (ub[3] - ub[1] + 1)) / img_area
            if u_bbox_ratio > 0.45:
                return True
        return False

    # 높은 가중치(E1 -> E4 -> E5) 순으로 병합 시도
    phase1_edges.sort(key=lambda t: t[0], reverse=True)
    for _, _, u, v, bridge_m in phase1_edges:
        if u in appendage_nodes or v in appendage_nodes:
            continue
        cu = node_to_cluster[u]
        cv = node_to_cluster[v]
        if cu == cv:
            continue

        # Complete-Linkage Hard-Cut 검증: 두 클러스터 멤버 쌍 중 단 하나라도 semantic_cuts 존재 시 즉시 거부!
        has_cut = False
        for a in clusters[cu]:
            for b in clusters[cv]:
                if _pair_key(a, b) in semantic_cuts:
                    has_cut = True
                    break
            if has_cut:
                break
        if has_cut:
            continue

        union_m = cluster_mask[cu] | cluster_mask[cv]
        if bridge_m is not None:
            union_m = union_m | bridge_m
        if _exceeds_merge_caps(union_m, is_phase2=False):
            continue

        # 병합 확정
        clusters[cu] |= clusters[cv]
        cluster_mask[cu] = union_m
        for member in clusters[cv]:
            node_to_cluster[member] = cu
        del clusters[cv]
        del cluster_mask[cv]

    # -------------------------------------------------------------------------
    # Phase 2: 부속물(E2, E3) 비추이적 단일 호스트 배정 (argmax_h W(a, h))
    # -------------------------------------------------------------------------
    assigned_appendages: set[int] = set()

    def _can_attach_to_cluster(app_idx: int, cid: int) -> bool:
        for m_idx in clusters[cid]:
            if _pair_key(app_idx, m_idx) in semantic_cuts:
                return False
        union_m = cluster_mask[cid] | norm_nodes[app_idx]["mask"]
        return not _exceeds_merge_caps(union_m, is_phase2=True)

    # Pass 2-1: 직접 연결된 본체 호스트 중 최대 가중치 단 1개 배정
    for app_idx in sorted(appendage_nodes, key=lambda idx: norm_nodes[idx]["area"], reverse=True):
        best_cid: int | None = None
        best_w = -1e9

        # E3(식물→화분) 우선 평가, 그 다음 E2(미세 부속물→본체)
        cand_links: list[tuple[float, int]] = []
        if app_idx in e3_links:
            cand_links.extend((w_val + 10.0, h_idx) for w_val, h_idx in e3_links[app_idx])
        if app_idx in e2_links:
            cand_links.extend(e2_links[app_idx])

        # 동일 클러스터에 여러 연결이 있으면 최댓값 집계
        cid_scores: dict[int, float] = {}
        for w_val, h_idx in cand_links:
            if h_idx not in node_to_cluster:
                continue
            cid = node_to_cluster[h_idx]
            if w_val > cid_scores.get(cid, -1e9):
                cid_scores[cid] = w_val

        for cid, w_val in cid_scores.items():
            if w_val > best_w and _can_attach_to_cluster(app_idx, cid):
                best_w = w_val
                best_cid = cid

        if best_cid is not None:
            clusters[best_cid].add(app_idx)
            cluster_mask[best_cid] = cluster_mask[best_cid] | norm_nodes[app_idx]["mask"]
            node_to_cluster[app_idx] = best_cid
            assigned_appendages.add(app_idx)

    # Pass 2-2: 1차에서 본체에 직접 닿지 않은 2차 부속물(예: 1차 잎 위에 얹힌 2차 잎)도
    #           단 1개 호스트 클러스터에만 배정 (호스트 간 병합 절대 불가!)
    remaining_apps = [idx for idx in appendage_nodes if idx not in assigned_appendages]
    for app_idx in remaining_apps:
        best_cid = None
        best_w = -1e9
        cand_links = []
        if app_idx in e3_links:
            cand_links.extend((w_val + 10.0, h_idx) for w_val, h_idx in e3_links[app_idx])
        if app_idx in e2_links:
            cand_links.extend(e2_links[app_idx])
        for w_val, h_idx in cand_links:
            if h_idx not in node_to_cluster:
                continue
            cid = node_to_cluster[h_idx]
            if w_val > best_w and _can_attach_to_cluster(app_idx, cid):
                best_w = w_val
                best_cid = cid
        if best_cid is not None:
            clusters[best_cid].add(app_idx)
            cluster_mask[best_cid] = cluster_mask[best_cid] | norm_nodes[app_idx]["mask"]
            node_to_cluster[app_idx] = best_cid
            assigned_appendages.add(app_idx)

    # 호스트를 찾지 못한 독립 부속물(예: 화분 없는 단독 식물)은 단독 그룹으로 보존
    for app_idx in appendage_nodes:
        if app_idx not in assigned_appendages:
            clusters[app_idx] = {app_idx}
            cluster_mask[app_idx] = norm_nodes[app_idx]["mask"].copy()
            node_to_cluster[app_idx] = app_idx

    # 최종 그룹 리스트 생성
    out_groups: list[dict[str, Any]] = []
    for cid in sorted(clusters.keys()):
        gm = cluster_mask[cid]
        bbox = _compute_bbox_from_mask(gm)
        if bbox is None:
            continue
        area = int(gm.sum())
        if area <= 0:
            continue
        members = sorted(clusters[cid])
        best_score = max(float(norm_nodes[m]["score"]) for m in members)
        med_lab = np.median(lab_c[gm], axis=0).astype(np.float32)
        out_groups.append(
            {
                "mask": gm,
                "area": area,
                "bbox": bbox,
                "score": best_score,
                "lab": med_lab,
                "members": [norm_nodes[m]["orig_idx"] for m in members],
                "is_hero": _is_hero_mask(gm),
            }
        )

    out_groups.sort(key=lambda d: (d["area"], d["score"]), reverse=True)
    return out_groups


# =============================================================================
# 6. Voronoi EDT 경쟁 게이트 & Spatial Cluster ROI 패킹
# =============================================================================


def compute_voronoi_competitive_gate(
    roi_inst: np.ndarray,
    other_union_roi: np.ndarray,
    barrier_roi: np.ndarray | None,
    pad_r: int = 12,
) -> np.ndarray:
    """Voronoi Euclidean Distance Transform 기반 비중복 경쟁 게이트를 계산한다.

    공식:
        `D_self = edt(~roi_inst)`
        `D_other = edt(~other_union_roi)`
        `gate = dilate(roi_inst, pad_r) & (~erode(other_union_roi, 3)) & (D_self <= D_other + 1.5) & (~barrier_roi)`
    """
    self_b = _to_bool_mask(roi_inst)
    if self_b.size == 0 or not self_b.any():
        return np.zeros_like(self_b, dtype=bool)

    other_b = _to_bool_mask(other_union_roi)
    bar_b = (
        _to_bool_mask(barrier_roi)
        if barrier_roi is not None
        else np.zeros_like(self_b, dtype=bool)
    )

    k_pad = max(1, int(pad_r)) * 2 + 1
    dil_self = (
        cv2.dilate(
            self_b.astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_pad, k_pad)),
        )
        > 127
    )

    if not other_b.any():
        return dil_self & (~bar_b)

    d_self = ndimage.distance_transform_edt(~self_b)
    d_other = ndimage.distance_transform_edt(~other_b)

    eroded_other = (
        cv2.erode(
            other_b.astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
        > 127
    )

    gate = dil_self & (~eroded_other) & (d_self <= d_other + 1.5) & (~bar_b)
    return gate


def pack_birefnet_rois(
    groups: list[dict[str, Any]],
    h: int,
    w: int,
    max_pack_side: int = 760,
    max_local_calls: int = 6,
    pad: int = 45,
) -> list[dict[str, Any]]:
    """근접 소품 bbox를 그리디 병합해 `max_pack_side` 이내 및 `max_local_calls` 예산 캡 내 패킹 ROI를 생성한다.

    Args:
        groups: 각 항목이 `"bbox": (x1, y1, x2, y2)` 또는 `"mask"`를 갖는 그룹 리스트.
        h, w: 전체 이미지 높이·너비.
        max_pack_side: 단일 패킹 ROI의 목표 최대 변 길이(기본 760px).
        max_local_calls: BiRefNet ROI 호출 최대 예산 캡(기본 6회).
        pad: 개별 소품 bbox 외곽 여유 패딩(기본 45px).

    Returns:
        각 패킹 ROI dict 리스트: `{"roi": (rx1, ry1, rx2, ry2), "group_indices": list[int], "size": (rw, rh)}`.
    """
    if not groups:
        return []

    budget = max(1, int(max_local_calls))
    pad_px = max(0, int(pad))

    clusters: list[dict[str, Any]] = []
    for idx, grp in enumerate(groups):
        bb = grp.get("bbox")
        if bb is None and grp.get("mask") is not None:
            bb = _compute_bbox_from_mask(_to_bool_mask(grp["mask"]))
        if bb is None or len(bb) < 4:
            continue
        gx1, gy1, gx2, gy2 = int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])
        # inclusive (x2, y2) 가정 + 안전 클램프
        rx1 = max(0, gx1 - pad_px)
        ry1 = max(0, gy1 - pad_px)
        rx2 = min(w, gx2 + 1 + pad_px)
        ry2 = min(h, gy2 + 1 + pad_px)
        if rx2 <= rx1 or ry2 <= ry1:
            continue
        clusters.append({"roi": (rx1, ry1, rx2, ry2), "group_indices": [idx]})

    if not clusters:
        return []

    def _union_roi(r1: tuple[int, int, int, int], r2: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return (min(r1[0], r2[0]), min(r1[1], r2[1]), max(r1[2], r2[2]), max(r1[3], r2[3]))

    def _roi_dims(r: tuple[int, int, int, int]) -> tuple[int, int, int]:
        rw = r[2] - r[0]
        rh = r[3] - r[1]
        return rw, rh, rw * rh

    # Phase A: max_pack_side 이내에서 낭비 면적이 최소인 근접 ROI 쌍을 그리디 병합
    while len(clusters) > 1:
        best_pair: tuple[int, int] | None = None
        best_cost: tuple[int, int, float] | None = None
        best_union: tuple[int, int, int, int] | None = None

        m_cnt = len(clusters)
        for i in range(m_cnt):
            ri = clusters[i]["roi"]
            wi, hi, ai = _roi_dims(ri)
            cxi, cyi = 0.5 * (ri[0] + ri[2]), 0.5 * (ri[1] + ri[3])
            for j in range(i + 1, m_cnt):
                rj = clusters[j]["roi"]
                wj, hj, aj = _roi_dims(rj)
                ur = _union_roi(ri, rj)
                uw, uh, ua = _roi_dims(ur)
                if max(uw, uh) > max_pack_side:
                    continue
                waste = ua - (ai + aj)
                cxj, cyj = 0.5 * (rj[0] + rj[2]), 0.5 * (rj[1] + rj[3])
                cdist = math.hypot(cxi - cxj, cyi - cyj)
                cost = (waste, max(uw, uh), cdist)
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_pair = (i, j)
                    best_union = ur

        if best_pair is None or best_union is None:
            break

        i, j = best_pair
        clusters[i]["roi"] = best_union
        clusters[i]["group_indices"].extend(clusters[j]["group_indices"])
        del clusters[j]

    # Phase B: 예산 캡(max_local_calls) 초과 시 최인접 쌍을 추가 병합하여 호출 횟수 엄격 준수
    while len(clusters) > budget:
        best_pair = None
        best_cost_b: tuple[int, int, float] | None = None
        best_union = None

        m_cnt = len(clusters)
        for i in range(m_cnt):
            ri = clusters[i]["roi"]
            _, _, ai = _roi_dims(ri)
            cxi, cyi = 0.5 * (ri[0] + ri[2]), 0.5 * (ri[1] + ri[3])
            for j in range(i + 1, m_cnt):
                rj = clusters[j]["roi"]
                _, _, aj = _roi_dims(rj)
                ur = _union_roi(ri, rj)
                uw, uh, ua = _roi_dims(ur)
                cxj, cyj = 0.5 * (rj[0] + rj[2]), 0.5 * (rj[1] + rj[3])
                cdist = math.hypot(cxi - cxj, cyi - cyj)
                cost_b = (max(uw, uh), ua - (ai + aj), cdist)
                if best_cost_b is None or cost_b < best_cost_b:
                    best_cost_b = cost_b
                    best_pair = (i, j)
                    best_union = ur

        if best_pair is None or best_union is None:
            break

        i, j = best_pair
        clusters[i]["roi"] = best_union
        clusters[i]["group_indices"].extend(clusters[j]["group_indices"])
        del clusters[j]

    # 결정적 순서 정렬 및 size 메타데이터 추가
    out: list[dict[str, Any]] = []
    for cl in clusters:
        cl["group_indices"].sort()
        rx1, ry1, rx2, ry2 = cl["roi"]
        out.append(
            {
                "roi": (rx1, ry1, rx2, ry2),
                "group_indices": cl["group_indices"],
                "size": (rx2 - rx1, ry2 - ry1),
            }
        )
    out.sort(key=lambda d: d["group_indices"][0])
    return out
