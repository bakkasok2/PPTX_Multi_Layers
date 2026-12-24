"""PPTX Multi Layers v7.0 — 전 사물 개별 인스턴스 & 기울어진 UI 호스트 정밀 추출기 (`v7_object_extractor.py`).

`docs/V7_THREE_LAYER_GRAPH_SPEC.md` 2.2절(Dev 2) 인터페이스 계약을 100% 준수한다.

핵심 기능:
1. **UI 호스트 정밀 추출 (기울어진 유리바 & 기울어진 사각 타일 포함)**:
   - `|angle_deg| >= 2.0°`인 회전 UI 호스트(`glass_bar`, `tile_3d`, `speech_bubble`, `ribbon`):
     중심 기준 역회전(`warpAffine`) → 수평 공간 4변 정밀 스냅 + 해석적 둥근 사각형 SDF 알파 →
     회전 폴리곤 안전 클립(`M_txt_rot & M_host_safe`) 내 `text_eraser.erase_text_on_layer` 제로 잔상 소거 →
     EDT 외곽색 패딩 후 `+angle_deg` 재회전으로 1px AA 회전 RGBA PNG 생성 (할로/잘림/잔상 0%).
   - `|angle_deg| < 2.0°`인 수평 UI 호스트:
     `src.ui_card_extractor.extract_ui_cards` (+ 해석적 SDF 폴백) + `erase_text_on_layer`.
2. **외곽 소품 포함 전 사물 개별 인스턴스 분리 (1사물 = 1PNG)**:
   - 기존 `m_margin_protect` 및 외곽 위치 컷오프(`x1<=4`, `y2>=h-4`, `x1>0.89W`) 완전 폐지.
   - 배경 책상/벽면/초록 매트 거대 평면만 정밀 필터링.
   - **Atomic-First NMS**: 비중복(`IoU < 0.15`) 하위 마스크 2개 이상이 62% 이상 커버하는 거대 통합 마스크 폐기.
   - **Distance Transform + Marker Watershed 2차 분할**: 목(neck) 폭 `<= 0.55 * min(p1, p2)`인 인접 뭉침 인스턴스 분할.
   - **Part-Whole 전용 결합 (`dil_k = 5x5`)**: 수직 적층 지지 부품(`X-overlap >= 0.45`, 상하 접촉) 및
     대형 기저 내부/상단 부착 소형 부품(`area_small < 0.15 * area_large`, 접촉 또는 상단 25px 이내)만 결합.
     물리적으로 떨어진 개체(제주도 vs 한반도) 및 나란히 붙은 형제 소품은 절대 병합 금지.
   - **외곽 힌트 회수**: `graph_res["outer_prop_hints"]` 누락 소품을 `birefnet_fn` ROI로 추가 회수.
   - **경쟁적 BiRefNet ROI 매팅 (`inst_dil = 11x11`)**: `roi_gate = inst_dil_11 & (~other_cores) & (~m_ui)` +
     `decontam_fn` 할로 제거 + 개체 내부 텍스트/워터마크 100% 제거(`has_text_removed`, `needs_text_inpaint=False`).
"""

from __future__ import annotations

import logging
from typing import Any, Callable

import cv2
import numpy as np
from scipy import ndimage

from src.text_eraser import LAMA_FORBIDDEN_MATERIALS, erase_text_on_layer
from src.ui_card_extractor import (
    _compute_edge_and_rim_maps,
    _draw_rounded_rect_alpha,
    _estimate_corner_radius,
    _snap_glass_box_4sides,
    extract_ui_cards,
)

logger = logging.getLogger(__name__)

# UI 호스트 클래스 / 티어 매핑
_UI_SEMANTIC_TO_TIER: dict[str, str] = {
    "glass_bar": "ui_glass_bar",
    "ui_glass_bar": "ui_glass_bar",
    "tile_3d": "ui_tile_3d",
    "ui_tile_3d": "ui_tile_3d",
    "ui_3d_tile": "ui_tile_3d",
    "speech_bubble": "ui_speech_bubble",
    "ui_speech_bubble": "ui_speech_bubble",
    "ribbon": "ui_ribbon",
    "ui_ribbon": "ui_ribbon",
    "ui_paper_ribbon": "ui_ribbon",
}

_UI_TIER_TO_MATERIAL: dict[str, str] = {
    "ui_glass_bar": "frosted_glass",
    "ui_speech_bubble": "frosted_glass",
    "ui_tile_3d": "textured_3d",
    "ui_ribbon": "paper_banner",
}

_VALID_PROP_TIERS: frozenset[str] = frozenset({
    "diorama_prop",
    "foreground_prop",
    "diorama_base",
    "book_prop",
    "diagram_icon",
    "connector_arrow",
    "content_card",
})


# =============================================================================
# 0. 안전 콜백 래퍼 및 공통 유틸리티
# =============================================================================


def _call_lama(
    lama_fn: Callable | None,
    img_rgb: np.ndarray,
    mask_u8: np.ndarray,
    max_side: int = 768,
    feather_ksize: int = 5,
) -> np.ndarray:
    """주입된 `lama_fn`을 안전하게 호출한다 (키워드 인자 미지원 람다/목업 호환)."""
    if lama_fn is None:
        return img_rgb.copy()
    mask_bin = (mask_u8 > 127).astype(np.uint8) * 255
    if int(mask_bin.sum()) == 0:
        return img_rgb.copy()
    try:
        return lama_fn(img_rgb, mask_bin, max_side=max_side, feather_ksize=feather_ksize)
    except TypeError:
        try:
            return lama_fn(img_rgb, mask_bin)
        except Exception as exc:
            logger.warning("v7 lama_fn 호출 실패: %s", exc)
            return img_rgb.copy()
    except Exception as exc:
        logger.warning("v7 lama_fn 호출 실패: %s", exc)
        return img_rgb.copy()


def _call_birefnet(
    birefnet_fn: Callable | None,
    img_rgb: np.ndarray,
    roi_bbox: tuple[int, int, int, int],
) -> np.ndarray | None:
    """주입된 `birefnet_fn`을 안전하게 호출하고 [0, 1] float32 알파 맵을 반환한다."""
    if birefnet_fn is None:
        return None
    x1, y1, x2, y2 = roi_bbox
    rh, rw = y2 - y1, x2 - x1
    if rh < 12 or rw < 12:
        return None
    try:
        alpha = birefnet_fn(img_rgb, (int(x1), int(y1), int(x2), int(y2)))
        if alpha is None:
            return None
        arr = np.asarray(alpha, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        if arr.shape[:2] != (rh, rw):
            arr = cv2.resize(arr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        if float(arr.max()) > 1.5:
            arr = arr / 255.0
        return np.clip(arr, 0.0, 1.0)
    except Exception as exc:
        logger.warning("v7 birefnet_fn ROI 호출 실패: %s", exc)
        return None


def _call_decontam(
    decontam_fn: Callable | None,
    roi_rgb: np.ndarray,
    alpha_f: np.ndarray,
    alpha_cut: float = 0.14,
) -> np.ndarray:
    """주입된 `decontam_fn`을 안전하게 호출하여 RGBA uint8을 반환한다."""
    a = np.clip(alpha_f.astype(np.float32), 0.0, 1.0)
    if decontam_fn is not None:
        try:
            return decontam_fn(roi_rgb, a, alpha_cut=alpha_cut)
        except TypeError:
            try:
                return decontam_fn(roi_rgb, a)
            except Exception as exc:
                logger.warning("v7 decontam_fn 호출 실패(폴백 RGBA 생성): %s", exc)
        except Exception as exc:
            logger.warning("v7 decontam_fn 호출 실패(폴백 RGBA 생성): %s", exc)

    a_clean = np.where(a < alpha_cut, 0.0, np.where(a > 0.96, 1.0, (a - alpha_cut) / max(1e-4, 0.96 - alpha_cut)))
    rgba = np.zeros((roi_rgb.shape[0], roi_rgb.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = roi_rgb
    rgba[:, :, 3] = np.clip(a_clean * 255.0, 0, 255).astype(np.uint8)
    return rgba


def _normalize_mask_u8(mask: np.ndarray | None, h: int, w: int) -> np.ndarray:
    """임의 마스크를 (H, W) uint8 (0 또는 255)로 정규화한다."""
    if mask is None:
        return np.zeros((h, w), dtype=np.uint8)
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[:, :, 0]
    if m.shape[:2] != (h, w):
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    if m.dtype == bool:
        return m.astype(np.uint8) * 255
    return (m > 127).astype(np.uint8) * 255


def _clip_xyxy(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[int, int, int, int]:
    cx1 = max(0, min(w - 2, int(round(x1))))
    cy1 = max(0, min(h - 2, int(round(y1))))
    cx2 = max(cx1 + 2, min(w, int(round(x2))))
    cy2 = max(cy1 + 2, min(h, int(round(y2))))
    return cx1, cy1, cx2, cy2


def _fill_large_holes_only(mask_bool: np.ndarray, min_hole_area: int = 350) -> np.ndarray:
    """큰 내부 구멍만 채우고 작은 구조적 구멍(고리/틈새)은 보존한다."""
    filled = ndimage.binary_fill_holes(mask_bool)
    holes = filled & (~mask_bool)
    if not holes.any():
        return mask_bool
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    out = mask_bool.copy()
    for lbl in range(1, num_l):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_hole_area:
            out[labels == lbl] = True
    return out


def _pad_outside_mask_edt(img_rgb: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    """마스크 바깥 영역을 EDT 최근접 내부 전경색으로 패딩해 재회전(cubic) 시 배경 번짐을 0%로 차단한다."""
    if not mask_bool.any() or mask_bool.all():
        return img_rgb.copy()
    seed = cv2.erode(mask_bool.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 127
    if int(seed.sum()) < 24:
        seed = mask_bool
    _, indices = ndimage.distance_transform_edt(~seed, return_distances=True, return_indices=True)
    padded = img_rgb.copy()
    outside = ~seed
    padded[outside] = img_rgb[indices[0][outside], indices[1][outside]]
    return padded


def _node_to_ui_tier(node: dict[str, Any]) -> str | None:
    """그래프 노드가 UI 호스트인 경우 표준 `layer_tier`를 반환하고, 아니면 None을 반환한다."""
    for key in ("layer_tier", "semantic_class", "semantic_type", "kind"):
        raw = str(node.get(key) or "").strip().lower()
        if raw in _UI_SEMANTIC_TO_TIER:
            return _UI_SEMANTIC_TO_TIER[raw]
    return None


def _node_mask_u8(node: dict[str, Any], h: int, w: int) -> np.ndarray:
    """노드의 `mask` 또는 `obb_poly` 또는 `bbox`로부터 (H, W) uint8 마스크를 구성한다."""
    m = node.get("mask")
    if isinstance(m, np.ndarray) and m.size > 0:
        norm = _normalize_mask_u8(m, h, w)
        if int((norm > 127).sum()) >= 20:
            return norm

    poly = node.get("obb_poly")
    if poly and len(poly) >= 3:
        pts = np.round(np.asarray(poly, dtype=np.float32)).astype(np.int32)
        canvas = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(canvas, [pts], 255)
        if int((canvas > 127).sum()) >= 20:
            return canvas

    bbox = node.get("bbox")
    if bbox and len(bbox) >= 4:
        x, y, bw, bh = [float(v) for v in bbox[:4]]
        x1, y1, x2, y2 = _clip_xyxy(x, y, x + bw, y + bh, w, h)
        canvas = np.zeros((h, w), dtype=np.uint8)
        canvas[y1:y2, x1:x2] = 255
        return canvas

    return np.zeros((h, w), dtype=np.uint8)


def _erase_text_on_flat_surface_2d(
    roi_rgb: np.ndarray,
    txt_mask_u8: np.ndarray,
    host_mask_u8: np.ndarray,
    safe_erode_px: int = 3,
) -> tuple[np.ndarray, bool]:
    """유리바(frosted_glass)·3D 타일(ui_tile_3d)처럼 균일/부드러운 조명 평면 위 텍스트를
    2D 1차 조명 평면 피팅(IRLS)으로 수직 줄무늬·배경색 번짐 없이 100% 깨끗하게 소거한다."""
    rh, rw = roi_rgb.shape[:2]
    host_b = host_mask_u8 > 127
    if not host_b.any():
        return roi_rgb.copy(), False

    if safe_erode_px > 0:
        ek = safe_erode_px * 2 + 1
        host_safe = cv2.erode(
            host_mask_u8,
            cv2.getStructuringElement(cv2.MORPH_RECT, (ek, ek)),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ) > 127
        if int(host_safe.sum()) < max(40, int(host_b.sum() * 0.25)):
            host_safe = host_b
    else:
        host_safe = host_b

    # 텍스트 마스크를 충분히 확장(획 잔상·안티앨리어싱 100% 커버)하되 host_safe 내부로 안전 클립
    txt_dil = cv2.dilate(
        (txt_mask_u8 > 127).astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        iterations=1,
    ) > 127
    erase_b = txt_dil & host_safe
    if int(erase_b.sum()) < 4:
        return roi_rgb.copy(), False

    # 호스트 내부 비-텍스트 표면 픽셀 샘플링 (외곽 테두리/그림자 제외)
    inner_er = cv2.erode(
        host_mask_u8,
        cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 127
    sample_b = (inner_er if int(inner_er.sum()) >= 60 else host_safe) & (~txt_dil)
    if int(sample_b.sum()) < 30:
        sample_b = host_b & (~txt_dil)
    if int(sample_b.sum()) < 16:
        return roi_rgb.copy(), False

    # 2D 1차 평면 피팅 (이상치 제거용 중앙값 기반 가중 최소자승)
    ys, xs = np.where(sample_b)
    if len(xs) > 4000:
        step = max(1, len(xs) // 4000)
        ys, xs = ys[::step], xs[::step]

    x_norm = xs.astype(np.float32) / max(1.0, float(rw))
    y_norm = ys.astype(np.float32) / max(1.0, float(rh))
    A = np.stack([x_norm, y_norm, np.ones_like(x_norm)], axis=1)
    rgb_samp = roi_rgb[ys, xs].astype(np.float32)

    # 밝은 표면 픽셀 우선 선별 (유리바/타일 외곽 어두운 녹색·그림자 혼입 방지)
    lum = 0.299 * rgb_samp[:, 0] + 0.587 * rgb_samp[:, 1] + 0.114 * rgb_samp[:, 2]
    bright_mask = lum >= float(np.percentile(lum, 38))
    if int(bright_mask.sum()) >= 20:
        A_b = A[bright_mask]
        Y_b = rgb_samp[bright_mask]
    else:
        A_b = A
        Y_b = rgb_samp

    # 중앙값 기준 이상치 배제
    med_rgb = np.median(Y_b, axis=0)
    dist = np.linalg.norm(Y_b - med_rgb[None, :], axis=1)
    inlier_thr = max(16.0, float(np.percentile(dist, 72)))
    inliers = dist <= inlier_thr
    if int(inliers.sum()) >= 16:
        A_fit = A_b[inliers]
        Y_fit = Y_b[inliers]
    else:
        A_fit = A_b
        Y_fit = Y_b

    # 2D 1차 평면 피팅 (분산이 좁거나 외삽 폭주 위험 시 안전한 0차 상수 med_rgb 폴백)
    x_span = float(A_fit[:, 0].max() - A_fit[:, 0].min()) if len(A_fit) > 1 else 0.0
    y_span = float(A_fit[:, 1].max() - A_fit[:, 1].min()) if len(A_fit) > 1 else 0.0
    yy, xx = np.mgrid[0:rh, 0:rw]

    if len(A_fit) >= 24 and x_span >= 0.18 and y_span >= 0.18:
        coeffs, _, _, _ = np.linalg.lstsq(A_fit, Y_fit, rcond=None)  # (3, 3)
        # 기울기 폭주(원색 파란색 오염 등) 원천 차단: 기울기 [-40, +40] 클램핑
        coeffs[0] = np.clip(coeffs[0], -40.0, 40.0)
        coeffs[1] = np.clip(coeffs[1], -40.0, 40.0)
        plane = (
            (xx.astype(np.float32) / max(1.0, float(rw)))[:, :, None] * coeffs[0][None, None, :]
            + (yy.astype(np.float32) / max(1.0, float(rh)))[:, :, None] * coeffs[1][None, None, :]
            + coeffs[2][None, None, :]
        )
        # 중앙값 기준 ±36 범위를 절대 벗어나지 않도록 강제 클립 (색상 오염 0% 보장)
        lo_rgb = np.clip(med_rgb - 36.0, 0.0, 255.0)[None, None, :]
        hi_rgb = np.clip(med_rgb + 36.0, 0.0, 255.0)[None, None, :]
        plane = np.clip(plane, lo_rgb, hi_rgb)
    else:
        plane = np.broadcast_to(med_rgb[None, None, :], (rh, rw, 3)).astype(np.float32).copy()

    # 경계 3px 부드러운 페더링 블렌딩으로 이음새 0%
    blend_alpha = cv2.GaussianBlur(erase_b.astype(np.float32), (7, 7), 1.6)
    blend_alpha = np.where(erase_b, np.maximum(blend_alpha, 0.96), blend_alpha)
    blend_alpha = np.where(host_safe, blend_alpha, 0.0)

    out = roi_rgb.astype(np.float32) * (1.0 - blend_alpha[:, :, None]) + plane * blend_alpha[:, :, None]
    return np.clip(np.round(out), 0, 255).astype(np.uint8), True


def _trim_bg_leak_on_ui_mask(
    dewarp_rgb: np.ndarray,
    alpha_dewarp: np.ndarray,
    dewarp_txt: np.ndarray,
) -> np.ndarray:
    """기울어진 타일/유리바의 둥근 직사각형 마스크 가장자리에 원근 왜곡으로 끼어든
    어두운 배경(초록 매트 등) 삼각형 픽셀을 Lab 색차 기반으로 정밀 제거한다."""
    host_b = alpha_dewarp >= 0.5
    if int(host_b.sum()) < 200:
        return alpha_dewarp

    # 중앙 60% 비-텍스트 영역의 대표 표면 Lab 추출
    ys, xs = np.where(host_b)
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    mx1 = x1 + int((x2 - x1) * 0.18)
    mx2 = x2 - int((x2 - x1) * 0.18)
    my1 = y1 + int((y2 - y1) * 0.18)
    my2 = y2 - int((y2 - y1) * 0.18)

    lab = cv2.cvtColor(dewarp_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    core_mask = np.zeros_like(host_b)
    core_mask[my1:my2, mx1:mx2] = True
    core_sample = core_mask & host_b & (dewarp_txt < 127)
    if int(core_sample.sum()) < 40:
        return alpha_dewarp

    surf_lab = np.median(lab[core_sample], axis=0)
    de_surf = np.linalg.norm(lab - surf_lab[None, None, :], axis=2)

    # 외곽 22px 테두리 대역에서만 배경 누수 픽셀 검사 (내부 텍스트/테두리 보호)
    inner_keep = cv2.erode(
        host_b.astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 127
    rim_band = host_b & (~inner_keep) & (dewarp_txt < 127)

    # 표면보다 훨씬 어둡거나 녹색 채도가 튀며 색차가 큰 외곽 픽셀만 제거
    hsv = cv2.cvtColor(dewarp_rgb, cv2.COLOR_RGB2HSV)
    is_green_bg = (hsv[:, :, 0] >= 34) & (hsv[:, :, 0] <= 105) & (hsv[:, :, 1] >= 18) & (lab[:, :, 0] < surf_lab[0] - 16.0)
    is_leak = rim_band & ((de_surf > 34.0) & (is_green_bg | (lab[:, :, 0] < surf_lab[0] - 32.0)))

    # 호스트 외곽 경계와 연결된 누수 영역만 제거 (타일 자체 어두운 테두리 단절 방지)
    if not is_leak.any():
        return alpha_dewarp
    outside = ~host_b
    outside_dil = cv2.dilate(outside.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
    num_l, lbls, _, _ = cv2.connectedComponentsWithStats(is_leak.astype(np.uint8), connectivity=8)
    clean_alpha = alpha_dewarp.copy()
    for lid in range(1, num_l):
        comp = lbls == lid
        if (comp & outside_dil).any():
            clean_alpha[comp] = 0.0

    # 경계 1px 부드럽게 정리
    clean_alpha = cv2.GaussianBlur(clean_alpha, (3, 3), 0.5)
    return np.clip(clean_alpha, 0.0, 1.0).astype(np.float32)


def _erase_text_strict(
    roi_rgb: np.ndarray,
    comb_txt_u8: np.ndarray,
    obj_mask_u8: np.ndarray,
    material_type: str,
    lama_fn: Callable | None,
    *,
    safe_erode_px: int = 0,
) -> tuple[np.ndarray, bool]:
    """개체 ROI 내부의 텍스트/워터마크를 `erase_text_on_layer` + 잔여 보강으로 100% 제거한다.

    Args:
        roi_rgb: (rh, rw, 3) uint8 RGB ROI.
        comb_txt_u8: (rh, rw) uint8 텍스트+워터마크 합집합 마스크.
        obj_mask_u8: (rh, rw) uint8 개체 마스크.
        material_type: 재질 힌트 (`frosted_glass`, `textured_3d`, `paper_banner` 등).
        lama_fn: 잔상 폴백용 LaMa 콜백 (LaMa 금지 재질에는 절대 호출하지 않음).
        safe_erode_px: > 0이면 개체 외곽 `safe_erode_px`를 보호하는 `M_host_safe`로 텍스트 마스크를 안전 클립.

    Returns:
        `(cleaned_rgb, did_erase)`
    """
    rh, rw = roi_rgb.shape[:2]
    obj_b = obj_mask_u8 > 127
    if not obj_b.any():
        return roi_rgb.copy(), False

    if safe_erode_px > 0:
        ek = safe_erode_px * 2 + 1
        host_safe = cv2.erode(
            obj_mask_u8,
            cv2.getStructuringElement(cv2.MORPH_RECT, (ek, ek)),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ) > 127
        if int(host_safe.sum()) < max(40, int(obj_b.sum() * 0.25)):
            host_safe = obj_b
    else:
        host_safe = obj_b

    txt_in = ((comb_txt_u8 > 127) & host_safe).astype(np.uint8) * 255
    if int((txt_in > 127).sum()) < 1:
        return roi_rgb.copy(), False

    cleaned, meta = erase_text_on_layer(
        roi_rgb,
        txt_in,
        obj_mask_u8,
        material_type=material_type,
        max_side=768,
        max_passes=2,
    )

    resolved_mat = str(meta.get("material", material_type))
    lama_forbidden = (resolved_mat in LAMA_FORBIDDEN_MATERIALS) or (material_type in LAMA_FORBIDDEN_MATERIALS)

    # 잔여 검증 미달 시: LaMa 허용 재질만 안전 클립 내에서 1회 보강
    if (not lama_forbidden) and (
        not bool(meta.get("zero_residual_ok", True)) or int(meta.get("residual_final", 0)) > 0
    ):
        txt_extra = cv2.dilate(txt_in, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
        in_extra = ((txt_extra > 127) & host_safe).astype(np.uint8) * 255
        if int((in_extra > 127).sum()) >= 10:
            cleaned = _call_lama(lama_fn, cleaned, in_extra, max_side=768, feather_ksize=5)

    # 외곽 경계에 걸친 텍스트(safe_erode_px == 0이고 LaMa 허용 재질일 때만) 추가 정리
    if safe_erode_px == 0 and (not lama_forbidden):
        obj_inner = cv2.erode(obj_mask_u8, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))) > 127
        edge_txt = ((obj_b) & (~obj_inner) & (comb_txt_u8 > 127)).astype(np.uint8) * 255
        if int((edge_txt > 127).sum()) >= 12:
            edge_dil = cv2.dilate(edge_txt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            edge_in = ((edge_dil > 127) & obj_b).astype(np.uint8) * 255
            cleaned = _call_lama(lama_fn, cleaned, edge_in, max_side=768, feather_ksize=5)

    return cleaned, True


# =============================================================================
# 1. UI 호스트 정밀 추출 (기울어진 Dewarp-Snap-Rewarp + 수평 UI 추출)
# =============================================================================


def _resolve_dewarp_cv_angle(
    angle_deg: float,
    center_xy: tuple[float, float],
    obb_poly: list[list[float]] | None,
) -> float:
    """OpenCV `getRotationMatrix2D`에 넣을 역회전 각도를 결정한다.

    기본 규약: 화면 y-down 시계방향 `+angle_deg`이므로 역회전(CCW)은 `+angle_deg`.
    `obb_poly`가 주어진 경우 `+angle_deg` vs `-angle_deg` 중 축정렬 바운딩 박스 면적이 더 작은 방향을 검증 선택한다.
    """
    cand_pos = float(angle_deg)
    if not obb_poly or len(obb_poly) < 4:
        return cand_pos

    pts = np.asarray(obb_poly[:4], dtype=np.float32)

    def _aabb_area(cv_ang: float) -> float:
        m = cv2.getRotationMatrix2D(center_xy, cv_ang, 1.0)
        rot = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float32)]) @ m.T
        bw = float(rot[:, 0].max() - rot[:, 0].min())
        bh = float(rot[:, 1].max() - rot[:, 1].min())
        return bw * bh

    area_pos = _aabb_area(cand_pos)
    area_neg = _aabb_area(-cand_pos)
    return cand_pos if area_pos <= area_neg * 1.02 else -cand_pos


def _snap_tilted_tile_4sides(
    maps: dict[str, np.ndarray],
    seed_bbox: tuple[int, int, int, int],
    anchor_bbox: tuple[int, int, int, int],
) -> tuple[int, int, int, int, float]:
    """역회전된 수평 공간에서 기울어진 3D 사각 타일의 4변을 Lab 색차 + Sobel 에지로 정밀 스냅한다."""
    h, w = maps["gray"].shape[:2]
    sx1, sy1, sx2, sy2 = seed_bbox
    tx1, ty1, tx2, ty2 = anchor_bbox
    bw = max(24, sx2 - sx1)
    bh = max(20, sy2 - sy1)

    eh = (maps["de_v"] * 1.15 + maps["sy"] * 0.55 + maps["r_rim"] * 0.65) * maps["txt_weight"]
    ev = (maps["de_h"] * 1.15 + maps["sx"] * 0.55 + maps["r_rim"] * 0.65) * maps["txt_weight"]

    pad_y = max(12, min(28, int(round(bh * 0.22))))
    pad_x = max(12, min(28, int(round(bw * 0.22))))

    mx1 = max(2, sx1 + max(4, int(bw * 0.12)))
    mx2 = min(w - 2, sx2 - max(4, int(bw * 0.12)))
    if mx2 - mx1 < 8:
        mx1, mx2 = max(2, sx1), min(w - 2, sx2)

    def _pick_near(prof: np.ndarray, target_idx: int, min_abs: float = 8.0) -> int | None:
        if len(prof) == 0 or float(prof.max()) < min_abs:
            return None
        # seed 위치(target_idx) 근처에 가중치를 주어 인접 타일 오스냅 방지
        idx_arr = np.arange(len(prof), dtype=np.float32)
        sigma = max(6.0, len(prof) * 0.35)
        w_prior = np.exp(-0.5 * ((idx_arr - float(target_idx)) / sigma) ** 2)
        weighted = prof * (0.45 + 0.55 * w_prior)
        return int(np.argmax(weighted))

    # Top / Bottom 스냅
    ty_s = max(2, sy1 - pad_y)
    ty_e = min(h - 2, min(ty1 - 2, sy1 + pad_y))
    if ty_e > ty_s + 2:
        t_prof = np.mean(eh[ty_s:ty_e, mx1:mx2], axis=1)
        t_off = _pick_near(t_prof, sy1 - ty_s)
        y1 = (ty_s + t_off) if t_off is not None else sy1
    else:
        y1 = sy1

    by_s = max(y1 + 12, max(ty2 + 2, sy2 - pad_y))
    by_e = min(h - 2, sy2 + pad_y)
    if by_e > by_s + 2:
        b_prof = np.mean(eh[by_s:by_e, mx1:mx2], axis=1)
        b_off = _pick_near(b_prof, sy2 - by_s)
        y2 = (by_s + b_off + 1) if b_off is not None else sy2
    else:
        y2 = sy2

    if y2 - y1 < 18:
        y1, y2 = sy1, sy2

    # Left / Right 스냅
    vy1 = max(2, y1 + max(4, int((y2 - y1) * 0.14)))
    vy2 = min(h - 2, y2 - max(4, int((y2 - y1) * 0.14)))
    if vy2 - vy1 < 8:
        vy1, vy2 = max(2, y1), min(h - 2, y2)

    lx_s = max(2, sx1 - pad_x)
    lx_e = min(w - 2, min(tx1 - 2, sx1 + pad_x))
    if lx_e > lx_s + 2:
        l_prof = np.mean(ev[vy1:vy2, lx_s:lx_e], axis=0)
        l_off = _pick_near(l_prof, sx1 - lx_s)
        x1 = (lx_s + l_off) if l_off is not None else sx1
    else:
        x1 = sx1

    rx_s = max(x1 + 12, max(tx2 + 2, sx2 - pad_x))
    rx_e = min(w - 2, sx2 + pad_x)
    if rx_e > rx_s + 2:
        r_prof = np.mean(ev[vy1:vy2, rx_s:rx_e], axis=0)
        r_off = _pick_near(r_prof, sx2 - rx_s)
        x2 = (rx_s + r_off + 1) if r_off is not None else sx2
    else:
        x2 = sx2

    if x2 - x1 < 18:
        x1, x2 = sx1, sx2

    x1, y1, x2, y2 = _clip_xyxy(x1, y1, x2, y2, w, h)
    radius = _estimate_corner_radius(maps, x1, y1, x2, y2, min_r=3, max_r=18, default_r=8.0)
    return x1, y1, x2, y2, radius


def _extract_tilted_ui_host(
    img_rgb: np.ndarray,
    node: dict[str, Any],
    ui_tier: str,
    comb_txt_u8: np.ndarray,
    *,
    lama_fn: Callable | None,
    decontam_fn: Callable | None,
) -> dict[str, Any] | None:
    """기울어진(`|angle_deg| >= 2.0°`) UI 호스트를 Dewarp → Snap+SDF → Safe-Clip Text Erase → Rewarp로 추출한다."""
    h, w = img_rgb.shape[:2]
    angle_deg = float(node.get("angle_deg", 0.0))

    # 중심 및 OBB 크기 산출
    obb_center = node.get("obb_center")
    obb_size = node.get("obb_size")
    obb_poly = node.get("obb_poly")
    bbox = node.get("bbox")

    if obb_center and len(obb_center) >= 2:
        cx, cy = float(obb_center[0]), float(obb_center[1])
    elif obb_poly and len(obb_poly) >= 4:
        pts_p = np.asarray(obb_poly[:4], dtype=np.float32)
        cx, cy = float(pts_p[:, 0].mean()), float(pts_p[:, 1].mean())
    elif bbox and len(bbox) >= 4:
        cx = float(bbox[0]) + 0.5 * float(bbox[2])
        cy = float(bbox[1]) + 0.5 * float(bbox[3])
    else:
        return None

    if obb_size and len(obb_size) >= 2 and obb_size[0] >= 12 and obb_size[1] >= 12:
        ow, oh = float(obb_size[0]), float(obb_size[1])
    elif bbox and len(bbox) >= 4:
        ow, oh = max(24.0, float(bbox[2])), max(18.0, float(bbox[3]))
    else:
        return None

    # 1) 역회전 각도 결정 및 로컬 캔버스 행렬 M_fwd / M_inv 구성
    dewarp_ang = _resolve_dewarp_cv_angle(angle_deg, (cx, cy), obb_poly)
    pad_x = max(72, int(round(ow * 0.25)))
    pad_y = max(56, int(round(oh * 0.45)))
    cw = max(64, int(round(ow)) + pad_x * 2)
    ch = max(48, int(round(oh)) + pad_y * 2)
    cx_loc, cy_loc = cw * 0.5, ch * 0.5

    m_fwd = cv2.getRotationMatrix2D((cx, cy), dewarp_ang, 1.0)
    m_fwd[0, 2] += cx_loc - cx
    m_fwd[1, 2] += cy_loc - cy
    m_inv = cv2.invertAffineTransform(m_fwd)

    # 2) 수평 공간으로 역회전(Dewarp)
    dewarp_rgb = cv2.warpAffine(
        img_rgb, m_fwd, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
    )
    dewarp_valid = (
        cv2.warpAffine(
            np.full((h, w), 255, dtype=np.uint8),
            m_fwd,
            (cw, ch),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 127
    )
    dewarp_txt = cv2.warpAffine(
        comb_txt_u8, m_fwd, (cw, ch), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )

    # 수평 공간의 seed bbox 계산 (obb_poly가 있으면 변환 결과 사용)
    if obb_poly and len(obb_poly) >= 4:
        pts_h = np.hstack([np.asarray(obb_poly[:4], dtype=np.float32), np.ones((4, 1), dtype=np.float32)]) @ m_fwd.T
        sx1, sy1, sx2, sy2 = _clip_xyxy(
            float(pts_h[:, 0].min()), float(pts_h[:, 1].min()), float(pts_h[:, 0].max()), float(pts_h[:, 1].max()), cw, ch
        )
    else:
        sx1, sy1, sx2, sy2 = _clip_xyxy(
            cx_loc - ow * 0.5, cy_loc - oh * 0.5, cx_loc + ow * 0.5, cy_loc + oh * 0.5, cw, ch
        )

    # 수평 공간 텍스트 앵커 bbox
    sub_txt = dewarp_txt[sy1:sy2, sx1:sx2] > 127
    if int(sub_txt.sum()) >= 12:
        ty_s, tx_s = np.where(sub_txt)
        anchor_bbox = _clip_xyxy(
            sx1 + int(tx_s.min()), sy1 + int(ty_s.min()), sx1 + int(tx_s.max()) + 1, sy1 + int(ty_s.max()) + 1, cw, ch
        )
    else:
        anchor_bbox = (sx1, sy1, sx2, sy2)

    # 3) 수평 공간 4변 정밀 스냅 + 해석적 둥근 사각형 SDF 알파 생성
    maps = _compute_edge_and_rim_maps(dewarp_rgb, dewarp_txt)
    if ui_tier in ("ui_glass_bar", "ui_speech_bubble"):
        x1, y1, x2, y2, radius = _snap_glass_box_4sides(
            maps, (sx1, sy1, sx2, sy2), anchor_bbox, is_bubble=(ui_tier == "ui_speech_bubble")
        )
        # 스냅 결과가 seed 대비 과도하게 폭주(배경 침범)하지 않도록 안전 가드
        if (x2 - x1) > (sx2 - sx1) * 1.45 or (y2 - y1) > (sy2 - sy1) * 1.65:
            x1, y1, x2, y2 = sx1, sy1, sx2, sy2
            radius = _estimate_corner_radius(maps, x1, y1, x2, y2, min_r=4, max_r=20, default_r=10.0)
    else:
        x1, y1, x2, y2, radius = _snap_tilted_tile_4sides(maps, (sx1, sy1, sx2, sy2), anchor_bbox)

    alpha_dewarp = _draw_rounded_rect_alpha(ch, cw, x1, y1, x2, y2, radius)
    alpha_dewarp = np.where(dewarp_valid, alpha_dewarp, 0.0).astype(np.float32)
    # 원근 왜곡으로 코너에 끼어든 초록 매트/배경 누수 정밀 제거
    alpha_dewarp = _trim_bg_leak_on_ui_mask(dewarp_rgb, alpha_dewarp, dewarp_txt)
    host_mask_dewarp = (alpha_dewarp >= 0.5).astype(np.uint8) * 255
    if int((host_mask_dewarp > 127).sum()) < 200:
        return None

    # 4) 회전 폴리곤 안전 클립(M_txt_rot & M_host_safe) 내 제로 잔상 텍스트 소거
    #    유리바·3D 타일은 2D 조명 평면 피팅으로 수직 줄무늬·초록 번짐 없이 100% 깨끗하게 제거!
    mat_hint = str(node.get("material_hint") or _UI_TIER_TO_MATERIAL.get(ui_tier, "textured_3d"))
    if ui_tier in ("ui_glass_bar", "ui_speech_bubble"):
        mat_type = "frosted_glass"
        safe_erode = 2
    elif ui_tier == "ui_ribbon":
        mat_type = "paper_banner"
        safe_erode = 2
    else:
        mat_type = mat_hint if mat_hint else "textured_3d"
        safe_erode = 2

    if ui_tier in ("ui_glass_bar", "ui_tile_3d", "ui_speech_bubble"):
        clean_dewarp_rgb, did_erase = _erase_text_on_flat_surface_2d(
            dewarp_rgb,
            dewarp_txt,
            host_mask_dewarp,
            safe_erode_px=safe_erode,
        )
    else:
        clean_dewarp_rgb, did_erase = _erase_text_strict(
            dewarp_rgb,
            dewarp_txt,
            host_mask_dewarp,
            material_type=mat_type,
            lama_fn=lama_fn,
            safe_erode_px=safe_erode,
        )

    # 5) EDT 외곽색 패딩 후 +angle_deg 재회전 (1px AA 경계에서 배경색 침투 0%)
    padded_clean_rgb = _pad_outside_mask_edt(clean_dewarp_rgb, host_mask_dewarp > 127)

    # 원본 좌표계 타이트 ROI 계산
    corners_loc = np.array(
        [[x1 - 2, y1 - 2, 1.0], [x2 + 2, y1 - 2, 1.0], [x2 + 2, y2 + 2, 1.0], [x1 - 2, y2 + 2, 1.0]],
        dtype=np.float32,
    )
    corners_orig = corners_loc @ m_inv.T
    rx1, ry1, rx2, ry2 = _clip_xyxy(
        float(corners_orig[:, 0].min()) - 6,
        float(corners_orig[:, 1].min()) - 6,
        float(corners_orig[:, 0].max()) + 6,
        float(corners_orig[:, 1].max()) + 6,
        w,
        h,
    )
    rw, rh = rx2 - rx1, ry2 - ry1
    if rw < 12 or rh < 12:
        return None

    m_inv_roi = m_inv.copy()
    m_inv_roi[0, 2] -= float(rx1)
    m_inv_roi[1, 2] -= float(ry1)

    rewarp_rgb = cv2.warpAffine(
        padded_clean_rgb, m_inv_roi, (rw, rh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    rewarp_alpha = cv2.warpAffine(
        alpha_dewarp, m_inv_roi, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    rewarp_alpha = np.clip(rewarp_alpha, 0.0, 1.0).astype(np.float32)

    rgba_out = _call_decontam(decontam_fn, rewarp_rgb, rewarp_alpha, alpha_cut=0.05)

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[ry1:ry2, rx1:rx2] = (rgba_out[:, :, 3] >= 128).astype(np.uint8) * 255
    if int((full_mask > 127).sum()) < 200:
        return None

    return {
        "mask": full_mask,
        "precomputed_rgba": rgba_out,
        "precomputed_origin": (int(rx1), int(ry1)),
        "label": str(node.get("semantic_class") or ui_tier),
        "layer_level": int(node.get("layer_level", 3 if ui_tier != "ui_tile_3d" else 2)),
        "layer_tier": ui_tier,
        "material_type": mat_type,
        "score": 0.98,
        "keep_thin": False,
        "has_intentional_white": True,
        "needs_text_inpaint": False,
        "has_text_removed": bool(did_erase),
        "rotation_deg": float(angle_deg),
    }


def _extract_horizontal_ui_fallback(
    img_rgb: np.ndarray,
    node: dict[str, Any],
    ui_tier: str,
    comb_txt_u8: np.ndarray,
    *,
    lama_fn: Callable | None,
    decontam_fn: Callable | None,
) -> dict[str, Any] | None:
    """`ui_card_extractor`가 놓친 수평 UI 호스트에 대한 해석적 둥근 사각형 SDF 폴백 추출기."""
    h, w = img_rgb.shape[:2]
    nb = node.get("bbox")
    if not nb or len(nb) < 4:
        return None
    x1, y1, x2, y2 = _clip_xyxy(nb[0], nb[1], nb[0] + nb[2], nb[1] + nb[3], w, h)
    if (x2 - x1) < 16 or (y2 - y1) < 14:
        return None

    pad = 16
    rx1, ry1, rx2, ry2 = _clip_xyxy(x1 - pad, y1 - pad, x2 + pad, y2 + pad, w, h)
    roi_rgb = img_rgb[ry1:ry2, rx1:rx2].copy()
    roi_txt = comb_txt_u8[ry1:ry2, rx1:rx2]
    rh, rw = roi_rgb.shape[:2]

    maps = _compute_edge_and_rim_maps(roi_rgb, roi_txt)
    lx1, ly1, lx2, ly2 = x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1
    if ui_tier in ("ui_glass_bar", "ui_speech_bubble"):
        sx1, sy1, sx2, sy2, radius = _snap_glass_box_4sides(
            maps, (lx1, ly1, lx2, ly2), (lx1, ly1, lx2, ly2), is_bubble=(ui_tier == "ui_speech_bubble")
        )
    else:
        sx1, sy1, sx2, sy2, radius = _snap_tilted_tile_4sides(maps, (lx1, ly1, lx2, ly2), (lx1, ly1, lx2, ly2))

    alpha_f = _draw_rounded_rect_alpha(rh, rw, sx1, sy1, sx2, sy2, radius)
    roi_mask = (alpha_f >= 0.5).astype(np.uint8) * 255
    if int((roi_mask > 127).sum()) < 200:
        return None

    mat_type = str(node.get("material_hint") or _UI_TIER_TO_MATERIAL.get(ui_tier, "textured_3d"))
    if ui_tier in ("ui_glass_bar", "ui_speech_bubble"):
        mat_type = "frosted_glass"

    if ui_tier in ("ui_glass_bar", "ui_tile_3d", "ui_speech_bubble"):
        clean_rgb, did_erase = _erase_text_on_flat_surface_2d(
            roi_rgb, roi_txt, roi_mask, safe_erode_px=4
        )
    else:
        clean_rgb, did_erase = _erase_text_strict(
            roi_rgb, roi_txt, roi_mask, material_type=mat_type, lama_fn=lama_fn, safe_erode_px=4
        )
    rgba_out = _call_decontam(decontam_fn, clean_rgb, alpha_f, alpha_cut=0.06)

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[ry1:ry2, rx1:rx2] = (rgba_out[:, :, 3] >= 128).astype(np.uint8) * 255

    return {
        "mask": full_mask,
        "precomputed_rgba": rgba_out,
        "precomputed_origin": (int(rx1), int(ry1)),
        "label": str(node.get("semantic_class") or ui_tier),
        "layer_level": int(node.get("layer_level", 3 if ui_tier != "ui_tile_3d" else 2)),
        "layer_tier": ui_tier,
        "material_type": mat_type,
        "score": 0.94,
        "keep_thin": False,
        "has_intentional_white": True,
        "needs_text_inpaint": False,
        "has_text_removed": bool(did_erase),
        "rotation_deg": 0.0,
    }


def _extract_all_ui_hosts(
    img_rgb: np.ndarray,
    graph_res: dict[str, Any],
    solid_text_mask: np.ndarray,
    comb_txt_u8: np.ndarray,
    fastsam_raw: list[tuple[np.ndarray, float]],
    *,
    lama_fn: Callable | None,
    decontam_fn: Callable | None,
) -> list[dict[str, Any]]:
    """`graph_res["nodes"]`의 UI 호스트들을 기울기(|angle_deg| >= 2.0°) 여부에 따라 정밀 추출한다."""
    h, w = img_rgb.shape[:2]
    nodes = graph_res.get("nodes") or []
    synced_texts = graph_res.get("synced_texts") or []

    ui_items: list[dict[str, Any]] = []
    horiz_nodes: list[tuple[dict[str, Any], str]] = []

    for idx, node in enumerate(nodes):
        ui_tier = _node_to_ui_tier(node)
        if ui_tier is None:
            continue
        angle_deg = float(node.get("angle_deg", 0.0))
        if abs(angle_deg) >= 2.0:
            res = _extract_tilted_ui_host(
                img_rgb, node, ui_tier, comb_txt_u8, lama_fn=lama_fn, decontam_fn=decontam_fn
            )
            if res is not None:
                ui_items.append(res)
            else:
                horiz_nodes.append((node, ui_tier))
        else:
            horiz_nodes.append((node, ui_tier))

    if not horiz_nodes:
        return ui_items

    # 수평 UI 호스트: 기존 ui_card_extractor.extract_ui_cards 활용 + 미추출 노드 폴백
    sg_compat_nodes: list[dict[str, Any]] = []
    id_to_meta: dict[str, tuple[dict[str, Any], str]] = {}
    for idx, (node, ui_tier) in enumerate(horiz_nodes):
        nid = str(node.get("id") or f"v7_ui_{idx}")
        id_to_meta[nid] = (node, ui_tier)
        sg_compat_nodes.append(
            {
                "id": nid,
                "kind": ui_tier,
                "semantic_type": ui_tier,
                "bbox": node.get("bbox"),
                "attrs": {
                    "text_indices": node.get("text_indices") or [],
                    "needs_amodal": bool(node.get("needs_amodal", False)),
                },
            }
        )

    sg_compat = {"nodes": sg_compat_nodes, "edges": graph_res.get("edges") or []}
    extracted_raw: list[dict[str, Any]] = []
    try:
        extracted_raw = extract_ui_cards(
            img_rgb,
            sg_compat,
            solid_text_mask,
            fastsam_raw=fastsam_raw,
            texts=synced_texts if synced_texts else None,
        )
    except Exception as exc:
        logger.warning("v7 수평 UI extract_ui_cards 실패(폴백 전환): %s", exc)
        extracted_raw = []

    covered_ids: set[str] = set()
    for raw_it in extracted_raw:
        nid = str(raw_it.get("node_id") or "")
        if nid:
            covered_ids.add(nid)
        mask_u8 = _normalize_mask_u8(raw_it.get("mask"), h, w)
        ys, xs = np.where(mask_u8 > 127)
        if len(xs) < 200:
            continue

        pad = 16
        rx1, ry1, rx2, ry2 = _clip_xyxy(
            int(xs.min()) - pad, int(ys.min()) - pad, int(xs.max()) + pad + 1, int(ys.max()) + pad + 1, w, h
        )
        src_rgb = raw_it.get("source_rgb")
        if src_rgb is None or src_rgb.shape[:2] != (h, w):
            src_rgb = img_rgb
        roi_rgb = src_rgb[ry1:ry2, rx1:rx2].copy()
        roi_mask = mask_u8[ry1:ry2, rx1:rx2]
        roi_txt = comb_txt_u8[ry1:ry2, rx1:rx2]

        ui_tier = str(raw_it.get("layer_tier") or "ui_tile_3d")
        mat_type = str(raw_it.get("material_type") or _UI_TIER_TO_MATERIAL.get(ui_tier, "textured_3d"))
        if ui_tier in ("ui_glass_bar", "ui_tile_3d", "ui_speech_bubble"):
            clean_rgb, did_erase = _erase_text_on_flat_surface_2d(
                roi_rgb,
                roi_txt,
                roi_mask,
                safe_erode_px=4 if ui_tier in ("ui_glass_bar", "ui_speech_bubble") else 3,
            )
        else:
            clean_rgb, did_erase = _erase_text_strict(
                roi_rgb,
                roi_txt,
                roi_mask,
                material_type=mat_type,
                lama_fn=lama_fn,
                safe_erode_px=4 if ui_tier in ("ui_glass_bar", "ui_speech_bubble") else 0,
            )

        alpha_full = raw_it.get("alpha_f")
        if alpha_full is not None and alpha_full.shape[:2] == (h, w):
            roi_alpha = alpha_full[ry1:ry2, rx1:rx2].astype(np.float32)
        else:
            roi_alpha = cv2.GaussianBlur(roi_mask.astype(np.float32) / 255.0, (3, 3), 0.5)

        rgba_out = _call_decontam(decontam_fn, clean_rgb, roi_alpha, alpha_cut=0.06)
        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[ry1:ry2, rx1:rx2] = (rgba_out[:, :, 3] >= 128).astype(np.uint8) * 255
        if int((full_mask > 127).sum()) < 200:
            continue

        orig_node = id_to_meta.get(nid, ({}, ui_tier))[0]
        ui_items.append(
            {
                "mask": full_mask,
                "precomputed_rgba": rgba_out,
                "precomputed_origin": (int(rx1), int(ry1)),
                "label": str(orig_node.get("semantic_class") or raw_it.get("label") or ui_tier),
                "layer_level": int(orig_node.get("layer_level", raw_it.get("layer_level", 3))),
                "layer_tier": ui_tier,
                "material_type": mat_type,
                "score": 0.96,
                "keep_thin": False,
                "has_intentional_white": True,
                "needs_text_inpaint": False,
                "has_text_removed": bool(did_erase),
                "rotation_deg": 0.0,
            }
        )

    # `extract_ui_cards`가 놓친 수평 UI 노드 폴백
    for nid, (node, ui_tier) in id_to_meta.items():
        if nid in covered_ids:
            continue
        fb = _extract_horizontal_ui_fallback(
            img_rgb, node, ui_tier, comb_txt_u8, lama_fn=lama_fn, decontam_fn=decontam_fn
        )
        if fb is not None:
            ui_items.append(fb)

    return ui_items


# =============================================================================
# 2. 외곽 소품 포함 전 사물 개별 인스턴스 분리 (1사물 = 1PNG)
# =============================================================================


def _estimate_bg_lab_references(
    lab_img: np.ndarray,
    isnet_prob: np.ndarray | None,
    m_ui: np.ndarray,
    bg_boundary_info: dict[str, Any] | None,
) -> dict[str, Any]:
    """배경(벽면/책상/매트) 대표 Lab 색상을 추정한다 (거대 배경 평면 필터링 전용)."""
    h, w = lab_img.shape[:2]
    y_horizon = None
    if isinstance(bg_boundary_info, dict) and bg_boundary_info.get("y_horizon") is not None:
        try:
            y_horizon = int(np.clip(int(bg_boundary_info["y_horizon"]), int(h * 0.10), int(h * 0.90)))
        except Exception:
            y_horizon = None

    if isnet_prob is not None and isnet_prob.shape[:2] == (h, w):
        bg_seed = (isnet_prob < 0.25) & (~m_ui)
    else:
        bg_seed = ~m_ui

    if int(bg_seed.sum()) < 200:
        bg_seed = ~m_ui

    global_lab = np.median(lab_img[bg_seed], axis=0) if bg_seed.any() else np.array([128.0, 128.0, 128.0], dtype=np.float32)

    refs: list[np.ndarray] = [global_lab]
    if y_horizon is not None:
        top_bg = bg_seed.copy()
        top_bg[y_horizon:, :] = False
        bot_bg = bg_seed.copy()
        bot_bg[:y_horizon, :] = False
        if int(top_bg.sum()) >= 120:
            refs.append(np.median(lab_img[top_bg], axis=0))
        if int(bot_bg.sum()) >= 120:
            refs.append(np.median(lab_img[bot_bg], axis=0))
    else:
        # 상단/하단 배경 분할 참조
        mid_y = h // 2
        top_bg = bg_seed.copy()
        top_bg[mid_y:, :] = False
        bot_bg = bg_seed.copy()
        bot_bg[:mid_y, :] = False
        if int(top_bg.sum()) >= 120:
            refs.append(np.median(lab_img[top_bg], axis=0))
        if int(bot_bg.sum()) >= 120:
            refs.append(np.median(lab_img[bot_bg], axis=0))

    return {"refs": refs, "y_horizon": y_horizon}


def _min_de_to_bg(lab_med: np.ndarray, bg_refs: dict[str, Any]) -> float:
    refs = bg_refs.get("refs") or []
    if not refs:
        return 999.0
    return float(min(np.linalg.norm(lab_med - r) for r in refs))


def _filter_fastsam_candidates(
    img_rgb: np.ndarray,
    fastsam_raw: list[tuple[np.ndarray, float]],
    graph_res: dict[str, Any],
    m_ui: np.ndarray,
    solid_text_mask: np.ndarray,
    isnet_prob: np.ndarray | None,
    bg_refs: dict[str, Any],
) -> list[dict[str, Any]]:
    """외곽 위치 컷오프 없이 배경 책상/벽면/매트 거대 조각만 필터링하여 후보 인스턴스를 수집한다."""
    h, w = img_rgb.shape[:2]
    img_area = float(h * w)
    min_area = max(180, int(img_area * 0.00018))

    lab_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    edges = (cv2.Canny(gray_img, 50, 140) > 0).astype(np.float32)
    txt_b = solid_text_mask > 127

    candidates: list[dict[str, Any]] = []

    def _try_add(raw_m: np.ndarray, score: float, source_tag: str = "fastsam") -> None:
        m_u8 = _normalize_mask_u8(raw_m, h, w)
        m_b = m_u8 > 127
        raw_area = int(m_b.sum())
        if raw_area < min_area:
            return

        # UI 호스트와 70% 이상 겹치는 마스크는 이미 UI 단계에서 추출되었으므로 스킵
        ui_ov = int((m_b & m_ui).sum())
        if ui_ov / float(raw_area) >= 0.70:
            return

        # UI 호스트 영역은 차감
        clean_b = m_b & (~m_ui)
        clean_area = int(clean_b.sum())
        if clean_area < min_area:
            return

        clean_ratio = clean_area / img_area
        # 1) 거대 배경 평면 컷오프
        if clean_ratio > 0.34:
            return

        # 순수 텍스트 블록 위 FastSAM 파편 제외
        txt_ov = int((clean_b & txt_b).sum()) / float(clean_area)
        if txt_ov > 0.75:
            return

        ys, xs = np.where(clean_b)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8:
            return

        isnet_mean = (
            float(isnet_prob[clean_b].mean())
            if (isnet_prob is not None and isnet_prob.shape[:2] == (h, w))
            else 0.50
        )
        lab_med = np.median(lab_img[clean_b], axis=0)
        de_bg = _min_de_to_bg(lab_med, bg_refs)
        edge_dens = float(edges[clean_b].mean())

        # 2) 저현저·저색차·저에지 배경 조각 필터
        if isnet_mean < 0.22 and de_bg < 16.0 and edge_dens < 0.025:
            return

        # 3) 경계 접촉 거대 평면(벽면/책상/매트 띠) 필터 — 외곽 소품(화분/램프/실타래)은 절대 차단하지 않음!
        touches_border = (x1 <= 3) or (y1 <= 3) or (x2 >= w - 3) or (y2 >= h - 3)
        if touches_border and (bw / float(w) > 0.55) and isnet_mean < 0.40:
            return

        candidates.append(
            {
                "mask_b": clean_b,
                "area": clean_area,
                "bbox": (x1, y1, x2, y2),
                "score": float(score),
                "isnet_mean": isnet_mean,
                "edge_dens": edge_dens,
                "source": source_tag,
            }
        )

    for m_u8, conf in fastsam_raw or []:
        _try_add(m_u8, float(conf), source_tag="fastsam")

    # 그래프의 비-UI 개체 노드(potted_plant, desk_lamp, diorama_map, diorama_prop 등)도 후보 풀에 합류
    for node in graph_res.get("nodes") or []:
        if _node_to_ui_tier(node) is not None:
            continue
        if isinstance(node.get("mask"), np.ndarray):
            _try_add(node["mask"], 0.88, source_tag="graph_node")

    return candidates


def _mask_iou(m1: np.ndarray, m2: np.ndarray, a1: int, a2: int) -> float:
    inter = int((m1 & m2).sum())
    if inter == 0:
        return 0.0
    union = a1 + a2 - inter
    return inter / float(max(1, union))


def _atomic_first_nms(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Atomic-First NMS: 비중복(`IoU < 0.15`) 하위 마스크 2개 이상이 62% 이상 커버하는 거대 마스크를 폐기한다."""
    n = len(candidates)
    if n <= 1:
        return list(candidates)

    # 면적 내림차순 정렬
    ordered = sorted(candidates, key=lambda c: c["area"], reverse=True)
    is_composite = [False] * len(ordered)

    for i, big in enumerate(ordered):
        big_m = big["mask_b"]
        big_a = big["area"]
        bx1, by1, bx2, by2 = big["bbox"]

        # big 내부에 72% 이상 포함되는 하위 마스크들 탐색
        children: list[int] = []
        for j in range(i + 1, len(ordered)):
            sub = ordered[j]
            if sub["area"] >= big_a * 0.85:
                continue
            sx1, sy1, sx2, sy2 = sub["bbox"]
            # 빠른 bbox 교차 체크
            if sx2 <= bx1 or sx1 >= bx2 or sy2 <= by1 or sy1 >= by2:
                continue
            inter = int((big_m & sub["mask_b"]).sum())
            if inter / float(max(1, sub["area"])) >= 0.72:
                children.append(j)

        if len(children) < 2:
            continue

        # 서로 비중복(IoU < 0.15)인 하위 마스크 집합을 그리디 선택
        selected_subs: list[int] = []
        for j in children:
            sub_j = ordered[j]
            ok = True
            for k in selected_subs:
                sub_k = ordered[k]
                if _mask_iou(sub_j["mask_b"], sub_k["mask_b"], sub_j["area"], sub_k["area"]) >= 0.15:
                    ok = False
                    break
            if ok:
                selected_subs.append(j)

        if len(selected_subs) >= 2:
            union_sub = np.zeros_like(big_m, dtype=bool)
            for k in selected_subs:
                union_sub |= ordered[k]["mask_b"]
            cover_ratio = int((union_sub & big_m).sum()) / float(max(1, big_a))
            if cover_ratio >= 0.62:
                is_composite[i] = True

    atomic = [c for idx, c in enumerate(ordered) if not is_composite[idx]]

    # 근접 중복(동일 사물 중복 마스크) NMS: 점수 + 현저도 우선
    atomic.sort(key=lambda c: (c["score"] * 0.6 + c["isnet_mean"] * 0.4, c["area"]), reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in atomic:
        dup = False
        cx1, cy1, cx2, cy2 = cand["bbox"]
        for k in kept:
            kx1, ky1, kx2, ky2 = k["bbox"]
            if cx2 <= kx1 or cx1 >= kx2 or cy2 <= ky1 or cy1 >= ky2:
                continue
            inter = int((cand["mask_b"] & k["mask_b"]).sum())
            if inter == 0:
                continue
            iou = inter / float(max(1, cand["area"] + k["area"] - inter))
            contain_small = inter / float(max(1, min(cand["area"], k["area"])))
            if iou >= 0.55 or (contain_small >= 0.88 and min(cand["area"], k["area"]) >= 0.55 * max(cand["area"], k["area"])):
                dup = True
                break
        if not dup:
            kept.append(cand)

    return kept


def _split_single_mask_watershed(
    mask_b: np.ndarray,
    bbox: tuple[int, int, int, int],
    img_rgb: np.ndarray,
    min_area: int,
) -> list[np.ndarray]:
    """Distance Transform + 목(neck) 검사(`<= 0.55 * min(p1, p2)`) + Marker Watershed로 뭉친 인접 사물을 분할한다."""
    x1, y1, x2, y2 = bbox
    h, w = mask_b.shape[:2]
    pad = 4
    rx1, ry1, rx2, ry2 = _clip_xyxy(x1 - pad, y1 - pad, x2 + pad, y2 + pad, w, h)
    roi_m = mask_b[ry1:ry2, rx1:rx2]
    rh, rw = roi_m.shape[:2]
    total_area = int(roi_m.sum())
    if total_area < max(1200, min_area * 3) or min(rh, rw) < 28:
        return [mask_b]

    dist = cv2.distanceTransform(roi_m.astype(np.uint8) * 255, cv2.DIST_L2, 5).astype(np.float32)
    dist_s = cv2.GaussianBlur(dist, (0, 0), sigmaX=2.0, sigmaY=2.0)
    d_max = float(dist_s.max())
    if d_max < 12.0:
        return [mask_b]

    # 로컬 피크 탐색
    win = max(15, int(min(rh, rw) * 0.18) | 1)
    local_max = (dist_s == ndimage.maximum_filter(dist_s, size=win)) & roi_m & (dist_s >= max(10.0, d_max * 0.35))
    py, px = np.where(local_max)
    if len(px) < 2:
        return [mask_b]

    # 피크 값 내림차순 정렬 후 근접 피크 병합
    peak_pts = sorted(
        [(int(px[i]), int(py[i]), float(dist_s[py[i], px[i]])) for i in range(len(px))],
        key=lambda t: t[2],
        reverse=True,
    )
    min_dist = max(16.0, min(rh, rw) * 0.22)
    filtered_peaks: list[tuple[int, int, float]] = []
    for p in peak_pts:
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) >= min_dist for q in filtered_peaks):
            filtered_peaks.append(p)
        if len(filtered_peaks) >= 6:
            break

    if len(filtered_peaks) < 2:
        return [mask_b]

    # 목(neck) 폭 검사: 직선 경로상의 최소 거리값 <= 0.55 * min(v1, v2)인 피크 쌍만 분리 마커로 인정
    valid_peaks: list[tuple[int, int, float]] = [filtered_peaks[0]]
    for cand_p in filtered_peaks[1:]:
        is_separated = True
        for ref_p in valid_peaks:
            steps = max(16, int(np.hypot(cand_p[0] - ref_p[0], cand_p[1] - ref_p[1])) + 1)
            xs_l = np.clip(np.round(np.linspace(ref_p[0], cand_p[0], steps)).astype(np.int32), 0, rw - 1)
            ys_l = np.clip(np.round(np.linspace(ref_p[1], cand_p[1], steps)).astype(np.int32), 0, rh - 1)
            neck_val = float(dist_s[ys_l, xs_l].min())
            if neck_val > 0.55 * min(ref_p[2], cand_p[2]):
                is_separated = False
                break
        if is_separated:
            valid_peaks.append(cand_p)

    if len(valid_peaks) < 2:
        return [mask_b]

    # Marker Watershed 실행
    markers = np.zeros((rh, rw), dtype=np.int32)
    bg_label = len(valid_peaks) + 1
    markers[~roi_m] = bg_label
    for idx_p, (px_i, py_i, pv_i) in enumerate(valid_peaks, start=1):
        rad = max(3, int(round(pv_i * 0.30)))
        cv2.circle(markers, (px_i, py_i), rad, idx_p, thickness=-1)

    # -dist_s 기반 3채널 지형 이미지 (RGB 에지를 약하게 보강)
    inv_d = np.clip(255.0 * (1.0 - dist_s / max(1e-4, d_max)), 0, 255).astype(np.uint8)
    roi_gray = cv2.cvtColor(img_rgb[ry1:ry2, rx1:rx2], cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3))
    grad_u8 = np.clip(grad * 0.4, 0, 255).astype(np.uint8)
    topo = np.clip(inv_d.astype(np.float32) * 0.78 + grad_u8.astype(np.float32) * 0.22, 0, 255).astype(np.uint8)
    ws_img = cv2.merge([topo, topo, topo])

    cv2.watershed(ws_img, markers)

    split_masks: list[np.ndarray] = []
    for idx_p in range(1, len(valid_peaks) + 1):
        sub_roi = (markers == idx_p) & roi_m
        sub_area = int(sub_roi.sum())
        if sub_area < max(min_area, int(total_area * 0.12)):
            continue
        full_sub = np.zeros((h, w), dtype=bool)
        full_sub[ry1:ry2, rx1:rx2] = sub_roi
        split_masks.append(full_sub)

    if len(split_masks) < 2:
        return [mask_b]
    return split_masks


def _watershed_split_merged_instances(
    candidates: list[dict[str, Any]],
    img_rgb: np.ndarray,
    min_area: int,
) -> list[dict[str, Any]]:
    """후보 마스크들에 Distance Transform + Marker Watershed 2차 분할을 적용한다."""
    out: list[dict[str, Any]] = []
    for c in candidates:
        pieces = _split_single_mask_watershed(c["mask_b"], c["bbox"], img_rgb, min_area)
        if len(pieces) == 1:
            out.append(c)
        else:
            for pm in pieces:
                ys, xs = np.where(pm)
                if len(xs) < min_area:
                    continue
                out.append(
                    {
                        "mask_b": pm,
                        "area": int(len(xs)),
                        "bbox": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                        "score": c["score"],
                        "isnet_mean": c["isnet_mean"],
                        "edge_dens": c["edge_dens"],
                        "source": c["source"] + "_ws",
                    }
                )
    return out


def _part_whole_merge(
    instances: list[dict[str, Any]],
    h: int,
    w: int,
) -> list[dict[str, Any]]:
    """Part-Whole 전용 결합 (`dil_k = 5x5`):
    - 수직 적층 지지 부품(화분 + 식물, 램프 갓 + 기둥 + 받침대: X-overlap >= 0.45, 상하 접촉) 결합
    - 대형 기저 내부/상단 부착 소형 부품(한반도 지도 + 위 빨간 깃발들: area_small < 0.15 * area_large, 접촉 또는 상단 25px 이내) 결합
    - 물리적 분리 개체(제주도 vs 한반도) 및 나란히 붙은 형제 화분끼리는 절대 병합 금지!
    """
    n = len(instances)
    if n <= 1:
        return list(instances)

    img_area = float(h * w)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    dil5_list = [cv2.dilate(inst["mask_b"].astype(np.uint8) * 255, k5, iterations=1) > 127 for inst in instances]

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _can_merge(i: int, j: int) -> bool:
        a_i, a_j = instances[i]["area"], instances[j]["area"]
        if (a_i + a_j) / img_area > 0.38:
            return False

        x1_i, y1_i, x2_i, y2_i = instances[i]["bbox"]
        x1_j, y1_j, x2_j, y2_j = instances[j]["bbox"]
        w_i, h_i = max(1, x2_i - x1_i), max(1, y2_i - y1_i)
        w_j, h_j = max(1, x2_j - x1_j), max(1, y2_j - y1_j)

        # 빠른 거리 프루닝
        if (x2_i + 12 < x1_j) or (x2_j + 12 < x1_i) or (y2_i + 28 < y1_j) or (y2_j + 28 < y1_i):
            return False

        # 접촉 여부 (dil_k = 5x5)
        touching = bool((dil5_list[i] & instances[j]["mask_b"]).any() or (dil5_list[j] & instances[i]["mask_b"]).any())

        x_ov = max(0, min(x2_i, x2_j) - max(x1_i, x1_j))
        y_ov = max(0, min(y2_i, y2_j) - max(y1_i, y1_j))
        x_ov_r = x_ov / float(min(w_i, w_j))
        y_ov_r = y_ov / float(min(h_i, h_j))

        # Rule A: 수직 적층 지지 부품 (화분 + 식물, 램프 갓 + 기둥 + 받침대)
        if touching and x_ov_r >= 0.45:
            cy_i = 0.5 * (y1_i + y2_i)
            cy_j = 0.5 * (y1_j + y2_j)
            cx_i = 0.5 * (x1_i + x2_i)
            cx_j = 0.5 * (x1_j + x2_j)

            # 나란히 붙은 형제(수평 인접 + 세로 대부분 겹침) 엄격 차단!
            if y_ov_r <= 0.65 and abs(cx_i - cx_j) <= 0.55 * max(w_i, w_j):
                if cy_i < cy_j:
                    top_y1, top_y2, bot_y1, bot_y2, bot_h = y1_i, y2_i, y1_j, y2_j, h_j
                else:
                    top_y1, top_y2, bot_y1, bot_y2, bot_h = y1_j, y2_j, y1_i, y2_i, h_i
                if top_y1 < bot_y1 and top_y2 <= bot_y2 + 0.18 * bot_h:
                    return True

        # Rule B: 대형 기저 개체 내부/상단 부착 소형 부품 (한반도 지도 + 위 빨간 깃발들)
        small_idx, large_idx = (i, j) if a_i < a_j else (j, i)
        a_s, a_l = instances[small_idx]["area"], instances[large_idx]["area"]
        if a_s < 0.15 * a_l:
            sx1, sy1, sx2, sy2 = instances[small_idx]["bbox"]
            lx1, ly1, lx2, ly2 = instances[large_idx]["bbox"]
            if touching:
                # 접촉하고 있고 대형 개체의 가로 범위와 상당 부분 겹치면 부착 부품으로 통합
                if x_ov_r >= 0.35:
                    return True
            else:
                # 비접촉이지만 대형 기저의 가로 범위 안쪽이고 상단 25px 이내에 위치한 깃발/장식만 통합
                # (주의: 제주도는 한반도 아래쪽(sy1 > ly2)에 있으므로 절대 병합되지 않음!)
                if sx1 >= lx1 - 8 and sx2 <= lx2 + 8 and sy2 <= ly2:
                    # small의 가로 범위 내에서 large 마스크의 최상단 y를 실측하여 수직 간격 <= 25px 검증
                    col_l = max(0, sx1)
                    col_r = min(w, sx2)
                    if col_r > col_l:
                        sub_large = instances[large_idx]["mask_b"][:, col_l:col_r]
                        ys_col = np.where(sub_large.any(axis=1))[0]
                        if len(ys_col) > 0:
                            top_large_y = int(ys_col.min())
                            gap_above = top_large_y - sy2
                            if -15 <= gap_above <= 25:
                                return True

        return False

    for i in range(n):
        for j in range(i + 1, n):
            ri, rj = _find(i), _find(j)
            if ri == rj:
                continue
            if _can_merge(i, j):
                parent[rj] = ri

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)

    merged: list[dict[str, Any]] = []
    for idxs in groups.values():
        if len(idxs) == 1:
            merged.append(instances[idxs[0]])
            continue
        union_m = np.zeros((h, w), dtype=bool)
        best_sc = 0.0
        best_isnet = 0.0
        best_edge = 0.0
        for k in idxs:
            union_m |= instances[k]["mask_b"]
            best_sc = max(best_sc, instances[k]["score"])
            best_isnet = max(best_isnet, instances[k]["isnet_mean"])
            best_edge = max(best_edge, instances[k]["edge_dens"])
        ys, xs = np.where(union_m)
        if len(xs) == 0:
            continue
        merged.append(
            {
                "mask_b": union_m,
                "area": int(len(xs)),
                "bbox": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                "score": best_sc,
                "isnet_mean": best_isnet,
                "edge_dens": best_edge,
                "source": "merged_pw",
            }
        )

    return merged


def _recover_outer_prop_hints(
    img_rgb: np.ndarray,
    outer_prop_hints: list[list[int]] | None,
    existing_instances: list[dict[str, Any]],
    m_ui: np.ndarray,
    birefnet_fn: Callable | None,
    bg_refs: dict[str, Any],
    global_biref: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """`graph_res["outer_prop_hints"]` 중 FastSAM이 놓친 외곽 소품(실타래·조각도/핀셋·상단 화분 등)을 전역 BiRefNet 슬라이스로 회수한다."""
    if not outer_prop_hints or (global_biref is None and birefnet_fn is None):
        return []

    h, w = img_rgb.shape[:2]
    img_area = float(h * w)
    min_area = max(180, int(img_area * 0.00018))
    lab_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    existing_union = m_ui.copy()
    for inst in existing_instances:
        existing_union |= inst["mask_b"]

    # 면적이 큰 유효 외곽 힌트 상위 14개만 처리 (미세 파편 과다 루프 방지)
    valid_hints = [
        hnt for hnt in outer_prop_hints
        if hnt and len(hnt) >= 4 and float(hnt[2]) >= 12 and float(hnt[3]) >= 12 and (float(hnt[2]) * float(hnt[3])) >= 900
    ]
    valid_hints.sort(key=lambda hnt: float(hnt[2]) * float(hnt[3]), reverse=True)
    valid_hints = valid_hints[:14]

    recovered: list[dict[str, Any]] = []
    for hint in valid_hints:
        hx, hy, hw, hh = [float(v) for v in hint[:4]]
        hx1, hy1, hx2, hy2 = _clip_xyxy(hx, hy, hx + hw, hy + hh, w, h)
        hint_area = max(1, (hx2 - hx1) * (hy2 - hy1))

        # 이미 기존 인스턴스나 UI가 35% 이상 커버하고 있으면 스킵
        cov = int(existing_union[hy1:hy2, hx1:hx2].sum()) / float(hint_area)
        if cov >= 0.35:
            continue

        pad = 28
        rx1, ry1, rx2, ry2 = _clip_xyxy(hx1 - pad, hy1 - pad, hx2 + pad, hy2 + pad, w, h)
        if global_biref is not None:
            b_a = global_biref[ry1:ry2, rx1:rx2]
        else:
            b_a = _call_birefnet(birefnet_fn, img_rgb, (rx1, ry1, rx2, ry2))
        if b_a is None:
            continue

        # 힌트 영역(+10px 여유) 내부로 게이팅하고 기존 개체/UI 제외
        hint_gate = np.zeros((ry2 - ry1, rx2 - rx1), dtype=bool)
        gh_x1 = max(0, hx1 - rx1 - 10)
        gh_y1 = max(0, hy1 - ry1 - 10)
        gh_x2 = min(rx2 - rx1, hx2 - rx1 + 10)
        gh_y2 = min(ry2 - ry1, hy2 - ry1 + 10)
        hint_gate[gh_y1:gh_y2, gh_x1:gh_x2] = True
        hint_gate &= ~existing_union[ry1:ry2, rx1:rx2]

        fg_bin = (b_a >= 0.45) & hint_gate
        if int(fg_bin.sum()) < min_area:
            continue

        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(fg_bin.astype(np.uint8), connectivity=8)
        for lbl in range(1, num_l):
            ca = int(stats[lbl, cv2.CC_STAT_AREA])
            if ca < min_area or (ca / img_area) > 0.25:
                continue
            comp = labels == lbl
            full_m = np.zeros((h, w), dtype=bool)
            full_m[ry1:ry2, rx1:rx2] = comp
            # 배경 평면 색차 검증
            lab_med = np.median(lab_img[full_m], axis=0)
            if _min_de_to_bg(lab_med, bg_refs) < 12.0 and float(b_a[comp].mean()) < 0.65:
                continue
            ys, xs = np.where(full_m)
            recovered.append(
                {
                    "mask_b": full_m,
                    "area": ca,
                    "bbox": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                    "score": float(b_a[comp].mean()),
                    "isnet_mean": float(b_a[comp].mean()),
                    "edge_dens": 0.04,
                    "source": "outer_hint",
                }
            )
            existing_union |= full_m

    return recovered


def _match_semantic_node_meta(
    mask_b: np.ndarray,
    prop_nodes: list[dict[str, Any]],
    h: int,
    w: int,
) -> tuple[str, str, int]:
    """추출된 사물 마스크에 가장 잘 일치하는 `graph_res["nodes"]` 메타(label, layer_tier, layer_level)를 매핑한다."""
    best_iou = 0.0
    best_node: dict[str, Any] | None = None
    m_area = int(mask_b.sum())

    for node in prop_nodes:
        nm_b = _node_mask_u8(node, h, w) > 127
        na = int(nm_b.sum())
        if na < 20:
            continue
        inter = int((mask_b & nm_b).sum())
        if inter == 0:
            continue
        iou = inter / float(max(1, m_area + na - inter))
        if iou > best_iou:
            best_iou = iou
            best_node = node

    if best_node is not None and best_iou >= 0.30:
        label = str(best_node.get("semantic_class") or "diorama_prop")
        tier = str(best_node.get("layer_tier") or "diorama_prop")
        if tier not in _VALID_PROP_TIERS:
            tier = "diorama_prop"
        level = int(best_node.get("layer_level", 2))
        return label, tier, level

    return "diorama_prop", "diorama_prop", 2


def _extract_prop_instances_competitive(
    img_rgb: np.ndarray,
    instances: list[dict[str, Any]],
    prop_nodes: list[dict[str, Any]],
    m_ui: np.ndarray,
    comb_txt_u8: np.ndarray,
    *,
    lama_fn: Callable | None,
    birefnet_fn: Callable | None,
    decontam_fn: Callable | None,
    global_biref: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """경쟁적 BiRefNet ROI 매팅(`inst_dil=11x11`, `~other_cores`, `~m_ui`) + 텍스트 소거 + 할로 제거."""
    h, w = img_rgb.shape[:2]
    n = len(instances)
    if n == 0:
        return []

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    edges = (cv2.Canny(gray, 50, 140) > 0).astype(np.float32)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    # 타 인스턴스 침범(bleeding) 차단용 코어 마스크 사전 계산
    cores: list[np.ndarray] = []
    for inst in instances:
        er = cv2.erode(inst["mask_b"].astype(np.uint8) * 255, k3, iterations=1) > 127
        cores.append(er if int(er.sum()) >= 60 else inst["mask_b"])

    # 전체 코어 카운트 맵으로 O(1)에 other_cores 추출
    core_count = np.zeros((h, w), dtype=np.int16)
    for c in cores:
        core_count += c.astype(np.int16)

    prop_items: list[dict[str, Any]] = []
    min_final_area = max(380, int(h * w * 0.00038))

    for i, inst in enumerate(instances):
        m_b = inst["mask_b"]
        x1, y1, x2, y2 = inst["bbox"]
        pad = 36
        rx1, ry1, rx2, ry2 = _clip_xyxy(x1 - pad, y1 - pad, x2 + pad, y2 + pad, w, h)

        roi_rgb = img_rgb[ry1:ry2, rx1:rx2].copy()
        roi_inst = m_b[ry1:ry2, rx1:rx2]
        roi_other_cores = (core_count[ry1:ry2, rx1:rx2] - cores[i][ry1:ry2, rx1:rx2].astype(np.int16)) > 0
        roi_ui = m_ui[ry1:ry2, rx1:rx2]

        inst_dil_11 = cv2.dilate(roi_inst.astype(np.uint8) * 255, k11, iterations=1) > 127
        roi_gate = inst_dil_11 & (~roi_other_cores) & (~roi_ui)
        if not roi_gate.any():
            continue

        roi_edge_dens = float(edges[ry1:ry2, rx1:rx2][roi_inst].mean()) if roi_inst.any() else 0.0
        is_open_frame = roi_edge_dens >= 0.055

        # 경쟁적 BiRefNet 매팅 (전역 1회 추론 맵 슬라이싱으로 50배 가속)
        if global_biref is not None:
            b_a = global_biref[ry1:ry2, rx1:rx2]
        else:
            b_a = _call_birefnet(birefnet_fn, img_rgb, (rx1, ry1, rx2, ry2))
        use_biref = False
        if b_a is not None:
            b_gated = np.where(roi_gate, b_a, 0.0)
            if int((b_gated >= 0.40).sum()) >= max(120, int(roi_inst.sum() * 0.30)):
                if not is_open_frame:
                    # 일반 사물(화분·제주도·스탠드 등): 내부 폐구멍 100% 채움 + FastSAM 본체 보존
                    b_bin = ndimage.binary_fill_holes((b_gated >= 0.36) | (roi_inst & (b_a >= 0.14)))
                    safe_fill = b_bin & roi_gate
                    b_gated = np.where(safe_fill, np.maximum(b_gated, 1.0), b_gated)
                else:
                    b_gated = np.where(b_a < 0.25, 0.0, b_gated)
                alpha_use = b_gated.astype(np.float32)
                use_biref = True

        if not use_biref:
            filled_inst = roi_inst if is_open_frame else ndimage.binary_fill_holes(roi_inst)
            alpha_use = cv2.GaussianBlur(filled_inst.astype(np.float32), (3, 3), 0.5)
            alpha_use = np.where(roi_gate, alpha_use, 0.0).astype(np.float32)

        # 개체 내부 텍스트 / 워터마크 100% 제거
        obj_u8_roi = (alpha_use >= 0.15).astype(np.uint8) * 255
        roi_txt = comb_txt_u8[ry1:ry2, rx1:rx2]
        roi_rgb_clean, did_erase = _erase_text_strict(
            roi_rgb,
            roi_txt,
            obj_u8_roi,
            material_type="textured_3d",
            lama_fn=lama_fn,
            safe_erode_px=0,
        )

        # 할로 제거 (Color Decontamination)
        rgba_p = _call_decontam(decontam_fn, roi_rgb_clean, alpha_use, alpha_cut=0.14)

        # 미세 부유 파편 정리 (본체의 5% 미만이고 80px 미만인 분리 점만 제거)
        a_bin = (rgba_p[:, :, 3] >= 40).astype(np.uint8)
        num_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(a_bin, connectivity=8)
        if num_c > 2:
            max_ca = int(st_c[1:, cv2.CC_STAT_AREA].max())
            for cid in range(1, num_c):
                ca = int(st_c[cid, cv2.CC_STAT_AREA])
                if ca < 80 and ca < max_ca * 0.05:
                    rgba_p[lbl_c == cid, 3] = 0

        full_m = np.zeros((h, w), dtype=np.uint8)
        full_m[ry1:ry2, rx1:rx2] = (rgba_p[:, :, 3] >= 40).astype(np.uint8) * 255
        ys_f, xs_f = np.where(full_m > 127)
        if len(xs_f) < min_final_area:
            continue

        fw = int(xs_f.max()) - int(xs_f.min()) + 1
        fh = int(ys_f.max()) - int(ys_f.min()) + 1
        if (float(len(xs_f)) / float(max(1, fw * fh))) < 0.08:
            continue

        label, tier, level = _match_semantic_node_meta(full_m > 127, prop_nodes, h, w)
        prop_items.append(
            {
                "mask": full_m,
                "precomputed_rgba": rgba_p,
                "precomputed_origin": (int(rx1), int(ry1)),
                "label": label,
                "layer_level": level,
                "layer_tier": tier,
                "material_type": "textured_3d",
                "score": float(inst["score"]),
                "keep_thin": bool(is_open_frame),
                "has_intentional_white": True,
                "needs_text_inpaint": False,
                "has_text_removed": bool(did_erase),
                "rotation_deg": 0.0,
            }
        )

    return prop_items


def _deduplicate_prop_items(items: list[dict[str, Any]], iou_thr: float = 0.45) -> list[dict[str, Any]]:
    """최종 사물 아이템 간 근접 중복(IoU >= iou_thr)만 정리한다."""
    if len(items) <= 1:
        return items
    ordered = sorted(items, key=lambda it: (float(it.get("score", 0.5)), int((it["mask"] > 127).sum())), reverse=True)
    kept: list[dict[str, Any]] = []
    kept_areas: list[int] = []
    for it in ordered:
        m = it["mask"] > 127
        a = int(m.sum())
        dup = False
        for km_item, ka in zip(kept, kept_areas):
            km = km_item["mask"] > 127
            inter = int((m & km).sum())
            if inter == 0:
                continue
            iou = inter / float(max(1, a + ka - inter))
            if iou >= iou_thr:
                dup = True
                break
        if not dup:
            kept.append(it)
            kept_areas.append(a)
    return kept


# =============================================================================
# 3. 공개 API: `extract_v7_objects` (V7_THREE_LAYER_GRAPH_SPEC.md 2.2절 계약)
# =============================================================================


def extract_v7_objects(
    img_rgb: np.ndarray,
    graph_res: dict[str, Any],
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    isnet_prob: np.ndarray | None,
    fastsam_raw: list[tuple[np.ndarray, float]],
    *,
    lama_fn: Callable,
    birefnet_fn: Callable,
    decontam_fn: Callable,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """v7.0 전 사물 개별 인스턴스 & 기울어진 UI 호스트 정밀 추출기.

    Args:
        img_rgb: (H, W, 3) uint8 RGB 슬라이드 이미지.
        graph_res: `v7_graph_engine.build_v7_three_layer_graph()` 반환 딕셔너리.
        solid_text_mask: (H, W) uint8 텍스트 마스크 (0/255).
        wm_mask: (H, W) uint8 워터마크 마스크 (0/255).
        isnet_prob: (H, W) float32 IS-Net 전경 확률맵 (또는 None).
        fastsam_raw: FastSAM `(mask_u8, conf)` 리스트.
        lama_fn: 공용 LaMa 인페인팅 콜백.
        birefnet_fn: 공용 BiRefNet ROI 매팅 콜백.
        decontam_fn: 공용 Foreground Color Decontamination 콜백.

    Returns:
        `(v7_object_items, all_objects_mask_u8)`
        - `v7_object_items`: `magic_layer.py` Step 6과 100% 호환되는 개체 딕셔너리 리스트.
        - `all_objects_mask_u8`: (H, W) uint8 추출된 모든 개체 마스크의 합집합 (0/255).
    """
    if img_rgb is None or img_rgb.ndim != 3:
        return [], np.zeros((1, 1), dtype=np.uint8)

    h, w = img_rgb.shape[:2]
    graph_safe = graph_res if isinstance(graph_res, dict) else {}
    solid_txt_u8 = _normalize_mask_u8(solid_text_mask, h, w)
    wm_u8 = _normalize_mask_u8(wm_mask, h, w)
    comb_txt_u8 = np.maximum(solid_txt_u8, wm_u8)

    # -------------------------------------------------------------------------
    # Step 1: UI 호스트 정밀 추출 (기울어진 유리바/타일 Dewarp-Snap-Rewarp + 수평 UI)
    # -------------------------------------------------------------------------
    ui_items = _extract_all_ui_hosts(
        img_rgb,
        graph_safe,
        solid_txt_u8,
        comb_txt_u8,
        fastsam_raw,
        lama_fn=lama_fn,
        decontam_fn=decontam_fn,
    )

    m_ui = np.zeros((h, w), dtype=bool)
    for it in ui_items:
        m_ui |= it["mask"] > 127

    # -------------------------------------------------------------------------
    # Step 2: 외곽 소품 포함 전 사물 개별 인스턴스 분리 (1사물 = 1PNG)
    # -------------------------------------------------------------------------
    lab_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_refs = _estimate_bg_lab_references(lab_img, isnet_prob, m_ui, graph_safe.get("bg_boundary_info"))

    candidates = _filter_fastsam_candidates(
        img_rgb,
        fastsam_raw,
        graph_safe,
        m_ui,
        solid_txt_u8,
        isnet_prob,
        bg_refs,
    )

    # Atomic-First NMS
    atomic_cands = _atomic_first_nms(candidates)

    # Distance Transform + Marker Watershed 2차 분할
    min_area = max(180, int(h * w * 0.00018))
    split_cands = _watershed_split_merged_instances(atomic_cands, img_rgb, min_area)

    # Part-Whole 전용 결합 (dil_k = 5x5)
    merged_instances = _part_whole_merge(split_cands, h, w)

    # 전역 BiRefNet 1회 추론 (슬라이드당 50+회 ROI 호출 병목 해소 -> ~50배 가속)
    global_biref: np.ndarray | None = None
    if birefnet_fn is not None:
        global_biref = _call_birefnet(birefnet_fn, img_rgb, (0, 0, w, h))

    # 외곽 힌트 회수 (outer_prop_hints)
    recovered_outer = _recover_outer_prop_hints(
        img_rgb,
        graph_safe.get("outer_prop_hints"),
        merged_instances,
        m_ui,
        birefnet_fn,
        bg_refs,
        global_biref=global_biref,
    )
    if recovered_outer:
        merged_instances.extend(recovered_outer)

    # 경쟁적 BiRefNet 매팅 + 텍스트 소거 + Color Decontamination
    prop_nodes = [nd for nd in (graph_safe.get("nodes") or []) if _node_to_ui_tier(nd) is None]
    prop_items = _extract_prop_instances_competitive(
        img_rgb,
        merged_instances,
        prop_nodes,
        m_ui,
        comb_txt_u8,
        lama_fn=lama_fn,
        birefnet_fn=birefnet_fn,
        decontam_fn=decontam_fn,
        global_biref=global_biref,
    )
    prop_items = _deduplicate_prop_items(prop_items, iou_thr=0.45)

    # 과분절 방지: 사물이 28개를 초과하면 극소 파편(< 1,600px²) 정리하여 PPT 실무 편집성 확보
    if len(prop_items) > 28:
        large_props = [it for it in prop_items if int((it["mask"] > 127).sum()) >= 1600]
        if len(large_props) >= 8:
            prop_items = large_props
        if len(prop_items) > 32:
            prop_items = sorted(
                prop_items,
                key=lambda it: int((it["mask"] > 127).sum()),
                reverse=True,
            )[:32]

    # -------------------------------------------------------------------------
    # Step 3: 최종 결합 및 all_objects_mask_u8 합집합 생성
    # -------------------------------------------------------------------------
    v7_object_items = ui_items + prop_items
    all_objects_mask_u8 = np.zeros((h, w), dtype=np.uint8)
    for it in v7_object_items:
        all_objects_mask_u8 = np.maximum(all_objects_mask_u8, it["mask"])

    logger.info(
        "v7 개체 추출 완료: 총 %d개 (UI=%d, 사물=%d, 회전UI=%d)",
        len(v7_object_items),
        len(ui_items),
        len(prop_items),
        sum(1 for it in ui_items if abs(float(it.get("rotation_deg", 0.0))) >= 2.0),
    )
    return v7_object_items, all_objects_mask_u8
