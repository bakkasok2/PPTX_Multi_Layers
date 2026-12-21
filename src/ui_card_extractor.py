"""PPTX Magic Layer v5.0 — 독립 사각 UI 도형 4종 정밀 추출기 (`ui_card_extractor.py`).

Semantic Scene Graph(v5.0)의 UI 노드들을 입력받아 4종의 독립 사각 UI 도형을
픽셀 정밀도로 추출하고, 가려진 3D 타일은 Context-Isolated LaMa Amodal 보완으로
온전한 사각 도형으로 복원한다.

지원 4종 UI 도형:
1. `ui_glass_bar`      : 반투명 프로스티드 유리 제목바 (이중 테두리 최외곽 스냅 + 해석적 둥근 사각형 AA)
2. `ui_speech_bubble`  : 반투명 말풍선 (본체 둥근 사각형 + 4변 테두리 결손/삼각형 꼬리 통합)
3. `ui_tile_3d`        : 3D 입체 사각 타일 (상단면+하단 베벨 + 형제 격자 정합 + Context-Isolated LaMa Amodal 복원)
4. `ui_ribbon`         : 톱니/물결 종이 리본 (상하 수평 스냅 + 좌우 톱니 Lab 영역성장 + GrabCut + Canny 스냅)
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)


# =============================================================================
# 0. Lazy Import 헬퍼 (순환 import 방지)
# =============================================================================


def _lazy_run_lama_inpaint(
    img_rgb: np.ndarray,
    mask_u8: np.ndarray,
    max_side: int = 768,
    feather_ksize: int = 7,
) -> np.ndarray:
    """`magic_layer._run_lama_inpaint`를 함수 내부에서 지연 임포트하여 실행한다."""
    try:
        from src.magic_layer import _run_lama_inpaint
    except ImportError:
        from magic_layer import _run_lama_inpaint
    return _run_lama_inpaint(img_rgb, mask_u8, max_side=max_side, feather_ksize=feather_ksize)


def _lazy_decontaminate_rgba_colors(
    roi_rgb: np.ndarray,
    alpha_f: np.ndarray,
    alpha_cut: float = 0.12,
) -> np.ndarray:
    """`magic_layer._decontaminate_rgba_colors`를 함수 내부에서 지연 임포트하여 실행한다."""
    try:
        from src.magic_layer import _decontaminate_rgba_colors
    except ImportError:
        from magic_layer import _decontaminate_rgba_colors
    return _decontaminate_rgba_colors(roi_rgb, alpha_f, alpha_cut=alpha_cut)


# =============================================================================
# 1. 공통 기하·에지·SDF 유틸리티
# =============================================================================


def _clip_bbox_xyxy(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> tuple[int, int, int, int]:
    """좌표를 이미지 경계 `[0, w) x [0, h)` 안으로 안전하게 클리핑한다."""
    cx1 = max(0, min(w - 2, int(round(x1))))
    cy1 = max(0, min(h - 2, int(round(y1))))
    cx2 = max(cx1 + 2, min(w, int(round(x2))))
    cy2 = max(cy1 + 2, min(h, int(round(y2))))
    return cx1, cy1, cx2, cy2


def _normalize_ui_kind(node: dict[str, Any]) -> str | None:
    """노드의 kind/semantic_type을 표준 v5.0 UI 4종 이름으로 정규화한다."""
    raw = str(node.get("semantic_type") or node.get("kind") or "").strip().lower()
    mapping = {
        "ui_glass_bar": "ui_glass_bar",
        "ui_speech_bubble": "ui_speech_bubble",
        "ui_tile_3d": "ui_tile_3d",
        "ui_3d_tile": "ui_tile_3d",
        "ui_ribbon": "ui_ribbon",
        "ui_paper_ribbon": "ui_ribbon",
    }
    return mapping.get(raw)


def _get_node_text_anchor_bbox(
    node: dict[str, Any],
    solid_text_mask: np.ndarray,
    texts: list[dict[str, Any]] | None,
    w: int,
    h: int,
) -> tuple[int, int, int, int]:
    """노드가 호스팅하는 텍스트 영역의 타이트한 `(tx1, ty1, tx2, ty2)`를 구한다."""
    nb = node.get("bbox") or [0, 0, w, h]
    nx1, ny1 = int(round(nb[0])), int(round(nb[1]))
    nx2, ny2 = int(round(nb[0] + nb[2])), int(round(nb[1] + nb[3]))
    nx1, ny1, nx2, ny2 = _clip_bbox_xyxy(nx1, ny1, nx2, ny2, w, h)

    attrs = node.get("attrs") or {}
    t_indices = attrs.get("text_indices") or []
    pts_x: list[int] = []
    pts_y: list[int] = []

    if texts and t_indices:
        for idx in t_indices:
            if isinstance(idx, int) and 0 <= idx < len(texts):
                tb = texts[idx].get("bbox")
                if tb and len(tb) >= 4:
                    tx, ty, tw, th = [int(round(float(v))) for v in tb[:4]]
                    pts_x.extend([tx, tx + max(1, tw)])
                    pts_y.extend([ty, ty + max(1, th)])

    if not pts_x and solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w):
        sub_t = solid_text_mask[ny1:ny2, nx1:nx2] > 127
        if int(sub_t.sum()) >= 12:
            ys, xs = np.where(sub_t)
            pts_x = [nx1 + int(xs.min()), nx1 + int(xs.max()) + 1]
            pts_y = [ny1 + int(ys.min()), ny1 + int(ys.max()) + 1]

    if pts_x and pts_y:
        return _clip_bbox_xyxy(min(pts_x), min(pts_y), max(pts_x), max(pts_y), w, h)
    return nx1, ny1, nx2, ny2


def _compute_edge_and_rim_maps(
    img_rgb: np.ndarray,
    solid_text_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """방향성 에지(Sy, Sx), 밝은 림 응답(R_rim), Lab 색차 스텝 맵을 사전 계산한다."""
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_blur = cv2.GaussianBlur(gray, (9, 9), 2.0)
    # 밝은 림 응답: R_rim = max(0, G - G_blur)
    r_rim = np.maximum(0.0, gray - g_blur)

    # 1px 정밀 방향성 Sobel
    gray_s = cv2.GaussianBlur(gray, (3, 3), 0.7)
    sy = np.abs(cv2.Sobel(gray_s, cv2.CV_32F, 0, 1, ksize=3))
    sx = np.abs(cv2.Sobel(gray_s, cv2.CV_32F, 1, 0, ksize=3))

    # Lab 색차 3px 스텝 (재질 경계 강조)
    lab = cv2.cvtColor(cv2.GaussianBlur(img_rgb, (3, 3), 0.8), cv2.COLOR_RGB2LAB).astype(np.float32)
    step = 3
    de_v = np.zeros((h, w), dtype=np.float32)
    de_v[step : h - step, :] = np.linalg.norm(lab[step * 2 :, :] - lab[: h - step * 2, :], axis=2)
    de_h = np.zeros((h, w), dtype=np.float32)
    de_h[:, step : w - step] = np.linalg.norm(lab[:, step * 2 :] - lab[:, : w - step * 2], axis=2)

    # 텍스트 영역 에지 감쇄용 가중치 맵 (내부 텍스트가 외곽 스냅을 방해하지 않도록)
    txt_weight = np.ones((h, w), dtype=np.float32)
    if solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w):
        if int((solid_text_mask > 127).sum()) > 0:
            t_dil = cv2.dilate(
                (solid_text_mask > 127).astype(np.uint8) * 255,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            ) > 127
            txt_weight[t_dil] = 0.12

    return {
        "gray": gray,
        "lab": lab,
        "r_rim": r_rim,
        "sy": sy,
        "sx": sx,
        "de_v": de_v,
        "de_h": de_h,
        "txt_weight": txt_weight,
    }


def _draw_rounded_rect_alpha(
    h: int,
    w: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    radius: float,
) -> np.ndarray:
    """해석적 SDF(Signed Distance Field) 기반 1px AA 둥근 사각형 알파 맵(float32, 0~1)을 생성한다."""
    alpha = np.zeros((h, w), dtype=np.float32)
    bw = max(2.0, float(x2 - x1))
    bh = max(2.0, float(y2 - y1))
    r = float(np.clip(radius, 0.0, 0.48 * min(bw, bh)))

    # ROI만 계산하여 고속 처리
    rx1 = max(0, int(np.floor(x1)) - 2)
    ry1 = max(0, int(np.floor(y1)) - 2)
    rx2 = min(w, int(np.ceil(x2)) + 2)
    ry2 = min(h, int(np.ceil(y2)) + 2)
    if rx2 <= rx1 or ry2 <= ry1:
        return alpha

    cx = 0.5 * (x1 + x2 - 1.0)
    cy = 0.5 * (y1 + y2 - 1.0)
    hx = 0.5 * bw
    hy = 0.5 * bh

    yy, xx = np.mgrid[ry1:ry2, rx1:rx2].astype(np.float32)
    qx = np.abs(xx - cx) - (hx - r)
    qy = np.abs(yy - cy) - (hy - r)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    sdf = outside + inside - r

    # 1px 안티앨리어싱 램프 (sdf <= -0.5 -> 1.0, sdf >= +0.5 -> 0.0)
    alpha[ry1:ry2, rx1:rx2] = np.clip(0.5 - sdf, 0.0, 1.0)
    return alpha


def _estimate_corner_radius(
    maps: dict[str, np.ndarray],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    min_r: int = 4,
    max_r: int = 24,
    default_r: float = 10.0,
) -> float:
    """4개 코너 원호 위의 림/그래디언트 응답이 최대가 되는 둥근 모서리 반경 r을 추정한다."""
    h, w = maps["gray"].shape[:2]
    bw = x2 - x1
    bh = y2 - y1
    lim_r = min(max_r, int(0.42 * min(bw, bh)))
    if lim_r < min_r:
        return float(max(2.0, min(default_r, 0.35 * min(bw, bh))))

    resp = maps["r_rim"] * 2.0 + np.hypot(maps["sx"], maps["sy"]) * 0.45
    angles = np.linspace(0.15, np.pi * 0.5 - 0.15, 11)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    best_r = default_r
    best_score = -1.0

    for r in range(min_r, lim_r + 1):
        # 4개 코너 원호 좌표
        xs_list = [
            x1 + r - r * cos_a,        # 좌상
            x2 - 1 - r + r * cos_a,    # 우상
            x1 + r - r * cos_a,        # 좌하
            x2 - 1 - r + r * cos_a,    # 우하
        ]
        ys_list = [
            y1 + r - r * sin_a,        # 좌상
            y1 + r - r * sin_a,        # 우상
            y2 - 1 - r + r * sin_a,    # 좌하
            y2 - 1 - r + r * sin_a,    # 우하
        ]
        arc_vals: list[float] = []
        for cx_arr, cy_arr in zip(xs_list, ys_list):
            xi = np.clip(np.round(cx_arr).astype(np.int32), 0, w - 1)
            yi = np.clip(np.round(cy_arr).astype(np.int32), 0, h - 1)
            arc_vals.append(float(np.mean(resp[yi, xi])))
        # 1개 코너가 가려져 있어도 강건하도록 상위 3개 코너 평균 사용
        arc_vals.sort(reverse=True)
        score = float(np.mean(arc_vals[:3]))
        if score > best_score:
            best_score = score
            best_r = float(r)

    return float(np.clip(best_r, min_r, lim_r))


def _pick_outermost_peak(
    profile: np.ndarray,
    prefer_low_idx: bool,
    rel_thr: float = 0.42,
    max_span_from_strongest: int = 28,
    min_abs: float = 6.0,
) -> int | None:
    """1D 프로파일에서 이중 테두리를 포함해 최외곽 유효 피크 인덱스를 선택한다.

    Args:
        profile: 1D 경계 응답 배열.
        prefer_low_idx: True이면 작은 인덱스(상단/좌측 최외곽), False이면 큰 인덱스(하단/우측 최외곽).
        rel_thr: 최강 피크 대비 유효 피크 비율 임계값.
        max_span_from_strongest: 최강 피크로부터 허용할 최대 거리(이중 테두리 폭 상한).
        min_abs: 최소 절대 응답 임계값.
    """
    n = len(profile)
    if n == 0:
        return None
    p_max = float(profile.max())
    if p_max < min_abs:
        return None

    best_idx = int(np.argmax(profile))
    thr = max(min_abs, p_max * rel_thr)

    # 국소 극대값(local maxima) 추출
    cands: list[int] = []
    for i in range(n):
        v = float(profile[i])
        if v < thr:
            continue
        left_ok = (i == 0) or (v >= float(profile[i - 1]))
        right_ok = (i == n - 1) or (v >= float(profile[i + 1]))
        if left_ok and right_ok:
            if abs(i - best_idx) <= max_span_from_strongest:
                cands.append(i)

    if not cands:
        return best_idx

    return min(cands) if prefer_low_idx else max(cands)


def _pick_nearest_strong_peak(
    profile: np.ndarray,
    from_end: bool,
    rel_thr: float = 0.48,
    min_abs: float = 8.0,
) -> int | None:
    """1D 프로파일에서 텍스트(안쪽)로부터 가장 가까운 강한 국소 피크를 선택한다.

    Args:
        profile: 1D 경계 응답 배열.
        from_end: True이면 배열 끝(큰 인덱스, 상단/좌측 탐색 시 텍스트 쪽)에서 거꾸로 탐색,
                  False이면 배열 시작(작은 인덱스, 하단/우측 탐색 시 텍스트 쪽)에서 순방향 탐색.
    """
    n = len(profile)
    if n == 0:
        return None
    p_max = float(profile.max())
    if p_max < min_abs:
        return None
    thr = max(min_abs, p_max * rel_thr)

    indices = range(n - 1, -1, -1) if from_end else range(n)
    for i in indices:
        v = float(profile[i])
        if v < thr:
            continue
        left_ok = (i == 0) or (v >= float(profile[i - 1]))
        right_ok = (i == n - 1) or (v >= float(profile[i + 1]))
        if left_ok and right_ok:
            return i
    return int(np.argmax(profile))


def _snap_glass_box_4sides(
    maps: dict[str, np.ndarray],
    seed_bbox: tuple[int, int, int, int],
    anchor_bbox: tuple[int, int, int, int],
    *,
    is_bubble: bool = False,
) -> tuple[int, int, int, int, float]:
    """반투명 유리 사각 도형(제목바 / 말풍선)의 최외곽 4변과 코너 반경을 정밀 스냅한다."""
    h, w = maps["gray"].shape[:2]
    nx1, ny1, nx2, ny2 = seed_bbox
    tx1, ty1, tx2, ty2 = anchor_bbox
    bw = max(20, nx2 - nx1)
    bh = max(16, ny2 - ny1)

    # 방향성 에지 + 밝은 림 응답 통합 맵 (텍스트 내부 감쇄 적용)
    eh = (maps["sy"] * 0.65 + maps["r_rim"] * 2.6 + maps["de_v"] * 0.45) * maps["txt_weight"]
    ev = (maps["sx"] * 0.65 + maps["r_rim"] * 2.6 + maps["de_h"] * 0.45) * maps["txt_weight"]

    # 탐색 범위 설정 (말풍선은 인접 말풍선 테두리 침범 방지를 위해 타이트하게 설정)
    pad_y = max(36, int(round(bh * 0.55))) if not is_bubble else max(22, min(32, int(round(bh * 0.36))))
    pad_x = max(70, int(round(bw * 0.22))) if not is_bubble else max(24, min(40, int(round(bw * 0.18))))

    ty_s = max(4, min(ny1, ty1) - pad_y)
    ty_e = max(ty_s + 4, ty1 - 3)
    by_s = min(h - 6, ty2 + 3)
    by_e = min(h - 4, max(ny2, ty2) + pad_y)

    # 수평 프로파일 x 범위 (텍스트 폭 기준)
    mx1 = max(4, min(nx1 + 8, tx1))
    mx2 = min(w - 4, max(nx2 - 8, tx2))
    if mx2 - mx1 < 12:
        mx1, mx2 = max(4, tx1 - 10), min(w - 4, tx2 + 10)

    # 말풍선은 꼬리 결손(gap)에 강건하도록 percentile(68) 혼합 사용
    def _h_prof(y_a: int, y_b: int) -> np.ndarray:
        strip = eh[y_a:y_b, mx1:mx2]
        if strip.size == 0:
            return np.zeros(0, dtype=np.float32)
        if is_bubble:
            return 0.45 * np.mean(strip, axis=1) + 0.55 * np.percentile(strip, 68, axis=1)
        cov = np.mean((strip > 12.0).astype(np.float32), axis=1)
        return np.mean(strip, axis=1) * (0.40 + 0.60 * cov)

    top_prof = _h_prof(ty_s, ty_e)
    bot_prof = _h_prof(by_s, by_e)

    if is_bubble:
        # 말풍선은 단일 테두리: 인접 말풍선 오스냅 방지를 위해 텍스트에서 가장 가까운 강한 림 피크 선택
        t_off = _pick_nearest_strong_peak(top_prof, from_end=True, rel_thr=0.52, min_abs=10.0)
        b_off = _pick_nearest_strong_peak(bot_prof, from_end=False, rel_thr=0.52, min_abs=10.0)
    else:
        # 유리 제목바는 이중 테두리 대응 최외곽 스냅 (max_span=26px)
        t_off = _pick_outermost_peak(top_prof, prefer_low_idx=True, rel_thr=0.40, max_span_from_strongest=26, min_abs=8.0)
        b_off = _pick_outermost_peak(bot_prof, prefer_low_idx=False, rel_thr=0.40, max_span_from_strongest=26, min_abs=8.0)

    y1 = (ty_s + t_off) if t_off is not None else max(4, min(ny1, ty1 - 10))
    y2 = (by_s + b_off + 1) if b_off is not None else min(h - 4, max(ny2, ty2 + 10))
    if y2 - y1 < 18:
        y1, y2 = ny1, ny2

    # 좌/우 수직 프로파일은 확정된 [y1, y2]의 코너 제외 구간에서 계산
    inset_y = max(4, min(14, int(round((y2 - y1) * 0.18))))
    vy1 = min(y2 - 4, y1 + inset_y)
    vy2 = max(vy1 + 4, y2 - inset_y)

    lx_s = max(4, min(nx1, tx1) - pad_x)
    lx_e = max(lx_s + 4, tx1 - 3)
    rx_s = min(w - 6, tx2 + 3)
    rx_e = min(w - 4, max(nx2, tx2) + pad_x)

    def _v_prof(x_a: int, x_b: int) -> np.ndarray:
        strip = ev[vy1:vy2, x_a:x_b]
        if strip.size == 0:
            return np.zeros(0, dtype=np.float32)
        if is_bubble:
            return 0.45 * np.mean(strip, axis=0) + 0.55 * np.percentile(strip, 68, axis=0)
        cov = np.mean((strip > 12.0).astype(np.float32), axis=0)
        return np.mean(strip, axis=0) * (0.40 + 0.60 * cov)

    left_prof = _v_prof(lx_s, lx_e)
    right_prof = _v_prof(rx_s, rx_e)

    if is_bubble:
        l_off = _pick_nearest_strong_peak(left_prof, from_end=True, rel_thr=0.50, min_abs=9.0)
        r_off = _pick_nearest_strong_peak(right_prof, from_end=False, rel_thr=0.50, min_abs=9.0)
    else:
        l_off = _pick_outermost_peak(left_prof, prefer_low_idx=True, rel_thr=0.38, max_span_from_strongest=30, min_abs=7.0)
        r_off = _pick_outermost_peak(right_prof, prefer_low_idx=False, rel_thr=0.38, max_span_from_strongest=30, min_abs=7.0)

    x1 = (lx_s + l_off) if l_off is not None else max(4, min(nx1, tx1 - 14))
    x2 = (rx_s + r_off + 1) if r_off is not None else min(w - 4, max(nx2, tx2 + 14))
    if x2 - x1 < 24:
        x1, x2 = nx1, nx2

    # 1px 정밀 미세 조정: 림 피크의 바깥쪽 1px까지 포괄해 테두리 잘림 방지
    x1, y1, x2, y2 = _clip_bbox_xyxy(x1 - 1, y1 - 1, x2 + 1, y2 + 1, w, h)
    radius = _estimate_corner_radius(
        maps,
        x1,
        y1,
        x2,
        y2,
        min_r=4,
        max_r=22 if not is_bubble else 18,
        default_r=12.0 if not is_bubble else 10.0,
    )
    return x1, y1, x2, y2, radius


# =============================================================================
# 2. 전용 추출기 1: `ui_glass_bar` (반투명 프로스티드 유리 제목바)
# =============================================================================


def _extract_glass_bar(
    img_rgb: np.ndarray,
    node: dict[str, Any],
    solid_text_mask: np.ndarray,
    maps: dict[str, np.ndarray],
    texts: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """상단 반투명 프로스티드 유리 제목바를 이중 테두리 최외곽 스냅 + 해석적 둥근 사각형으로 추출한다."""
    h, w = img_rgb.shape[:2]
    nb = node.get("bbox")
    if not nb or len(nb) < 4:
        return None
    seed_bbox = _clip_bbox_xyxy(nb[0], nb[1], nb[0] + nb[2], nb[1] + nb[3], w, h)
    anchor_bbox = _get_node_text_anchor_bbox(node, solid_text_mask, texts, w, h)

    x1, y1, x2, y2, radius = _snap_glass_box_4sides(maps, seed_bbox, anchor_bbox, is_bubble=False)
    alpha_f = _draw_rounded_rect_alpha(h, w, x1, y1, x2, y2, radius)
    mask_u8 = (alpha_f >= 0.5).astype(np.uint8) * 255
    if int((mask_u8 > 127).sum()) < 400:
        return None

    return {
        "mask": mask_u8,
        "source_rgb": img_rgb,
        "alpha_f": alpha_f,
        "bbox": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
        "corner_radius": float(radius),
        "label": "ui_glass_bar",
        "layer_level": 3,
        "layer_tier": "ui_glass_bar",
        "material_type": "frosted_glass",
        "needs_text_inpaint": True,
        "has_intentional_white": True,
        "node_id": str(node.get("id", "ui_glass_bar")),
    }


# =============================================================================
# 3. 전용 추출기 2: `ui_speech_bubble` (반투명 말풍선 + 삼각형 꼬리 통합)
# =============================================================================


def _detect_bubble_tail_on_side(
    img_rgb: np.ndarray,
    maps: dict[str, np.ndarray],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    radius: float,
    side: str,
) -> tuple[float, list[tuple[int, int]] | None]:
    """말풍선 4변 중 지정된 `side`('bottom'|'top'|'left'|'right')에서 테두리 결손(Gap)과 삼각형 꼬리를 검출한다."""
    h, w = img_rgb.shape[:2]
    bw = x2 - x1
    bh = y2 - y1
    r_pad = max(6, int(round(radius)) + 3)

    # 말풍선 내부 대표 밝기 및 Lab 색
    in_y1 = min(y2 - 2, y1 + max(4, int(bh * 0.18)))
    in_y2 = max(in_y1 + 2, y2 - max(4, int(bh * 0.18)))
    in_x1 = min(x2 - 2, x1 + max(4, int(bw * 0.15)))
    in_x2 = max(in_x1 + 2, x2 - max(4, int(bw * 0.15)))
    inner_gray = float(np.median(maps["gray"][in_y1:in_y2, in_x1:in_x2]))
    inner_lab = np.median(maps["lab"][in_y1:in_y2, in_x1:in_x2].reshape(-1, 3), axis=0)

    max_tail_h = min(26, max(18, int(round(min(bw, bh) * 0.28))))
    rim = maps["r_rim"]
    grad = np.hypot(maps["sx"], maps["sy"])
    edge_map = rim * 2.2 + grad * 0.55

    # 변의 1D 좌표축(s)과 바깥 법선축(t >= 1)으로 통일해 4방향 동일 로직 처리
    if side == "bottom":
        s_start, s_end = x1 + r_pad, x2 - r_pad
        t_max = min(max_tail_h, h - 1 - y2)
        if s_end - s_start < 16 or t_max < 8:
            return 0.0, None
        border_strip = edge_map[max(0, y2 - 2) : min(h, y2 + 3), s_start:s_end]
        border_1d = np.max(border_strip, axis=0)
        # 바깥 ROI: (t, s) 형태
        out_lab = maps["lab"][y2 : y2 + t_max, s_start:s_end]
        out_gray = maps["gray"][y2 : y2 + t_max, s_start:s_end]
        out_edge = edge_map[y2 : y2 + t_max, s_start:s_end]

        def to_xy(s_val: float, t_val: float) -> tuple[int, int]:
            return int(round(s_start + s_val)), int(round(y2 + t_val))

    elif side == "top":
        s_start, s_end = x1 + r_pad, x2 - r_pad
        t_max = min(max_tail_h, y1)
        if s_end - s_start < 16 or t_max < 8:
            return 0.0, None
        border_strip = edge_map[max(0, y1 - 2) : min(h, y1 + 3), s_start:s_end]
        border_1d = np.max(border_strip, axis=0)
        out_lab = maps["lab"][y1 - t_max : y1, s_start:s_end][::-1, :, :]
        out_gray = maps["gray"][y1 - t_max : y1, s_start:s_end][::-1, :]
        out_edge = edge_map[y1 - t_max : y1, s_start:s_end][::-1, :]

        def to_xy(s_val: float, t_val: float) -> tuple[int, int]:
            return int(round(s_start + s_val)), int(round(y1 - t_val))

    elif side == "left":
        s_start, s_end = y1 + r_pad, y2 - r_pad
        t_max = min(max_tail_h, x1)
        if s_end - s_start < 14 or t_max < 8:
            return 0.0, None
        border_strip = edge_map[s_start:s_end, max(0, x1 - 2) : min(w, x1 + 3)]
        border_1d = np.max(border_strip, axis=1)
        out_lab = np.transpose(maps["lab"][s_start:s_end, x1 - t_max : x1][:, ::-1, :], (1, 0, 2))
        out_gray = maps["gray"][s_start:s_end, x1 - t_max : x1][:, ::-1].T
        out_edge = edge_map[s_start:s_end, x1 - t_max : x1][:, ::-1].T

        def to_xy(s_val: float, t_val: float) -> tuple[int, int]:
            return int(round(x1 - t_val)), int(round(s_start + s_val))

    elif side == "right":
        s_start, s_end = y1 + r_pad, y2 - r_pad
        t_max = min(max_tail_h, w - 1 - x2)
        if s_end - s_start < 14 or t_max < 8:
            return 0.0, None
        border_strip = edge_map[s_start:s_end, max(0, x2 - 2) : min(w, x2 + 3)]
        border_1d = np.max(border_strip, axis=1)
        out_lab = np.transpose(maps["lab"][s_start:s_end, x2 : x2 + t_max], (1, 0, 2))
        out_gray = maps["gray"][s_start:s_end, x2 : x2 + t_max].T
        out_edge = edge_map[s_start:s_end, x2 : x2 + t_max].T

        def to_xy(s_val: float, t_val: float) -> tuple[int, int]:
            return int(round(x2 + t_val)), int(round(s_start + s_val))
    else:
        return 0.0, None

    s_len = s_end - s_start
    if out_gray.shape[0] < 8 or out_gray.shape[1] < 14:
        return 0.0, None

    # 1) 테두리 결손(Gap) 구간 탐색
    b_med = float(np.median(border_1d))
    b_smooth = cv2.GaussianBlur(border_1d.reshape(1, -1).astype(np.float32), (5, 1), 0).ravel()
    gap_mask = b_smooth < max(10.0, b_med * 0.58)

    # 2) 바깥쪽 돌출 유리 영역 마스크 (본체와 색차 작고, 바로 바깥 배경보다 밝거나 림이 있는 영역)
    de_inner = np.linalg.norm(out_lab - inner_lab[None, None, :], axis=2)
    # 배경 기준: t가 큰 바깥쪽 35% 행의 중앙 밝기
    bg_row_start = max(4, int(t_max * 0.65))
    bg_gray_col = np.median(out_gray[bg_row_start:, :], axis=0)
    bg_lab_col = np.median(out_lab[bg_row_start:, :, :], axis=0)
    de_bg = np.linalg.norm(out_lab - bg_lab_col[None, :, :], axis=2)

    # 유리 꼬리 후보: 반투명 유리 특성상 뒤쪽 배경이 비칠 수 있으므로 색차 + 밝기 상승 함께 허용
    bright_gain = out_gray - bg_gray_col[None, :]
    cand_fg = (
        ((de_inner < 28.0) & (bright_gain > 6.0))
        | ((de_inner < 18.0) & (de_bg > 10.0))
        | ((out_gray >= inner_gray - 24.0) & (bright_gain > 12.0))
    )
    cand_u8 = cand_fg.astype(np.uint8) * 255
    cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)

    best_score = 0.0
    best_poly: list[tuple[int, int]] | None = None

    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 24 or area > int(s_len * t_max * 0.35):
            continue
        comp = labels == lbl
        # 반드시 본체 변(t <= 2)에 접촉해야 함
        touch_cols = np.where(comp[:3, :].any(axis=0))[0]
        if len(touch_cols) < 5:
            continue
        s1_raw, s2_raw = int(touch_cols.min()), int(touch_cols.max())
        base_w = s2_raw - s1_raw + 1
        if base_w < 6 or base_w > min(54, int(s_len * 0.38)):
            continue

        ts, ss = np.where(comp)
        tip_t = int(ts.max())
        if tip_t < 6 or tip_t > max_tail_h - 1:
            continue
        # 삼각형 수렴성 확인: 꼭짓점 근처(상위 25% t)의 폭이 밑변 폭보다 좁아야 함
        near_tip_s = ss[ts >= max(1, tip_t - 2)]
        tip_s = float(np.median(near_tip_s))
        if (int(near_tip_s.max()) - int(near_tip_s.min()) + 1) > max(6, int(base_w * 0.65)):
            continue

        # 대각선 2변의 에지/림 정밀 피팅 (s1, s2, tip_s, tip_t 미세 최적화)
        def _eval_tri_edges(p_s1: float, p_s2: float, p_ts: float, p_tt: float) -> float:
            steps = max(8, int(round(p_tt * 1.4)))
            u = np.linspace(0.10, 0.96, steps)
            es1 = np.clip(np.round(p_s1 + u * (p_ts - p_s1)).astype(np.int32), 0, s_len - 1)
            es2 = np.clip(np.round(p_s2 + u * (p_ts - p_s2)).astype(np.int32), 0, s_len - 1)
            et = np.clip(np.round(u * p_tt).astype(np.int32), 0, t_max - 1)
            e_l = float(np.mean(out_edge[et, es1]))
            e_r = float(np.mean(out_edge[et, es2]))
            return 0.5 * (e_l + e_r) + 0.35 * min(e_l, e_r)

        best_e = _eval_tri_edges(s1_raw, s2_raw, tip_s, tip_t)
        opt_s1, opt_s2, opt_ts, opt_tt = float(s1_raw), float(s2_raw), float(tip_s), float(tip_t)
        for ds1 in (-3, -1, 0, 1, 3):
            for ds2 in (-3, -1, 0, 1, 3):
                ns1 = float(np.clip(s1_raw + ds1, 0, s_len - 6))
                ns2 = float(np.clip(s2_raw + ds2, ns1 + 6, s_len - 1))
                for dtt in (-2, 0, 2, 4):
                    ntt = float(np.clip(tip_t + dtt, 6, t_max - 1))
                    sc = _eval_tri_edges(ns1, ns2, tip_s, ntt)
                    if sc > best_e:
                        best_e = sc
                        opt_s1, opt_s2, opt_tt = ns1, ns2, ntt

        # 테두리 결손(Gap) 일치 보너스
        g_slice = gap_mask[int(opt_s1) : int(opt_s2) + 1]
        gap_ratio = float(g_slice.mean()) if len(g_slice) > 0 else 0.0
        # 삼각형 면적 충실도 (실제 comp 면적 vs 삼각형 이론 면적 0.5 * w * h)
        tri_area = 0.5 * max(1.0, opt_s2 - opt_s1) * max(1.0, opt_tt)
        fill_ratio = min(1.3, area / tri_area)
        if fill_ratio < 0.38:
            continue

        # 종합 점수: 대각선 림 에지 + Gap 보너스 + 형태 충실도
        score = best_e * (0.75 + 0.55 * gap_ratio) * (0.6 + 0.4 * min(1.0, fill_ratio))
        if score > best_score:
            best_score = score
            # 본체와 틈새 없이 이어지도록 밑변 양 끝을 본체 안쪽(t = -2)으로 2px 삽입
            p1 = to_xy(opt_s1, -2.0)
            p2 = to_xy(opt_s2, -2.0)
            p_tip = to_xy(opt_ts, opt_tt + 0.5)
            best_poly = [p1, p2, p_tip]

    return float(best_score), best_poly


def _extract_speech_bubble(
    img_rgb: np.ndarray,
    node: dict[str, Any],
    solid_text_mask: np.ndarray,
    maps: dict[str, np.ndarray],
    texts: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """반투명 말풍선 본체(둥근 사각형) + 4변 결손/삼각형 꼬리를 단일 PNG 마스크로 통합 추출한다."""
    h, w = img_rgb.shape[:2]
    nb = node.get("bbox")
    if not nb or len(nb) < 4:
        return None
    seed_bbox = _clip_bbox_xyxy(nb[0], nb[1], nb[0] + nb[2], nb[1] + nb[3], w, h)
    anchor_bbox = _get_node_text_anchor_bbox(node, solid_text_mask, texts, w, h)

    # 1) 본체 둥근 사각형 정밀 스냅
    x1, y1, x2, y2, radius = _snap_glass_box_4sides(maps, seed_bbox, anchor_bbox, is_bubble=True)
    alpha_body = _draw_rounded_rect_alpha(h, w, x1, y1, x2, y2, radius)

    # 2) 4변 테두리 결손(Gap) 및 삼각형 꼬리 검출
    attrs = node.get("attrs") or {}
    hint_dir = str(attrs.get("pointer_dir") or "").strip().lower()
    dir_alias = {"down": "bottom", "bottom": "bottom", "up": "top", "top": "top", "left": "left", "right": "right"}
    preferred_side = dir_alias.get(hint_dir)

    best_score = 0.0
    best_side: str | None = None
    best_poly: list[tuple[int, int]] | None = None

    for side in ("bottom", "left", "right", "top"):
        sc, poly = _detect_bubble_tail_on_side(img_rgb, maps, x1, y1, x2, y2, radius, side)
        if poly is None:
            continue
        if preferred_side == side:
            sc *= 1.25  # Scene Graph 힌트 가중치
        if sc > best_score:
            best_score = sc
            best_side = side
            best_poly = poly

    # 3) 꼬리 통합 (2x 슈퍼샘플링 fillPoly로 1px 부드러운 AA 유지)
    alpha_f = alpha_body.copy()
    tail_pts: list[list[int]] | None = None
    if best_poly is not None and best_score >= 18.0:
        pts_np = np.array(best_poly, dtype=np.int32)
        tx_min = max(0, int(pts_np[:, 0].min()) - 4)
        ty_min = max(0, int(pts_np[:, 1].min()) - 4)
        tx_max = min(w, int(pts_np[:, 0].max()) + 5)
        ty_max = min(h, int(pts_np[:, 1].max()) + 5)
        if tx_max > tx_min and ty_max > ty_min:
            tw_roi, th_roi = tx_max - tx_min, ty_max - ty_min
            hi = np.zeros((th_roi * 2, tw_roi * 2), dtype=np.uint8)
            pts_hi = (pts_np - np.array([[tx_min, ty_min]], dtype=np.int32)) * 2
            cv2.fillPoly(hi, [pts_hi], 255)
            tail_aa = cv2.resize(hi.astype(np.float32) / 255.0, (tw_roi, th_roi), interpolation=cv2.INTER_AREA)
            alpha_f[ty_min:ty_max, tx_min:tx_max] = np.maximum(alpha_f[ty_min:ty_max, tx_min:tx_max], tail_aa)
            tail_pts = [[int(px), int(py)] for px, py in best_poly]

    mask_u8 = (alpha_f >= 0.5).astype(np.uint8) * 255
    ys, xs = np.where(mask_u8 > 127)
    if len(xs) < 250:
        return None
    bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

    return {
        "mask": mask_u8,
        "source_rgb": img_rgb,
        "alpha_f": alpha_f,
        "bbox": [bx1, by1, bx2 - bx1, by2 - by1],
        "body_bbox": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
        "pointer_dir": best_side,
        "tail_polygon": tail_pts,
        "label": "ui_speech_bubble",
        "layer_level": 3,
        "layer_tier": "ui_speech_bubble",
        "material_type": "frosted_glass",
        "needs_text_inpaint": True,
        "has_intentional_white": True,
        "node_id": str(node.get("id", "ui_speech_bubble")),
    }


# =============================================================================
# 4. 전용 추출기 3: `ui_tile_3d` (3D 입체 사각 타일 + 격자 정합 + Amodal 복원)
# =============================================================================


def _compute_row_neighbor_x_bounds(
    cur_bbox: tuple[int, int, int, int],
    other_bboxes: list[tuple[int, int, int, int]],
    w: int,
    gap: int = 4,
) -> tuple[int, int]:
    """동일 행(y 겹침 >= 40%)에 있는 좌/우 인접 3D 타일의 bbox를 침범하지 않는 `(min_x1, max_x2)`를 구한다."""
    cur_x1, cur_y1, cur_x2, cur_y2 = cur_bbox
    cur_cx = 0.5 * (cur_x1 + cur_x2)
    cur_h = max(1, cur_y2 - cur_y1)
    min_x1 = 0
    max_x2 = w

    for nb_x1, nb_y1, nb_x2, nb_y2 in other_bboxes:
        ov_y = max(0, min(cur_y2, nb_y2) - max(cur_y1, nb_y1))
        nb_h = max(1, nb_y2 - nb_y1)
        if (ov_y / float(min(cur_h, nb_h))) < 0.40:
            continue
        if nb_x1 > cur_cx:
            max_x2 = min(max_x2, nb_x1 - gap)
        elif nb_x2 < cur_cx:
            min_x1 = max(min_x1, nb_x2 + gap)

    if min_x1 >= max_x2 - 8:
        return max(0, cur_x1), min(w, cur_x2)
    return max(0, min_x1), min(w, max_x2)


def _clamp_tile_x_to_bounds_and_width(
    x1: int,
    x2: int,
    seed_x1: int,
    seed_x2: int,
    x_bounds: tuple[int, int],
    w: int,
    max_width_ratio: float | None = 1.35,
) -> tuple[int, int]:
    """타일의 좌/우 경계를 이웃 타일 Hard Clamp 및 `seed_bbox` 폭 대비 최대 배율(1.35배) 안으로 제한한다."""
    min_x1, max_x2 = x_bounds
    cx1 = max(min_x1, int(x1))
    cx2 = min(max_x2, int(x2))

    if cx2 - cx1 < 16:
        cx1 = max(min_x1, seed_x1)
        cx2 = min(max_x2, seed_x2)
        if cx2 - cx1 < 8:
            cx1, cx2 = seed_x1, seed_x2

    if max_width_ratio is not None and max_width_ratio > 0.0:
        seed_w = max(1, seed_x2 - seed_x1)
        max_w = max(24, int(round(seed_w * max_width_ratio)))
        if (cx2 - cx1) > max_w:
            dl = max(0, seed_x1 - cx1)
            dr = max(0, cx2 - seed_x2)
            allowed_exp = max(0, max_w - seed_w)
            if (dl + dr) > 0:
                new_dl = int(round(allowed_exp * (dl / float(dl + dr))))
                new_dr = max(0, allowed_exp - new_dl)
                cx1 = max(min_x1, seed_x1 - new_dl)
                cx2 = min(max_x2, seed_x2 + new_dr)
            else:
                cx1 = max(min_x1, seed_x1)
                cx2 = min(max_x2, seed_x2)

    cx1 = max(0, min(w - 2, cx1))
    cx2 = max(cx1 + 2, min(w, cx2))
    return cx1, cx2


def _snap_single_3d_tile_box(
    img_rgb: np.ndarray,
    maps: dict[str, np.ndarray],
    seed_bbox: tuple[int, int, int, int],
    anchor_bbox: tuple[int, int, int, int],
    solid_text_mask: np.ndarray,
    fastsam_raw: list[tuple[np.ndarray, float]] | None = None,
    x_bounds: tuple[int, int] | None = None,
    max_width_ratio: float | None = 1.35,
) -> tuple[int, int, int, int, float]:
    """단일 3D 입체 사각 타일의 상단 평면 + 하단 입체 베벨 두께까지 포함한 4변을 정밀 스냅한다."""
    h, w = img_rgb.shape[:2]
    nx1, ny1, nx2, ny2 = seed_bbox
    tx1, ty1, tx2, ty2 = anchor_bbox
    min_x1, max_x2 = x_bounds if x_bounds is not None else (0, w)
    seed_w = max(1, nx2 - nx1)
    max_allowed_w = max(24, int(round(seed_w * max_width_ratio))) if max_width_ratio else w

    # 1) FastSAM 후보가 이 타일과 잘 일치하면 초기 바운딩 힌트로 활용
    fs_bbox: tuple[int, int, int, int] | None = None
    if fastsam_raw:
        anchor_area = max(1, (tx2 - tx1) * (ty2 - ty1))
        best_score = 0.0
        for fm, _conf in fastsam_raw:
            if fm.shape[:2] != (h, w):
                continue
            sub = fm[ty1:ty2, tx1:tx2] > 127
            cov = float(sub.sum()) / float(anchor_area)
            if cov < 0.72:
                continue
            ys, xs = np.where(fm > 127)
            if len(xs) == 0:
                continue
            fx1, fy1, fx2, fy2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            fw, fh = fx2 - fx1, fy2 - fy1
            # 전체 판(diorama_base) 또는 인접 타일을 침범하는 과대 마스크는 즉시 배제
            if fw > int(w * 0.42) or fh > int(h * 0.25):
                continue
            if fw > max_allowed_w or fx1 < min_x1 - 4 or fx2 > max_x2 + 4:
                continue
            rect_ext = float(len(xs)) / float(max(1, fw * fh))
            if rect_ext < 0.65:
                continue
            sc = cov * rect_ext
            if sc > best_score:
                best_score = sc
                fs_bbox = (fx1, fy1, fx2, fy2)

    # 초기 기준 박스 (스냅 전 이웃 경계 & 최대 폭 Hard Clamp 적용)
    ref_x1 = min(nx1, fs_bbox[0]) if fs_bbox else nx1
    ref_y1 = min(ny1, fs_bbox[1]) if fs_bbox else ny1
    ref_x2 = max(nx2, fs_bbox[2]) if fs_bbox else nx2
    ref_y2 = max(ny2, fs_bbox[3]) if fs_bbox else ny2
    ref_x1, ref_x2 = _clamp_tile_x_to_bounds_and_width(
        ref_x1, ref_x2, nx1, nx2, (min_x1, max_x2), w, max_width_ratio
    )

    bw = max(30, ref_x2 - ref_x1)
    bh = max(20, ref_y2 - ref_y1)

    # 에지 + Lab 색차 스텝 맵 (텍스트 억제; 좌/우 경계는 이질 판 경계 de_h 폭주 방지를 위해 Sx 비중 강화)
    eh = (maps["sy"] * 0.85 + maps["de_v"] * 0.75) * maps["txt_weight"]
    ev = (maps["sx"] * 1.00 + maps["de_h"] * 0.35) * maps["txt_weight"]

    # 타일 내부 대표 Lab 색 (텍스트 제외)
    t_sub = (solid_text_mask[ty1:ty2, tx1:tx2] <= 127) if solid_text_mask is not None else np.ones((ty2 - ty1, tx2 - tx1), dtype=bool)
    lab_sub = maps["lab"][ty1:ty2, tx1:tx2]
    if int(t_sub.sum()) >= 20:
        tile_lab = np.median(lab_sub[t_sub], axis=0)
    else:
        tile_lab = np.median(lab_sub.reshape(-1, 3), axis=0)

    # 탐색 범위 (타일 바깥의 판 경계/화살표/인접 행으로 끌려가지 않도록 합리적 제한)
    pad_y_top = max(14, min(26, int(round(bh * 0.34))))
    pad_y_bot = max(20, min(36, int(round(bh * 0.50))))
    pad_x = max(22, min(48, int(round(bw * 0.18))))

    mx1 = max(4, min_x1, min(tx1, ref_x1 + 10))
    mx2 = min(w - 4, max_x2, max(tx2, ref_x2 - 10))
    if mx2 - mx1 < 16:
        mx1 = max(4, min_x1, tx1 - 6)
        mx2 = min(w - 4, max_x2, tx2 + 6)
        if mx2 - mx1 < 8:
            mx1, mx2 = max(4, tx1), min(w - 4, tx2)

    # 상단 경계: 텍스트 위쪽에서 가장 가까운 강한 수평 에지 (인접 상단 행의 베벨/바닥 선 오탐 방지)
    ty_s = max(4, min(ref_y1, ty1) - pad_y_top)
    ty_e = max(ty_s + 4, ty1 - 3)
    top_strip = eh[ty_s:ty_e, mx1:mx2]
    top_prof = 0.55 * np.median(top_strip, axis=1) + 0.45 * np.percentile(top_strip, 70, axis=1)
    t_off = _pick_nearest_strong_peak(top_prof, from_end=True, rel_thr=0.52, min_abs=10.0)
    y1 = ty_s + (t_off if t_off is not None else (int(np.argmax(top_prof)) if len(top_prof) > 0 else 0))

    # 하단 경계 (윗면 하단 + 입체 베벨 두께 포함!)
    by_s = min(h - 8, ty2 + 3)
    by_e = min(h - 4, max(ref_y2, ty2) + pad_y_bot)
    bot_strip = eh[by_s:by_e, mx1:mx2]
    bot_prof = 0.55 * np.median(bot_strip, axis=1) + 0.45 * np.percentile(bot_strip, 70, axis=1)

    if len(bot_prof) > 0:
        b_max = float(bot_prof.max())
        b_peaks: list[int] = []
        for i in range(len(bot_prof)):
            v = float(bot_prof[i])
            if v >= max(10.0, b_max * 0.44):
                if (i == 0 or v >= bot_prof[i - 1]) and (i == len(bot_prof) - 1 or v >= bot_prof[i + 1]):
                    b_peaks.append(i)
        if not b_peaks:
            b_idx = int(np.argmax(bot_prof))
        else:
            # 텍스트에서 가장 가까운 강한 피크(윗면 하단)로부터 아래 16px 이내의 베벨 바닥 피크까지 포함
            first_b = b_peaks[0]
            bevel_cands = [p for p in b_peaks if first_b <= p <= first_b + 16]
            if len(bevel_cands) >= 2:
                cand_p = max(bevel_cands)
                strip_l = float(np.median(maps["lab"][by_s + first_b : by_s + cand_p + 1, mx1:mx2, 0]))
                if strip_l >= max(26.0, float(tile_lab[0]) * 0.34):
                    b_idx = cand_p
                else:
                    b_idx = first_b
            else:
                b_idx = first_b
        y2 = by_s + b_idx + 1
    else:
        y2 = max(ref_y2, ty2 + 12)

    if y2 - y1 < 20:
        y1, y2 = ref_y1, ref_y2

    # 좌/우 경계 스냅 (상/하 코너 제외 구간에서 텍스트로부터 가장 가까운 강한 수직 경계 선택)
    inset_y = max(4, min(12, int(round((y2 - y1) * 0.16))))
    vy1 = min(y2 - 4, y1 + inset_y)
    vy2 = max(vy1 + 4, y2 - inset_y)

    lx_s = max(4, min_x1, min(ref_x1, tx1) - pad_x)
    lx_e = max(lx_s + 2, min(max_x2, tx1 - 4))
    rx_s = min(w - 6, max(min_x1, tx2 + 4))
    rx_e = min(w - 4, max_x2, max(ref_x2, tx2) + pad_x)

    l_strip = ev[vy1:vy2, lx_s:lx_e] if lx_e > lx_s else np.zeros((max(1, vy2 - vy1), 0), dtype=np.float32)
    r_strip = ev[vy1:vy2, rx_s:rx_e] if rx_e > rx_s else np.zeros((max(1, vy2 - vy1), 0), dtype=np.float32)
    l_prof = (
        0.55 * np.median(l_strip, axis=0) + 0.45 * np.percentile(l_strip, 70, axis=0)
        if l_strip.size > 0
        else np.zeros(0, dtype=np.float32)
    )
    r_prof = (
        0.55 * np.median(r_strip, axis=0) + 0.45 * np.percentile(r_strip, 70, axis=0)
        if r_strip.size > 0
        else np.zeros(0, dtype=np.float32)
    )

    # 텍스트에서 바깥쪽으로 첫 번째 강한 물리 경계 스냅 (화살표/판 외곽선 오탐 원천 차단!)
    l_off = _pick_nearest_strong_peak(l_prof, from_end=True, rel_thr=0.35, min_abs=14.0)
    r_off = _pick_nearest_strong_peak(r_prof, from_end=False, rel_thr=0.35, min_abs=14.0)

    x1 = (lx_s + l_off) if l_off is not None else ref_x1
    x2 = (rx_s + r_off + 1) if r_off is not None else ref_x2
    if x2 - x1 < 24:
        x1, x2 = ref_x1, ref_x2

    # 스냅 후 이웃 경계 & 최대 폭 비율 Hard Clamp
    x1, x2 = _clamp_tile_x_to_bounds_and_width(
        x1, x2, nx1, nx2, (min_x1, max_x2), w, max_width_ratio
    )
    x1, y1, x2, y2 = _clip_bbox_xyxy(x1, y1, x2, y2, w, h)
    radius = _estimate_corner_radius(maps, x1, y1, x2, y2, min_r=4, max_r=16, default_r=10.0)
    return x1, y1, x2, y2, radius


def _align_tile_grid_groups(
    tile_records: list[dict[str, Any]],
    scene_graph: dict[str, Any],
    w: int,
    h: int,
) -> None:
    """형제 타일 격자 정보(`grid_group` 또는 자동 열 클러스터링)로 가려져 축소된 타일 변을 외삽 정합한다."""
    if len(tile_records) < 2:
        return

    # 1) grid_group + grid_col 기반 열(column) 그룹핑 (없으면 x 중심 및 폭 유사도로 자동 열 그룹핑)
    groups: dict[str, list[dict[str, Any]]] = {}
    ungrouped: list[dict[str, Any]] = []
    for rec in tile_records:
        attrs = rec["node"].get("attrs") or {}
        gg = attrs.get("grid_group")
        gcol = attrs.get("grid_col")
        if gg is not None and gcol is not None:
            groups.setdefault(f"sg_{gg}_col_{gcol}", []).append(rec)
        else:
            ungrouped.append(rec)

    if ungrouped:
        used = [False] * len(ungrouped)
        g_idx = 0
        for i, rec_i in enumerate(ungrouped):
            if used[i]:
                continue
            used[i] = True
            grp = [rec_i]
            cx_i = 0.5 * (rec_i["x1"] + rec_i["x2"])
            bw_i = rec_i["x2"] - rec_i["x1"]
            for j in range(i + 1, len(ungrouped)):
                if used[j]:
                    continue
                rec_j = ungrouped[j]
                cx_j = 0.5 * (rec_j["x1"] + rec_j["x2"])
                bw_j = rec_j["x2"] - rec_j["x1"]
                if abs(cx_i - cx_j) <= max(28.0, 0.18 * max(bw_i, bw_j)) and (
                    min(bw_i, bw_j) / float(max(1, max(bw_i, bw_j))) >= 0.72
                ):
                    used[j] = True
                    grp.append(rec_j)
            if len(grp) >= 2:
                groups[f"auto_{g_idx}"] = grp
                g_idx += 1

    # 2) 같은 열(column) 형제 타일들의 좌/우/높이 정합 (원근 기울기 선형 보간 지원)
    for grp in groups.values():
        if len(grp) < 2:
            continue
        grp.sort(key=lambda r: r["y1"])
        widths = np.array([r["x2"] - r["x1"] for r in grp], dtype=np.float32)
        heights = np.array([r["y2"] - r["y1"] for r in grp], dtype=np.float32)
        x1s = np.array([r["x1"] for r in grp], dtype=np.float32)
        x2s = np.array([r["x2"] for r in grp], dtype=np.float32)
        yc = np.array([0.5 * (r["y1"] + r["y2"]) for r in grp], dtype=np.float32)

        med_w = float(np.median(widths))
        med_h = float(np.median(heights))
        med_x1 = float(np.median(x1s))
        med_x2 = float(np.median(x2s))

        # 원근 사다리꼴 열(행이 내려갈수록 x1이 단조 변화)인지 판별
        is_mono_x1 = len(grp) >= 3 and (
            all(x1s[k] > x1s[k + 1] + 6.0 for k in range(len(grp) - 1))
            or all(x1s[k] + 6.0 < x1s[k + 1] for k in range(len(grp) - 1))
        )

        # 3개 이상이면 가장 정상적인(가림 적은) 상/하 타일로 원근 선형 추정 가능
        for idx, rec in enumerate(grp):
            cur_w = rec["x2"] - rec["x1"]
            cur_h = rec["y2"] - rec["y1"]
            has_occ = bool((rec["node"].get("attrs") or {}).get("occluded_corners"))
            # 좌/우가 형제 중앙값보다 8px 이상 안쪽으로 파고든 경우(소품 가림으로 인한 축소) 외삽 복원
            # 단, 원근 사다리꼴 열의 비가림 끝단 타일은 원근 기울기를 보존한다.
            if rec["x1"] > med_x1 + 8.0 and cur_w < med_w - 6.0:
                if not (is_mono_x1 and not has_occ and idx in (0, len(grp) - 1)):
                    rec["x1"] = int(round(med_x1))
                    rec["grid_extrapolated"] = True
            if rec["x2"] < med_x2 - 8.0 and cur_w < med_w - 6.0:
                # 3개 이상이고 중간 타일이면 위/아래 타일의 선형 보간 사용
                if len(grp) >= 3 and 0 < idx < len(grp) - 1:
                    t_frac = (yc[idx] - yc[0]) / max(1.0, yc[-1] - yc[0])
                    interp_x2 = x2s[0] + t_frac * (x2s[-1] - x2s[0])
                    rec["x2"] = int(round(max(rec["x2"], interp_x2)))
                else:
                    rec["x2"] = int(round(med_x2))
                rec["grid_extrapolated"] = True
            # 높이도 가림으로 인해 비정상적으로 축소된 경우 중앙 높이로 보완
            if cur_h < med_h * 0.84:
                diff_h = int(round(med_h - cur_h))
                rec["y1"] = max(4, rec["y1"] - diff_h // 2)
                rec["y2"] = min(h - 4, rec["y2"] + (diff_h - diff_h // 2))
                rec["grid_extrapolated"] = True
            rec["x1"], rec["y1"], rec["x2"], rec["y2"] = _clip_bbox_xyxy(rec["x1"], rec["y1"], rec["x2"], rec["y2"], w, h)


def _detect_tile_occlusion_and_amodal_restore(
    img_rgb: np.ndarray,
    maps: dict[str, np.ndarray],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    alpha_tile: np.ndarray,
    solid_text_mask: np.ndarray,
    node: dict[str, Any],
    scene_graph: dict[str, Any],
    *,
    grid_extrapolated: bool = False,
) -> tuple[np.ndarray, bool]:
    """3D 타일 내부의 가림 픽셀(`M_occ`)을 검출하고 Context-Isolated ROI에서 LaMa Amodal 복원한다."""
    h, w = img_rgb.shape[:2]
    pad = 24
    rx1, ry1, rx2, ry2 = _clip_bbox_xyxy(x1 - pad, y1 - pad, x2 + pad, y2 + pad, w, h)
    roi_rgb = img_rgb[ry1:ry2, rx1:rx2].copy()
    roi_lab = maps["lab"][ry1:ry2, rx1:rx2]
    roi_tile = alpha_tile[ry1:ry2, rx1:rx2] >= 0.5
    roi_txt = (
        cv2.dilate((solid_text_mask[ry1:ry2, rx1:rx2] > 127).astype(np.uint8) * 255, np.ones((5, 5), np.uint8)) > 127
        if solid_text_mask is not None
        else np.zeros(roi_tile.shape, dtype=bool)
    )

    rh, rw = roi_tile.shape[:2]
    tile_h = max(1, y2 - y1)
    bevel_split_y = max(0, min(rh, (y2 - ry1) - max(8, int(round(tile_h * 0.22)))))

    # 1) 타일 상단면의 순수 재질 대표 Lab 분포 (중앙부, 텍스트 제외)
    pure_top = roi_tile.copy()
    pure_top[bevel_split_y:, :] = False
    pure_top &= ~roi_txt
    # 가림이 주로 발생하는 외곽 12px 테두리를 제외한 중앙 코어에서 대표색 추출
    core_mask = cv2.erode(pure_top.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    sample_mask = core_mask if int(core_mask.sum()) >= 80 else pure_top
    if int(sample_mask.sum()) < 30:
        return img_rgb, False

    top_samples = roi_lab[sample_mask]
    top_med = np.median(top_samples, axis=0)
    # [v5.2.7] 어두운 내부를 가진 금테 배너/카드(top_med_L < 55)는 외곽 금색 장식 테두리가
    # 3D 가림 개체(occluder)로 오인되어 뭉개지는 것을 방지하기 위해 Amodal 가림 복원을 생략한다.
    if float(top_med[0]) < 55.0:
        return img_rgb, False
    top_de_all = np.linalg.norm(top_samples - top_med[None, :], axis=1)
    top_de_med = float(np.median(top_de_all))
    top_de_mad = float(np.median(np.abs(top_de_all - top_de_med))) + 1.5

    # 하단 베벨 영역 대표 Lab (가림 오탐 방지)
    pure_bevel = roi_tile.copy()
    pure_bevel[:bevel_split_y, :] = False
    pure_bevel &= ~roi_txt
    if int(pure_bevel.sum()) >= 30:
        bev_med = np.median(roi_lab[pure_bevel], axis=0)
    else:
        bev_med = top_med.copy()
        bev_med[0] = max(20.0, bev_med[0] - 25.0)

    # 2) Scene Graph OCCLUDES 엣지 힌트 마스크 확인
    node_id = str(node.get("id", ""))
    occ_hint_mask = np.zeros((rh, rw), dtype=bool)
    has_sg_occluder = False
    if node_id:
        occ_ids = {
            str(e.get("src"))
            for e in scene_graph.get("edges", [])
            if e.get("type") == "OCCLUDES" and str(e.get("dst")) == node_id
        }
        if occ_ids:
            has_sg_occluder = True
            for n in scene_graph.get("nodes", []):
                if str(n.get("id")) in occ_ids and n.get("bbox"):
                    ob = n["bbox"]
                    ox1, oy1 = max(0, int(ob[0]) - rx1), max(0, int(ob[1]) - ry1)
                    ox2, oy2 = min(rw, int(ob[0] + ob[2]) - rx1), min(rh, int(ob[1] + ob[3]) - ry1)
                    if ox2 > ox1 and oy2 > oy1:
                        occ_hint_mask[oy1:oy2, ox1:ox2] = True

    # 3) 이질적 가림 픽셀(M_occ) 검출
    de_top = np.linalg.norm(roi_lab - top_med[None, None, :], axis=2)
    de_bev = np.linalg.norm(roi_lab - bev_med[None, None, :], axis=2)
    de_min = np.where(np.arange(rh)[:, None] >= bevel_split_y, np.minimum(de_top, de_bev), de_top)

    # 임계값: Scene Graph OCCLUDES 힌트나 격자 외삽이 있으면 약간 민감하게, 아니면 엄격하게
    thr_de = max(20.0 if (has_sg_occluder or grid_extrapolated) else 25.0, top_de_med + 4.2 * top_de_mad)
    # 또한 밝기가 타일보다 현저히 높거나(흰색 줄/기둥) 현저히 낮은(어두운 자동차/그림자 기둥) 이상치
    dl_abs = np.abs(roi_lab[:, :, 0] - top_med[0])
    raw_occ = roi_tile & (~roi_txt) & ((de_min > thr_de) | ((dl_abs > 38.0) & (de_min > 18.0)))

    # Scene Graph OCCLUDES 힌트와 겹치면 임계 완화
    if has_sg_occluder and occ_hint_mask.any():
        raw_occ |= roi_tile & (~roi_txt) & occ_hint_mask & (de_min > max(15.0, thr_de * 0.72))

    # 형태학적 정리 후, 반드시 타일 외곽 경계(테두리 7px 이내)에 접촉한 연결 성분만 채택!
    # (내부 고유의 나뭇결/콘크리트 얼룩 오탐 0% 보장)
    tile_eroded = cv2.erode(roi_tile.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    tile_border_band = roi_tile & (~tile_eroded)

    raw_u8 = cv2.morphologyEx(raw_occ.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    raw_u8 = cv2.morphologyEx(raw_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(raw_u8, connectivity=8)
    m_occ = np.zeros((rh, rw), dtype=bool)
    tile_area = max(1, int(roi_tile.sum()))

    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 45 or area > int(tile_area * 0.42):
            continue
        comp = labels == lbl
        # 외곽 경계 접촉 필수
        if int((comp & tile_border_band).sum()) < 8:
            continue
        m_occ |= comp

    if int(m_occ.sum()) < 45:
        return img_rgb, False

    # 4) Context-Isolated ROI 생성:
    #    타일 바깥(~roi_tile)을 타일 내부의 가려지지 않은 순수 최근접 픽셀 색으로 프리패딩!
    m_occ_dil = (cv2.dilate(m_occ.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 127) & roi_tile
    valid_tile_src = roi_tile & (~m_occ_dil) & (~roi_txt)
    if int(valid_tile_src.sum()) < 50:
        valid_tile_src = roi_tile & (~m_occ_dil)
    if int(valid_tile_src.sum()) < 20:
        return img_rgb, False

    # 최근접 순수 타일 픽셀로 타일 바깥 영역을 프리패딩 (외부 3D 소품 문맥 완전 차단!)
    _, nearest_idx = ndimage.distance_transform_edt(~valid_tile_src, return_indices=True)
    isolated_rgb = roi_rgb.copy()
    outside_tile = ~roi_tile
    isolated_rgb[outside_tile] = roi_rgb[nearest_idx[0][outside_tile], nearest_idx[1][outside_tile]]
    # 외부 프리패딩 영역에 가벼운 블러를 주어 인위적 줄무늬 방지
    iso_blur = cv2.GaussianBlur(isolated_rgb, (7, 7), 1.5)
    isolated_rgb[outside_tile] = iso_blur[outside_tile]

    # 5) Context-Isolated ROI에서 LaMa 인페인팅 실행
    inpaint_mask_u8 = m_occ_dil.astype(np.uint8) * 255
    restored_roi = _lazy_run_lama_inpaint(isolated_rgb, inpaint_mask_u8, max_side=768, feather_ksize=5)

    # 복원된 타일 픽셀을 원본 복사본의 타일 내부 가림 영역에만 부드럽게 합성
    blend = cv2.GaussianBlur(m_occ_dil.astype(np.float32), (5, 5), 0) * roi_tile.astype(np.float32)
    blend3 = blend[:, :, None]
    out_rgb = img_rgb.copy()
    merged_roi = np.clip(
        restored_roi.astype(np.float32) * blend3 + roi_rgb.astype(np.float32) * (1.0 - blend3),
        0,
        255,
    ).astype(np.uint8)
    out_rgb[ry1:ry2, rx1:rx2] = merged_roi

    logger.info(
        "3D 타일 Amodal 복원 완료: node=%s, occ_px=%d (%.1f%%)",
        node_id,
        int(m_occ_dil.sum()),
        100.0 * float(m_occ_dil.sum()) / float(tile_area),
    )
    return out_rgb, True


def _extract_3d_tiles_batch(
    img_rgb: np.ndarray,
    tile_nodes: list[dict[str, Any]],
    scene_graph: dict[str, Any],
    solid_text_mask: np.ndarray,
    maps: dict[str, np.ndarray],
    fastsam_raw: list[tuple[np.ndarray, float]] | None = None,
    texts: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """모든 `ui_tile_3d` 노드를 1차 개별 스냅(전/후 이웃 Hard Clamp) → 2차 형제 격자 정합 → Amodal 복원 순으로 일괄 추출한다."""
    h, w = img_rgb.shape[:2]

    # 유효 노드 및 seed bbox 사전 수집 (동일 행 인접 타일 Hard Clamp 기준)
    valid_entries: list[tuple[dict[str, Any], tuple[int, int, int, int]]] = []
    for node in tile_nodes:
        nb = node.get("bbox")
        if not nb or len(nb) < 4:
            continue
        seed_bbox = _clip_bbox_xyxy(nb[0], nb[1], nb[0] + nb[2], nb[1] + nb[3], w, h)
        valid_entries.append((node, seed_bbox))

    if not valid_entries:
        return []

    # Scene Graph에서 ALIGNED_GRID로 정합된 노드 ID 수집
    aligned_grid_ids: set[str] = set()
    for edge in scene_graph.get("edges", []) if isinstance(scene_graph, dict) else []:
        if edge.get("type") == "ALIGNED_GRID":
            if edge.get("src"):
                aligned_grid_ids.add(str(edge["src"]))
            if edge.get("dst"):
                aligned_grid_ids.add(str(edge["dst"]))

    all_seed_bboxes = [sb for _, sb in valid_entries]
    records: list[dict[str, Any]] = []

    for idx, (node, seed_bbox) in enumerate(valid_entries):
        node_id = str(node.get("id", ""))
        other_seeds = [sb for j, sb in enumerate(all_seed_bboxes) if j != idx]
        # 스냅 전: 동일 행(y 겹침 >= 40%) 좌/우 인접 타일 Hard Clamp 경계 산출
        pre_x_bounds = _compute_row_neighbor_x_bounds(seed_bbox, other_seeds, w, gap=4)
        # ALIGNED_GRID 정합 노드(및 모든 3D 타일)는 seed 폭 대비 1.35배 초과 스냅 차단
        is_aligned = (node_id in aligned_grid_ids) or ((node.get("attrs") or {}).get("grid_group") is not None)
        max_w_ratio = 1.35 if is_aligned else 1.35

        anchor_bbox = _get_node_text_anchor_bbox(node, solid_text_mask, texts, w, h)
        x1, y1, x2, y2, radius = _snap_single_3d_tile_box(
            img_rgb,
            maps,
            seed_bbox,
            anchor_bbox,
            solid_text_mask,
            fastsam_raw,
            x_bounds=pre_x_bounds,
            max_width_ratio=max_w_ratio,
        )
        records.append(
            {
                "node": node,
                "seed_bbox": seed_bbox,
                "max_w_ratio": max_w_ratio,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "radius": radius,
                "grid_extrapolated": False,
            }
        )

    def _apply_post_hard_clamp(recs: list[dict[str, Any]]) -> None:
        """스냅/격자 정합 후 동일 행(y 겹침 >= 40%) 이웃 타일 침범 차단 및 1.35배 폭 상한을 재적용한다."""
        cur_boxes = [(r["x1"], r["y1"], r["x2"], r["y2"]) for r in recs]
        seed_boxes = [r["seed_bbox"] for r in recs]
        for i, rec in enumerate(recs):
            sx1, sy1, sx2, sy2 = seed_boxes[i]
            cur_box = cur_boxes[i]
            other_cur = [b for j, b in enumerate(cur_boxes) if j != i]
            other_seed = [b for j, b in enumerate(seed_boxes) if j != i]
            # 원본 seed 이웃 경계와 현재 스냅 이웃 경계 중 더 엄격한(보수적) 상·하한 채택
            b_seed = _compute_row_neighbor_x_bounds((sx1, sy1, sx2, sy2), other_seed, w, gap=4)
            b_cur = _compute_row_neighbor_x_bounds(cur_box, other_cur, w, gap=4)
            strict_min_x1 = max(b_seed[0], b_cur[0])
            strict_max_x2 = min(b_seed[1], b_cur[1])
            if strict_min_x1 >= strict_max_x2 - 8:
                strict_bounds = b_seed
            else:
                strict_bounds = (strict_min_x1, strict_max_x2)

            nx1_c, nx2_c = _clamp_tile_x_to_bounds_and_width(
                rec["x1"],
                rec["x2"],
                sx1,
                sx2,
                strict_bounds,
                w,
                max_width_ratio=rec["max_w_ratio"],
            )
            if nx1_c != rec["x1"] or nx2_c != rec["x2"]:
                rec["x1"], rec["y1"], rec["x2"], rec["y2"] = _clip_bbox_xyxy(
                    nx1_c, rec["y1"], nx2_c, rec["y2"], w, h
                )
                rec["radius"] = _estimate_corner_radius(
                    maps, rec["x1"], rec["y1"], rec["x2"], rec["y2"], min_r=4, max_r=16, default_r=10.0
                )

    # 스냅 직후 1차 Hard Clamp
    _apply_post_hard_clamp(records)

    # 2차: 형제 타일 격자 정합 (가려져 축소된 모서리/변 외삽)
    _align_tile_grid_groups(records, scene_graph, w, h)

    # 격자 정합 직후 2차(최종) Hard Clamp
    _apply_post_hard_clamp(records)

    results: list[dict[str, Any]] = []
    for rec in records:
        x1, y1, x2, y2 = rec["x1"], rec["y1"], rec["x2"], rec["y2"]
        # [v5.2.5] 밝은 명판(금색 바 등)이 어두운 배경/구분선까지 과확장된 경우 좌·우 어두운 여백 정밀 트리밍
        if (x2 - x1) >= 80 and (y2 - y1) >= 24:
            sub_l_map = maps["lab"][y1 + 4 : max(y1 + 5, y2 - 4), x1:x2, 0]
            sub_t_map = (
                solid_text_mask[y1 + 4 : max(y1 + 5, y2 - 4), x1:x2] < 127
                if solid_text_mask is not None
                else np.ones(sub_l_map.shape, dtype=bool)
            )
            col_l = np.median(sub_l_map, axis=0)
            core_l_vals = sub_l_map[sub_t_map] if int(sub_t_map.sum()) >= 30 else sub_l_map.ravel()
            p75_l = float(np.percentile(core_l_vals, 75)) if core_l_vals.size > 0 else 0.0
            if p75_l >= 95.0:
                dark_thr = p75_l - 50.0
                # 우측에서 안쪽으로 어두운 배경 띠 제거
                trim_r = len(col_l)
                while trim_r > 40 and float(col_l[trim_r - 1]) < dark_thr:
                    trim_r -= 1
                if len(col_l) - trim_r >= 8:
                    x2 = x1 + trim_r + 2
                # 좌측에서 안쪽으로 어두운 배경 띠 제거
                trim_l = 0
                while trim_l < (x2 - x1) - 40 and float(col_l[trim_l]) < dark_thr:
                    trim_l += 1
                if trim_l >= 8:
                    x1 = x1 + max(0, trim_l - 2)
                x1, y1, x2, y2 = _clip_bbox_xyxy(x1, y1, x2, y2, w, h)
        radius = rec["radius"]
        alpha_f = _draw_rounded_rect_alpha(h, w, x1, y1, x2, y2, radius)
        mask_u8 = (alpha_f >= 0.5).astype(np.uint8) * 255
        if int((mask_u8 > 127).sum()) < 300:
            continue

        # 3차: 가림 픽셀 검출 및 Context-Isolated LaMa Amodal 복원
        tile_rgb, did_amodal = _detect_tile_occlusion_and_amodal_restore(
            img_rgb,
            maps,
            x1,
            y1,
            x2,
            y2,
            alpha_f,
            solid_text_mask,
            rec["node"],
            scene_graph,
            grid_extrapolated=bool(rec["grid_extrapolated"]),
        )

        # 밝은 크림/흰색 타일 여부 체크
        sub_l = float(np.median(maps["lab"][y1:y2, x1:x2, 0]))
        has_white = bool(sub_l >= 195.0)

        results.append(
            {
                "mask": mask_u8,
                "source_rgb": tile_rgb,
                "alpha_f": alpha_f,
                "bbox": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                "corner_radius": float(radius),
                "amodal_restored": did_amodal,
                "label": "ui_tile_3d",
                "layer_level": 2,
                "layer_tier": "ui_tile_3d",
                "material_type": "textured_3d",
                "needs_text_inpaint": True,
                "has_intentional_white": has_white,
                "node_id": str(rec["node"].get("id", "ui_tile_3d")),
            }
        )
    return results


# =============================================================================
# 5. 전용 추출기 4: `ui_ribbon` (톱니/물결 종이 리본 — 톱니 이빨 100% 보존)
# =============================================================================


def _extract_paper_ribbon(
    img_rgb: np.ndarray,
    node: dict[str, Any],
    solid_text_mask: np.ndarray,
    maps: dict[str, np.ndarray],
    texts: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """상/하단 수평 직선 스냅 + 좌/우 끝단 Lab 색차 영역성장 + GrabCut + Canny 스냅으로 종이 리본을 추출한다."""
    h, w = img_rgb.shape[:2]
    nb = node.get("bbox")
    if not nb or len(nb) < 4:
        return None
    seed_bbox = _clip_bbox_xyxy(nb[0], nb[1], nb[0] + nb[2], nb[1] + nb[3], w, h)
    anchor_bbox = _get_node_text_anchor_bbox(node, solid_text_mask, texts, w, h)
    nx1, ny1, nx2, ny2 = seed_bbox
    tx1, ty1, tx2, ty2 = anchor_bbox
    bw = max(60, nx2 - nx1)
    bh = max(24, ny2 - ny1)

    # 1) 상/하단 수평 직선 정밀 스냅 (중앙부 70% 폭 사용 — 좌우 톱니 제외)
    eh = (maps["sy"] * 0.8 + maps["de_v"] * 1.1) * maps["txt_weight"]
    mx1 = max(4, tx1 + int(round((tx2 - tx1) * 0.10)))
    mx2 = min(w - 4, tx2 - int(round((tx2 - tx1) * 0.10)))
    if mx2 - mx1 < 30:
        mx1, mx2 = max(4, tx1), min(w - 4, tx2)

    pad_y = max(32, int(round(bh * 0.55)))
    ty_s = max(4, min(ny1, ty1) - pad_y)
    ty_e = max(ty_s + 4, ty1 - 1)
    by_s = min(h - 6, ty2 + 1)
    by_e = min(h - 4, max(ny2, ty2) + pad_y)

    # 종이 내부 대표 밝기(L) 추정
    t_sub = (solid_text_mask[ty1:ty2, tx1:tx2] <= 127) if solid_text_mask is not None else np.ones((ty2 - ty1, tx2 - tx1), dtype=bool)
    lab_in = maps["lab"][ty1:ty2, tx1:tx2]
    paper_lab = np.median(lab_in[t_sub], axis=0) if int(t_sub.sum()) >= 30 else np.median(lab_in.reshape(-1, 3), axis=0)

    # 상단 스냅: 종이 윗면 시작 수평 에지
    top_prof = np.median(eh[ty_s:ty_e, mx1:mx2], axis=1)
    y1 = ty_s + int(np.argmax(top_prof)) if len(top_prof) > 0 else max(4, ny1)

    # 하단 스냅: 종이 밝은 면 -> 어두운 그림자 전환의 첫 강한 수평 에지 (그림자 배제)
    bot_prof = np.median(eh[by_s:by_e, mx1:mx2], axis=1)
    if len(bot_prof) > 0:
        # 밝기 급락 방향(위쪽이 밝고 아래쪽이 어두움) 가중치 추가
        g_strip = np.median(maps["gray"][by_s - 2 : by_e + 2, mx1:mx2], axis=1)
        drop = np.maximum(0.0, g_strip[:-4] - g_strip[4:]) if len(g_strip) >= 5 else np.zeros_like(bot_prof)
        if len(drop) == len(bot_prof):
            bot_score = bot_prof + drop * 1.4
        else:
            bot_score = bot_prof
        # 최강 피크 기준으로 위쪽(종이 하단 경계) 우선
        b_idx = _pick_outermost_peak(bot_score, prefer_low_idx=True, rel_thr=0.58, max_span_from_strongest=10, min_abs=10.0)
        y2 = by_s + (b_idx if b_idx is not None else int(np.argmax(bot_score))) + 1
    else:
        y2 = min(h - 4, ny2)

    if y2 - y1 < 20:
        y1, y2 = ny1, ny2

    # 2) 좌/우 대략적 탐색 ROI 설정 (종이 리본은 텍스트 좌/우로 상당히 여유가 있을 수 있음)
    pad_x = max(120, int(round(bw * 0.28)))
    rx1 = max(0, min(nx1, tx1) - pad_x)
    rx2 = min(w, max(nx2, tx2) + pad_x)
    ry1 = max(0, y1 - 14)
    ry2 = min(h, y2 + 14)

    roi_rgb = img_rgb[ry1:ry2, rx1:rx2]
    roi_lab = maps["lab"][ry1:ry2, rx1:rx2]
    rh, rw = roi_rgb.shape[:2]
    ly1, ly2 = y1 - ry1, y2 - ry1
    ltx1, ltx2 = max(0, tx1 - rx1), min(rw, tx2 - rx1)

    # 3) Lab 색차 + 색도(Chroma) 영역 성장으로 초기 종이 마스크 구축
    #    (램프 불빛을 받은 나무 책상은 밝아도 황갈색 색도(a*, b*)가 높으므로 chroma 필터로 완벽 차단!)
    de_paper = np.linalg.norm(roi_lab - paper_lab[None, None, :], axis=2)
    d_chroma = np.hypot(roi_lab[:, :, 1] - paper_lab[1], roi_lab[:, :, 2] - paper_lab[2])
    l_diff = paper_lab[0] - roi_lab[:, :, 0]  # 양수면 종이보다 어두움

    # 시드: [ly1+3 : ly2-3, ltx1 : ltx2] 내부
    seed_mask = np.zeros((rh, rw), dtype=bool)
    seed_mask[min(ly2 - 1, ly1 + 3) : max(ly1 + 1, ly2 - 3), ltx1:ltx2] = True

    # 영역 성장 가능 후보: [ly1 : ly2] 띠 안에서 종이 색/색도와 유사한 픽셀만 허용
    grow_cand = np.zeros((rh, rw), dtype=bool)
    grow_cand[ly1:ly2, :] = (de_paper[ly1:ly2, :] < 24.0) & (d_chroma[ly1:ly2, :] < 11.5) & (l_diff[ly1:ly2, :] < 24.0)
    grow_cand |= seed_mask

    # 좌/우 톱니 끝단의 수직 경계(Sx + de_h) 하드 스톱 장벽:
    # 텍스트 바깥쪽에서 강한 수직 에지 대역이 나타나면 그 바깥 12px 이후로의 누수 원천 차단!
    ev_roi = maps["sx"][ry1:ry2, rx1:rx2] * 0.7 + maps["de_h"][ry1:ry2, rx1:rx2] * 1.1
    band_ev = np.mean(ev_roi[ly1 + 4 : max(ly1 + 5, ly2 - 4), :], axis=0)
    if ltx1 > 12:
        l_win = band_ev[: ltx1 - 6]
        if len(l_win) > 0 and float(l_win.max()) >= 14.0:
            l_stop = _pick_nearest_strong_peak(l_win, from_end=True, rel_thr=0.52, min_abs=14.0)
            if l_stop is not None and l_stop > 12:
                grow_cand[:, : max(0, l_stop - 12)] = False
    if ltx2 + 12 < rw:
        r_win = band_ev[ltx2 + 6 :]
        if len(r_win) > 0 and float(r_win.max()) >= 14.0:
            r_stop = _pick_nearest_strong_peak(r_win, from_end=False, rel_thr=0.52, min_abs=14.0)
            if r_stop is not None:
                grow_cand[:, min(rw, ltx2 + 6 + r_stop + 12) :] = False

    # 텍스트 영역도 내부이므로 성장 허용
    if solid_text_mask is not None:
        grow_cand[ly1:ly2, ltx1:ltx2] = True

    # 시드와 연결된 단일 컴포넌트만 유지 (바깥 책상 위의 우연한 밝은 얼룩 차단)
    num_l, labels = cv2.connectedComponents(grow_cand.astype(np.uint8), connectivity=8)
    seed_labels = set(np.unique(labels[seed_mask])) - {0}
    grown = np.isin(labels, list(seed_labels))
    if int(grown.sum()) < 300:
        return None

    # 성장된 좌/우 대략적 끝단 확인
    gx_cols = np.where(grown.any(axis=0))[0]
    gx_min, gx_max = int(gx_cols.min()), int(gx_cols.max())

    # 4) GrabCut 정밀 분할 (좌/우 톱니 골짜기와 그림자를 픽셀 단위로 정밀 분리)
    gc_mask = np.full((rh, rw), cv2.GC_PR_BGD, dtype=np.uint8)
    # 상/하 직선 바깥쪽은 확실한 배경
    gc_mask[:ly1, :] = cv2.GC_BGD
    gc_mask[ly2:, :] = cv2.GC_BGD
    # 성장 끝단에서 10px 이상 바깥쪽은 확실한 배경
    if gx_min > 10:
        gc_mask[:, : gx_min - 10] = cv2.GC_BGD
    if gx_max + 10 < rw:
        gc_mask[:, gx_max + 10 :] = cv2.GC_BGD

    # 확실한 전경: 중앙부(끝단 24px 안쪽) 및 색차가 매우 작은 내부
    sure_fg = grown.copy()
    sure_fg = cv2.erode(sure_fg.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if gx_max - gx_min > 60:
        sure_fg[ly1 + 4 : max(ly1 + 5, ly2 - 4), gx_min + 24 : gx_max - 24] = True
    gc_mask[grown] = cv2.GC_PR_FGD
    gc_mask[sure_fg] = cv2.GC_FGD

    # 톱니 끝단 주변의 확실히 어두운 그림자 또는 고채도 나무 책상은 BGD 지정
    dark_bg = ((de_paper > 32.0) & (l_diff > 20.0)) | (d_chroma > 13.5)
    gc_mask[dark_bg & (~sure_fg)] = cv2.GC_BGD

    try:
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        roi_bgr = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR)
        cv2.grabCut(roi_bgr, gc_mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
        refined = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
    except Exception as exc:
        logger.warning("ui_ribbon GrabCut 폴백(영역성장 사용): %s", exc)
        refined = grown

    # 상/하 직선 클리핑 & 중앙부 구멍 100% 채우기
    refined[:ly1, :] = False
    refined[ly2:, :] = False
    # 시드 연결 성분만 유지
    num_l2, labels2 = cv2.connectedComponents(refined.astype(np.uint8), connectivity=8)
    s_lbls2 = set(np.unique(labels2[seed_mask])) - {0}
    if s_lbls2:
        refined = np.isin(labels2, list(s_lbls2))
    else:
        refined = grown

    # 내부 홀 채우기
    refined = ndimage.binary_fill_holes(refined)

    # 5) Canny + 방향성 에지 기반 좌/우 톱니 윤곽 정밀 스냅 (톱니 이빨 보존!)
    roi_gray_u8 = np.clip(maps["gray"][ry1:ry2, rx1:rx2], 0, 255).astype(np.uint8)
    canny = cv2.Canny(roi_gray_u8, 45, 130) > 0
    roi_sx = maps["sx"][ry1:ry2, rx1:rx2]

    left_xs = np.full(ly2 - ly1, -1, dtype=np.int32)
    right_xs = np.full(ly2 - ly1, -1, dtype=np.int32)

    for idx_y, y in enumerate(range(ly1, ly2)):
        row_fg = np.where(refined[y, :])[0]
        if len(row_fg) < 10:
            continue
        lx0, rx0 = int(row_fg.min()), int(row_fg.max())

        # 좌측 경계: ±3px 이내에 Canny 또는 강한 Sx 에지가 있으면 정밀 스냅
        ls_a, ls_b = max(0, lx0 - 3), min(rw - 1, lx0 + 3)
        c_pos = np.where(canny[y, ls_a : ls_b + 1])[0]
        if len(c_pos) > 0:
            # 가장 가까운 Canny 픽셀
            best_c = ls_a + int(c_pos[np.argmin(np.abs((ls_a + c_pos) - lx0))])
            lx_snap = best_c
        else:
            sx_seg = roi_sx[y, ls_a : ls_b + 1]
            lx_snap = (ls_a + int(np.argmax(sx_seg))) if float(sx_seg.max()) > 22.0 else lx0

        # 우측 경계: ±3px 이내 Canny/Sx 스냅
        rs_a, rs_b = max(0, rx0 - 3), min(rw - 1, rx0 + 3)
        c_pos_r = np.where(canny[y, rs_a : rs_b + 1])[0]
        if len(c_pos_r) > 0:
            best_cr = rs_a + int(c_pos_r[np.argmin(np.abs((rs_a + c_pos_r) - rx0))])
            rx_snap = best_cr
        else:
            sx_seg_r = roi_sx[y, rs_a : rs_b + 1]
            rx_snap = (rs_a + int(np.argmax(sx_seg_r))) if float(sx_seg_r.max()) > 22.0 else rx0

        left_xs[idx_y] = lx_snap
        right_xs[idx_y] = rx_snap

    # 누락 행 보간 및 1px 스파이크만 제거(k=3 메디안으로 톱니 이빨은 100% 보존)
    valid_rows = np.where((left_xs >= 0) & (right_xs > left_xs))[0]
    if len(valid_rows) < 10:
        return None
    all_idx = np.arange(len(left_xs))
    left_interp = np.interp(all_idx, valid_rows, left_xs[valid_rows])
    right_interp = np.interp(all_idx, valid_rows, right_xs[valid_rows])
    left_clean = ndimage.median_filter(np.round(left_interp).astype(np.int32), size=3)
    right_clean = ndimage.median_filter(np.round(right_interp).astype(np.int32), size=3)

    # 최종 마스크 조립 (상/하단은 깨끗한 직선, 좌/우는 톱니 이빨 그대로!)
    roi_final = np.zeros((rh, rw), dtype=np.uint8)
    for idx_y, y in enumerate(range(ly1, ly2)):
        lx = max(0, min(rw - 2, int(left_clean[idx_y])))
        rx = max(lx + 2, min(rw, int(right_clean[idx_y]) + 1))
        roi_final[y, lx:rx] = 255

    # 1px 부드러운 AA 알파 생성 (톱니 끝단 뭉개짐 방지를 위해 sigma=0.45)
    roi_alpha = cv2.GaussianBlur(roi_final.astype(np.float32) / 255.0, (3, 3), 0.45)
    # 상/하 직선 바깥 번짐 제거
    roi_alpha[: max(0, ly1 - 1), :] = 0.0
    roi_alpha[min(rh, ly2 + 1) :, :] = 0.0

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[ry1:ry2, rx1:rx2] = (roi_alpha >= 0.5).astype(np.uint8) * 255
    full_alpha = np.zeros((h, w), dtype=np.float32)
    full_alpha[ry1:ry2, rx1:rx2] = roi_alpha

    ys, xs = np.where(full_mask > 127)
    if len(xs) < 400:
        return None

    return {
        "mask": full_mask,
        "source_rgb": img_rgb,
        "alpha_f": full_alpha,
        "bbox": [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
        "label": "ui_ribbon",
        "layer_level": 3,
        "layer_tier": "ui_ribbon",
        "material_type": "paper_banner",
        "needs_text_inpaint": True,
        "has_intentional_white": True,
        "node_id": str(node.get("id", "ui_ribbon")),
    }


# =============================================================================
# 6. 공개 API: `extract_ui_cards`
# =============================================================================


def extract_ui_cards(
    img_rgb: np.ndarray,
    scene_graph: dict[str, Any],
    solid_text_mask: np.ndarray,
    fastsam_raw: list[tuple[np.ndarray, float]] | None = None,
    texts: list[dict[str, Any]] | None = None,
    bg_rgb: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Semantic Scene Graph(v5.0)의 UI 4종 노드를 정밀 추출하여 `magic_layer.py` 호환 리스트로 반환한다.

    Args:
        img_rgb: (H, W, 3) uint8 RGB 슬라이드 이미지.
        scene_graph: `build_scene_graph()`가 생성한 v5.0 장면 그래프 딕셔너리.
        solid_text_mask: (H, W) uint8 텍스트 마스크 (0/255).
        fastsam_raw: 선택적 FastSAM `(mask_u8, conf)` 리스트 (3D 타일 보조 힌트).
        texts: 선택적 OCR 텍스트 아이템 리스트.
        bg_rgb: 선택적 배경 이미지 (향후 반투명 알파 보정용 예약 인자).

    Returns:
        `magic_layer.py` `final_items` 호환 딕셔너리 리스트.
    """
    _ = bg_rgb  # 향후 반투명 배경 역보정 확장용 시그니처 유지
    if img_rgb is None or img_rgb.ndim != 3:
        return []
    nodes = scene_graph.get("nodes", []) if isinstance(scene_graph, dict) else []
    if not nodes:
        return []

    # UI 4종 노드 분류
    glass_nodes: list[dict[str, Any]] = []
    bubble_nodes: list[dict[str, Any]] = []
    tile_nodes: list[dict[str, Any]] = []
    ribbon_nodes: list[dict[str, Any]] = []

    for node in nodes:
        kind = _normalize_ui_kind(node)
        if kind == "ui_glass_bar":
            glass_nodes.append(node)
        elif kind == "ui_speech_bubble":
            bubble_nodes.append(node)
        elif kind == "ui_tile_3d":
            tile_nodes.append(node)
        elif kind == "ui_ribbon":
            ribbon_nodes.append(node)

    if not (glass_nodes or bubble_nodes or tile_nodes or ribbon_nodes):
        return []

    # 공통 방향성 에지·림·Lab 맵 1회 사전 계산
    maps = _compute_edge_and_rim_maps(img_rgb, solid_text_mask)
    items: list[dict[str, Any]] = []

    # 1) 반투명 프로스티드 유리 제목바
    for node in glass_nodes:
        try:
            res = _extract_glass_bar(img_rgb, node, solid_text_mask, maps, texts)
            if res is not None:
                items.append(res)
        except Exception as exc:
            logger.warning("ui_glass_bar 추출 실패(node=%s): %s", node.get("id"), exc)

    # 2) 반투명 말풍선 (꼬리 포함)
    for node in bubble_nodes:
        try:
            res = _extract_speech_bubble(img_rgb, node, solid_text_mask, maps, texts)
            if res is not None:
                items.append(res)
        except Exception as exc:
            logger.warning("ui_speech_bubble 추출 실패(node=%s): %s", node.get("id"), exc)

    # 3) 3D 입체 사각 타일 (형제 격자 정합 + Context-Isolated LaMa Amodal 복원)
    if tile_nodes:
        try:
            tile_items = _extract_3d_tiles_batch(
                img_rgb, tile_nodes, scene_graph, solid_text_mask, maps, fastsam_raw, texts
            )
            items.extend(tile_items)
        except Exception as exc:
            logger.warning("ui_tile_3d 일괄 추출 실패: %s", exc)

    # 4) 톱니/물결 종이 리본
    for node in ribbon_nodes:
        try:
            res = _extract_paper_ribbon(img_rgb, node, solid_text_mask, maps, texts)
            if res is not None:
                items.append(res)
        except Exception as exc:
            logger.warning("ui_ribbon 추출 실패(node=%s): %s", node.get("id"), exc)

    logger.info(
        "UI 도형 추출 완료: 총 %d개 (glass=%d, bubble=%d, tile=%d, ribbon=%d)",
        len(items),
        sum(1 for it in items if it["layer_tier"] == "ui_glass_bar"),
        sum(1 for it in items if it["layer_tier"] == "ui_speech_bubble"),
        sum(1 for it in items if it["layer_tier"] == "ui_tile_3d"),
        sum(1 for it in items if it["layer_tier"] == "ui_ribbon"),
    )
    return items
