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
import math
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
    *,
    is_tight: bool = False,
) -> dict[str, np.ndarray]:
    """방향성 에지(Sy, Sx), 밝은 림 응답(R_rim), Lab 색차 스텝 맵을 사전 계산한다."""
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_blur = cv2.GaussianBlur(gray, (9, 9), 2.0)
    # 밝은 림 응답: R_rim = max(0, G - G_blur)
    r_rim = np.maximum(0.0, gray - g_blur)

    # 1px 정밀 방향성 Sobel (부호 포함 gx/gy + 절대값 sx/sy)
    gray_s = cv2.GaussianBlur(gray, (3, 3), 0.7)
    gy = cv2.Sobel(gray_s, cv2.CV_32F, 0, 1, ksize=3)
    gx = cv2.Sobel(gray_s, cv2.CV_32F, 1, 0, ksize=3)
    sy = np.abs(gy)
    sx = np.abs(gx)

    # Lab 색차 3px 스텝 (재질 경계 강조)
    lab = cv2.cvtColor(cv2.GaussianBlur(img_rgb, (3, 3), 0.8), cv2.COLOR_RGB2LAB).astype(np.float32)
    step = 3
    de_v = np.zeros((h, w), dtype=np.float32)
    de_v[step : h - step, :] = np.linalg.norm(lab[step * 2 :, :] - lab[: h - step * 2, :], axis=2)
    de_h = np.zeros((h, w), dtype=np.float32)
    de_h[:, step : w - step] = np.linalg.norm(lab[:, step * 2 :] - lab[:, : w - step * 2], axis=2)

    # [v7.1] 텍스트 영역 에지 감쇄 가중치 맵:
    # tight_text_mask(+1px) 전달 시 3x3(+1px, 총 +2px)만 감쇄해 5~7px 근접 내부 림(s04 B등급 등) 감쇄 붕괴 0% 차단!
    # 일반 solid_text_mask(이미 ±5px 팽창) 폴백 시에는 추가 팽창 금지, 7x7 침식 코어만 감쇄.
    txt_weight = np.ones((h, w), dtype=np.float32)
    if solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w):
        t_bin_u8 = (solid_text_mask > 127).astype(np.uint8) * 255
        if int((t_bin_u8 > 127).sum()) > 0:
            if is_tight:
                t_att = cv2.dilate(t_bin_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 127
            else:
                t_er = cv2.erode(t_bin_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127
                t_att = t_er if int(t_er.sum()) >= 20 else (t_bin_u8 > 127)
            txt_weight[t_att] = 0.12

    return {
        "gray": gray,
        "lab": lab,
        "r_rim": r_rim,
        "gx": gx,
        "gy": gy,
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


def _expand_double_rim_4sides(
    maps: dict[str, np.ndarray],
    eh: np.ndarray,
    ev: np.ndarray,
    ix1: int,
    iy1: int,
    ix2: int,
    iy2: int,
    *,
    d_min: int = 5,
    d_max: int = 14,
    max_spread: int = 5,
    is_bubble: bool = True,
) -> tuple[int, int, int, int, bool]:
    """내부 경계 `(ix1, iy1, ix2, iy2)` 바깥 `d ∈ [d_min, d_max]` 구간에서
    최소 3변 이상 균일 거리의 2차 외곽 림을 탐지하면 최외곽 이중 테두리로 승격한다.

    - 감지된 변은 외곽 림 피크로 스냅하고, 꼬리·밝은 배경 등으로 약해진 나머지 1변은
      나머지 3변 두께 중앙값 `d_med` 기준으로 대칭 외삽(또는 `d_med ± 4px` 최외곽 스냅)한다.
    - 단일 테두리 도형(외곽 림 `< 3변`)은 원형 그대로 반환(`is_double_rim=False`)하여 100% 무회귀.
    """
    h, w = maps["gray"].shape[:2]
    bw = max(12, ix2 - ix1)
    bh = max(12, iy2 - iy1)
    mx1 = min(ix2 - 4, ix1 + max(6, min(14, int(round(bw * 0.12)))))
    mx2 = max(mx1 + 4, ix2 - max(6, min(14, int(round(bw * 0.12)))))
    my1 = min(iy2 - 4, iy1 + max(4, min(14, int(round(bh * 0.16)))))
    my2 = max(my1 + 4, iy2 - max(4, min(14, int(round(bh * 0.16)))))

    r_rim = maps["r_rim"]
    side_names = ("top", "bot", "left", "right")
    # 각 변별 d -> (outer_edge, outer_rim, score) 테이블 구축
    per_side_table: dict[str, dict[int, tuple[float, float, float]]] = {}

    for side in side_names:
        tbl: dict[int, tuple[float, float, float]] = {}
        for d in range(d_min, d_max + 1):
            if side == "top":
                y = iy1 - d
                if y < 2:
                    continue
                e_val = float(np.percentile(eh[y, mx1:mx2], 68))
                r_val = float(np.percentile(r_rim[y, mx1:mx2], 68))
            elif side == "bot":
                y = iy2 - 1 + d
                if y >= h - 2:
                    continue
                e_val = float(np.percentile(eh[y, mx1:mx2], 68))
                r_val = float(np.percentile(r_rim[y, mx1:mx2], 68))
            elif side == "left":
                x = ix1 - d
                if x < 2:
                    continue
                e_val = float(np.percentile(ev[my1:my2, x], 68))
                r_val = float(np.percentile(r_rim[my1:my2, x], 68))
            else:
                x = ix2 - 1 + d
                if x >= w - 2:
                    continue
                e_val = float(np.percentile(ev[my1:my2, x], 68))
                r_val = float(np.percentile(r_rim[my1:my2, x], 68))
            tbl[d] = (e_val, r_val, e_val + 3.0 * r_val)
        per_side_table[side] = tbl

    # 각 변에서 유효한 외곽 림 후보 d 목록(국소 피크 우선, outer_edge >= 42.0 or outer_rim >= 6.0)
    d_valid_max = min(d_max, 13) if is_bubble else d_max
    side_best: dict[str, tuple[int, float, float, float] | None] = {}
    side_valid_ds: dict[str, list[tuple[int, float, float, float]]] = {}

    for side in side_names:
        tbl = per_side_table[side]
        valids: list[tuple[int, float, float, float]] = []
        for d in range(d_min, d_valid_max + 1):
            if d not in tbl:
                continue
            ev_v, rm_v, sc_v = tbl[d]
            if ev_v >= 42.0 or rm_v >= 6.0:
                valids.append((d, ev_v, rm_v, sc_v))
        side_valid_ds[side] = valids
        if valids:
            # 림 응답과 에지 응답의 결합 점수가 가장 높은 대표 피크 선택
            side_best[side] = max(valids, key=lambda t: t[3])
        else:
            side_best[side] = None

    # 3변 이상이 균일 거리(max(d) - min(d) <= max_spread)에 동시 존재하는 최적 조합 탐색
    valid_sides = [s for s in side_names if side_valid_ds[s]]
    if len(valid_sides) < 3:
        return ix1, iy1, ix2, iy2, False

    best_combo: dict[str, tuple[int, float, float, float]] | None = None
    best_combo_key: tuple[int, float, float] = (-1, -1e9, -1e9)

    # 기준 거리 d0를 스윕하며 d0..d0+max_spread 창에 걸리는 변들의 최적 외곽 피크 조합 탐색
    for d0 in range(d_min, d_valid_max + 1):
        d1 = min(d_valid_max, d0 + max_spread)
        matched: dict[str, tuple[int, float, float, float]] = {}
        for side in valid_sides:
            in_win = [t for t in side_valid_ds[side] if d0 <= t[0] <= d1]
            if not in_win:
                continue
            # 창 내 최강 점수 대비 65% 이상인 후보 중 가장 바깥쪽(큰 d) 채택하여 림 외곽 포함
            max_sc = max(t[3] for t in in_win)
            strong_in_win = [t for t in in_win if t[3] >= max_sc * 0.65]
            matched[side] = max(strong_in_win, key=lambda t: (t[0], t[3]))
        if len(matched) < 3:
            continue
        ds = [v[0] for v in matched.values()]
        spread = max(ds) - min(ds)
        if spread > max_spread:
            continue
        tot_score = sum(v[3] for v in matched.values())
        key = (len(matched), -float(spread), tot_score)
        if key > best_combo_key:
            best_combo_key = key
            best_combo = matched

    if best_combo is None:
        return ix1, iy1, ix2, iy2, False

    d_med = int(round(float(np.median([v[0] for v in best_combo.values()]))))
    d_final: dict[str, int] = {}
    win_half = 3 if is_bubble else 4

    for side in side_names:
        if side in best_combo:
            d_final[side] = best_combo[side][0]
        else:
            # 누락된 1변: d_med ± win_half 창에서 유효한 최외곽 피크 탐색, 없으면 d_med 대칭 외삽
            tbl = per_side_table[side]
            win_cands = [
                (d, tbl[d][0], tbl[d][1], tbl[d][2])
                for d in range(max(d_min, d_med - win_half), min(d_max, d_med + win_half) + 1)
                if d in tbl and (tbl[d][0] >= 28.0 or tbl[d][1] >= 4.0)
            ]
            if win_cands:
                max_sc = max(c[3] for c in win_cands)
                outer_cands = [c for c in win_cands if c[3] >= max_sc * 0.55]
                d_final[side] = max(outer_cands, key=lambda c: c[0])[0]
            else:
                d_final[side] = d_med

    # [v6.8] Gap-Band 재질·휘도 진위 게이트:
    # 실제 이중 림 유리/아크릴 베젤은 갭(gap) 영역이 내부 면과 유사하거나 배경보다 밝고 림 응답이 강하다.
    # 반면 어두운 원목 그림자·배경 띠(L_inner - L_gap > 38)는 오승격을 차단하여 단일 테두리로 보존한다.
    lab_map = maps["lab"]
    tw_map = maps["txt_weight"]
    in_lab_roi = lab_map[my1:my2, mx1:mx2]
    in_tw_roi = tw_map[my1:my2, mx1:mx2]
    in_valid = in_lab_roi[in_tw_roi > 0.5]
    if in_valid.size < 30:
        in_valid = in_lab_roi.reshape(-1, 3)
    inner_lab = np.median(in_valid, axis=0).astype(np.float32)
    l_inner = float(inner_lab[0])

    auth_sides = 0
    strong_rim_or_close = 0
    for side in side_names:
        ds = int(d_final[side])
        if ds < 4:
            continue
        if side == "top":
            g_sl = lab_map[max(0, iy1 - ds + 1) : max(1, iy1 - 1), mx1:mx2]
            b_sl = lab_map[max(0, iy1 - ds - 8) : max(1, iy1 - ds - 1), mx1:mx2]
        elif side == "bot":
            g_sl = lab_map[min(h - 1, iy2 + 1) : min(h, iy2 + ds - 1), mx1:mx2]
            b_sl = lab_map[min(h - 1, iy2 + ds + 1) : min(h, iy2 + ds + 8), mx1:mx2]
        elif side == "left":
            g_sl = lab_map[my1:my2, max(0, ix1 - ds + 1) : max(1, ix1 - 1)]
            b_sl = lab_map[my1:my2, max(0, ix1 - ds - 8) : max(1, ix1 - ds - 1)]
        else:
            g_sl = lab_map[my1:my2, min(w - 1, ix2 + 1) : min(w, ix2 + ds - 1)]
            b_sl = lab_map[my1:my2, min(w - 1, ix2 + ds + 1) : min(w, ix2 + ds + 8)]
        if g_sl.size < 12 or b_sl.size < 12:
            continue
        gap_lab = np.median(g_sl.reshape(-1, 3), axis=0).astype(np.float32)
        bg_lab = np.median(b_sl.reshape(-1, 3), axis=0).astype(np.float32)
        l_gap = float(gap_lab[0])
        l_bg = float(bg_lab[0])
        de_gi = float(np.linalg.norm(gap_lab - inner_lab))
        de_gb = float(np.linalg.norm(gap_lab - bg_lab))
        # [v7.0] 최외곽 d_final이 밝은 림 중심(ds-1)보다 1~2px 바깥에 스냅될 수 있으므로 [ds-2..ds] 구간의 최대 림 응답(rm_peak)으로 평가
        rm_peak = max(
            float(per_side_table[side].get(d_chk, (0.0, 0.0, 0.0))[1])
            for d_chk in range(max(d_min, ds - 2), min(d_max, ds) + 1)
        )
        # 이중 림 유리 베젤 진위 그래프:
        # 1) 강한 백색 스펙큘러 유리 림(rm_peak >= 11.0): 겹친 형제 카드/배경 색과 무관하게 100% 진짜 유리 이중 테두리(s04 A/S/B등급)
        # 2) 투명 유리 베젤(L_gap >= L_bg + 10 & rm_peak >= 5.0)
        # 3) 불투명/유백색 베젤(L_in - L_gap <= 38 & (de_gi <= de_gb + 12 or L_gap >= L_bg + 12))
        # 반면 어두운 원목 투영 그림자(s13)는 rm_peak <= 4.6 이고 L_gap <= L_bg + 5 이므로 100% 차단!
        is_glass_bezel_side = (
            (rm_peak >= 11.0)
            or (l_gap >= l_bg + 10.0 and rm_peak >= 5.0)
            or ((l_inner - l_gap) <= 38.0 and (de_gi <= de_gb + 12.0 or l_gap >= l_bg + 12.0))
        )
        if is_glass_bezel_side:
            auth_sides += 1
            if rm_peak >= 5.5 or de_gi <= 28.0:
                strong_rim_or_close += 1
    if auth_sides < 3 or strong_rim_or_close < 2:
        return ix1, iy1, ix2, iy2, False

    # [v7.0] 4변 균일 베젤 두께 대칭 제약: d_med ± 2px 범위로 정렬하여 좌/우/상/하 두께 불균형 원천 해소!
    d_med_sym = int(round(float(np.median([d_final[s] for s in side_names]))))
    for side in side_names:
        d_final[side] = int(np.clip(d_final[side], max(d_min, d_med_sym - 2), min(d_max, d_med_sym + 2)))

    ox1 = max(2, ix1 - d_final["left"])
    oy1 = max(2, iy1 - d_final["top"])
    ox2 = min(w - 2, ix2 + d_final["right"])
    oy2 = min(h - 2, iy2 + d_final["bot"])
    return ox1, oy1, ox2, oy2, True


def _snap_glass_box_4sides(
    maps: dict[str, np.ndarray],
    seed_bbox: tuple[int, int, int, int],
    anchor_bbox: tuple[int, int, int, int],
    *,
    is_bubble: bool = False,
    neighbor_anchors: list[tuple[int, int, int, int]] | None = None,
    return_meta: bool = False,
) -> tuple[int, int, int, int, float] | tuple[int, int, int, int, float, dict[str, Any]]:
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

    # [v7.1] 형제 말풍선 anchor_bbox Hard Clamp (탐색 범위가 형제 텍스트/본체 침범 차단)
    if is_bubble and neighbor_anchors:
        for ox1, oy1, ox2, oy2 in neighbor_anchors:
            if min(tx2, ox2) > max(tx1, ox1) - 16:
                if oy2 <= ty1 + 4:
                    ty_s = max(ty_s, oy2 + 2)
                if oy1 >= ty2 - 4:
                    by_e = min(by_e, oy1 - 2)
        if ty_s >= ty_e:
            ty_s = max(4, ty_e - 4)
        if by_e <= by_s:
            by_e = min(h - 4, by_s + 4)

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
        # 1단계: 텍스트에서 가장 가까운 강한 내부(또는 단일) 림 피크 확보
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

    if not is_bubble:
        # [v7.2] 오염된 seed_bbox(nx1/nx2)가 주변 유리컵 등으로 퍼지지 않도록 anchor_bbox 기준 유한 창 우선 존중
        max_lr = min(115, max(55, int(bw * 0.22)))
        lx_s = max(4, max(tx1 - max_lr, min(nx1, tx1) - pad_x))
        rx_e = min(w - 4, min(tx2 + max_lr, max(nx2, tx2) + pad_x))
    else:
        lx_s = max(4, min(nx1, tx1) - pad_x)
        rx_e = min(w - 4, max(nx2, tx2) + pad_x)
    lx_e = max(lx_s + 4, tx1 - 3)
    rx_s = min(w - 6, tx2 + 3)

    if is_bubble and neighbor_anchors:
        for ox1, oy1, ox2, oy2 in neighbor_anchors:
            if min(ty2, oy2) > max(ty1, oy1) - 16:
                if ox2 <= tx1 + 4:
                    lx_s = max(lx_s, ox2 + 2)
                if ox1 >= tx2 - 4:
                    rx_e = min(rx_e, ox1 - 2)
        if lx_s >= lx_e:
            lx_s = max(4, lx_e - 4)
        if rx_e <= rx_s:
            rx_e = min(w - 4, rx_s + 4)

    def _v_prof(x_a: int, x_b: int) -> np.ndarray:
        strip = ev[vy1:vy2, x_a:x_b]
        if strip.size == 0:
            return np.zeros(0, dtype=np.float32)
        if is_bubble:
            return 0.45 * np.mean(strip, axis=0) + 0.55 * np.percentile(strip, 68, axis=0)
        cov = np.mean((strip > 12.0).astype(np.float32), axis=0)
        prof = np.mean(strip, axis=0) * (0.40 + 0.60 * cov)
        # [v7.1] 수직 구간 [vy1:vy2] 65% 이상 연속 림/에지(r_rim > 8 또는 sx > 18) 강제
        rim_sub = maps["r_rim"][vy1:vy2, x_a:x_b]
        sx_sub = maps["sx"][vy1:vy2, x_a:x_b]
        vert_cont = np.mean(((rim_sub > 8.0) | (sx_sub > 18.0)).astype(np.float32), axis=0)
        return np.where(vert_cont >= 0.65, prof, 0.0).astype(np.float32)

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

    # [v7.2] 유리 제목바 좌우 여백 대칭 가드 (좌측 유리컵 등 비대칭 오스냅 차단 + 이중 테두리 최외곽 피크 선택)
    if not is_bubble:
        pad_l = tx1 - x1
        pad_r = x2 - tx2
        sym_thr = max(36, min(44, int(0.10 * bw)))
        if abs(pad_l - pad_r) > sym_thr:
            if pad_l > pad_r:
                max_pad = max(14, pad_r + min(24, sym_thr // 2))
                new_lx_s = max(lx_s, tx1 - max_pad)
                if new_lx_s < lx_e:
                    sub_p = left_prof[new_lx_s - lx_s :]
                    if sub_p.size > 0 and float(sub_p.max()) >= 7.0:
                        sub_off = _pick_outermost_peak(
                            sub_p,
                            prefer_low_idx=True,
                            rel_thr=0.32,
                            max_span_from_strongest=28,
                            min_abs=7.0,
                        )
                        x1 = new_lx_s + (sub_off if sub_off is not None else int(np.argmax(sub_p)))
                    else:
                        rim_in = np.mean(maps["r_rim"][vy1:vy2, new_lx_s:lx_e], axis=0)
                        if rim_in.size > 0 and float(rim_in.max()) >= 4.0:
                            rim_off = _pick_outermost_peak(
                                rim_in,
                                prefer_low_idx=True,
                                rel_thr=0.32,
                                max_span_from_strongest=28,
                                min_abs=4.0,
                            )
                            x1 = new_lx_s + (rim_off if rim_off is not None else int(np.argmax(rim_in)))
                        else:
                            x1 = max(4, tx1 - max_pad)
            else:
                max_pad = max(14, pad_l + min(24, sym_thr // 2))
                new_rx_e = min(rx_e, tx2 + max_pad)
                if new_rx_e > rx_s:
                    sub_p = right_prof[: new_rx_e - rx_s]
                    if sub_p.size > 0 and float(sub_p.max()) >= 7.0:
                        sub_off = _pick_outermost_peak(
                            sub_p,
                            prefer_low_idx=False,
                            rel_thr=0.32,
                            max_span_from_strongest=28,
                            min_abs=7.0,
                        )
                        x2 = rx_s + (sub_off if sub_off is not None else int(np.argmax(sub_p))) + 1
                    else:
                        rim_in = np.mean(maps["r_rim"][vy1:vy2, rx_s:new_rx_e], axis=0)
                        if rim_in.size > 0 and float(rim_in.max()) >= 4.0:
                            rim_off = _pick_outermost_peak(
                                rim_in,
                                prefer_low_idx=False,
                                rel_thr=0.32,
                                max_span_from_strongest=28,
                                min_abs=4.0,
                            )
                            x2 = rx_s + (rim_off if rim_off is not None else int(np.argmax(rim_in))) + 1
                        else:
                            x2 = min(w - 4, tx2 + max_pad)

    # 내부(1차) 경계 저장 후 2차 이중 유리 테두리(Double-Rim) 승격 검증
    ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
    is_double_rim = False
    if is_bubble:
        # 2단계: 말풍선 4변 바깥 d ∈ [5, 14]px 구간에서 3변 이상 균일 외곽 림 탐지 시 이중 유리 승격
        # (형제 겹침 허용: neighbor_anchors로 자르지 않음)
        ox1, oy1, ox2, oy2, is_double_rim = _expand_double_rim_4sides(
            maps, eh, ev, ix1, iy1, ix2, iy2, d_min=5, d_max=14, max_spread=5, is_bubble=True
        )
        if is_double_rim:
            x1, y1, x2, y2 = ox1, oy1, ox2, oy2
    else:
        # 유리 제목바도 4변 바깥 d ∈ [5, 22]px에 3변 이상 균일 2차 외곽 림 존재 시 누락 변 최외곽 보강
        ox1, oy1, ox2, oy2, bar_dbl = _expand_double_rim_4sides(
            maps, eh, ev, ix1, iy1, ix2, iy2, d_min=5, d_max=22, max_spread=6, is_bubble=False
        )
        if bar_dbl:
            x1, y1, x2, y2 = ox1, oy1, ox2, oy2
            is_double_rim = True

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
    if return_meta:
        meta = {
            "inner_bbox": _clip_bbox_xyxy(ix1, iy1, ix2, iy2, w, h),
            "is_double_rim": bool(is_double_rim),
        }
        return x1, y1, x2, y2, radius, meta
    return x1, y1, x2, y2, radius


# =============================================================================
# 1.5. v7.0 회전각 추론 · 기울어진 원근 사변형 4변 피팅 · 해석적 AA · 내부 사진 보호
# =============================================================================


def _to_finite_angle(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    # (-90, 90] 정규화
    while f <= -90.0:
        f += 180.0
    while f > 90.0:
        f -= 180.0
    return f


def _weighted_median(values: list[float], weights: list[float]) -> float:
    if not values:
        return 0.0
    pairs = sorted(zip(values, weights), key=lambda p: p[0])
    total = sum(max(1e-3, float(w)) for _, w in pairs)
    acc = 0.0
    half = 0.5 * total
    for v, w in pairs:
        acc += max(1e-3, float(w))
        if acc >= half:
            return float(v)
    return float(pairs[-1][0])


def _resolve_node_rotation_deg(
    node: dict[str, Any],
    scene_graph: dict[str, Any] | None = None,
    texts: list[dict[str, Any]] | None = None,
) -> float:
    """UI 호스트 노드의 회전각(도)을 우선순위에 따라 추론한다.

    우선순위:
    1. `scene_graph["edges"]`의 `HOSTS_TEXT` / `TEXT_HOSTED_BY` 엣지 각도
    2. `node["attrs"]["angle_deg"]` / `node["attrs"]["rotation_deg"]` / `node["rotation_deg"]`
    3. 연결된 `texts`의 폭(width) 가중 중앙값
    """
    node_id = str(node.get("id") or "")
    edge_text_indices: list[int] = []

    # 1) scene_graph edges의 HOSTS_TEXT / TEXT_HOSTED_BY 각도
    if isinstance(scene_graph, dict) and node_id:
        edge_angles: list[float] = []
        edge_weights: list[float] = []
        for edge in scene_graph.get("edges", []) or []:
            etype = str(edge.get("type") or "").upper()
            if etype not in ("HOSTS_TEXT", "TEXT_HOSTED_BY"):
                continue
            src = str(edge.get("src") or "")
            dst = str(edge.get("dst") or "")
            if src != node_id and dst != node_id:
                continue
            for ti in (edge.get("text_indices") or []):
                if isinstance(ti, int):
                    edge_text_indices.append(ti)
            e_attrs = edge.get("attrs") or {}
            ang = (
                _to_finite_angle(edge.get("angle_deg"))
                if edge.get("angle_deg") is not None
                else _to_finite_angle(edge.get("rotation_deg"))
            )
            if ang is None:
                ang = (
                    _to_finite_angle(e_attrs.get("angle_deg"))
                    if e_attrs.get("angle_deg") is not None
                    else _to_finite_angle(e_attrs.get("rotation_deg"))
                )
            if ang is not None:
                w_e = float(edge.get("weight", 1.0)) if edge.get("weight") is not None else 1.0
                edge_angles.append(ang)
                edge_weights.append(max(1.0, w_e))
        if edge_angles:
            return _weighted_median(edge_angles, edge_weights)

    # 2) node attrs / node rotation_deg
    attrs = node.get("attrs") or {}
    for cand in (
        attrs.get("angle_deg"),
        attrs.get("rotation_deg"),
        node.get("rotation_deg"),
        node.get("angle_deg"),
    ):
        ang = _to_finite_angle(cand)
        if ang is not None:
            return ang

    # 3) 연결된 texts의 폭 가중 중앙값
    if texts:
        t_indices: list[int] = []
        for ti in (attrs.get("text_indices") or []):
            if isinstance(ti, int) and ti not in t_indices:
                t_indices.append(ti)
        for ti in edge_text_indices:
            if ti not in t_indices:
                t_indices.append(ti)

        # 명시적 text_indices가 없으면 bbox 중심 포함 텍스트 탐색
        if not t_indices and node.get("bbox") and len(node["bbox"]) >= 4:
            bx, by, bw, bh = [float(v) for v in node["bbox"][:4]]
            for idx, t in enumerate(texts):
                tb = t.get("bbox")
                if not tb or len(tb) < 4:
                    continue
                tcx = float(tb[0]) + 0.5 * float(tb[2])
                tcy = float(tb[1]) + 0.5 * float(tb[3])
                if (bx - 4.0) <= tcx <= (bx + bw + 4.0) and (by - 4.0) <= tcy <= (by + bh + 4.0):
                    t_indices.append(idx)

        t_angles: list[float] = []
        t_weights: list[float] = []
        for idx in t_indices:
            if not (0 <= idx < len(texts)):
                continue
            t = texts[idx]
            ang = _to_finite_angle(t.get("rotation_deg"))
            if ang is None:
                ang = _to_finite_angle(t.get("angle_deg"))
            if ang is None:
                continue
            tb = t.get("bbox")
            w_t = float(tb[2]) if (tb and len(tb) >= 4) else 10.0
            t_angles.append(ang)
            t_weights.append(max(1.0, w_t))

        if t_angles:
            return _weighted_median(t_angles, t_weights)

    return 0.0


def _intersect_normal_lines(
    n1: tuple[float, float],
    d1: float,
    n2: tuple[float, float],
    d2: float,
    c0: tuple[float, float],
) -> np.ndarray | None:
    """두 직선 n1·(p - c0) = d1, n2·(p - c0) = d2 의 교점을 구한다."""
    det = n1[0] * n2[1] - n1[1] * n2[0]
    if abs(det) < 1e-6:
        return None
    dx = (d1 * n2[1] - n1[1] * d2) / det
    dy = (n1[0] * d2 - d1 * n2[0]) / det
    return np.array([c0[0] + dx, c0[1] + dy], dtype=np.float32)


def _order_quad_tl_tr_br_bl(pts: np.ndarray, theta_rad: float) -> np.ndarray:
    """4개의 꼭짓점을 기준 기울기 방향 `theta_rad`에 맞춰 `[P_TL, P_TR, P_BR, P_BL]`로 정렬한다."""
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = np.mean(p, axis=0)
    u = np.array([math.cos(theta_rad), math.sin(theta_rad)], dtype=np.float32)
    n = np.array([-math.sin(theta_rad), math.cos(theta_rad)], dtype=np.float32)
    rel = p - c[None, :]
    pu = rel @ u
    pv = rel @ n

    # 상단 2개(pv 작은 쪽), 하단 2개(pv 큰 쪽)
    order_v = np.argsort(pv)
    top_pair = order_v[:2]
    bot_pair = order_v[2:]
    tl = top_pair[0] if pu[top_pair[0]] <= pu[top_pair[1]] else top_pair[1]
    tr = top_pair[1] if tl == top_pair[0] else top_pair[0]
    bl = bot_pair[0] if pu[bot_pair[0]] <= pu[bot_pair[1]] else bot_pair[1]
    br = bot_pair[1] if bl == bot_pair[0] else bot_pair[0]
    return np.stack([p[tl], p[tr], p[br], p[bl]], axis=0).astype(np.float32)


def _draw_quad_rounded_rect_alpha(
    h: int,
    w: int,
    quad_4pt: np.ndarray,
    homography_H: np.ndarray,
    canonical_wh: tuple[int, int] | list[int],
    radius: float,
    *,
    return_sdf: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """호모그래피 `H` 역매핑 기반 해석적 둥근 사각형 SDF + Jacobian 보정 1px 등방성 AA 알파 생성.

    원본 RGB 워핑 블러 0%를 보장하며, 위상적 내부 구멍 0% 불변식(`sdf <= -1.0 -> alpha_f = 1.0`)을 강제한다.
    """
    alpha = np.zeros((h, w), dtype=np.float32)
    sdf_full = np.full((h, w), 100.0, dtype=np.float32)

    q = np.asarray(quad_4pt, dtype=np.float32).reshape(4, 2)
    h_mat = np.asarray(homography_H, dtype=np.float64).reshape(3, 3)
    wc = max(4.0, float(canonical_wh[0]))
    hc = max(4.0, float(canonical_wh[1]))
    r = float(np.clip(radius, 0.0, 0.48 * min(wc, hc)))

    rx1 = max(0, int(math.floor(float(q[:, 0].min()))) - 4)
    ry1 = max(0, int(math.floor(float(q[:, 1].min()))) - 4)
    rx2 = min(w, int(math.ceil(float(q[:, 0].max()))) + 5)
    ry2 = min(h, int(math.ceil(float(q[:, 1].max()))) + 5)
    if rx2 <= rx1 or ry2 <= ry1:
        return (alpha, sdf_full) if return_sdf else alpha

    yy, xx = np.mgrid[ry1:ry2, rx1:rx2].astype(np.float64)
    denom = h_mat[2, 0] * xx + h_mat[2, 1] * yy + h_mat[2, 2]
    denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
    u = (h_mat[0, 0] * xx + h_mat[0, 1] * yy + h_mat[0, 2]) / denom
    v = (h_mat[1, 0] * xx + h_mat[1, 1] * yy + h_mat[1, 2]) / denom

    # 정규 좌표계 [0, Wc] x [0, Hc] 해석적 둥근 사각형 SDF
    cx = 0.5 * wc
    cy = 0.5 * hc
    hx = 0.5 * wc
    hy = 0.5 * hc
    du = u - cx
    dv = v - cy
    qx = np.abs(du) - (hx - r)
    qy = np.abs(dv) - (hy - r)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    sdf_c = outside + inside - r

    # 정확한 호모그래피 Jacobian ∂(u,v)/∂(x,y) 및 SDF 단위 법선으로 이미지 공간 등방성 1px 거리 보정
    du_dx = (h_mat[0, 0] - u * h_mat[2, 0]) / denom
    du_dy = (h_mat[0, 1] - u * h_mat[2, 1]) / denom
    dv_dx = (h_mat[1, 0] - v * h_mat[2, 0]) / denom
    dv_dy = (h_mat[1, 1] - v * h_mat[2, 1]) / denom

    sx_sign = np.where(du >= 0.0, 1.0, -1.0)
    sy_sign = np.where(dv >= 0.0, 1.0, -1.0)
    corner_out = (qx > 0.0) & (qy > 0.0)
    safe_out = np.maximum(outside, 1e-6)
    gs_u = np.where(corner_out, sx_sign * qx / safe_out, np.where(qx >= qy, sx_sign, 0.0))
    gs_v = np.where(corner_out, sy_sign * qy / safe_out, np.where(qx >= qy, 0.0, sy_sign))

    dsdf_dx = gs_u * du_dx + gs_v * dv_dx
    dsdf_dy = gs_u * du_dy + gs_v * dv_dy
    grad_mag = np.maximum(np.hypot(dsdf_dx, dsdf_dy), 1e-4)

    sdf_img = (sdf_c / grad_mag).astype(np.float32)
    alpha_roi = np.clip(0.5 - sdf_img, 0.0, 1.0).astype(np.float32)

    # 위상적 내부 구멍 0% 불변식: sdf <= -1.0 내부는 무조건 alpha_f = 1.0
    alpha_roi[sdf_img <= -1.0] = 1.0

    alpha[ry1:ry2, rx1:rx2] = alpha_roi
    sdf_full[ry1:ry2, rx1:rx2] = sdf_img
    return (alpha, sdf_full) if return_sdf else alpha


def _trim_exterior_mat_fringe(
    img_rgb: np.ndarray,
    maps: dict[str, np.ndarray],
    alpha_f: np.ndarray,
    solid_text_mask: np.ndarray | None = None,
    *,
    sdf_img: np.ndarray | None = None,
) -> np.ndarray:
    """반투명 경계(0.05 < alpha < 0.95) 중 배경 초록 매트와 가까운 외곽 프린지(ΔE_bg < 14 & ΔE_tile > 35)를 컷오프한다."""
    out = alpha_f.astype(np.float32, copy=True)
    h, w = out.shape[:2]
    band = (out > 0.05) & (out < 0.95)
    if not band.any():
        return out

    mask_fg = out >= 0.5
    if int(mask_fg.sum()) < 80:
        return out

    lab = maps["lab"]
    # 내부 순수 타일 대표 Lab (텍스트 제외)
    fg_u8 = mask_fg.astype(np.uint8) * 255
    core = cv2.erode(fg_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 127
    if solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w):
        txt_d = cv2.dilate((solid_text_mask > 127).astype(np.uint8) * 255, np.ones((5, 5), np.uint8)) > 127
        core_clean = core & (~txt_d)
        if int(core_clean.sum()) >= 40:
            core = core_clean
    if int(core.sum()) < 30:
        core = mask_fg
    tile_lab = np.median(lab[core], axis=0)

    # 외곽 4~14px 배경 링 대표 Lab
    dil_out = cv2.dilate(fg_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 127
    dil_in = cv2.dilate(fg_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 127
    bg_ring = dil_out & (~dil_in)
    if int(bg_ring.sum()) < 30:
        return out
    bg_lab = np.median(lab[bg_ring], axis=0)

    # 타일과 배경이 충분히 구분되는 경우에만 프린지 컷오프 적용
    if float(np.linalg.norm(bg_lab - tile_lab)) < 22.0:
        return out

    band_lab = lab[band]
    de_bg = np.linalg.norm(band_lab - bg_lab[None, :], axis=1)
    de_tile = np.linalg.norm(band_lab - tile_lab[None, :], axis=1)
    fringe_cut = (de_bg < 14.0) & (de_tile > 35.0)
    if fringe_cut.any():
        by, bx = np.where(band)
        out[by[fringe_cut], bx[fringe_cut]] = 0.0

    # 위상적 내부 구멍 0% 불변식 재보장
    if sdf_img is not None:
        out[sdf_img <= -1.0] = 1.0
    return out


def _estimate_quad_corner_radius(
    maps: dict[str, np.ndarray],
    homography_H: np.ndarray,
    canonical_wh: tuple[int, int],
    *,
    min_r: int = 0,
    max_r: int = 22,
    default_r: float = 10.0,
) -> float:
    """호모그래피 역변환을 통해 원근 사변형 4개 코너 원호(및 r=0 뾰족 꼭짓점) 위의 최적 반경 r을 추정한다."""
    h, w = maps["gray"].shape[:2]
    wc, hc = int(canonical_wh[0]), int(canonical_wh[1])
    lim_r = min(max_r, int(0.42 * min(wc, hc)))
    if lim_r < min_r:
        return float(max(float(min_r), min(default_r, 0.35 * min(wc, hc))))

    try:
        h_inv = np.linalg.inv(np.asarray(homography_H, dtype=np.float64))
    except np.linalg.LinAlgError:
        return float(default_r)

    resp = maps["r_rim"] * 2.0 + np.hypot(maps["sx"], maps["sy"]) * 0.45
    angles = np.linspace(0.15, math.pi * 0.5 - 0.15, 11)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    best_r = float(default_r)
    best_score = -1.0

    # r = 0 (뾰족 꼭짓점) 점수 비교: 각 코너 양옆 직선 [0..arm] 위의 에지/림 응답 측정
    sharp_score = -1.0
    if min_r <= 0:
        arm = min(8.0, max(4.0, 0.12 * min(wc, hc)))
        t_s = np.linspace(0.0, arm, 6)
        # 4개 코너의 두 직선변 (u, v) 샘플 (각 11점)
        sharp_u = [
            np.concatenate([t_s, np.zeros(5)]),
            np.concatenate([wc - t_s, np.full(5, float(wc))]),
            np.concatenate([t_s, np.zeros(5)]),
            np.concatenate([wc - t_s, np.full(5, float(wc))]),
        ]
        sharp_v = [
            np.concatenate([np.zeros(6), t_s[1:]]),
            np.concatenate([np.zeros(6), t_s[1:]]),
            np.concatenate([np.full(6, float(hc)), hc - t_s[1:]]),
            np.concatenate([np.full(6, float(hc)), hc - t_s[1:]]),
        ]
        sharp_vals: list[float] = []
        for uu, vv in zip(sharp_u, sharp_v):
            denom = h_inv[2, 0] * uu + h_inv[2, 1] * vv + h_inv[2, 2]
            denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
            xi = np.clip(np.round((h_inv[0, 0] * uu + h_inv[0, 1] * vv + h_inv[0, 2]) / denom).astype(np.int32), 0, w - 1)
            yi = np.clip(np.round((h_inv[1, 0] * uu + h_inv[1, 1] * vv + h_inv[1, 2]) / denom).astype(np.int32), 0, h - 1)
            sharp_vals.append(float(np.mean(resp[yi, xi])))
        sharp_vals.sort(reverse=True)
        sharp_score = float(np.mean(sharp_vals[:3]))
        best_score = sharp_score
        best_r = 0.0

    start_r = max(1, min_r)
    for r in range(start_r, lim_r + 1):
        u_list = [r - r * cos_a, wc - r + r * cos_a, r - r * cos_a, wc - r + r * cos_a]
        v_list = [r - r * sin_a, r - r * sin_a, hc - r + r * sin_a, hc - r + r * sin_a]
        arc_vals: list[float] = []
        for uu, vv in zip(u_list, v_list):
            denom = h_inv[2, 0] * uu + h_inv[2, 1] * vv + h_inv[2, 2]
            denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
            xi = np.clip(np.round((h_inv[0, 0] * uu + h_inv[0, 1] * vv + h_inv[0, 2]) / denom).astype(np.int32), 0, w - 1)
            yi = np.clip(np.round((h_inv[1, 0] * uu + h_inv[1, 1] * vv + h_inv[1, 2]) / denom).astype(np.int32), 0, h - 1)
            arc_vals.append(float(np.mean(resp[yi, xi])))
        arc_vals.sort(reverse=True)
        score = float(np.mean(arc_vals[:3]))
        # 뾰족 꼭짓점(r=0)이 이미 강한 에지 위에 있다면, 원호가 15% 이상 명확히 우세할 때만 둥근 모서리 채택
        margin = 1.15 if best_r == 0.0 and sharp_score > 0.0 else 1.0
        if score > best_score * margin:
            best_score = score
            best_r = float(r)

    return float(np.clip(best_r, min_r, lim_r))


def _norm_angle_45(deg: float) -> float:
    """각도(도)를 90° 주기로 정규화하여 `(-45.0, 45.0]` 범위로 반환한다."""
    a = ((float(deg) + 45.0) % 90.0) - 45.0
    if a <= -45.0:
        a += 90.0
    return float(a)


def _axis_deviation_deg(dx: float, dy: float) -> float:
    """벡터 `(dx, dy)`가 수평(0°/180°) 또는 수직(±90°) 축과 이루는 최소 편차각(도, 0~45)을 반환한다."""
    ang = math.degrees(math.atan2(float(dy), float(dx))) % 90.0
    return float(min(ang, 90.0 - ang))


def _order_quad_cw(pts: np.ndarray) -> np.ndarray:
    """4개 꼭짓점을 이미지 좌표계(x 우측, y 하향) 기준 시계 방향(CW)으로 정렬한다.

    시작 꼭짓점은 좌상단(x + y 최소; 동률이면 y 최소)으로 고정한다.
    """
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = np.mean(p, axis=0)
    angles = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    order = np.argsort(angles)
    q = p[order]
    # 좌상단 우선 시작점 회전 시프트
    sums = q[:, 0] + q[:, 1]
    start_idx = int(np.argmin(sums))
    q = np.roll(q, -start_idx, axis=0)
    # Signed area in image coords (x right, y down): > 0 이면 CW
    signed_area = 0.0
    for k in range(4):
        x0, y0 = float(q[k, 0]), float(q[k, 1])
        x1, y1 = float(q[(k + 1) % 4, 0]), float(q[(k + 1) % 4, 1])
        signed_area += (x0 * y1 - x1 * y0)
    if signed_area < 0.0:
        q = np.stack([q[0], q[3], q[2], q[1]], axis=0)
    return q.astype(np.float32)


def classify_object_geometry(
    mask_u8: np.ndarray,
    *,
    text_angle_deg: float = 0.0,
) -> dict[str, Any]:
    """객체 이진 마스크의 기하 형상을 5종 중 하나로 분류하고 초기 CW 사변형(`quad_init`)을 반환한다.

    반환 키:
        `geom_type`, `angle_deg`, `quad_init`, `extent_rot`, `iou_quad`,
        `iou_ellipse`, `solidity`, `is_sharp_corner_likely`, `confidence`.
    """
    fallback: dict[str, Any] = {
        "geom_type": "freeform_3d",
        "angle_deg": 0.0,
        "quad_init": None,
        "extent_rot": 0.0,
        "iou_quad": 0.0,
        "iou_ellipse": 0.0,
        "solidity": 0.0,
        "is_sharp_corner_likely": False,
        "confidence": 0.0,
    }
    if mask_u8 is None or mask_u8.ndim < 2:
        return fallback

    m_bin = (mask_u8 > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return fallback

    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if area < 25.0:
        return fallback

    perim = float(cv2.arcLength(cnt, True))
    circularity = float(4.0 * math.pi * area / max(perim * perim, 1e-6))

    hull = cv2.convexHull(cnt)
    hull_area = max(1.0, float(cv2.contourArea(hull)))
    solidity = float(np.clip(area / hull_area, 0.0, 1.0))

    rect = cv2.minAreaRect(cnt)
    rw, rh = max(1.0, float(rect[1][0])), max(1.0, float(rect[1][1]))
    aspect_rot = float(max(rw, rh) / min(rw, rh))
    extent_rot = float(np.clip(area / (rw * rh), 0.0, 1.0))

    box_pts = cv2.boxPoints(rect).astype(np.float32)
    edge_v = box_pts[1] - box_pts[0]
    theta_rot = _norm_angle_45(math.degrees(math.atan2(float(edge_v[1]), float(edge_v[0]))))

    # 로컬 ROI에서 고속 IoU 계산
    h_img, w_img = m_bin.shape[:2]
    bx, by, bw, bh = cv2.boundingRect(cnt)
    pad = 8
    rx1 = max(0, bx - pad)
    ry1 = max(0, by - pad)
    rx2 = min(w_img, bx + bw + pad)
    ry2 = min(h_img, by + bh + pad)
    roi_h, roi_w = max(2, ry2 - ry1), max(2, rx2 - rx1)
    roi_mask = m_bin[ry1:ry2, rx1:rx2] > 127

    def _poly_iou(poly_xy: np.ndarray) -> float:
        canvas = np.zeros((roi_h, roi_w), dtype=np.uint8)
        pts_local = np.round(poly_xy - np.array([[rx1, ry1]], dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(canvas, [pts_local], 255)
        p_bool = canvas > 127
        inter = int((roi_mask & p_bool).sum())
        union = int((roi_mask | p_bool).sum())
        return float(inter) / float(max(1, union))

    # quad_init 후보 1: minAreaRect 4꼭짓점
    best_quad = _order_quad_cw(box_pts)
    best_iou_quad = _poly_iou(best_quad)

    # quad_init 후보 2: convexHull approxPolyDP 4꼭짓점 (평행사변형·원근 사다리꼴·마름모 대응)
    hull_perim = max(1.0, float(cv2.arcLength(hull, True)))
    for eps_f in (0.015, 0.025, 0.035, 0.050, 0.070):
        approx = cv2.approxPolyDP(hull, eps_f * hull_perim, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            q_cand = _order_quad_cw(approx.reshape(4, 2).astype(np.float32))
            q_iou = _poly_iou(q_cand)
            if q_iou > best_iou_quad + 0.005:
                best_iou_quad = q_iou
                best_quad = q_cand

    # 최적 타원 피팅 IoU 계산
    iou_ellipse = 0.0
    try:
        ell = cv2.fitEllipse(cnt) if len(cnt) >= 5 else rect
        if (
            np.all(np.isfinite(ell[0]))
            and np.all(np.isfinite(ell[1]))
            and ell[1][0] >= 2.0
            and ell[1][1] >= 2.0
            and ell[1][0] <= roi_w * 3.0
            and ell[1][1] <= roi_h * 3.0
        ):
            ell_canvas = np.zeros((roi_h, roi_w), dtype=np.uint8)
            ell_local = ((float(ell[0][0]) - rx1, float(ell[0][1]) - ry1), (float(ell[1][0]), float(ell[1][1])), float(ell[2]))
            cv2.ellipse(ell_canvas, ell_local, 255, -1)
            e_bool = ell_canvas > 127
            inter_e = int((roi_mask & e_bool).sum())
            union_e = int((roi_mask | e_bool).sum())
            iou_ellipse = float(inter_e) / float(max(1, union_e))
    except Exception:
        iou_ellipse = 0.0

    # 4꼭짓점 대각선 및 4변 기하 지표 계산
    q = best_quad
    edges = np.array([q[(k + 1) % 4] - q[k] for k in range(4)], dtype=np.float32)
    edge_lens = np.linalg.norm(edges, axis=1)
    edge_ratio = float(np.min(edge_lens) / max(1e-6, float(np.max(edge_lens))))
    all_edges_axis_2deg = all(
        _axis_deviation_deg(float(edges[k, 0]), float(edges[k, 1])) <= 2.0
        for k in range(4)
    )

    d1 = q[2] - q[0]
    d2 = q[3] - q[1]
    d1_len = max(1e-6, float(np.linalg.norm(d1)))
    d2_len = max(1e-6, float(np.linalg.norm(d2)))
    cos_diag = float(np.clip(abs(float(np.dot(d1, d2))) / (d1_len * d2_len), 0.0, 1.0))
    diag_cross_deg = math.degrees(math.acos(cos_diag))  # [0, 90], 직교이면 90°
    diag_cross_ok = 78.0 <= diag_cross_deg <= 102.0

    d1_axis_dev = _axis_deviation_deg(float(d1[0]), float(d1[1]))
    d2_axis_dev = _axis_deviation_deg(float(d2[0]), float(d2[1]))
    diag_axes_ok = (d1_axis_dev <= 12.0) and (d2_axis_dev <= 12.0)

    # 5종 판별 규칙
    is_freeform = (solidity < 0.85) or (max(best_iou_quad, iou_ellipse) < 0.80)
    is_ellipse = (
        (iou_ellipse >= 0.90 and iou_ellipse > best_iou_quad + 0.025)
        or (circularity >= 0.82 and best_iou_quad < 0.88)
    )
    is_diamond = (best_iou_quad >= 0.84) and (
        (28.0 <= abs(theta_rot) <= 45.0 and aspect_rot <= 1.45 and extent_rot >= 0.80)
        or (diag_cross_ok and diag_axes_ok and edge_ratio >= 0.68)
    )
    is_axis_rect = (
        best_iou_quad >= 0.86
        and abs(theta_rot) < 1.5
        and abs(float(text_angle_deg)) < 1.5
        and all_edges_axis_2deg
    )

    if is_freeform:
        geom_type = "freeform_3d"
        quad_out: np.ndarray | None = None
        confidence = float(np.clip(1.0 - max(best_iou_quad, iou_ellipse), 0.2, 1.0))
    elif is_ellipse:
        geom_type = "ellipse_circle"
        quad_out = None
        confidence = float(np.clip(iou_ellipse, 0.0, 1.0))
    elif is_diamond:
        geom_type = "diamond"
        quad_out = best_quad
        confidence = float(np.clip(best_iou_quad, 0.0, 1.0))
    elif is_axis_rect:
        geom_type = "axis_rect"
        quad_out = best_quad
        confidence = float(np.clip(best_iou_quad, 0.0, 1.0))
    elif best_iou_quad >= 0.82:
        geom_type = "rotated_rect_or_quad"
        quad_out = best_quad
        confidence = float(np.clip(best_iou_quad, 0.0, 1.0))
    else:
        geom_type = "freeform_3d"
        quad_out = None
        confidence = float(np.clip(1.0 - best_iou_quad, 0.2, 1.0))

    # 뾰족 꼭짓점 가능성 추정: 꼭짓점 3px 반경 내 실제 마스크 존재 여부
    sharp_hits = 0
    if quad_out is not None:
        c_pt = np.mean(quad_out, axis=0)
        for k in range(4):
            # 꼭짓점에서 중심 쪽으로 1.5px 들어온 점 주변 3x3 확인
            vec = c_pt - quad_out[k]
            v_len = max(1e-6, float(np.linalg.norm(vec)))
            probe = quad_out[k] + (vec / v_len) * 1.5
            px = int(round(float(probe[0]) - rx1))
            py = int(round(float(probe[1]) - ry1))
            x0, x1 = max(0, px - 1), min(roi_w, px + 2)
            y0, y1 = max(0, py - 1), min(roi_h, py + 2)
            if x1 > x0 and y1 > y0 and roi_mask[y0:y1, x0:x1].any():
                sharp_hits += 1
    is_sharp = bool((geom_type == "diamond" and best_iou_quad >= 0.86) or (sharp_hits >= 3))

    return {
        "geom_type": geom_type,
        "angle_deg": float(theta_rot),
        "quad_init": quad_out,
        "extent_rot": float(extent_rot),
        "iou_quad": float(best_iou_quad),
        "iou_ellipse": float(iou_ellipse),
        "solidity": float(solidity),
        "is_sharp_corner_likely": is_sharp,
        "confidence": float(confidence),
    }


def _extract_local_object_mask(
    img_rgb: np.ndarray,
    maps: dict[str, np.ndarray],
    seed_bbox: tuple[int, int, int, int],
    *,
    anchor_bbox: tuple[int, int, int, int] | None = None,
    solid_text_mask: np.ndarray | None = None,
    fastsam_raw: list[tuple[np.ndarray, float]] | None = None,
) -> np.ndarray | None:
    """FastSAM 우선 → Lab 연결성분(CC) 폴백으로 로컬 UI 객체 이진 마스크(uint8 0/255)를 추출한다.

    텍스트 유무와 무관하게 동작한다.
    """
    h, w = img_rgb.shape[:2]
    nx1, ny1, nx2, ny2 = _clip_bbox_xyxy(seed_bbox[0], seed_bbox[1], seed_bbox[2], seed_bbox[3], w, h)
    if anchor_bbox is not None:
        ax1, ay1, ax2, ay2 = _clip_bbox_xyxy(anchor_bbox[0], anchor_bbox[1], anchor_bbox[2], anchor_bbox[3], w, h)
    else:
        ax1, ay1, ax2, ay2 = nx1, ny1, nx2, ny2

    seed_area = max(1, (nx2 - nx1) * (ny2 - ny1))
    anchor_area = max(1, (ax2 - ax1) * (ay2 - ay1))
    img_area = float(h * w)

    # 1) FastSAM 우선 탐색
    if fastsam_raw:
        best_sc = 0.0
        best_mask: np.ndarray | None = None
        for item in fastsam_raw:
            fm = item[0] if isinstance(item, (tuple, list)) else item
            if not isinstance(fm, np.ndarray) or fm.shape[:2] != (h, w):
                continue
            fm_bool = fm > 127
            f_area = int(fm_bool.sum())
            if f_area < 150 or f_area > int(img_area * 0.50):
                continue
            # 과도하게 크거나 작은 후보 배제
            if f_area < int(seed_area * 0.35) or f_area > int(seed_area * 5.0):
                continue
            cov_anchor = float(fm_bool[ay1:ay2, ax1:ax2].sum()) / float(anchor_area)
            inter_seed = int(fm_bool[ny1:ny2, nx1:nx2].sum())
            union_seed = f_area + seed_area - inter_seed
            iou_seed = float(inter_seed) / float(max(1, union_seed))
            if cov_anchor < 0.65 and iou_seed < 0.45:
                continue
            sc = 0.55 * iou_seed + 0.45 * cov_anchor
            if sc > best_sc:
                best_sc = sc
                best_mask = (fm_bool.astype(np.uint8) * 255)
        if best_mask is not None:
            return best_mask

    # 2) Lab 연결성분(CC) 폴백 (텍스트 유무 무관)
    bw, bh = max(16, nx2 - nx1), max(16, ny2 - ny1)
    pad_x = max(24, int(round(bw * 0.30)))
    pad_y = max(24, int(round(bh * 0.30)))
    rx1, ry1, rx2, ry2 = _clip_bbox_xyxy(nx1 - pad_x, ny1 - pad_y, nx2 + pad_x, ny2 + pad_y, w, h)

    lab_roi = maps["lab"][ry1:ry2, rx1:rx2]
    # 중앙 코어 샘플 (텍스트 제외)
    cx1 = max(nx1, nx1 + bw // 5)
    cx2 = min(nx2, nx2 - bw // 5)
    cy1 = max(ny1, ny1 + bh // 5)
    cy2 = min(ny2, ny2 - bh // 5)
    if cx2 <= cx1 + 4 or cy2 <= cy1 + 4:
        cx1, cy1, cx2, cy2 = nx1, ny1, nx2, ny2

    t_sub = (
        (solid_text_mask[cy1:cy2, cx1:cx2] <= 127)
        if (solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w))
        else np.ones((cy2 - cy1, cx2 - cx1), dtype=bool)
    )
    lab_core = maps["lab"][cy1:cy2, cx1:cx2]
    if int(t_sub.sum()) >= 20:
        ref_lab = np.median(lab_core[t_sub], axis=0)
    else:
        ref_lab = np.median(lab_core.reshape(-1, 3), axis=0)

    de = np.linalg.norm(lab_roi - ref_lab[None, None, :], axis=2)
    cand = de < 28.0

    # 텍스트 영역이 내부에 있으면 시드 연결 유지
    seed_local = np.zeros(cand.shape, dtype=bool)
    sy1, sy2 = max(0, cy1 - ry1), min(cand.shape[0], cy2 - ry1)
    sx1, sx2 = max(0, cx1 - rx1), min(cand.shape[1], cx2 - rx1)
    seed_local[sy1:sy2, sx1:sx2] = True
    cand |= seed_local
    if solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w):
        txt_in_seed = (solid_text_mask[ry1:ry2, rx1:rx2] > 127)
        txt_box = np.zeros(cand.shape, dtype=bool)
        txt_box[max(0, ny1 - ry1) : min(cand.shape[0], ny2 - ry1), max(0, nx1 - rx1) : min(cand.shape[1], nx2 - rx1)] = True
        cand |= (txt_in_seed & txt_box)

    num_l, labels = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    s_lbls = set(np.unique(labels[seed_local])) - {0}
    if not s_lbls:
        return None
    fg = np.isin(labels, list(s_lbls))
    fg = ndimage.binary_fill_holes(fg)
    if int(fg.sum()) < 120:
        return None

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[ry1:ry2, rx1:rx2] = fg.astype(np.uint8) * 255
    return full_mask


def _huber_irls_fit_line(
    pts: np.ndarray,
    weights_init: np.ndarray,
    n_init: np.ndarray,
    n_iter: int = 3,
) -> tuple[np.ndarray, float]:
    """2D 점 집합 `pts` `(N, 2)`에 대해 Huber-IRLS 3회 직선 피팅을 수행한다.

    반환: `(n_unit, d)` where `n_unit · p = d` and `n_unit · n_init > 0`.
    """
    w = np.maximum(1e-3, weights_init.astype(np.float64)).copy()
    n_cur = n_init.astype(np.float64)
    n_cur = n_cur / max(1e-9, float(np.linalg.norm(n_cur)))
    mean_p = np.average(pts, axis=0, weights=w)
    d_cur = float(np.dot(n_cur, mean_p))

    for _ in range(n_iter):
        res = pts @ n_cur - d_cur
        abs_res = np.abs(res)
        mad = float(np.median(abs_res))
        delta = max(1.5, 1.345 * max(0.5, 1.4826 * mad))
        huber_w = np.where(abs_res <= delta, 1.0, delta / np.maximum(abs_res, 1e-6))
        w_eff = weights_init * huber_w
        w_sum = float(np.sum(w_eff))
        if w_sum <= 1e-6:
            break
        mean_p = np.sum(pts * w_eff[:, None], axis=0) / w_sum
        diff = pts - mean_p[None, :]
        cov = (diff.T * w_eff) @ diff / w_sum
        eigvals, eigvecs = np.linalg.eigh(cov)
        n_new = eigvecs[:, 0]  # 최소 고유값 대응 고유벡터 = 법선
        if float(np.dot(n_new, n_init)) < 0.0:
            n_new = -n_new
        n_cur = n_new / max(1e-9, float(np.linalg.norm(n_new)))
        d_cur = float(np.dot(n_cur, mean_p))

    return n_cur.astype(np.float64), float(d_cur)


def _snap_quad_edges_subpixel(
    img_rgb: np.ndarray,
    maps: dict[str, np.ndarray],
    quad_init: np.ndarray,
    *,
    kind: str = "ui_tile_3d",
    solid_text_mask: np.ndarray | None = None,
    geom_type: str = "rotated_rect_or_quad",
) -> tuple[np.ndarray, dict[str, Any]]:
    """임의 각도 사변형(마름모·회전 사각형·원근 사다리꼴)의 4변을 서브픽셀 정밀도로 독립 피팅한다.

    - Stage A: CW 정렬 및 외향 단위 법선 `n_k` 계산
    - Stage B: 4변 독립 법선 1D 탐색 + Lab 극성 게이트 + 3점 포물선 서브픽셀 보간 + Huber-IRLS 3회 피팅
      (`θ_init ± 5°` 제약 없음; 피팅 법선이 초기 법선과 12° 이상 틀어지거나 유효점 < 40%이면 해당 변만 폴백)
    - Stage C: `kind == "ui_tile_3d"`일 때 `n_{k,y}^* > 0.30`인 모든 하향 변(마름모 하좌·하우 2변 포함)
      바깥쪽 `[+2, +18]` 구간에서 3D 베벨 2차 피크 탐색 및 확장
    - Stage D: 4직선 교점 `Q^*` 산출, 볼록성·면적비(0.55~1.65) 검증 및 `quad_info` 반환
    """
    h, w = img_rgb.shape[:2]
    is_glass = kind in ("ui_glass_bar", "ui_speech_bubble")

    # Stage A: CW 정렬 및 외향 단위 법선 n_k 계산
    q0 = _order_quad_cw(np.asarray(quad_init, dtype=np.float32).reshape(4, 2))
    centroid = np.mean(q0, axis=0).astype(np.float64)

    edge_lens = np.array([float(np.linalg.norm(q0[(k + 1) % 4] - q0[k])) for k in range(4)], dtype=np.float64)
    min_side = max(12.0, float(np.min(edge_lens)))
    r_search = max(8, min(18, int(round(0.14 * min_side))))

    gx_map = maps.get("gx")
    gy_map = maps.get("gy")
    if gx_map is None or gy_map is None:
        gray_s = cv2.GaussianBlur(maps["gray"], (3, 3), 0.7)
        gx_map = cv2.Sobel(gray_s, cv2.CV_32F, 1, 0, ksize=3)
        gy_map = cv2.Sobel(gray_s, cv2.CV_32F, 0, 1, ksize=3)
    r_rim = maps["r_rim"]
    lab_map = maps["lab"]
    txt_w = maps["txt_weight"]

    # quad_init 내부 대표 Lab 색 (텍스트 제외)
    poly_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [np.round(q0).astype(np.int32)], 255)
    inner_bool = poly_mask > 127
    if solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w):
        inner_nt = inner_bool & (solid_text_mask <= 127)
        if int(inner_nt.sum()) >= 30:
            inner_bool = inner_nt
    if int(inner_bool.sum()) >= 20:
        lab_in_med = np.median(lab_map[inner_bool], axis=0).astype(np.float32)
    else:
        cx_i = int(np.clip(round(centroid[0]), 0, w - 1))
        cy_i = int(np.clip(round(centroid[1]), 0, h - 1))
        lab_in_med = lab_map[cy_i, cx_i].astype(np.float32)

    cos_12deg = math.cos(math.radians(12.0))

    # [v6.8] 2-Stage Coarse-to-Fine: 대형 3D 타일(max_side >= 160)의 초기 4각형 오차(+20~38px) 보정
    # 연속 표면 검증(중간 구간이 타일 본체 색 유지)으로 인접 카드 오점프를 원천 차단한 상태에서 1차 조대 정합
    max_side = float(np.max(edge_lens))
    r_coarse = max(18, min(42, int(round(0.22 * min_side))))
    if (not is_glass) and kind == "ui_tile_3d" and max_side >= 160.0 and r_coarse > r_search:
        tc_grid = np.arange(-r_coarse, r_coarse + 1, 1.0, dtype=np.float64)
        n_tc = len(tc_grid)
        idx_zero = int(r_coarse)
        coarse_lines: list[tuple[np.ndarray, float]] = []
        coarse_moved = False
        for k in range(4):
            pa = q0[k].astype(np.float64)
            pb = q0[(k + 1) % 4].astype(np.float64)
            lk = max(1e-6, float(np.linalg.norm(pb - pa)))
            tk = (pb - pa) / lk
            nk = np.array([tk[1], -tk[0]], dtype=np.float64)
            mid_k = 0.5 * (pa + pb)
            if float(np.dot(mid_k - centroid, nk)) < 0.0:
                nk = -nk
            d0_k = float(np.dot(nk, mid_k))

            margin_f = min(0.16, 6.0 / lk)
            m_pts = max(16, min(40, int(round(lk / 4.0))))
            s_fracs = np.linspace(margin_f, 1.0 - margin_f, m_pts)
            q_pts = pa[None, :] + s_fracs[:, None] * (pb - pa)[None, :]

            px = q_pts[:, 0:1] + tc_grid[None, :] * nk[0]
            py = q_pts[:, 1:2] + tc_grid[None, :] * nk[1]
            xi = np.clip(np.round(px).astype(np.int32), 0, w - 1)
            yi = np.clip(np.round(py).astype(np.int32), 0, h - 1)
            in_b = (px >= 2.0) & (px <= w - 3.0) & (py >= 2.0) & (py <= h - 3.0)

            g_dir = np.abs(gx_map[yi, xi] * nk[0] + gy_map[yi, xi] * nk[1])
            tw = txt_w[yi, xi]
            xi_out = np.clip(np.round(px + 3.0 * nk[0]).astype(np.int32), 0, w - 1)
            yi_out = np.clip(np.round(py + 3.0 * nk[1]).astype(np.int32), 0, h - 1)
            xi_in = np.clip(np.round(px - 3.0 * nk[0]).astype(np.int32), 0, w - 1)
            yi_in = np.clip(np.round(py - 3.0 * nk[1]).astype(np.int32), 0, h - 1)
            lab_out = lab_map[yi_out, xi_out]
            lab_in = lab_map[yi_in, xi_in]
            de_step = np.linalg.norm(lab_out - lab_in, axis=2)
            de_in_tile = np.linalg.norm(lab_in - lab_in_med[None, None, :], axis=2)
            de_out_tile = np.linalg.norm(lab_out - lab_in_med[None, None, :], axis=2)
            de_cur_tile = np.linalg.norm(lab_map[yi, xi] - lab_in_med[None, None, :], axis=2)
            l_drop = lab_in[:, :, 0] - lab_out[:, :, 0]
            polarity_ok = ((de_out_tile > de_in_tile + 6.0) & (de_in_tile < 56.0)) | (
                (nk[1] > 0.30) & (l_drop > 12.0) & (lab_in[:, :, 0] > 30.0)
            )
            resp_c = np.where(in_b, (g_dir * 0.85 + de_step * 0.80) * tw * np.where(polarity_ok, 1.0, 0.22), 0.0)

            c_pts: list[np.ndarray] = []
            c_ws: list[float] = []
            for j in range(m_pts):
                row_r = resp_c[j].copy()
                # 바깥 방향(t > 12) 후보는 [0..t-3] 구간이 타일 표면과 연속일 때만 허용 (인접 카드 점프 차단)
                for idx_t in range(idx_zero + 13, n_tc):
                    if row_r[idx_t] < 10.0:
                        continue
                    seg_de = de_cur_tile[j, idx_zero + 1 : max(idx_zero + 2, idx_t - 2)]
                    if seg_de.size > 0 and float(np.median(seg_de)) > 44.0:
                        row_r[idx_t] = 0.0
                idx_m = int(np.argmax(row_r))
                v_m = float(row_r[idx_m])
                if v_m < 10.0:
                    continue
                c_pts.append(q_pts[j] + float(tc_grid[idx_m]) * nk)
                c_ws.append(math.sqrt(max(1.0, v_m)))

            n_c, d_c = nk.copy(), d0_k
            if len(c_pts) >= max(4, int(0.40 * m_pts)):
                nf, df = _huber_irls_fit_line(np.asarray(c_pts, dtype=np.float64), np.asarray(c_ws, dtype=np.float64), nk, n_iter=3)
                if float(np.dot(nf, nk)) >= cos_12deg:
                    if abs(df - d0_k) >= 6.0:
                        coarse_moved = True
                    n_c, d_c = nf, df
            coarse_lines.append((n_c, d_c))

        if coarse_moved:
            q_c_pts: list[np.ndarray | None] = []
            for k in range(4):
                na, da = coarse_lines[(k - 1) % 4]
                nb, db = coarse_lines[k]
                det_c = float(na[0] * nb[1] - na[1] * nb[0])
                if abs(det_c) < 1e-6:
                    q_c_pts.append(None)
                else:
                    q_c_pts.append(
                        np.array([(da * nb[1] - na[1] * db) / det_c, (na[0] * db - da * nb[0]) / det_c], dtype=np.float32)
                    )
            if all(p is not None for p in q_c_pts):
                cand_qc = _order_quad_cw(np.stack([p for p in q_c_pts if p is not None], axis=0).astype(np.float32))
                if np.all(np.isfinite(cand_qc)):
                    qc_int = np.round(cand_qc).astype(np.int32)
                    a0_c = max(1.0, float(cv2.contourArea(np.round(q0).astype(np.int32))))
                    a1_c = float(cv2.contourArea(qc_int))
                    if (
                        bool(cv2.isContourConvex(qc_int))
                        and (0.60 <= (a1_c / a0_c) <= 1.65)
                        and float(cand_qc[:, 0].min()) >= -16.0
                        and float(cand_qc[:, 0].max()) <= w + 16.0
                        and float(cand_qc[:, 1].min()) >= -16.0
                        and float(cand_qc[:, 1].max()) <= h + 16.0
                    ):
                        q0 = cand_qc
                        centroid = np.mean(q0, axis=0).astype(np.float64)
                        edge_lens = np.array([float(np.linalg.norm(q0[(k + 1) % 4] - q0[k])) for k in range(4)], dtype=np.float64)
                        min_side = max(12.0, float(np.min(edge_lens)))
                        r_search = max(8, min(14, int(round(0.10 * min_side))))

    fitted_lines: list[tuple[np.ndarray, float]] = []
    fit_ok_flags: list[bool] = []
    bevel_extended_edges: list[int] = []
    double_border_edges_cnt = 0

    # Stage B + Stage C: 4변 독립 피팅 및 3D 하향 베벨 확장
    t_grid = np.arange(-r_search, r_search + 1, 1.0, dtype=np.float64)
    n_t = len(t_grid)

    for k in range(4):
        pa = q0[k].astype(np.float64)
        pb = q0[(k + 1) % 4].astype(np.float64)
        lk = max(1e-6, float(np.linalg.norm(pb - pa)))
        tk = (pb - pa) / lk
        nk = np.array([tk[1], -tk[0]], dtype=np.float64)
        mid_k = 0.5 * (pa + pb)
        if float(np.dot(mid_k - centroid, nk)) < 0.0:
            nk = -nk
        d0_k = float(np.dot(nk, mid_k))

        # 변 위 M개 샘플점 (양 끝 코너 마진 제외)
        margin_f = min(0.16, 6.0 / lk)
        m_pts = max(16, min(48, int(round(lk / 3.0))))
        s_fracs = np.linspace(margin_f, 1.0 - margin_f, m_pts)
        q_pts = pa[None, :] + s_fracs[:, None] * (pb - pa)[None, :]  # (M, 2)

        # (M, T) 좌표 그리드
        px = q_pts[:, 0:1] + t_grid[None, :] * nk[0]
        py = q_pts[:, 1:2] + t_grid[None, :] * nk[1]
        xi = np.clip(np.round(px).astype(np.int32), 0, w - 1)
        yi = np.clip(np.round(py).astype(np.int32), 0, h - 1)
        in_b = (px >= 2.0) & (px <= w - 3.0) & (py >= 2.0) & (py <= h - 3.0)

        g_dir = np.abs(gx_map[yi, xi] * nk[0] + gy_map[yi, xi] * nk[1])
        tw = txt_w[yi, xi]

        step_l = 3.0
        xi_out = np.clip(np.round(px + step_l * nk[0]).astype(np.int32), 0, w - 1)
        yi_out = np.clip(np.round(py + step_l * nk[1]).astype(np.int32), 0, h - 1)
        xi_in = np.clip(np.round(px - step_l * nk[0]).astype(np.int32), 0, w - 1)
        yi_in = np.clip(np.round(py - step_l * nk[1]).astype(np.int32), 0, h - 1)

        lab_out = lab_map[yi_out, xi_out]
        lab_in = lab_map[yi_in, xi_in]
        de_step = np.linalg.norm(lab_out - lab_in, axis=2)

        if is_glass:
            rim_v = r_rim[yi, xi]
            raw_resp = (rim_v * 2.6 + g_dir * 0.75 + de_step * 0.45) * tw
            resp = raw_resp
            min_peak = 8.0
        else:
            # Lab 극성 게이트: 안쪽은 도형 색, 바깥쪽은 이질 배경 색으로 이탈
            de_in_tile = np.linalg.norm(lab_in - lab_in_med[None, None, :], axis=2)
            de_out_tile = np.linalg.norm(lab_out - lab_in_med[None, None, :], axis=2)
            l_drop = lab_in[:, :, 0] - lab_out[:, :, 0]
            polarity_ok = ((de_out_tile > de_in_tile + 6.0) & (de_in_tile < 56.0)) | (
                (nk[1] > 0.30) & (l_drop > 12.0) & (lab_in[:, :, 0] > 30.0)
            )
            raw_resp = (g_dir * 0.85 + de_step * 0.80) * tw
            resp = raw_resp * np.where(polarity_ok, 1.0, 0.22)
            min_peak = 10.0

        raw_resp = np.where(in_b, raw_resp, 0.0)
        resp = np.where(in_b, resp, 0.0)

        # 각 샘플점별 최강 피크 + Outermost-Valid-Edge Gate + 3점 포물선 서브픽셀 보간
        valid_pts: list[np.ndarray] = []
        valid_ws: list[float] = []
        outer_promoted_cnt = 0
        for j in range(m_pts):
            row_r = resp[j]
            row_raw = raw_resp[j]
            idx_m = int(np.argmax(row_r))
            v_m = float(row_r[idx_m])
            if v_m < min_peak:
                continue
            use_raw_interp = False
            if kind == "ui_tile_3d":
                # [v7.2 B5] Outermost-Valid-Edge Gate: 이중 테두리 내부 경계 오스냅 방지
                # 갈색 테두리는 de_in_tile >= 56 으로 polarity_ok 페널티를 받을 수 있으므로 raw_resp 기준 평가
                outer_idx: int | None = None
                for idx_k in range(idx_m + 3, min(n_t - 1, idx_m + 17)):
                    vk = float(row_raw[idx_k])
                    if vk >= float(row_raw[idx_k - 1]) and vk >= float(row_raw[idx_k + 1]):
                        if (
                            vk >= max(min_peak, 0.45 * v_m)
                            and float(de_step[j, idx_k]) >= 12.0
                            and float(de_out_tile[j, idx_k]) > float(de_in_tile[j, idx_k]) + 4.0
                        ):
                            band_l = lab_map[yi[j, idx_m + 1 : idx_k], xi[j, idx_m + 1 : idx_k], 0]
                            if band_l.size > 0 and float(np.std(band_l)) <= 28.0:
                                outer_idx = idx_k
                if outer_idx is not None:
                    idx_m = outer_idx
                    v_m = float(row_raw[idx_m])
                    use_raw_interp = True
                    outer_promoted_cnt += 1
            t_sub = float(t_grid[idx_m])
            if 0 < idx_m < n_t - 1:
                interp_row = row_raw if use_raw_interp else row_r
                ym1 = float(interp_row[idx_m - 1])
                yp1 = float(interp_row[idx_m + 1])
                denom_p = ym1 - 2.0 * v_m + yp1
                if abs(denom_p) > 1e-6:
                    delta_p = float(np.clip(0.5 * (ym1 - yp1) / denom_p, -0.5, 0.5))
                    t_sub += delta_p
            pt_sub = q_pts[j] + t_sub * nk
            valid_pts.append(pt_sub)
            valid_ws.append(math.sqrt(max(1.0, v_m)))

        valid_ratio = float(len(valid_pts)) / float(max(1, m_pts))
        edge_ok = False
        n_star = nk.copy()
        d_star = d0_k

        if valid_ratio >= 0.40 and len(valid_pts) >= 4:
            pts_arr = np.asarray(valid_pts, dtype=np.float64)
            ws_arr = np.asarray(valid_ws, dtype=np.float64)
            n_fit, d_fit = _huber_irls_fit_line(pts_arr, ws_arr, nk, n_iter=3)
            # 초기 법선과 12° 이내인지 검증 (θ_init ± 5° 제약 완전 제거!)
            if float(np.dot(n_fit, nk)) >= cos_12deg:
                n_star = n_fit
                d_star = d_fit
                edge_ok = True

        is_double_border_edge = (len(valid_pts) > 0) and (outer_promoted_cnt >= max(3, int(0.35 * len(valid_pts))))
        if is_double_border_edge:
            double_border_edges_cnt += 1

        # Stage C: 3D 베벨 두께 보존 (kind == "ui_tile_3d" & n_{k,y}^* > 0.30 인 모든 하향 변!)
        if kind == "ui_tile_3d" and float(n_star[1]) > 0.30:
            # 확정 직선 위로 기준점 투영
            proj_shift = d_star - (q_pts @ n_star)
            base_pts = q_pts + proj_shift[:, None] * n_star[None, :]

            # [v7.1/v7.2] 기포함 베벨 스킵 가드: 확정 하단 변 안쪽 [-10..-2px] 중앙 휘도가 이미 베벨처럼 어두우면 스킵
            # 단, 이중 테두리 카드는 안쪽이 갈색 테두리 띠이므로 하단 베벨 탐색을 허용한다.
            t_chk_in = np.linspace(-10.0, -2.0, 5)
            chk_x = np.clip(np.round(base_pts[:, 0:1] + t_chk_in[None, :] * n_star[0]).astype(np.int32), 0, w - 1)
            chk_y = np.clip(np.round(base_pts[:, 1:2] + t_chk_in[None, :] * n_star[1]).astype(np.int32), 0, h - 1)
            l_in_edge = float(np.median(lab_map[chk_y, chk_x, 0]))
            in_edge_bright = l_in_edge > float(lab_in_med[0]) - 20.0
            allow_double_border_bevel = is_double_border_edge or (double_border_edges_cnt >= 2)
            if in_edge_bright or allow_double_border_bevel:
                t_bev = np.arange(2.0, 13.0, 1.0, dtype=np.float64)  # [+2, +12]
                bx_g = base_pts[:, 0:1] + t_bev[None, :] * n_star[0]
                by_g = base_pts[:, 1:2] + t_bev[None, :] * n_star[1]
                bxi = np.clip(np.round(bx_g).astype(np.int32), 0, w - 1)
                byi = np.clip(np.round(by_g).astype(np.int32), 0, h - 1)
                b_in = (bx_g >= 2.0) & (bx_g <= w - 3.0) & (by_g >= 2.0) & (by_g <= h - 3.0)

                bg_dir = np.abs(gx_map[byi, bxi] * n_star[0] + gy_map[byi, bxi] * n_star[1])
                bxi_o = np.clip(np.round(bx_g + 2.5 * n_star[0]).astype(np.int32), 0, w - 1)
                byi_o = np.clip(np.round(by_g + 2.5 * n_star[1]).astype(np.int32), 0, h - 1)
                bxi_i = np.clip(np.round(bx_g - 2.5 * n_star[0]).astype(np.int32), 0, w - 1)
                byi_i = np.clip(np.round(by_g - 2.5 * n_star[1]).astype(np.int32), 0, h - 1)
                bde = np.linalg.norm(lab_map[byi_o, bxi_o] - lab_map[byi_i, bxi_i], axis=2)

                b_resp = np.where(b_in, (bg_dir * 0.85 + bde * 0.80) * txt_w[byi, bxi], 0.0)
                b_prof = 0.50 * np.median(b_resp, axis=0) + 0.50 * np.percentile(b_resp, 72, axis=0)

                if len(b_prof) > 0:
                    p_max_b = float(np.max(b_prof))
                    if p_max_b >= 14.0:
                        # 가장 가까운(안쪽) 유효 베벨 피크 min(bev_cands) 채택
                        bev_cands: list[int] = []
                        for bi in range(len(b_prof)):
                            bv = float(b_prof[bi])
                            if bv >= max(14.0, p_max_b * 0.48):
                                l_ok = (bi == 0) or (bv >= float(b_prof[bi - 1]))
                                r_ok = (bi == len(b_prof) - 1) or (bv >= float(b_prof[bi + 1]))
                                if l_ok and r_ok:
                                    bev_cands.append(bi)
                        if bev_cands:
                            cand_bi = min(bev_cands)
                            d_bevel = float(t_bev[cand_bi])
                            # 베벨 띠 [+1, d_bevel] 대표 Lab vs 외곽 배경 [d_bevel+2, d_bevel+7] 대표 Lab
                            t_in_b = np.linspace(1.0, max(1.5, d_bevel - 0.5), 4)
                            t_out_b = np.linspace(d_bevel + 2.0, d_bevel + 7.0, 4)
                            ix_b = np.clip(np.round(base_pts[:, 0:1] + t_in_b[None, :] * n_star[0]).astype(np.int32), 0, w - 1)
                            iy_b = np.clip(np.round(base_pts[:, 1:2] + t_in_b[None, :] * n_star[1]).astype(np.int32), 0, h - 1)
                            ox_b = np.clip(np.round(base_pts[:, 0:1] + t_out_b[None, :] * n_star[0]).astype(np.int32), 0, w - 1)
                            oy_b = np.clip(np.round(base_pts[:, 1:2] + t_out_b[None, :] * n_star[1]).astype(np.int32), 0, h - 1)

                            bevel_px = lab_map[iy_b, ix_b].reshape(-1, 3)
                            bevel_lab = np.median(bevel_px, axis=0)
                            outer_bg_lab = np.median(lab_map[oy_b, ox_b].reshape(-1, 3), axis=0)
                            l_bevel = float(bevel_lab[0])
                            std_l_bevel = float(np.std(bevel_px[:, 0]))
                            chroma_diff = math.hypot(
                                float(bevel_lab[1] - lab_in_med[1]),
                                float(bevel_lab[2] - lab_in_med[2]),
                            )
                            de_bev_bg = float(np.linalg.norm(bevel_lab - outer_bg_lab))

                            # [v7.2 B5] 크러스트 거부 게이트: 휘도·균일도·색도차 모두 충족 시에만 확장
                            if (
                                l_bevel >= max(36.0, 0.38 * float(lab_in_med[0]))
                                and std_l_bevel <= 28.0
                                and chroma_diff <= 32.0
                                and de_bev_bg >= 14.0
                                and (in_edge_bright or (l_bevel < l_in_edge - 10.0))
                            ):
                                d_star += d_bevel
                                bevel_extended_edges.append(k)

        fitted_lines.append((n_star, d_star))
        fit_ok_flags.append(edge_ok)

    # Stage D: 4직선 교점 Q^* 산출 (CW 순서: edge 3∩0, 0∩1, 1∩2, 2∩3)
    def _intersect_origin(na: np.ndarray, da: float, nb: np.ndarray, db: float) -> np.ndarray | None:
        det = float(na[0] * nb[1] - na[1] * nb[0])
        if abs(det) < 1e-6:
            return None
        px_i = (da * nb[1] - na[1] * db) / det
        py_i = (na[0] * db - da * nb[0]) / det
        return np.array([px_i, py_i], dtype=np.float32)

    q_pts_new: list[np.ndarray | None] = []
    for k in range(4):
        na, da = fitted_lines[(k - 1) % 4]
        nb, db = fitted_lines[k]
        q_pts_new.append(_intersect_origin(na, da, nb, db))

    quad_valid = False
    area_init = max(1.0, float(cv2.contourArea(np.round(q0).astype(np.int32))))
    quad_star = q0.copy()

    if all(p is not None for p in q_pts_new):
        cand_q = np.stack([p for p in q_pts_new if p is not None], axis=0).astype(np.float32)
        if np.all(np.isfinite(cand_q)):
            cand_q_cw = _order_quad_cw(cand_q)
            cand_int = np.round(cand_q_cw).astype(np.int32)
            area_new = float(cv2.contourArea(cand_int))
            area_ratio = area_new / area_init
            is_conv = bool(cv2.isContourConvex(cand_int))
            in_img = (
                float(cand_q_cw[:, 0].min()) >= -16.0
                and float(cand_q_cw[:, 0].max()) <= w + 16.0
                and float(cand_q_cw[:, 1].min()) >= -16.0
                and float(cand_q_cw[:, 1].max()) <= h + 16.0
            )
            if is_conv and in_img and (0.55 <= area_ratio <= 1.65) and area_new >= 120.0:
                quad_star = cand_q_cw
                quad_valid = True

    quad_star[:, 0] = np.clip(quad_star[:, 0], 0.0, float(w - 1))
    quad_star[:, 1] = np.clip(quad_star[:, 1], 0.0, float(h - 1))

    wc = max(
        12,
        int(round(0.5 * (float(np.linalg.norm(quad_star[1] - quad_star[0])) + float(np.linalg.norm(quad_star[2] - quad_star[3]))))),
    )
    hc = max(
        12,
        int(round(0.5 * (float(np.linalg.norm(quad_star[3] - quad_star[0])) + float(np.linalg.norm(quad_star[2] - quad_star[1]))))),
    )

    dst_pts = np.array([[0.0, 0.0], [float(wc), 0.0], [float(wc), float(hc)], [0.0, float(hc)]], dtype=np.float32)
    homography_H = cv2.getPerspectiveTransform(quad_star.astype(np.float32), dst_pts)

    radius = _estimate_quad_corner_radius(
        maps,
        homography_H,
        (wc, hc),
        min_r=0,
        max_r=22 if is_glass else 16,
        default_r=0.0 if geom_type == "diamond" else (12.0 if is_glass else 8.0),
    )

    quad_info: dict[str, Any] = {
        "quad_4pt": [[round(float(px), 2), round(float(py), 2)] for px, py in quad_star],
        "homography_H": homography_H.tolist(),
        "canonical_wh": [int(wc), int(hc)],
        "corner_radius": float(radius),
        "geom_type": str(geom_type),
        "bevel_extended_edges": bevel_extended_edges,
        "fit_ok": {
            "e0": bool(fit_ok_flags[0]),
            "e1": bool(fit_ok_flags[1]),
            "e2": bool(fit_ok_flags[2]),
            "e3": bool(fit_ok_flags[3]),
            "quad_valid": bool(quad_valid),
        },
    }
    return quad_star, quad_info


def _minarearect_fallback_quad(
    img_rgb: np.ndarray,
    maps: dict[str, np.ndarray],
    seed_bbox: tuple[int, int, int, int],
    anchor_bbox: tuple[int, int, int, int],
    theta_init: float,
    *,
    kind: str,
    solid_text_mask: np.ndarray | None = None,
    fastsam_raw: list[tuple[np.ndarray, float]] | None = None,
) -> np.ndarray:
    """실패 변 폴백용 minAreaRect 4꼭짓점 사변형 `[P_TL, P_TR, P_BR, P_BL]`을 계산한다."""
    h, w = img_rgb.shape[:2]
    nx1, ny1, nx2, ny2 = seed_bbox
    tx1, ty1, tx2, ty2 = anchor_bbox

    # 1) FastSAM 후보 중 anchor를 덮고 적정 크기인 마스크 탐색
    if fastsam_raw:
        anchor_area = max(1, (tx2 - tx1) * (ty2 - ty1))
        best_sc = 0.0
        best_pts: np.ndarray | None = None
        for fm, _ in fastsam_raw:
            if fm.shape[:2] != (h, w):
                continue
            cov = float((fm[ty1:ty2, tx1:tx2] > 127).sum()) / float(anchor_area)
            if cov < 0.70:
                continue
            ys, xs = np.where(fm > 127)
            if len(xs) < 200:
                continue
            fw, fh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
            if fw > int(w * 0.55) or fh > int(h * 0.40):
                continue
            cnt = np.stack([xs, ys], axis=1).astype(np.float32)
            rect = cv2.minAreaRect(cnt)
            box = cv2.boxPoints(rect)
            box_area = max(1.0, float(rect[1][0] * rect[1][1]))
            ext = len(xs) / box_area
            if ext >= 0.65 and cov * ext > best_sc:
                best_sc = cov * ext
                best_pts = box
        if best_pts is not None:
            return _order_quad_tl_tr_br_bl(best_pts, theta_init)

    # 2) Lab 유사도 영역성장 기반 minAreaRect
    pad_x = max(40, int(round((nx2 - nx1) * 0.25)))
    pad_y = max(32, int(round((ny2 - ny1) * 0.35)))
    rx1, ry1, rx2, ry2 = _clip_bbox_xyxy(min(nx1, tx1) - pad_x, min(ny1, ty1) - pad_y, max(nx2, tx2) + pad_x, max(ny2, ty2) + pad_y, w, h)
    lab_roi = maps["lab"][ry1:ry2, rx1:rx2]
    t_sub = (
        (solid_text_mask[ty1:ty2, tx1:tx2] <= 127)
        if (solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w))
        else np.ones((ty2 - ty1, tx2 - tx1), dtype=bool)
    )
    lab_anchor = maps["lab"][ty1:ty2, tx1:tx2]
    ref_lab = np.median(lab_anchor[t_sub], axis=0) if int(t_sub.sum()) >= 20 else np.median(lab_anchor.reshape(-1, 3), axis=0)
    de = np.linalg.norm(lab_roi - ref_lab[None, None, :], axis=2)
    cand = de < (26.0 if kind != "ui_tile_3d" else 30.0)
    seed_local = np.zeros(cand.shape, dtype=bool)
    seed_local[max(0, ty1 - ry1) : min(cand.shape[0], ty2 - ry1), max(0, tx1 - rx1) : min(cand.shape[1], tx2 - rx1)] = True
    cand |= seed_local
    num_l, labels = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    s_lbls = set(np.unique(labels[seed_local])) - {0}
    fg = np.isin(labels, list(s_lbls))
    ys, xs = np.where(fg)
    if len(xs) >= 150:
        pts_xy = np.stack([xs + rx1, ys + ry1], axis=1).astype(np.float32)
        rect = cv2.minAreaRect(pts_xy)
        box = cv2.boxPoints(rect)
        return _order_quad_tl_tr_br_bl(box, theta_init)

    # 3) 최후 안전 폴백: seed_bbox를 theta_init에 맞춘 회전 사각형
    cx = 0.5 * (nx1 + nx2)
    cy = 0.5 * (ny1 + ny2)
    u = np.array([math.cos(theta_init), math.sin(theta_init)], dtype=np.float32)
    n = np.array([-math.sin(theta_init), math.cos(theta_init)], dtype=np.float32)
    corners = np.array([[nx1, ny1], [nx2, ny1], [nx2, ny2], [nx1, ny2]], dtype=np.float32) - np.array([[cx, cy]], dtype=np.float32)
    hu = max(16.0, float(np.max(np.abs(corners @ u))))
    hv = max(12.0, float(np.max(np.abs(corners @ n))))
    c_vec = np.array([cx, cy], dtype=np.float32)
    return np.stack([
        c_vec - hu * u - hv * n,
        c_vec + hu * u - hv * n,
        c_vec + hu * u + hv * n,
        c_vec - hu * u + hv * n,
    ], axis=0).astype(np.float32)


def _snap_tilted_quad_4sides(
    img_rgb: np.ndarray,
    maps: dict[str, np.ndarray],
    seed_bbox: tuple[int, int, int, int],
    anchor_bbox: tuple[int, int, int, int],
    angle_deg: float,
    *,
    kind: str = "ui_tile_3d",
    solid_text_mask: np.ndarray | None = None,
    fastsam_raw: list[tuple[np.ndarray, float]] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """4변 독립 직선 피팅으로 기울어진 UI 도형의 원근 사변형 `Q = [P_TL, P_TR, P_BR, P_BL]`을 정밀 산출한다.

    - 상/하변: `θ_init ± 5°` 범위에서 독립 직선 피팅
    - 좌/우변: `θ_top + 55° ~ 125°` 범위에서 원근 전단(perspective shear) 허용 독립 직선 피팅
    - 실패 변만 `minAreaRect` 안전 폴백으로 보완
    """
    h, w = img_rgb.shape[:2]
    nx1, ny1, nx2, ny2 = seed_bbox
    tx1, ty1, tx2, ty2 = anchor_bbox
    is_glass = kind in ("ui_glass_bar", "ui_speech_bubble")
    is_bubble = kind == "ui_speech_bubble"

    theta_init = math.radians(float(angle_deg))
    u0 = np.array([math.cos(theta_init), math.sin(theta_init)], dtype=np.float64)
    n0 = np.array([-math.sin(theta_init), math.cos(theta_init)], dtype=np.float64)

    # 텍스트 실제 픽셀(없으면 anchor_bbox 4꼭짓점)로부터 초기 중심 및 회전 경계 산출
    txt_pts: np.ndarray
    if solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w):
        sub_t = solid_text_mask[ty1:ty2, tx1:tx2] > 127
        if int(sub_t.sum()) >= 20:
            tys, txs = np.where(sub_t)
            # 고속화를 위해 최대 600점 샘플링
            step_s = max(1, len(txs) // 600)
            txt_pts = np.stack([txs[::step_s] + tx1, tys[::step_s] + ty1], axis=1).astype(np.float64)
        else:
            txt_pts = np.array([[tx1, ty1], [tx2, ty1], [tx2, ty2], [tx1, ty2]], dtype=np.float64)
    else:
        txt_pts = np.array([[tx1, ty1], [tx2, ty1], [tx2, ty2], [tx1, ty2]], dtype=np.float64)

    cx0 = float(np.mean(txt_pts[:, 0]))
    cy0 = float(np.mean(txt_pts[:, 1]))
    c0 = (cx0, cy0)
    rel_txt = txt_pts - np.array([[cx0, cy0]], dtype=np.float64)

    u_t_proj = rel_txt @ u0
    v_t_proj = rel_txt @ n0
    u_t_min, u_t_max = float(np.percentile(u_t_proj, 1)), float(np.percentile(u_t_proj, 99))
    v_t_min, v_t_max = float(np.percentile(v_t_proj, 1)), float(np.percentile(v_t_proj, 99))

    seed_corners = np.array([[nx1, ny1], [nx2, ny1], [nx2, ny2], [nx1, ny2]], dtype=np.float64) - np.array([[cx0, cy0]])
    u_s_min = min(u_t_min, float(np.min(seed_corners @ u0)))
    u_s_max = max(u_t_max, float(np.max(seed_corners @ u0)))
    v_s_min = min(v_t_min, float(np.min(seed_corners @ n0)))
    v_s_max = max(v_t_max, float(np.max(seed_corners @ n0)))

    bw_rot = max(30.0, u_t_max - u_t_min)
    bh_rot = max(18.0, v_t_max - v_t_min)

    # 내부 대표 Lab 색 (텍스트 제외)
    t_non = (
        (solid_text_mask[ty1:ty2, tx1:tx2] <= 127)
        if (solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w))
        else np.ones((ty2 - ty1, tx2 - tx1), dtype=bool)
    )
    lab_anc = maps["lab"][ty1:ty2, tx1:tx2]
    tile_lab = np.median(lab_anc[t_non], axis=0) if int(t_non.sum()) >= 20 else np.median(lab_anc.reshape(-1, 3), axis=0)

    gx_map = maps.get("gx")
    gy_map = maps.get("gy")
    if gx_map is None or gy_map is None:
        gray_s = cv2.GaussianBlur(maps["gray"], (3, 3), 0.7)
        gx_map = cv2.Sobel(gray_s, cv2.CV_32F, 1, 0, ksize=3)
        gy_map = cv2.Sobel(gray_s, cv2.CV_32F, 0, 1, ksize=3)
    r_rim = maps["r_rim"]
    lab_map = maps["lab"]
    txt_w = maps["txt_weight"]

    def _eval_tb_profile(theta_rad: float, d_vals: np.ndarray, is_top: bool) -> tuple[np.ndarray, np.ndarray]:
        """특정 각도 `theta_rad`의 상/하단 후보 오프셋 배열 `d_vals`별 경계 점수와 커버리지를 벡터 계산한다."""
        ux, uy = math.cos(theta_rad), math.sin(theta_rad)
        nx, ny = -uy, ux  # top -> bottom 방향 법선
        # 스캔 세그먼트: 텍스트 폭 범위 (양끝 약간 여유)
        k_pts = 36
        u_seg = np.linspace(u_t_min - min(12.0, bw_rot * 0.06), u_t_max + min(12.0, bw_rot * 0.06), k_pts)

        # (D, K) 좌표 그리드
        px = cx0 + u_seg[None, :] * ux + d_vals[:, None] * nx
        py = cy0 + u_seg[None, :] * uy + d_vals[:, None] * ny
        xi = np.clip(np.round(px).astype(np.int32), 0, w - 1)
        yi = np.clip(np.round(py).astype(np.int32), 0, h - 1)
        in_bounds = (px >= 2.0) & (px <= w - 3.0) & (py >= 2.0) & (py <= h - 3.0)

        g_dir = np.abs(gx_map[yi, xi] * nx + gy_map[yi, xi] * ny)
        tw = txt_w[yi, xi]

        # 법선 양쪽 ±3px Lab 색차
        step_l = 3.0
        sign_out = -1.0 if is_top else 1.0  # 바깥 방향 부호
        xi_out = np.clip(np.round(px + sign_out * step_l * nx).astype(np.int32), 0, w - 1)
        yi_out = np.clip(np.round(py + sign_out * step_l * ny).astype(np.int32), 0, h - 1)
        xi_in = np.clip(np.round(px - sign_out * step_l * nx).astype(np.int32), 0, w - 1)
        yi_in = np.clip(np.round(py - sign_out * step_l * ny).astype(np.int32), 0, h - 1)

        lab_out = lab_map[yi_out, xi_out]
        lab_in = lab_map[yi_in, xi_in]
        de_step = np.linalg.norm(lab_out - lab_in, axis=2)

        if is_glass:
            rim_v = r_rim[yi, xi]
            resp = (rim_v * 2.7 + g_dir * 0.72 + de_step * 0.45) * tw
            resp = np.where(in_bounds, resp, 0.0)
            cov = np.mean((resp > 12.0).astype(np.float32), axis=1)
            if is_bubble:
                prof = 0.45 * np.mean(resp, axis=1) + 0.55 * np.percentile(resp, 68, axis=1)
            else:
                prof = np.mean(resp, axis=1) * (0.40 + 0.60 * cov)
        else:
            # 3D 타일: 안쪽은 타일/베벨 색, 바깥쪽은 이질 배경/매트 색으로 떨어지는 극성 게이트!
            de_in_tile = np.linalg.norm(lab_in - tile_lab[None, None, :], axis=2)
            de_out_tile = np.linalg.norm(lab_out - tile_lab[None, None, :], axis=2)
            # 바깥쪽이 타일 색에서 현저히 멀어지거나(극성 일치), 베벨→매트(L 급락) 전환일 때 가중
            l_drop = lab_in[:, :, 0] - lab_out[:, :, 0]
            polarity_ok = ((de_out_tile > de_in_tile + 8.0) & (de_in_tile < 52.0)) | (
                (not is_top) & (l_drop > 16.0) & (lab_in[:, :, 0] > 35.0)
            )
            resp = (g_dir * 0.85 + de_step * 0.80) * tw * np.where(polarity_ok, 1.0, 0.18)
            resp = np.where(in_bounds, resp, 0.0)
            cov = np.mean(((resp > 14.0) & polarity_ok).astype(np.float32), axis=1)
            prof = (0.50 * np.median(resp, axis=1) + 0.50 * np.percentile(resp, 72, axis=1)) * (0.35 + 0.65 * cov)

        return prof.astype(np.float32), cov.astype(np.float32)

    def _fit_tb_edge(is_top: bool) -> tuple[float, float, float]:
        """상단(is_top=True) 또는 하단(is_top=False) 직선을 θ_init ± 5° 범위에서 독립 피팅한다."""
        if is_glass:
            pad_y = max(34.0, min(68.0, bh_rot * 0.65)) if not is_bubble else max(22.0, min(38.0, bh_rot * 0.40))
        else:
            pad_y = max(16.0, min(34.0, bh_rot * 0.42)) if is_top else max(24.0, min(46.0, bh_rot * 0.58))

        if is_top:
            d_outer = min(v_s_min, v_t_min) - pad_y
            d_inner = v_t_min - 3.0
            d_vals = np.arange(math.floor(d_outer), math.ceil(d_inner) + 1, 1.0, dtype=np.float64)
        else:
            d_inner = v_t_max + 3.0
            d_outer = max(v_s_max, v_t_max) + pad_y
            d_vals = np.arange(math.floor(d_inner), math.ceil(d_outer) + 1, 1.0, dtype=np.float64)

        if len(d_vals) < 4:
            return theta_init, (v_t_min - 12.0 if is_top else v_t_max + 12.0), 0.0

        def _select_d_index(prof: np.ndarray) -> int:
            if is_glass:
                if is_bubble:
                    idx = _pick_nearest_strong_peak(prof, from_end=is_top, rel_thr=0.50, min_abs=10.0)
                else:
                    # 유리바는 이중 테두리 최외곽 스냅
                    idx = _pick_outermost_peak(prof, prefer_low_idx=is_top, rel_thr=0.38, max_span_from_strongest=24, min_abs=8.0)
                return idx if idx is not None else int(np.argmax(prof))

            if is_top:
                idx = _pick_nearest_strong_peak(prof, from_end=True, rel_thr=0.48, min_abs=12.0)
                return idx if idx is not None else int(np.argmax(prof))

            # 3D 타일 하단: 윗면 하단 피크 + 18px 이내 3D 입체 베벨 바닥 피크까지 포함!
            p_max = float(prof.max())
            peaks: list[int] = []
            for i in range(len(prof)):
                v = float(prof[i])
                if v >= max(11.0, p_max * 0.40):
                    if (i == 0 or v >= prof[i - 1]) and (i == len(prof) - 1 or v >= prof[i + 1]):
                        peaks.append(i)
            if not peaks:
                return int(np.argmax(prof))
            first_b = peaks[0]
            bevel_cands = [p for p in peaks if first_b <= p <= first_b + 18]
            if len(bevel_cands) >= 2:
                return max(bevel_cands)
            return first_b

        # Coarse sweep: θ_init ± 5° (0.5° step)
        coarse_degs = np.linspace(float(angle_deg) - 5.0, float(angle_deg) + 5.0, 21)
        best_score = -1.0
        best_theta_deg = float(angle_deg)
        best_d = float(d_vals[len(d_vals) // 2])
        best_cov = 0.0

        for deg in coarse_degs:
            th = math.radians(float(deg))
            prof, cov = _eval_tb_profile(th, d_vals, is_top)
            if len(prof) == 0:
                continue
            idx = _select_d_index(prof)
            sc = float(prof[idx])
            if sc > best_score:
                best_score = sc
                best_theta_deg = float(deg)
                best_d = float(d_vals[idx])
                best_cov = float(cov[idx])

        # Fine sweep: ±0.8° (0.2° step), clamped to θ_init ± 5°
        lo_d = max(float(angle_deg) - 5.0, best_theta_deg - 0.8)
        hi_d = min(float(angle_deg) + 5.0, best_theta_deg + 0.8)
        for deg in np.linspace(lo_d, hi_d, 9):
            th = math.radians(float(deg))
            prof, cov = _eval_tb_profile(th, d_vals, is_top)
            if len(prof) == 0:
                continue
            idx = _select_d_index(prof)
            sc = float(prof[idx])
            if sc > best_score:
                best_score = sc
                best_theta_deg = float(deg)
                best_d = float(d_vals[idx])
                best_cov = float(cov[idx])

        # 유리바 최외곽 1px 포괄 미세 보정
        if is_glass and best_score >= 10.0:
            best_d = best_d - 1.0 if is_top else best_d + 1.0

        conf = best_score * (0.4 + 0.6 * best_cov)
        return math.radians(best_theta_deg), best_d, float(conf)

    # Step 1: 상단·하단 독립 피팅 (θ_init ± 5°)
    th_top, d_top, conf_top = _fit_tb_edge(is_top=True)
    th_bot, d_bot, conf_bot = _fit_tb_edge(is_top=False)

    min_tb_conf = 8.0 if is_glass else 11.0
    ok_top = conf_top >= min_tb_conf
    ok_bot = conf_bot >= min_tb_conf

    # 기준 상변 각도 θ_top (좌/우 원근 전단 탐색 기준)
    if ok_top and ok_bot:
        theta_top_ref = th_top
    elif ok_top:
        theta_top_ref = th_top
    elif ok_bot:
        theta_top_ref = th_bot
    else:
        theta_top_ref = theta_init

    # 임시/확정 상·하 직선 법선
    n_top = (-math.sin(th_top), math.cos(th_top))
    n_bot = (-math.sin(th_bot), math.cos(th_bot))

    # 상/하 간격이 지나치게 좁으면 폴백 표시
    if (d_bot - d_top) < max(16.0, bh_rot * 0.75):
        ok_top = False
        ok_bot = False

    def _fit_lr_edge(is_left: bool, l_top_n: tuple[float, float], l_top_d: float, l_bot_n: tuple[float, float], l_bot_d: float) -> tuple[float, float, float]:
        """좌변(is_left=True) 또는 우변(is_left=False)을 `θ_top + 55° ~ 125°` 원근 전단 범위에서 독립 피팅한다."""
        if is_glass:
            pad_x = max(56.0, min(110.0, bw_rot * 0.28)) if not is_bubble else max(24.0, min(46.0, bw_rot * 0.20))
        else:
            pad_x = max(24.0, min(64.0, bw_rot * 0.28))

        base_deg = math.degrees(theta_top_ref)
        # Coarse sweep: θ_top + 55° ~ θ_top + 125° (1.5° step -> 47 angles, fast & covers full perspective shear)
        coarse_phis = np.linspace(base_deg + 55.0, base_deg + 125.0, 47)

        def _eval_side(phi_rad: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            # 하향 접선 s = (cos phi, sin phi), 우향 법선 m = (sin phi, -cos phi)
            mx, my = math.sin(phi_rad), -math.cos(phi_rad)
            proj_t = rel_txt[:, 0] * mx + rel_txt[:, 1] * my
            t_min_m = float(np.percentile(proj_t, 1))
            t_max_m = float(np.percentile(proj_t, 99))

            if is_left:
                d_vals = np.arange(math.floor(t_min_m - pad_x), math.ceil(t_min_m - 3.0) + 1, 1.0, dtype=np.float64)
            else:
                d_vals = np.arange(math.floor(t_max_m + 3.0), math.ceil(t_max_m + pad_x) + 1, 1.0, dtype=np.float64)
            if len(d_vals) < 3:
                return d_vals, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

            # 직선 (m · (p - c0) = d)와 상단/하단 직선의 교점 벡터 계산
            det_t = l_top_n[0] * my - l_top_n[1] * mx
            det_b = l_bot_n[0] * my - l_bot_n[1] * mx
            if abs(det_t) < 0.2 or abs(det_b) < 0.2:
                return d_vals, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

            p_top_x = cx0 + (l_top_d * my - l_top_n[1] * d_vals) / det_t
            p_top_y = cy0 + (l_top_n[0] * d_vals - l_top_d * mx) / det_t
            p_bot_x = cx0 + (l_bot_d * my - l_bot_n[1] * d_vals) / det_b
            p_bot_y = cy0 + (l_bot_n[0] * d_vals - l_bot_d * mx) / det_b

            # 코너 둥근 모서리 14% 제외 구간에서 K=24점 샘플링
            t_frac = np.linspace(0.14, 0.86, 24)[None, :]
            px = p_top_x[:, None] + t_frac * (p_bot_x - p_top_x)[:, None]
            py = p_top_y[:, None] + t_frac * (p_bot_y - p_top_y)[:, None]

            xi = np.clip(np.round(px).astype(np.int32), 0, w - 1)
            yi = np.clip(np.round(py).astype(np.int32), 0, h - 1)
            in_bounds = (px >= 2.0) & (px <= w - 3.0) & (py >= 2.0) & (py <= h - 3.0)

            g_dir = np.abs(gx_map[yi, xi] * mx + gy_map[yi, xi] * my)
            tw = txt_w[yi, xi]

            sign_out = -1.0 if is_left else 1.0
            step_l = 3.0
            xi_out = np.clip(np.round(px + sign_out * step_l * mx).astype(np.int32), 0, w - 1)
            yi_out = np.clip(np.round(py + sign_out * step_l * my).astype(np.int32), 0, h - 1)
            xi_in = np.clip(np.round(px - sign_out * step_l * mx).astype(np.int32), 0, w - 1)
            yi_in = np.clip(np.round(py - sign_out * step_l * my).astype(np.int32), 0, h - 1)

            lab_out = lab_map[yi_out, xi_out]
            lab_in = lab_map[yi_in, xi_in]
            de_step = np.linalg.norm(lab_out - lab_in, axis=2)

            if is_glass:
                rim_v = r_rim[yi, xi]
                resp = (rim_v * 2.7 + g_dir * 0.72 + de_step * 0.45) * tw
                resp = np.where(in_bounds, resp, 0.0)
                cov = np.mean((resp > 12.0).astype(np.float32), axis=1)
                if is_bubble:
                    prof = 0.45 * np.mean(resp, axis=1) + 0.55 * np.percentile(resp, 68, axis=1)
                else:
                    prof = np.mean(resp, axis=1) * (0.40 + 0.60 * cov)
            else:
                de_in_tile = np.linalg.norm(lab_in - tile_lab[None, None, :], axis=2)
                de_out_tile = np.linalg.norm(lab_out - tile_lab[None, None, :], axis=2)
                polarity_ok = (de_out_tile > de_in_tile + 8.0) & (de_in_tile < 52.0)
                resp = (g_dir * 0.90 + de_step * 0.75) * tw * np.where(polarity_ok, 1.0, 0.18)
                resp = np.where(in_bounds, resp, 0.0)
                cov = np.mean(((resp > 14.0) & polarity_ok).astype(np.float32), axis=1)
                prof = (0.50 * np.median(resp, axis=1) + 0.50 * np.percentile(resp, 72, axis=1)) * (0.35 + 0.65 * cov)

            return d_vals, prof.astype(np.float32), cov.astype(np.float32)

        def _pick_side_idx(prof: np.ndarray) -> int:
            if is_glass:
                if is_bubble:
                    idx = _pick_nearest_strong_peak(prof, from_end=is_left, rel_thr=0.48, min_abs=9.0)
                else:
                    idx = _pick_outermost_peak(prof, prefer_low_idx=is_left, rel_thr=0.38, max_span_from_strongest=26, min_abs=7.0)
                return idx if idx is not None else int(np.argmax(prof))
            idx = _pick_nearest_strong_peak(prof, from_end=is_left, rel_thr=0.40, min_abs=12.0)
            return idx if idx is not None else int(np.argmax(prof))

        best_score = -1.0
        best_phi_deg = base_deg + 90.0
        best_d = -0.5 * bw_rot if is_left else 0.5 * bw_rot
        best_cov = 0.0

        for phi_deg in coarse_phis:
            phi_rad = math.radians(float(phi_deg))
            d_vals, prof, cov = _eval_side(phi_rad)
            if len(prof) == 0:
                continue
            idx = _pick_side_idx(prof)
            sc = float(prof[idx])
            if sc > best_score:
                best_score = sc
                best_phi_deg = float(phi_deg)
                best_d = float(d_vals[idx])
                best_cov = float(cov[idx])

        # Fine sweep: ±2.0° (0.25° step), clamped to θ_top + 55° ~ 125°
        lo_p = max(base_deg + 55.0, best_phi_deg - 2.0)
        hi_p = min(base_deg + 125.0, best_phi_deg + 2.0)
        for phi_deg in np.linspace(lo_p, hi_p, 17):
            phi_rad = math.radians(float(phi_deg))
            d_vals, prof, cov = _eval_side(phi_rad)
            if len(prof) == 0:
                continue
            idx = _pick_side_idx(prof)
            sc = float(prof[idx])
            if sc > best_score:
                best_score = sc
                best_phi_deg = float(phi_deg)
                best_d = float(d_vals[idx])
                best_cov = float(cov[idx])

        if is_glass and best_score >= 9.0:
            best_d = best_d - 1.0 if is_left else best_d + 1.0

        conf = best_score * (0.4 + 0.6 * best_cov)
        return math.radians(best_phi_deg), best_d, float(conf)

    # 실패 변 폴백용 minAreaRect 사전 계산 (필요 시에만)
    fb_quad: np.ndarray | None = None

    def _get_fallback_lines() -> dict[str, tuple[tuple[float, float], float]]:
        nonlocal fb_quad
        if fb_quad is None:
            fb_quad = _minarearect_fallback_quad(
                img_rgb, maps, seed_bbox, anchor_bbox, theta_init,
                kind=kind, solid_text_mask=solid_text_mask, fastsam_raw=fastsam_raw,
            )
        p_tl, p_tr, p_br, p_bl = fb_quad

        def _seg_to_line(pa: np.ndarray, pb: np.ndarray, ref_n: tuple[float, float]) -> tuple[tuple[float, float], float]:
            v = (pb - pa).astype(np.float64)
            ln = max(1e-6, float(np.hypot(v[0], v[1])))
            nn = (-v[1] / ln, v[0] / ln)
            if nn[0] * ref_n[0] + nn[1] * ref_n[1] < 0.0:
                nn = (-nn[0], -nn[1])
            dd = nn[0] * (float(pa[0]) - cx0) + nn[1] * (float(pa[1]) - cy0)
            return nn, dd

        ref_tb = (-math.sin(theta_init), math.cos(theta_init))
        ref_lr = (math.cos(theta_init), math.sin(theta_init))
        return {
            "top": _seg_to_line(p_tl, p_tr, ref_tb),
            "bot": _seg_to_line(p_bl, p_br, ref_tb),
            "left": _seg_to_line(p_tl, p_bl, ref_lr),
            "right": _seg_to_line(p_tr, p_br, ref_lr),
        }

    # 상/하 실패 변만 minAreaRect 직선으로 대체한 뒤 좌/우 피팅 진행
    if not ok_top or not ok_bot:
        fb_lines = _get_fallback_lines()
        if not ok_top:
            n_top, d_top = fb_lines["top"]
            th_top = math.atan2(n_top[0] * -1.0, n_top[1])
        if not ok_bot:
            n_bot, d_bot = fb_lines["bot"]
            th_bot = math.atan2(n_bot[0] * -1.0, n_bot[1])

    # Step 2: 좌변·우변 독립 피팅 (원근 전단 θ_top + 55° ~ 125° 허용)
    phi_left, d_left, conf_left = _fit_lr_edge(True, n_top, d_top, n_bot, d_bot)
    phi_right, d_right, conf_right = _fit_lr_edge(False, n_top, d_top, n_bot, d_bot)

    min_lr_conf = 7.5 if is_glass else 10.5
    ok_left = conf_left >= min_lr_conf
    ok_right = conf_right >= min_lr_conf

    n_left = (math.sin(phi_left), -math.cos(phi_left))
    n_right = (math.sin(phi_right), -math.cos(phi_right))

    if not ok_left or not ok_right:
        fb_lines = _get_fallback_lines()
        if not ok_left:
            n_left, d_left = fb_lines["left"]
            phi_left = math.atan2(n_left[0], -n_left[1])
        if not ok_right:
            n_right, d_right = fb_lines["right"]
            phi_right = math.atan2(n_right[0], -n_right[1])

    # Step 3: 4직선 교점으로 원근 사변형 Q = [P_TL, P_TR, P_BR, P_BL] 산출
    p_tl = _intersect_normal_lines(n_top, d_top, n_left, d_left, c0)
    p_tr = _intersect_normal_lines(n_top, d_top, n_right, d_right, c0)
    p_br = _intersect_normal_lines(n_bot, d_bot, n_right, d_right, c0)
    p_bl = _intersect_normal_lines(n_bot, d_bot, n_left, d_left, c0)

    quad_ok = False
    quad = np.zeros((4, 2), dtype=np.float32)
    if all(p is not None for p in (p_tl, p_tr, p_br, p_bl)):
        quad = np.stack([p_tl, p_tr, p_br, p_bl], axis=0).astype(np.float32)
        if np.all(np.isfinite(quad)):
            quad_int = np.round(quad).astype(np.int32)
            area = float(cv2.contourArea(quad_int))
            is_conv = bool(cv2.isContourConvex(quad_int))
            in_img = (
                float(quad[:, 0].min()) >= -16.0
                and float(quad[:, 0].max()) <= w + 16.0
                and float(quad[:, 1].min()) >= -16.0
                and float(quad[:, 1].max()) <= h + 16.0
            )
            w_top = float(np.linalg.norm(quad[1] - quad[0]))
            w_bot = float(np.linalg.norm(quad[2] - quad[3]))
            h_left = float(np.linalg.norm(quad[3] - quad[0]))
            h_right = float(np.linalg.norm(quad[2] - quad[1]))
            aspect_ok = (
                min(w_top, w_bot) >= max(24.0, bw_rot * 0.72)
                and min(h_left, h_right) >= max(16.0, bh_rot * 0.72)
                and max(w_top, w_bot) <= max(w * 0.90, bw_rot * 2.6)
                and max(h_left, h_right) <= max(h * 0.65, bh_rot * 3.0)
                and (min(w_top, w_bot) / max(1.0, max(w_top, w_bot))) >= 0.55
                and (min(h_left, h_right) / max(1.0, max(h_left, h_right))) >= 0.55
            )
            if is_conv and in_img and area >= 300.0 and aspect_ok:
                quad_ok = True

    if not quad_ok:
        _get_fallback_lines()
        quad = fb_quad.copy()

    quad[:, 0] = np.clip(quad[:, 0], 0.0, float(w - 1))
    quad[:, 1] = np.clip(quad[:, 1], 0.0, float(h - 1))

    wc = max(16, int(round(0.5 * (float(np.linalg.norm(quad[1] - quad[0])) + float(np.linalg.norm(quad[2] - quad[3]))))))
    hc = max(16, int(round(0.5 * (float(np.linalg.norm(quad[3] - quad[0])) + float(np.linalg.norm(quad[2] - quad[1]))))))

    dst_pts = np.array([[0.0, 0.0], [float(wc), 0.0], [float(wc), float(hc)], [0.0, float(hc)]], dtype=np.float32)
    homography_H = cv2.getPerspectiveTransform(quad.astype(np.float32), dst_pts)

    radius = _estimate_quad_corner_radius(
        maps,
        homography_H,
        (wc, hc),
        min_r=4,
        max_r=22 if is_glass else 16,
        default_r=12.0 if is_glass else 10.0,
    )

    quad_info: dict[str, Any] = {
        "quad_4pt": [[round(float(px), 2), round(float(py), 2)] for px, py in quad],
        "homography_H": homography_H.tolist(),
        "canonical_wh": [int(wc), int(hc)],
        "corner_radius": float(radius),
        "top_angle_deg": round(float(math.degrees(th_top)), 2),
        "bot_angle_deg": round(float(math.degrees(th_bot)), 2),
        "left_angle_deg": round(float(math.degrees(phi_left)), 2),
        "right_angle_deg": round(float(math.degrees(phi_right)), 2),
        "fit_ok": {
            "top": bool(ok_top),
            "bot": bool(ok_bot),
            "left": bool(ok_left),
            "right": bool(ok_right),
            "quad_valid": bool(quad_ok),
        },
    }
    return quad, quad_info


def _detect_inner_photo_or_frame_lock(
    img_rgb: np.ndarray,
    maps: dict[str, np.ndarray],
    mask_bool: np.ndarray,
    *,
    quad_info: dict[str, Any] | None = None,
    solid_text_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """폴라로이드/나무 액자 내부 사진 창(`std_photo >= 20`, `std_margin <= 15`, 3변 이상 내부 프레임 에지)을 탐지해 `photo_lock` 마스크를 반환한다."""
    h, w = img_rgb.shape[:2]
    ys, xs = np.where(mask_bool)
    if len(xs) < 3000:
        return None
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    bw, bh = x2 - x1, y2 - y1
    if bw < 80 or bh < 80:
        return None

    use_quad = (
        isinstance(quad_info, dict)
        and quad_info.get("homography_H") is not None
        and quad_info.get("canonical_wh") is not None
    )

    if use_quad:
        wc, hc = int(quad_info["canonical_wh"][0]), int(quad_info["canonical_wh"][1])
        if wc < 80 or hc < 80:
            return None
        h_mat = np.asarray(quad_info["homography_H"], dtype=np.float64)
        work_rgb = cv2.warpPerspective(img_rgb, h_mat, (wc, hc), flags=cv2.INTER_LINEAR)
        work_txt = (
            cv2.warpPerspective(solid_text_mask, h_mat, (wc, hc), flags=cv2.INTER_NEAREST) > 127
            if (solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w))
            else np.zeros((hc, wc), dtype=bool)
        )
        rw, rh = wc, hc
    else:
        work_rgb = img_rgb[y1:y2, x1:x2]
        work_txt = (
            solid_text_mask[y1:y2, x1:x2] > 127
            if (solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w))
            else np.zeros((bh, bw), dtype=bool)
        )
        rw, rh = bw, bh

    gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray_s = cv2.GaussianBlur(gray, (3, 3), 0.7)
    sy = np.abs(cv2.Sobel(gray_s, cv2.CV_32F, 0, 1, ksize=3))
    sx = np.abs(cv2.Sobel(gray_s, cv2.CV_32F, 1, 0, ksize=3))

    txt_dil = (
        cv2.dilate(work_txt.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127
        if work_txt.any()
        else np.zeros((rh, rw), dtype=bool)
    )
    tw = np.where(txt_dil, 0.1, 1.0).astype(np.float32)
    sy_w = sy * tw
    sx_w = sx * tw

    # 내부 프레임 4변 후보 탐색 구간 (폴라로이드 하단 여백 최대 42% 허용)
    lx_a, lx_b = max(4, int(round(rw * 0.04))), max(8, int(round(rw * 0.25)))
    rx_a, rx_b = min(rw - 8, int(round(rw * 0.75))), min(rw - 4, int(round(rw * 0.96)))
    ty_a, ty_b = max(4, int(round(rh * 0.04))), max(8, int(round(rh * 0.28)))
    by_a, by_b = min(rh - 8, int(round(rh * 0.48))), min(rh - 4, int(round(rh * 0.95)))
    if lx_b <= lx_a or rx_b <= rx_a or ty_b <= ty_a or by_b <= by_a:
        return None

    # 1차 대략적 내부 프레임 경계 프로파일
    mid_y1, mid_y2 = int(round(rh * 0.22)), int(round(rh * 0.72))
    mid_x1, mid_x2 = int(round(rw * 0.20)), int(round(rw * 0.80))

    l_prof = np.median(sx_w[mid_y1:mid_y2, lx_a:lx_b], axis=0)
    r_prof = np.median(sx_w[mid_y1:mid_y2, rx_a:rx_b], axis=0)
    t_prof = np.median(sy_w[ty_a:ty_b, mid_x1:mid_x2], axis=1)
    b_prof = np.median(sy_w[by_a:by_b, mid_x1:mid_x2], axis=1)

    px1 = lx_a + int(np.argmax(l_prof))
    px2 = rx_a + int(np.argmax(r_prof))
    py1 = ty_a + int(np.argmax(t_prof))
    py2 = by_a + int(np.argmax(b_prof))

    if (px2 - px1) < rw * 0.45 or (py2 - py1) < rh * 0.35:
        return None

    # 확정된 창 [px1:px2, py1:py2]을 따라 4변 내부 프레임 에지 강도 정밀 검증 (3변 이상 필수!)
    edge_thr = 16.0
    e_top = float(np.median(sy_w[max(0, py1 - 1) : min(rh, py1 + 2), px1 + 4 : max(px1 + 5, px2 - 4)].max(axis=0)))
    e_bot = float(np.median(sy_w[max(0, py2 - 1) : min(rh, py2 + 2), px1 + 4 : max(px1 + 5, px2 - 4)].max(axis=0)))
    e_left = float(np.median(sx_w[py1 + 4 : max(py1 + 5, py2 - 4), max(0, px1 - 1) : min(rw, px1 + 2)].max(axis=1)))
    e_right = float(np.median(sx_w[py1 + 4 : max(py1 + 5, py2 - 4), max(0, px2 - 1) : min(rw, px2 + 2)].max(axis=1)))

    strong_edges = sum(1 for ev in (e_top, e_bot, e_left, e_right) if ev >= edge_thr)
    if strong_edges < 3:
        return None

    # 사진 창 내부 vs 프레임 여백 표준편차 검증 (std_photo >= 20, std_margin <= 15)
    photo_m = np.zeros((rh, rw), dtype=bool)
    photo_m[py1 + 2 : max(py1 + 3, py2 - 2), px1 + 2 : max(px1 + 3, px2 - 2)] = True
    photo_clean = photo_m & (~txt_dil)
    if int(photo_clean.sum()) < 200:
        return None

    margin_m = np.zeros((rh, rw), dtype=bool)
    margin_m[2 : max(3, rh - 2), 2 : max(3, rw - 2)] = True
    margin_m[max(0, py1 - 3) : min(rh, py2 + 4), max(0, px1 - 3) : min(rw, px2 + 4)] = False
    margin_clean = margin_m & (~txt_dil)
    if int(margin_clean.sum()) < 100:
        return None

    std_photo = float(np.mean(np.std(work_rgb[photo_clean].astype(np.float32), axis=0)))
    std_margin = float(np.mean(np.std(work_rgb[margin_clean].astype(np.float32), axis=0)))
    if std_photo < 20.0 or std_margin > 15.0:
        return None

    # 프레임 내부 사진 영역 전체를 photo_lock 마스크(H, W uint8 0/255)로 역매핑
    lock_local = np.zeros((rh, rw), dtype=np.uint8)
    lock_local[py1:py2, px1:px2] = 255

    full_lock = np.zeros((h, w), dtype=np.uint8)
    if use_quad:
        try:
            h_inv = np.linalg.inv(np.asarray(quad_info["homography_H"], dtype=np.float64))
            warped = cv2.warpPerspective(lock_local, h_inv, (w, h), flags=cv2.INTER_NEAREST)
            full_lock = np.where((warped > 127) & mask_bool, 255, 0).astype(np.uint8)
        except np.linalg.LinAlgError:
            return None
    else:
        sub_mask = mask_bool[y1:y2, x1:x2]
        full_lock[y1:y2, x1:x2] = np.where((lock_local > 127) & sub_mask, 255, 0).astype(np.uint8)

    if int((full_lock > 127).sum()) < 200:
        return None

    logger.info(
        "내부 사진/액자 창 탐지(photo_lock): std_photo=%.1f, std_margin=%.1f, edges=%d, lock_px=%d",
        std_photo,
        std_margin,
        strong_edges,
        int((full_lock > 127).sum()),
    )
    return full_lock


# =============================================================================
# 2. 전용 추출기 1: `ui_glass_bar` (반투명 프로스티드 유리 제목바)
# =============================================================================


def _resolve_node_geometry(
    img_rgb: np.ndarray,
    maps: dict[str, np.ndarray],
    node: dict[str, Any],
    seed_bbox: tuple[int, int, int, int],
    anchor_bbox: tuple[int, int, int, int],
    angle_deg: float,
    *,
    solid_text_mask: np.ndarray | None = None,
    fastsam_raw: list[tuple[np.ndarray, float]] | None = None,
) -> tuple[str, np.ndarray | None, float]:
    """노드 attrs 또는 로컬 객체 마스크로부터 `(geom_type, quad_init, eff_angle_deg)`를 결정한다."""
    attrs = node.get("attrs") or {}
    geom_type = attrs.get("geom_type")
    quad_init_raw = attrs.get("quad_init")
    quad_init: np.ndarray | None = None
    if quad_init_raw is not None:
        try:
            q_arr = np.asarray(quad_init_raw, dtype=np.float32)
            if q_arr.shape == (4, 2) and np.all(np.isfinite(q_arr)):
                quad_init = _order_quad_cw(q_arr)
        except Exception:
            quad_init = None

    eff_angle = float(angle_deg)
    if not geom_type:
        local_mask = _extract_local_object_mask(
            img_rgb,
            maps,
            seed_bbox,
            anchor_bbox=anchor_bbox,
            solid_text_mask=solid_text_mask,
            fastsam_raw=fastsam_raw,
        )
        if local_mask is not None:
            ginfo = classify_object_geometry(local_mask, text_angle_deg=angle_deg)
            geom_type = str(ginfo["geom_type"])
            if quad_init is None and ginfo.get("quad_init") is not None:
                quad_init = np.asarray(ginfo["quad_init"], dtype=np.float32)
            if abs(eff_angle) < 1.5 and geom_type in ("diamond", "rotated_rect_or_quad"):
                eff_angle = float(ginfo.get("angle_deg", eff_angle))
        else:
            geom_type = "rotated_rect_or_quad" if abs(angle_deg) >= 2.0 else "axis_rect"

    return str(geom_type), quad_init, eff_angle


def _extract_glass_bar(
    img_rgb: np.ndarray,
    node: dict[str, Any],
    solid_text_mask: np.ndarray,
    maps: dict[str, np.ndarray],
    texts: list[dict[str, Any]] | None = None,
    scene_graph: dict[str, Any] | None = None,
    fastsam_raw: list[tuple[np.ndarray, float]] | None = None,
) -> dict[str, Any] | None:
    """상단 반투명 프로스티드 유리 제목바를 추출한다.

    - `ellipse_circle` / `freeform_3d`: 사각 강제 절단 금지(`None` 반환)
    - `axis_rect` & `abs(angle_deg) < 2.0`: 기존 수평 이중 테두리 스냅 100% 그대로 실행
    - `diamond` / `rotated_rect_or_quad` / `abs(angle_deg) >= 2.0`: 서브픽셀 4변 독립 피팅 + Jacobian AA 알파
    """
    h, w = img_rgb.shape[:2]
    nb = node.get("bbox")
    if not nb or len(nb) < 4:
        return None
    seed_bbox = _clip_bbox_xyxy(nb[0], nb[1], nb[0] + nb[2], nb[1] + nb[3], w, h)
    anchor_bbox = _get_node_text_anchor_bbox(node, solid_text_mask, texts, w, h)
    angle_deg = _resolve_node_rotation_deg(node, scene_graph, texts)
    geom_type, quad_init, eff_angle = _resolve_node_geometry(
        img_rgb,
        maps,
        node,
        seed_bbox,
        anchor_bbox,
        angle_deg,
        solid_text_mask=solid_text_mask,
        fastsam_raw=fastsam_raw,
    )

    if geom_type in ("ellipse_circle", "freeform_3d"):
        return None

    if geom_type in ("diamond", "rotated_rect_or_quad") or abs(angle_deg) >= 2.0:
        def _is_skewed_glass_quad(q: np.ndarray) -> bool:
            if q is None or q.shape != (4, 2):
                return True
            w_t = float(np.linalg.norm(q[1] - q[0]))
            w_b = float(np.linalg.norm(q[2] - q[3]))
            h_l = float(np.linalg.norm(q[3] - q[0]))
            h_r = float(np.linalg.norm(q[2] - q[1]))
            if min(w_t, w_b, h_l, h_r) < 12.0:
                return True
            if min(h_l, h_r) / max(h_l, h_r) < 0.78 or min(w_t, w_b) / max(w_t, w_b) < 0.78:
                return True
            return False

        # 반투명 유리 제목바는 배경 그림자에 의해 초기 마스크가 사다리꼴로 찌그러질 수 있으므로
        # 평행성 검증에 실패하면 이중 림 기반 `_snap_tilted_quad_4sides`로 정밀 보정한다.
        use_quad_init = quad_init is not None and not _is_skewed_glass_quad(quad_init)
        if use_quad_init:
            quad, quad_info = _snap_quad_edges_subpixel(
                img_rgb,
                maps,
                quad_init,
                kind="ui_glass_bar",
                solid_text_mask=solid_text_mask,
                geom_type=geom_type,
            )
            if _is_skewed_glass_quad(quad):
                quad, quad_info = _snap_tilted_quad_4sides(
                    img_rgb,
                    maps,
                    seed_bbox,
                    anchor_bbox,
                    eff_angle,
                    kind="ui_glass_bar",
                    solid_text_mask=solid_text_mask,
                    fastsam_raw=fastsam_raw,
                )
        else:
            quad, quad_info = _snap_tilted_quad_4sides(
                img_rgb,
                maps,
                seed_bbox,
                anchor_bbox,
                eff_angle,
                kind="ui_glass_bar",
                solid_text_mask=solid_text_mask,
                fastsam_raw=fastsam_raw,
            )
        radius = float(quad_info["corner_radius"])
        h_mat = np.asarray(quad_info["homography_H"], dtype=np.float64)
        c_wh = tuple(quad_info["canonical_wh"])
        alpha_f, sdf_img = _draw_quad_rounded_rect_alpha(h, w, quad, h_mat, c_wh, radius, return_sdf=True)
        alpha_f = _trim_exterior_mat_fringe(img_rgb, maps, alpha_f, solid_text_mask, sdf_img=sdf_img)
        mask_u8 = (alpha_f >= 0.5).astype(np.uint8) * 255
        ys, xs = np.where(mask_u8 > 127)
        if len(xs) < 400:
            return None
        bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        photo_lock = _detect_inner_photo_or_frame_lock(
            img_rgb, maps, mask_u8 > 127, quad_info=quad_info, solid_text_mask=solid_text_mask
        )
        res_dict: dict[str, Any] = {
            "mask": mask_u8,
            "source_rgb": img_rgb,
            "alpha_f": alpha_f,
            "bbox": [bx1, by1, bx2 - bx1, by2 - by1],
            "corner_radius": float(radius),
            "geom_type": geom_type,
            "quad_info": {
                "quad_4pt": quad_info["quad_4pt"],
                "homography_H": quad_info["homography_H"],
                "canonical_wh": quad_info["canonical_wh"],
            },
            "rotation_deg": float(eff_angle),
            "is_framed_plaque": bool((node.get("attrs") or {}).get("is_framed_plaque", False)),
            "label": "ui_glass_bar",
            "layer_level": 3,
            "layer_tier": "ui_glass_bar",
            "material_type": "frosted_glass",
            "needs_text_inpaint": True,
            "has_intentional_white": True,
            "node_id": str(node.get("id", "ui_glass_bar")),
        }
        if photo_lock is not None:
            res_dict["photo_lock"] = photo_lock
        return res_dict

    # 수평 무회귀 게이트 (abs(angle_deg) < 2.0): 기존 수평 추출 + 외곽 프린지 트리밍 + 이중 림 메타 반환
    x1, y1, x2, y2, radius, snap_meta = _snap_glass_box_4sides(
        maps, seed_bbox, anchor_bbox, is_bubble=False, return_meta=True
    )
    alpha_f = _draw_rounded_rect_alpha(h, w, x1, y1, x2, y2, radius)
    alpha_f = _trim_exterior_mat_fringe(img_rgb, maps, alpha_f, solid_text_mask)
    mask_u8 = (alpha_f >= 0.5).astype(np.uint8) * 255
    if int((mask_u8 > 127).sum()) < 400:
        return None

    return {
        "mask": mask_u8,
        "source_rgb": img_rgb,
        "alpha_f": alpha_f,
        "bbox": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
        "inner_bbox": list(snap_meta["inner_bbox"]),
        "is_double_rim": bool(snap_meta["is_double_rim"]),
        "is_framed_plaque": bool((node.get("attrs") or {}).get("is_framed_plaque", False)),
        "corner_radius": float(radius),
        "rotation_deg": float(angle_deg),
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
    *,
    neighbor_boxes: list[tuple[int, int, int, int]] | None = None,
    v_rim_only: bool = False,
) -> tuple[float, list[tuple[int, int]] | None]:
    """말풍선 4변 중 지정된 `side`('bottom'|'top'|'left'|'right')에서 테두리 결손(Gap)과 삼각형 꼬리를
    이중 모드(모드 A: 불투명 채움 꼬리 / 모드 B: 반투명 Gap-Anchored V-Rim 꼬리)로 검출한다."""
    h, w = img_rgb.shape[:2]
    bw = x2 - x1
    bh = y2 - y1
    r_pad = max(6, min(14, int(round(radius)) + 2))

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
        border_strip = edge_map[max(0, y2 - 3) : min(h, y2 + 2), s_start:s_end]
        border_1d = np.max(border_strip, axis=0)
        border_rim_1d = np.max(rim[max(0, y2 - 3) : min(h, y2 + 2), s_start:s_end], axis=0)
        # 바깥 ROI: (t, s) 형태
        out_lab = maps["lab"][y2 : y2 + t_max, s_start:s_end]
        out_gray = maps["gray"][y2 : y2 + t_max, s_start:s_end]
        out_edge = edge_map[y2 : y2 + t_max, s_start:s_end]
        out_rim = rim[y2 : y2 + t_max, s_start:s_end]

        def to_xy(s_val: float, t_val: float) -> tuple[int, int]:
            return int(round(s_start + s_val)), int(round(y2 + t_val))

    elif side == "top":
        s_start, s_end = x1 + r_pad, x2 - r_pad
        t_max = min(max_tail_h, y1)
        if s_end - s_start < 16 or t_max < 8:
            return 0.0, None
        border_strip = edge_map[max(0, y1 - 2) : min(h, y1 + 3), s_start:s_end]
        border_1d = np.max(border_strip, axis=0)
        border_rim_1d = np.max(rim[max(0, y1 - 2) : min(h, y1 + 3), s_start:s_end], axis=0)
        out_lab = maps["lab"][y1 - t_max : y1, s_start:s_end][::-1, :, :]
        out_gray = maps["gray"][y1 - t_max : y1, s_start:s_end][::-1, :]
        out_edge = edge_map[y1 - t_max : y1, s_start:s_end][::-1, :]
        out_rim = rim[y1 - t_max : y1, s_start:s_end][::-1, :]

        def to_xy(s_val: float, t_val: float) -> tuple[int, int]:
            return int(round(s_start + s_val)), int(round(y1 - t_val))

    elif side == "left":
        s_start, s_end = y1 + r_pad, y2 - r_pad
        t_max = min(max_tail_h, x1)
        if s_end - s_start < 14 or t_max < 8:
            return 0.0, None
        border_strip = edge_map[s_start:s_end, max(0, x1 - 2) : min(w, x1 + 3)]
        border_1d = np.max(border_strip, axis=1)
        border_rim_1d = np.max(rim[s_start:s_end, max(0, x1 - 2) : min(w, x1 + 3)], axis=1)
        out_lab = np.transpose(maps["lab"][s_start:s_end, x1 - t_max : x1][:, ::-1, :], (1, 0, 2))
        out_gray = maps["gray"][s_start:s_end, x1 - t_max : x1][:, ::-1].T
        out_edge = edge_map[s_start:s_end, x1 - t_max : x1][:, ::-1].T
        out_rim = rim[s_start:s_end, x1 - t_max : x1][:, ::-1].T

        def to_xy(s_val: float, t_val: float) -> tuple[int, int]:
            return int(round(x1 - t_val)), int(round(s_start + s_val))

    elif side == "right":
        s_start, s_end = y1 + r_pad, y2 - r_pad
        t_max = min(max_tail_h, w - 1 - x2)
        if s_end - s_start < 14 or t_max < 8:
            return 0.0, None
        border_strip = edge_map[s_start:s_end, max(0, x2 - 3) : min(w, x2 + 2)]
        border_1d = np.max(border_strip, axis=1)
        border_rim_1d = np.max(rim[s_start:s_end, max(0, x2 - 3) : min(w, x2 + 2)], axis=1)
        out_lab = np.transpose(maps["lab"][s_start:s_end, x2 : x2 + t_max], (1, 0, 2))
        out_gray = maps["gray"][s_start:s_end, x2 : x2 + t_max].T
        out_edge = edge_map[s_start:s_end, x2 : x2 + t_max].T
        out_rim = rim[s_start:s_end, x2 : x2 + t_max].T

        def to_xy(s_val: float, t_val: float) -> tuple[int, int]:
            return int(round(x2 + t_val)), int(round(s_start + s_val))
    else:
        return 0.0, None

    s_len = s_end - s_start
    if out_gray.shape[0] < 8 or out_gray.shape[1] < 14:
        return 0.0, None

    def _tip_in_neighbor(px: int, py: int) -> bool:
        if not neighbor_boxes:
            return False
        for ox1, oy1, ox2, oy2 in neighbor_boxes:
            if (ox1 - 2) <= px <= (ox2 + 2) and (oy1 - 2) <= py <= (oy2 + 2):
                return True
        return False

    # =========================================================================
    # 모드 A: 불투명/유리 채움 돌출 꼬리 검출 (기존 로직 보존)
    # =========================================================================
    b_med = float(np.median(border_1d))
    b_smooth = cv2.GaussianBlur(border_1d.reshape(1, -1).astype(np.float32), (5, 1), 0).ravel()
    gap_mask = b_smooth < max(10.0, b_med * 0.58)

    de_inner = np.linalg.norm(out_lab - inner_lab[None, None, :], axis=2)
    bg_row_start = max(4, int(t_max * 0.65))
    bg_gray_col = np.median(out_gray[bg_row_start:, :], axis=0)
    bg_lab_col = np.median(out_lab[bg_row_start:, :, :], axis=0)
    de_bg = np.linalg.norm(out_lab - bg_lab_col[None, :, :], axis=2)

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

    for lbl in (range(1, num_l) if not v_rim_only else ()):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 24 or area > int(s_len * t_max * 0.35):
            continue
        comp = labels == lbl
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
        near_tip_s = ss[ts >= max(1, tip_t - 2)]
        tip_s = float(np.median(near_tip_s))
        if (int(near_tip_s.max()) - int(near_tip_s.min()) + 1) > max(6, int(base_w * 0.65)):
            continue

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

        p_tip_a = to_xy(opt_ts, opt_tt + 0.5)
        if _tip_in_neighbor(p_tip_a[0], p_tip_a[1]):
            continue

        # [v7.1] 비종결 가늘고 긴 사선 지시선/연결선(예: s08 사선 흰색 지시선) 가짜 꼬리 오탐 차단 3중 가드
        base_w_opt = max(1.0, float(opt_s2 - opt_s1))
        if base_w_opt < 9.0 or (float(opt_tt) / base_w_opt) > 1.85:
            continue
        skew_opt = abs(float(opt_ts) - 0.5 * (float(opt_s1) + float(opt_s2)))
        if skew_opt > max(base_w_opt * 1.35, float(opt_tt) * 1.15):
            continue
        if tip_t >= t_max - 2:
            ceil_cols = np.where(comp[max(0, t_max - 2) :, :].any(axis=0))[0]
            if len(ceil_cols) > 0 and (int(ceil_cols.max()) - int(ceil_cols.min()) + 1) <= 8:
                continue

        g_slice = gap_mask[int(opt_s1) : int(opt_s2) + 1]
        gap_ratio = float(g_slice.mean()) if len(g_slice) > 0 else 0.0
        # [v7.2] 닫힌 밝은 유리 테두리(unbroken rim: med > 7.5 & 결손 비율 < 35%) 바깥 외부 소품 오탐 차단
        b_rim_sub = border_rim_1d[min(s_len - 1, int(opt_s1) + 1) : max(int(opt_s1) + 2, int(opt_s2))]
        if (
            b_rim_sub.size > 0
            and float(np.median(b_rim_sub)) > 7.5
            and float(np.mean((b_rim_sub <= 5.5).astype(np.float32))) < 0.35
        ):
            continue
        tri_area = 0.5 * max(1.0, opt_s2 - opt_s1) * max(1.0, opt_tt)
        fill_ratio = min(1.3, area / tri_area)
        if fill_ratio < 0.38:
            continue

        score = best_e * (0.75 + 0.55 * gap_ratio) * (0.6 + 0.4 * min(1.0, fill_ratio))
        if score > best_score:
            best_score = score
            p1 = to_xy(opt_s1, -2.0)
            p2 = to_xy(opt_s2, -2.0)
            best_poly = [p1, p2, p_tip_a]

    # =========================================================================
    # 모드 B: Gap-Anchored V-Rim Triangle Detector (반투명 유리 V-림 꼬리 병렬 검출)
    # =========================================================================
    if t_max >= 10 and s_len >= 18:
        # 1px 이산화 보완을 위해 3x3 최대값 필터된 외곽 림 맵(V-대각선 탐색용)과 원시 림 맵(내부 평탄도용)
        out_rim_dil = cv2.dilate(out_rim.astype(np.float32), np.ones((3, 3), np.uint8))

        # 림 결손(gap) 후보 구간 추출: border_rim_1d <= 5.5
        rim_gap_mask = border_rim_1d <= 5.5
        gap_centers: list[tuple[int, int, float, float]] = []
        idx_s = 0
        while idx_s < s_len:
            if not rim_gap_mask[idx_s]:
                idx_s += 1
                continue
            g_start = idx_s
            while idx_s < s_len and rim_gap_mask[idx_s]:
                idx_s += 1
            g_end = idx_s - 1
            g_len = g_end - g_start + 1
            if g_len < 5 or g_len > 38:
                continue
            gap_inner = float(np.median(border_rim_1d[g_start : g_end + 1]))
            if gap_inner > 5.5:
                continue
            # 양옆 플랭크 림 강도 검증
            fl_l_slice = border_rim_1d[max(0, g_start - 8) : g_start]
            fl_r_slice = border_rim_1d[g_end + 1 : min(s_len, g_end + 9)]
            if fl_l_slice.size == 0 or fl_r_slice.size == 0:
                continue
            fl_l = float(np.max(fl_l_slice))
            fl_r = float(np.max(fl_r_slice))
            flank_rim = min(fl_l, fl_r)
            if flank_rim < gap_inner + 2.5:
                continue
            sc_mid = int(round(0.5 * (g_start + g_end)))
            gap_centers.append((sc_mid, g_len, gap_inner, flank_rim))

        # 긴 결손 구간이 여러 개이거나 살짝 경계가 갈린 경우를 위해 각 결손 구간 중심 기반 V-스캔
        best_b_score = 0.0
        best_b_poly: list[tuple[int, int]] | None = None

        t_hi = min(18, t_max - 1)
        if t_hi >= 9 and gap_centers:
            # 삼각형 내부 픽셀 샘플용 그리드 준비
            tt_grid, ss_grid = np.mgrid[0:t_max, 0:s_len].astype(np.float32)

            for sc_mid, g_len, gap_inner, flank_rim in gap_centers:
                # 중심 후보(결손 중심 ±2px) 및 half_w ∈ [7..16], tip_t ∈ [9..18] 스캔
                hw_min = max(7, min(12, g_len // 2 - 2))
                hw_max = min(16, max(12, g_len // 2 + 4))
                for c_off in (-2, 0, 2):
                    sc = sc_mid + c_off
                    if sc < 7 or sc >= s_len - 7:
                        continue
                    for hw in range(hw_min, hw_max + 1):
                        s1_b = sc - hw
                        s2_b = sc + hw
                        if s1_b < 0 or s2_b >= s_len:
                            continue
                        for tt in range(9, t_hi + 1):
                            for ts_off in (-2, 0, 2):
                                tip_s_b = float(np.clip(sc + ts_off, s1_b + 2, s2_b - 2))
                                p_tip_b = to_xy(tip_s_b, float(tt) + 0.5)
                                if _tip_in_neighbor(p_tip_b[0], p_tip_b[1]):
                                    continue

                                steps = max(10, tt + 2)
                                u = np.linspace(0.10, 0.95, steps)
                                es1 = np.clip(np.round(s1_b + u * (tip_s_b - s1_b)).astype(np.int32), 0, s_len - 1)
                                es2 = np.clip(np.round(s2_b + u * (tip_s_b - s2_b)).astype(np.int32), 0, s_len - 1)
                                et = np.clip(np.round(1.0 + u * (tt - 1.0)).astype(np.int32), 0, t_max - 1)

                                leg1 = out_rim_dil[et, es1]
                                leg2 = out_rim_dil[et, es2]
                                cov1 = float(np.mean((leg1 >= 5.0).astype(np.float32)))
                                cov2 = float(np.mean((leg2 >= 5.0).astype(np.float32)))
                                if min(cov1, cov2) < 0.60:
                                    continue

                                m1 = float(np.mean(leg1))
                                m2 = float(np.mean(leg2))
                                leg_rim_min = min(m1, m2)
                                if leg_rim_min < 7.5:
                                    continue

                                # 삼각형 내부 평탄도 검증 (나뭇잎 등 고주파 텍스처 오탐 0% 차단)
                                # t ∈ [2, tt - 2] 구간에서 두 대각선 안쪽 2px 이상 들어온 코어 픽셀만 평가
                                t_sub_hi = max(3, tt - 2)
                                t_frac = (tt_grid[2:t_sub_hi, s1_b : s2_b + 1] - 1.0) / max(1.0, float(tt - 1))
                                s_left_b = float(s1_b) + t_frac * (tip_s_b - float(s1_b)) + 2.0
                                s_right_b = float(s2_b) + t_frac * (tip_s_b - float(s2_b)) - 2.0
                                s_cur = ss_grid[2:t_sub_hi, s1_b : s2_b + 1]
                                in_tri = (s_cur >= s_left_b) & (s_cur <= s_right_b)
                                if int(in_tri.sum()) < 6:
                                    continue
                                in_rim_vals = out_rim[2:t_sub_hi, s1_b : s2_b + 1][in_tri]
                                in_rim_med = float(np.median(in_rim_vals))
                                if in_rim_med > leg_rim_min * 0.60:
                                    continue

                                # 종합 V-Rim 점수 (모드 A 점수 스케일과 일관되게 보정)
                                flatness_bonus = max(0.0, 1.0 - in_rim_med / max(1.0, leg_rim_min))
                                flank_bonus = min(1.0, (flank_rim - gap_inner) / 14.0)
                                sc_b = (
                                    (0.55 * (0.5 * (m1 + m2)) + 0.45 * leg_rim_min)
                                    * 1.85
                                    * (0.65 + 0.35 * min(cov1, cov2))
                                    * (0.85 + 0.25 * flatness_bonus)
                                    * (0.95 + 0.15 * flank_bonus)
                                )
                                if sc_b > best_b_score:
                                    best_b_score = sc_b
                                    p1_b = to_xy(float(s1_b), -2.0)
                                    p2_b = to_xy(float(s2_b), -2.0)
                                    best_b_poly = [p1_b, p2_b, p_tip_b]

        if best_b_poly is not None and best_b_score > best_score:
            best_score = best_b_score
            best_poly = best_b_poly

    return float(best_score), best_poly


def _extract_speech_bubble(
    img_rgb: np.ndarray,
    node: dict[str, Any],
    solid_text_mask: np.ndarray,
    maps: dict[str, np.ndarray],
    texts: list[dict[str, Any]] | None = None,
    scene_graph: dict[str, Any] | None = None,
    fastsam_raw: list[tuple[np.ndarray, float]] | None = None,
    neighbor_anchors: list[tuple[int, int, int, int]] | None = None,
    neighbor_boxes: list[tuple[int, int, int, int]] | None = None,
) -> dict[str, Any] | None:
    """반투명 말풍선 본체(둥근 사각형, 이중 테두리 승격 포함) + 4변 결손/삼각형 꼬리를 단일 PNG 마스크로 통합 추출한다."""
    h, w = img_rgb.shape[:2]
    nb = node.get("bbox")
    if not nb or len(nb) < 4:
        return None
    seed_bbox = _clip_bbox_xyxy(nb[0], nb[1], nb[0] + nb[2], nb[1] + nb[3], w, h)
    anchor_bbox = _get_node_text_anchor_bbox(node, solid_text_mask, texts, w, h)
    angle_deg = _resolve_node_rotation_deg(node, scene_graph, texts)
    geom_type, quad_init, eff_angle = _resolve_node_geometry(
        img_rgb,
        maps,
        node,
        seed_bbox,
        anchor_bbox,
        angle_deg,
        solid_text_mask=solid_text_mask,
        fastsam_raw=fastsam_raw,
    )

    if geom_type in ("ellipse_circle", "freeform_3d"):
        return None

    # [v7.2] 수평 말풍선이 quad_init 미세 왜곡으로 회전 경로로 빠져 꼬리 검출을 건너뛰는 버그 방지:
    # abs(angle_deg) < 2.0이고 quad_init 4변 축 편차가 모두 < 2.0°이면 axis_rect로 정규화
    if quad_init is not None and abs(angle_deg) < 2.0:
        q_chk = np.asarray(quad_init, dtype=np.float32).reshape(4, 2)
        if all(
            _axis_deviation_deg(
                float(q_chk[(k + 1) % 4, 0] - q_chk[k, 0]),
                float(q_chk[(k + 1) % 4, 1] - q_chk[k, 1]),
            )
            < 2.0
            for k in range(4)
        ):
            geom_type = "axis_rect"

    if geom_type in ("diamond", "rotated_rect_or_quad") or abs(angle_deg) >= 2.0:
        if quad_init is not None:
            quad, quad_info = _snap_quad_edges_subpixel(
                img_rgb,
                maps,
                quad_init,
                kind="ui_speech_bubble",
                solid_text_mask=solid_text_mask,
                geom_type=geom_type,
            )
        else:
            q_seed, _ = _snap_tilted_quad_4sides(
                img_rgb,
                maps,
                seed_bbox,
                anchor_bbox,
                eff_angle,
                kind="ui_speech_bubble",
                solid_text_mask=solid_text_mask,
                fastsam_raw=fastsam_raw,
            )
            quad, quad_info = _snap_quad_edges_subpixel(
                img_rgb,
                maps,
                q_seed,
                kind="ui_speech_bubble",
                solid_text_mask=solid_text_mask,
                geom_type=geom_type,
            )
        radius = float(quad_info["corner_radius"])
        h_mat = np.asarray(quad_info["homography_H"], dtype=np.float64)
        c_wh = tuple(quad_info["canonical_wh"])
        alpha_f, sdf_img = _draw_quad_rounded_rect_alpha(h, w, quad, h_mat, c_wh, radius, return_sdf=True)
        alpha_f = _trim_exterior_mat_fringe(img_rgb, maps, alpha_f, solid_text_mask, sdf_img=sdf_img)
        mask_u8 = (alpha_f >= 0.5).astype(np.uint8) * 255
        ys, xs = np.where(mask_u8 > 127)
        if len(xs) < 250:
            return None
        bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        photo_lock = _detect_inner_photo_or_frame_lock(
            img_rgb, maps, mask_u8 > 127, quad_info=quad_info, solid_text_mask=solid_text_mask
        )
        res_b: dict[str, Any] = {
            "mask": mask_u8,
            "source_rgb": img_rgb,
            "alpha_f": alpha_f,
            "bbox": [bx1, by1, bx2 - bx1, by2 - by1],
            "body_bbox": [bx1, by1, bx2 - bx1, by2 - by1],
            "anchor_bbox": list(anchor_bbox),
            "pointer_dir": None,
            "tail_polygon": None,
            "geom_type": geom_type,
            "quad_info": {
                "quad_4pt": quad_info["quad_4pt"],
                "homography_H": quad_info["homography_H"],
                "canonical_wh": quad_info["canonical_wh"],
            },
            "rotation_deg": float(eff_angle),
            "label": "ui_speech_bubble",
            "layer_level": 3,
            "layer_tier": "ui_speech_bubble",
            "material_type": "frosted_glass",
            "needs_text_inpaint": True,
            "has_intentional_white": True,
            "node_id": str(node.get("id", "ui_speech_bubble")),
        }
        if photo_lock is not None:
            res_b["photo_lock"] = photo_lock
        return res_b

    # 수평 말풍선 추출 (이중 유리 테두리 승격 + 이중 모드 꼬리 검출)
    # 1) 본체 둥근 사각형 정밀 스냅 (1단계 내부 스냅 + 2단계 이중 유리 외곽 승격)
    x1, y1, x2, y2, radius, snap_meta = _snap_glass_box_4sides(
        maps,
        seed_bbox,
        anchor_bbox,
        is_bubble=True,
        neighbor_anchors=neighbor_anchors,
        return_meta=True,
    )
    inner_bbox = tuple(snap_meta["inner_bbox"])
    is_double_rim = bool(snap_meta["is_double_rim"])
    alpha_body = _draw_rounded_rect_alpha(h, w, x1, y1, x2, y2, radius)

    # 2) 확장된 최외곽 경계 (x1, y1, x2, y2) 기준 4변 꼬리 이중 모드 검출
    attrs = node.get("attrs") or {}
    hint_dir = str(attrs.get("pointer_dir") or "").strip().lower()
    dir_alias = {"down": "bottom", "bottom": "bottom", "up": "top", "top": "top", "left": "left", "right": "right"}
    preferred_side = dir_alias.get(hint_dir)
    eff_neighbor_boxes = neighbor_boxes if neighbor_boxes is not None else neighbor_anchors

    best_score = 0.0
    best_side: str | None = None
    best_poly: list[tuple[int, int]] | None = None

    for side in ("bottom", "left", "right", "top"):
        sc, poly = _detect_bubble_tail_on_side(
            img_rgb,
            maps,
            x1,
            y1,
            x2,
            y2,
            radius,
            side,
            neighbor_boxes=eff_neighbor_boxes,
            v_rim_only=is_double_rim,
        )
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
    node_tail_sc = float(attrs.get("tail_score", 0.0) or 0.0)
    min_tail_thr = 30.0 if (node_tail_sc <= 0.0 and preferred_side is None and not is_double_rim) else 18.0
    if best_poly is not None and best_score >= min_tail_thr:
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
    else:
        best_side = None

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
        "inner_bbox": [int(inner_bbox[0]), int(inner_bbox[1]), int(inner_bbox[2] - inner_bbox[0]), int(inner_bbox[3] - inner_bbox[1])],
        "anchor_bbox": list(anchor_bbox),
        "corner_radius": float(radius),
        "is_double_rim": is_double_rim,
        "pointer_dir": best_side,
        "tail_polygon": tail_pts,
        "rotation_deg": float(angle_deg),
        "label": "ui_speech_bubble",
        "layer_level": 3,
        "layer_tier": "ui_speech_bubble",
        "material_type": "frosted_glass",
        "needs_text_inpaint": True,
        "has_intentional_white": True,
        "node_id": str(node.get("id", "ui_speech_bubble")),
    }


def _restore_amodal_speech_bubble_rgb(
    src_rgb: np.ndarray,
    alpha_back: np.ndarray,
    ov_rgb: np.ndarray,
    body_bbox_xywh: list[int],
    inner_bbox_xywh: list[int] | None,
    corner_radius: float,
    solid_text_mask: np.ndarray | None,
) -> np.ndarray:
    """겹친 뒤쪽 말풍선(`back`)의 `ov_rgb` 영역만 구조 보존 방식으로 비파괴 Amodal RGB 복원한다.

    (a) 내부 본체(`inner_bbox`): 같은 카드의 비텍스트·비겹침 인접 행(위/아래)과 열(좌/우) 거리 가중 보간 +
        조명 그라데이션 보존으로 좌→우 밝기 변화까지 매끄럽게 복원.
    (b) 이중 테두리 외곽 베젤(`outer - inner`): 수직/수평 베젤은 같은 변의 가려지지 않은 세그먼트 복제 +
        밝기 오프셋(`ΔL*`) 정합, 가려진 코너는 같은 카드의 가려지지 않은 인접 코너를 상하/좌우 반전 미러 복사 +
        경계 `L*` 정합 후 3px 페더링 블렌딩.
    """
    h, w = src_rgb.shape[:2]
    out_rgb = src_rgb.copy()
    if int(ov_rgb.sum()) < 4:
        return out_rgb

    bx, by, bw, bh = [int(v) for v in body_bbox_xywh]
    ox1, oy1, ox2, oy2 = _clip_bbox_xyxy(bx, by, bx + bw, by + bh, w, h)
    if inner_bbox_xywh is not None and len(inner_bbox_xywh) >= 4:
        ix, iy, iw, ih = [int(v) for v in inner_bbox_xywh]
        ix1, iy1, ix2, iy2 = _clip_bbox_xyxy(ix, iy, ix + iw, iy + ih, w, h)
        # 안전 가드: inner가 outer 내부에 정상 포함되도록 보정
        ix1 = max(ox1 + 2, min(ox2 - 6, ix1))
        iy1 = max(oy1 + 2, min(oy2 - 6, iy1))
        ix2 = max(ix1 + 4, min(ox2 - 2, ix2))
        iy2 = max(iy1 + 4, min(oy2 - 2, iy2))
    else:
        pad_in = max(3, min(8, int(round(min(bw, bh) * 0.08))))
        ix1, iy1, ix2, iy2 = _clip_bbox_xyxy(ox1 + pad_in, oy1 + pad_in, ox2 - pad_in, oy2 - pad_in, w, h)

    # ROI 좌표계(outer + 2px)로 축소하여 고속 처리
    rx1, ry1, rx2, ry2 = _clip_bbox_xyxy(ox1 - 2, oy1 - 2, ox2 + 2, oy2 + 2, w, h)
    rh, rw = ry2 - ry1, rx2 - rx1
    roi_orig = src_rgb[ry1:ry2, rx1:rx2].copy()
    roi_work = roi_orig.astype(np.float32)
    roi_alpha = alpha_back[ry1:ry2, rx1:rx2]
    roi_ov = ov_rgb[ry1:ry2, rx1:rx2]
    roi_valid = roi_alpha > 0.02

    if solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w):
        roi_txt = (
            cv2.dilate(
                (solid_text_mask[ry1:ry2, rx1:rx2] > 127).astype(np.uint8) * 255,
                np.ones((7, 7), np.uint8),
            )
            > 127
        )
    else:
        roi_txt = np.zeros((rh, rw), dtype=bool)

    # ROI 로컬 경계
    lox1, loy1, lox2, loy2 = ox1 - rx1, oy1 - ry1, ox2 - rx1, oy2 - ry1
    lix1, liy1, lix2, liy2 = ix1 - rx1, iy1 - ry1, ix2 - rx1, iy2 - ry1

    in_inner = np.zeros((rh, rw), dtype=bool)
    in_inner[liy1:liy2, lix1:lix2] = True
    clean_inner = in_inner & (roi_alpha >= 0.5) & (~roi_ov) & (~roi_txt)
    if int(clean_inner.sum()) < 20:
        clean_inner = in_inner & (roi_alpha >= 0.5) & (~roi_ov)

    # -------------------------------------------------------------------------
    # (a) 내부 본체(inner_bbox) 복원: 행/열 거리 가중 보간 + 조명 그라데이션 보존
    # -------------------------------------------------------------------------
    ov_inner = roi_ov & in_inner
    if ov_inner.any() and int(clean_inner.sum()) >= 10:
        # 노이즈 억제를 위해 깨끗한 내부 픽셀만 살짝 평활화된 샘플 소스 생성
        w_clean = clean_inner.astype(np.float32)
        num_blur = cv2.GaussianBlur(roi_orig.astype(np.float32) * w_clean[:, :, None], (5, 5), 1.0)
        den_blur = cv2.GaussianBlur(w_clean, (5, 5), 1.0)
        smooth_src = np.where(den_blur[:, :, None] > 1e-3, num_blur / np.maximum(den_blur[:, :, None], 1e-3), roi_orig.astype(np.float32))

        # 4방향 최근접 clean_inner 픽셀 좌표/거리 전파 (좌/우/상/하)
        inf_d = float(rh + rw + 10)
        d_left = np.full((rh, rw), inf_d, dtype=np.float32)
        c_left = np.zeros((rh, rw, 3), dtype=np.float32)
        d_right = np.full((rh, rw), inf_d, dtype=np.float32)
        c_right = np.zeros((rh, rw, 3), dtype=np.float32)
        d_top = np.full((rh, rw), inf_d, dtype=np.float32)
        c_top = np.zeros((rh, rw, 3), dtype=np.float32)
        d_bot = np.full((rh, rw), inf_d, dtype=np.float32)
        c_bot = np.zeros((rh, rw, 3), dtype=np.float32)

        for x in range(lix1, lix2):
            m = clean_inner[liy1:liy2, x]
            if x == lix1:
                d_left[liy1:liy2, x] = np.where(m, 0.0, inf_d)
                c_left[liy1:liy2, x] = np.where(m[:, None], smooth_src[liy1:liy2, x], 0.0)
            else:
                prev_d = d_left[liy1:liy2, x - 1]
                d_left[liy1:liy2, x] = np.where(m, 0.0, np.minimum(inf_d, prev_d + 1.0))
                c_left[liy1:liy2, x] = np.where(m[:, None], smooth_src[liy1:liy2, x], c_left[liy1:liy2, x - 1])

        for x in range(lix2 - 1, lix1 - 1, -1):
            m = clean_inner[liy1:liy2, x]
            if x == lix2 - 1:
                d_right[liy1:liy2, x] = np.where(m, 0.0, inf_d)
                c_right[liy1:liy2, x] = np.where(m[:, None], smooth_src[liy1:liy2, x], 0.0)
            else:
                prev_d = d_right[liy1:liy2, x + 1]
                d_right[liy1:liy2, x] = np.where(m, 0.0, np.minimum(inf_d, prev_d + 1.0))
                c_right[liy1:liy2, x] = np.where(m[:, None], smooth_src[liy1:liy2, x], c_right[liy1:liy2, x + 1])

        for y in range(liy1, liy2):
            m = clean_inner[y, lix1:lix2]
            if y == liy1:
                d_top[y, lix1:lix2] = np.where(m, 0.0, inf_d)
                c_top[y, lix1:lix2] = np.where(m[:, None], smooth_src[y, lix1:lix2], 0.0)
            else:
                prev_d = d_top[y - 1, lix1:lix2]
                d_top[y, lix1:lix2] = np.where(m, 0.0, np.minimum(inf_d, prev_d + 1.0))
                c_top[y, lix1:lix2] = np.where(m[:, None], smooth_src[y, lix1:lix2], c_top[y - 1, lix1:lix2])

        for y in range(liy2 - 1, liy1 - 1, -1):
            m = clean_inner[y, lix1:lix2]
            if y == liy2 - 1:
                d_bot[y, lix1:lix2] = np.where(m, 0.0, inf_d)
                c_bot[y, lix1:lix2] = np.where(m[:, None], smooth_src[y, lix1:lix2], 0.0)
            else:
                prev_d = d_bot[y + 1, lix1:lix2]
                d_bot[y, lix1:lix2] = np.where(m, 0.0, np.minimum(inf_d, prev_d + 1.0))
                c_bot[y, lix1:lix2] = np.where(m[:, None], smooth_src[y, lix1:lix2], c_bot[y + 1, lix1:lix2])

        # 유효 범위(최소/최대 색) 계산 및 폴백 최근접 색
        valid_px = smooth_src[clean_inner]
        c_min = np.percentile(valid_px, 2, axis=0) - 8.0
        c_max = np.percentile(valid_px, 98, axis=0) + 8.0
        _, edt_idx = ndimage.distance_transform_edt(~clean_inner, return_indices=True)

        oys, oxs = np.where(ov_inner)
        for py, px in zip(oys, oxs):
            dl, dr = float(d_left[py, px]), float(d_right[py, px])
            dt, db = float(d_top[py, px]), float(d_bot[py, px])
            has_l, has_r = dl < inf_d * 0.5, dr < inf_d * 0.5
            has_t, has_b = dt < inf_d * 0.5, db < inf_d * 0.5

            # 수평/수직 양쪽 보간 또는 가산 그라데이션(Coons) + IDW 결합
            acc = np.zeros(3, dtype=np.float32)
            w_sum = 0.0
            if has_l:
                wl = 1.0 / max(1.0, dl)
                acc += c_left[py, px] * wl
                w_sum += wl
            if has_r:
                wr = 1.0 / max(1.0, dr)
                acc += c_right[py, px] * wr
                w_sum += wr
            if has_t:
                wt = 1.0 / max(1.0, dt)
                acc += c_top[py, px] * wt
                w_sum += wt
            if has_b:
                wb = 1.0 / max(1.0, db)
                acc += c_bot[py, px] * wb
                w_sum += wb

            if w_sum > 0.0:
                idw_val = acc / w_sum
                # 코너 가림(예: 좌+상 존재, 우+하 없음) 시 좌→우 조명 그라데이션 보존 가산 보간 혼합
                grad_est: np.ndarray | None = None
                if has_l and has_t and (not has_r) and (not has_b):
                    ref_x = max(lix1, int(round(px - dl)))
                    ref_y = max(liy1, int(round(py - dt)))
                    if clean_inner[ref_y, ref_x]:
                        grad_est = c_top[py, px] + c_left[py, px] - smooth_src[ref_y, ref_x]
                elif has_r and has_t and (not has_l) and (not has_b):
                    ref_x = min(lix2 - 1, int(round(px + dr)))
                    ref_y = max(liy1, int(round(py - dt)))
                    if clean_inner[ref_y, ref_x]:
                        grad_est = c_top[py, px] + c_right[py, px] - smooth_src[ref_y, ref_x]
                elif has_l and has_b and (not has_r) and (not has_t):
                    ref_x = max(lix1, int(round(px - dl)))
                    ref_y = min(liy2 - 1, int(round(py + db)))
                    if clean_inner[ref_y, ref_x]:
                        grad_est = c_bot[py, px] + c_left[py, px] - smooth_src[ref_y, ref_x]
                elif has_r and has_b and (not has_l) and (not has_t):
                    ref_x = min(lix2 - 1, int(round(px + dr)))
                    ref_y = min(liy2 - 1, int(round(py + db)))
                    if clean_inner[ref_y, ref_x]:
                        grad_est = c_bot[py, px] + c_right[py, px] - smooth_src[ref_y, ref_x]

                if grad_est is not None:
                    val = 0.65 * grad_est + 0.35 * idw_val
                else:
                    val = idw_val
                roi_work[py, px] = np.clip(val, np.maximum(0.0, c_min), np.minimum(255.0, c_max))
            else:
                roi_work[py, px] = smooth_src[edt_idx[0][py, px], edt_idx[1][py, px]]

    # -------------------------------------------------------------------------
    # (b) 외곽 베젤(outer - inner) + 코너 구조 보존 복원
    # -------------------------------------------------------------------------
    ov_bezel = roi_ov & (~in_inner) & roi_valid
    if ov_bezel.any():
        bezel_t = max(4, min(18, max(lix1 - lox1, loy1 - loy1, lox2 - lix2, loy2 - liy2, liy1 - loy1)))
        c_sz = max(12, min(min(lox2 - lox1, loy2 - loy1) // 3, int(round(corner_radius)) + bezel_t + 2))

        # Lab 공간 밝기 정합 유틸리티 (내부 복원 완료된 roi_work 기준)
        work_lab = cv2.cvtColor(np.clip(roi_work, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)

        def _shift_patch_l(patch_rgb: np.ndarray, dl: float) -> np.ndarray:
            if abs(dl) < 0.5:
                return patch_rgb.astype(np.float32)
            p_lab = cv2.cvtColor(np.clip(patch_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
            p_lab[:, :, 0] = np.clip(p_lab[:, :, 0] + float(np.clip(dl, -40.0, 40.0)), 0.0, 255.0)
            return cv2.cvtColor(p_lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

        # b-1) 4개 직선 베젤(코너 제외): 같은 변의 가려지지 않은 최근접 행/열 복제 + 밝기 오프셋 정합
        # 상단/하단 수평 베젤
        for strip_y1, strip_y2, ref_y in (
            (loy1, liy1, min(liy2 - 1, liy1 + 2)),
            (liy2, loy2, max(liy1, liy2 - 3)),
        ):
            if strip_y2 <= strip_y1:
                continue
            sx_a = min(lox2 - 1, lox1 + c_sz)
            sx_b = max(sx_a, lox2 - c_sz)
            if sx_b <= sx_a:
                continue
            clean_cols = [
                x for x in range(sx_a, sx_b)
                if not roi_ov[strip_y1:strip_y2, x].any()
            ]
            if not clean_cols:
                continue
            clean_cols_arr = np.array(clean_cols, dtype=np.int32)
            for x in range(sx_a, sx_b):
                if not ov_bezel[strip_y1:strip_y2, x].any():
                    continue
                src_x = int(clean_cols_arr[np.argmin(np.abs(clean_cols_arr - x))])
                dl = float(work_lab[ref_y, x, 0] - work_lab[ref_y, src_x, 0])
                col_patch = _shift_patch_l(roi_orig[strip_y1:strip_y2, src_x : src_x + 1], dl)[:, 0, :]
                m_col = ov_bezel[strip_y1:strip_y2, x]
                roi_work[strip_y1:strip_y2, x][m_col] = col_patch[m_col]

        # 좌측/우측 수직 베젤
        for strip_x1, strip_x2, ref_x in (
            (lox1, lix1, min(lix2 - 1, lix1 + 2)),
            (lix2, lox2, max(lix1, lix2 - 3)),
        ):
            if strip_x2 <= strip_x1:
                continue
            sy_a = min(loy2 - 1, loy1 + c_sz)
            sy_b = max(sy_a, loy2 - c_sz)
            if sy_b <= sy_a:
                continue
            clean_rows = [
                y for y in range(sy_a, sy_b)
                if not roi_ov[y, strip_x1:strip_x2].any()
            ]
            if not clean_rows:
                continue
            clean_rows_arr = np.array(clean_rows, dtype=np.int32)
            for y in range(sy_a, sy_b):
                if not ov_bezel[y, strip_x1:strip_x2].any():
                    continue
                src_y = int(clean_rows_arr[np.argmin(np.abs(clean_rows_arr - y))])
                dl = float(work_lab[y, ref_x, 0] - work_lab[src_y, ref_x, 0])
                row_patch = _shift_patch_l(roi_orig[src_y : src_y + 1, strip_x1:strip_x2], dl)[0, :, :]
                m_row = ov_bezel[y, strip_x1:strip_x2]
                roi_work[y, strip_x1:strip_x2][m_row] = row_patch[m_row]

        # b-2) 4개 코너: 가려진 코너를 같은 카드의 가려지지 않은 인접 코너 상하/좌우 미러 복사 + L* 정합
        corners = {
            "TL": (loy1, min(loy2, loy1 + c_sz), lox1, min(lox2, lox1 + c_sz)),
            "TR": (loy1, min(loy2, loy1 + c_sz), max(lox1, lox2 - c_sz), lox2),
            "BL": (max(loy1, loy2 - c_sz), loy2, lox1, min(lox2, lox1 + c_sz)),
            "BR": (max(loy1, loy2 - c_sz), loy2, max(lox1, lox2 - c_sz), lox2),
        }
        # 인접 코너 우선순위: (원본 코너, flip_code: 0=상하반전, 1=좌우반전, -1=상하좌우반전)
        # 상하 미러는 좌→우 조명 그라데이션이 일치하므로 우선 선택!
        mirror_plan = {
            "BR": [("TR", 0), ("BL", 1), ("TL", -1)],
            "TR": [("BR", 0), ("TL", 1), ("BL", -1)],
            "BL": [("TL", 0), ("BR", 1), ("TR", -1)],
            "TL": [("BL", 0), ("TR", 1), ("BR", -1)],
        }
        # 갱신된 work_lab으로 코너 L* 기준 계산
        work_lab = cv2.cvtColor(np.clip(roi_work, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)

        for cname, (cy1, cy2, cx1, cx2) in corners.items():
            if cy2 <= cy1 or cx2 <= cx1:
                continue
            c_ov = ov_bezel[cy1:cy2, cx1:cx2]
            if not c_ov.any():
                continue
            ch, cw = cy2 - cy1, cx2 - cx1

            # 가장 적게 가려진 인접 코너 선택
            best_src_patch: np.ndarray | None = None
            best_src_occ = 1e9
            for src_name, flip_code in mirror_plan[cname]:
                sy1, sy2, sx1, sx2 = corners[src_name]
                if (sy2 - sy1) != ch or (sx2 - sx1) != cw:
                    continue
                src_occ = int(roi_ov[sy1:sy2, sx1:sx2].sum())
                if src_occ < best_src_occ:
                    best_src_occ = src_occ
                    mirrored = cv2.flip(roi_orig[sy1:sy2, sx1:sx2], flip_code)
                    best_src_patch = mirrored
                    if src_occ == 0:
                        break

            if best_src_patch is None:
                continue

            # 경계 L* 정합: 타깃 코너 내 가려지지 않은(또는 이미 복원된 내부) 픽셀 대비 L* 오프셋 계산
            mir_lab = cv2.cvtColor(best_src_patch, cv2.COLOR_RGB2LAB).astype(np.float32)
            ref_mask = (~c_ov) & (roi_alpha[cy1:cy2, cx1:cx2] >= 0.4)
            if int(ref_mask.sum()) >= 8:
                dl_corner = float(np.median(work_lab[cy1:cy2, cx1:cx2, 0][ref_mask] - mir_lab[:, :, 0][ref_mask]))
            else:
                dl_corner = 0.0
            matched_patch = _shift_patch_l(best_src_patch, dl_corner)
            roi_work[cy1:cy2, cx1:cx2][c_ov] = matched_patch[c_ov]

    # 3px 페더링 블렌딩(sigma=1.2, 7x7 Gaussian)으로 겹침 경계 무이음 합성
    blend = cv2.GaussianBlur(roi_ov.astype(np.float32), (7, 7), 1.2)
    # ov_rgb 내부 중심은 100% 복원 픽셀로 덮어 앞쪽 잔상 0% 보장
    ov_core = cv2.erode(roi_ov.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    blend = np.where(ov_core, 1.0, blend) * roi_valid.astype(np.float32)
    blend3 = np.clip(blend, 0.0, 1.0)[:, :, None]

    merged_roi = np.clip(
        roi_work * blend3 + roi_orig.astype(np.float32) * (1.0 - blend3),
        0.0,
        255.0,
    ).astype(np.uint8)
    out_rgb[ry1:ry2, rx1:rx2] = merged_roi
    return out_rgb


def _extract_speech_bubbles_batch(
    img_rgb: np.ndarray,
    bubble_nodes: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    maps: dict[str, np.ndarray],
    texts: list[dict[str, Any]] | None = None,
    scene_graph: dict[str, Any] | None = None,
    fastsam_raw: list[tuple[np.ndarray, float]] | None = None,
) -> list[dict[str, Any]]:
    """[v7.2] 형제 말풍선 일괄 추출: 이중 유리 외곽 스냅 + V-Rim 꼬리 + 비파괴 Amodal 완전 카드 복원."""
    h, w = img_rgb.shape[:2]
    anchors: list[tuple[int, int, int, int]] = [
        _get_node_text_anchor_bbox(n, solid_text_mask, texts, w, h) for n in bubble_nodes
    ]

    # 1차 사전 스냅으로 형제 말풍선의 확장 외곽 박스를 수집 (꼬리 tip의 형제 내부 오탐 배제용)
    pre_outer_boxes: list[tuple[int, int, int, int]] = []
    for i, node in enumerate(bubble_nodes):
        nb = node.get("bbox")
        if not nb or len(nb) < 4:
            pre_outer_boxes.append(anchors[i])
            continue
        sb = _clip_bbox_xyxy(nb[0], nb[1], nb[0] + nb[2], nb[1] + nb[3], w, h)
        nbr_anc = [anchors[j] for j in range(len(bubble_nodes)) if j != i]
        try:
            ox1, oy1, ox2, oy2, _ = _snap_glass_box_4sides(
                maps, sb, anchors[i], is_bubble=True, neighbor_anchors=nbr_anc
            )
            pre_outer_boxes.append((ox1, oy1, ox2, oy2))
        except Exception:
            pre_outer_boxes.append(sb)

    results: list[dict[str, Any]] = []
    for i, node in enumerate(bubble_nodes):
        neighbor_anchors = [anchors[j] for j in range(len(bubble_nodes)) if j != i]
        neighbor_boxes = [pre_outer_boxes[j] for j in range(len(bubble_nodes)) if j != i]
        try:
            res = _extract_speech_bubble(
                img_rgb,
                node,
                solid_text_mask,
                maps,
                texts,
                scene_graph=scene_graph,
                fastsam_raw=fastsam_raw,
                neighbor_anchors=neighbor_anchors,
                neighbor_boxes=neighbor_boxes,
            )
            if res is not None:
                results.append(res)
        except Exception as exc:
            logger.warning("ui_speech_bubble 추출 실패(node=%s): %s", node.get("id"), exc)

    # [v7.2] 파괴적 알파 감산 완전 폐기!
    # 3단계 우선순위 Front/Back 판정 + 뒤쪽(back) 카드 비파괴 Amodal 완전 복원
    if len(results) >= 2:
        k3 = np.ones((3, 3), np.uint8)
        k7 = np.ones((7, 7), np.uint8)
        r_rim = maps["r_rim"]
        gx_map = maps["gx"]
        gy_map = maps["gy"]
        has_tmask = solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w)
        txt_bin = (solid_text_mask > 127) if has_tmask else np.zeros((h, w), dtype=bool)
        non_txt_halo = (
            ~(cv2.dilate(txt_bin.astype(np.uint8) * 255, k7) > 127)
            if has_tmask
            else np.ones((h, w), dtype=bool)
        )

        # 각 카드의 실제 소속 OCR 줄/텍스트 bbox 기반 소유 텍스트 마스크 사전 계산
        # (다중행 합집합 anchor_bbox가 빈 모서리 너머 형제 카드 텍스트를 간접 포괄하는 오판 완전 차단!)
        node_by_id = {str(nd.get("id", "")): nd for nd in bubble_nodes}
        owned_txt_masks: list[np.ndarray] = []
        for res in results:
            om = np.zeros((h, w), dtype=bool)
            if has_tmask:
                nd = node_by_id.get(str(res.get("node_id", "")))
                t_indices = list((nd.get("attrs") or {}).get("text_indices") or []) if nd else []
                filled_from_lines = False
                if texts and t_indices:
                    for tidx in t_indices:
                        if not (0 <= int(tidx) < len(texts)):
                            continue
                        t_item = texts[int(tidx)]
                        sub_boxes = []
                        if isinstance(t_item.get("lines"), list) and t_item["lines"]:
                            for ln in t_item["lines"]:
                                lb = ln.get("bbox")
                                if lb and len(lb) >= 4:
                                    sub_boxes.append(lb)
                        elif t_item.get("bbox") and len(t_item["bbox"]) >= 4:
                            sub_boxes.append(t_item["bbox"])
                        for sb in sub_boxes:
                            lx1, ly1, lx2, ly2 = _clip_bbox_xyxy(
                                int(sb[0]) - 2, int(sb[1]) - 2, int(sb[0] + sb[2]) + 2, int(sb[1] + sb[3]) + 2, w, h
                            )
                            om[ly1:ly2, lx1:lx2] |= txt_bin[ly1:ly2, lx1:lx2]
                            filled_from_lines = True
                if not filled_from_lines:
                    ab = res.get("anchor_bbox") or res.get("body_bbox") or res.get("bbox")
                    if ab and len(ab) >= 4:
                        if res.get("anchor_bbox") is not None:
                            ax1, ay1, ax2, ay2 = _clip_bbox_xyxy(ab[0] - 2, ab[1] - 2, ab[2] + 2, ab[3] + 2, w, h)
                        else:
                            ax1, ay1, ax2, ay2 = _clip_bbox_xyxy(ab[0], ab[1], ab[0] + ab[2], ab[1] + ab[3], w, h)
                        om[ay1:ay2, ax1:ax2] = txt_bin[ay1:ay2, ax1:ax2]
            owned_txt_masks.append(om)

        def _dir_boundary_score(mask_u8: np.ndarray, ov_edge: np.ndarray) -> float:
            if int(ov_edge.sum()) == 0:
                return 0.0
            mf = mask_u8.astype(np.float32)
            nx = cv2.Sobel(mf, cv2.CV_32F, 1, 0, ksize=3)
            ny = cv2.Sobel(mf, cv2.CV_32F, 0, 1, ksize=3)
            n_mag = np.hypot(nx, ny) + 1e-6
            dir_g = np.abs(gx_map * (nx / n_mag) + gy_map * (ny / n_mag))
            strong = (r_rim > 6.0) | (dir_g > 28.0)
            return float(np.mean(strong[ov_edge].astype(np.float32)))

        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                ai = results[i]["alpha_f"]
                aj = results[j]["alpha_f"]
                ov = (ai >= 0.2) & (aj >= 0.2)
                if int(ov.sum()) < 25:
                    continue
                ov_ys, ov_xs = np.where(ov)
                if (int(ov_ys.max()) - int(ov_ys.min()) + 1) < 4 or (int(ov_xs.max()) - int(ov_xs.min()) + 1) < 4:
                    continue

                # 1순위: Text-Ownership Dominance Law
                # 다중행 OCR 사각 anchor가 이웃 카드 텍스트를 간접 포괄하는 오탐을 막기 위해
                # 배타적 소유 텍스트(excl_i / excl_j)를 우선 판정하고, 동일 시 전체 소유 텍스트 비교
                excl_i = int((ov & owned_txt_masks[i] & (~owned_txt_masks[j])).sum())
                excl_j = int((ov & owned_txt_masks[j] & (~owned_txt_masks[i])).sum())
                txt_i_in_ov = int((ov & owned_txt_masks[i]).sum())
                txt_j_in_ov = int((ov & owned_txt_masks[j]).sum())
                if excl_j > 0 and excl_i == 0:
                    front_idx, back_idx = j, i
                elif excl_i > 0 and excl_j == 0:
                    front_idx, back_idx = i, j
                elif txt_j_in_ov > 0 and txt_i_in_ov == 0:
                    front_idx, back_idx = j, i
                elif txt_i_in_ov > 0 and txt_j_in_ov == 0:
                    front_idx, back_idx = i, j
                else:
                    # 2순위: ~dilate(solid_text_mask, 7x7) 비텍스트 경계 방향성 엣지 차이 >= 0.18 (유효 px >= 20)
                    mi = (ai >= 0.5).astype(np.uint8)
                    mj = (aj >= 0.5).astype(np.uint8)
                    edge_i = (cv2.dilate(mi, k3) - cv2.erode(mi, k3)) > 0
                    edge_j = (cv2.dilate(mj, k3) - cv2.erode(mj, k3)) > 0
                    ov_ei = edge_i & (mj > 0) & non_txt_halo
                    ov_ej = edge_j & (mi > 0) & non_txt_halo
                    decided = False
                    if int(ov_ei.sum()) >= 20 and int(ov_ej.sum()) >= 20:
                        sc_i = _dir_boundary_score(mi, ov_ei)
                        sc_j = _dir_boundary_score(mj, ov_ej)
                        if abs(sc_i - sc_j) >= 0.18:
                            front_idx, back_idx = (i, j) if sc_i > sc_j else (j, i)
                            decided = True
                    if not decided:
                        # 3순위: body_bbox[1](본체 y1)이 큰 하단 카드를 front로 판정 (S < A < B)
                        y1_i = int((results[i].get("body_bbox") or results[i]["bbox"])[1])
                        y1_j = int((results[j].get("body_bbox") or results[j]["bbox"])[1])
                        front_idx, back_idx = (i, j) if y1_i >= y1_j else (j, i)

                front_res = results[front_idx]
                back_res = results[back_idx]

                # front 카드에 가림 관계 기록
                occ_list = front_res.setdefault("occludes_bubble_ids", [])
                back_nid = str(back_res.get("node_id", ""))
                if back_nid and back_nid not in occ_list:
                    occ_list.append(back_nid)

                # back 카드 알파/마스크는 100% 원형 보존! source_rgb 겹침 구간만 비파괴 Amodal 복원
                alpha_front = front_res["alpha_f"]
                alpha_back = back_res["alpha_f"]
                front_dil = cv2.dilate((alpha_front >= 0.15).astype(np.uint8), k7) > 0
                ov_rgb = (alpha_back > 0.02) & front_dil
                if int(ov_rgb.sum()) < 4:
                    continue

                restored_rgb = _restore_amodal_speech_bubble_rgb(
                    back_res["source_rgb"],
                    alpha_back,
                    ov_rgb,
                    back_res.get("body_bbox") or back_res["bbox"],
                    back_res.get("inner_bbox"),
                    float(back_res.get("corner_radius", 10.0)),
                    solid_text_mask,
                )
                back_res["source_rgb"] = restored_rgb
                back_res["amodal_restored"] = True

                ov_mask_u8 = ov_rgb.astype(np.uint8) * 255
                prev_clean = back_res.get("amodal_clean_mask")
                if prev_clean is not None and prev_clean.shape == ov_mask_u8.shape:
                    back_res["amodal_clean_mask"] = np.maximum(prev_clean, ov_mask_u8)
                else:
                    back_res["amodal_clean_mask"] = ov_mask_u8

    return [r for r in results if int((r["mask"] > 127).sum()) >= 250]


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
    max_y2: int | None = None,
    material: str | None = None,
) -> tuple[int, int, int, int, float]:
    """단일 3D 입체 사각 타일의 상단 평면 + 하단 입체 베벨 두께까지 포함한 4변을 정밀 스냅한다."""
    h, w = img_rgb.shape[:2]
    is_framed_banner = str(material or "").strip().lower() == "framed_banner"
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
    if max_y2 is not None and max_y2 > by_s + 2:
        by_e = min(by_e, int(max_y2))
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
            # [v7.1] 기포함 베벨 스킵 가드 + 탐색 폭 +12px 축소 + min(bev_cands) + 크러스트 거부 게이트
            first_b = b_peaks[0]
            if is_framed_banner:
                # framed_banner는 1차 내부 종이 경계(first_b)를 먼저 잡은 뒤 4변 원목 액자를 균일 확장한다
                b_idx = first_b
            else:
                in_e_y1 = max(y1 + 2, by_s + first_b - 10)
                in_e_y2 = max(in_e_y1 + 1, by_s + first_b - 2)
                l_in_edge = float(np.median(maps["lab"][in_e_y1:in_e_y2, mx1:mx2, 0]))
                bevel_cands = [p for p in b_peaks if first_b < p <= first_b + 12]
                if (l_in_edge > float(tile_lab[0]) - 20.0) and bevel_cands:
                    cand_p = min(bevel_cands)
                    bev_px = maps["lab"][by_s + first_b : by_s + cand_p + 1, mx1:mx2].reshape(-1, 3)
                    bev_lab = np.median(bev_px, axis=0)
                    l_bevel = float(bev_lab[0])
                    std_l_bevel = float(np.std(bev_px[:, 0]))
                    chroma_diff = math.hypot(
                        float(bev_lab[1] - tile_lab[1]),
                        float(bev_lab[2] - tile_lab[2]),
                    )
                    if (
                        l_bevel >= max(42.0, 0.45 * float(tile_lab[0]))
                        and std_l_bevel <= 28.0
                        and chroma_diff <= 22.0
                    ):
                        b_idx = cand_p
                    else:
                        b_idx = first_b
                else:
                    b_idx = first_b
        y2 = by_s + b_idx + 1
    else:
        y2 = max(ref_y2, ty2 + 12)

    if max_y2 is not None and max_y2 > y1 + 12:
        y2 = min(y2, int(max_y2))

    if y2 - y1 < 20:
        y1, y2 = ref_y1, ref_y2
        if max_y2 is not None and max_y2 > y1 + 12:
            y2 = min(y2, int(max_y2))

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

    # [v7.2] material == "framed_banner": 1차 내부 종이 경계 (ix1, iy1, ix2, iy2) 바깥 d ∈ [5, 18]px에서
    # 3변 이상 균일 두께의 짙은 원목 액자 프레임(std_L <= 24, 배경과 ΔE >= 10)을 탐색해 4변 모두 최외곽 스냅
    if is_framed_banner:
        ix1, iy1, ix2, iy2 = _clip_bbox_xyxy(x1, y1, x2, y2, w, h)
        f_mx1 = min(ix2 - 4, ix1 + max(10, int(round((ix2 - ix1) * 0.08))))
        f_mx2 = max(f_mx1 + 4, ix2 - max(10, int(round((ix2 - ix1) * 0.08))))
        f_my1 = min(iy2 - 4, iy1 + max(6, int(round((iy2 - iy1) * 0.14))))
        f_my2 = max(f_my1 + 4, iy2 - max(6, int(round((iy2 - iy1) * 0.14))))
        lab_map = maps["lab"]

        def _scan_frame_side(side: str) -> list[tuple[int, float, float, float]]:
            cands: list[tuple[int, float, float, float]] = []
            for d in range(5, 23):
                if side == "top":
                    pos = iy1 - d
                    if pos < 6:
                        continue
                    f_slice = lab_map[pos + 1 : max(pos + 2, iy1 - 1), f_mx1:f_mx2]
                    bg_slice = lab_map[max(0, pos - 5) : max(1, pos - 1), f_mx1:f_mx2]
                    e_row = eh[pos, f_mx1:f_mx2]
                elif side == "bot":
                    pos = iy2 - 1 + d
                    if pos >= h - 6 or (max_y2 is not None and pos >= int(max_y2)):
                        continue
                    f_slice = lab_map[min(pos - 1, iy2 + 1) : pos, f_mx1:f_mx2]
                    bg_slice = lab_map[min(h - 1, pos + 2) : min(h, pos + 6), f_mx1:f_mx2]
                    e_row = eh[pos, f_mx1:f_mx2]
                elif side == "left":
                    pos = ix1 - d
                    if pos < max(6, min_x1):
                        continue
                    f_slice = lab_map[f_my1:f_my2, pos + 1 : max(pos + 2, ix1 - 1)]
                    bg_slice = lab_map[f_my1:f_my2, max(0, pos - 5) : max(1, pos - 1)]
                    e_row = ev[f_my1:f_my2, pos]
                else:
                    pos = ix2 - 1 + d
                    if pos >= min(w - 6, max_x2):
                        continue
                    f_slice = lab_map[f_my1:f_my2, min(pos - 1, ix2 + 1) : pos]
                    bg_slice = lab_map[f_my1:f_my2, min(w - 1, pos + 2) : min(w, pos + 6)]
                    e_row = ev[f_my1:f_my2, pos]

                if f_slice.size < 18 or bg_slice.size < 12 or e_row.size == 0:
                    continue
                f_flat = f_slice.reshape(-1, 3)
                bg_flat = bg_slice.reshape(-1, 3)
                std_l = float(np.std(f_flat[:, 0]))
                if std_l > 24.0:
                    continue
                med_f = np.median(f_flat, axis=0)
                med_bg = np.median(bg_flat, axis=0)
                de_bg = float(np.linalg.norm(med_f - med_bg))
                if de_bg < 10.0:
                    continue
                de_paper = float(np.linalg.norm(med_f - tile_lab))
                if de_paper < 12.0:
                    continue
                e_val = float(0.55 * np.median(e_row) + 0.45 * np.percentile(e_row, 70))
                if e_val < 22.0:
                    continue
                cands.append((d, e_val, std_l, de_bg))
            return cands

        frame_cands = {s: _scan_frame_side(s) for s in ("top", "bot", "left", "right")}
        valid_f_sides = [s for s, cl in frame_cands.items() if cl]
        if len(valid_f_sides) >= 3:
            best_f_combo: dict[str, tuple[int, float, float, float]] | None = None
            best_f_key: tuple[int, float, float] = (-1, -1e9, -1e9)
            for d0 in range(5, 23):
                d1 = min(22, d0 + 6)
                matched_f: dict[str, tuple[int, float, float, float]] = {}
                for s in valid_f_sides:
                    in_w = [c for c in frame_cands[s] if d0 <= c[0] <= d1]
                    if in_w:
                        matched_f[s] = max(in_w, key=lambda c: c[1])
                if len(matched_f) < 3:
                    continue
                ds_f = [v[0] for v in matched_f.values()]
                sp_f = max(ds_f) - min(ds_f)
                if sp_f > 6:
                    continue
                tot_e = sum(v[1] for v in matched_f.values())
                key_f = (len(matched_f), -float(sp_f), tot_e)
                if key_f > best_f_key:
                    best_f_key = key_f
                    best_f_combo = matched_f

            if best_f_combo is not None:
                d_med_f = int(round(float(np.median([v[0] for v in best_f_combo.values()]))))
                d_f_final: dict[str, int] = {}
                for s in ("top", "bot", "left", "right"):
                    if s in best_f_combo:
                        d_f_final[s] = best_f_combo[s][0]
                    else:
                        near_c = [c for c in frame_cands[s] if abs(c[0] - d_med_f) <= 3]
                        d_f_final[s] = max(near_c, key=lambda c: c[1])[0] if near_c else d_med_f
                # 상단 디오라마 판 침범 차단: top은 d_med_f ± 2 범위 안쪽의 균일 원목 경계만 허용
                if d_f_final["top"] > d_med_f + 2:
                    d_f_final["top"] = d_med_f
                x1 = max(2, ix1 - d_f_final["left"])
                y1 = max(2, iy1 - d_f_final["top"])
                x2 = min(w - 2, ix2 + d_f_final["right"])
                y2 = min(h - 2, iy2 + d_f_final["bot"])
                if max_y2 is not None and max_y2 > y1 + 12:
                    y2 = min(y2, int(max_y2))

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

    # [v7.1] 격자 열 정렬 수평 게이트: 중심/좌변 오프셋 초과 시 동일 열에서 제외
    def _rec_same_col_ok(ra: dict[str, Any], rb: dict[str, Any]) -> bool:
        wa = max(1.0, float(ra["x2"] - ra["x1"]))
        wb = max(1.0, float(rb["x2"] - rb["x1"]))
        cxa = 0.5 * (ra["x1"] + ra["x2"])
        cxb = 0.5 * (rb["x1"] + rb["x2"])
        min_w = min(wa, wb)
        return (
            abs(cxa - cxb) <= max(32.0, 0.25 * min_w)
            and abs(float(ra["x1"] - rb["x1"])) <= max(40.0, 0.30 * min_w)
        )

    # 1) grid_group + grid_col 기반 열(column) 그룹핑 (없으면 x 중심 및 폭 유사도로 자동 열 그룹핑)
    raw_sg_groups: dict[str, list[dict[str, Any]]] = {}
    ungrouped: list[dict[str, Any]] = []
    for rec in tile_records:
        attrs = rec["node"].get("attrs") or {}
        gg = attrs.get("grid_group")
        gcol = attrs.get("grid_col")
        if gg is not None and gcol is not None:
            raw_sg_groups.setdefault(f"sg_{gg}_col_{gcol}", []).append(rec)
        else:
            ungrouped.append(rec)

    groups: dict[str, list[dict[str, Any]]] = {}
    # sg_* 그룹도 수평 게이트를 만족하는 서브클러스터끼리만 유지
    for gkey, members in raw_sg_groups.items():
        used_m = [False] * len(members)
        sub_i = 0
        for i, ri in enumerate(members):
            if used_m[i]:
                continue
            used_m[i] = True
            sub_grp = [ri]
            for j in range(i + 1, len(members)):
                if used_m[j]:
                    continue
                if all(_rec_same_col_ok(m, members[j]) for m in sub_grp):
                    used_m[j] = True
                    sub_grp.append(members[j])
            if len(sub_grp) >= 2:
                groups[f"{gkey}_{sub_i}"] = sub_grp
                sub_i += 1

    if ungrouped:
        used = [False] * len(ungrouped)
        g_idx = 0
        for i, rec_i in enumerate(ungrouped):
            if used[i]:
                continue
            used[i] = True
            grp = [rec_i]
            bw_i = rec_i["x2"] - rec_i["x1"]
            for j in range(i + 1, len(ungrouped)):
                if used[j]:
                    continue
                rec_j = ungrouped[j]
                bw_j = rec_j["x2"] - rec_j["x1"]
                if _rec_same_col_ok(rec_i, rec_j) and (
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
    photo_lock: np.ndarray | None = None,
    quad_info: dict[str, Any] | None = None,
) -> tuple[np.ndarray, bool]:
    """3D 타일 내부의 가림 픽셀(`M_occ`)을 검출하고 Context-Isolated ROI에서 LaMa Amodal 복원한다.

    `photo_lock`(폴라로이드/나무 액자 내부 사진) 및 대칭 내접 디자인(금색 헤더·빨간 박스)은
    Amodal 덮어쓰기에서 100% 보호(스킵)한다.
    """
    h, w = img_rgb.shape[:2]
    pad = 24
    rx1, ry1, rx2, ry2 = _clip_bbox_xyxy(x1 - pad, y1 - pad, x2 + pad, y2 + pad, w, h)
    roi_rgb = img_rgb[ry1:ry2, rx1:rx2].copy()
    roi_lab = maps["lab"][ry1:ry2, rx1:rx2]
    roi_tile = alpha_tile[ry1:ry2, rx1:rx2] >= 0.5
    roi_txt = (
        cv2.dilate((solid_text_mask[ry1:ry2, rx1:rx2] > 127).astype(np.uint8) * 255, np.ones((11, 11), np.uint8)) > 127
        if solid_text_mask is not None
        else np.zeros(roi_tile.shape, dtype=bool)
    )
    roi_photo_lock = (
        (photo_lock[ry1:ry2, rx1:rx2] > 127)
        if (photo_lock is not None and photo_lock.shape[:2] == (h, w))
        else np.zeros(roi_tile.shape, dtype=bool)
    )

    rh, rw = roi_tile.shape[:2]
    tile_h = max(1, y2 - y1)
    tile_w = max(1, x2 - x1)
    bevel_split_y = max(0, min(rh, (y2 - ry1) - max(8, int(round(tile_h * 0.22)))))

    # 기울어진 원근 사변형(quad_info)인 경우 v_norm >= 0.78 기반 베벨 마스크 산출
    bevel_mask = np.zeros((rh, rw), dtype=bool)
    bevel_mask[bevel_split_y:, :] = True
    if isinstance(quad_info, dict) and quad_info.get("homography_H") is not None and quad_info.get("canonical_wh") is not None:
        try:
            h_mat = np.asarray(quad_info["homography_H"], dtype=np.float64)
            hc_q = max(1.0, float(quad_info["canonical_wh"][1]))
            yy_q, xx_q = np.mgrid[ry1:ry2, rx1:rx2].astype(np.float64)
            den_q = h_mat[2, 0] * xx_q + h_mat[2, 1] * yy_q + h_mat[2, 2]
            den_q = np.where(np.abs(den_q) < 1e-8, 1e-8, den_q)
            v_norm_q = ((h_mat[1, 0] * xx_q + h_mat[1, 1] * yy_q + h_mat[1, 2]) / den_q) / hc_q
            bevel_mask = v_norm_q >= 0.78
        except Exception:
            pass

    # 1) 타일 상단면의 순수 재질 대표 Lab 분포 (중앙부, 텍스트 및 photo_lock 제외)
    pure_top = roi_tile & (~bevel_mask) & (~roi_txt) & (~roi_photo_lock)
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
    pure_bevel = roi_tile & bevel_mask & (~roi_txt) & (~roi_photo_lock)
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

    # [v7.1] Explicit Occluder Gate: 명시적 Scene Graph OCCLUDES 또는 격자 외삽이 없으면 정상 타일 보호
    if (not has_sg_occluder) and (not grid_extrapolated):
        return img_rgb, False

    # 3) 이질적 가림 픽셀(M_occ) 검출 (photo_lock 영역 100% 제외)
    de_top = np.linalg.norm(roi_lab - top_med[None, None, :], axis=2)
    de_bev = np.linalg.norm(roi_lab - bev_med[None, None, :], axis=2)
    de_min = np.where(bevel_mask, np.minimum(de_top, de_bev), de_top)

    # 임계값: Scene Graph OCCLUDES 힌트나 격자 외삽이 있으면 약간 민감하게, 아니면 엄격하게
    thr_de = max(20.0 if (has_sg_occluder or grid_extrapolated) else 25.0, top_de_med + 4.2 * top_de_mad)
    # 또한 밝기가 타일보다 현저히 높거나(흰색 줄/기둥) 현저히 낮은(어두운 자동차/그림자 기둥) 이상치
    dl_abs = np.abs(roi_lab[:, :, 0] - top_med[0])
    raw_occ = roi_tile & (~roi_txt) & (~roi_photo_lock) & ((de_min > thr_de) | ((dl_abs > 38.0) & (de_min > 18.0)))

    # Scene Graph OCCLUDES 힌트와 겹치면 임계 완화
    if has_sg_occluder and occ_hint_mask.any():
        raw_occ |= roi_tile & (~roi_txt) & (~roi_photo_lock) & occ_hint_mask & (de_min > max(15.0, thr_de * 0.72))

    # 형태학적 정리 후, 반드시 타일 외곽 경계(테두리 7px 이내)에 접촉한 연결 성분만 채택!
    # (내부 고유의 나뭇결/콘크리트 얼룩 오탐 0% 보장)
    tile_eroded = cv2.erode(roi_tile.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    tile_border_band = roi_tile & (~tile_eroded)
    # [v7.1] 타일 바깥 3~10px 인접 링 (외부 연속성 검증용)
    tile_dil_3 = cv2.dilate(roi_tile.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    tile_dil_10 = cv2.dilate(roi_tile.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
    tile_out_band = tile_dil_10 & (~tile_dil_3)

    raw_u8 = cv2.morphologyEx(raw_occ.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    raw_u8 = cv2.morphologyEx(raw_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(raw_u8, connectivity=8)
    m_occ = np.zeros((rh, rw), dtype=bool)
    tile_area = max(1, int(roi_tile.sum()))
    roi_hsv_s = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)[:, :, 1].astype(np.float32)

    tile_ys, tile_xs = np.where(roi_tile)
    tx_min_r, tx_max_r = int(tile_xs.min()), int(tile_xs.max())
    ty_min_r, ty_max_r = int(tile_ys.min()), int(tile_ys.max())
    t_cx_r = 0.5 * (tx_min_r + tx_max_r)
    t_w_r = max(1.0, float(tx_max_r - tx_min_r + 1))

    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 45 or area > int(tile_area * 0.42):
            continue
        comp = labels == lbl
        # photo_lock과 실질적으로 겹치면 즉시 스킵
        if roi_photo_lock.any() and int((comp & roi_photo_lock).sum()) > 0:
            continue
        # 외곽 경계 접촉 필수
        if int((comp & tile_border_band).sum()) < 8:
            continue

        # [v7.1] 외부 연속성 검증: occ_hint_mask 30% 이상 겹침 OR 타일 바깥 3~10px 인접 픽셀과 ΔE < 22.0
        hint_ov = float((comp & occ_hint_mask).sum()) / float(max(1, area)) if occ_hint_mask.any() else 0.0
        ext_continuous = hint_ov >= 0.30
        if not ext_continuous:
            comp_adj = cv2.dilate(
                comp.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)),
            ) > 0
            adj_out = tile_out_band & comp_adj
            if int(adj_out.sum()) >= 8:
                comp_med_lab = np.median(roi_lab[comp], axis=0)
                out_med_lab = np.median(roi_lab[adj_out], axis=0)
                if float(np.linalg.norm(comp_med_lab - out_med_lab)) < 22.0:
                    ext_continuous = True
        if not ext_continuous:
            continue

        # [v7.0] 대칭 내접 디자인(금색 헤더·빨간 박스·고채도 배너) Amodal 덮어쓰기 스킵!
        cx_l = int(stats[lbl, cv2.CC_STAT_LEFT])
        cy_l = int(stats[lbl, cv2.CC_STAT_TOP])
        cw_l = max(1, int(stats[lbl, cv2.CC_STAT_WIDTH]))
        ch_l = max(1, int(stats[lbl, cv2.CC_STAT_HEIGHT]))
        rect_ext = float(area) / float(cw_l * ch_l)
        comp_cx = cx_l + 0.5 * cw_l
        left_gap = max(0.0, float(cx_l - tx_min_r))
        right_gap = max(0.0, float(tx_max_r - (cx_l + cw_l - 1)))
        is_horiz_sym = abs(left_gap - right_gap) <= max(10.0, 0.12 * t_w_r)
        is_full_band = (cw_l >= 0.70 * t_w_r) and is_horiz_sym and (rect_ext >= 0.68)
        is_centered_inscribed_box = (
            abs(comp_cx - t_cx_r) <= 0.12 * t_w_r
            and rect_ext >= 0.72
            and float(np.median(roi_hsv_s[comp])) >= 65.0
        )
        if is_full_band or is_centered_inscribed_box:
            logger.debug(
                "대칭 내접 디자인(헤더/박스) Amodal 스킵: node=%s, area=%d, rect_ext=%.2f",
                node_id,
                area,
                rect_ext,
            )
            continue

        m_occ |= comp

    if int(m_occ.sum()) < 45:
        return img_rgb, False

    # 4) Context-Isolated ROI 생성:
    #    타일 바깥(~roi_tile)을 타일 내부의 가려지지 않은 순수 최근접 픽셀 색으로 프리패딩!
    m_occ_dil = (
        (cv2.dilate(m_occ.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 127)
        & roi_tile
        & (~roi_photo_lock)
    )
    if int(m_occ_dil.sum()) < 25:
        return img_rgb, False
    valid_tile_src = roi_tile & (~m_occ_dil) & (~roi_txt) & (~roi_photo_lock)
    if int(valid_tile_src.sum()) < 50:
        valid_tile_src = roi_tile & (~m_occ_dil) & (~roi_photo_lock)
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

    # 유효 노드 및 seed bbox 사전 수집
    # (ellipse_circle / freeform_3d 제외, axis_rect & abs(angle) < 2.0 은 수평 무회귀, 그 외는 서브픽셀 사변형)
    valid_entries: list[tuple[dict[str, Any], tuple[int, int, int, int], float]] = []
    tilted_entries: list[tuple[dict[str, Any], tuple[int, int, int, int], float, str, np.ndarray | None]] = []
    for node in tile_nodes:
        nb = node.get("bbox")
        if not nb or len(nb) < 4:
            continue
        seed_bbox = _clip_bbox_xyxy(nb[0], nb[1], nb[0] + nb[2], nb[1] + nb[3], w, h)
        anchor_bbox = _get_node_text_anchor_bbox(node, solid_text_mask, texts, w, h)
        ang = _resolve_node_rotation_deg(node, scene_graph, texts)
        geom_type, quad_init, eff_ang = _resolve_node_geometry(
            img_rgb,
            maps,
            node,
            seed_bbox,
            anchor_bbox,
            ang,
            solid_text_mask=solid_text_mask,
            fastsam_raw=fastsam_raw,
        )
        if geom_type == "ellipse_circle":
            continue
        if geom_type == "freeform_3d":
            # [v6.8] 회전된 폴라로이드·사진 카드(텍스트 캡션 주변이 균일한 밝은 여백)는 rotated_rect_or_quad로 구제
            rescued_tilted = False
            if abs(ang) >= 2.0:
                ax1, ay1, ax2, ay2 = anchor_bbox
                px1, py1 = max(0, ax1 - 10), max(0, ay1 - 10)
                px2, py2 = min(w, ax2 + 10), min(h, ay2 + 10)
                if px2 > px1 + 10 and py2 > py1 + 8:
                    sub_l_a = maps["lab"][py1:py2, px1:px2, 0]
                    sub_nt_a = (
                        solid_text_mask[py1:py2, px1:px2] <= 127
                        if solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w)
                        else np.ones(sub_l_a.shape, dtype=bool)
                    )
                    vals_a = sub_l_a[sub_nt_a]
                    if vals_a.size >= 40 and float(np.std(vals_a)) <= 26.0 and float(np.median(vals_a)) >= 140.0:
                        geom_type = "rotated_rect_or_quad"
                        quad_init = None
                        eff_ang = ang
                        rescued_tilted = True
            if not rescued_tilted:
                continue
        # [v7.1] quad_init 4변이 모두 축 편차 < 2.0°이고 abs(ang) < 2.0이면 axis_rect로 정규화
        if quad_init is not None and abs(ang) < 2.0:
            q_chk = np.asarray(quad_init, dtype=np.float32).reshape(4, 2)
            if all(
                _axis_deviation_deg(
                    float(q_chk[(k + 1) % 4, 0] - q_chk[k, 0]),
                    float(q_chk[(k + 1) % 4, 1] - q_chk[k, 1]),
                )
                < 2.0
                for k in range(4)
            ):
                geom_type = "axis_rect"
        if geom_type in ("diamond", "rotated_rect_or_quad") or abs(ang) >= 2.0:
            tilted_entries.append((node, seed_bbox, eff_ang, geom_type, quad_init))
        else:
            valid_entries.append((node, seed_bbox, ang))

    results: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # (A) 마름모 / 회전 사각형 / 원근 사변형 3D 타일 파이프라인
    # ------------------------------------------------------------------
    for node, seed_bbox, ang, geom_type, quad_init in tilted_entries:
        anchor_bbox = _get_node_text_anchor_bbox(node, solid_text_mask, texts, w, h)
        if quad_init is not None:
            quad, quad_info = _snap_quad_edges_subpixel(
                img_rgb,
                maps,
                quad_init,
                kind="ui_tile_3d",
                solid_text_mask=solid_text_mask,
                geom_type=geom_type,
            )
        else:
            q_seed, _ = _snap_tilted_quad_4sides(
                img_rgb,
                maps,
                seed_bbox,
                anchor_bbox,
                ang,
                kind="ui_tile_3d",
                solid_text_mask=solid_text_mask,
                fastsam_raw=fastsam_raw,
            )
            quad, quad_info = _snap_quad_edges_subpixel(
                img_rgb,
                maps,
                q_seed,
                kind="ui_tile_3d",
                solid_text_mask=solid_text_mask,
                geom_type=geom_type,
            )
        radius = float(quad_info["corner_radius"])
        h_mat = np.asarray(quad_info["homography_H"], dtype=np.float64)
        c_wh = tuple(quad_info["canonical_wh"])
        alpha_f, sdf_img = _draw_quad_rounded_rect_alpha(h, w, quad, h_mat, c_wh, radius, return_sdf=True)
        alpha_f = _trim_exterior_mat_fringe(img_rgb, maps, alpha_f, solid_text_mask, sdf_img=sdf_img)
        mask_u8 = (alpha_f >= 0.5).astype(np.uint8) * 255
        ys_t, xs_t = np.where(mask_u8 > 127)
        if len(xs_t) < 300:
            continue
        bx1, by1, bx2, by2 = int(xs_t.min()), int(ys_t.min()), int(xs_t.max()) + 1, int(ys_t.max()) + 1

        clean_quad_info = {
            "quad_4pt": quad_info["quad_4pt"],
            "homography_H": quad_info["homography_H"],
            "canonical_wh": quad_info["canonical_wh"],
        }
        photo_lock = _detect_inner_photo_or_frame_lock(
            img_rgb, maps, mask_u8 > 127, quad_info=clean_quad_info, solid_text_mask=solid_text_mask
        )
        tile_rgb, did_amodal = _detect_tile_occlusion_and_amodal_restore(
            img_rgb,
            maps,
            bx1,
            by1,
            bx2,
            by2,
            alpha_f,
            solid_text_mask,
            node,
            scene_graph,
            grid_extrapolated=False,
            photo_lock=photo_lock,
            quad_info=clean_quad_info,
        )
        sub_l = float(np.median(maps["lab"][mask_u8 > 127, 0]))
        has_white = bool(sub_l >= 195.0)
        has_text = bool((node.get("attrs") or {}).get("text_indices")) or (
            solid_text_mask is not None
            and solid_text_mask.shape[:2] == (h, w)
            and int(((mask_u8 > 127) & (solid_text_mask > 127)).sum()) >= 15
        )
        item_t: dict[str, Any] = {
            "mask": mask_u8,
            "source_rgb": tile_rgb,
            "alpha_f": alpha_f,
            "bbox": [bx1, by1, bx2 - bx1, by2 - by1],
            "corner_radius": float(radius),
            "geom_type": geom_type,
            "quad_info": clean_quad_info,
            "rotation_deg": float(ang),
            "amodal_restored": did_amodal,
            "label": "ui_tile_3d",
            "layer_level": 2,
            "layer_tier": "ui_tile_3d",
            "material_type": "textured_3d",
            "needs_text_inpaint": bool(has_text),
            "has_intentional_white": has_white,
            "node_id": str(node.get("id", "ui_tile_3d")),
        }
        if photo_lock is not None:
            item_t["photo_lock"] = photo_lock
        results.append(item_t)

    # ------------------------------------------------------------------
    # (B) 수평 무회귀 게이트 (abs(angle_deg) < 2.0): 기존 수평 일괄 추출 100% 그대로
    # ------------------------------------------------------------------
    if not valid_entries:
        return results

    # Scene Graph에서 ALIGNED_GRID로 정합된 노드 ID 수집
    aligned_grid_ids: set[str] = set()
    for edge in scene_graph.get("edges", []) if isinstance(scene_graph, dict) else []:
        if edge.get("type") == "ALIGNED_GRID":
            if edge.get("src"):
                aligned_grid_ids.add(str(edge["src"]))
            if edge.get("dst"):
                aligned_grid_ids.add(str(edge["dst"]))

    def _compute_col_below_max_y2(
        cur_box: tuple[int, int, int, int],
        other_boxes: list[tuple[int, int, int, int]],
        gap: int = 3,
    ) -> int:
        """동일 열(x 겹침 >= 35%) 아래 행 타일의 `next_y1 - gap`을 `y2` 절대 상한으로 반환한다."""
        cx1, cy1, cx2, cy2 = cur_box
        cur_cy = 0.5 * (cy1 + cy2)
        cur_w = max(1, cx2 - cx1)
        lim_y2 = h - 4
        for ox1, oy1, ox2, oy2 in other_boxes:
            if oy1 <= cur_cy:
                continue
            ov_x = max(0, min(cx2, ox2) - max(cx1, ox1))
            if (ov_x / float(max(1, min(cur_w, ox2 - ox1)))) >= 0.35:
                lim_y2 = min(lim_y2, oy1 - gap)
        return lim_y2

    all_seed_bboxes = [sb for _, sb, _ in valid_entries]
    records: list[dict[str, Any]] = []

    for idx, (node, seed_bbox, ang) in enumerate(valid_entries):
        node_id = str(node.get("id", ""))
        other_seeds = [sb for j, sb in enumerate(all_seed_bboxes) if j != idx]
        # 스냅 전: 동일 행(y 겹침 >= 40%) 좌/우 인접 타일 Hard Clamp 경계 + 동일 열 아래 행 y2 상한 산출
        pre_x_bounds = _compute_row_neighbor_x_bounds(seed_bbox, other_seeds, w, gap=4)
        pre_max_y2 = _compute_col_below_max_y2(seed_bbox, other_seeds, gap=3)
        # ALIGNED_GRID 정합 노드(및 모든 3D 타일)는 seed 폭 대비 1.35배 초과 스냅 차단
        is_aligned = (node_id in aligned_grid_ids) or ((node.get("attrs") or {}).get("grid_group") is not None)
        max_w_ratio = 1.35 if is_aligned else 1.35

        anchor_bbox = _get_node_text_anchor_bbox(node, solid_text_mask, texts, w, h)
        tile_material = str((node.get("attrs") or {}).get("material") or "")
        x1, y1, x2, y2, radius = _snap_single_3d_tile_box(
            img_rgb,
            maps,
            seed_bbox,
            anchor_bbox,
            solid_text_mask,
            fastsam_raw,
            x_bounds=pre_x_bounds,
            max_width_ratio=max_w_ratio,
            max_y2=pre_max_y2,
            material=tile_material,
        )
        records.append(
            {
                "node": node,
                "seed_bbox": seed_bbox,
                "max_w_ratio": max_w_ratio,
                "rotation_deg": float(ang),
                "material": tile_material,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "radius": radius,
                "grid_extrapolated": False,
            }
        )

    def _apply_post_hard_clamp(recs: list[dict[str, Any]]) -> None:
        """스냅/격자 정합 후 동일 행 이웃 침범 차단, 1.35배 폭 상한, 동일 열 아래 행 next_y1-3 상한을 재적용한다."""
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
            max_y2_seed = _compute_col_below_max_y2((sx1, sy1, sx2, sy2), other_seed, gap=3)
            max_y2_cur = _compute_col_below_max_y2(cur_box, other_cur, gap=3)
            strict_max_y2 = min(max_y2_seed, max_y2_cur)
            ny2_c = min(rec["y2"], strict_max_y2) if strict_max_y2 > rec["y1"] + 12 else rec["y2"]

            if nx1_c != rec["x1"] or nx2_c != rec["x2"] or ny2_c != rec["y2"]:
                rec["x1"], rec["y1"], rec["x2"], rec["y2"] = _clip_bbox_xyxy(
                    nx1_c, rec["y1"], nx2_c, ny2_c, w, h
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

    for rec in records:
        x1, y1, x2, y2 = rec["x1"], rec["y1"], rec["x2"], rec["y2"]
        is_framed_banner = str(rec.get("material") or "").strip().lower() == "framed_banner"
        # [v5.2.5/v6.8] 밝은 명판(금색 바 등)이 어두운 배경/구분선까지 과확장된 경우 좌·우 어두운 여백 정밀 트리밍
        # (단, framed_banner 또는 4변 대칭 어두운 액자 테두리가 있는 카드는 의도된 프레임 보존을 위해 제외)
        if (not is_framed_banner) and (x2 - x1) >= 80 and (y2 - y1) >= 24:
            sub_l_map = maps["lab"][y1 + 4 : max(y1 + 5, y2 - 4), x1:x2, 0]
            sub_t_map = (
                solid_text_mask[y1 + 4 : max(y1 + 5, y2 - 4), x1:x2] < 127
                if solid_text_mask is not None
                else np.ones(sub_l_map.shape, dtype=bool)
            )
            col_l = np.median(sub_l_map, axis=0)
            core_l_vals = sub_l_map[sub_t_map] if int(sub_t_map.sum()) >= 30 else sub_l_map.ravel()
            p75_l = float(np.percentile(core_l_vals, 75)) if core_l_vals.size > 0 else 0.0
            # 4변 대칭 어두운 프레임(상·하·좌·우 외곽 10px 띠가 모두 내부보다 32 이상 어두움) 확인
            has_4side_dark_frame = False
            if p75_l >= 95.0 and (y2 - y1) >= 40:
                bw_f = min(10, max(4, (y2 - y1) // 6))
                t_l = float(np.median(maps["lab"][y1 : y1 + bw_f, x1 + bw_f : max(x1 + bw_f + 1, x2 - bw_f), 0]))
                b_l = float(np.median(maps["lab"][max(y1, y2 - bw_f) : y2, x1 + bw_f : max(x1 + bw_f + 1, x2 - bw_f), 0]))
                l_l = float(np.median(maps["lab"][y1 + bw_f : max(y1 + bw_f + 1, y2 - bw_f), x1 : x1 + bw_f, 0]))
                r_l = float(np.median(maps["lab"][y1 + bw_f : max(y1 + bw_f + 1, y2 - bw_f), max(x1, x2 - bw_f) : x2, 0]))
                if all(v < p75_l - 32.0 for v in (t_l, b_l, l_l, r_l)):
                    has_4side_dark_frame = True
            if p75_l >= 95.0 and not has_4side_dark_frame:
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

        # 내부 사진/액자 창 탐지(photo_lock)
        photo_lock = _detect_inner_photo_or_frame_lock(
            img_rgb, maps, mask_u8 > 127, quad_info=None, solid_text_mask=solid_text_mask
        )

        # 3차: 가림 픽셀 검출 및 Context-Isolated LaMa Amodal 복원 (photo_lock & 대칭 디자인 보호)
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
            photo_lock=photo_lock,
        )

        # 밝은 크림/흰색 타일 여부 체크
        sub_l = float(np.median(maps["lab"][y1:y2, x1:x2, 0]))
        has_white = bool(sub_l >= 195.0)

        item_h: dict[str, Any] = {
            "mask": mask_u8,
            "source_rgb": tile_rgb,
            "alpha_f": alpha_f,
            "bbox": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
            "corner_radius": float(radius),
            "rotation_deg": float(rec.get("rotation_deg", 0.0)),
            "amodal_restored": did_amodal,
            "label": "ui_tile_3d",
            "layer_level": 2,
            "layer_tier": "ui_tile_3d",
            "material_type": "textured_3d",
            "needs_text_inpaint": True,
            "has_intentional_white": has_white,
            "node_id": str(rec["node"].get("id", "ui_tile_3d")),
        }
        if photo_lock is not None:
            item_h["photo_lock"] = photo_lock
        results.append(item_h)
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
    scene_graph: dict[str, Any] | None = None,
    _allow_derotate: bool = True,
) -> dict[str, Any] | None:
    """상/하단 수평 직선 스냅 + 좌/우 끝단 Lab 색차 영역성장 + GrabCut + Canny 스냅으로 종이 리본을 추출한다.

    `abs(angle_deg) >= 2.0`이면 `-angle_deg` 역회전 공간에서 수평 추출 후 원복한다.
    """
    h, w = img_rgb.shape[:2]
    nb = node.get("bbox")
    if not nb or len(nb) < 4:
        return None
    angle_deg = _resolve_node_rotation_deg(node, scene_graph, texts)
    seed_bbox = _clip_bbox_xyxy(nb[0], nb[1], nb[0] + nb[2], nb[1] + nb[3], w, h)
    anchor_bbox = _get_node_text_anchor_bbox(node, solid_text_mask, texts, w, h)

    # 기울어진 종이 리본: -angle_deg 역회전 공간에서 추출 후 원복
    if _allow_derotate and abs(angle_deg) >= 2.0:
        cx_r = 0.5 * (seed_bbox[0] + seed_bbox[2])
        cy_r = 0.5 * (seed_bbox[1] + seed_bbox[3])
        m_rot = cv2.getRotationMatrix2D((cx_r, cy_r), float(angle_deg), 1.0)
        m_inv = cv2.getRotationMatrix2D((cx_r, cy_r), -float(angle_deg), 1.0)

        rot_rgb = cv2.warpAffine(img_rgb, m_rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rot_tmask = (
            cv2.warpAffine(solid_text_mask, m_rot, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
            if (solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w))
            else np.zeros((h, w), dtype=np.uint8)
        )

        def _rot_box(b: tuple[int, int, int, int]) -> list[int]:
            pts = np.array(
                [[b[0], b[1], 1.0], [b[2], b[1], 1.0], [b[2], b[3], 1.0], [b[0], b[3], 1.0]],
                dtype=np.float64,
            )
            rpts = pts @ m_rot.T
            rx1, ry1, rx2, ry2 = _clip_bbox_xyxy(
                float(rpts[:, 0].min()), float(rpts[:, 1].min()),
                float(rpts[:, 0].max()), float(rpts[:, 1].max()),
                w, h,
            )
            return [rx1, ry1, rx2 - rx1, ry2 - ry1]

        rot_node = dict(node)
        rot_node["bbox"] = _rot_box(seed_bbox)
        rot_attrs = dict(node.get("attrs") or {})
        rot_attrs["angle_deg"] = 0.0
        rot_attrs["rotation_deg"] = 0.0
        rot_attrs.pop("text_indices", None)
        rot_node["attrs"] = rot_attrs

        rot_maps = _compute_edge_and_rim_maps(rot_rgb, rot_tmask)
        rot_res = _extract_paper_ribbon(
            rot_rgb,
            rot_node,
            rot_tmask,
            rot_maps,
            texts=None,
            scene_graph=None,
            _allow_derotate=False,
        )
        if rot_res is not None:
            orig_alpha = cv2.warpAffine(
                rot_res["alpha_f"].astype(np.float32),
                m_inv,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderValue=0.0,
            )
            orig_alpha = np.clip(orig_alpha, 0.0, 1.0).astype(np.float32)
            orig_mask = (orig_alpha >= 0.5).astype(np.uint8) * 255
            ys_o, xs_o = np.where(orig_mask > 127)
            if len(xs_o) >= 400:
                return {
                    "mask": orig_mask,
                    "source_rgb": img_rgb,
                    "alpha_f": orig_alpha,
                    "bbox": [int(xs_o.min()), int(ys_o.min()), int(xs_o.max() - xs_o.min() + 1), int(ys_o.max() - ys_o.min() + 1)],
                    "rotation_deg": float(angle_deg),
                    "label": "ui_ribbon",
                    "layer_level": 3,
                    "layer_tier": "ui_ribbon",
                    "material_type": "paper_banner",
                    "needs_text_inpaint": True,
                    "has_intentional_white": True,
                    "node_id": str(node.get("id", "ui_ribbon")),
                }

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

    # [v7.2] 상단 스냅: np.argmax 폐기 -> 텍스트 위쪽에서 가장 가까운 강한 수평 에지 + 아래쪽 밝기 상승 극성 검증
    # (상단 디오라마 판 하단 등 밝기 급락 오탐 20px 뜯김 원천 차단!)
    top_prof = np.median(eh[ty_s:ty_e, mx1:mx2], axis=1)
    if len(top_prof) > 0:
        g_top = np.median(maps["gray"][max(0, ty_s - 2) : min(h, ty_e + 2), mx1:mx2], axis=1)
        if len(g_top) == len(top_prof) + 4:
            rise = np.maximum(0.0, g_top[4:] - g_top[:-4])
            drop = np.maximum(0.0, g_top[:-4] - g_top[4:])
            # 아래쪽(종이 윗면)으로 밝기가 상승하는 극성 우선, 반대로 급락하는 외부 판 하단 경계 억제
            pol_w = np.where(drop > rise + 18.0, 0.22, 1.0).astype(np.float32)
            top_score = (top_prof + rise * 1.4) * pol_w
        else:
            top_score = top_prof
        t_idx = _pick_nearest_strong_peak(top_score, from_end=True, rel_thr=0.45, min_abs=10.0)
        y1 = ty_s + (t_idx if t_idx is not None else int(np.argmax(top_score)))
    else:
        y1 = max(4, ny1)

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

    # 3) [v6.8] 좌우 조명 기울기 보정 1D L_trend(x) + 색도(Chroma) 기반 영역 성장
    #    (우측 스탠드 램프 등으로 좌->우 밝기 기울기가 큰 종이 리본의 좌/우 톱니 잘림 원천 해결!)
    xs_grid = np.arange(rw, dtype=np.float32)
    l_trend_row = np.full(rw, float(paper_lab[0]), dtype=np.float32)
    try:
        tr_y1 = min(ly2 - 1, ly1 + 3)
        tr_y2 = max(tr_y1 + 1, ly2 - 3)
        tr_lab = roi_lab[tr_y1:tr_y2, ltx1:ltx2]
        if solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w):
            tr_nt = solid_text_mask[ry1 + tr_y1 : ry1 + tr_y2, rx1 + ltx1 : rx1 + ltx2] <= 127
        else:
            tr_nt = np.ones(tr_lab.shape[:2], dtype=bool)
        if int(tr_nt.sum()) >= 40 and (ltx2 - ltx1) >= 40:
            yy_t, xx_t = np.where(tr_nt)
            ls_t = tr_lab[yy_t, xx_t, 0].astype(np.float32)
            xx_abs = (xx_t + ltx1).astype(np.float32)
            slope_l, intercept_l = np.polyfit(xx_abs, ls_t, 1)
            slope_l = float(np.clip(slope_l, -0.12, 0.12))
            x_mid_t = float(np.mean(xx_abs))
            l_mid_t = float(np.median(ls_t))
            l_trend_row = np.clip(l_mid_t + slope_l * (xs_grid - x_mid_t), 40.0, 250.0).astype(np.float32)
    except Exception:
        pass

    d_chroma = np.hypot(roi_lab[:, :, 1] - paper_lab[1], roi_lab[:, :, 2] - paper_lab[2])
    dl_local = l_trend_row[None, :] - roi_lab[:, :, 0]  # 양수면 국소 종이 밝기 추세보다 어두움
    de_illum = np.sqrt(dl_local ** 2 + d_chroma ** 2)

    # [v7.2] 시드/강제 편입을 텍스트 영역(ty1-2..ty2+2)으로만 제한해 비종이 원목 픽셀 강제 편입 제거
    lty1 = max(ly1, (ty1 - 2) - ry1)
    lty2 = min(ly2, (ty2 + 2) - ry1)
    if lty2 <= lty1:
        lty1 = min(ly2 - 1, ly1 + 3)
        lty2 = max(lty1 + 1, ly2 - 3)
    seed_mask = np.zeros((rh, rw), dtype=bool)
    seed_mask[lty1:lty2, ltx1:ltx2] = True

    # 영역 성장 가능 후보: [ly1 : ly2] 띠 안에서 국소 조명 보정 종이 색/색도와 유사한 픽셀 허용
    grow_cand = np.zeros((rh, rw), dtype=bool)
    grow_cand[ly1:ly2, :] = (
        (d_chroma[ly1:ly2, :] < 12.0)
        & (dl_local[ly1:ly2, :] < 24.0)
        & (dl_local[ly1:ly2, :] > -28.0)
        & (de_illum[ly1:ly2, :] < 30.0)
    )
    grow_cand |= seed_mask

    # 좌/우 톱니 끝단의 수직 경계(Sx + de_h) 하드 스톱 장벽:
    # 톱니 이빨 여유 마진 28px 확보하여 뾰족한 톱니 끝단 절단 방지!
    ev_roi = maps["sx"][ry1:ry2, rx1:rx2] * 0.7 + maps["de_h"][ry1:ry2, rx1:rx2] * 1.1
    band_ev = np.mean(ev_roi[ly1 + 4 : max(ly1 + 5, ly2 - 4), :], axis=0)
    if ltx1 > 12:
        l_win = band_ev[: ltx1 - 6]
        if len(l_win) > 0 and float(l_win.max()) >= 14.0:
            l_stop = _pick_nearest_strong_peak(l_win, from_end=True, rel_thr=0.52, min_abs=14.0)
            if l_stop is not None and l_stop > 28:
                grow_cand[:, : max(0, l_stop - 28)] = False
    if ltx2 + 12 < rw:
        r_win = band_ev[ltx2 + 6 :]
        if len(r_win) > 0 and float(r_win.max()) >= 14.0:
            r_stop = _pick_nearest_strong_peak(r_win, from_end=False, rel_thr=0.52, min_abs=14.0)
            if r_stop is not None:
                grow_cand[:, min(rw, ltx2 + 6 + r_stop + 28) :] = False

    # 텍스트 영역(ty1-2..ty2+2)도 내부이므로 성장 허용 (비종이 원목 픽셀 강제 편입 방지)
    if solid_text_mask is not None:
        grow_cand[lty1:lty2, ltx1:ltx2] = True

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
    # 성장 끝단에서 12px 이상 바깥쪽은 확실한 배경
    if gx_min > 12:
        gc_mask[:, : gx_min - 12] = cv2.GC_BGD
    if gx_max + 12 < rw:
        gc_mask[:, gx_max + 12 :] = cv2.GC_BGD

    # 확실한 전경: 3x3 축소로 톱니 이빨 끝단 훼손 방지 + 중앙부 확정
    sure_fg = grown.copy()
    sure_fg = cv2.erode(sure_fg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if gx_max - gx_min > 60:
        sure_fg[ly1 + 4 : max(ly1 + 5, ly2 - 4), gx_min + 24 : gx_max - 24] = True
    gc_mask[grown] = cv2.GC_PR_FGD
    gc_mask[sure_fg] = cv2.GC_FGD

    # 톱니 끝단 주변의 확실히 어두운 그림자 또는 고채도 나무 책상은 BGD 지정
    dark_bg = ((de_illum > 36.0) & (dl_local > 24.0)) | (d_chroma > 14.5)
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

    # 5) [v6.8] 3채널 Lab 수평 색차 에지 + 색도 단차 기반 좌/우 톱니 윤곽 ±6px 정밀 스냅
    roi_sx = maps["sx"][ry1:ry2, rx1:rx2]
    roi_lab_gx = np.zeros((rh, rw), dtype=np.float32)
    chroma_step = np.zeros((rh, rw), dtype=np.float32)
    if rw >= 3:
        roi_lab_gx[:, 1:-1] = np.linalg.norm(roi_lab[:, 2:] - roi_lab[:, :-2], axis=2).astype(np.float32)
        chroma_step[:, 1:-1] = np.abs(d_chroma[:, 2:] - d_chroma[:, :-2]).astype(np.float32)
    lab_edge = roi_lab_gx * 0.75 + roi_sx * 0.35 + chroma_step * 0.85

    left_xs = np.full(ly2 - ly1, -1, dtype=np.int32)
    right_xs = np.full(ly2 - ly1, -1, dtype=np.int32)

    for idx_y, y in enumerate(range(ly1, ly2)):
        row_fg = np.where(refined[y, :])[0]
        if len(row_fg) < 10:
            continue
        lx0, rx0 = int(row_fg.min()), int(row_fg.max())

        # 좌측 경계: ±6px 이내 3채널 Lab+색도 최강 에지로 스냅
        ls_a, ls_b = max(0, lx0 - 6), min(rw - 1, lx0 + 6)
        l_seg = lab_edge[y, ls_a : ls_b + 1]
        lx_snap = (ls_a + int(np.argmax(l_seg))) if float(l_seg.max()) >= 14.0 else lx0

        # 우측 경계: ±6px 이내 3채널 Lab+색도 최강 에지로 스냅
        rs_a, rs_b = max(0, rx0 - 6), min(rw - 1, rx0 + 6)
        r_seg = lab_edge[y, rs_a : rs_b + 1]
        rx_snap = (rs_a + int(np.argmax(r_seg))) if float(r_seg.max()) >= 14.0 else rx0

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
        "rotation_deg": float(angle_deg),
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
    tight_text_mask: np.ndarray | None = None,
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

    # 공통 방향성 에지·림·Lab 맵 1회 사전 계산 (tight_text_mask 우선 사용으로 근접 내부 림 감쇄 붕괴 차단!)
    edge_tmask = tight_text_mask if tight_text_mask is not None else solid_text_mask
    maps = _compute_edge_and_rim_maps(img_rgb, edge_tmask, is_tight=(tight_text_mask is not None))
    items: list[dict[str, Any]] = []

    # 1) 반투명 프로스티드 유리 제목바
    for node in glass_nodes:
        try:
            res = _extract_glass_bar(
                img_rgb, node, solid_text_mask, maps, texts, scene_graph=scene_graph, fastsam_raw=fastsam_raw
            )
            if res is not None:
                items.append(res)
        except Exception as exc:
            logger.warning("ui_glass_bar 추출 실패(node=%s): %s", node.get("id"), exc)

    # 2) 반투명 말풍선 (꼬리 포함, 형제 말풍선 Hard Clamp + 코너 비겹침 알파 감산 일괄 추출)
    if bubble_nodes:
        try:
            bubble_items = _extract_speech_bubbles_batch(
                img_rgb, bubble_nodes, solid_text_mask, maps, texts, scene_graph=scene_graph, fastsam_raw=fastsam_raw
            )
            items.extend(bubble_items)
        except Exception as exc:
            logger.warning("ui_speech_bubble 일괄 추출 실패: %s", exc)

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
            res = _extract_paper_ribbon(img_rgb, node, solid_text_mask, maps, texts, scene_graph=scene_graph)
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
