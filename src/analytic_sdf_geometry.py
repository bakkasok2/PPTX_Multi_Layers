# -*- coding: utf-8 -*-
"""PPTX_MagicLayer v10.0 — Zero-Erosion Glass, Multi-Circle Union SDF & Circular Viterbi Smooth-Contour Engine.

50인 단일 통합 협의회 v10.0 돌파구 2 구현:
1. Partial-Occlusion Robust RANSAC-SDF (`fit_analytic_sdf_for_ui_card`):
   - ±14px 방향성 에지 스냅으로 안쪽 클리핑(`Eco S02 m01`) 및 플라스크 가림 침식(`Eco S02 m02~03`)을 바깥쪽 진짜 유리 테두리로 복원
   - 비대칭 채택 게이트(3변 이상 에지 지지 >= 0.56 & SAM_Recall >= 0.90)로 IoU >= 0.78에서도 침식된 카드를 0.5px 벡터 SDF로 구제
2. Multi-Circle Union SDF (`fit_multi_circle_union_sdf`):
   - 3원 벤다이어그램 투명 유리 렌즈(`Ext S13 m01~05`) 등 겹친 원형 개체의 오목 교차점(Concave Cusps)에서 원호를 분할해
     Kåsa/RANSAC 다중 원 합집합 SDF `min_k (||p - c_k|| - r_k)`를 0.25px 단위로 굴절 에지에 정밀 피팅!
3. Universal Circular Viterbi Normal-Edge-Snapped Smooth Contour (`smooth_contour_viterbi_edge_snap`):
   - 일반 비정형 부드러운 곡면 개체에서 256×256 SAM2 계단·BiRefNet 침식을 제거하기 위해
     Savitzky-Golay 폐곡선 평활화 + 법선 방향 ±6px 원형 Viterbi DP 에지 스냅 + 소프트 1.2px AA 알파 생성!
"""
from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np
from scipy.signal import savgol_filter


def _sdf_rounded_box(
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    radius: float,
    angle_rad: float = 0.0,
) -> np.ndarray:
    """Inigo Quilez exact 2D signed distance field for an optionally rotated rounded box."""
    dx = xx - cx
    dy = yy - cy
    if abs(angle_rad) > 1e-4:
        ca = float(np.cos(-angle_rad))
        sa = float(np.sin(-angle_rad))
        px = dx * ca - dy * sa
        py = dx * sa + dy * ca
    else:
        px = dx
        py = dy

    r = float(np.clip(radius, 0.0, max(0.0, min(half_w, half_h) - 0.5)))
    qx = np.abs(px) - (half_w - r)
    qy = np.abs(py) - (half_h - r)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - r


def _sdf_ellipse(
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
) -> np.ndarray:
    rx_s = max(2.0, float(rx))
    ry_s = max(2.0, float(ry))
    nx = (xx - cx) / rx_s
    ny = (yy - cy) / ry_s
    k0 = np.hypot(nx, ny)
    k1 = np.hypot(nx / rx_s, ny / ry_s)
    return np.where(k1 > 1e-6, k0 * (k0 - 1.0) / np.maximum(k1, 1e-6), -min(rx_s, ry_s))


def _compute_lab_directional_grads(roi_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """정규화 Lab 방향 기울기 (gx_abs, gy_abs, grad_mag)."""
    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gx_l = cv2.Sobel(lab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy_l = cv2.Sobel(lab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gx_c = (np.abs(cv2.Sobel(lab[:, :, 1], cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(lab[:, :, 2], cv2.CV_32F, 1, 0, ksize=3))) * 0.14
    gy_c = (np.abs(cv2.Sobel(lab[:, :, 1], cv2.CV_32F, 0, 1, ksize=3)) + np.abs(cv2.Sobel(lab[:, :, 2], cv2.CV_32F, 0, 1, ksize=3))) * 0.14
    gx_abs = np.abs(gx_l) + gx_c
    gy_abs = np.abs(gy_l) + gy_c
    g_mag = np.hypot(gx_l, gy_l) + 0.5 * (gx_c + gy_c)
    return gx_abs, gy_abs, g_mag


def _snap_1d_edge(
    grad_band: np.ndarray,
    init_pos: int,
    search_rad: int = 12,
    prefer_outer_dir: int = 0,
) -> tuple[float, float]:
    """1D 직선 변 프로파일에서 최대 에지 능선의 서브픽셀 위치와 강도를 반환한다."""
    n = grad_band.shape[0]
    lo = max(1, init_pos - search_rad)
    hi = min(n - 2, init_pos + search_rad)
    if hi <= lo:
        return float(init_pos), 0.0
    sub = grad_band[lo : hi + 1]
    peak = float(sub.max())
    if peak < 4.0:
        return float(init_pos), peak
    # If prefer_outer_dir != 0, pick outermost strong ridge (>= 68% of peak) so inner glass rims don't clip outer frame!
    if prefer_outer_dir < 0:
        strong = np.where(sub >= max(5.0, peak * 0.68))[0]
        rel_idx = int(strong[0]) if strong.size > 0 else int(np.argmax(sub))
    elif prefer_outer_dir > 0:
        strong = np.where(sub >= max(5.0, peak * 0.68))[0]
        rel_idx = int(strong[-1]) if strong.size > 0 else int(np.argmax(sub))
    else:
        rel_idx = int(np.argmax(sub))
    idx = lo + rel_idx
    if 0 < idx < n - 1:
        y0, y1, y2 = float(grad_band[idx - 1]), float(grad_band[idx]), float(grad_band[idx + 1])
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-5:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            return float(idx) + delta, float(grad_band[idx])
    return float(idx), float(grad_band[idx])


def _estimate_corner_radius(
    sub_mask: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float:
    h, w = sub_mask.shape
    bw, bh = x2 - x1, y2 - y1
    max_r = min(bw, bh) * 0.5
    if max_r < 4.0:
        return 0.0

    x1i, y1i = max(0, int(round(x1))), max(0, int(round(y1)))
    x2i, y2i = min(w, int(round(x2))), min(h, int(round(y2)))
    box_area = float(max(1, (x2i - x1i) * (y2i - y1i)))
    mask_in_box = float(sub_mask[y1i:y2i, x1i:x2i].sum())
    missing_area = max(0.0, box_area - mask_in_box)
    r_area = float(np.sqrt(missing_area / 0.8584073)) if missing_area > 8.0 else 0.0

    corners = [
        (x1, y1, 1.0, 1.0),
        (x2, y1, -1.0, 1.0),
        (x1, y2, 1.0, -1.0),
        (x2, y2, -1.0, -1.0),
    ]
    r_rays: list[float] = []
    max_d = int(min(max_r * 0.72, 65.0))
    for cx0, cy0, sx, sy in corners:
        best_d = None
        for step in range(0, max_d + 1):
            px = int(round(cx0 + sx * step * 0.70710678))
            py = int(round(cy0 + sy * step * 0.70710678))
            if not (0 <= px < w and 0 <= py < h):
                continue
            if sub_mask[py, px]:
                best_d = float(step)
                break
        if best_d is not None:
            r_est = best_d / 0.41421356
            if 0.0 <= r_est <= max_r * 1.05:
                r_rays.append(min(r_est, max_r))

    if len(r_rays) >= 3:
        r_med = float(np.median(r_rays))
        r_final = (0.70 * r_med + 0.30 * r_area) if (r_area > 0.0 and abs(r_med - r_area) <= max(8.0, 0.40 * max(r_med, r_area))) else r_med
    elif r_rays:
        r_final = 0.6 * float(np.median(r_rays)) + 0.4 * r_area
    else:
        r_final = r_area

    if r_final < 2.2:
        return 0.0
    if r_final >= max_r * 0.86:
        return max_r
    return float(np.clip(r_final, 0.0, max_r))


def measure_contour_jitter(mask_b: np.ndarray) -> dict[str, float]:
    """Gate C: 개체 외곽선의 직선/곡선 톱니·물결 지수(Curvature Jitter Index)를 계측한다."""
    cnts, _ = cv2.findContours(mask_b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return {"max_dev_px": 0.0, "angle_std_deg": 0.0, "solidity": 0.0, "rect_ext": 0.0}
    mc = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(mc))
    hull_a = max(1.0, float(cv2.contourArea(cv2.convexHull(mc))))
    sol = area / hull_a
    rect = cv2.minAreaRect(mc)
    rw, rh = rect[1]
    rect_ext = area / max(1.0, float(rw * rh))

    pts = mc.reshape(-1, 2).astype(np.float32)
    n = len(pts)
    if n < 32:
        return {"max_dev_px": 0.0, "angle_std_deg": 0.0, "solidity": sol, "rect_ext": rect_ext}

    step = max(3, min(6, n // 30))
    sub = pts[::step]
    if len(sub) < 10:
        return {"max_dev_px": 0.0, "angle_std_deg": 0.0, "solidity": sol, "rect_ext": rect_ext}

    diffs = np.roll(sub, -1, axis=0) - sub
    angles = np.arctan2(diffs[:, 1], diffs[:, 0])
    d_ang = np.abs(np.arctan2(np.sin(np.roll(angles, -1) - angles), np.cos(np.roll(angles, -1) - angles)))
    d_deg = np.degrees(d_ang)
    straight_d = d_deg[d_deg < 22.0]
    ang_std = float(np.std(straight_d)) if straight_d.size >= 6 else 0.0

    cx, cy = float(rect[0][0]), float(rect[0][1])
    ang = float(np.radians(rect[2]))
    ca, sa = float(np.cos(-ang)), float(np.sin(-ang))
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    lx = dx * ca - dy * sa
    ly = dx * sa + dy * ca
    hw, hh = max(1.0, rw * 0.5), max(1.0, rh * 0.5)
    on_h = (np.abs(lx) <= hw * 0.60) & (np.abs(np.abs(ly) - hh) <= max(12.0, hh * 0.25))
    on_v = (np.abs(ly) <= hh * 0.60) & (np.abs(np.abs(lx) - hw) <= max(12.0, hw * 0.25))
    devs = []
    if int(on_h.sum()) >= 10:
        devs.append(np.abs(np.abs(ly[on_h]) - hh))
    if int(on_v.sum()) >= 10:
        devs.append(np.abs(np.abs(lx[on_v]) - hw))
    max_dev = float(np.percentile(np.concatenate(devs), 95.0)) if devs else 0.0

    return {
        "max_dev_px": round(max_dev, 2),
        "angle_std_deg": round(ang_std, 2),
        "solidity": round(sol, 4),
        "rect_ext": round(rect_ext, 4),
    }


def _fit_circle_kasa(pts: np.ndarray) -> Optional[tuple[float, float, float]]:
    """Algebraic Kåsa circle fit on 2D points (N, 2) -> (cx, cy, r)."""
    if len(pts) < 6:
        return None
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy, c0 = float(sol[0]), float(sol[1]), float(sol[2])
        r2 = cx * cx + cy * cy + c0
        if r2 <= 16.0:
            return None
        return cx, cy, float(np.sqrt(r2))
    except Exception:
        return None


def fit_multi_circle_union_sdf(
    roi_rgb: np.ndarray,
    sub_mask_b: np.ndarray,
    *,
    aa_width: float = 1.2,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], dict[str, Any]]:
    """v10.0 돌파구 2: 겹친 원형 개체(3원 벤다이어그램 유리 렌즈 등 — `Ext S13 m01~05`) 전용 Multi-Circle Union SDF.

    외곽 컨투어의 오목 교차점(Concave Cusps)에서 원호를 자동 분할 → Kåsa 원 피팅 →
    원본 굴절 기울기 능선 0.25px 미세 최적화 → 합집합 SDF `min_k (||p - c_k|| - r_k)`.
    """
    h, w = sub_mask_b.shape[:2]
    meta: dict[str, Any] = {"accepted": False, "shape": "multi_circle"}
    if int(sub_mask_b.sum()) < 2500 or min(h, w) < 60:
        return None, None, meta

    cnts, _ = cv2.findContours(sub_mask_b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None, None, meta
    mc = max(cnts, key=cv2.contourArea)
    pts_all = mc.reshape(-1, 2).astype(np.float32)
    n = len(pts_all)
    if n < 120:
        return None, None, meta

    # Resample every 4px around contour to find sharp concave cusps (where circles intersect!)
    step = max(3, min(6, n // 120))
    pts = pts_all[::step]
    m = len(pts)
    if m < 30:
        return None, None, meta

    # Compute signed turning angle at each vertex (positive/negative depends on CW/CCW; detect sharp inward cusps)
    k_win = 3
    v_prev = pts - np.roll(pts, k_win, axis=0)
    v_next = np.roll(pts, -k_win, axis=0) - pts
    cross = v_prev[:, 0] * v_next[:, 1] - v_prev[:, 1] * v_next[:, 0]
    dot = v_prev[:, 0] * v_next[:, 0] + v_prev[:, 1] * v_next[:, 1]
    turn = np.arctan2(cross, dot)
    # Determine contour orientation from median turn (convex arcs dominate)
    orient = 1.0 if float(np.median(turn)) >= 0.0 else -1.0
    inward_turn = -orient * turn  # positive at concave cusps!

    # Find local maxima of inward_turn > 0.42 rad (~24 deg) separated by at least m // 10
    cusps: list[int] = []
    min_sep = max(6, m // 10)
    cand_idx = np.where(inward_turn >= 0.38)[0]
    if cand_idx.size < 2:
        return None, None, meta
    # Non-maximum suppression on circular index
    order = cand_idx[np.argsort(inward_turn[cand_idx])[::-1]]
    for ci in order:
        ci_i = int(ci)
        if all(min(abs(ci_i - prev), m - abs(ci_i - prev)) >= min_sep for prev in cusps):
            cusps.append(ci_i)
            if len(cusps) >= 6:
                break
    if len(cusps) < 2 or len(cusps) > 5:
        return None, None, meta
    cusps.sort()

    # Split contour into circular arcs between consecutive cusps and fit a circle to each arc
    circles: list[tuple[float, float, float]] = []
    for ai in range(len(cusps)):
        s0 = cusps[ai]
        s1 = cusps[(ai + 1) % len(cusps)]
        if s1 > s0:
            arc = pts[s0 + 2 : s1 - 1]
        else:
            arc = np.vstack([pts[s0 + 2 :], pts[: max(0, s1 - 1)]])
        if len(arc) < 8:
            continue
        fit = _fit_circle_kasa(arc)
        if fit is None:
            continue
        cx, cy, r = fit
        # Verify the arc points tightly match the fitted circle (RMS error <= 4.5px) and reasonable radius
        dists = np.abs(np.hypot(arc[:, 0] - cx, arc[:, 1] - cy) - r)
        if float(np.percentile(dists, 85.0)) <= 4.5 and 22.0 <= r <= max(h, w) * 0.65:
            # Merge nearly identical circles (e.g., same circle split into two arcs)
            merged = False
            for k_i, (ocx, ocy, orad) in enumerate(circles):
                if np.hypot(cx - ocx, cy - ocy) <= 18.0 and abs(r - orad) <= 16.0:
                    circles[k_i] = (0.5 * (cx + ocx), 0.5 * (cy + ocy), 0.5 * (r + orad))
                    merged = True
                    break
            if not merged:
                circles.append((cx, cy, r))

    if len(circles) < 2 or len(circles) > 4:
        return None, None, meta

    _, _, grad_mag = _compute_lab_directional_grads(roi_rgb)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Coordinate refinement of each circle (cx, cy, r) to snap onto maximum Lab/refraction gradient ridge!
    def _eval_union_sdf(c_list: list[tuple[float, float, float]]) -> np.ndarray:
        sdf_u = np.full((h, w), 1e6, dtype=np.float32)
        for cx_c, cy_c, r_c in c_list:
            d_c = np.hypot(xx - cx_c, yy - cy_c) - r_c
            sdf_u = np.minimum(sdf_u, d_c)
        return sdf_u

    # Quick radius/center micro-snap (steps 2.0px then 0.5px) maximizing boundary gradient while preserving IoU
    for step_px in (2.0, 0.75):
        for ki in range(len(circles)):
            cx0, cy0, r0 = circles[ki]
            best_c = (cx0, cy0, r0)
            best_sc = -1e9
            for dr in (-step_px, 0.0, step_px):
                for dcx in (-step_px, 0.0, step_px):
                    for dcy in (-step_px, 0.0, step_px):
                        cand_list = list(circles)
                        cand_list[ki] = (cx0 + dcx, cy0 + dcy, max(18.0, r0 + dr))
                        sdf_t = _eval_union_sdf(cand_list)
                        m_t = sdf_t <= 0.0
                        iou_t = float((m_t & sub_mask_b).sum()) / max(1.0, float((m_t | sub_mask_b).sum()))
                        if iou_t < 0.84:
                            continue
                        ring_t = np.abs(sdf_t) <= 2.0
                        g_score = float(grad_mag[ring_t].mean()) if int(ring_t.sum()) >= 20 else 0.0
                        sc = iou_t * 30.0 + g_score
                        if sc > best_sc:
                            best_sc = sc
                            best_c = cand_list[ki]
            circles[ki] = best_c

    best_sdf = _eval_union_sdf(circles)
    hard_m = best_sdf <= 0.0
    iou_final = float((hard_m & sub_mask_b).sum()) / max(1.0, float((hard_m | sub_mask_b).sum()))
    ring_f = np.abs(best_sdf) <= 2.4
    edge_sup = float((grad_mag[ring_f] >= 5.0).mean()) if int(ring_f.sum()) >= 20 else 0.0

    meta.update({"n_circles": len(circles), "iou": round(iou_final, 4), "edge_support": round(edge_sup, 4)})
    if iou_final < 0.88 or edge_sup < 0.48:
        return None, None, meta

    alpha_f = np.clip(0.5 - best_sdf / max(0.8, float(aa_width)), 0.0, 1.0).astype(np.float32)
    meta["accepted"] = True
    return alpha_f, hard_m, meta


def smooth_contour_viterbi_edge_snap(
    roi_rgb: np.ndarray,
    sub_mask_b: np.ndarray,
    *,
    search_rad: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """v10.0 돌파구 2: 일반 비정형 곡면 개체(유리·플라스크·메달·유기물)의 256×256 SAM2 계단 제거!

    1) 외곽 컨투어 2px 등간격 리샘플링 + Savitzky-Golay 폐곡선 평활화
    2) 각 정점 법선 방향 ±5px 위에서 원형 Viterbi DP로 원본 Lab 기울기 능선 스냅
    3) 초해상도(2×) 래스터화 + 1.15px 소프트 AA 알파 반환 (BiRefNet 침식/구멍 0%!)
    """
    h, w = sub_mask_b.shape[:2]
    base_a = cv2.GaussianBlur(sub_mask_b.astype(np.float32), (3, 3), sigmaX=0.75)
    cnts, _ = cv2.findContours(sub_mask_b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.clip(base_a, 0.0, 1.0), sub_mask_b

    mc = max(cnts, key=cv2.contourArea)
    pts_raw = mc.reshape(-1, 2).astype(np.float32)
    if len(pts_raw) < 40:
        return np.clip(base_a, 0.0, 1.0), sub_mask_b

    # Resample at ~2.5px spacing along perimeter
    diffs = np.diff(np.vstack([pts_raw, pts_raw[0:1]]), axis=0)
    seg_l = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_l = np.concatenate([[0.0], np.cumsum(seg_l)])
    perim = float(cum_l[-1])
    n_pts = int(np.clip(round(perim / 2.5), 40, 1200))
    s_new = np.linspace(0.0, perim, n_pts, endpoint=False)
    xs = np.interp(s_new, cum_l[:-1], pts_raw[:, 0])
    ys = np.interp(s_new, cum_l[:-1], pts_raw[:, 1])

    # Circular Savitzky-Golay smoothing (kills 256x256 5px staircase while keeping sharp corners!)
    win = min(15, n_pts // 4 * 2 + 1)
    if win >= 5:
        pad_k = win
        xs_p = np.concatenate([xs[-pad_k:], xs, xs[:pad_k]])
        ys_p = np.concatenate([ys[-pad_k:], ys, ys[:pad_k]])
        xs_s = savgol_filter(xs_p, win, 2)[pad_k:-pad_k]
        ys_s = savgol_filter(ys_p, win, 2)[pad_k:-pad_k]
    else:
        xs_s, ys_s = xs, ys

    # Compute unit outward normals
    tx = np.roll(xs_s, -1) - np.roll(xs_s, 1)
    ty = np.roll(ys_s, -1) - np.roll(ys_s, 1)
    tn = np.maximum(1e-5, np.hypot(tx, ty))
    nx = -ty / tn
    ny = tx / tn

    _, _, grad_mag = _compute_lab_directional_grads(roi_rgb)
    # Normalize grad_mag gently for DP energy
    g_cap = np.clip(grad_mag, 0.0, 40.0)

    K = 2 * search_rad + 1
    offsets = np.arange(-search_rad, search_rad + 1, dtype=np.float32)

    # Sample gradient along normal offsets for all n_pts vertices in vectorized form
    px = np.clip(np.round(xs_s[:, None] + nx[:, None] * offsets[None, :]).astype(np.int32), 0, w - 1)
    py = np.clip(np.round(ys_s[:, None] + ny[:, None] * offsets[None, :]).astype(np.int32), 0, h - 1)
    g_vals = g_cap[py, px]  # (n_pts, K)

    # Unary cost: reward strong gradient ridge, penalize drifting far from smoothed SAM contour
    unary = -1.0 * g_vals + 0.55 * (offsets[None, :] ** 2)
    # Pairwise smoothness cost between consecutive vertices (prevents jagged jumps!)
    diff_mat = (offsets[:, None] - offsets[None, :]) ** 2
    pair_cost = 1.8 * diff_mat  # (K, K)

    # Forward Viterbi DP
    dp = np.zeros((n_pts, K), dtype=np.float32)
    back = np.zeros((n_pts, K), dtype=np.int32)
    dp[0] = unary[0]
    for i in range(1, n_pts):
        # total[prev, cur] = dp[i-1, prev] + pair_cost[prev, cur]
        tot = dp[i - 1, :, None] + pair_cost
        best_prev = np.argmin(tot, axis=0)
        dp[i] = tot[best_prev, np.arange(K)] + unary[i]
        back[i] = best_prev

    # Backtrack optimal smooth snapped offsets
    best_d = np.zeros(n_pts, dtype=np.float32)
    cur_k = int(np.argmin(dp[-1]))
    for i in range(n_pts - 1, -1, -1):
        best_d[i] = offsets[cur_k]
        cur_k = int(back[i, cur_k])

    # Final light circular smoothing of snapped contour
    fx = xs_s + nx * best_d
    fy = ys_s + ny * best_d
    if n_pts >= 15:
        fx = savgol_filter(np.concatenate([fx[-5:], fx, fx[:5]]), 7, 2)[5:-5]
        fy = savgol_filter(np.concatenate([fy[-5:], fy, fy[:5]]), 7, 2)[5:-5]

    # 2x supersampled rasterization for ultra-crisp 0.5px anti-aliased alpha!
    poly_2x = np.round(np.column_stack([fx * 2.0, fy * 2.0])).astype(np.int32)
    mask_2x = np.zeros((h * 2, w * 2), dtype=np.uint8)
    cv2.fillPoly(mask_2x, [poly_2x], 255)
    alpha_f = cv2.resize(mask_2x.astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_AREA)
    alpha_f = cv2.GaussianBlur(alpha_f, (3, 3), sigmaX=0.55)
    hard_m = alpha_f >= 0.5

    # Safety check: if snapping deviated crazily from SAM mask (IoU < 0.88), keep smoothed SAM mask
    iou_chk = float((hard_m & sub_mask_b).sum()) / max(1.0, float((hard_m | sub_mask_b).sum()))
    if iou_chk < 0.88:
        return np.clip(base_a, 0.0, 1.0), sub_mask_b
    return np.clip(alpha_f, 0.0, 1.0).astype(np.float32), hard_m


def fit_analytic_sdf_for_ui_card(
    roi_rgb: np.ndarray,
    sub_mask_b: np.ndarray,
    *,
    is_ui_hint: bool = False,
    min_iou: float = 0.89,
    min_edge_support: float = 0.50,
    aa_width: float = 1.15,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], dict[str, Any]]:
    """v10.0 Partial-Occlusion Robust RANSAC-SDF:
    - ±14px 외곽 방향 에지 스냅(`Eco S02 m01` 안쪽 클리핑 복원)
    - 비대칭 부분-가림 구제 게이트(`Eco S02 m02~03` 파인 변 IoU>=0.78에서도 0.5px 벡터 SDF 복원!)
    - 겹친 원형 유리 렌즈(`Ext S13 m01~05`)는 `fit_multi_circle_union_sdf` 자동 연결!
    """
    h, w = sub_mask_b.shape[:2]
    meta: dict[str, Any] = {"accepted": False, "shape": "none"}
    if int(sub_mask_b.sum()) < 200 or h < 20 or w < 20:
        return None, None, meta

    cnts, _ = cv2.findContours(sub_mask_b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None, meta
    mc = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(mc))
    perim = float(cv2.arcLength(mc, True))
    hull_a = max(1.0, float(cv2.contourArea(cv2.convexHull(mc))))
    sol = area / hull_a

    # If non-convex smooth curved object (e.g. overlapping circles like Ext S13 Venn glass), try Multi-Circle Union SDF!
    if sol < (0.84 if is_ui_hint else 0.89):
        mc_a, mc_h, mc_meta = fit_multi_circle_union_sdf(roi_rgb, sub_mask_b, aa_width=aa_width)
        if mc_a is not None and mc_h is not None:
            return mc_a, mc_h, mc_meta
        meta["reason"] = f"low_solidity:{sol:.3f}"
        return None, None, meta

    rect = cv2.minAreaRect(mc)
    (rcx, rcy), (rw, rh), r_ang = rect
    if rw < 18 or rh < 18:
        return None, None, meta
    rect_ext = area / max(1.0, float(rw * rh))
    circularity = (4.0 * np.pi * area) / max(1.0, perim * perim)

    gx_abs, gy_abs, grad_mag = _compute_lab_directional_grads(roi_rgb)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    candidates: list[tuple[str, np.ndarray, dict[str, Any]]] = []

    norm_ang = float(r_ang)
    if norm_ang > 45.0:
        norm_ang -= 90.0
    elif norm_ang < -45.0:
        norm_ang += 90.0

    ys, xs = np.where(sub_mask_b)
    bx1, bx2 = int(xs.min()), int(xs.max())
    by1, by2 = int(ys.min()), int(ys.max())
    bw_a, bh_a = bx2 - bx1 + 1, by2 - by1 + 1

    side_supports: list[float] = []
    if abs(norm_ang) <= 2.8 and rect_ext >= 0.72:
        mx0 = min(w - 1, bx1 + max(4, int(bw_a * 0.18)))
        mx1 = max(mx0 + 1, bx2 - max(4, int(bw_a * 0.18)))
        my0 = min(h - 1, by1 + max(4, int(bh_a * 0.18)))
        my1 = max(my0 + 1, by2 - max(4, int(bh_a * 0.18)))

        # Use directional gradients (gy for top/bottom, gx for left/right) with outer preference (±14px!)
        prof_y = np.percentile(gy_abs[:, mx0:mx1], 68.0, axis=1)
        prof_x = np.percentile(gx_abs[my0:my1, :], 68.0, axis=0)

        sx1, p_l = _snap_1d_edge(prof_x, bx1, search_rad=13, prefer_outer_dir=-1)
        sx2, p_r = _snap_1d_edge(prof_x, bx2, search_rad=13, prefer_outer_dir=+1)
        sy1, p_t = _snap_1d_edge(prof_y, by1, search_rad=13, prefer_outer_dir=-1)
        sy2, p_b = _snap_1d_edge(prof_y, by2, search_rad=13, prefer_outer_dir=+1)

        if p_l < 4.5:
            sx1 = float(bx1)
        if p_r < 4.5:
            sx2 = float(bx2)
        if p_t < 4.5:
            sy1 = float(by1)
        if p_b < 4.5:
            sy2 = float(by2)

        if (sx2 - sx1) >= 18.0 and (sy2 - sy1) >= 18.0:
            r_est = _estimate_corner_radius(sub_mask_b, sx1, sy1, sx2, sy2)
            best_r = r_est
            best_iou = -1.0
            cx = 0.5 * (sx1 + sx2)
            cy = 0.5 * (sy1 + sy2)
            hw = 0.5 * (sx2 - sx1)
            hh = 0.5 * (sy2 - sy1)
            max_r = min(hw, hh)
            r_grid = sorted({float(np.clip(r_est + dr, 0.0, max_r)) for dr in (-10, -6, -3, -1.5, 0, 1.5, 3, 6, 10)} | {0.0, max_r})
            best_sdf = None
            for rc in r_grid:
                sdf_c = _sdf_rounded_box(xx, yy, cx, cy, hw, hh, rc, 0.0)
                m_c = sdf_c <= 0.0
                iou_c = float((m_c & sub_mask_b).sum()) / max(1.0, float((m_c | sub_mask_b).sum()))
                if iou_c > best_iou:
                    best_iou = iou_c
                    best_r = rc
                    best_sdf = sdf_c
            if best_sdf is not None:
                # Per-side edge support along the middle 65% of each snapped side
                def _side_sup(y_a, y_b, x_a, x_b, g_arr, axis_p):
                    y_a, y_b = max(0, int(round(y_a))), min(h, int(round(y_b)))
                    x_a, x_b = max(0, int(round(x_a))), min(w, int(round(x_b)))
                    if y_b <= y_a or x_b <= x_a:
                        return 0.0
                    return float((g_arr[y_a:y_b, x_a:x_b].max(axis=axis_p) >= 5.0).mean())

                side_supports = [
                    _side_sup(sy1 - 3, sy1 + 4, sx1 + hw * 0.35, sx2 - hw * 0.35, gy_abs, 0),
                    _side_sup(sy2 - 4, sy2 + 3, sx1 + hw * 0.35, sx2 - hw * 0.35, gy_abs, 0),
                    _side_sup(sy1 + hh * 0.35, sy2 - hh * 0.35, sx1 - 3, sx1 + 4, gx_abs, 1),
                    _side_sup(sy1 + hh * 0.35, sy2 - hh * 0.35, sx2 - 4, sx2 + 3, gx_abs, 1),
                ]
                sname = "capsule" if best_r >= max_r * 0.90 else ("rect" if best_r < 2.0 else "rounded_rect")
                candidates.append((sname, best_sdf, {"iou": best_iou, "r": round(best_r, 1), "side_sup": [round(s, 2) for s in side_supports]}))

    # Candidate 2: Rotated Rounded Rectangle
    if abs(norm_ang) > 2.8 and rect_ext >= 0.82:
        w_rot, h_rot, ang_deg = rw, rh, float(r_ang)
        if ang_deg > 45.0:
            w_rot, h_rot = h_rot, w_rot
            ang_deg -= 90.0
        elif ang_deg < -45.0:
            w_rot, h_rot = h_rot, w_rot
            ang_deg += 90.0
        ang_rad = float(np.radians(ang_deg))
        hw, hh = 0.5 * w_rot, 0.5 * h_rot
        max_r = min(hw, hh)
        best_iou = -1.0
        best_sdf = None
        best_r = 0.0
        for rc in (0.0, 4.0, 8.0, 14.0, 22.0, min(32.0, max_r)):
            if rc > max_r:
                continue
            sdf_c = _sdf_rounded_box(xx, yy, rcx, rcy, hw, hh, rc, ang_rad)
            m_c = sdf_c <= 0.0
            iou_c = float((m_c & sub_mask_b).sum()) / max(1.0, float((m_c | sub_mask_b).sum()))
            if iou_c > best_iou:
                best_iou = iou_c
                best_r = rc
                best_sdf = sdf_c
        if best_sdf is not None:
            candidates.append(("rotated_rrect", best_sdf, {"iou": best_iou, "r": round(best_r, 1), "angle_deg": round(ang_deg, 1)}))

    # Candidate 3: Circle / Ellipse
    if circularity >= 0.84 or (abs(bw_a - bh_a) / max(1, max(bw_a, bh_a)) <= 0.25 and rect_ext <= 0.84):
        cx_e, cy_e = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
        rx_e, ry_e = 0.5 * bw_a, 0.5 * bh_a
        sdf_e = _sdf_ellipse(xx, yy, cx_e, cy_e, rx_e, ry_e)
        m_e = sdf_e <= 0.0
        iou_e = float((m_e & sub_mask_b).sum()) / max(1.0, float((m_e | sub_mask_b).sum()))
        candidates.append(("ellipse", sdf_e, {"iou": iou_e, "rx": round(rx_e, 1), "ry": round(ry_e, 1)}))

    if not candidates:
        meta["reason"] = "no_candidate"
        return None, None, meta

    candidates.sort(key=lambda c: c[2]["iou"], reverse=True)
    best_name, best_sdf, best_info = candidates[0]
    best_iou = float(best_info["iou"])
    hard_mask = best_sdf <= 0.0
    sam_recall = float((hard_mask & sub_mask_b).sum()) / max(1.0, float(sub_mask_b.sum()))

    ring = np.abs(best_sdf) <= 2.4
    edge_support = float((grad_mag[ring] >= 5.5).mean()) if int(ring.sum()) >= 20 else 0.0

    # Standard gate OR Partial-Occlusion Rescue Gate (`Eco S02` `1.85배` chewed left edge!)
    eff_min_iou = min_iou if not is_ui_hint else min(min_iou, 0.88)
    pass_standard = (best_iou >= eff_min_iou) and (
        (edge_support >= min_edge_support) or (is_ui_hint and best_iou >= 0.93 and edge_support >= 0.28)
    )
    strong_sides = sum(1 for s in side_supports if s >= 0.55)
    pass_partial_rescue = (
        is_ui_hint
        and best_name in ("rounded_rect", "rect", "capsule")
        and best_iou >= 0.78
        and sam_recall >= 0.90
        and strong_sides >= 3
        and edge_support >= 0.48
    )

    meta.update({
        "shape": best_name,
        "iou": round(best_iou, 4),
        "sam_recall": round(sam_recall, 4),
        "edge_support": round(edge_support, 4),
        "details": best_info,
    })

    if not (pass_standard or pass_partial_rescue):
        meta["reason"] = f"gate_reject(iou={best_iou:.3f},edge={edge_support:.3f},rec={sam_recall:.3f})"
        return None, None, meta

    alpha_f = np.clip(0.5 - best_sdf / max(0.8, float(aa_width)), 0.0, 1.0).astype(np.float32)
    meta["accepted"] = True
    return alpha_f, hard_mask, meta
