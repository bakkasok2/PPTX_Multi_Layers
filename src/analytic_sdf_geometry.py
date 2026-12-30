# -*- coding: utf-8 -*-
"""PPTX_MagicLayer v9.0 — Analytic Sub-Pixel Signed Distance Field (SDF) Geometry Engine.

50인 단일 통합 협의회 만장일치 규칙 5(기하 도형 vs 유기물 이중 형태학 법칙):
- 둥근 사각형(RoundedRect), 캡슐(Capsule), 원/타원(Circle/Ellipse), 회전 사각형(RotatedRRect) UI 카드는
  저해상도 SAM 2.1(256x256) 마스크의 계단·톱니·BiRefNet 왜곡을 전면 폐기하고,
  원본 이미지의 Lab 방향성 에지 능선에 서브픽셀 스냅한 해석적 SDF 알파를 생성한다.
- 채택 게이트(Mask IoU >= 0.90 & 경계 에지 지지율 >= 0.56)를 통과한 진짜 기하 개체에만 적용하여
  유기물·3D 디오라마·말풍선 꼬리 등 비정형 개체의 형상을 100% 보존한다.
"""
from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np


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
    """Inigo Quilez exact 2D signed distance field for an optionally rotated rounded box.

    Negative inside, positive outside, zero on the exact analytic boundary.
    """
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


def _sdf_notched_box(
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    notch_r: float,
) -> np.ndarray:
    """Inigo Quilez exact 2D SDF for an Art-Deco concave-notched rectangle (4 inward circular corners)."""
    dx = np.abs(xx - cx)
    dy = np.abs(yy - cy)
    # Outer sharp rectangle SDF
    qx = dx - half_w
    qy = dy - half_h
    rect_sdf = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0)
    r = float(np.clip(notch_r, 0.0, max(0.0, min(half_w, half_h) * 0.45)))
    if r < 2.0:
        return rect_sdf
    # Subtract circles centered at the 4 sharp corners (dx=half_w, dy=half_h)
    corner_dist = np.hypot(dx - half_w, dy - half_h)
    notch_cut = r - corner_dist  # positive inside the carved-out notch
    return np.maximum(rect_sdf, notch_cut)


def _sdf_ellipse(
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
) -> np.ndarray:
    """Approximate Euclidean signed distance field for an axis-aligned ellipse/circle."""
    rx_s = max(2.0, float(rx))
    ry_s = max(2.0, float(ry))
    nx = (xx - cx) / rx_s
    ny = (yy - cy) / ry_s
    k0 = np.hypot(nx, ny)
    # Gradient magnitude of normalized ellipse equation for accurate pixel-unit SDF near boundary
    k1 = np.hypot(nx / rx_s, ny / ry_s)
    return np.where(k1 > 1e-6, k0 * (k0 - 1.0) / np.maximum(k1, 1e-6), -min(rx_s, ry_s))


def _compute_lab_grad_mag(roi_rgb: np.ndarray) -> np.ndarray:
    """Lab 3채널 통합 방향 기울기 크기 (밝기 + 색도 경계 동시 포착)."""
    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gx_l = cv2.Sobel(lab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3)
    gy_l = cv2.Sobel(lab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3)
    gx_a = cv2.Sobel(lab[:, :, 1], cv2.CV_32F, 1, 0, ksize=3)
    gy_a = cv2.Sobel(lab[:, :, 1], cv2.CV_32F, 0, 1, ksize=3)
    gx_b = cv2.Sobel(lab[:, :, 2], cv2.CV_32F, 1, 0, ksize=3)
    gy_b = cv2.Sobel(lab[:, :, 2], cv2.CV_32F, 0, 1, ksize=3)
    g_l = np.hypot(gx_l, gy_l)
    g_c = np.hypot(gx_a, gy_a) + np.hypot(gx_b, gy_b)
    return (g_l + 0.55 * g_c) * 0.25


def _snap_1d_edge(
    grad_band: np.ndarray,
    init_pos: int,
    search_rad: int = 8,
) -> tuple[float, float]:
    """1D 직선 변 프로파일에서 최대 에지 능선의 서브픽셀 위치와 강도를 반환한다."""
    n = grad_band.shape[0]
    lo = max(1, init_pos - search_rad)
    hi = min(n - 2, init_pos + search_rad)
    if hi <= lo:
        return float(init_pos), 0.0
    sub = grad_band[lo : hi + 1]
    rel_idx = int(np.argmax(sub))
    peak = float(sub[rel_idx])
    idx = lo + rel_idx
    # Parabolic sub-pixel interpolation around peak
    if 0 < idx < n - 1:
        y0, y1, y2 = float(grad_band[idx - 1]), float(grad_band[idx]), float(grad_band[idx + 1])
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-5:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            return float(idx) + delta, peak
    return float(idx), peak


def _estimate_corner_radius(
    sub_mask: np.ndarray,
    grad_mag: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float:
    """4개 코너 사분면에서 대각 이격 거리로 둥근 사각형 코너 반경 r을 해석적으로 추정한다."""
    h, w = sub_mask.shape
    bw = x2 - x1
    bh = y2 - y1
    max_r = min(bw, bh) * 0.5
    if max_r < 4.0:
        return 0.0

    # Method 1: Missing corner area on the crisp mask -> (4 - pi) * r^2 per corner
    x1i = max(0, int(round(x1)))
    y1i = max(0, int(round(y1)))
    x2i = min(w, int(round(x2)))
    y2i = min(h, int(round(y2)))
    box_area = float(max(1, (x2i - x1i) * (y2i - y1i)))
    mask_in_box = float(sub_mask[y1i:y2i, x1i:x2i].sum())
    missing_area = max(0.0, box_area - mask_in_box)
    # 4 corners: total missing = (4 - pi) * r^2 ≈ 0.8584 * r^2
    r_area = float(np.sqrt(missing_area / 0.8584073)) if missing_area > 8.0 else 0.0

    # Method 2: Direct diagonal ray scan from each of the 4 corners inward toward center
    corners = [
        (x1, y1, 1.0, 1.0),
        (x2, y1, -1.0, 1.0),
        (x1, y2, 1.0, -1.0),
        (x2, y2, -1.0, -1.0),
    ]
    r_rays: list[float] = []
    max_d = int(min(max_r * 0.72, 65.0))
    for cx0, cy0, sx, sy in corners:
        # Walk along 45-deg diagonal from corner inward to find first mask pixel / strong edge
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
            # Diagonal distance d_c from corner to arc satisfies d_c = r * (sqrt(2) - 1)
            r_est = best_d / 0.41421356
            if 0.0 <= r_est <= max_r * 1.05:
                r_rays.append(min(r_est, max_r))

    if len(r_rays) >= 3:
        r_med = float(np.median(r_rays))
        # Blend robustly with area estimate if consistent
        if r_area > 0.0 and abs(r_med - r_area) <= max(6.0, 0.35 * max(r_med, r_area)):
            r_final = 0.65 * r_med + 0.35 * r_area
        else:
            r_final = r_med
    elif r_rays:
        r_final = 0.5 * float(np.median(r_rays)) + 0.5 * r_area
    else:
        r_final = r_area

    if r_final < 2.2:
        return 0.0
    if r_final >= max_r * 0.86:
        return max_r
    return float(np.clip(r_final, 0.0, max_r))


def measure_contour_jitter(mask_b: np.ndarray) -> dict[str, float]:
    """Gate 3: 개체 외곽선의 직선부 톱니/물결 지수(Curvature Jitter Index)를 계측한다."""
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

    # Subsample every 4px along contour to compute local tangent angle changes
    step = max(3, min(6, n // 30))
    sub = pts[::step]
    if len(sub) < 10:
        return {"max_dev_px": 0.0, "angle_std_deg": 0.0, "solidity": sol, "rect_ext": rect_ext}

    diffs = np.roll(sub, -1, axis=0) - sub
    angles = np.arctan2(diffs[:, 1], diffs[:, 0])
    d_ang = np.abs(np.arctan2(np.sin(np.roll(angles, -1) - angles), np.cos(np.roll(angles, -1) - angles)))
    d_deg = np.degrees(d_ang)

    # Straight-ish segments (exclude sharp corners > 22 deg)
    straight_d = d_deg[d_deg < 22.0]
    ang_std = float(np.std(straight_d)) if straight_d.size >= 6 else 0.0

    # Deviation of contour from minAreaRect edges on the middle 60% of each side
    box_pts = cv2.boxPoints(rect)
    cx, cy = float(rect[0][0]), float(rect[0][1])
    ang = float(np.radians(rect[2]))
    ca, sa = float(np.cos(-ang)), float(np.sin(-ang))
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    lx = dx * ca - dy * sa
    ly = dx * sa + dy * ca
    hw, hh = max(1.0, rw * 0.5), max(1.0, rh * 0.5)
    # Points along middle 60% of horizontal sides or vertical sides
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


def fit_analytic_sdf_for_ui_card(
    roi_rgb: np.ndarray,
    sub_mask_b: np.ndarray,
    *,
    is_ui_hint: bool = False,
    min_iou: float = 0.90,
    min_edge_support: float = 0.52,
    aa_width: float = 1.15,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], dict[str, Any]]:
    """기하 UI 카드/원/캡슐에 대해 원본 에지 스냅 해석적 SDF 서브픽셀 알파를 피팅한다.

    Args:
        roi_rgb: ROI 원본 RGB (H, W, 3) uint8.
        sub_mask_b: ROI 내 SAM 2.1 마스크 (H, W) bool.
        is_ui_hint: UI 카드 힌트 여부.
        min_iou: SDF 마스크와 입력 마스크 간 최소 IoU 채택 기준.
        min_edge_support: 경계 띠(|SDF|<=2.2px) 위 원본 기울기 지지율 최소 기준.
        aa_width: 안티앨리어싱 램프 폭(px, 기본 1.15px).

    Returns:
        (alpha_f32, hard_mask_b, meta) — 채택 실패 시 (None, None, meta).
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
    if sol < (0.86 if is_ui_hint else 0.91):
        meta["reason"] = f"low_solidity:{sol:.3f}"
        return None, None, meta

    rect = cv2.minAreaRect(mc)
    (rcx, rcy), (rw, rh), r_ang = rect
    if rw < 18 or rh < 18:
        return None, None, meta
    rect_ext = area / max(1.0, float(rw * rh))
    circularity = (4.0 * np.pi * area) / max(1.0, perim * perim)

    grad_mag = _compute_lab_grad_mag(roi_rgb)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    candidates: list[tuple[str, np.ndarray, dict[str, Any]]] = []

    # Candidate 1: Axis-Aligned Rounded Rectangle / Capsule (most UI cards!)
    # Normalize angle to [-45, 45]
    norm_ang = float(r_ang)
    if norm_ang > 45.0:
        norm_ang -= 90.0
    elif norm_ang < -45.0:
        norm_ang += 90.0

    ys, xs = np.where(sub_mask_b)
    bx1, bx2 = int(xs.min()), int(xs.max())
    by1, by2 = int(ys.min()), int(ys.max())
    bw_a, bh_a = bx2 - bx1 + 1, by2 - by1 + 1

    if abs(norm_ang) <= 2.5 and rect_ext >= 0.76:
        # Snap each of the 4 straight sides to the exact sub-pixel Lab gradient ridge
        # Use middle 60% of each side (away from rounded corners!) for razor-sharp snapping
        mx0 = min(w - 1, bx1 + max(4, int(bw_a * 0.22)))
        mx1 = max(mx0 + 1, bx2 - max(4, int(bw_a * 0.22)))
        my0 = min(h - 1, by1 + max(4, int(bh_a * 0.22)))
        my1 = max(my0 + 1, by2 - max(4, int(bh_a * 0.22)))

        # Robust 70th-percentile along each side so minor overlaps/text don't fool edge snap
        prof_y = np.percentile(grad_mag[:, mx0:mx1], 65.0, axis=1)
        prof_x = np.percentile(grad_mag[my0:my1, :], 65.0, axis=0)

        sx1, p_l = _snap_1d_edge(prof_x, bx1, search_rad=7)
        sx2, p_r = _snap_1d_edge(prof_x, bx2, search_rad=7)
        sy1, p_t = _snap_1d_edge(prof_y, by1, search_rad=7)
        sy2, p_b = _snap_1d_edge(prof_y, by2, search_rad=7)

        # Fallback to mask bounds if a side is nearly flat (e.g. frosted glass blending into white)
        if p_l < 6.0:
            sx1 = float(bx1)
        if p_r < 6.0:
            sx2 = float(bx2)
        if p_t < 6.0:
            sy1 = float(by1)
        if p_b < 6.0:
            sy2 = float(by2)

        if (sx2 - sx1) >= 18.0 and (sy2 - sy1) >= 18.0:
            r_est = _estimate_corner_radius(sub_mask_b, grad_mag, sx1, sy1, sx2, sy2)
            # Fine grid search over r in [r_est - 6, r_est + 6] maximizing IoU with sub_mask_b
            best_r = r_est
            best_iou = -1.0
            cx = 0.5 * (sx1 + sx2)
            cy = 0.5 * (sy1 + sy2)
            hw = 0.5 * (sx2 - sx1)
            hh = 0.5 * (sy2 - sy1)
            max_r = min(hw, hh)
            r_grid = sorted({float(np.clip(r_est + dr, 0.0, max_r)) for dr in (-8, -5, -3, -1.5, 0, 1.5, 3, 5, 8)} | {0.0, max_r})
            best_sdf = None
            for rc in r_grid:
                sdf_c = _sdf_rounded_box(xx, yy, cx, cy, hw, hh, rc, 0.0)
                m_c = sdf_c <= 0.0
                inter = float((m_c & sub_mask_b).sum())
                union = float((m_c | sub_mask_b).sum())
                iou_c = inter / max(1.0, union)
                if iou_c > best_iou:
                    best_iou = iou_c
                    best_r = rc
                    best_sdf = sdf_c
            if best_sdf is not None:
                sname = "capsule" if best_r >= max_r * 0.90 else ("rect" if best_r < 2.0 else "rounded_rect")
                # [v9.3.0 Art-Deco Concave-Notch SDF Candidate]
                # Test concave-notched rectangle (`Ren S02` Art-Deco gold-bordered emerald cards!)
                # Specifically compare IoU inside the 4 corner quadrants so convex SDF NEVER chops off notched corners!
                best_notch_sdf = None
                best_notch_iou = -1.0
                best_notch_r = 0.0
                max_nr = min(hw, hh) * 0.32
                if max_nr >= 6.0:
                    for nr in (6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 28.0, 32.0):
                        if nr > max_nr:
                            continue
                        sdf_n = _sdf_notched_box(xx, yy, cx, cy, hw, hh, nr)
                        m_n = sdf_n <= 0.0
                        iou_n = float((m_n & sub_mask_b).sum()) / max(1.0, float((m_n | sub_mask_b).sum()))
                        if iou_n > best_notch_iou:
                            best_notch_iou = iou_n
                            best_notch_r = nr
                            best_notch_sdf = sdf_n
                if best_notch_sdf is not None and best_notch_iou > best_iou + 0.002:
                    candidates.append(("notched_rect", best_notch_sdf, {"iou": best_notch_iou, "r": round(best_notch_r, 1), "box": [round(sx1, 1), round(sy1, 1), round(sx2, 1), round(sy2, 1)]}))
                else:
                    candidates.append((sname, best_sdf, {"iou": best_iou, "r": round(best_r, 1), "box": [round(sx1, 1), round(sy1, 1), round(sx2, 1), round(sy2, 1)]}))

    # Candidate 2: Rotated Rounded Rectangle (for tilted cards/parallelograms/polaroids)
    if abs(norm_ang) > 2.5 and rect_ext >= 0.84:
        # Ensure rw is horizontal-aligned dimension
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

    # Candidate 3: Circle / Ellipse (for circular badges, dials, hubs)
    if circularity >= 0.84 or (abs(bw_a - bh_a) / max(1, max(bw_a, bh_a)) <= 0.25 and rect_ext <= 0.84):
        cx_e = 0.5 * (bx1 + bx2)
        cy_e = 0.5 * (by1 + by2)
        rx_e = 0.5 * bw_a
        ry_e = 0.5 * bh_a
        sdf_e = _sdf_ellipse(xx, yy, cx_e, cy_e, rx_e, ry_e)
        m_e = sdf_e <= 0.0
        iou_e = float((m_e & sub_mask_b).sum()) / max(1.0, float((m_e | sub_mask_b).sum()))
        candidates.append(("ellipse", sdf_e, {"iou": iou_e, "rx": round(rx_e, 1), "ry": round(ry_e, 1)}))

    if not candidates:
        meta["reason"] = "no_candidate"
        return None, None, meta

    # Pick highest IoU candidate and verify acceptance gates
    candidates.sort(key=lambda c: c[2]["iou"], reverse=True)
    best_name, best_sdf, best_info = candidates[0]
    best_iou = float(best_info["iou"])

    # Measure edge gradient support along the analytic boundary ring |SDF| <= 2.4px
    ring = np.abs(best_sdf) <= 2.4
    edge_support = float((grad_mag[ring] >= 7.5).mean()) if int(ring.sum()) >= 20 else 0.0

    # For very soft frosted glass on bright background, allow slightly lower edge_support if IoU is ultra-high (>= 0.945)
    eff_min_iou = min_iou if not is_ui_hint else min(min_iou, 0.89)
    pass_edge = (edge_support >= min_edge_support) or (is_ui_hint and best_iou >= 0.935 and edge_support >= 0.30)

    meta.update({
        "shape": best_name,
        "iou": round(best_iou, 4),
        "edge_support": round(edge_support, 4),
        "details": best_info,
    })

    if best_iou < eff_min_iou or (not pass_edge):
        meta["reason"] = f"gate_reject(iou={best_iou:.3f},edge={edge_support:.3f})"
        return None, None, meta

    # [v9.3.0 Corner Discrepancy Guard] Even if overall IoU >= 0.90 on a huge card, reject convex rounded_rect
    # if the 4 corner quadrants disagree sharply (e.g. ornate Art-Deco corners or tabbed cards)!
    if best_name in ("rounded_rect", "rect", "capsule") and "box" in best_info:
        bx_s1, by_s1, bx_s2, by_s2 = best_info["box"]
        cw_q = max(12, int(round((bx_s2 - bx_s1) * 0.14)))
        ch_q = max(12, int(round((by_s2 - by_s1) * 0.18)))
        m_best = best_sdf <= 0.0
        corner_mismatches = 0
        for qx0, qx1 in ((max(0, int(bx_s1)), min(w, int(bx_s1) + cw_q)), (max(0, int(bx_s2) - cw_q), min(w, int(bx_s2) + 1))):
            for qy0, qy1 in ((max(0, int(by_s1)), min(h, int(by_s1) + ch_q)), (max(0, int(by_s2) - ch_q), min(h, int(by_s2) + 1))):
                if qx1 > qx0 + 4 and qy1 > qy0 + 4:
                    q_sdf = m_best[qy0:qy1, qx0:qx1]
                    q_sub = sub_mask_b[qy0:qy1, qx0:qx1]
                    q_iou = float((q_sdf & q_sub).sum()) / max(1.0, float((q_sdf | q_sub).sum()))
                    if q_iou < 0.78:
                        corner_mismatches += 1
        if corner_mismatches >= 2:
            meta["reason"] = f"corner_mismatch:{corner_mismatches}"
            return None, None, meta

    alpha_f = np.clip(0.5 - best_sdf / max(0.8, float(aa_width)), 0.0, 1.0).astype(np.float32)
    hard_mask = best_sdf <= 0.0
    meta["accepted"] = True
    return alpha_f, hard_mask, meta


# ---------------------------------------------------------------------------
# [v9.1 Surgical #3] Transparent-Glass-Only Multi-Circle Union SDF + Viterbi Contour Snap
# ---------------------------------------------------------------------------
def _fit_circle_kasa(pts_xy: np.ndarray) -> Optional[tuple[float, float, float]]:
    if len(pts_xy) < 12:
        return None
    x = pts_xy[:, 0].astype(np.float64)
    y = pts_xy[:, 1].astype(np.float64)
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = float(sol[0]), float(sol[1])
    r2 = float(sol[2] + cx * cx + cy * cy)
    if r2 <= 16.0 or not np.isfinite(r2):
        return None
    return cx, cy, float(np.sqrt(r2))


def fit_multi_circle_union_sdf(
    roi_rgb: np.ndarray,
    sub_mask_b: np.ndarray,
    *,
    min_iou: float = 0.88,
    aa_width: float = 1.25,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], dict[str, Any]]:
    """오직 투명 유리 원형 합집합 개체(`Ext S13` 3중 유리 렌즈 등) 전용 멀티-원 합집합 SDF 피팅."""
    h, w = sub_mask_b.shape[:2]
    meta: dict[str, Any] = {"accepted": False, "shape": "multi_circle_union"}
    if int(sub_mask_b.sum()) < 800 or h < 48 or w < 48:
        return None, None, meta

    cnts, _ = cv2.findContours(sub_mask_b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None, None, meta
    mc = max(cnts, key=cv2.contourArea)
    pts = mc.reshape(-1, 2).astype(np.float32)
    n = len(pts)
    if n < 90:
        return None, None, meta

    # Smooth contour slightly to locate concave cusps cleanly
    win = max(9, min(25, (n // 24) | 1))
    pad = win // 2
    pts_pad = np.vstack([pts[-pad:], pts, pts[:pad]])
    k_g = cv2.getGaussianKernel(win, win * 0.28).ravel()
    sx = np.convolve(pts_pad[:, 0], k_g, mode="valid")
    sy = np.convolve(pts_pad[:, 1], k_g, mode="valid")
    sp = np.column_stack([sx, sy])

    step = max(6, n // 45)
    v_prev = sp - np.roll(sp, step, axis=0)
    v_next = np.roll(sp, -step, axis=0) - sp
    cross = v_prev[:, 0] * v_next[:, 1] - v_prev[:, 1] * v_next[:, 0]
    dot = v_prev[:, 0] * v_next[:, 0] + v_prev[:, 1] * v_next[:, 1]
    turn = np.arctan2(cross, dot)
    # Find strong local concave peaks (opposite sign of dominant orientation)
    dom_sign = 1.0 if float(np.median(turn)) >= 0 else -1.0
    conc = -dom_sign * turn
    cusp_idxs: list[int] = []
    min_gap = max(18, n // 10)
    for idx in np.argsort(conc)[::-1]:
        if conc[idx] < 0.32:
            break
        if all(min((idx - c) % n, (c - idx) % n) >= min_gap for c in cusp_idxs):
            cusp_idxs.append(int(idx))
        if len(cusp_idxs) >= 6:
            break
    if len(cusp_idxs) < 2:
        return None, None, meta

    cusp_idxs.sort()
    circles: list[tuple[float, float, float]] = []
    for k in range(len(cusp_idxs)):
        i0 = cusp_idxs[k]
        i1 = cusp_idxs[(k + 1) % len(cusp_idxs)]
        seg = sp[i0:i1] if i1 > i0 else np.vstack([sp[i0:], sp[:i1]])
        if len(seg) < max(24, n // 14):
            continue
        trim = max(4, len(seg) // 8)
        arc = seg[trim:-trim] if len(seg) > 2 * trim + 12 else seg
        fit = _fit_circle_kasa(arc)
        if fit is None:
            continue
        cx, cy, rad = fit
        if rad < min(h, w) * 0.14 or rad > max(h, w) * 0.90:
            continue
        # Check residual tightness on the arc
        d_arc = np.abs(np.hypot(arc[:, 0] - cx, arc[:, 1] - cy) - rad)
        if float(np.percentile(d_arc, 85.0)) > max(6.5, rad * 0.06):
            continue
        # Merge near-duplicate concentric circles
        merged = False
        for ci, (ec, ey, er) in enumerate(circles):
            if np.hypot(cx - ec, cy - ey) < min(rad, er) * 0.22 and abs(rad - er) < min(rad, er) * 0.18:
                circles[ci] = (0.5 * (cx + ec), 0.5 * (cy + ey), 0.5 * (rad + er))
                merged = True
                break
        if not merged:
            circles.append((cx, cy, rad))

    if len(circles) < 2:
        return None, None, meta

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    union_sdf = np.full((h, w), 1e6, dtype=np.float32)
    for cx, cy, rad in circles:
        sdf_k = np.hypot(xx - cx, yy - cy) - rad
        union_sdf = np.minimum(union_sdf, sdf_k)

    hard = union_sdf <= 0.0
    inter = float((hard & sub_mask_b).sum())
    union = float((hard | sub_mask_b).sum())
    iou = inter / max(1.0, union)
    if iou < min_iou:
        meta["reason"] = f"low_iou:{iou:.3f}"
        return None, None, meta

    alpha_f = np.clip(0.5 - union_sdf / max(0.8, float(aa_width)), 0.0, 1.0).astype(np.float32)
    meta.update({"accepted": True, "iou": round(iou, 4), "n_circles": len(circles)})
    return alpha_f, hard, meta


def smooth_contour_viterbi_edge_snap(
    roi_rgb: np.ndarray,
    sub_mask_b: np.ndarray,
    *,
    search_rad: int = 4,
    aa_width: float = 1.25,
) -> tuple[np.ndarray, np.ndarray]:
    """오직 투명 유리 개체 전용: 원형 스무딩 + 법선 방향 Circular Viterbi DP 에지 스냅 + 2x SSAA."""
    h, w = sub_mask_b.shape[:2]
    cnts, _ = cv2.findContours(sub_mask_b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        base = cv2.GaussianBlur(sub_mask_b.astype(np.float32), (3, 3), 0.75)
        return np.clip(base, 0.0, 1.0), sub_mask_b.copy()

    mc = max(cnts, key=cv2.contourArea)
    pts = mc.reshape(-1, 2).astype(np.float32)
    n = len(pts)
    if n < 36:
        base = cv2.GaussianBlur(sub_mask_b.astype(np.float32), (3, 3), 0.75)
        return np.clip(base, 0.0, 1.0), sub_mask_b.copy()

    # Resample smoothly to ~240 contour points
    n_s = min(280, max(72, n // 3))
    idxs = np.linspace(0, n - 1, n_s, endpoint=False).astype(int)
    sp = pts[idxs]

    # Periodic Gaussian smoothing to remove 256x256 SAM2 stair-stepping
    win = 7
    pad = win // 2
    sp_pad = np.vstack([sp[-pad:], sp, sp[:pad]])
    k_g = cv2.getGaussianKernel(win, 1.8).ravel()
    sx = np.convolve(sp_pad[:, 0], k_g, mode="valid")
    sy = np.convolve(sp_pad[:, 1], k_g, mode="valid")
    sp = np.column_stack([sx, sy])

    # Compute unit outward normals
    tang = np.roll(sp, -1, axis=0) - np.roll(sp, 1, axis=0)
    t_len = np.maximum(1e-4, np.hypot(tang[:, 0], tang[:, 1]))
    nx = tang[:, 1] / t_len
    ny = -tang[:, 0] / t_len

    grad = _compute_lab_grad_mag(roi_rgb)
    offsets = np.arange(-search_rad, search_rad + 1, dtype=np.float32)
    K = len(offsets)
    cost = np.zeros((n_s, K), dtype=np.float32)
    for ki, d in enumerate(offsets):
        px = np.clip(np.round(sp[:, 0] + nx * d).astype(int), 0, w - 1)
        py = np.clip(np.round(sp[:, 1] + ny * d).astype(int), 0, h - 1)
        g_val = grad[py, px]
        cost[:, ki] = -np.minimum(g_val, 24.0) + 0.55 * (d * d)

    # Viterbi DP with strong smoothness penalty (prevents jagged jumps!)
    dp = np.zeros((n_s, K), dtype=np.float32)
    ptr = np.zeros((n_s, K), dtype=np.int32)
    dp[0] = cost[0]
    pen = 2.6 * ((offsets[:, None] - offsets[None, :]) ** 2)
    for i in range(1, n_s):
        tot = dp[i - 1][:, None] + pen
        ptr[i] = np.argmin(tot, axis=0)
        dp[i] = cost[i] + tot[ptr[i], np.arange(K)]

    best_k = np.zeros(n_s, dtype=np.int32)
    best_k[-1] = int(np.argmin(dp[-1]))
    for i in range(n_s - 2, -1, -1):
        best_k[i] = ptr[i + 1, best_k[i + 1]]

    snapped = sp + np.column_stack([nx, ny]) * offsets[best_k][:, None]
    # Rasterize at 2x supersampling for crisp sub-pixel AA!
    poly2 = np.round(snapped * 2.0).astype(np.int32).reshape(-1, 1, 2)
    hi = np.zeros((h * 2, w * 2), dtype=np.uint8)
    cv2.fillPoly(hi, [poly2], 255)
    alpha_f = cv2.resize(hi.astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_AREA)
    alpha_f = np.clip(cv2.GaussianBlur(alpha_f, (3, 3), 0.45), 0.0, 1.0)
    hard = alpha_f >= 0.5
    return alpha_f.astype(np.float32), hard

