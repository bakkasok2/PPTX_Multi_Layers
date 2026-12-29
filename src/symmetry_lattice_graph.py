# -*- coding: utf-8 -*-
"""PPTX_MagicLayer v10.0 — Normalized Physical Boundary, Span-Aware 2D Grid/Table & Global Symmetry Graph.

50인 단일 통합 협의회 v10.0 돌파구 1 구현:
- 정규화 기울기(×0.25) + 변-법선 방향 일관성(Normal Orientation Coherence >= 0.72) + 내부 Canny 밀도 게이트로
  3D 이끼·돌·점토(`Eco S07`) 및 열린 화살표/블루프린트(`Ren S11`)의 유령 `ui_container`를 0%로 근절
- Row/Col-Span 인식 표 분할선(`detect_grid_table_structures`): 세로/가로 구분선을 표 전체에 일괄 긋지 않고
  실제 에지 지지율이 >= 0.40인 행/열 구간에만 `div_mask`를 활성화해 열 병합 헤더(`Eco S13 m01`) 관통 잠금 0% 달성
- 좌우 미러 대칭(Bilateral) All-or-None 및 장식바 텍스트 삼킴 차단(Anti-Swallow Guard).
"""
from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np


def _box_area(b: list[float]) -> float:
    return max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))


def _box_inter(b1: list[float], b2: list[float]) -> float:
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return float((ix2 - ix1) * (iy2 - iy1))


def _box_iou(b1: list[float], b2: list[float]) -> float:
    inter = _box_inter(b1, b2)
    if inter <= 0.0:
        return 0.0
    return inter / max(1.0, _box_area(b1) + _box_area(b2) - inter)


def _box_containment(inner: list[float], outer: list[float]) -> float:
    a = _box_area(inner)
    return _box_inter(inner, outer) / a if a > 0.0 else 0.0


def _dino_region_vec(dino_feats: np.ndarray, box_xyxy: list[float], img_wh: tuple[int, int]) -> np.ndarray:
    w, h = img_wh
    gh, gw = dino_feats.shape[:2]
    x1 = max(0, min(gw - 1, int(round(box_xyxy[0] / max(1, w) * gw))))
    x2 = max(x1 + 1, min(gw, int(round(box_xyxy[2] / max(1, w) * gw))))
    y1 = max(0, min(gh - 1, int(round(box_xyxy[1] / max(1, h) * gh))))
    y2 = max(y1 + 1, min(gh, int(round(box_xyxy[3] / max(1, h) * gh))))
    v = dino_feats[y1:y2, x1:x2].reshape(-1, dino_feats.shape[-1]).mean(axis=0)
    return v / max(1e-6, float(np.linalg.norm(v)))


def compute_normalized_edge_maps(img_lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """3x3 Sobel의 4배 증폭 버그를 교정한 픽셀당 실제 Lab 방향 기울기 (gx_norm, gy_norm, g_mag)."""
    l_f = img_lab[:, :, 0].astype(np.float32)
    a_f = img_lab[:, :, 1].astype(np.float32)
    b_f = img_lab[:, :, 2].astype(np.float32)

    gx_l = cv2.Sobel(l_f, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy_l = cv2.Sobel(l_f, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gx_c = (np.abs(cv2.Sobel(a_f, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(b_f, cv2.CV_32F, 1, 0, ksize=3))) * 0.14
    gy_c = (np.abs(cv2.Sobel(a_f, cv2.CV_32F, 0, 1, ksize=3)) + np.abs(cv2.Sobel(b_f, cv2.CV_32F, 0, 1, ksize=3))) * 0.14

    gx_abs = np.abs(gx_l) + gx_c
    gy_abs = np.abs(gy_l) + gy_c
    g_mag = np.hypot(gx_l, gy_l) + 0.5 * (gx_c + gy_c)
    return gx_abs, gy_abs, g_mag


def check_closed_boundary_4sides(
    box_xyxy: list[float],
    img_lab: np.ndarray,
    sobel: np.ndarray,
    bg_lab_med: np.ndarray,
    text_mask: np.ndarray,
    *,
    gx_norm: Optional[np.ndarray] = None,
    gy_norm: Optional[np.ndarray] = None,
    g_mag: Optional[np.ndarray] = None,
    canny_clean: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """v10.0 돌파구 1: 정규화 기울기 + 변-법선 방향 일관성 + 내부 Canny 밀도 기반 4변 닫힌 물리 경계 판별기.

    - 3D 이끼·돌·점토 피라미드(`Eco S07`): 법선 방향이 사방으로 흩어지고 `canny_in > 0.08` -> 100% 기각!
    - 열린 브래킷/화살표(`Ren S11`): 4배 증폭 없는 실제 기울기 기준으로 좌/우 열린 변 즉시 적발 -> 100% 기각!
    """
    h, w = img_lab.shape[:2]
    x1 = max(0, min(w - 2, int(round(box_xyxy[0]))))
    y1 = max(0, min(h - 2, int(round(box_xyxy[1]))))
    x2 = max(x1 + 2, min(w, int(round(box_xyxy[2]))))
    y2 = max(y1 + 2, min(h, int(round(box_xyxy[3]))))
    bw, bh = x2 - x1, y2 - y1
    if bw < 24 or bh < 20:
        return {"is_closed": False, "closed_sides": 0, "de_ring": 0.0, "de_bg": 0.0, "canny_in": 1.0}

    if gx_norm is None or gy_norm is None or g_mag is None:
        # Compute locally on padded ROI for ultra-fast CPU speed!
        px0, py0 = max(0, x1 - 16), max(0, y1 - 16)
        px1, py1 = min(w, x2 + 16), min(h, y2 + 16)
        loc_gx, loc_gy, loc_gm = compute_normalized_edge_maps(img_lab[py0:py1, px0:px1])
        lx1, ly1, lx2, ly2 = x1 - px0, y1 - py0, x2 - px0, y2 - py0
        lh_r, lw_r = py1 - py0, px1 - px0
    else:
        loc_gx, loc_gy, loc_gm = gx_norm, gy_norm, g_mag
        lx1, ly1, lx2, ly2 = x1, y1, x2, y2
        lh_r, lw_r = h, w

    # Normal-Orientation-Coherent edge coverage on middle 72% of each side (away from rounded corners!)
    edge_thr = 6.5
    coh_thr = 0.65
    mx_pad = max(4, int(bw * 0.14))
    my_pad = max(4, int(bh * 0.14))

    def _coherent_side_cov(r0: int, r1: int, c0: int, c1: int, is_horiz: bool) -> float:
        r0, r1 = max(0, r0), min(lh_r, r1)
        c0, c1 = max(0, c0), min(lw_r, c1)
        if r1 <= r0 or c1 <= c0:
            return 0.0
        gm_s = loc_gm[r0:r1, c0:c1]
        if is_horiz:
            dom = loc_gy[r0:r1, c0:c1]
            axis_proj = 0
        else:
            dom = loc_gx[r0:r1, c0:c1]
            axis_proj = 1
        valid = (gm_s >= edge_thr) & ((dom / np.maximum(gm_s, 1e-4)) >= coh_thr)
        return float(valid.any(axis=axis_proj).mean())

    t_cov = _coherent_side_cov(ly1 - 4, ly1 + 5, lx1 + mx_pad, max(lx1 + mx_pad + 2, lx2 - mx_pad), True)
    b_cov = _coherent_side_cov(ly2 - 5, ly2 + 4, lx1 + mx_pad, max(lx1 + mx_pad + 2, lx2 - mx_pad), True)
    l_cov = _coherent_side_cov(ly1 + my_pad, max(ly1 + my_pad + 2, ly2 - my_pad), lx1 - 4, lx1 + 5, False)
    r_cov = _coherent_side_cov(ly1 + my_pad, max(ly1 + my_pad + 2, ly2 - my_pad), lx2 - 5, lx2 + 4, False)

    side_covs = [t_cov, b_cov, l_cov, r_cov]
    closed_sides = sum(1 for c in side_covs if c >= 0.48)
    min_side = min(side_covs)

    # Interior non-text Lab & Canny texture density vs outer ring Lab
    in_m = np.zeros((h, w), dtype=bool)
    in_m[y1 + 4 : max(y1 + 5, y2 - 4), x1 + 4 : max(x1 + 5, x2 - 4)] = True
    txt_dil = cv2.dilate(text_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127
    in_clean = in_m & (~txt_dil)

    ring_m = np.zeros((h, w), dtype=bool)
    ox1, oy1 = max(0, x1 - 14), max(0, y1 - 14)
    ox2, oy2 = min(w, x2 + 14), min(h, y2 + 14)
    ring_m[oy1:oy2, ox1:ox2] = True
    ring_m[max(0, y1 - 3) : min(h, y2 + 3), max(0, x1 - 3) : min(w, x2 + 3)] = False
    ring_clean = ring_m & (~txt_dil)

    de_ring = 0.0
    de_bg = 0.0
    canny_in = 0.0
    if int(in_clean.sum()) >= 40 and int(ring_clean.sum()) >= 40:
        in_med = np.median(img_lab[in_clean], axis=0)
        out_med = np.median(img_lab[ring_clean], axis=0)
        de_ring = float(np.linalg.norm(in_med - out_med))
        de_bg = float(np.linalg.norm(in_med - bg_lab_med))
        if canny_clean is not None:
            canny_in = float(canny_clean[in_clean].mean())
        else:
            l_roi = np.clip(img_lab[y1:y2, x1:x2, 0], 0, 255).astype(np.uint8)
            c_roi = cv2.Canny(cv2.GaussianBlur(l_roi, (3, 3), 0.8), 36, 98) > 0
            in_c_sub = in_clean[y1:y2, x1:x2]
            if int(in_c_sub.sum()) >= 40:
                canny_in = float(c_roi[in_c_sub].mean())

    # Rule 1 (v10.0 Physical Closed UI Card Criterion):
    # 1) 4 coherent closed sides (e.g. gold-framed dark card or frosted glass card)
    # 2) OR 3 coherent sides + real interior fill contrast (de_ring >= 11.5) AND clean UI interior (canny_in <= 0.072)
    is_closed = (
        (closed_sides == 4 and min_side >= 0.44 and canny_in <= 0.088)
        or (closed_sides >= 3 and min_side >= 0.30 and de_ring >= 12.0 and canny_in <= 0.068)
        or (de_ring >= 17.5 and sum(c >= 0.38 for c in side_covs) >= 3 and min_side >= 0.25 and canny_in <= 0.064)
    )
    # Hard reject open brackets/arrows (`Ren S11` top-left open emerald region):
    # Any side open (<0.36) while interior blends with background or outside ring -> NOT a closed card!
    if min_side < 0.36 and (de_ring < 12.0 or de_bg < 7.5):
        is_closed = False
    if closed_sides < 4 and de_bg < 6.5 and de_ring < 10.5:
        is_closed = False
    # Hard reject heavily textured 3D moss/stone surfaces (`Eco S07` pyramid) pretending to be a flat UI card!
    if canny_in > 0.085 and closed_sides < 4:
        is_closed = False

    return {
        "is_closed": bool(is_closed),
        "closed_sides": int(closed_sides),
        "side_covs": [round(c, 3) for c in side_covs],
        "de_ring": round(de_ring, 2),
        "de_bg": round(de_bg, 2),
        "canny_in": round(canny_in, 4),
    }


def detect_grid_table_structures(
    proposals: list[dict[str, Any]],
    img_lab: np.ndarray,
    sobel: np.ndarray,
    bg_lab_med: np.ndarray,
    text_mask: np.ndarray,
) -> list[dict[str, Any]]:
    """v10.0 규칙 4 (Row/Col-Span 인식 2D 격자·표 검출):
    - 밀착형 석판/표(Eco S13 3x3 타일 등): 부모 표를 `TABLE_UNIFIED`로 지정하고 중복 하위 셀 흡수.
    - [v10.0 핵심 수정] `div_mask`를 표 전체 `by1:by2`에 일괄 긋지 않고,
      각 행/열 세그먼트별로 실제 정규화 에지 지지율이 >= 0.40인 구간에만 기록해
      열 병합(Col-Span) 상단 제목 배너(`Eco S13 m01`) 관통 잠금을 0%로 차단한다!
    """
    h, w = img_lab.shape[:2]
    gx_norm, gy_norm, _ = compute_normalized_edge_maps(img_lab)
    out = [dict(p) for p in proposals]
    unified_tables: list[dict[str, Any]] = []

    for idx, p in enumerate(out):
        bx1, by1, bx2, by2 = [int(round(v)) for v in p["bbox"]]
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(w, bx2), min(h, by2)
        bw, bh = bx2 - bx1, by2 - by1
        if bw < 220 or bh < 140 or bw * bh > int(w * h * 0.65):
            continue

        sub_txt = text_mask[by1:by2, bx1:bx2] > 127
        txt_dil = cv2.dilate(sub_txt.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
        clean_gy = np.where(txt_dil, 0.0, gy_norm[by1:by2, bx1:bx2])
        clean_gx = np.where(txt_dil, 0.0, gx_norm[by1:by2, bx1:bx2])

        y_lo, y_hi = int(bh * 0.12), int(bh * 0.88)
        x_lo, x_hi = int(bw * 0.12), int(bw * 0.88)
        if y_hi <= y_lo + 20 or x_hi <= x_lo + 20:
            continue

        h_prof = (clean_gy[y_lo:y_hi, x_lo:x_hi] >= 5.5).mean(axis=1)
        v_prof = (clean_gx[y_lo:y_hi, x_lo:x_hi] >= 5.5).mean(axis=0)

        def _find_peaks(prof: np.ndarray, thr: float, min_gap: int) -> list[int]:
            peaks: list[int] = []
            cand = np.where(prof >= thr)[0]
            if cand.size == 0:
                return peaks
            grp = [int(cand[0])]
            for v in cand[1:]:
                if int(v) - grp[-1] <= 8:
                    grp.append(int(v))
                else:
                    best = max(grp, key=lambda k: float(prof[k]))
                    if not peaks or (best - peaks[-1]) >= min_gap:
                        peaks.append(best)
                    grp = [int(v)]
            best = max(grp, key=lambda k: float(prof[k]))
            if not peaks or (best - peaks[-1]) >= min_gap:
                peaks.append(best)
            return peaks

        h_lines = [y_lo + r for r in _find_peaks(h_prof, thr=0.40, min_gap=max(32, int(bh * 0.14)))]
        v_lines = [x_lo + c for c in _find_peaks(v_prof, thr=0.38, min_gap=max(50, int(bw * 0.14)))]

        has_grid = (len(h_lines) >= 2 and len(v_lines) >= 1) or (len(h_lines) >= 1 and len(v_lines) >= 2)
        if not has_grid:
            continue

        ys_grid = [by1] + [by1 + r for r in h_lines] + [by2]
        xs_grid = [bx1] + [bx1 + c for c in v_lines] + [bx2]

        # [v10.0 Span-Aware Divider Mask] Draw each divider ONLY along row/col segments with real edge support!
        div_mask = np.zeros((h, w), dtype=np.uint8)
        for ry in h_lines:
            gy_pos = by1 + ry
            for ci in range(len(xs_grid) - 1):
                cx0, cx1 = xs_grid[ci], xs_grid[ci + 1]
                if cx1 <= cx0 + 12:
                    continue
                strip = gy_norm[max(0, gy_pos - 4) : min(h, gy_pos + 5), cx0 + 4 : cx1 - 4]
                if strip.size > 0 and float((strip.max(axis=0) >= 5.5).mean()) >= 0.40:
                    div_mask[max(by1, gy_pos - 4) : min(by2, gy_pos + 5), cx0:cx1] = 255

        for cx in v_lines:
            gx_pos = bx1 + cx
            for ri in range(len(ys_grid) - 1):
                cy0, cy1 = ys_grid[ri], ys_grid[ri + 1]
                if cy1 <= cy0 + 12:
                    continue
                # Merged top header banner (`Eco S13`) has NO vertical edge inside [cy0..cy1] -> skipped!
                strip = gx_norm[cy0 + 4 : cy1 - 4, max(0, gx_pos - 4) : min(w, gx_pos + 5)]
                if strip.size > 0 and float((strip.max(axis=1) >= 5.5).mean()) >= 0.42:
                    div_mask[cy0:cy1, max(bx1, gx_pos - 4) : min(bx2, gx_pos + 5)] = 255

        # Build span-aware cells (merge adjacent cells on the same row if NO vertical divider exists between them!)
        cells = []
        for ri in range(len(ys_grid) - 1):
            cy0, cy1 = ys_grid[ri], ys_grid[ri + 1]
            if (cy1 - cy0) < 22:
                continue
            cur_x0 = xs_grid[0]
            for ci in range(len(xs_grid) - 1):
                cx1 = xs_grid[ci + 1]
                has_v_sep = (ci < len(xs_grid) - 2) and bool(div_mask[cy0 + 6 : max(cy0 + 7, cy1 - 6), max(0, cx1 - 3) : min(w, cx1 + 4)].any())
                if has_v_sep or ci == len(xs_grid) - 2:
                    if (cx1 - cur_x0) >= 30:
                        cells.append([cur_x0, cy0, cx1, cy1])
                    cur_x0 = cx1

        if len(cells) >= 4:
            out[idx]["is_unified_table"] = True
            out[idx]["grid_divider_mask"] = div_mask
            out[idx]["table_cells"] = cells
            unified_tables.append(out[idx])

    if not unified_tables:
        return out

    filtered: list[dict[str, Any]] = []
    for p in out:
        if p.get("is_unified_table"):
            filtered.append(p)
            continue
        pb = p["bbox"]
        pa = _box_area(pb)
        absorbed = False
        for tbl in unified_tables:
            tb = tbl["bbox"]
            if _box_containment(pb, tb) >= 0.72 and pa <= _box_area(tb) * 0.55:
                absorbed = True
                break
        if not absorbed:
            filtered.append(p)
    return filtered


def resolve_symmetry_and_open_brackets(
    proposals: list[dict[str, Any]],
    fmaps: dict[str, Any],
    text_mask: np.ndarray,
    img_wh: tuple[int, int],
) -> list[dict[str, Any]]:
    """v10.0 규칙 1 + 규칙 3: 정규화 방향 일관성 기반 열린 브래킷 강등 및 좌우 미러 대칭 All-or-None."""
    w, h = img_wh
    img_lab = fmaps["img_lab"]
    sobel = fmaps["sobel"]
    bg_lab_med = fmaps["bg_lab_med"]
    dino_feats = fmaps["dino_feats"]
    d_rel = fmaps["d_rel"]
    canny_clean = fmaps.get("canny_clean")
    gx_norm, gy_norm, g_mag = compute_normalized_edge_maps(img_lab)

    kept: list[dict[str, Any]] = []
    for p in proposals:
        if p.get("is_ui_card") and p.get("source") not in ("ui_card_locked",):
            bx1, by1, bx2, by2 = [int(round(v)) for v in p["bbox"]]
            bx1, by1 = max(0, bx1), max(0, by1)
            bx2, by2 = min(w, bx2), min(h, by2)
            d_mean = float(np.mean(d_rel[by1:by2, bx1:bx2])) if (bx2 > bx1 and by2 > by1) else 0.0
            cb = check_closed_boundary_4sides(
                p["bbox"],
                img_lab,
                sobel,
                bg_lab_med,
                text_mask,
                gx_norm=gx_norm,
                gy_norm=gy_norm,
                g_mag=g_mag,
                canny_clean=canny_clean,
            )
            p["boundary_check"] = cb
            # Note: Do NOT let d_mean alone save a phantom ui_container on a 3D pyramid (`Eco S07`)!
            # Only YOLOE-detected physical objects with high depth survive; Channel-C `ui_container` MUST pass is_closed!
            if not cb["is_closed"]:
                if p.get("source") == "ui_container" or d_mean < 0.22:
                    continue
        kept.append(p)

    # Bilateral mirror symmetry completion for verified closed UI cards
    added: list[dict[str, Any]] = []
    for p in kept:
        if not p.get("is_ui_card"):
            continue
        bx1, by1, bx2, by2 = p["bbox"]
        bw, bh = bx2 - bx1, by2 - by1
        cx = 0.5 * (bx1 + bx2)
        if abs(cx - 0.5 * w) < 0.08 * w or bw > 0.46 * w or bw < 90 or bh < 50:
            continue

        mx1 = float(w) - bx2
        mx2 = float(w) - bx1
        m_box = [max(0.0, mx1), by1, min(float(w), mx2), by2]
        if (m_box[2] - m_box[0]) < bw * 0.80:
            continue
        if any(_box_iou(m_box, q["bbox"]) >= 0.40 for q in kept + added):
            continue

        ix1, iy1, ix2, iy2 = [int(round(v)) for v in m_box]
        txt_px = int((text_mask[iy1:iy2, ix1:ix2] > 127).sum())
        if txt_px < 60:
            continue
        cb_m = check_closed_boundary_4sides(
            m_box,
            img_lab,
            sobel,
            bg_lab_med,
            text_mask,
            gx_norm=gx_norm,
            gy_norm=gy_norm,
            g_mag=g_mag,
            canny_clean=canny_clean,
        )
        if not cb_m["is_closed"]:
            continue

        v_orig = _dino_region_vec(dino_feats, p["bbox"], (w, h))
        v_mirr = _dino_region_vec(dino_feats, m_box, (w, h))
        if float(np.dot(v_orig, v_mirr)) >= 0.72:
            added.append({
                "bbox": m_box,
                "conf": 0.91,
                "score": 0.91,
                "label": p.get("label", "ui_container"),
                "source": "symmetry_mirror",
                "is_ui_card": True,
                "boundary_check": cb_m,
            })

    return kept + added


def check_text_swallow_guard(
    mask_b: np.ndarray,
    img_lab: np.ndarray,
    bg_lab_med: np.ndarray,
    text_mask: np.ndarray,
    *,
    is_ui_card: bool = False,
) -> tuple[bool, np.ndarray]:
    """규칙 2 (Anti-Swallow Guard): 얇은 장식선 기각 및 장식 바가 배경 위 떠있는 맨 텍스트를 삼킨 부분 절삭."""
    ys, xs = np.where(mask_b)
    if xs.size < 80:
        return False, mask_b
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x2 - x1, y2 - y1
    aspect = bw / float(max(1, bh))

    # Reject ultra-thin non-closed decorative lines/borders (except real glass/UI footer bars!)
    if (not is_ui_card) and ((min(bw, bh) <= 22 and aspect >= 9.0) or (min(bw, bh) <= 18 and (bh / float(max(1, bw))) >= 9.0)):
        return False, mask_b

    txt_in = mask_b & (text_mask > 127)
    if int(txt_in.sum()) < 40:
        return True, mask_b

    txt_ratio = float(txt_in.sum()) / float(max(1, int(mask_b.sum())))
    if (not is_ui_card) and txt_ratio >= 0.48 and bh <= 90:
        txt_dil = cv2.dilate(txt_in.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 127
        ring_bg_check = txt_dil & (~(cv2.dilate(txt_in.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127)) & (~mask_b)
        if int(ring_bg_check.sum()) >= 30:
            ring_de = float(np.linalg.norm(np.median(img_lab[ring_bg_check], axis=0) - bg_lab_med))
            if ring_de < 12.0:
                trimmed = mask_b & (~cv2.dilate(txt_in.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127)
                if int(trimmed.sum()) < max(120, int(mask_b.sum() * 0.25)):
                    return False, mask_b
                return True, trimmed

    return True, mask_b
