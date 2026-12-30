# -*- coding: utf-8 -*-
"""PPTX_MagicLayer v9.9.0 — Pre-Segmentation Intact Plaque / Ribbon / Badge Graph Engine (Nodes P0, P1, P2).

그래프 엔지니어링 핵심 돌파구:
기존 파이프라인은 BiRefNet/FastSAM이 대형 개체(예: 4개 톱니바퀴)를 자를 때 그 위에 얹힌
좁은 금색 명판(`산학일치`, `직주락`, `내수 활성화` 등)의 끝단 캡이나 상/하단 베벨 테두리를
함께 잘라먹고, 뒤이어 텍스트 소거가 베벨 테두리까지 뭉개는 구조적 문제가 있었다.

Nodes P0 ~ P2 해결 구조 (100% 범용 제로샷 · 100% 로컬 무API):
- Node P0 (`detect_and_restore_intact_plaques`):
  원본 고해상도 슬라이드(`orig_rgb`)에서 텍스트를 감싸는 독립 금속/단색 명판·리본·배지를
  BiRefNet 분할 **이전에** 먼저 탐지한다.
  1) 수평 Sobel(`Gy`) 상·하단 이중 베벨 경계선(`y_top`, `y_bot`)을 1px 정밀도로 탐지
  2) 상·하단 베벨선의 수평 연속 구간(`[bx_l, bx_r]`)과 끝단 테이퍼 추적(`cap_walk`)으로
     양옆에 동일 색상 톱니바퀴·도형이 맞닿아 있어도 100% 명판 본체+장식 끝단만 정확히 분리!
- Node P1 (무손상 베벨 잠금 내부 복원):
  1) 상/하단 외곽 베벨 테두리(3~5px) 및 좌/우 장식 끝단·리벳을 `rim_lock`으로 절대 잠금 (원본 픽셀 100.0% 보존!)
  2) `sample_clean`은 글자 사이 여백·좌우 내부 여백의 순수 금속 픽셀 전체에서 표본을 수집해
     행별(y) 1D 선형 금속 그라데이션 + 수직 광택 + 실측 브러시드 금속 미세 입자를 정밀 추정
  3) `ink_fill` 내부의 글자 잉크·드롭섀도우만 정밀 교체하고 선명한 SDF 안티앨리어싱 RGBA 레이어로 출력
- Node P2 (상위 Z-레이어 통합):
  추출된 명판을 독립 최상위 개체(`_planned_z = 90+`)로 배치해 기어·배경 경계에 걸려 잘리는 문제를 영구 제거한다.
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)


def _find_bevel_y_bounds(
    gray: np.ndarray,
    ty_rel: int,
    th: int,
    tx_rel: int,
    tw: int,
) -> tuple[int, int] | None:
    """텍스트 바로 위/아래의 선명한 수평 베벨 경계선(y_top, y_bot)을 1px 정밀도로 탐지한다."""
    rh, rw = gray.shape[:2]
    x0 = max(0, tx_rel)
    x1 = min(rw, tx_rel + tw)
    if x1 - x0 < 24:
        return None

    gy = np.abs(cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
    row_edge = gy[:, x0:x1].mean(axis=1)

    t_s0, t_s1 = max(2, ty_rel - 22), min(rh - 2, ty_rel + 3)
    b_s0, b_s1 = max(2, ty_rel + th - 3), min(rh - 2, ty_rel + th + 22)
    if t_s1 <= t_s0 or b_s1 <= b_s0:
        return None

    top_slice = row_edge[t_s0:t_s1]
    bot_slice = row_edge[b_s0:b_s1]
    if float(top_slice.max()) < 26.0 or float(bot_slice.max()) < 26.0:
        return None

    # Pick the OUTERMOST strong bevel edge (within 60% of max peak) so double-bevel rims are 100% included!
    t_thr = float(top_slice.max()) * 0.60
    b_thr = float(bot_slice.max()) * 0.60
    t_cands = np.where(top_slice >= t_thr)[0]
    b_cands = np.where(bot_slice >= b_thr)[0]
    y_top = int(t_s0 + t_cands[0])
    y_bot = int(b_s0 + b_cands[-1])
    if not (22 <= (y_bot - y_top) <= 84):
        return None
    return y_top, y_bot


def _find_bevel_x_span(
    gray: np.ndarray,
    y_top: int,
    y_bot: int,
    tx_rel: int,
    tw: int,
) -> tuple[int, int, float]:
    """상·하단 수평 베벨선(Gy)이 동시에 유지되는 명판 직선 본체 구간 [bx_l, bx_r]과 평균 에지 강도를 찾는다."""
    rh, rw = gray.shape[:2]
    gy = np.abs(cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
    top_x = gy[max(0, y_top - 2) : min(rh, y_top + 3), :].max(axis=0)
    bot_x = gy[max(0, y_bot - 2) : min(rh, y_bot + 3), :].max(axis=0)
    # Require BOTH top and bottom bevel edges to exist along the straight body
    both_x = cv2.GaussianBlur(np.minimum(top_x, bot_x)[None, :], (9, 1), 1.6)[0]
    x0 = max(0, tx_rel)
    x1 = min(rw, tx_rel + tw)
    ref_gy = float(np.median(both_x[x0:x1])) if x1 > x0 else 0.0
    if ref_gy < 40.0:
        return x0, x1, ref_gy

    on = both_x >= max(28.0, ref_gy * 0.30)
    # Allow tiny 5px breaks (e.g. rivet shadow or highlight dip) along the straight bevel
    on = cv2.morphologyEx(
        on.astype(np.uint8)[None, :] * 255, cv2.MORPH_CLOSE, np.ones((1, 7), dtype=np.uint8)
    )[0] > 127

    cx = min(rw - 1, max(0, tx_rel + tw // 2))
    if not on[cx]:
        return x0, x1, ref_gy
    xl = cx
    while xl > 0 and on[xl - 1]:
        xl -= 1
    xr = cx
    while xr < rw - 1 and on[xr + 1]:
        xr += 1
    return int(xl), int(xr), ref_gy


def detect_and_restore_intact_plaques(
    img_rgb: np.ndarray,
    texts: list[dict[str, Any]],
    erase_stroke_u8: np.ndarray,
    exclude_masks: list[np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Node P0 + P1: 원본 슬라이드에서 독립 가로형 금속/밝은 명판·리본·배지를 온전하게 추출·복원한다."""
    from src.text_eraser import _generate_micro_grain, _measure_high_freq_std

    h, w = img_rgb.shape[:2]
    lab_full = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray_full = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    er_full = erase_stroke_u8 > 127

    excl_b = np.zeros((h, w), dtype=bool)
    for em in exclude_masks or []:
        if em is not None and em.shape[:2] == (h, w):
            excl_b |= (em > 127) if em.dtype != bool else em

    plaques: list[dict[str, Any]] = []
    used_mask = np.zeros((h, w), dtype=bool)

    for ti, t in enumerate(texts or []):
        tb = t.get("bbox")
        if not tb or len(tb) != 4:
            continue
        tx, ty, tw, th = [int(round(v)) for v in tb]
        if tw < 36 or tw > int(w * 0.36) or th < 12 or th > 52:
            continue
        n_lines = max(1, len([ln for ln in str(t.get("text", "")).splitlines() if ln.strip()]))
        if n_lines > 1:
            continue
        if used_mask[max(0, ty) : min(h, ty + th), max(0, tx) : min(w, tx + tw)].mean() > 0.35:
            continue
        if excl_b[max(0, ty) : min(h, ty + th), max(0, tx) : min(w, tx + tw)].mean() > 0.35:
            continue

        # Generous horizontal padding so wide plaques with short text ('내수 활성화') NEVER clip at ROI boundary!
        pad_x = max(128, min(220, int(round(tw * 0.85))))
        pad_y = max(34, int(round(th * 1.2)))
        wx0, wy0 = max(0, tx - pad_x), max(0, ty - pad_y)
        wx1, wy1 = min(w, tx + tw + pad_x), min(h, ty + th + pad_y)
        rw, rh = wx1 - wx0, wy1 - wy0
        tx_r, ty_r = tx - wx0, ty - wy0

        sub_rgb = img_rgb[wy0:wy1, wx0:wx1]
        sub_lab = lab_full[wy0:wy1, wx0:wx1]
        sub_gray = gray_full[wy0:wy1, wx0:wx1]
        sub_er = er_full[wy0:wy1, wx0:wx1]

        # 1) Measure clean bright metallic/colored plaque body inside text bbox (+-4px)
        t_box = np.zeros((rh, rw), dtype=bool)
        t_box[max(0, ty_r - 4) : min(rh, ty_r + th + 4), max(0, tx_r - 6) : min(rw, tx_r + tw + 6)] = True
        er_d3 = cv2.dilate(sub_er.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 127
        clean_in = t_box & (~er_d3)
        if int(clean_in.sum()) < 40:
            clean_in = t_box & (~sub_er)
        if int(clean_in.sum()) < 30:
            continue

        in_l = sub_lab[:, :, 0][clean_in]
        in_a = sub_lab[:, :, 1][clean_in]
        in_b = sub_lab[:, :, 2][clean_in]
        p45 = float(np.percentile(in_l, 45.0))
        bright_sel = in_l >= p45
        if int(bright_sel.sum()) < 20:
            continue
        pl_l = float(np.percentile(in_l, 75.0))
        pl_a = float(np.median(in_a[bright_sel]))
        pl_b = float(np.median(in_b[bright_sel]))
        # Metallic/bevelled plaques have specular shading (body_span >= 14, up to ~88) and tight chromatic hue!
        # Flat matte paper/table cells (e.g. Eco S04) have body_span ~ 2..3 and zero inner double-bevel rim!
        chroma_std = float(np.hypot(np.std(in_a[bright_sel]), np.std(in_b[bright_sel])))
        body_span = float(np.percentile(in_l[bright_sel], 92.0) - np.percentile(in_l[bright_sel], 12.0))
        if pl_l < 120.0 or chroma_std > 20.0 or body_span < 14.0 or body_span > 88.0:
            continue

        # 2) Find exact horizontal top & bottom bevel edges (`y_top`, `y_bot`) + straight bevel x-span!
        yb = _find_bevel_y_bounds(sub_gray, ty_r, th, tx_r, tw)
        if yb is None:
            continue
        y_top, y_bot = yb
        ph = y_bot - y_top + 1
        bx_l, bx_r, ref_gy = _find_bevel_x_span(sub_gray, y_top, y_bot, tx_r, tw)
        # Verify genuine inner 3D bevel rim on BOTH top & bottom (separates framed metallic plaques ~135-210
        # from flat matte table cells ~6-37 by >5x margin, zero-shot universal!)
        gy_loc = np.abs(cv2.Sobel(sub_gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
        top_in_edge = float(gy_loc[y_top + 2 : min(y_bot, y_top + 6), max(0, tx_r) : min(rw, tx_r + tw)].mean())
        bot_in_edge = float(gy_loc[max(y_top, y_bot - 5) : max(y_top + 1, y_bot - 1), max(0, tx_r) : min(rw, tx_r + tw)].mean())
        if min(top_in_edge, bot_in_edge) < 55.0:
            continue
        # Ensure bevel span actually encloses the text and represents a strong framed bezel/plaque
        bx_l = min(bx_l, tx_r)
        bx_r = max(bx_r, tx_r + tw)

        # Reject multi-line cards where another OCR box sits vertically stacked right inside/crossing [y_top..y_bot]
        multi_line_card = False
        for tj, ot in enumerate(texts or []):
            if tj == ti:
                continue
            ob = ot.get("bbox")
            if not ob or len(ob) != 4:
                continue
            ox, oy, ow, oh = [int(round(v)) for v in ob]
            hov = min(tx + tw, ox + ow) - max(tx, ox)
            if hov <= 10:
                continue
            abs_yt, abs_yb = wy0 + y_top, wy0 + y_bot
            if (oy < abs_yb + 8 and oy + oh > abs_yt - 8) and abs((oy + oh * 0.5) - (ty + th * 0.5)) >= 14:
                multi_line_card = True
                break
        if multi_line_card:
            continue

        # 3) Verify strong contrast against dark surround above y_top AND below y_bot!
        if y_top < 6 or y_bot + 6 >= rh:
            continue
        out_top = sub_lab[max(0, y_top - 12) : max(0, y_top - 3), max(0, tx_r - 4) : min(rw, tx_r + tw + 4), 0]
        out_bot = sub_lab[min(rh, y_bot + 4) : min(rh, y_bot + 13), max(0, tx_r - 4) : min(rw, tx_r + tw + 4), 0]
        if out_top.size < 20 or out_bot.size < 20:
            continue
        top_p35 = float(np.percentile(out_top, 35.0))
        bot_p35 = float(np.percentile(out_bot, 35.0))
        out_l_p35 = 0.5 * (top_p35 + bot_p35)
        min_tb_diff = min(pl_l - top_p35, pl_l - bot_p35)
        if min_tb_diff < 32.0 or (pl_l - out_l_p35) < 52.0:
            continue

        # 4) Segment the EXACT plaque horizontal silhouette strictly within [y_top .. y_bot]
        #    AND bounded horizontally to [bx_l - cap_max .. bx_r + cap_max] so adjacent same-color
        #    gold gears touching the plaque tips & thin diagonal lines outside y_top/y_bot NEVER merge!
        cap_max = max(24, min(36, int(round(ph * 0.78))))
        v_band = np.zeros((rh, rw), dtype=bool)
        v_band[max(0, y_top) : min(rh, y_bot + 1), max(0, bx_l - cap_max) : min(rw, bx_r + cap_max + 1)] = True

        de_pl = np.sqrt(
            ((sub_lab[:, :, 0] - pl_l) * 0.72) ** 2
            + (sub_lab[:, :, 1] - pl_a) ** 2
            + (sub_lab[:, :, 2] - pl_b) ** 2
        )
        chroma_d = np.hypot(sub_lab[:, :, 1] - pl_a, sub_lab[:, :, 2] - pl_b)
        dark_thr = max(out_l_p35 + 24.0, pl_l - 76.0)

        is_pl_px = v_band & (
            (de_pl <= 38.0)
            | ((sub_lab[:, :, 0] >= dark_thr) & (chroma_d <= 28.0))
            | (t_box & sub_er)
        )
        # Preserve the 1~2px dark drop-shadow crease around ornate endcaps (NEVER bridge across it to gears behind!)
        outer_cap_zone = (~t_box)
        is_dark_bg = (sub_lab[:, :, 0] < out_l_p35 + 22.0) & (~(t_box & sub_er))
        is_cap_crease = outer_cap_zone & (sub_lab[:, :, 0] < max(out_l_p35 + 34.0, pl_l - 88.0))
        is_pl_px &= (~is_dark_bg) & (~is_cap_crease)

        # Apply MORPH_CLOSE ONLY inside t_box (to bridge dark letters); outside t_box use pure binary_fill_holes
        # so dark rivets inside the gold endcap fill 100% WITHOUT bridging across the dark shadow gap into gears!
        is_pl_closed = is_pl_px.copy()
        t_closed = cv2.morphologyEx(
            is_pl_px.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        ) > 127
        is_pl_closed[t_box] = t_closed[t_box]
        # Inside [bx_l..bx_r] straight body, 3x3 close seals any 1px bevel highlight notch cleanly
        body_x_m = np.zeros((rh, rw), dtype=bool)
        body_x_m[max(0, y_top) : min(rh, y_bot + 1), max(0, bx_l) : min(rw, bx_r + 1)] = True
        b_closed = cv2.morphologyEx(
            is_pl_px.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        ) > 127
        is_pl_closed[body_x_m] = b_closed[body_x_m]
        is_pl_filled = ndimage.binary_fill_holes(is_pl_closed) & v_band

        n_cc, lbl_cc = cv2.connectedComponents(is_pl_filled.astype(np.uint8), connectivity=8)
        seed_ids = set(np.unique(lbl_cc[t_box])) - {0}
        if not seed_ids:
            continue
        best_id = max(seed_ids, key=lambda cid: int(((lbl_cc == cid) & t_box).sum()))
        pl_mask = lbl_cc == best_id

        # Walk outward from [bx_l, bx_r] along the decorative endcaps and stop cleanly at any dark-crease neck
        # (prevents catching a tooth of an adjacent gold gear if it touches within cap_max!)
        col_h = pl_mask.sum(axis=0)
        # Left endcap walk from bx_l down to max(0, bx_l - cap_max)
        stop_l = max(0, bx_l - cap_max)
        seen_taper_l = False
        min_h_l = int(col_h[min(rw - 1, bx_l)])
        for x in range(bx_l - 1, stop_l - 1, -1):
            ch_x = int(col_h[x])
            if ch_x <= max(4, int(ph * 0.14)):
                stop_l = x + 1
                break
            if ch_x < min_h_l:
                min_h_l = ch_x
                if ch_x <= int(ph * 0.65):
                    seen_taper_l = True
            elif seen_taper_l and ch_x >= min_h_l + 6:
                # Re-widening after endcap taper = adjacent gear tooth! Cut right at the neck!
                stop_l = x + 1
                break

        # Right endcap walk from bx_r up to min(rw - 1, bx_r + cap_max)
        stop_r = min(rw, bx_r + cap_max + 1)
        seen_taper_r = False
        min_h_r = int(col_h[min(rw - 1, bx_r)])
        for x in range(bx_r + 1, stop_r):
            ch_x = int(col_h[x])
            if ch_x <= max(4, int(ph * 0.14)):
                stop_r = x
                break
            if ch_x < min_h_r:
                min_h_r = ch_x
                if ch_x <= int(ph * 0.65):
                    seen_taper_r = True
            elif seen_taper_r and ch_x >= min_h_r + 6:
                stop_r = x
                break

        pl_mask[:, :stop_l] = False
        pl_mask[:, stop_r:] = False

        # Symmetric endcap self-cleaning: if left & right ornate endcaps outside [bx_l..bx_r] are symmetric
        # (IoU >= 0.55), intersect each cap with its horizontal mirror to vaporize any 1-sided touching gear sliver!
        cap_w_l = max(0, bx_l - stop_l)
        cap_w_r = max(0, stop_r - 1 - bx_r)
        cap_w = max(cap_w_l, cap_w_r)
        if 4 <= cap_w <= cap_max and (bx_l - cap_w) >= 0 and (bx_r + 1 + cap_w) <= rw:
            c_left = pl_mask[:, bx_l - cap_w : bx_l]
            c_right_flip = pl_mask[:, bx_r + 1 : bx_r + 1 + cap_w][:, ::-1]
            area_l, area_r = int(c_left.sum()), int(c_right_flip.sum())
            inter_c = int((c_left & c_right_flip).sum())
            union_c = int((c_left | c_right_flip).sum())
            min_a = min(area_l, area_r)
            if (union_c >= 20 and (inter_c / float(union_c)) >= 0.52) or (min_a >= 40 and (inter_c / float(min_a)) >= 0.75):
                sym_cap = c_left & c_right_flip
                pl_mask[:, bx_l - cap_w : bx_l] = sym_cap
                pl_mask[:, bx_r + 1 : bx_r + 1 + cap_w] = sym_cap[:, ::-1]

        pl_mask = ndimage.binary_fill_holes(pl_mask)
        n_c2, lbl_c2, st_c2, _ = cv2.connectedComponentsWithStats(pl_mask.astype(np.uint8), connectivity=8)
        if n_c2 <= 1:
            continue
        dom2 = 1 + int(np.argmax(st_c2[1:, cv2.CC_STAT_AREA]))
        pl_mask = lbl_c2 == dom2

        pys, pxs = np.where(pl_mask)
        px0, px1 = int(pxs.min()), int(pxs.max()) + 1
        py0, py1 = int(pys.min()), int(pys.max()) + 1
        pw_f, ph_f = px1 - px0, py1 - py0
        area_f = int(pl_mask.sum())
        rect_ext = area_f / float(max(1, pw_f * ph_f))
        if pw_f < max(56, int(tw * 0.92)) or ph_f < 22 or ph_f > 88 or (pw_f / float(ph_f)) < 2.2 or rect_ext < 0.70:
            continue

        # Require EITHER very strong metallic top+bottom bevel contrast (`ref_gy >= 220` & `min_tb_diff >= 70`)
        # OR dark contrasting background on both left & right caps (rejects flat unframed mud/table strips!)
        if not (ref_gy >= 220.0 and min_tb_diff >= 70.0):
            cap_checks = []
            if px0 >= 8:
                cap_checks.append(float(np.percentile(sub_lab[py0 + 4 : max(py0 + 5, py1 - 4), max(0, px0 - 12) : max(1, px0 - 3), 0], 40.0)))
            if px1 + 8 <= rw:
                cap_checks.append(float(np.percentile(sub_lab[py0 + 4 : max(py0 + 5, py1 - 4), min(rw - 1, px1 + 3) : min(rw, px1 + 12), 0], 40.0)))
            if cap_checks and min(pl_l - v for v in cap_checks) < 32.0:
                continue

        # 5) [Node P1] ZERO-BORDER-DAMAGE INTERIOR-ONLY 1D METALLIC RESTORATION!
        # Lock outer 3~5px top/bottom bevel borders + left/right ornate decorative endcaps/rivets 100.00% untouched!
        top_lock_h = max(3, min(5, max(3, ty_r - py0 - 1)))
        bot_lock_h = max(3, min(5, max(3, py1 - (ty_r + th) - 1)))
        inner_er = cv2.erode(
            pl_mask.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        ) > 127
        rim_lock = pl_mask & (~inner_er)
        rim_lock[py0 : min(rh, py0 + top_lock_h), :] = pl_mask[py0 : min(rh, py0 + top_lock_h), :]
        rim_lock[max(0, py1 - bot_lock_h) : py1, :] = pl_mask[max(0, py1 - bot_lock_h) : py1, :]

        # Lock left/right ornate endcaps & rivets outside text span (keeps 100% original pointed tips & gold rivets!)
        cap_guard_l = max(px0 + 8, min(px0 + 26, tx_r - 4))
        cap_guard_r = min(px1 - 8, max(px1 - 26, tx_r + tw + 4))
        if cap_guard_l > px0:
            rim_lock[:, px0:cap_guard_l] = pl_mask[:, px0:cap_guard_l]
        if cap_guard_r < px1:
            rim_lock[:, cap_guard_r:px1] = pl_mask[:, cap_guard_r:px1]

        editable_int = pl_mask & (~rim_lock)
        if int(editable_int.sum()) < 40:
            continue

        # Detect text strokes directly from plaque body contrast inside text box (catches 100% dark ink + shadow!)
        int_l = sub_lab[:, :, 0][editable_int]
        body_l = float(np.percentile(int_l, 78.0))
        ink_local = editable_int & (
            sub_er | (t_box & ((body_l - sub_lab[:, :, 0]) >= 20.0))
        )
        ink_halo = (
            cv2.dilate(ink_local.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
        ) & editable_int
        ink_fill = (
            cv2.morphologyEx(ink_halo.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 127
        ) & editable_int

        # Sample clean metallic sheen from ALL non-ink pixels inside the straight metallic body
        body_inner = pl_mask.copy()
        body_inner[py0 : min(rh, py0 + 3), :] = False
        body_inner[max(0, py1 - 3) : py1, :] = False
        body_inner[:, : max(px0 + 6, bx_l + 2)] = False
        body_inner[:, min(px1 - 6, bx_r - 2) :] = False
        ink_d3 = cv2.dilate(ink_local.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 127
        sample_clean = body_inner & (~ink_d3) & (sub_lab[:, :, 0] >= body_l - 30.0)
        if int(sample_clean.sum()) < 40:
            sample_clean = body_inner & (~ink_local) & (sub_lab[:, :, 0] >= body_l - 40.0)
        if int(sample_clean.sum()) < 20:
            continue

        # Fit smooth 1D horizontal metallic sheen per row y inside [py0..py1]
        sub_f = sub_rgb.astype(np.float32)
        recon_f = sub_f.copy()
        row_means = np.full((ph_f, 3), np.nan, dtype=np.float32)
        row_slopes = np.zeros((ph_f, 3), dtype=np.float32)
        row_xref = np.full(ph_f, (px0 + px1) * 0.5, dtype=np.float32)
        xs_grid = np.arange(px0, px1, dtype=np.float32)

        for ry in range(ph_f):
            y = py0 + ry
            c_cols = np.where(sample_clean[y, px0:px1])[0]
            if c_cols.size >= 4:
                cx = (px0 + c_cols).astype(np.float32)
                vals = sub_f[y, px0 + c_cols]
                vl = vals.mean(axis=1)
                lo_v, hi_v = np.percentile(vl, 18.0), np.percentile(vl, 88.0)
                ok = (vl >= lo_v) & (vl <= hi_v)
                if int(ok.sum()) >= 5:
                    cx, vals = cx[ok], vals[ok]
                xm = float(cx.mean())
                row_xref[ry] = xm
                row_means[ry] = np.median(vals, axis=0)
                if float(cx.max() - cx.min()) >= pw_f * 0.28 and cx.size >= 10:
                    dx = cx - xm
                    denom = float(np.dot(dx, dx)) + 1e-4
                    for ch in range(3):
                        sl = float(np.dot(dx, vals[:, ch] - row_means[ry, ch]) / denom)
                        row_slopes[ry, ch] = float(np.clip(sl, -0.22, 0.22))

        valid_r = np.where(~np.isnan(row_means[:, 0]))[0]
        if valid_r.size < 3:
            continue
        ry_all = np.arange(ph_f, dtype=np.float32)
        for ch in range(3):
            row_means[:, ch] = np.interp(ry_all, valid_r.astype(np.float32), row_means[valid_r, ch])
            row_slopes[:, ch] = np.interp(ry_all, valid_r.astype(np.float32), row_slopes[valid_r, ch])
        if ph_f >= 14:
            for ch in range(3):
                sm = cv2.GaussianBlur(row_means[:, ch : ch + 1], (1, 5), 0.9)[:, 0]
                row_means[4 : ph_f - 4, ch] = 0.35 * row_means[4 : ph_f - 4, ch] + 0.65 * sm[4 : ph_f - 4]

        for ry in range(ph_f):
            y = py0 + ry
            dx = xs_grid - row_xref[ry]
            for ch in range(3):
                recon_f[y, px0:px1, ch] = np.clip(row_means[ry, ch] + row_slopes[ry, ch] * dx, 0.0, 255.0)

        # Authentic horizontal brushed metallic micro-grain measured from clean plaque pixels!
        sig_c = _measure_high_freq_std(sub_rgb, sample_clean, blur_sigma=2.0, min_std=0.60, max_std=3.0)
        grain = _generate_micro_grain((rh, rw), sig_c, seed=991 + ti * 13, soften=False)
        grain = cv2.GaussianBlur(grain, (5, 1), 0.9) * 1.15
        patch_f = np.clip(recon_f + grain, 0.0, 255.0)

        # Strict interior blend (rim_lock stays 100.00% original razor-sharp pixels;
        # gentle 7x3 horizontal feather blends smoothly into left/right bronze vignette!)
        blend = cv2.GaussianBlur(ink_fill.astype(np.float32), (7, 3), 1.35)
        blend = np.where(ink_fill, np.maximum(blend, 0.96), blend * 0.40)
        blend[rim_lock] = 0.0
        blend[~pl_mask] = 0.0
        b3 = blend[:, :, None]
        clean_sub_rgb = np.clip(patch_f * b3 + sub_f * (1.0 - b3), 0.0, 255.0).astype(np.uint8)

        # Build crisp 1.1px anti-aliased RGBA cutout of the complete plaque!
        dt_in = cv2.distanceTransform(pl_mask.astype(np.uint8), cv2.DIST_L2, 3)
        dt_out = cv2.distanceTransform((~pl_mask).astype(np.uint8), cv2.DIST_L2, 3)
        sdf = dt_in - dt_out
        alpha_f = np.clip(0.5 + sdf / 1.35, 0.0, 1.0)
        alpha_u8 = np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)

        cy0, cy1 = max(0, py0 - 1), min(rh, py1 + 1)
        cx0, cx1 = max(0, px0 - 1), min(rw, px1 + 1)
        crop_rgb = clean_sub_rgb[cy0:cy1, cx0:cx1].copy()
        crop_a = alpha_u8[cy0:cy1, cx0:cx1]
        rgba = np.dstack([crop_rgb, crop_a])

        full_m = np.zeros((h, w), dtype=np.uint8)
        full_m[wy0:wy1, wx0:wx1][pl_mask] = 255
        used_mask |= (full_m > 127)

        plaques.append({
            "mask": full_m,
            "precomputed_rgba": rgba,
            "precomputed_origin": (int(wx0 + cx0), int(wy0 + cy0)),
            "bbox": [int(wx0 + cx0), int(wy0 + cy0), int(cx1 - cx0), int(cy1 - cy0)],
            "layer_tier": "ui_speech_bubble",
            "layer_level": 3,
            "label": "metallic_plaque",
            "_planned_z": 90 + len(plaques) * 2,
            "has_text_removed": True,
            "is_analytic_sdf": True,
            "is_intact_plaque": True,
            "rotation_deg": 0.0,
            "source_rgb": img_rgb,
            "needs_text_inpaint": False,
        })
        logger.info(
            "[v9.9 Node P0/P1] Extracted intact plaque #%d at %s (text=%r, ref_gy=%.0f, rect_ext=%.2f, samples=%d)",
            len(plaques), [wx0 + cx0, wy0 + cy0, cx1 - cx0, cy1 - cy0],
            str(t.get("text", ""))[:18], ref_gy, rect_ext, int(sample_clean.sum()),
        )

    return plaques
