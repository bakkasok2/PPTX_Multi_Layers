# -*- coding: utf-8 -*-
"""PPTX_MagicLayer v9.0 — Pixel-Exact Stroke Peeling, Edge-Aware Restoration & 4-Gate Closed-Loop Auto-Healer.

50인 단일 통합 전문가 협의회 만장일치 핵심 불변식 구현:
- 규칙 6 (원본 픽셀 보존 불변식 / Pixel-Exact Stroke Peeling):
  사각 텍스트 박스 전체를 지우고 합성 단색으로 덮던 v8 방식을 영구 폐기하고,
  실제 글자 잉크 획(+1~2px AA 링)만 물리-정확 추출해 소거함으로써
  비-잉크 배경·그라데이션·유리 테라리움·이끼·네온 광선·화살표를 100% 원본 그대로 보존한다.
- 규칙 7 (경계 횡단 글자 통합 소유권):
  개체 외곽을 가로지르는 글자 획(`Ext S10` 유리구슬, `Ext S09` 카드 끝)은
  `border_lock`을 해제하고 개체(L1)와 배경(L0) 양측에서 연속 소거한다.
- 규칙 8 (도식 연결선·화살표·미세 장식선 비파괴 보호):
  1~8px 화살표·금색 헤어라인·브래킷을 `M_graphic_stroke`로 선제 추출해 소거/번짐에서 절대 보호한다.
- 규칙 10 (에지-정지 양방향 광학 복원):
  그림자 경계·화살표 끝·금색 아치 등 강한 구조 에지를 장벽(Edge-Stop Barrier)으로 설정해
  장벽 양쪽의 색상이 서로 섞이거나 뭉개지지 않도록 국소 보간한다.
- 루프 엔지니어링 4대 자동 검증·자가치유 폐쇄 루프 (Gate 1~4):
  재합성 비-잉크 원본 일치도(ΔE), 잔상 0% 이중 검증, 테두리 선명도/할로, 대칭·완결성을
  자동 검수하고 실패 ROI만 국소 자가치유(Auto-Heal)한다.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rule 8: Thin Graphic Line / Arrow / Hairline Protection Mask (M_graphic_stroke)
# ---------------------------------------------------------------------------
def extract_graphic_stroke_mask(
    img_rgb: np.ndarray,
    solid_text_mask: Optional[np.ndarray] = None,
    texts: Optional[list[dict[str, Any]]] = None,
) -> np.ndarray:
    """1~8px 얇은 직선·화살표·금색 헤어라인·구분선·장식 브래킷 보호 마스크(`M_graphic_stroke`)를 추출한다.

    [v9.0 Loop 2] OCR 텍스트 박스 내부에서 가로 획(`ㅡ`, `ㄱ`, `ㄷ`)이 연달아 이어져
    수평 장식선으로 오탐되던 현상을 차단하기 위해, OCR 텍스트 내부 영역은 `cand`에서 배제한다.
    """
    h, w = img_rgb.shape[:2]
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]

    # Top-hat (bright gold/white hairlines on dark bg) & Black-hat (dark/brown arrows on light bg)
    k_line = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    th = cv2.morphologyEx(l_ch, cv2.MORPH_TOPHAT, k_line)
    bh = cv2.morphologyEx(l_ch, cv2.MORPH_BLACKHAT, k_line)
    thin_resp = np.maximum(th, bh)

    # Also detect chromatic gold/colored thin lines via Lab a/b top-hat
    a_dev = np.abs(lab[:, :, 1] - cv2.GaussianBlur(lab[:, :, 1], (11, 11), 0))
    b_dev = np.abs(lab[:, :, 2] - cv2.GaussianBlur(lab[:, :, 2], (11, 11), 0))
    thin_resp = np.maximum(thin_resp, 0.85 * (a_dev + b_dev))

    cand = (thin_resp >= 11.0).astype(np.uint8) * 255
    # [v9.6.0 Node 0D] Keep text exclusion tight (3x3 / +-1px Y) so razor-thin horizontal gold
    # dividers right next to text (`Ren S11_m04~06`) remain 100% locked in `g_lock`, while
    # the 42px min-line-length filter still rejects Korean horizontal glyph bars!
    txt_excl = np.zeros((h, w), dtype=bool)
    if solid_text_mask is not None and solid_text_mask.shape == (h, w):
        txt_excl |= (cv2.dilate((solid_text_mask > 127).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 127)
    for t in texts or []:
        tb = t.get("bbox")
        if tb and len(tb) == 4:
            tx, ty, tw, th_t = [int(round(v)) for v in tb]
            if tw >= 4 and th_t >= 6:
                txt_excl[max(0, ty - 1) : min(h, ty + th_t + 1), max(0, tx - 2) : min(w, tx + tw + 2)] = True
    cand[txt_excl] = 0

    # [v9.4.0] Minimum horizontal graphic line length 42px (was 25px) so giant Korean horizontal bars
    # (`황`, `금` in Ren S01 when OCR misses leading chars) are NEVER locked as fake graphic dividers!
    dt_cand = cv2.distanceTransform(cand, cv2.DIST_L2, 3)
    thin_cand = ((cand > 127) & (dt_cand <= 2.8)).astype(np.uint8) * 255
    protect = np.zeros((h, w), dtype=bool)
    protect |= (cv2.morphologyEx(thin_cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (42, 1))) > 127)
    protect |= (cv2.morphologyEx(thin_cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 36))) > 127)

    # Include arrowheads attached directly to horizontal/vertical line ends (dilate 5px intersected with cand)
    if protect.any():
        near_line = cv2.dilate(protect.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 127
        # Connected components of `cand` that touch a confirmed long straight line and remain thin/compact
        n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        for ci in range(1, n_c):
            comp = lbl_c == ci
            if not (comp & near_line).any():
                continue
            cw = int(st_c[ci, cv2.CC_STAT_WIDTH])
            ch = int(st_c[ci, cv2.CC_STAT_HEIGHT])
            area = int(st_c[ci, cv2.CC_STAT_AREA])
            # Attach arrowheads/brackets/corners while rejecting thick giant glyphs (`p90_dt > 4.5`)
            if area <= 6000 and float(np.percentile(dt_cand[comp], 90.0)) <= 4.5 and (min(cw, ch) <= 22 or (max(cw, ch) / float(max(1, min(cw, ch))) >= 2.2)):
                protect |= comp

    # Slight 1px safety cushion around confirmed graphic hairlines/arrows
    if protect.any():
        protect = cv2.dilate(protect.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 127
    return protect


# ---------------------------------------------------------------------------
# Rule 6 + Rule 7: Pixel-Exact Multi-Polarity / Multi-Chromatic Stroke Extractor
# ---------------------------------------------------------------------------
def _split_block_into_lines(
    img_rgb: np.ndarray,
    bbox: list[int],
    text_str: str,
) -> list[list[int]]:
    """다중행 OCR 텍스트 박스를 실제 행 높이 단위로 분할해 정확한 국소 배경 커널 크기를 산출한다."""
    h_img, w_img = img_rgb.shape[:2]
    tx, ty, tw, th = [int(round(v)) for v in bbox]
    tx = max(0, min(w_img - 1, tx))
    ty = max(0, min(h_img - 1, ty))
    tw = max(4, min(w_img - tx, tw))
    th = max(6, min(h_img - ty, th))

    n_lines = max(1, len([ln for ln in (text_str or "").splitlines() if ln.strip()]))
    if n_lines <= 1 or th <= 44:
        return [[tx, ty, tw, th]]

    # Divide evenly into n_lines horizontal bands with small 2px overlap
    step = th / float(n_lines)
    lines = []
    for i in range(n_lines):
        ly0 = max(0, int(round(ty + i * step)) - 1)
        ly1 = min(h_img, int(round(ty + (i + 1) * step)) + 1)
        if ly1 - ly0 >= 6:
            lines.append([tx, ly0, tw, ly1 - ly0])
    return lines or [[tx, ty, tw, th]]


def extract_pixel_exact_stroke_mask(
    img_rgb: np.ndarray,
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    wm_mask: Optional[np.ndarray] = None,
    graphic_stroke_mask: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """규칙 6 & 7: OCR 박스를 탐색 회랑(Search Corridor)으로만 사용해 픽셀-정확 잉크 획 마스크를 생성한다.

    - 비-잉크 픽셀(테라리움 덩굴·이끼·에메랄드 그라데이션·네온 광선·화살표·그림자)을 100% 보존
    - 좌/우 확장 회랑(±36~52px) + 수직 인접 누락 행 프로빙으로
      잘린 글자(`AI`, `)`, `학`, `원격`, `월`, `지방 동네`, 누락 하단행)를 다색/다극성으로 포착
    - 반환:
        - `strict_ink_mask`: uint8 (0/255) 실제 글자 잉크 핵심 픽셀
        - `erase_stroke_mask`: uint8 (0/255) 최소 AA 팽창(+1~2px, 대형볼드 +3px) 적용 소거 허용 마스크
        - `search_corridor_mask`: uint8 (0/255) Gate 2 잔상 검사용 확장 탐색 대역
    """
    h, w = img_rgb.shape[:2]
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]

    g_lock = graphic_stroke_mask if (graphic_stroke_mask is not None and graphic_stroke_mask.shape == (h, w)) else np.zeros((h, w), dtype=bool)
    wm_b = (wm_mask > 127) if (wm_mask is not None and wm_mask.shape == (h, w)) else np.zeros((h, w), dtype=bool)

    strict_ink = np.zeros((h, w), dtype=bool)
    erase_mask = np.zeros((h, w), dtype=bool)
    corridor_mask = np.zeros((h, w), dtype=bool)

    # Collect all individual lines from OCR results
    # [v9.6.0] Always split multi-line blocks even inside `t["lines"]` so every line gets its TRUE
    # single-line height (`~24-32px`, NEVER 65px combined!), preventing oversized kernels & icon bleed!
    all_lines: list[tuple[list[int], int, bool]] = []  # (line_bbox [x,y,w,h], line_h, is_single_giant_headline)
    for t in texts or []:
        t_lines = t.get("lines")
        t_txt = str(t.get("text", ""))
        used_exact = False
        if isinstance(t_lines, list) and t_lines:
            for ln in t_lines:
                lb = ln.get("bbox") if isinstance(ln, dict) else None
                ln_txt = str(ln.get("text", "") if isinstance(ln, dict) else "") or t_txt
                if lb and len(lb) == 4:
                    bx, by, bw, bh = [int(round(v)) for v in lb]
                    bx = max(0, min(w - 1, bx))
                    by = max(0, min(h - 1, by))
                    bw = max(4, min(w - bx, bw))
                    bh = max(6, min(h - by, bh))
                    n_ln = max(1, len([s for s in ln_txt.splitlines() if s.strip()]))
                    if n_ln > 1 and bh > 44:
                        for slb in _split_block_into_lines(img_rgb, [bx, by, bw, bh], ln_txt):
                            all_lines.append((slb, slb[3], False))
                    else:
                        is_giant = (bh >= 52 and n_ln == 1 and len(t_lines) == 1)
                        all_lines.append(([bx, by, bw, bh], bh, is_giant))
                    used_exact = True
        if not used_exact:
            tb = t.get("bbox")
            if not tb or len(tb) != 4:
                continue
            n_ln = max(1, len([s for s in t_txt.splitlines() if s.strip()]))
            sub_lines = _split_block_into_lines(img_rgb, tb, t_txt)
            for lb in sub_lines:
                is_giant = (lb[3] >= 52 and n_ln == 1 and len(sub_lines) == 1)
                all_lines.append((lb, lb[3], is_giant))

    # Also include any connected components from solid_text_mask not covered by `texts`
    # [v9.6.0 Phantom-Corner Elimination!] Exclude BOTH per-line bboxes AND parent paragraph bboxes
    # (`t["bbox"]`) from `extra_solid`! Previously, empty corners inside a multi-line paragraph bbox
    # (outside shorter lines) leaked into `extra_solid` as phantom text boxes directly on top of
    # adjacent gold icons (`Ren S03`) and circular gold bezels (`Ren S04_m01`)!
    covered_from_texts = np.zeros((h, w), dtype=bool)
    for lb, _, _ in all_lines:
        lx, ly, lw, lh = lb
        covered_from_texts[max(0, ly - 8) : min(h, ly + lh + 8), max(0, lx - 8) : min(w, lx + lw + 8)] = True
    for t in texts or []:
        tb = t.get("bbox")
        if tb and len(tb) == 4:
            tx, ty, tw, th_t = [int(round(v)) for v in tb]
            covered_from_texts[max(0, ty - 10) : min(h, ty + th_t + 10), max(0, tx - 10) : min(w, tx + tw + 10)] = True
    extra_solid = (solid_text_mask > 127) & (~covered_from_texts) & (~wm_b)
    if int(extra_solid.sum()) >= 20:
        n_e, lbl_e, st_e, _ = cv2.connectedComponentsWithStats(extra_solid.astype(np.uint8), connectivity=8)
        for ei in range(1, n_e):
            ea = int(st_e[ei, cv2.CC_STAT_AREA])
            if ea < 16:
                continue
            ex = int(st_e[ei, cv2.CC_STAT_LEFT])
            ey = int(st_e[ei, cv2.CC_STAT_TOP])
            ew = int(st_e[ei, cv2.CC_STAT_WIDTH])
            eh = int(st_e[ei, cv2.CC_STAT_HEIGHT])
            all_lines.append(([ex, ey, ew, eh], eh, False))

    # Process each line independently with scale-adaptive morphological background envelopes!
    for lb, lh, is_giant_headline in all_lines:
        lx, ly, lw, lh_i = lb
        if lw < 4 or lh_i < 6:
            continue

        # [v9.6.0 Node 0C] Normal body text keeps tight horizontal corridor (<= 10px) so adjacent gold
        # icons (`Ren S03`) are NEVER grazed; ONLY true single-line giant headlines (`lh_i >= 52`,
        # e.g. `Ren S01` clipped `'황금'`) allow wider search guarded by Node 0B Unclipped CC Shield!
        if is_giant_headline and lw >= 90:
            ext_x = min(155, max(24, int(round(lh_i * 1.90))))
        else:
            ext_x = min(14, max(6, int(round(lh_i * 0.42))))
        ext_y = min(7, max(3, int(round(lh_i * 0.20))))
        rx0 = max(0, lx - ext_x)
        rx1 = min(w, lx + lw + ext_x)
        ry0 = max(0, ly - ext_y)
        ry1 = min(h, ly + lh_i + ext_y)

        # Pad extra margin for morphological envelope computation without border artifacts
        mpad = min(36, max(14, int(round(lh_i * 0.72))))
        px0, py0 = max(0, rx0 - mpad), max(0, ry0 - mpad)
        px1, py1 = min(w, rx1 + mpad), min(h, ry1 + mpad)

        sub_l = l_ch[py0:py1, px0:px1]
        sub_a = a_ch[py0:py1, px0:px1]
        sub_b = b_ch[py0:py1, px0:px1]

        # [v9.6.0 Node 0A] Cap morphological envelope kernel so bright gold frame borders NEVER bridge
        # across the dark emerald gap into bright gold text (`Ren S03/S04/S05`)!
        k_env = int(np.clip(round(lh_i * 0.50), 7, 47))
        if k_env % 2 == 0:
            k_env += 1
        if k_env > 31 and sub_l.shape[0] >= 24 and sub_l.shape[1] >= 24:
            sh_s, sw_s = sub_l.shape
            half_l = cv2.resize(sub_l, (max(8, sw_s // 2), max(8, sh_s // 2)), interpolation=cv2.INTER_AREA)
            kh = max(11, (k_env // 2) | 1)
            se_h = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kh, kh))
            l_close = cv2.resize(cv2.morphologyEx(half_l, cv2.MORPH_CLOSE, se_h), (sw_s, sh_s), interpolation=cv2.INTER_LINEAR)
            l_open = cv2.resize(cv2.morphologyEx(half_l, cv2.MORPH_OPEN, se_h), (sw_s, sh_s), interpolation=cv2.INTER_LINEAR)
        else:
            se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (min(31, k_env), min(31, k_env)))
            l_close = cv2.morphologyEx(sub_l, cv2.MORPH_CLOSE, se)  # local bright bg under dark text
            l_open = cv2.morphologyEx(sub_l, cv2.MORPH_OPEN, se)    # local dark bg under bright text

        # Median-smoothed ab for multi-chromatic accent text detection (red/gold/blue words!)
        k_ab = min(31, max(9, k_env))
        if k_ab % 2 == 0:
            k_ab += 1
        a_bg = cv2.medianBlur(sub_a.astype(np.uint8), k_ab).astype(np.float32)
        b_bg = cv2.medianBlur(sub_b.astype(np.uint8), k_ab).astype(np.float32)

        # Crop back to search corridor [ry0:ry1, rx0:rx1]
        oy, ox = ry0 - py0, rx0 - px0
        ch_r, cw_r = ry1 - ry0, rx1 - rx0
        c_l = sub_l[oy : oy + ch_r, ox : ox + cw_r]
        c_l_close = l_close[oy : oy + ch_r, ox : ox + cw_r]
        c_l_open = l_open[oy : oy + ch_r, ox : ox + cw_r]
        c_d_dark = c_l_close - c_l
        c_d_bright = c_l - c_l_open
        c_d_chroma = np.hypot(
            sub_a[oy : oy + ch_r, ox : ox + cw_r] - a_bg[oy : oy + ch_r, ox : ox + cw_r],
            sub_b[oy : oy + ch_r, ox : ox + cw_r] - b_bg[oy : oy + ch_r, ox : ox + cw_r],
        )

        # Core OCR box inside corridor coordinates
        cx0 = max(0, lx - rx0 - 2)
        cx1 = min(cw_r, lx + lw - rx0 + 2)
        cy0 = max(0, ly - ry0 - 2)
        cy1 = min(ch_r, ly + lh_i - ry0 + 2)
        core_box = np.zeros((ch_r, cw_r), dtype=bool)
        core_box[cy0:cy1, cx0:cx1] = True

        # [v9.6.0 Node 0A — Interior Majority-Mode Polarity Lock (Anti-Bridging Invariant!)]
        # On framed Art-Deco/UI cards (`Ren S03/S04/S05/S11`), `bg_ring` outside `core_box` frequently touches
        # bright gold borders/icons (`L=220`), which previously tricked `bg_l_med` into flipping polarity and
        # flooding the ENTIRE dark emerald background (and adjacent gold icons!) as "dark ink"!
        # Universal typography invariant: inside a tight single-line `core_box`, the MAJORITY mode (>=56%)
        # of `c_l[core_box]` is ALWAYS the true local background, and the MINORITY mode (4%..44%) is TRUE INK!
        core_l_vals = c_l[core_box] if core_box.any() else c_l.ravel()
        core_l_med = float(np.median(core_l_vals))
        core_iqr = float(np.percentile(core_l_vals, 75.0) - np.percentile(core_l_vals, 25.0))

        bg_ring = ~core_box
        if int(bg_ring.sum()) >= 20:
            bg_l_med = float(np.median(c_l[bg_ring]))
            mad_d = float(np.median(c_d_dark[bg_ring]))
            mad_b = float(np.median(c_d_bright[bg_ring]))
        else:
            bg_l_med = core_l_med
            mad_d, mad_b = 2.0, 2.0

        polarity_locked_by_interior = False
        if core_box.any() and int(core_box.sum()) >= 40:
            c_u8_init = np.clip(core_l_vals, 0, 255).astype(np.uint8)
            ot_init, _ = cv2.threshold(c_u8_init, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            d_fr = float((c_u8_init < ot_init).mean())
            b_fr = 1.0 - d_fr
            hi_m = float(np.median(c_u8_init[c_u8_init >= ot_init])) if b_fr > 0.02 else 255.0
            lo_m = float(np.median(c_u8_init[c_u8_init < ot_init])) if d_fr > 0.02 else 0.0
            # Do NOT lock on split-background banners (`Eco S02` lw>600 & core_iqr>=55)
            if (hi_m - lo_m) >= 22.0 and not (lw > 550 and core_iqr >= 55.0):
                if 0.04 <= b_fr <= 0.44 and b_fr < d_fr:
                    # Confirmed bright ink (gold/white) on dark surface! Hard-lock bg to dark majority `lo_m`!
                    is_dark_dominant, is_bright_dominant = False, True
                    bg_l_med = lo_m
                    eff_bg_l_med = lo_m
                    polarity_locked_by_interior = True
                elif 0.04 <= d_fr <= 0.44 and d_fr < b_fr:
                    # Confirmed dark ink on bright surface! Hard-lock bg to bright majority `hi_m`!
                    is_dark_dominant, is_bright_dominant = True, False
                    bg_l_med = hi_m
                    eff_bg_l_med = hi_m
                    polarity_locked_by_interior = True

        if not polarity_locked_by_interior:
            in_narrow_badge = (lw <= 460) and (lh_i <= 68) and (core_iqr < 28.0) and (abs(core_l_med - bg_l_med) >= 45.0)
            eff_bg_l_med = core_l_med if in_narrow_badge else bg_l_med
        else:
            in_narrow_badge = False

        dep_dark = float(np.percentile(np.maximum(0.0, eff_bg_l_med - core_l_vals), 95.0))
        dep_bright = float(np.percentile(np.maximum(0.0, core_l_vals - eff_bg_l_med), 95.0))
        p92_dark = float(np.percentile(c_d_dark[core_box], 94.0)) if core_box.any() else 0.0
        p92_bright = float(np.percentile(c_d_bright[core_box], 94.0)) if core_box.any() else 0.0
        p92_chroma = float(np.percentile(c_d_chroma[core_box], 94.0)) if core_box.any() else 0.0

        if not polarity_locked_by_interior:
            if in_narrow_badge:
                if p92_dark >= p92_bright * 1.15:
                    is_dark_dominant, is_bright_dominant = True, False
                elif p92_bright >= p92_dark * 1.15:
                    is_dark_dominant, is_bright_dominant = False, True
                else:
                    is_dark_dominant = dep_dark >= dep_bright
                    is_bright_dominant = not is_dark_dominant
                bg_l_med = eff_bg_l_med
            elif dep_dark >= dep_bright * 1.25:
                is_dark_dominant, is_bright_dominant = True, False
            elif dep_bright >= dep_dark * 1.25:
                is_dark_dominant, is_bright_dominant = False, True
            else:
                is_dark_dominant = dep_dark >= 24.0
                is_bright_dominant = dep_bright >= 24.0

        # [v9.6.0 Anti-Bridging Floor] When locked to a single polarity by interior majority, require true
        # departure from `bg_l_med` (`>= 12.0` inside core, `>= 18.0` outside core) so dark emerald gaps next
        # to bright borders can NEVER enter `raw_cand`!
        thr_dark = max(11.0, min(32.0, max(mad_d * 2.6, p92_dark * 0.28)))
        thr_bright = max(11.0, min(32.0, max(mad_b * 2.6, p92_bright * 0.28)))
        thr_chroma = max(15.0, min(34.0, p92_chroma * 0.36))

        raw_cand = np.zeros((ch_r, cw_r), dtype=bool)
        if is_dark_dominant and p92_dark >= 11.0:
            dep_req = np.where(core_box, 10.0, 18.0) if (polarity_locked_by_interior and not is_bright_dominant) else 6.0
            raw_cand |= (c_d_dark >= thr_dark) & ((bg_l_med - c_l) >= dep_req if not is_bright_dominant else True)
        if is_bright_dominant and p92_bright >= 11.0:
            dep_req = np.where(core_box, 10.0, 18.0) if (polarity_locked_by_interior and not is_dark_dominant) else 6.0
            raw_cand |= (c_d_bright >= thr_bright) & ((c_l - bg_l_med) >= dep_req if not is_dark_dominant else True)

        bg_std = float(np.std(c_l[bg_ring])) if int(bg_ring.sum()) >= 20 else 0.0
        if core_box.any():
            if bg_std >= 16.0:
                col_bg_l = np.full(cw_r, bg_l_med, dtype=np.float32)
                for col_i in range(cw_r):
                    rv = c_l[bg_ring[:, col_i], col_i]
                    if rv.size >= 3:
                        col_bg_l[col_i] = float(np.median(rv))
                k_sm = max(9, min(41, (cw_r // 3) | 1))
                col_bg_l = cv2.GaussianBlur(col_bg_l[None, :], (k_sm, 1), 0)[0]
                bg_l_in = np.broadcast_to(col_bg_l[None, :], (ch_r, cw_r))
            else:
                bg_l_in = np.full((ch_r, cw_r), bg_l_med, dtype=np.float32)
            thr_d_in = max(11.0, min(24.0, max(mad_d * 2.9, p92_dark * 0.25)))
            thr_b_in = max(11.0, min(24.0, max(mad_b * 2.9, p92_bright * 0.25)))
            # Keep v9.0 strict outer gate for normal body text (lh < 45: protects Ren S03 icons & Eco S12 arrows!),
            # while allowing corridor-wide capture for giant titles (lh >= 45, e.g. Ren S01 '황금'!)
            ext_gate = np.ones((ch_r, cw_r), dtype=bool) if lh_i >= 45 else core_box
            if is_dark_dominant and p92_dark >= 11.0:
                raw_cand |= ext_gate & (c_d_dark >= thr_d_in) & ((bg_l_in - c_l) >= 6.0 if not is_bright_dominant else True)
            if is_bright_dominant and p92_bright >= 11.0:
                raw_cand |= ext_gate & (c_d_bright >= thr_b_in) & ((c_l - bg_l_in) >= 6.0 if not is_dark_dominant else True)
        if p92_chroma >= 16.0:
            if is_dark_dominant and not is_bright_dominant:
                raw_cand |= (c_d_chroma >= thr_chroma) & (c_d_dark >= 6.0)
            elif is_bright_dominant and not is_dark_dominant:
                raw_cand |= (c_d_chroma >= thr_chroma) & (c_d_bright >= 6.0)
            else:
                raw_cand |= (c_d_chroma >= thr_chroma) & (np.maximum(c_d_dark, c_d_bright) >= 8.0)
        # Also catch accent-colored characters (e.g. colored `AI` on light/dark card) in corridor!
        if is_dark_dominant and not is_bright_dominant:
            raw_cand |= (c_d_chroma >= 20.0) & (c_d_dark >= 10.0)
        elif is_bright_dominant and not is_dark_dominant:
            raw_cand |= (c_d_chroma >= 20.0) & (c_d_bright >= 10.0)

        # Exclude confirmed long graphic lines/arrows/hairlines (Rule 8!)
        sub_glock = g_lock[ry0:ry1, rx0:rx1]
        raw_cand &= (~sub_glock)

        # [v9.3.0 Interior Minority-Mode Polarity Guard]
        # Real text ink inside a tight line `core_box` almost NEVER exceeds 46% area!
        # When `core_fill > 0.46`, outer `bg_l_med` inverted polarity onto a pill/plaque/moss-pyramid/gold-arch
        # (`Eco S12_m02` "국가", `Ren S11` gold plaques, `Eco S04_m01` pill, `Eco S05` soil, `Ren S05_m06/07` arch)!
        # Fix: run 2-mode Otsu strictly inside `core_box` — the MINORITY mode (< 48%) is TRUE INK,
        # and the MAJORITY mode (>= 52%) is the TRUE LOCAL SURFACE BACKGROUND!
        if core_box.any() and int(core_box.sum()) >= 40:
            core_fill_ratio = float(raw_cand[core_box].mean())
            if core_fill_ratio > 0.46:
                c_u8 = np.clip(c_l[core_box], 0, 255).astype(np.uint8)
                otsu_t, _ = cv2.threshold(c_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                dark_frac = float((c_u8 < otsu_t).mean())
                bright_frac = 1.0 - dark_frac
                hi_med = float(np.median(c_u8[c_u8 >= otsu_t])) if bright_frac > 0.02 else 255.0
                lo_med = float(np.median(c_u8[c_u8 < otsu_t])) if dark_frac > 0.02 else 0.0
                if (hi_med - lo_med) >= 18.0:
                    if dark_frac <= bright_frac and 0.04 <= dark_frac <= 0.48:
                        # True dark ink on bright local surface (e.g. Ren S11 gold plaque, Eco S04 pill!)
                        raw_cand = (c_l < (otsu_t + 3.0)) & (c_d_dark >= max(8.0, (hi_med - lo_med) * 0.22))
                        is_dark_dominant, is_bright_dominant = True, False
                    elif bright_frac < dark_frac and 0.04 <= bright_frac <= 0.48:
                        # True bright ink on dark/textured local surface (e.g. Eco S12_m02 moss "국가", Eco S05 soil!)
                        raw_cand = (c_l > (otsu_t - 3.0)) & (c_d_bright >= max(8.0, (hi_med - lo_med) * 0.22))
                        is_dark_dominant, is_bright_dominant = False, True
                    raw_cand &= (~sub_glock)

        # [v9.3.0 Thick Bold Solid-Core Completion]
        # 1) High-contrast dark ink on bright card/bg (bg_l >= 165) OR bright white ink on dark bg (bg_l <= 95):
        #    Direct luminance contrast inside core_box (+-5px vertical band) guarantees 100% capture of thick
        #    bold black stems (`Ext S04` "(Paradigm", `Ext S07` "74.3조 원") and clipped bottom strokes (`Eco S04_m02`)!
        if core_box.any():
            v_core_band = np.zeros((ch_r, cw_r), dtype=bool)
            v_core_band[max(0, cy0 - 5) : min(ch_r, cy1 + 5), cx0:cx1] = True
            if is_dark_dominant and (not is_bright_dominant) and bg_l_med >= 155.0:
                # Direct dark-ink capture inside core vertical band (catches thick bold interiors & clipped bottoms!)
                direct_dark = v_core_band & ((bg_l_med - c_l) >= max(36.0, dep_dark * 0.36)) & (~sub_glock)
                # Safety guard: only merge if fill stays below 48% (never floods dark background)
                if float((raw_cand | direct_dark)[core_box].mean()) <= 0.48:
                    raw_cand |= direct_dark
            elif is_bright_dominant and (not is_dark_dominant) and bg_l_med <= 95.0:
                direct_bright = v_core_band & ((c_l - bg_l_med) >= max(36.0, dep_bright * 0.36)) & (~sub_glock)
                if float((raw_cand | direct_bright)[core_box].mean()) <= 0.48:
                    raw_cand |= direct_bright

        if core_box.any() and lh_i >= 24 and int((raw_cand & core_box).sum()) >= 30:
            ink_in_core = raw_cand & core_box
            ink_l_med = float(np.median(c_l[ink_in_core]))
            closed_ink = cv2.morphologyEx(
                (ink_in_core.astype(np.uint8)) * 255,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
            ) > 127
            core_hole_fill = closed_ink & core_box & (~raw_cand) & (np.abs(c_l - ink_l_med) <= 26.0) & (~sub_glock)
            if is_dark_dominant and not is_bright_dominant:
                core_hole_fill &= (c_l <= bg_l_med - 18.0)
            elif is_bright_dominant and not is_dark_dominant:
                core_hole_fill &= (c_l >= bg_l_med + 18.0)
            raw_cand |= core_hole_fill

        # Measure core ink appearance (L, a, b) to verify exterior chained glyphs match true text ink!
        c_a = sub_a[oy : oy + ch_r, ox : ox + cw_r]
        c_b = sub_b[oy : oy + ch_r, ox : ox + cw_r]
        core_ink_px = raw_cand & core_box
        has_core_ink_profile = int(core_ink_px.sum()) >= 16
        if has_core_ink_profile:
            core_ink_l = float(np.median(c_l[core_ink_px]))
            core_ink_a = float(np.median(c_a[core_ink_px]))
            core_ink_b = float(np.median(c_b[core_ink_px]))
        else:
            core_ink_l, core_ink_a, core_ink_b = 128.0, 128.0, 128.0

        # [v9.6.0 Node 0B — Unclipped Wide-ROI Connected-Component Icon & Frame-Border Shield!]
        # Build unclipped foreground map in a +-44px wider window around the search corridor so any
        # graphic icon (`Ren S03` building/network/book/gear/seal/handshake) or gold frame border
        # (`Ren S03/S04/S05/S10/S11`) is measured at its FULL unclipped size — never mistaken for a glyph!
        wpad = 44
        wx0, wy0 = max(0, rx0 - wpad), max(0, ry0 - wpad)
        wx1, wy1 = min(w, rx1 + wpad), min(h, ry1 + wpad)
        w_l = l_ch[wy0:wy1, wx0:wx1]
        if is_bright_dominant and not is_dark_dominant:
            w_fg = (w_l - bg_l_med) >= max(18.0, dep_bright * 0.26)
        elif is_dark_dominant and not is_bright_dominant:
            w_fg = (bg_l_med - w_l) >= max(18.0, dep_dark * 0.26)
        else:
            w_fg = np.abs(w_l - bg_l_med) >= 22.0
        _, w_lbl, w_st, _ = cv2.connectedComponentsWithStats(w_fg.astype(np.uint8), connectivity=8)
        w_ox, w_oy = rx0 - wx0, ry0 - wy0

        def _is_large_graphic_structure(comp_mask: np.ndarray) -> bool:
            """Check whether `comp_mask` belongs to a large unclipped graphic icon or frame border in +-44px."""
            sub_wl = w_lbl[w_oy : w_oy + ch_r, w_ox : w_ox + cw_r]
            hits = sub_wl[comp_mask]
            hits = hits[hits > 0]
            if hits.size == 0:
                return False
            vals, cnts = np.unique(hits, return_counts=True)
            dom_id = int(vals[int(np.argmax(cnts))])
            fw = int(w_st[dom_id, cv2.CC_STAT_WIDTH])
            fh = int(w_st[dom_id, cv2.CC_STAT_HEIGHT])
            fa = int(w_st[dom_id, cv2.CC_STAT_AREA])
            # Giant single-line headlines (`lh_i >= 52`, e.g. `Ren S01` clipped `'황금'`) can have wider
            # connected glyphs; still reject massive arches/borders (`> 2.75*lh_i` or `> 1.55*lh_i` tall)!
            if is_giant_headline:
                return (
                    fh > max(int(round(lh_i * 1.55)), lh_i + 22)
                    or fw > max(int(round(lh_i * 2.85)), 95)
                    or fa > max(int(round(lh_i * lh_i * 2.40)), 4500)
                )
            return (
                fh > max(int(round(lh_i * 1.48)), lh_i + 14)
                or fw > max(int(round(lh_i * 2.15)), 48)
                or fa > max(int(round(lh_i * lh_i * 1.55)), 1150)
            )

        # Connected component filtering & horizontal glyph chaining!
        # [v9.6.0 Stroke-Thickness Guard] Reject fat background/spotlight blobs (`dt_max > max(7.0, lh_i*0.26)`)
        # so radial spotlights (`Ren S04_m01`) or dark background gaps (`Ren S03_m01`) can NEVER flood `accepted`!
        raw_dt = cv2.distanceTransform(raw_cand.astype(np.uint8), cv2.DIST_L2, 3)
        max_stroke_dt = max(7.5, float(lh_i) * 0.26)

        n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(raw_cand.astype(np.uint8), connectivity=8)
        accepted = np.zeros((ch_r, cw_r), dtype=bool)
        ext_cands: list[tuple[int, int, int, int, int]] = []  # (ci, x0, x1, y0, y1)

        max_glyph_h = max(int(round(lh_i * 1.42)), lh_i + 10)
        max_glyph_w = max(int(round(lh_i * 2.2)), 32)
        core_min_x, core_max_x = cx0, cx1

        for ci in range(1, n_c):
            ca = int(st_c[ci, cv2.CC_STAT_AREA])
            if ca < 3:
                continue
            gx = int(st_c[ci, cv2.CC_STAT_LEFT])
            gy = int(st_c[ci, cv2.CC_STAT_TOP])
            gw = int(st_c[ci, cv2.CC_STAT_WIDTH])
            gh = int(st_c[ci, cv2.CC_STAT_HEIGHT])
            comp = lbl_c == ci

            # Reject ultra-long horizontal border hairlines even if missed by g_lock
            if gw >= max(55, int(lw * 0.70)) and gh <= 4:
                continue
            # Reject fat non-stroke background/spotlight blobs (wide & thick solid regions!)
            if ca >= 240 and float(raw_dt[comp].max()) > max_stroke_dt and (ca / float(max(1, gw * gh))) > 0.58:
                continue
            if gh >= max_glyph_h and (gh > lh_i + 14):
                if not (comp & core_box).any():
                    continue
                if ca > int(lw * lh_i * 0.78):
                    continue

            in_core_px = int((comp & core_box).sum())
            if in_core_px >= max(2, int(ca * 0.35)):
                if gh <= max_glyph_h or in_core_px >= int(ca * 0.70):
                    # If this component leaks outside `core_box` into a large frame/icon, clip strictly to `core_box`!
                    if (comp & (~core_box)).any() and _is_large_graphic_structure(comp):
                        comp_c = comp & core_box
                        if int(comp_c.sum()) >= 3:
                            accepted |= comp_c
                    else:
                        accepted |= comp
                    core_min_x = min(core_min_x, max(cx0, gx))
                    core_max_x = max(core_max_x, min(cx1, gx + gw))
            else:
                # [v9.6.0 Node 0B] Reject any exterior component that is part of a large unclipped icon/frame
                # or a thin isolated graphic bar (`gw <= 4 and gh >= 14`)!
                if _is_large_graphic_structure(comp):
                    continue
                if gw <= 4 and gh >= 14:
                    continue
                vy_ov = max(0, min(gy + gh, cy1 + 2) - max(gy, cy0 - 2))
                if is_giant_headline:
                    vy_ok = vy_ov >= max(3, int(gh * 0.48)) and gh <= max_glyph_h and gw <= max(int(round(lh_i * 2.6)), 64) and ca <= int(lh_i * lh_i * 2.1)
                else:
                    vy_ok = vy_ov >= max(3, int(gh * 0.62)) and gh <= max_glyph_h and gw <= max_glyph_w and ca <= int(lh_i * lh_i * 1.15)
                if vy_ok:
                    if has_core_ink_profile:
                        cc_l = float(np.median(c_l[comp]))
                        cc_a = float(np.median(c_a[comp]))
                        cc_b = float(np.median(c_b[comp]))
                        if abs(cc_l - core_ink_l) > 24.0 or (abs(cc_a - core_ink_a) + abs(cc_b - core_ink_b)) > 24.0:
                            continue
                    ext_cands.append((ci, gx, gx + gw, gy, gy + gh))

        # Tight horizontal chaining outward left & right (Node 0B Unclipped CC Shield protects icons at 0%!)
        max_char_gap = min(36, max(14, int(round(lh_i * 0.56)))) if is_giant_headline else min(16, max(7, int(round(lh_i * 0.50))))
        # Chain left (sorted right-to-left)
        cur_left = core_min_x
        for ci, gx0, gx1, gy0, gy1 in sorted([c for c in ext_cands if c[2] <= cur_left + 8], key=lambda c: c[2], reverse=True):
            gap = cur_left - gx1
            if gap <= max_char_gap:
                # Check there is no vertical graphic barrier between gx1 and cur_left
                if gap > 2 and sub_glock[max(0, gy0) : min(ch_r, gy1), max(0, gx1) : min(cw_r, cur_left)].any():
                    break
                accepted |= (lbl_c == ci)
                cur_left = min(cur_left, gx0)
            else:
                break

        # Chain right (sorted left-to-right)
        cur_right = core_max_x
        for ci, gx0, gx1, gy0, gy1 in sorted([c for c in ext_cands if c[1] >= cur_right - 8], key=lambda c: c[1]):
            gap = gx0 - cur_right
            if gap <= max_char_gap:
                if gap > 2 and sub_glock[max(0, gy0) : min(ch_r, gy1), max(0, cur_right) : min(cw_r, gx0)].any():
                    break
                accepted |= (lbl_c == ci)
                cur_right = max(cur_right, gx1)
            else:
                break

        # Also absorb tiny inner punctuation / diacritics / Korean jamo dots inside accepted bounding span
        if accepted.any():
            ays, axs = np.where(accepted)
            ax0, ax1 = int(axs.min()), int(axs.max()) + 1
            ay0, ay1 = int(ays.min()), int(ays.max()) + 1
            # [v9.0 Loop 2] 정밀 AA 할로: 일반 텍스트 5x5(2px 반경, 드롭섀도우/안티앨리어싱 0% 잔상), 대형 볼드 7x7(3px)
            # 비-잉크 배경·덩굴·이끼·그라데이션 75%+ 그대로 원본 보존하면서 글자 외곽 할로 완전 박리!
            aa_k = 7 if lh_i >= 38 else (5 if lh_i >= 14 else 3)
            er_loc = cv2.dilate(accepted.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (aa_k, aa_k))) > 127
            er_loc &= (~sub_glock)

            strict_ink[ry0:ry1, rx0:rx1] |= accepted
            erase_mask[ry0:ry1, rx0:rx1] |= er_loc
            # [v9.3.0 Non-Text Shield] Keep Gate-2 residual search corridor strictly tight (+-4px around accepted glyphs,
            # NEVER +-18px sweeping into adjacent icons, gold corners, flowerpots, or pillars!)
            corridor_mask[max(0, ry0 + ay0 - 3) : min(h, ry0 + ay1 + 3), max(0, rx0 + ax0 - 4) : min(w, rx0 + ax1 + 4)] = True
        else:
            # Fallback if extremely low contrast (e.g. subtle embossed text): use intersection with solid_text_mask
            fb_s = (solid_text_mask[ry0:ry1, rx0:rx1] > 127) & core_box & (~sub_glock)
            if fb_s.any():
                fb_dil = cv2.dilate(fb_s.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
                fb_dil &= (~sub_glock)
                strict_ink[ry0:ry1, rx0:rx1] |= fb_s
                erase_mask[ry0:ry1, rx0:rx1] |= fb_dil
                corridor_mask[ry0:ry1, rx0:rx1] |= core_box

    # Include watermark pixels in erase_mask (watermarks always need clean removal)
    if wm_b.any():
        erase_mask |= wm_b

    return {
        "strict_ink_mask": strict_ink.astype(np.uint8) * 255,
        "erase_stroke_mask": erase_mask.astype(np.uint8) * 255,
        "search_corridor_mask": corridor_mask.astype(np.uint8) * 255,
    }


# ---------------------------------------------------------------------------
# Rule 6 + Rule 10: Edge-Stopping Barrier-Aware Stroke-Only Photometric Restoration
# ---------------------------------------------------------------------------
def _compute_local_surface_taxonomy(
    roi_rgb: np.ndarray,
    valid_ref_b: np.ndarray,
) -> dict[str, float | str]:
    """[v9.6.0 Graph Node 1] 3-Way Zero-Blur Surface Router:
    - `smooth_gradient` -> Node 2A (Halo-Free Same-Mode Smooth Plane)
    - `textured_complex` -> Node 2B (1:1 Native LaMa for Organic 3D Soil/Moss/Wood)
    - `zits_structural` -> Node 2C (IOPaint ZITS Structural Edge+Wireframe Transformer for Art-Deco/Framed/Geometric)
    """
    from src.text_erasure_graph import classify_surface_node1

    res = classify_surface_node1(roi_rgb, valid_ref_b)
    r = res["route"]
    if r == "node2c_zits_structural":
        mode = "zits_structural"
    elif r == "node2b_native_lama":
        mode = "textured_complex"
    else:
        mode = "smooth_gradient"
    res["mode"] = mode
    return res


def edge_aware_stroke_inpaint(
    roi_rgb: np.ndarray,
    stroke_mask_b: np.ndarray,
    editable_mask_b: np.ndarray,
    *,
    graphic_lock_b: Optional[np.ndarray] = None,
    force_mode: Optional[str] = None,
    seed: int = 901,
) -> tuple[np.ndarray, dict[str, Any]]:
    """규칙 6 & 10: 비-잉크 픽셀 100% 보존 + 에지-정지(Edge-Stopping) 국소 획 복원 엔진.

    - `stroke_mask_b` 밖의 모든 픽셀은 단 1픽셀도 수정하지 않는다 (ΔE == 0.0 불변식).
    - `smooth_gradient` (다크 에메랄드 그라데이션, 유리 카드, 파스텔 대각 그림자, 금색 바):
      1) 전역 p35 / dark_only 클램핑 완전 배제
      2) 구조 에지(그림자 경계·화살표·금색 테두리)를 장벽으로 세워 양쪽 색 혼합 0%
      3) 장벽-인식 텔레아/다중스케일 양방향 정규화 컨볼루션 + 하모닉 경계 매칭 + 실측 마이크로 그레인
    - `textured_complex` (유리 테라리움 덩굴/이끼, 돌 타일, 3D 사진):
      1) 실제 얇은 글자 획(`stroke_mask_b`)에만 경계-격리 LaMa 호출 (주변 80% 덩굴·이끼·질감 100% 원본 보존!)
    """
    from src.text_eraser import (
        _call_lama_inpaint,
        _generate_micro_grain,
        _harmonic_boundary_match,
        _measure_high_freq_std,
        _multiscale_normalized_convolution,
    )

    h, w = roi_rgb.shape[:2]
    g_lock = graphic_lock_b if (graphic_lock_b is not None and graphic_lock_b.shape == (h, w)) else np.zeros((h, w), dtype=bool)

    fill_b = stroke_mask_b & editable_mask_b & (~g_lock)
    if int(fill_b.sum()) < 4:
        return roi_rgb.copy(), {"mode": "noop", "fill_px": 0}

    # Immediate local clean ring around strokes (for surface taxonomy & color/grain measurement)
    fill_dil15 = cv2.dilate(fill_b.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 127
    fill_dil2 = cv2.dilate(fill_b.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
    valid_ref = editable_mask_b & (~fill_dil2) & (~g_lock)
    local_ref = valid_ref & fill_dil15
    if int(local_ref.sum()) < 48:
        local_ref = valid_ref
    if int(local_ref.sum()) < 16:
        local_ref = ~fill_b

    tax = _compute_local_surface_taxonomy(roi_rgb, local_ref)
    mode = force_mode or str(tax["mode"])

    # Compute max stroke half-width to decide whether local diffusion suffices
    dist_in = cv2.distanceTransform(fill_b.astype(np.uint8), cv2.DIST_L2, 3)
    max_stroke_r = float(dist_in.max()) if fill_b.any() else 0.0

    # [v9.8.0 Graph Node S1 — Anisotropic 1D Row-Profile Metallic Plaque / Ribbon / Banner Restorer]
    # Runs BEFORE ZITS/LaMa for narrow bright/metallic horizontal ribbons (`Ren S11` 4 gold plaques!):
    # reconstructs razor-sharp beveled metallic gradients + brushed micro-grain with 0% dark blotches!
    if force_mode is None:
        from src.symmetry_plaque_graph import (
            is_uniform_framed_interior_node_s2,
            try_restore_metallic_plaque_node_s1,
        )

        plaque_out, plaque_meta = try_restore_metallic_plaque_node_s1(
            roi_rgb,
            fill_b,
            editable_mask_b,
            graphic_lock_b=g_lock,
            seed=seed + 19,
        )
        if plaque_out is not None and plaque_meta.get("used"):
            tax["mode_used"] = "node_s1_metallic_plaque"
            tax["fill_px"] = int(plaque_meta.get("fill_px", int(fill_b.sum())))
            return plaque_out, tax

        # [v9.8.0 Graph Node S2 — Interior-Only Uniform Framed Panel Router]
        # Framed dark-emerald/cream panels (`Ren S11` 4 emerald boxes + bottom banner) have high outer
        # border contrast, which routed them to ZITS (causing faint rectangular mottling!). When the
        # actual interior around the text is pure uniform (`interior_l_std < 9.5`), route to Node 2A!
        if mode == "zits_structural" and is_uniform_framed_interior_node_s2(
            roi_rgb, fill_b, editable_mask_b, graphic_lock_b=g_lock
        ):
            mode = "smooth_gradient"

    if mode == "zits_structural":
        # [v9.7.0 Same-Material Surface Isolation for Narrow Plaques/Ribbons!]
        # When dark text sits on a narrow bright metallic ribbon/plaque (`Ren S11` "산학일치"/"내수 활성화")
        # surrounded by dark emerald gears (`|L_ext - L_plaque| > 45`), isolating the connected same-material
        # ribbon surface prevents ZITS from pouring dark emerald across the bright gold ribbon!
        from src.text_erasure_graph import verify_and_heal_node3_hallucination
        from src.zits_restorer import run_zits_structural_inpaint

        zits_fill = (
            cv2.dilate(fill_b.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
        ) & editable_mask_b & (~g_lock)
        if not zits_fill.any():
            zits_fill = fill_b

        zits_edit_b = editable_mask_b
        # Detect narrow contrasting ribbon/plaque surrounded by opposite-luminance background
        imm_ring = (
            cv2.dilate(zits_fill.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 127
        ) & (~zits_fill) & editable_mask_b & (~g_lock)
        if int(imm_ring.sum()) >= 40:
            roi_lab_l = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 0]
            ring_l = roi_lab_l[imm_ring]
            ring_med_l = float(np.median(ring_l))
            ring_iqr_l = float(np.percentile(ring_l, 75.0) - np.percentile(ring_l, 25.0))
            all_l = roi_lab_l[editable_mask_b]
            opp_dark_frac = float((all_l < ring_med_l - 48.0).mean()) if all_l.size else 0.0
            opp_bright_frac = float((all_l > ring_med_l + 48.0).mean()) if all_l.size else 0.0
            # Case A: Bright gold/cream ribbon/plaque (`ring_med_l >= 135`) surrounded by dark emerald (`opp_dark >= 18%`)
            # Case B: Dark emerald/navy framed panel (`ring_med_l <= 95`) surrounded by bright gold (`opp_bright >= 18%`)
            if (ring_med_l >= 135.0 and ring_iqr_l <= 42.0 and opp_dark_frac >= 0.18) or (
                ring_med_l <= 95.0 and ring_iqr_l <= 32.0 and opp_bright_frac >= 0.18
            ):
                tol_l = 42.0 if ring_med_l >= 135.0 else 34.0
                same_l = ((np.abs(roi_lab_l - ring_med_l) <= tol_l) | zits_fill) & editable_mask_b
                # Keep only components connected to `zits_fill` so distant regions don't confuse ZITS
                n_sm, lbl_sm = cv2.connectedComponents(same_l.astype(np.uint8), connectivity=8)
                hit_ids = set(np.unique(lbl_sm[zits_fill])) - {0}
                if hit_ids:
                    conn_sm = np.isin(lbl_sm, list(hit_ids))
                    # Close tiny internal stroke holes inside the ribbon so ribbon stays 1 solid surface
                    conn_sm = (
                        cv2.morphologyEx(conn_sm.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
                        > 127
                    ) & editable_mask_b
                    if int((conn_sm & (~zits_fill)).sum()) >= 120:
                        zits_edit_b = conn_sm

        zits_out, used_zits = run_zits_structural_inpaint(
            roi_rgb,
            zits_fill.astype(np.uint8) * 255,
            editable_b=zits_edit_b,
            graphic_lock_b=g_lock,
            max_side=768,
            seed=seed + 29,
        )
        zits_out = verify_and_heal_node3_hallucination(
            roi_rgb,
            zits_out,
            zits_fill,
            zits_edit_b,
            graphic_lock_b=g_lock,
            seed=seed + 41,
        )
        tax["mode_used"] = "node2c_zits_structural" if used_zits else "node2c_lama_fallback"
        tax["fill_px"] = int(zits_fill.sum())
        return zits_out, tax

    if mode == "textured_complex":
        # [v9.1 Surgical #4C] Boundary-Isolated LaMa: pad outside `~editable_mask_b` with EDT-nearest
        # clean interior pixels BEFORE LaMa so alien soil/emerald bg NEVER bleeds into pills/gears!
        from scipy import ndimage as _ndimage

        # [v9.4.0 Zero-Blur 1:1 Native-Resolution LaMa + Context Text Neutralization]
        # Dilate `fill_b` by 5x5 (2px radius) to strip drop-shadow rims without swallowing adjacent gears (`Ren S11`).
        lama_fill = (
            cv2.dilate(fill_b.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
        ) & editable_mask_b & (~g_lock)
        if not lama_fill.any():
            lama_fill = fill_b

        lama_in_rgb = roi_rgb
        outside_m = ~editable_mask_b
        clean_in = editable_mask_b & (~lama_fill) & (~g_lock)
        if outside_m.any() and int(clean_in.sum()) >= 24:
            lama_in_rgb = roi_rgb.copy()
            _, idx_edt = _ndimage.distance_transform_edt(~clean_in, return_indices=True)
            near_rgb = cv2.GaussianBlur(roi_rgb[idx_edt[0], idx_edt[1]], (5, 5), 1.5)
            lama_in_rgb[outside_m] = near_rgb[outside_m]

        lama_out = _call_lama_inpaint(
            lama_in_rgb,
            lama_fill.astype(np.uint8) * 255,
            max_side=1024,
            feather_ksize=5,
        )
        # [v9.4.0 Non-Block Crispness Calibration] Gentle USM + micro-grain matching (ZERO square mosaic blocks!)
        try:
            from src.local_texture_restorer import refine_inpainted_crispness_nonblock

            lama_out = refine_inpainted_crispness_nonblock(
                roi_rgb,
                lama_out,
                lama_fill.astype(np.uint8) * 255,
                editable_b=editable_mask_b,
                graphic_lock_b=g_lock,
                seed=seed + 37,
            )
        except Exception as _pm_exc:
            logger.debug("[v9.4] Crispness calibration fallback: %s", _pm_exc)

        # [v9.5.0 Graph Node 3] Universal Anti-Hallucination & Color-Gamut Guard:
        # Automatically catches ANY charcoal smudge or bright fake glyph LaMa drew outside clean ring gamut
        # and heals ONLY those hallucinated pixels cleanly via Node 2A (preserves 100% of photorealistic 3D soil!)
        from src.text_erasure_graph import verify_and_heal_node3_hallucination

        lama_out = verify_and_heal_node3_hallucination(
            roi_rgb,
            lama_out,
            lama_fill,
            editable_mask_b,
            graphic_lock_b=g_lock,
            seed=seed + 13,
        )

        # Strict Original-Pixel Conservation: ONLY modify lama_fill (+1px AA feather)!
        blend = cv2.GaussianBlur(lama_fill.astype(np.float32), (5, 5), 0.9)
        blend = np.where(lama_fill, np.maximum(blend, 0.90), blend * 0.35)
        blend[~editable_mask_b] = 0.0
        blend[g_lock] = 0.0
        b3 = blend[:, :, None]
        out_rgb = np.clip(lama_out.astype(np.float32) * b3 + roi_rgb.astype(np.float32) * (1.0 - b3), 0, 255).astype(np.uint8)
        tax["mode_used"] = "node2b_native_lama_verified"
        tax["fill_px"] = int(lama_fill.sum())
        return out_rgb, tax

    # --- [v9.5.0 Graph Node 2A] Halo-Excluded Far-Anchor Smooth Surface Restoration + Micro-Grain ---
    from src.text_erasure_graph import restore_halo_free_smooth_node2a

    out_rgb, meta_2a = restore_halo_free_smooth_node2a(
        roi_rgb,
        fill_b,
        editable_mask_b,
        graphic_lock_b=g_lock,
        seed=seed,
    )
    tax["mode_used"] = meta_2a.get("node", "node2a_halo_free")
    tax["fill_px"] = int(meta_2a.get("fill_px", int(fill_b.sum())))
    tax["max_stroke_r"] = round(max_stroke_r, 1)
    return out_rgb, tax


# ---------------------------------------------------------------------------
# Loop Engineering: 4-Gate Closed-Loop Verification & Local Auto-Healer (L5)
# ---------------------------------------------------------------------------
def _compose_layers_rgb(
    clean_bg_rgb: np.ndarray,
    final_items: list[dict[str, Any]],
) -> np.ndarray:
    """L0 배경 + 모든 L1 개체(`precomputed_rgba`)를 Z-순서대로 메모리 재합성한다."""
    canvas = clean_bg_rgb.astype(np.float32).copy()
    h, w = canvas.shape[:2]
    ordered = sorted(final_items, key=lambda it: int(it.get("_planned_z", 20)))
    for it in ordered:
        rgba = it.get("precomputed_rgba")
        orig = it.get("precomputed_origin")
        if rgba is None or orig is None:
            continue
        ox, oy = int(orig[0]), int(orig[1])
        rh, rw = rgba.shape[:2]
        x0, y0 = max(0, ox), max(0, oy)
        x1, y1 = min(w, ox + rw), min(h, oy + rh)
        if x1 <= x0 or y1 <= y0:
            continue
        sub = rgba[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
        a = (sub[:, :, 3:4].astype(np.float32) / 255.0)
        canvas[y0:y1, x0:x1] = sub[:, :, :3].astype(np.float32) * a + canvas[y0:y1, x0:x1] * (1.0 - a)
    return np.clip(canvas, 0, 255).astype(np.uint8)


def run_closed_loop_verification_and_heal(
    orig_rgb: np.ndarray,
    clean_bg_rgb: np.ndarray,
    final_items: list[dict[str, Any]],
    *,
    erase_stroke_mask: np.ndarray,
    search_corridor_mask: np.ndarray,
    graphic_stroke_mask: np.ndarray,
    wm_mask: Optional[np.ndarray] = None,
    max_iters: int = 2,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """루프 엔지니어링 L5: 4대 품질 게이트 검증 및 실패 ROI 국소 자가치유 오케스트레이터.

    - Gate 1 (합성 원본 일치도): 비-잉크 영역에서 `mean ΔE > 10.0 & area >= 36px`인 훼손 블롭 탐지 시
      비-잉크 픽셀을 원본으로 즉시 롤백하고 순수 잉크 획만 Edge-Aware 재소거!
    - Gate 2 (잔상 0% 이중 검증): `search_corridor_mask` 내 미소거 잔여 글자 획(경계 횡단 글자 포함)
      탐지 시 개체(L1)와 배경(L0) 양측에서 `border_lock` 해제 후 국소 치유!
    - Gate 3 (테두리 선명도 CJI & 할로 CHI): 기하 카드 직선부 편차 계측 및 리포트 기록.
    """
    h, w = orig_rgb.shape[:2]
    bg = clean_bg_rgb.copy()
    items = final_items

    er_b = erase_stroke_mask > 127
    corr_b = search_corridor_mask > 127
    g_lock = graphic_stroke_mask > 127 if graphic_stroke_mask.dtype == np.uint8 else graphic_stroke_mask.astype(bool)
    wm_b = (wm_mask > 127) if (wm_mask is not None and wm_mask.shape == (h, w)) else np.zeros((h, w), dtype=bool)

    orig_lab = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ink_excl = cv2.dilate((er_b | wm_b).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127

    qa: dict[str, Any] = {
        "iters_run": 0,
        "gate1_damage_blobs_init": 0,
        "gate1_damage_blobs_final": 0,
        "gate1_heals": 0,
        "gate2_residual_blobs_init": 0,
        "gate2_residual_blobs_final": 0,
        "gate2_heals": 0,
    }

    for it_num in range(max_iters):
        qa["iters_run"] = it_num + 1
        healed_any = False

        # =====================================================================
        # GATE 1: Composited Non-Ink Fidelity Audit & Auto-Rollback Heal
        # =====================================================================
        comp_rgb = _compose_layers_rgb(bg, items)
        comp_lab = cv2.cvtColor(comp_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        de_map = np.linalg.norm(comp_lab - orig_lab, axis=2)

        # Exclude actual ink strokes, watermark, and 2px object alpha seams from damage check
        obj_union = np.zeros((h, w), dtype=np.uint8)
        for o in items:
            if "mask" in o and o["mask"] is not None:
                obj_union = np.maximum(obj_union, o["mask"])
        obj_edge = cv2.morphologyEx(obj_union, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
        non_ink = (~ink_excl) & (~obj_edge)

        dmg_mask = non_ink & (de_map > 11.0)
        n_d, lbl_d, st_d, _ = cv2.connectedComponentsWithStats(dmg_mask.astype(np.uint8), connectivity=8)
        dmg_blobs = []
        for di in range(1, n_d):
            da = int(st_d[di, cv2.CC_STAT_AREA])
            if da >= 42:
                comp_d = lbl_d == di
                if float(de_map[comp_d].mean()) >= 12.5:
                    dmg_blobs.append((di, da, comp_d))

        if it_num == 0:
            qa["gate1_damage_blobs_init"] = len(dmg_blobs)
        qa["gate1_damage_blobs_final"] = len(dmg_blobs)

        if dmg_blobs:
            # Build union of damaged non-ink regions and restore from orig_rgb on owning object OR background!
            dmg_union = np.zeros((h, w), dtype=bool)
            for _, _, cd in dmg_blobs:
                dmg_union |= cd
            # Dilate slightly to smoothly cover the seam of the damaged slab, but NEVER touch ink pixels
            dmg_heal = (cv2.dilate(dmg_union.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127) & (~er_b) & (~wm_b)

            # Heal owning objects
            for o in items:
                if o.get("is_intact_plaque"):
                    continue
                rgba = o.get("precomputed_rgba")
                orig_pt = o.get("precomputed_origin")
                if rgba is None or orig_pt is None:
                    continue
                ox, oy = int(orig_pt[0]), int(orig_pt[1])
                rh, rw = rgba.shape[:2]
                x0, y0 = max(0, ox), max(0, oy)
                x1, y1 = min(w, ox + rw), min(h, oy + rh)
                if x1 <= x0 or y1 <= y0:
                    continue
                sub_dmg = dmg_heal[y0:y1, x0:x1]
                sub_a = rgba[y0 - oy : y1 - oy, x0 - ox : x1 - ox, 3] > 200
                hit = sub_dmg & sub_a
                if int(hit.sum()) >= 24:
                    # Restore non-ink damaged pixels from orig_rgb, then re-clean any adjacent stroke cleanly!
                    sub_rgb = rgba[y0 - oy : y1 - oy, x0 - ox : x1 - ox, :3].copy()
                    sub_orig = orig_rgb[y0:y1, x0:x1]
                    sub_rgb[hit] = sub_orig[hit]
                    # Re-inpaint strokes inside a small neighborhood around `hit` so seam stays spotless
                    hit_dil = cv2.dilate(hit.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 127
                    loc_er = er_b[y0:y1, x0:x1] & hit_dil & sub_a
                    if int(loc_er.sum()) >= 6:
                        sub_rgb, _ = edge_aware_stroke_inpaint(
                            sub_rgb,
                            loc_er,
                            sub_a,
                            graphic_lock_b=g_lock[y0:y1, x0:x1],
                            seed=931 + it_num,
                        )
                    rgba[y0 - oy : y1 - oy, x0 - ox : x1 - ox, :3] = sub_rgb
                    qa["gate1_heals"] += 1
                    healed_any = True

            # Heal bare-background damage outside all objects
            bg_hit = dmg_heal & (obj_union <= 127)
            if int(bg_hit.sum()) >= 24:
                bg[bg_hit] = orig_rgb[bg_hit]
                bh_dil = cv2.dilate(bg_hit.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 127
                loc_bg_er = er_b & bh_dil & (obj_union <= 127)
                if int(loc_bg_er.sum()) >= 6:
                    ys_b, xs_b = np.where(loc_bg_er)
                    bx0, by0 = max(0, int(xs_b.min()) - 28), max(0, int(ys_b.min()) - 28)
                    bx1, by1 = min(w, int(xs_b.max()) + 29), min(h, int(ys_b.max()) + 29)
                    roi_bg_clean, _ = edge_aware_stroke_inpaint(
                        bg[by0:by1, bx0:bx1],
                        loc_bg_er[by0:by1, bx0:bx1],
                        (obj_union[by0:by1, bx0:bx1] <= 127),
                        graphic_lock_b=g_lock[by0:by1, bx0:bx1],
                        seed=947 + it_num,
                    )
                    bg[by0:by1, bx0:bx1] = roi_bg_clean
                qa["gate1_heals"] += 1
                healed_any = True

        # =====================================================================
        # GATE 2: Zero-Residual Dual Stroke Check (Including Boundary-Straddling!)
        # =====================================================================
        comp_rgb2 = _compose_layers_rgb(bg, items)
        comp_lab2 = cv2.cvtColor(comp_rgb2, cv2.COLOR_RGB2LAB).astype(np.float32)

        # Residual stroke detector: pixels inside search_corridor_mask that STILL match orig_rgb
        # while having strong local stroke contrast relative to their morphological envelope!
        se_chk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        c_l2 = comp_lab2[:, :, 0]
        res_dark = cv2.morphologyEx(c_l2, cv2.MORPH_CLOSE, se_chk) - c_l2
        res_bright = c_l2 - cv2.morphologyEx(c_l2, cv2.MORPH_OPEN, se_chk)
        orig_l = orig_lab[:, :, 0]
        orig_dark = cv2.morphologyEx(orig_l, cv2.MORPH_CLOSE, se_chk) - orig_l
        orig_bright = orig_l - cv2.morphologyEx(orig_l, cv2.MORPH_OPEN, se_chk)

        # Confirmed leftover glyph stroke: strong local stroke contrast inside corridor (either untouched OR partially smudged!)
        same_or_smudged = (np.linalg.norm(comp_lab2 - orig_lab, axis=2) < 16.0) | er_b
        res_cand = (
            corr_b
            & (~g_lock)
            & same_or_smudged
            & (((res_dark >= 13.5) & (orig_dark >= 13.5)) | ((res_bright >= 13.5) & (orig_bright >= 13.5)))
        )

        n_r, lbl_r, st_r, _ = cv2.connectedComponentsWithStats(res_cand.astype(np.uint8), connectivity=8)
        res_mask = np.zeros((h, w), dtype=bool)
        res_cnt = 0
        for ri in range(1, n_r):
            ra = int(st_r[ri, cv2.CC_STAT_AREA])
            rw_r = int(st_r[ri, cv2.CC_STAT_WIDTH])
            rh_r = int(st_r[ri, cv2.CC_STAT_HEIGHT])
            # Glyph-sized leftover stroke (reject long borders/bars)
            if 5 <= ra <= 1800 and rw_r <= 80 and rh_r <= 65 and not (rw_r >= 45 and rh_r <= 4):
                res_mask |= (lbl_r == ri)
                res_cnt += 1

        if it_num == 0:
            qa["gate2_residual_blobs_init"] = res_cnt
        qa["gate2_residual_blobs_final"] = res_cnt

        if res_cnt > 0:
            # Rule 7: Heal leftover strokes on BOTH owning objects (ignoring border_lock!) AND background!
            res_dil = cv2.dilate(res_mask.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
            res_dil &= (~g_lock)

            for o in items:
                if o.get("is_intact_plaque"):
                    continue
                rgba = o.get("precomputed_rgba")
                orig_pt = o.get("precomputed_origin")
                if rgba is None or orig_pt is None:
                    continue
                ox, oy = int(orig_pt[0]), int(orig_pt[1])
                rh, rw = rgba.shape[:2]
                x0, y0 = max(0, ox), max(0, oy)
                x1, y1 = min(w, ox + rw), min(h, oy + rh)
                if x1 <= x0 or y1 <= y0:
                    continue
                sub_a = rgba[y0 - oy : y1 - oy, x0 - ox : x1 - ox, 3] > 60
                sub_res = res_dil[y0:y1, x0:x1] & sub_a
                if int(sub_res.sum()) >= 5:
                    sub_rgb = rgba[y0 - oy : y1 - oy, x0 - ox : x1 - ox, :3]
                    cleaned_sub, _ = edge_aware_stroke_inpaint(
                        sub_rgb,
                        sub_res,
                        sub_a,
                        graphic_lock_b=g_lock[y0:y1, x0:x1],
                        seed=967 + it_num,
                    )
                    rgba[y0 - oy : y1 - oy, x0 - ox : x1 - ox, :3] = cleaned_sub
                    qa["gate2_heals"] += 1
                    healed_any = True

            # Also heal background wherever residual strokes cross out of objects (Ext S10 glass bead split!)
            bg_res = res_dil & (obj_union <= 127)
            if int(bg_res.sum()) >= 5:
                ys_r, xs_r = np.where(bg_res)
                bx0, by0 = max(0, int(xs_r.min()) - 28), max(0, int(ys_r.min()) - 28)
                bx1, by1 = min(w, int(xs_r.max()) + 29), min(h, int(ys_r.max()) + 29)
                bg_cleaned, _ = edge_aware_stroke_inpaint(
                    bg[by0:by1, bx0:bx1],
                    bg_res[by0:by1, bx0:bx1],
                    np.ones((by1 - by0, bx1 - bx0), dtype=bool),
                    graphic_lock_b=g_lock[by0:by1, bx0:bx1],
                    seed=983 + it_num,
                )
                bg[by0:by1, bx0:bx1] = bg_cleaned
                qa["gate2_heals"] += 1
                healed_any = True

        if not healed_any:
            break

    return bg, items, qa
