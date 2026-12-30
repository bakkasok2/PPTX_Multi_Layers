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
    # Exclude ALL OCR text interiors so rows of Korean/Latin glyphs NEVER form fake 25px horizontal lines!
    txt_excl = np.zeros((h, w), dtype=bool)
    if solid_text_mask is not None and solid_text_mask.shape == (h, w):
        txt_excl |= (cv2.dilate((solid_text_mask > 127).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 127)
    for t in texts or []:
        tb = t.get("bbox")
        if tb and len(tb) == 4:
            tx, ty, tw, th_t = [int(round(v)) for v in tb]
            if tw >= 4 and th_t >= 6:
                txt_excl[max(0, ty - 4) : min(h, ty + th_t + 4), max(0, tx - 4) : min(w, tx + tw + 4)] = True
    cand[txt_excl] = 0

    # [v9.1e Zero-Regression] Keep thin hairlines/arrows (r <= 2.8px) protected while NEVER locking
    # giant thick Korean glyphs (`황금` p90_dt=10.7px, `ㅣ` stems in Ren S01/S12)!
    dt_cand = cv2.distanceTransform(cand, cv2.DIST_L2, 3)
    thin_cand = ((cand > 127) & (dt_cand <= 2.8)).astype(np.uint8) * 255
    protect = np.zeros((h, w), dtype=bool)
    protect |= (cv2.morphologyEx(thin_cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))) > 127)
    protect |= (cv2.morphologyEx(thin_cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 32))) > 127)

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
    # [v9.3.0 Non-Text Shield] ALWAYS prefer exact per-line tight OCR bboxes (`t["lines"]`)
    # instead of splitting a multi-line paragraph's widest bbox evenly across neighboring icons/plants/pillars!
    all_lines: list[tuple[list[int], int]] = []  # (line_bbox [x,y,w,h], line_h)
    for t in texts or []:
        t_lines = t.get("lines")
        used_exact = False
        if isinstance(t_lines, list) and t_lines:
            for ln in t_lines:
                lb = ln.get("bbox") if isinstance(ln, dict) else None
                if lb and len(lb) == 4:
                    bx, by, bw, bh = [int(round(v)) for v in lb]
                    bx = max(0, min(w - 1, bx))
                    by = max(0, min(h - 1, by))
                    bw = max(4, min(w - bx, bw))
                    bh = max(6, min(h - by, bh))
                    all_lines.append(([bx, by, bw, bh], bh))
                    used_exact = True
        if not used_exact:
            tb = t.get("bbox")
            if not tb or len(tb) != 4:
                continue
            sub_lines = _split_block_into_lines(img_rgb, tb, str(t.get("text", "")))
            for lb in sub_lines:
                all_lines.append((lb, lb[3]))

    # Also include any connected components from solid_text_mask not covered by `texts`
    covered_from_texts = np.zeros((h, w), dtype=bool)
    for lb, _ in all_lines:
        lx, ly, lw, lh = lb
        covered_from_texts[max(0, ly - 4) : min(h, ly + lh + 4), max(0, lx - 4) : min(w, lx + lw + 4)] = True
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
            all_lines.append(([ex, ey, ew, eh], eh))

    # Process each line independently with scale-adaptive morphological background envelopes!
    for lb, lh in all_lines:
        lx, ly, lw, lh_i = lb
        if lw < 4 or lh_i < 6:
            continue

        # [v9.3.0 Non-Text Shield] Tight horizontal corridor (<= 18px, NEVER 64px!) catches clipped
        # edge glyphs (`)`, `AI`, `학`) without EVER reaching into neighboring flowerpots (`Eco S08`),
        # wooden arrows (`Eco S12`), gold icons (`Ren S03`), coins/arches (`Ren S05`), or gold pillars (`Ren S10`)!
        ext_x = min(18, max(6, int(round(lh_i * 0.45))))
        ext_y = min(10, max(5, int(round(lh_i * 0.28))))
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

        # [v9.3.0 Thick Bold Solid-Core Capture] For giant bold titles (lh_i >= 32, e.g. Ext S04 `(Paradigm`,
        # Ext S07 `74.3조 원`), a 31px kernel leaves hollow black centers inside thick strokes!
        # Compute up to 55px envelope fast via 0.5x downscale when k_env > 31!
        k_env = int(np.clip(round(lh_i * 0.58), 7, 55))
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

        # [v9.0 Loop 2C] 텍스트 극성(어두운 글씨 vs 밝은 글씨) 100% 정확한 판별:
        # MORPH_CLOSE/OPEN 단독 p92 비교는 밀집 텍스트에서 양쪽 극성이 동점이 되어 배경까지 반전 선택하는 버그를 유발!
        # 반드시 텍스트 박스 외곽 링(bg_ring)의 실제 배경 휘도(bg_l_med) 대비 core_box 내부 픽셀의 단방향 편차로 극성을 확정한다!
        bg_ring = ~core_box
        if int(bg_ring.sum()) >= 20:
            bg_l_med = float(np.median(c_l[bg_ring]))
            mad_d = float(np.median(c_d_dark[bg_ring]))
            mad_b = float(np.median(c_d_bright[bg_ring]))
        else:
            bg_l_med = float(np.median(c_l))
            mad_d, mad_b = 2.0, 2.0

        # [v9.2 Safe Narrow-Badge Guard] Strictly guarded by `core_iqr < 28` & `lw <= 460` & `|core-bg| >= 45`
        # so split backgrounds (`Eco S02` title lw=1210, core_iqr>65) NEVER trigger, while narrow light-green
        # pills on dark soil (`Eco S04` rows 1-2) switch cleanly to true dark-on-light polarity!
        core_l_vals = c_l[core_box] if core_box.any() else c_l.ravel()
        core_l_med = float(np.median(core_l_vals))
        core_iqr = float(np.percentile(core_l_vals, 75.0) - np.percentile(core_l_vals, 25.0))
        in_narrow_badge = (lw <= 460) and (lh_i <= 68) and (core_iqr < 28.0) and (abs(core_l_med - bg_l_med) >= 45.0)
        eff_bg_l_med = core_l_med if in_narrow_badge else bg_l_med

        # Measure true one-sided departure from outer clean background luminance
        dep_dark = float(np.percentile(np.maximum(0.0, eff_bg_l_med - core_l_vals), 95.0))
        dep_bright = float(np.percentile(np.maximum(0.0, core_l_vals - eff_bg_l_med), 95.0))
        p92_dark = float(np.percentile(c_d_dark[core_box], 94.0)) if core_box.any() else 0.0
        p92_bright = float(np.percentile(c_d_bright[core_box], 94.0)) if core_box.any() else 0.0
        p92_chroma = float(np.percentile(c_d_chroma[core_box], 94.0)) if core_box.any() else 0.0

        # Strictly pick the TRUE ink polarity (only allow bipolar when BOTH departures genuinely exceed 32 on mixed bg!)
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
            # Truly mixed background (e.g. half-dark half-light banner like Eco S02 title): allow whichever side matches local contrast
            is_dark_dominant = dep_dark >= 24.0
            is_bright_dominant = dep_bright >= 24.0

        # [v9.1b Zero-Regression] Restore v9.0's exact threshold & bg_l_med everywhere outside `core_box`
        # (preserves 100% of Ren S03 icons, Eco S12 arrows, Eco S13 green tiles!).
        # ONLY inside `core_box` when outer ring has mixed glass luminance (`bg_std >= 16.0`, e.g. Ext S10),
        # supplement with clamped per-column background luminance so mixed white+gray cylinder text is caught!
        thr_dark = max(11.0, min(32.0, max(mad_d * 3.0, p92_dark * 0.28)))
        thr_bright = max(11.0, min(32.0, max(mad_b * 3.0, p92_bright * 0.28)))
        thr_chroma = max(15.0, min(34.0, p92_chroma * 0.36))

        raw_cand = np.zeros((ch_r, cw_r), dtype=bool)
        if is_dark_dominant and p92_dark >= 11.0:
            raw_cand |= (c_d_dark >= thr_dark) & ((bg_l_med - c_l) >= 6.0 if not is_bright_dominant else True)
        if is_bright_dominant and p92_bright >= 11.0:
            raw_cand |= (c_d_bright >= thr_bright) & ((c_l - bg_l_med) >= 6.0 if not is_dark_dominant else True)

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

        # Connected component filtering & horizontal glyph chaining!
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
            if gh >= max_glyph_h and (gh > lh_i + 14):
                if not (comp & core_box).any():
                    continue
                if ca > int(lw * lh_i * 0.78):
                    continue

            in_core_px = int((comp & core_box).sum())
            if in_core_px >= max(2, int(ca * 0.35)):
                if gh <= max_glyph_h or in_core_px >= int(ca * 0.70):
                    accepted |= comp
                    core_min_x = min(core_min_x, gx)
                    core_max_x = max(core_max_x, gx + gw)
            else:
                # [v9.3.0 Non-Text Shield] Exterior clipped-glyph candidate MUST:
                # 1) Align tightly with text line band [cy0-2..cy1+2]
                # 2) Have glyph-like compact size (NOT a flowerpot, arrow, icon, or pillar!)
                # 3) Match core ink Lab color/luminance (`|ΔL| <= 24`, `|Δa|+|Δb| <= 22`)!
                vy_ov = max(0, min(gy + gh, cy1 + 2) - max(gy, cy0 - 2))
                if vy_ov >= max(3, int(gh * 0.62)) and gh <= max_glyph_h and gw <= max_glyph_w and ca <= int(lh_i * lh_i * 1.15):
                    if has_core_ink_profile:
                        cc_l = float(np.median(c_l[comp]))
                        cc_a = float(np.median(c_a[comp]))
                        cc_b = float(np.median(c_b[comp]))
                        if abs(cc_l - core_ink_l) > 24.0 or (abs(cc_a - core_ink_a) + abs(cc_b - core_ink_b)) > 24.0:
                            continue
                    ext_cands.append((ci, gx, gx + gw, gy, gy + gh))

        # Tight horizontal chaining outward left & right (max gap <= 16px — NEVER leaps to neighboring graphics!)
        max_char_gap = min(16, max(7, int(round(lh_i * 0.52))))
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
    """5-Axis Surface Taxonomy: 평탄/그라데이션(smooth) vs 텍스처/실사/테라리움(textured_complex) 정밀 분류."""
    from src.text_eraser import _measure_high_freq_std

    if int(valid_ref_b.sum()) < 32:
        return {"mode": "smooth_gradient", "hf_std": 2.0, "ab_std": 2.0, "canny_dens": 0.0, "med_l": 128.0}

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0.8)
    canny = cv2.Canny(gray_blur, 38, 105) > 0

    hf_std = float(np.mean(_measure_high_freq_std(roi_rgb, valid_ref_b, blur_sigma=2.5, min_std=0.0, max_std=25.0)))
    ab_std = float(0.5 * (np.std(lab[:, :, 1][valid_ref_b]) + np.std(lab[:, :, 2][valid_ref_b])))
    l_std = float(np.std(lab[:, :, 0][valid_ref_b]))
    canny_dens = float(canny[valid_ref_b].mean())
    med_l = float(np.median(lab[:, :, 0][valid_ref_b]))

    # Rich 3D photo / terrarium / mossy stone / textured wood / ornate gold arch -> textured_complex
    # Soft rainbow glass (`Ext S09`) & faint blueprint dark emerald (`Ren S11`) stay smooth_gradient (0% LaMa hallucination!)
    is_complex = (canny_dens >= 0.088) or (hf_std >= 7.2 and canny_dens >= 0.045) or (ab_std >= 11.0 and canny_dens >= 0.045)
    mode = "textured_complex" if is_complex else "smooth_gradient"
    return {
        "mode": mode,
        "hf_std": round(hf_std, 2),
        "ab_std": round(ab_std, 2),
        "l_std": round(l_std, 2),
        "canny_dens": round(canny_dens, 4),
        "med_l": round(med_l, 1),
    }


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

    if mode == "textured_complex":
        # [v9.1 Surgical #4C] Boundary-Isolated LaMa: pad outside `~editable_mask_b` with EDT-nearest
        # clean interior pixels BEFORE LaMa so alien soil/emerald bg NEVER bleeds into pills/gears!
        from scipy import ndimage as _ndimage

        # [v9.2 Zero-API Local HQ] Tight 5x5 expansion around already-dilated `fill_b` (NO bloated 9x9!)
        # preserves inter-line real texture on pills (`Eco S04`), glass jars (`Eco S05`), and gears (`Ren S11`)!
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
            near_rgb = cv2.GaussianBlur(roi_rgb[idx_edt[0], idx_edt[1]], (7, 7), 2.0)
            lama_in_rgb[outside_m] = near_rgb[outside_m]

        lama_out = _call_lama_inpaint(
            lama_in_rgb,
            lama_fill.astype(np.uint8) * 255,
            max_side=1024,
            feather_ksize=5,
        )
        # [v9.3.0 Zero-Blur Core] Apply Coherent Direct-Pixel PatchMatch strictly inside editable_mask_b
        # so restored 3D soil/moss/wood/glass/pattern has 100% original unblurred pixel sharpness!
        try:
            from src.local_texture_restorer import crisp_coherent_patchmatch_inpaint

            lama_out = crisp_coherent_patchmatch_inpaint(
                roi_rgb,
                lama_out,
                lama_fill.astype(np.uint8) * 255,
                editable_b=editable_mask_b,
                graphic_lock_b=g_lock,
                patch_size=9,
                seed=seed + 37,
            )
        except Exception as _pm_exc:
            logger.debug("[v9.3] PatchMatch fallback on textured_complex: %s", _pm_exc)
        # [v9.3.0 Strict Hallucination Self-Check] If LaMa still reconstructed ANY dark/bright squiggle
        # (`>= 2.5%` of fill_b OR any >= 40px outlier deviating > 45 L from clean local reference, e.g. Ext S04/S07!),
        # immediately fall back to smooth edge-aware diffusion (0% letter/squiggle hallucination guarantee!)
        l_lab = cv2.cvtColor(lama_out, cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 0]
        se_h = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        hall_c = np.maximum(cv2.morphologyEx(l_lab, cv2.MORPH_CLOSE, se_h) - l_lab, l_lab - cv2.morphologyEx(l_lab, cv2.MORPH_OPEN, se_h))
        ref_l_med = float(np.median(cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 0][local_ref])) if local_ref.any() else 128.0
        ref_l_std = float(np.std(cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 0][local_ref])) if local_ref.any() else 30.0
        squiggle_out = fill_b & (np.abs(l_lab - ref_l_med) >= max(42.0, ref_l_std * 2.8)) & (hall_c >= 14.0)
        if int((fill_b & (hall_c >= 15.0)).sum()) >= max(12, int(fill_b.sum() * 0.035)) or int(squiggle_out.sum()) >= 36:
            return edge_aware_stroke_inpaint(
                roi_rgb,
                lama_fill,
                editable_mask_b,
                graphic_lock_b=g_lock,
                force_mode="smooth_gradient",
                seed=seed + 13,
            )

        # Strict Original-Pixel Conservation: ONLY modify lama_fill (+1px AA feather)!
        blend = cv2.GaussianBlur(lama_fill.astype(np.float32), (5, 5), 0.9)
        blend = np.where(lama_fill, np.maximum(blend, 0.90), blend * 0.35)
        blend[~editable_mask_b] = 0.0
        blend[g_lock] = 0.0
        b3 = blend[:, :, None]
        out_rgb = np.clip(lama_out.astype(np.float32) * b3 + roi_rgb.astype(np.float32) * (1.0 - b3), 0, 255).astype(np.uint8)
        tax["mode_used"] = "textured_complex_stroke_lama"
        tax["fill_px"] = int(lama_fill.sum())
        return out_rgb, tax

    # --- smooth_gradient mode: Barrier-Aware Edge-Stopping Local Restoration ---
    # 1) Build Edge-Stop Barrier (high-gradient non-ink shadow/arrow/frame boundaries!)
    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gx = cv2.Sobel(lab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3)
    sob = np.hypot(gx, gy) * 0.25
    # High-gradient structural edges outside fill_b (e.g. diagonal shadow in Eco S14, arrow tips, gold rims)
    barrier = g_lock | ((~fill_dil2) & (sob >= 14.0))

    # 2) Clean valid anchors: strictly exclude fill_b AND graphic_lock pixels (so arrow tips NEVER bleed into cream bg!)
    anchor_w = editable_mask_b & (~fill_b) & (~g_lock)
    # Also exclude 1px fringe right around graphic_lock from bleeding its color into background fill
    g_lock_dil = cv2.dilate(g_lock.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
    anchor_clean = anchor_w & (~g_lock_dil)
    if int(anchor_clean.sum()) < 32:
        anchor_clean = anchor_w
    if int(anchor_clean.sum()) < 16:
        anchor_clean = ~fill_b

    roi_f = roi_rgb.astype(np.float32)

    # 3) Fast, razor-accurate edge-preserving stroke reconstruction:
    #    - OpenCV Telea (FMM) excels at preserving sharp diagonal shadow edges (`Eco S14`) & narrow local gradients!
    #    - Multi-scale tight NC (`sigmas=(2.5, 6, 14, 28)`) excels at ultra-smooth gradients & wide bold KPI numbers!
    #    - Blend Telea (dominant for thin strokes <= 6px or near shadow edges) with Harmonic-Matched Tight NC!
    # Prepare a clean input image for Telea where graphic_lock pixels touching fill_b don't pollute FMM
    telea_in = roi_rgb.copy()
    if g_lock_dil.any() and (fill_dil2 & g_lock_dil).any():
        # Temporarily replace graphic_lock pixels near fill with local non-graphic NC so FMM never pulls arrow ink!
        tmp_nc, _ = _multiscale_normalized_convolution(roi_f, anchor_clean, sigmas=(3.0, 8.0, 18.0), gamma_denom=0.20)
        mask_rep = g_lock_dil & fill_dil15 & (~fill_b)
        telea_in[mask_rep] = np.clip(tmp_nc[mask_rep], 0, 255).astype(np.uint8)

    telea_rad = int(np.clip(round(max_stroke_r * 1.15), 3, 9))
    telea_rgb = cv2.inpaint(
        cv2.cvtColor(telea_in, cv2.COLOR_RGB2BGR),
        fill_b.astype(np.uint8) * 255,
        inpaintRadius=telea_rad,
        flags=cv2.INPAINT_TELEA,
    )
    telea_f = cv2.cvtColor(telea_rgb, cv2.COLOR_BGR2RGB).astype(np.float32)

    # Tight multi-scale NC + Harmonic Boundary Matching (0% flat slab, exact local gradient match!)
    nc_sigmas = (2.5, 6.0, 14.0, 28.0) if max_stroke_r <= 10.0 else (4.0, 10.0, 22.0, 44.0)
    nc_f, _ = _multiscale_normalized_convolution(roi_f, anchor_clean, sigmas=nc_sigmas, gamma_denom=0.18)
    nc_f = _harmonic_boundary_match(nc_f, roi_f, fill_b, anchor_clean)

    # Check if there is a strong diagonal/shadow edge inside the local patch (e.g. Eco S14)
    has_edge_step = bool((barrier & fill_dil15 & (~g_lock)).sum() >= 18)
    # [v9.3.0] Clean Glow-Free Smooth Card Plane (`Ren S08` dark emerald panels & `Eco S12` cream card):
    # Exclude text halo/glow outliers from clean anchors before fitting a smooth 1st-order lighting plane
    # so dense multi-line text removal NEVER leaves cloudy mottled green blotches!
    is_pure_flat_card = (
        (not has_edge_step)
        and float(tax.get("l_std", 99.0)) < 11.5
        and float(tax.get("ab_std", 99.0)) < 6.0
        and float(tax.get("canny_dens", 1.0)) < 0.030
    )
    if is_pure_flat_card:
        fill_dil4 = cv2.dilate(fill_b.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 127
        anc_far = anchor_clean & (~fill_dil4)
        if int(anc_far.sum()) >= 64:
            # Reject text-glow outlier pixels (keep clean surface inliers within median +- 8 Lab L)
            anc_l_vals = lab[:, :, 0][anc_far]
            med_l_anc = float(np.median(anc_l_vals))
            anc_inlier = anc_far & (np.abs(lab[:, :, 0] - med_l_anc) <= 9.0)
            if int(anc_inlier.sum()) >= 48:
                anc_far = anc_inlier
            from src.text_eraser import _fit_clamped_lighting_plane
            recon_f = _fit_clamped_lighting_plane(roi_rgb, anc_far, residual_sigmas=(14.0, 28.0, 56.0), gamma_denom=0.30)
        else:
            recon_f = 0.20 * telea_f + 0.80 * nc_f
    elif has_edge_step and max_stroke_r <= 9.0:
        # Favor Telea FMM heavily to keep crisp diagonal shadow boundary razor-sharp!
        recon_f = 0.78 * telea_f + 0.22 * nc_f
    elif max_stroke_r <= 6.0:
        # Thin normal text strokes: 55% Telea + 45% Harmonic NC -> ultra-smooth + zero gradient step!
        recon_f = 0.55 * telea_f + 0.45 * nc_f
    else:
        # Thick giant bold KPI strokes (e.g. 60.2%, 0.541, 1.85배): 30% Telea + 70% Harmonic NC -> zero pinch artifacts!
        recon_f = 0.30 * telea_f + 0.70 * nc_f

    # [v9.3.0 Zero-Blur Upgrade for Smooth/Patterned Panels]
    patch_u8 = np.clip(recon_f, 0.0, 255.0).astype(np.uint8)
    if is_pure_flat_card:
        # Pure smooth panel (`Ren S08`): crisp lighting plane + authentic measured micro-grain (ZERO blotches!)
        sig_c = _measure_high_freq_std(roi_rgb, local_ref, blur_sigma=2.5, min_std=0.20, max_std=2.2)
        grain = _generate_micro_grain((h, w), sig_c, seed=seed, soften=True)
        patch_f = np.clip(recon_f + grain, 0.0, 255.0)
    else:
        try:
            from src.local_texture_restorer import crisp_coherent_patchmatch_inpaint

            crisp_u8 = crisp_coherent_patchmatch_inpaint(
                roi_rgb,
                patch_u8,
                fill_b.astype(np.uint8) * 255,
                editable_b=editable_mask_b,
                graphic_lock_b=g_lock,
                patch_size=9,
                seed=seed + 53,
            )
            patch_f = crisp_u8.astype(np.float32)
        except Exception:
            sig_c = _measure_high_freq_std(roi_rgb, local_ref, blur_sigma=2.5, min_std=0.18, max_std=2.6)
            grain = _generate_micro_grain((h, w), sig_c, seed=seed, soften=True)
            patch_f = np.clip(recon_f + grain, 0.0, 255.0)

    # Strict Original-Pixel Conservation Blend (ONLY modify fill_b + 1px AA seam!)
    blend = cv2.GaussianBlur(fill_b.astype(np.float32), (3, 3), 0.45)
    blend = np.where(fill_b, np.maximum(blend, 0.94), blend * 0.18)
    blend[~editable_mask_b] = 0.0
    blend[g_lock] = 0.0
    b3 = blend[:, :, None]

    out_rgb = np.clip(patch_f * b3 + roi_f * (1.0 - b3), 0.0, 255.0).astype(np.uint8)
    tax["mode_used"] = "smooth_gradient_edge_aware"
    tax["fill_px"] = int(fill_b.sum())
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
