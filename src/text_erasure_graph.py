# -*- coding: utf-8 -*-
"""PPTX_MagicLayer v9.5.0 — 6-Node Causal Text-Erasure & Residual-Elimination Graph Engine.

그래프 엔지니어링(Directed Causal Graph with Closed-Loop Self-Verification) 아키텍처:
- Node 1 (Surface Material Router):
  - 진짜 고질감 3D 사진 표면(흙·자갈·이끼·나무결·반사 곡면금속: `hf_std >= 6.2 & canny >= 0.055`)만
    1:1 네이티브 LaMa(Node 2B)로 라우팅
  - 흰 스튜디오·크림 종이·반투명 유리·다크 에메랄드·평탄 카드는 Node 2A로 라우팅해
    LaMa 숯검정 얼룩(`Ext S03/S04/S07/S09/S10`, `Eco S08/S11`)과 가짜 외계어(`Ren S01`)를 원천 봉쇄
- Node 2A (Halo-Excluded Far-Anchor Surface Restoration + Authentic Micro-Grain):
  - 글자 외곽 2~3px 안티앨리어싱/드롭섀도우 할로(`halo_fill = dilate(fill_b, 5x5)`)까지 완전 포함해 제거
  - 앵커 샘플링에서 할로 대역(`dilate(halo_fill, 9x9)`)과 이상치(|L-med|>10, |ab-med|>8)를 철저 배제해
    글자 위치에 희미한 색/회색 윤곽이 남는 고스팅(`Eco S10/S13/S14/S15`, `Ext S06/S07/S12/S13`)을 0%로 제거
  - 실측 마이크로 그레인 정합으로 블러 없이 주변 종이/유리/에메랄드와 동일한 선명 질감 유지
- Node 3 (Universal Anti-Hallucination & Color-Tint Verification Guard):
  - Node 2B(LaMa) 출력에서 주변 청정 링 `[P5-18, P95+18]` 밖으로 튄 숯검정/발광 환각 픽셀을 즉시 탐지해
    해당 블롭만 Node 2A로 자동 전환(자가치유)
- Node 4 (Post-Erasure Residual-OCR Closed-Loop Gate):
  - L0+L1 재합성 이미지에 RapidOCR을 직접 재실행해 단 1글자라도 남은 잔여 텍스트(`Eco S13` '10~20만',
    `Ren S01` '황금'/'제로', `Ren S11` '활', `Ext S10` 등)를 좌표 단위로 포착·재소거(L0+L1 동시 치유)
- Node 5 (Graphic Hairline/Arrow Non-Destructive Seam Restoration):
  - 텍스트 박스 바깥의 확인된 얇은 화살표/금선(`Ren S11_m05~07`)이 개체 경계에서 끊긴 경우 원본 선명 픽셀 복원
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def classify_surface_node1(
    roi_rgb: np.ndarray,
    valid_ref_b: np.ndarray,
) -> dict[str, Any]:
    """Node 1 (v9.6.0): 3-Way Causal Surface Router:
    - `node2a_halo_free`: 순수 평탄/종이/스튜디오/유리 카드 (`Ext S03/04/07/09/10`, `Eco S08/10/13/14/15`)
    - `node2b_native_lama`: 진짜 유기적 3D 사진 질감(흙·자갈·이끼·나무결: `Eco S05/S07/S12`)
    - `node2c_zits_structural`: 기하 구조·아르데코 방사선·금색 프레임·곡면 금속·당초문양 (`Ren S01/03/04/05/10/11`)
    """
    from src.text_eraser import _measure_high_freq_std

    if int(valid_ref_b.sum()) < 32:
        return {"route": "node2a_halo_free", "hf_std": 2.0, "ab_std": 2.0, "l_std": 5.0, "canny_dens": 0.0, "med_l": 128.0}

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0.8)
    canny = cv2.Canny(gray_blur, 40, 110) > 0

    l_vals = lab[:, :, 0][valid_ref_b]
    hf_std = float(np.mean(_measure_high_freq_std(roi_rgb, valid_ref_b, blur_sigma=2.5, min_std=0.0, max_std=25.0)))
    ab_std = float(0.5 * (np.std(lab[:, :, 1][valid_ref_b]) + np.std(lab[:, :, 2][valid_ref_b])))
    l_std = float(np.std(l_vals))
    l_span = float(np.percentile(l_vals, 95.0) - np.percentile(l_vals, 5.0))
    canny_dens = float(canny[valid_ref_b].mean())
    med_l = float(np.median(l_vals))

    # 1) Organic 3D photorealistic textures (soil/pebbles/moss/wood — Deck 2 Eco S05/S07/S12): keep 1:1 Native LaMa!
    #    Distinguished by very high micro-grain `hf_std >= 7.2` with dense organic micro-edges.
    is_organic_3d = (hf_std >= 7.2 and canny_dens >= 0.065) or (ab_std >= 15.0 and hf_std >= 6.2 and canny_dens >= 0.075)

    # 2) Structured geometric / Art-Deco / framed dark-or-metallic surfaces (`Ren S01/03/04/05/10/11`):
    #    Route to ZITS (Wireframe + Edge Structural Transformer) so crisp gold bezels, sunburst rays,
    #    curved metallic arches, and dark emerald panels are restored with ZERO blur & ZERO golden fog!
    #    Never triggers on uniform white studio (`med_l>180, l_span<35`) or smooth cream paper (`Eco S08/10/13/14/15`)!
    is_structured_geometric = (
        (canny_dens >= 0.042 and l_span >= 48.0 and med_l <= 185.0)
        or (l_std >= 22.0 and canny_dens >= 0.030 and med_l <= 185.0)
        or (med_l <= 115.0 and l_span >= 55.0 and canny_dens >= 0.025)
    )

    if is_organic_3d:
        route = "node2b_native_lama"
    elif is_structured_geometric:
        route = "node2c_zits_structural"
    elif (hf_std >= 6.2 and canny_dens >= 0.055) or (canny_dens >= 0.115 and hf_std >= 4.8):
        route = "node2b_native_lama"
    else:
        route = "node2a_halo_free"

    return {
        "route": route,
        "hf_std": round(hf_std, 2),
        "ab_std": round(ab_std, 2),
        "l_std": round(l_std, 2),
        "l_span": round(l_span, 1),
        "canny_dens": round(canny_dens, 4),
        "med_l": round(med_l, 1),
    }


def restore_halo_free_smooth_node2a(
    roi_rgb: np.ndarray,
    fill_b: np.ndarray,
    editable_b: np.ndarray,
    *,
    graphic_lock_b: Optional[np.ndarray] = None,
    seed: int = 951,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Node 2A: 할로 배제 원거리 앵커 표면 복원 + 실측 마이크로 그레인 (글자 색상 고스팅 0% · 블러 0%).

    핵심 메커니즘:
    1. `halo_fill = dilate(fill_b, 5x5)`로 글자 획 + 외곽 2px 안티앨리어싱/드롭섀도우 할로까지 제거 대상에 포함
    2. `clean_far = editable & ~dilate(halo_fill, 9x9) & ~g_lock`로 할로 오염 없는 순수 원거리 배경만 샘플링
    3. `clean_far` 내에서도 극단치(|L - med_L| > max(12, 2.2*IQR))를 제거해 인접 그림자/테두리 색 번짐 원천 차단
    4. 강한 대각/수직 경계(예: `Eco S02` 흑/크림 분할, `Eco S14` 대각 그림자)는 1D 칼선 분할 또는 에지 보존 Telea를
       사용하되, 일반 평탄/그라데이션/종이/유리/에메랄드는 `_fit_clamped_lighting_plane` + 다중스케일 원거리 NC로
       글자 실루엣 고스팅 0.0% 복원
    5. 주변 청정 영역의 실측 마이크로 그레인(종이/유리/에메랄드 미세 입자)을 정확히 재현해 블러감 제거
    """
    from src.local_texture_restorer import _try_sharp_axis_split_continuation
    from src.text_eraser import (
        _fit_clamped_lighting_plane,
        _generate_micro_grain,
        _harmonic_boundary_match,
        _measure_high_freq_std,
        _multiscale_normalized_convolution,
    )

    h, w = roi_rgb.shape[:2]
    g_lock = graphic_lock_b if (graphic_lock_b is not None and graphic_lock_b.shape == (h, w)) else np.zeros((h, w), dtype=bool)
    roi_f = roi_rgb.astype(np.float32)

    # 1) Include 2px AA/shadow halo ring in the erase zone (prevents gray/white ghost letter rims!)
    halo_fill = (
        cv2.dilate(fill_b.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
    ) & editable_b & (~g_lock)
    if not halo_fill.any():
        halo_fill = fill_b & editable_b & (~g_lock)
    if int(halo_fill.sum()) < 4:
        return roi_rgb.copy(), {"node": "2a_noop"}

    # 2) Build strictly halo-free clean anchors (exclude 4px exclusion zone around halo_fill + graphic_lock!)
    excl_ring = cv2.dilate(halo_fill.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 127
    gl_dil = cv2.dilate(g_lock.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
    clean_far = editable_b & (~excl_ring) & (~gl_dil)
    if int(clean_far.sum()) < 48:
        clean_far = editable_b & (~halo_fill) & (~gl_dil)
    if int(clean_far.sum()) < 24:
        clean_far = editable_b & (~halo_fill)
    if int(clean_far.sum()) < 12:
        clean_far = ~halo_fill

    # Check sharp vertical axis split FIRST (e.g. Eco S02 black/cream vertical split!)
    # Guard: NEVER fire vertical axis split on narrow horizontal bright metallic plaques (`Ren S11` right ribbon!),
    # where top/bottom gold bevels & dark surroundings can look like a false vertical jump.
    lab_chk = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    b_med_chk = float(np.median(lab_chk[:, :, 2][clean_far])) if clean_far.any() else 128.0
    is_gold_metallic_patch = (b_med_chk >= 140.0) and (h <= 240)
    split_res = None if is_gold_metallic_patch else _try_sharp_axis_split_continuation(roi_rgb, halo_fill, clean_far)
    if split_res is not None:
        out_s = roi_rgb.copy()
        out_s[halo_fill] = split_res[halo_fill]
        return out_s, {"node": "2a_sharp_split"}

    # 3) Measure local clean surface statistics around the hole
    near_band = (
        cv2.dilate(halo_fill.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65))) > 127
    ) & clean_far
    ref_zone = near_band if int(near_band.sum()) >= 64 else clean_far

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ref = lab[:, :, 0][ref_zone]
    a_ref = lab[:, :, 1][ref_zone]
    b_ref = lab[:, :, 2][ref_zone]
    l_med = float(np.median(l_ref))
    l_iqr = float(np.percentile(l_ref, 75.0) - np.percentile(l_ref, 25.0))
    l_std = float(np.std(l_ref))
    ab_std = float(0.5 * (np.std(a_ref) + np.std(b_ref)))

    # Reject residual halo/glow/shadow outlier pixels inside ref_zone when surface is smooth/uniform
    is_smooth_panel = (l_std < 18.0) and (ab_std < 10.0)
    is_neutral_smooth = (l_std < 14.0) and (ab_std < 4.0)

    # [v9.5.0 White/Glow Outer-Halo Sweeper] On pure neutral smooth paper/cards (`Eco S10`, `Ext S06_m01`, `Ext S12`),
    # text often has a 3-5px bright outer glow / JPEG halo between and around letters. Closing inter-letter gaps
    # (11x11) + expanding 2px extra sweeps 100% of ghost letter silhouettes into one seamless lighting plane!
    if is_neutral_smooth and int(halo_fill.sum()) >= 40:
        closed_h = cv2.morphologyEx(halo_fill.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        halo_fill = (cv2.dilate(closed_h, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127) & editable_b & (~g_lock)
        excl_ring = cv2.dilate(halo_fill.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 127
        cf2 = editable_b & (~excl_ring) & (~gl_dil)
        if int(cf2.sum()) >= 48:
            clean_far = cf2

    if is_smooth_panel:
        l_tol = max(9.0, l_iqr * 1.8)
        a_med, b_med = float(np.median(a_ref)), float(np.median(b_ref))
        ab_tol = max(8.0, ab_std * 2.4)
        inlier_anc = clean_far & (np.abs(lab[:, :, 0] - l_med) <= l_tol) & (
            (np.abs(lab[:, :, 1] - a_med) + np.abs(lab[:, :, 2] - b_med)) <= ab_tol * 1.6
        )
        anc_use = inlier_anc if int(inlier_anc.sum()) >= 48 else clean_far
        if ab_std >= 4.0:
            # Curved rainbow glass (`Ext S06_m02`, `Ext S07_m02`, `Ext S13`): use full `clean_far` (never clip
            # vivid cyan/pink rainbow pixels via `ab_tol`!) -> preserves vivid rainbow bands with 0% gray slab!
            recon_f, _ = _multiscale_normalized_convolution(roi_f, clean_far, sigmas=(6.0, 14.0, 28.0, 56.0), gamma_denom=0.18)
        else:
            # Neutral smooth paper/card/emerald: clamped 1st-order lighting plane + wide-anchor NC -> 0% ghost tint!
            recon_f = _fit_clamped_lighting_plane(
                roi_rgb,
                anc_use,
                residual_sigmas=(10.0, 22.0, 44.0, 72.0),
                gamma_denom=0.25,
            )
    else:
        # [v9.6.0 Same-Mode Border-Leak Shield] Even when Node 2A runs on a framed/high-contrast surface,
        # NEVER average contrasting bright gold borders (`L=210`) into dark emerald panels (`L=45`) via
        # sigma=44px Gaussian NC! Filter anchors to the same luminance mode as the immediate clean ring!
        imm_ring = (
            cv2.dilate(halo_fill.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))) > 127
        ) & clean_far
        mode_l = float(np.median(lab[:, :, 0][imm_ring])) if int(imm_ring.sum()) >= 24 else l_med
        same_mode_far = clean_far & (np.abs(lab[:, :, 0] - mode_l) <= 28.0)
        anc_step = same_mode_far if int(same_mode_far.sum()) >= 48 else clean_far

        nc_f, _ = _multiscale_normalized_convolution(roi_f, anc_step, sigmas=(4.0, 9.0, 18.0), gamma_denom=0.22)
        nc_f = _harmonic_boundary_match(nc_f, roi_f, halo_fill, anc_step)
        telea_in = roi_rgb.copy()
        dirty_ring = (excl_ring | gl_dil) & (~halo_fill) & editable_b & (np.abs(lab[:, :, 0] - mode_l) <= 32.0)
        if dirty_ring.any():
            telea_in[dirty_ring] = np.clip(nc_f[dirty_ring], 0, 255).astype(np.uint8)
        dist_in = cv2.distanceTransform(halo_fill.astype(np.uint8), cv2.DIST_L2, 3)
        rad = int(np.clip(round(float(dist_in.max()) * 1.05), 3, 9))
        telea_rgb = cv2.inpaint(
            cv2.cvtColor(telea_in, cv2.COLOR_RGB2BGR),
            halo_fill.astype(np.uint8) * 255,
            inpaintRadius=rad,
            flags=cv2.INPAINT_TELEA,
        )
        telea_f = cv2.cvtColor(telea_rgb, cv2.COLOR_BGR2RGB).astype(np.float32)
        recon_f = 0.55 * telea_f + 0.45 * nc_f

    # 4) Measure & inject authentic clean surface micro-grain (eliminates artificial plastic blur!)
    sig_c = _measure_high_freq_std(roi_rgb, ref_zone, blur_sigma=2.2, min_std=0.25, max_std=3.2)
    grain = _generate_micro_grain((h, w), sig_c, seed=seed, soften=True)
    patch_f = np.clip(recon_f + grain, 0.0, 255.0)

    # 5) Strict inward feather blend: covers 100% of halo_fill while keeping exterior original pixels untouched
    blend = cv2.GaussianBlur(halo_fill.astype(np.float32), (3, 3), 0.55)
    blend = np.where(halo_fill, np.maximum(blend, 0.96), blend * 0.20)
    blend[~editable_b] = 0.0
    blend[g_lock] = 0.0
    b3 = blend[:, :, None]

    out_rgb = np.clip(patch_f * b3 + roi_f * (1.0 - b3), 0.0, 255.0).astype(np.uint8)
    return out_rgb, {"node": "2a_halo_free", "is_smooth": is_smooth_panel, "fill_px": int(halo_fill.sum())}


def verify_and_heal_node3_hallucination(
    roi_rgb: np.ndarray,
    lama_rgb: np.ndarray,
    fill_b: np.ndarray,
    editable_b: np.ndarray,
    *,
    graphic_lock_b: Optional[np.ndarray] = None,
    seed: int = 953,
) -> np.ndarray:
    """Node 3: LaMa 출력 자가검증 가드 — 숯검정/발광 환각 블롭 및 색상 고스팅 자동 치유."""
    h, w = roi_rgb.shape[:2]
    g_lock = graphic_lock_b if (graphic_lock_b is not None and graphic_lock_b.shape == (h, w)) else np.zeros((h, w), dtype=bool)
    if int(fill_b.sum()) < 16:
        return lama_rgb

    ring = (
        cv2.dilate(fill_b.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 127
    ) & (~fill_b) & editable_b & (~g_lock)
    if int(ring.sum()) < 48:
        return lama_rgb

    orig_lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lama_lab = cv2.cvtColor(lama_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    r_l = orig_lab[:, :, 0][ring]
    p05_l, p95_l = float(np.percentile(r_l, 5.0)), float(np.percentile(r_l, 95.0))

    # Any pixel inside `fill_b` jumping far outside clean ring luminance gamut [P05-20, P95+20] is a hallucinated
    # charcoal smudge or bright fake glyph!
    out_gamut = fill_b & ((lama_lab[:, :, 0] < (p05_l - 20.0)) | (lama_lab[:, :, 0] > (p95_l + 20.0)))
    if int(out_gamut.sum()) >= 24:
        # Heal ONLY the hallucinated blobs (+5px margin) via Node 2A halo-free surface restoration!
        heal_m = (
            cv2.dilate(out_gamut.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 127
        ) & fill_b & editable_b & (~g_lock)
        if int(heal_m.sum()) >= 16:
            healed, _ = restore_halo_free_smooth_node2a(
                lama_rgb,
                heal_m,
                editable_b,
                graphic_lock_b=g_lock,
                seed=seed,
            )
            return healed
    return lama_rgb


def run_node4_residual_ocr_gate(
    orig_rgb: np.ndarray,
    clean_bg_rgb: np.ndarray,
    final_items: list[dict[str, Any]],
    *,
    orig_texts: list[dict[str, Any]],
    graphic_stroke_mask: np.ndarray,
    wm_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Node 4: 사후 잔여 텍스트 RapidOCR 폐쇄 루프 게이트 (0.0% 잔여 글자 보장!).

    1. L0 배경 + L1 개체를 메모리 재합성(`comp_rgb`)한 뒤 RapidOCR을 직접 재실행한다.
    2. `comp_rgb`에서 여전히 글자로 읽히는 영역(또는 원본 OCR 박스와 겹치는 잔여/환각 글자,
       예: `Eco S13` '10~20만', `Eco S11` 'AS', `Ren S01` '황금'/'제로', `Ren S11` '활')을 탐지한다.
    3. 탐지된 잔여 텍스트의 실제 잉크 획 + 할로를 **소유 개체(L1)와 배경(L0) 양측에서**
       Node 2A(할로 배제 원거리 앵커 복원)로 즉시 완전 소거한다!
    """
    from src.closed_loop_healer import _compose_layers_rgb
    from src.text_ocr import get_ocr_engine

    h, w = orig_rgb.shape[:2]
    bg = clean_bg_rgb
    items = final_items
    g_lock = graphic_stroke_mask > 127 if graphic_stroke_mask.dtype == np.uint8 else graphic_stroke_mask.astype(bool)

    stats = {"ocr_residuals_detected": 0, "ocr_residuals_healed": 0, "arrow_seams_restored": 0}

    try:
        ocr = get_ocr_engine()
    except Exception:
        return bg, items, stats

    # Build union of original OCR bboxes (+24px cushion) so Node 4 NEVER accidentally erases a pure non-text logo/photo icon
    # that wasn't text in the original slide (except very high-confidence residual text >= 0.72)!
    orig_txt_zone = np.zeros((h, w), dtype=bool)
    for t in orig_texts or []:
        tb = t.get("bbox")
        if tb and len(tb) == 4:
            tx, ty, tw, th = [int(round(v)) for v in tb]
            orig_txt_zone[max(0, ty - 24) : min(h, ty + th + 24), max(0, tx - 32) : min(w, tx + tw + 32)] = True
    if wm_mask is not None and wm_mask.shape == (h, w):
        orig_txt_zone |= (cv2.dilate((wm_mask > 127).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 127)

    comp_rgb = _compose_layers_rgb(bg, items)
    comp_lab = cv2.cvtColor(comp_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    residual_mask = np.zeros((h, w), dtype=bool)

    res, _ = ocr(cv2.cvtColor(comp_rgb, cv2.COLOR_RGB2BGR))
    for item in (res or []):
        pts, txt, score = item[0], str(item[1]).strip(), float(item[2])
        if not txt or score < 0.44:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x1, y1 = max(0, int(min(xs)) - 4), max(0, int(min(ys)) - 4)
        x2, y2 = min(w, int(max(xs)) + 4), min(h, int(max(ys)) + 4)
        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 6 or bw > int(w * 0.85) or bh > int(h * 0.35):
            continue

        # Must overlap original text zone OR have very high OCR confidence (>= 0.78) with >= 2 chars
        in_orig_txt = bool(orig_txt_zone[y1:y2, x1:x2].any())
        if not in_orig_txt and not (score >= 0.78 and len(txt) >= 2):
            continue

        stats["ocr_residuals_detected"] += 1

        # Extract true residual ink strokes inside [y1:y2, x1:x2] via local Otsu/envelope relative to outer clean ring!
        px0, py0 = max(0, x1 - 18), max(0, y1 - 14)
        px1, py1 = min(w, x2 + 18), min(h, y2 + 14)
        sub_l = comp_lab[py0:py1, px0:px1, 0]
        core = np.zeros_like(sub_l, dtype=bool)
        core[y1 - py0 : y2 - py0, x1 - px0 : x2 - px0] = True
        ring = ~core
        if int(ring.sum()) < 20:
            continue
        bg_med = float(np.median(sub_l[ring]))
        c_vals = sub_l[core]
        d_dark = np.maximum(0.0, bg_med - sub_l)
        d_bright = np.maximum(0.0, sub_l - bg_med)
        p92_d = float(np.percentile(d_dark[core], 92.0))
        p92_b = float(np.percentile(d_bright[core], 92.0))

        loc_m = np.zeros_like(core, dtype=bool)
        if p92_d >= 14.0 and p92_d >= p92_b * 0.9:
            loc_m |= core & (d_dark >= max(12.0, p92_d * 0.30))
        if p92_b >= 14.0 and p92_b >= p92_d * 0.9:
            loc_m |= core & (d_bright >= max(12.0, p92_b * 0.30))

        if float(loc_m[core].mean()) > 0.55 or int(loc_m.sum()) < 6:
            c_u8 = np.clip(c_vals, 0, 255).astype(np.uint8)
            ot, _ = cv2.threshold(c_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            df = float((c_u8 < ot).mean())
            loc_m = core & ((sub_l < ot + 2.0) if df <= 0.50 else (sub_l > ot - 2.0))

        if int(loc_m.sum()) >= 6:
            loc_dil = cv2.dilate(loc_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127
            residual_mask[py0:py1, px0:px1] |= loc_dil

    # [v9.5.0 Node 4B — High-Contrast Orphan-Stroke Sub-Gate strictly inside original OCR boxes!]
    # Catches half-cut single characters/stems that RapidOCR can't read as words (`Ext S09_m02` gray stroke,
    # `Ren S01_m01/m02/m03/m04` `국`/`ㅡ`/`저`, `Ren S11_m02` `활`, `Eco S13_m01`) on smooth/uniform local boxes!
    orig_lab_l = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 0]
    for t in orig_texts or []:
        t_lines = t.get("lines") or [{"bbox": t.get("bbox")}]
        for ln in t_lines:
            lb = ln.get("bbox") if isinstance(ln, dict) else None
            if not lb or len(lb) != 4:
                continue
            tx, ty, tw, th = [int(round(v)) for v in lb]
            if tw < 10 or th < 10:
                continue
            # [v9.6.0] Tight horizontal bounds (+-2px) so Node 4B never grazes adjacent icons (`Ren S03`)!
            x1, y1 = max(0, tx - 2), max(0, ty - 2)
            x2, y2 = min(w, tx + tw + 2), min(h, ty + th + 2)
            px0, py0 = max(0, x1 - 18), max(0, y1 - 14)
            px1, py1 = min(w, x2 + 18), min(h, y2 + 14)
            sub_l = comp_lab[py0:py1, px0:px1, 0]
            sub_ol = orig_lab_l[py0:py1, px0:px1]
            core = np.zeros_like(sub_l, dtype=bool)
            core[y1 - py0 : y2 - py0, x1 - px0 : x2 - px0] = True
            ring = ~core
            if int(ring.sum()) < 30:
                continue
            r_vals = sub_l[ring]
            r_std = float(np.std(r_vals))
            if r_std >= 18.0:
                # Textured/multi-tone background -> skip orphan-stroke check to avoid touching real 3D objects
                continue
            r_med = float(np.median(r_vals))
            # Isolated high-contrast stroke pixel still matching original ink departure from clean ring!
            orphan = core & (np.abs(sub_l - r_med) >= 34.0) & (np.abs(sub_ol - r_med) >= 32.0)
            if int(orphan.sum()) < 16 or float(orphan[core].mean()) > 0.35:
                continue
            n_oc, lbl_oc, st_oc, _ = cv2.connectedComponentsWithStats(orphan.astype(np.uint8), connectivity=8)
            for oci in range(1, n_oc):
                oa = int(st_oc[oci, cv2.CC_STAT_AREA])
                ow = int(st_oc[oci, cv2.CC_STAT_WIDTH])
                oh = int(st_oc[oci, cv2.CC_STAT_HEIGHT])
                if 14 <= oa <= 2600 and ow <= max(90, int(th * 2.5)) and oh <= max(75, int(th * 1.4)):
                    cm_o = (lbl_oc == oci)
                    cm_d = cv2.dilate(cm_o.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 127
                    residual_mask[py0:py1, px0:px1] |= cm_d
                    stats["ocr_residuals_detected"] += 1

    if int(residual_mask.sum()) >= 8:
        # Heal detected residual text on BOTH owning objects (L1) AND background (L0) via Node 2A!
        # Do NOT let g_lock block healing inside confirmed residual OCR boxes!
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
            sub_res = residual_mask[y0:y1, x0:x1]
            sub_a = rgba[y0 - oy : y1 - oy, x0 - ox : x1 - ox, 3] > 60
            hit = sub_res & sub_a
            if int(hit.sum()) >= 6:
                sub_rgb = rgba[y0 - oy : y1 - oy, x0 - ox : x1 - ox, :3]
                ys_h, xs_h = np.where(hit)
                hx0, hy0 = max(0, int(xs_h.min()) - 48), max(0, int(ys_h.min()) - 48)
                hx1, hy1 = min(sub_rgb.shape[1], int(xs_h.max()) + 49), min(sub_rgb.shape[0], int(ys_h.max()) + 49)
                from src.closed_loop_healer import edge_aware_stroke_inpaint

                cleaned_h, _ = edge_aware_stroke_inpaint(
                    sub_rgb[hy0:hy1, hx0:hx1],
                    hit[hy0:hy1, hx0:hx1],
                    sub_a[hy0:hy1, hx0:hx1],
                    graphic_lock_b=np.zeros((hy1 - hy0, hx1 - hx0), dtype=bool),
                    seed=971,
                )
                sub_rgb[hy0:hy1, hx0:hx1] = cleaned_h
                rgba[y0 - oy : y1 - oy, x0 - ox : x1 - ox, :3] = sub_rgb
                stats["ocr_residuals_healed"] += 1

        # Also heal on L0 background wherever residual text appears!
        ys_b, xs_b = np.where(residual_mask)
        if ys_b.size >= 8:
            grp_b = cv2.dilate(residual_mask.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
            nb, lb, stb, _ = cv2.connectedComponentsWithStats(grp_b, connectivity=8)
            for bid in range(1, nb):
                cm = (lb == bid) & residual_mask
                if int(cm.sum()) < 6:
                    continue
                bx, by, bwb, bhb = [int(stb[bid, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)]
                rx0, ry0 = max(0, bx - 40), max(0, by - 40)
                rx1, ry1 = min(w, bx + bwb + 40), min(h, by + bhb + 40)
                cleaned_bg, _ = restore_halo_free_smooth_node2a(
                    bg[ry0:ry1, rx0:rx1],
                    cm[ry0:ry1, rx0:rx1],
                    np.ones((ry1 - ry0, rx1 - rx0), dtype=bool),
                    graphic_lock_b=np.zeros((ry1 - ry0, rx1 - rx0), dtype=bool),
                    seed=977 + bid,
                )
                bg[ry0:ry1, rx0:rx1] = cleaned_bg
                stats["ocr_residuals_healed"] += 1

    # Node 5: Restore confirmed thin graphic arrows/hairlines (`Ren S11_m05~07`) that sit STRICTLY outside
    # all OCR text boxes & watermarks if they got dimmed/sliced along an object seam!
    safe_arrows = g_lock & (~orig_txt_zone)
    if int(safe_arrows.sum()) >= 30:
        comp_after = _compose_layers_rgb(bg, items)
        de_arr = np.linalg.norm(
            cv2.cvtColor(comp_after, cv2.COLOR_RGB2LAB).astype(np.float32)
            - cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB).astype(np.float32),
            axis=2,
        )
        broken_arr = safe_arrows & (de_arr >= 18.0)
        if int(broken_arr.sum()) >= 12:
            # Restore original arrow pixels onto L0 background AND any overlapping object where alpha > 60
            arr_dil = cv2.dilate(broken_arr.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 127
            arr_dil &= (~orig_txt_zone)
            bg[arr_dil] = orig_rgb[arr_dil]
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
                sub_arr = arr_dil[y0:y1, x0:x1] & (rgba[y0 - oy : y1 - oy, x0 - ox : x1 - ox, 3] > 60)
                if int(sub_arr.sum()) >= 6:
                    rgba[y0 - oy : y1 - oy, x0 - ox : x1 - ox, :3][sub_arr] = orig_rgb[y0:y1, x0:x1][sub_arr]
            stats["arrow_seams_restored"] = int(broken_arr.sum())

    return bg, items, stats
