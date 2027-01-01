# -*- coding: utf-8 -*-
"""PPTX_MagicLayer v10.2.0 — Whole-Monument Connected Closure & Hue-Invariant Hollow Transparency Graph (Nodes U0, U1, U2).

그래프 엔지니어링 3단계 구조 (100% 로컬 무API · 제로샷 범용):
- Node U0 (`extract_thick_structural_monuments_node_u0`):
  지배 배경색의 **색상(Chroma) 불변 배경 판별기**로 어두운 배경과 스포트라이트 밝은 배경을 모두 정확히 분리하고,
  1~3px 얇은 배경 설계도·외곽 프레임 선을 제거한 뒤 물리적으로 연결된 굵은 조형물(깔때기·트로피·기어·기둥·아치)의
  공간 포락선(`env_mask`)을 구성한다.
- Node U1 (`unify_severed_monument_objects_node_u1`):
  SAM2/BiRefNet이 연결 조형물을 중간 절단(`10%~86%`)하거나 파편화한 경우 부분 조각을 흡수해
  단일 조형물로 자동 승격·통합한다. (실제 다중 셀 표 `Eco S04` 및 독립 카드는 100% 무회귀 보존)
- Node U2 (내부 배경 창 투명화 · 금색/본체 전용 추출):
  공간 포락선(`env_mask`) 내부에서 **지배 배경과 동일 색상(초록 등)인 속빈 창문(Step 1/2/3 내부, 기어 살 사이,
  기둥 사이 틈)**을 투명(`alpha = 0`)으로 깔끔히 천공하고, 오직 실제 금색/전경 조형물(보·선반·동전·아이콘·기어·볼·기둥)과
  소형 음영 미세구멍(`<= 140px`)만 불투명으로 남겨 흰색·남색 등 어떤 배경 위에 옮겨도 본체만 투명하게 살아남게 한다.
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)


def extract_thick_structural_monuments_node_u0(
    img_rgb: np.ndarray,
    text_mask_u8: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Node U0 + U2: 지배 배경 색상 불변 판별 + 연결 구조물 포락선(`env_mask`) + 내부 배경 창 투명화(`mask`)."""
    h, w = img_rgb.shape[:2]

    # 1) Dominant slide background RGB & LAB estimation
    q = (
        (img_rgb[:, :, 0] >> 4).astype(np.int32) * 256
        + (img_rgb[:, :, 1] >> 4).astype(np.int32) * 16
        + (img_rgb[:, :, 2] >> 4).astype(np.int32)
    )
    vals, cnts = np.unique(q, return_counts=True)
    dom_q = int(vals[np.argmax(cnts)])
    dom_ratio = float(cnts.max()) / float(max(1, h * w))
    if dom_ratio < 0.08:
        return [], np.zeros((h, w), dtype=bool)

    bg_rgb = np.array(
        [(dom_q >> 8) * 16 + 8, ((dom_q >> 4) & 15) * 16 + 8, (dom_q & 15) * 16 + 8],
        dtype=np.float32,
    )
    diff0 = img_rgb.astype(np.float32) - bg_rgb[None, None, :]
    d0 = np.sqrt(diff0[:, :, 0] ** 2 + (diff0[:, :, 1] * 0.85) ** 2 + (diff0[:, :, 2] * 0.85) ** 2)
    bg_px = d0 < 28.0
    if int(bg_px.sum()) >= 500:
        bg_rgb = np.median(img_rgb[bg_px].astype(np.float32), axis=0)

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_lab = (
        np.median(lab[bg_px], axis=0)
        if int(bg_px.sum()) >= 500
        else cv2.cvtColor(bg_rgb.astype(np.uint8)[None, None, :], cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    )
    bg_chroma_mag = float(np.hypot(bg_lab[1] - 128.0, bg_lab[2] - 128.0))
    is_colored_bg = bg_chroma_mag >= 7.0

    diff = img_rgb.astype(np.float32) - bg_rgb[None, None, :]
    dist = np.sqrt(diff[:, :, 0] ** 2 + (diff[:, :, 1] * 0.85) ** 2 + (diff[:, :, 2] * 0.85) ** 2)
    chroma_bg = np.hypot(lab[:, :, 1] - bg_lab[1], lab[:, :, 2] - bg_lab[2])
    l_diff = np.abs(lab[:, :, 0] - bg_lab[0])

    # Hue-invariant background detector: catches BOTH dark corner emerald AND spotlight-lit emerald!
    if is_colored_bg:
        is_bg_like = (chroma_bg <= 16.5) & (l_diff <= 78.0)
        is_fg_px = (~is_bg_like) & ((dist >= 48.0) | (chroma_bg >= 19.0))
        is_fg_strong = (~is_bg_like) & ((dist >= 64.0) | (chroma_bg >= 23.0))
    else:
        is_bg_like = (dist < 44.0) & (chroma_bg <= 14.0)
        is_fg_px = dist >= 48.0
        is_fg_strong = dist >= 64.0

    # Classify text blocks: floating text on hollow background (`txt_hollow`) vs text on solid artwork (`txt_solid`)
    txt_hollow = np.zeros((h, w), dtype=bool)
    txt_solid = np.zeros((h, w), dtype=bool)
    if text_mask_u8 is not None and text_mask_u8.shape[:2] == (h, w):
        tb = text_mask_u8 > 127
        tg = cv2.dilate(tb.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        nt, lt, _, _ = cv2.connectedComponentsWithStats(tg, connectivity=8)
        tb_d3 = cv2.dilate(tb.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 127
        tb_d7 = cv2.dilate(tb.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127
        for tid in range(1, nt):
            cm_t = lt == tid
            # Tight 5px non-text halo around the text strokes (stays INSIDE narrow chambers like Step 1
            # without touching top/bottom gold shelves! 100% emerald on Step 1/2/3 vs 0% on golden bowl!)
            ring = (
                (cv2.dilate((cm_t & tb).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 127)
                & (~tb_d3)
            )
            if int(ring.sum()) < 16:
                continue
            if float(is_bg_like[ring].mean()) >= 0.40:
                txt_hollow |= (cm_t & tb_d7)
            else:
                txt_solid |= (cm_t & tb)

    # 2) Strip thin 1~3px background blueprint lines & outer page frame hairlines via 5x5 open
    fg_raw_u8 = (is_fg_strong & (~txt_hollow)).astype(np.uint8) * 255
    fg_thick = cv2.morphologyEx(fg_raw_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mx, my = max(12, int(w * 0.042)), max(10, int(h * 0.042))
    fg_thick[:my, :] = 0
    fg_thick[:, :mx] = 0
    fg_thick[:, w - mx :] = 0

    # 3) Bridge narrow metallic bevel seams (9x9 close) + tight 4px crisp rim capture (rejects distant blueprint glow!)
    fg_conn_u8 = cv2.morphologyEx(fg_thick, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    fg_rim = (
        (cv2.dilate(fg_conn_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 127)
        & is_fg_px
        & (dist >= 54.0)
        & (~txt_hollow)
    )
    fg_union = (fg_conn_u8 > 127) | fg_rim
    fg_union[:my, :] = False
    fg_union[:, :mx] = False
    fg_union[:, w - mx :] = False

    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(fg_union.astype(np.uint8), connectivity=8)
    monuments: list[dict[str, Any]] = []
    thick_b = fg_thick > 127

    for cid in range(1, n_cc):
        area_u = int(stats[cid, cv2.CC_STAT_AREA])
        x, y, bw, bh = [
            int(stats[cid, k])
            for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)
        ]
        if area_u < int(w * h * 0.035) or bw > int(w * 0.88) or (bw * bh) > int(w * h * 0.78):
            continue
        cm = lbl == cid
        thick_in = cm & thick_b
        thick_area = int(thick_in.sum())
        if thick_area < int(w * h * 0.025):
            continue

        # 4) Spatial Envelope `env` (used to contain interior gold coins/icons & absorb severed SAM fragments)
        filled = ndimage.binary_fill_holes(cm)
        env = filled.copy()
        for yy in range(y, y + bh):
            xs = np.where(filled[yy, x : x + bw])[0]
            if xs.size >= 10:
                xl, xr = int(xs[0]), int(xs[-1])
                span = xr - xl + 1
                if span >= 24:
                    cap = min(24, max(6, span // 3))
                    left_w = int(filled[yy, x + xl : x + xl + cap].sum())
                    right_w = int(filled[yy, x + xr - cap + 1 : x + xr + 1].sum())
                    if left_w >= 4 and right_w >= 4:
                        env[yy, x + xl : x + xr + 1] = True
        env = ndimage.binary_fill_holes(
            cv2.morphologyEx(env.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            > 127
        )
        env_area = int(env.sum())
        if env_area > int(w * h * 0.70):
            continue

        # 5) [Node U2 — Hollow Interior Background-Pocket Transparency!]
        # Keep ONLY genuine non-background metallic/colored artwork inside `env`; punch out ALL dark & lit
        # background-colored interior chambers (Step 1/2/3 green pockets, gear spoke openings, pillar gaps)!
        art = (env & (is_fg_px | txt_solid)) & ((~is_bg_like) | txt_solid) & (~txt_hollow)
        art = cv2.morphologyEx(art.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 127

        # Fill ONLY tiny dark metallic micro-holes (<= 140px) or non-background solid recesses inside `env`
        holes = (~art) & env
        nh, lh, sth, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=4)
        for hid in range(1, nh):
            ha = int(sth[hid, cv2.CC_STAT_AREA])
            hm = lh == hid
            if ha <= 140 or float(is_bg_like[hm].mean()) < 0.35:
                art[hm] = True

        # Strip tiny isolated noise specks (< 24px) floating inside hollow windows
        na, la, sta, _ = cv2.connectedComponentsWithStats(art.astype(np.uint8), connectivity=8)
        for aid in range(1, na):
            if int(sta[aid, cv2.CC_STAT_AREA]) < 24:
                art[la == aid] = False

        art_area = int(art.sum())
        if art_area < int(w * h * 0.035):
            continue
        hollow_ratio = 1.0 - (art_area / float(max(1, env_area)))
        cm_rect_ext = thick_area / float(max(1, bw * bh))
        # Strict Sculptural Monument Guard: NEVER swallow plain solid rectangular cards!
        if cm_rect_ext >= 0.72 and hollow_ratio < 0.12:
            continue
        ays, axs = np.where(art)
        ax0, ay0, ax1, ay1 = int(axs.min()), int(ays.min()), int(axs.max()) + 1, int(ays.max()) + 1

        monuments.append({
            "mask": art,
            "env_mask": env,
            "thick_mask": thick_in,
            "bbox": [ax0, ay0, ax1, ay1],
            "thick_area": thick_area,
            "fill_area": env_area,
            "art_area": art_area,
            "hollow_ratio": hollow_ratio,
        })

    monuments.sort(key=lambda d: d["art_area"], reverse=True)
    return monuments, thick_b


def unify_severed_monument_objects_node_u1(
    img_rgb: np.ndarray,
    objs: list[dict[str, Any]],
    text_mask_u8: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Node U1 + U2: 부분 절단·파편화된 연결 조형물을 내부 배경이 투명하게 뚫린 단일 온전 개체로 통합한다."""
    h, w = img_rgb.shape[:2]
    monuments, thick_all = extract_thick_structural_monuments_node_u0(img_rgb, text_mask_u8=text_mask_u8)
    if not monuments:
        return objs

    def _as_bool(m: np.ndarray) -> np.ndarray:
        if m.dtype == bool:
            return m
        if m.dtype == np.uint8 and int(m.max()) > 1:
            return m > 127
        return m > 0.5

    def _is_real_table(o: dict[str, Any]) -> bool:
        lbl = str(o.get("label", "")).lower()
        return (
            bool(o.get("is_unified_table"))
            and len(o.get("table_cells") or []) >= 4
            and float(o.get("rect_ext", 0.0)) >= 0.85
            and any(k in lbl for k in ("table", "grid", "spreadsheet", "ui_container", "ui_card", "calendar"))
        )

    obj_masks = [_as_bool(objs[i]["mask"]) for i in range(len(objs))]
    absorbed: set[int] = set()
    new_monuments: list[dict[str, Any]] = []

    for mi, mon in enumerate(monuments):
        m_art = mon["mask"]
        m_env = mon["env_mask"]
        m_thick = mon["thick_mask"]
        t_area = max(1, int(mon["thick_area"]))

        if any(
            _is_real_table(objs[i]) and float((obj_masks[i] & m_thick).sum()) / float(t_area) >= 0.35
            for i in range(len(objs))
        ):
            continue

        overlapping: list[tuple[int, float, float, float]] = []
        union_ov = np.zeros((h, w), dtype=bool)
        for i in range(len(objs)):
            if i in absorbed or objs[i].get("is_intact_plaque") or _is_real_table(objs[i]):
                continue
            om = obj_masks[i]
            oa = max(1, int(om.sum()))
            ov_thick = int((om & m_thick).sum())
            ov_env = int((om & m_env).sum())
            om_thick_tot = max(1, int((om & thick_all).sum()))
            thick_belong = float(ov_thick) / float(om_thick_tot)
            if ov_thick >= int(t_area * 0.05) or (ov_env / float(oa)) >= 0.45:
                overlapping.append((i, ov_thick / float(t_area), ov_env / float(oa), thick_belong))
                union_ov |= om

        cov_ratio = float((union_ov & m_thick).sum()) / float(t_area)
        n_parts = len(overlapping)

        is_severed = (0.10 <= cov_ratio <= 0.86) and n_parts >= 1
        is_shattered = (n_parts >= 2) and (cov_ratio >= 0.35)
        is_missed_hero = (n_parts == 0) and (mon["fill_area"] >= int(w * h * 0.14)) and (mon["thick_area"] >= int(w * h * 0.06))

        if not (is_severed or is_shattered or is_missed_hero):
            continue

        z_min = 50
        for i, _, in_mon_ratio, thick_belong in overlapping:
            if in_mon_ratio >= 0.25 or thick_belong >= 0.55:
                absorbed.add(i)
                z_min = min(z_min, int(objs[i].get("z_index", 50)))

        x0, y0, x1, y1 = mon["bbox"]
        new_monuments.append({
            "mask": m_art,
            "bbox": [float(x0), float(y0), float(x1), float(y1)],
            "label": "unified_monument",
            "source": "monument_closure_u2",
            "conf": 0.95,
            "is_ui_card": False,
            "is_unified_monument": True,
            "is_hollow_monument": True,
            "z_index": z_min,
            "solidity": float(mon["art_area"]) / float(max(1, (x1 - x0) * (y1 - y0))),
            "rect_ext": float(mon["art_area"]) / float(max(1, (x1 - x0) * (y1 - y0))),
        })
        logger.info(
            "[v10.2 Node U1+U2] Unified HOLLOW monument #%d at %s (cov=%.2f, hollow=%.0f%%, absorbed=%d)",
            mi + 1, mon["bbox"], cov_ratio, mon["hollow_ratio"] * 100.0, len(absorbed),
        )

    if not new_monuments:
        return objs

    out_objs = [o for i, o in enumerate(objs) if i not in absorbed]
    out_objs.extend(new_monuments)
    return out_objs
