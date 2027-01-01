# -*- coding: utf-8 -*-
"""PPTX_MagicLayer v10.1.0 — Whole-Monument Connected Structural Closure Graph (Nodes U0, U1, U2).

그래프 엔지니어링 핵심 원리 ("애매하게 잘린 연결 구조물은 전체를 하나의 온전한 개체로 통합"):
- Node U0 (`extract_thick_structural_monuments_node_u0`):
  지배 배경색 대비(`dist >= 52`)에서 얇은 1~3px 배경 설계도/외곽 프레임 선만 형태학적 열림(5×5)으로
  제거한 뒤, 굵은 본체 구조(깔때기·트로피·기어·아치·기둥·3D 조형물)를 연결 컴포넌트 그래프로 묶고
  내부 구획(예: 깔때기 내부 Step 1/2/3 공간)을 행별 벽면 폐쇄 + 외곽 이중 베벨 테두리 포착(6px)으로
  100% 빈틈없는 단일 조형물 실루엣으로 복원한다.
- Node U1 (`unify_severed_monument_objects_node_u1`):
  SAM2/BiRefNet이 산출한 부분 개체 `M`이 연결 조형물 `C_k`의 일부만 잘라내고 나머지(`>= 16%`)를
  배경에 방치했거나(예: `Ren S05` 트로피 볼만 자르고 상단 깔때기·하단 기둥을 절단한 오류!),
  동일 연결 조형물 `C_k` 내부를 3개 이상의 맞닿은 파편으로 산산조각 낸 경우,
  잘린 경계를 폐쇄해 `C_k` 전체를 **단일 온전 개체**로 자동 승격·통합한다.
  (반면 `Ren S03` 6장 독립 카드나 `Eco S04` 통합 표처럼 이미 깔끔하게 분리된 개체는 100% 보존!)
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
    """Node U0: 텍스트 제외 고대비 굵은 연결 구조물(모뉴먼트/다이어그램) 그래프를 추출한다."""
    h, w = img_rgb.shape[:2]
    work_rgb = img_rgb

    # Estimate dominant background color via 4-bit quantized RGB histogram (robust to dark emerald, white studio, etc.)
    q = (
        (work_rgb[:, :, 0] >> 4).astype(np.int32) * 256
        + (work_rgb[:, :, 1] >> 4).astype(np.int32) * 16
        + (work_rgb[:, :, 2] >> 4).astype(np.int32)
    )
    vals, cnts = np.unique(q, return_counts=True)
    dom_q = int(vals[np.argmax(cnts)])
    dom_ratio = float(cnts.max()) / float(max(1, h * w))
    bg_rgb = np.array(
        [(dom_q >> 8) * 16 + 8, ((dom_q >> 4) & 15) * 16 + 8, (dom_q & 15) * 16 + 8],
        dtype=np.float32,
    )

    # Requires a coherent dominant slide backdrop (rejects full-bleed heterogeneous photos!)
    if dom_ratio < 0.08:
        return [], np.zeros((h, w), dtype=bool)

    diff = work_rgb.astype(np.float32) - bg_rgb[None, None, :]
    dist = np.sqrt(diff[:, :, 0] ** 2 + (diff[:, :, 1] * 0.85) ** 2 + (diff[:, :, 2] * 0.85) ** 2)

    fg_raw = (dist >= 64.0).astype(np.uint8) * 255
    # Exclude standalone OCR text strokes so floating title text NEVER fuses onto the top of a monument!
    if text_mask_u8 is not None and text_mask_u8.shape[:2] == (h, w):
        txt_dil = cv2.dilate((text_mask_u8 > 127).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        fg_raw[txt_dil > 127] = 0

    # Strip thin 1~3px background blueprint lines & thin outer page-frame borders via 5x5 morphological open
    fg_thick = cv2.morphologyEx(fg_raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    # Clear thin outer 4.2% decorative slide frame on top/left/right (keep bottom so resting pedestals/pillars stay intact!)
    mx, my = max(12, int(w * 0.042)), max(10, int(h * 0.042))
    fg_thick[:my, :] = 0
    fg_thick[:, :mx] = 0
    fg_thick[:, w - mx :] = 0

    # Close narrow 4px bevel/highlight seams so touching beams, gears, coins, bowls & pedestals unite!
    fg_conn_u8 = cv2.morphologyEx(fg_thick, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    # Re-attach outer parallel thin bevel rails (up to 6px outside thick body) where high-contrast artwork continues!
    fg_rim = (
        (cv2.dilate(fg_conn_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 127)
        & (dist >= 46.0)
        & (fg_raw > 127)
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
        # Bounded substantial structural monument (3.5%..72% of slide, doesn't span full slide width)
        if area_u < int(w * h * 0.035) or bw > int(w * 0.88) or (bw * bh) > int(w * h * 0.78):
            continue
        cm = lbl == cid
        thick_in = cm & thick_b
        thick_area = int(thick_in.sum())
        if thick_area < int(w * h * 0.025):
            continue

        # Enclosed-Chamber Closure: fill interior cavities strictly between left & right solid structural walls!
        filled = ndimage.binary_fill_holes(cm)
        row_closed = filled.copy()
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
                        row_closed[yy, x + xl : x + xr + 1] = True
        row_closed = (
            cv2.morphologyEx(row_closed.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            > 127
        )
        row_closed = ndimage.binary_fill_holes(row_closed)
        fill_area = int(row_closed.sum())
        if fill_area > int(w * h * 0.70):
            continue

        monuments.append({
            "mask": row_closed,
            "thick_mask": thick_in,
            "bbox": [x, y, x + bw, y + bh],
            "thick_area": thick_area,
            "fill_area": fill_area,
        })

    monuments.sort(key=lambda d: d["fill_area"], reverse=True)
    return monuments, thick_b


def unify_severed_monument_objects_node_u1(
    img_rgb: np.ndarray,
    objs: list[dict[str, Any]],
    text_mask_u8: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Node U1: 부분 절단(Severed Cut)되거나 다수 파편으로 쪼개진 연결 조형물을 단일 온전 개체로 승격·통합한다."""
    h, w = img_rgb.shape[:2]
    monuments, thick_all = extract_thick_structural_monuments_node_u0(img_rgb, text_mask_u8=text_mask_u8)
    if not monuments:
        return objs

    # Build current object masks (excluding unified tables & intact plaques)
    elig_indices = [
        i for i, o in enumerate(objs)
        if (not o.get("is_unified_table")) and (not o.get("is_intact_plaque"))
    ]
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
            and float(o.get("rect_ext", 0.0)) >= 0.78
            and (bool(o.get("is_ui_card")) or any(k in lbl for k in ("table", "grid", "spreadsheet", "ui_")))
        )

    obj_masks = [_as_bool(objs[i]["mask"]) for i in range(len(objs))]

    absorbed: set[int] = set()
    new_monuments: list[dict[str, Any]] = []

    for mi, mon in enumerate(monuments):
        m_fill = mon["mask"]
        m_thick = mon["thick_mask"]
        t_area = max(1, int(mon["thick_area"]))

        # Skip ONLY if this monument sits inside a genuine rectangular multi-cell table (`Eco S04`)!
        if any(
            _is_real_table(objs[i])
            and float((obj_masks[i] & m_thick).sum()) / float(t_area) >= 0.35
            for i in range(len(objs))
        ):
            continue

        # Measure which objects overlap this connected thick monument
        overlapping: list[tuple[int, float, float, float]] = []
        union_ov = np.zeros((h, w), dtype=bool)
        for i in range(len(objs)):
            if i in absorbed or objs[i].get("is_intact_plaque") or _is_real_table(objs[i]):
                continue
            om = obj_masks[i]
            oa = max(1, int(om.sum()))
            ov_thick = int((om & m_thick).sum())
            ov_fill = int((om & m_fill).sum())
            om_thick_tot = max(1, int((om & thick_all).sum()))
            thick_belong = float(ov_thick) / float(om_thick_tot)
            if ov_thick >= int(t_area * 0.05) or (ov_fill / float(oa)) >= 0.45:
                overlapping.append((i, ov_thick / float(t_area), ov_fill / float(oa), thick_belong))
                union_ov |= om

        cov_ratio = float((union_ov & m_thick).sum()) / float(t_area)
        n_parts = len(overlapping)

        # Trigger U1 Closure if:
        # (A) Severed Monument Cut: current objects cover 10%..86% of a single connected thick monument
        # (B) Over-Fragmented Monument: 2+ partial objects shattered one single connected monument (`cov >= 0.35`)
        # (C) Missed Hero Monument: 0 objects overlapped a large dominant central monument (`fill_area >= 14%` of slide)
        is_severed = (0.10 <= cov_ratio <= 0.86) and n_parts >= 1
        is_shattered = (n_parts >= 2) and (cov_ratio >= 0.35)
        is_missed_hero = (n_parts == 0) and (mon["fill_area"] >= int(w * h * 0.14)) and (mon["thick_area"] >= int(w * h * 0.06))

        if not (is_severed or is_shattered or is_missed_hero):
            continue

        # Absorb ALL partial fragments whose foreground belongs primarily to this monument (removes stray `sword`/`caldron`!)
        z_min = 50
        for i, _, in_mon_ratio, thick_belong in overlapping:
            if in_mon_ratio >= 0.25 or thick_belong >= 0.55:
                absorbed.add(i)
                z_min = min(z_min, int(objs[i].get("z_index", 50)))

        x0, y0, x1, y1 = mon["bbox"]
        new_monuments.append({
            "mask": m_fill,
            "bbox": [float(x0), float(y0), float(x1), float(y1)],
            "label": "unified_monument",
            "source": "monument_closure_u1",
            "conf": 0.94,
            "is_ui_card": False,
            "is_unified_monument": True,
            "z_index": z_min,
            "solidity": float(mon["fill_area"]) / float(max(1, (x1 - x0) * (y1 - y0))),
            "rect_ext": float(mon["fill_area"]) / float(max(1, (x1 - x0) * (y1 - y0))),
        })
        logger.info(
            "[v10.1 Node U1] Unified monument #%d at %s (cov=%.2f, parts=%d, reason=%s, absorbed=%d)",
            mi + 1, mon["bbox"], cov_ratio, n_parts,
            "severed" if is_severed else ("shattered" if is_shattered else "missed_hero"),
            len(absorbed),
        )

    if not new_monuments:
        return objs

    out_objs = [o for i, o in enumerate(objs) if i not in absorbed]
    out_objs.extend(new_monuments)
    return out_objs
