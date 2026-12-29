# -*- coding: utf-8 -*-
"""PPTX_MagicLayer v9.0 — Global Symmetry, 2D Grid/Table & Anti-Swallow Structural Graph.

50인 단일 통합 협의회 만장일치 규칙 1·2·3·4 구현:
- 규칙 1 (닫힌 물리 경계 완결성): 2~3변 열린 장식 브래킷(`[`/`]`)이 채워진 UI 카드로 오승격되는 현상 차단
- 규칙 2 (텍스트-개체 경계 비간섭 / Anti-Swallow): 장식 바가 배경 위 떠있는 맨 텍스트를 삼키는 현상 차단
- 규칙 3 (전역 대칭 All-or-None): 좌우 미러(Bilateral)·수직 열(Column)·수평 행(Row) 동치류 일관 승격/강등
- 규칙 4 (2D 격자/표 일관 분해): 밀착 석판/표(TABLE_UNIFIED)는 단일 일체 개체 + 내부 셀 경계 잠금 + 중복 하위 셀 흡수,
  배경 간극이 있는 독립 타일 격자(GRID_SEPARATE)는 전 셀 균등 분리.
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


def check_closed_boundary_4sides(
    box_xyxy: list[float],
    img_lab: np.ndarray,
    sobel: np.ndarray,
    bg_lab_med: np.ndarray,
    text_mask: np.ndarray,
) -> dict[str, Any]:
    """규칙 1: 후보 박스 4변의 물리 경계 폐합도와 내외부 색차를 정밀 판정한다.

    열린 브래킷(`[`, `]`, 상·하단 화살표만 있는 영역 — Ren S11 등)을 100% 감별한다.
    """
    h, w = img_lab.shape[:2]
    x1 = max(0, min(w - 2, int(round(box_xyxy[0]))))
    y1 = max(0, min(h - 2, int(round(box_xyxy[1]))))
    x2 = max(x1 + 2, min(w, int(round(box_xyxy[2]))))
    y2 = max(y1 + 2, min(h, int(round(box_xyxy[3]))))
    bw, bh = x2 - x1, y2 - y1
    if bw < 24 or bh < 20:
        return {"is_closed": False, "closed_sides": 0, "de_ring": 0.0, "de_bg": 0.0}

    # Check continuous edge coverage on each of the 4 sides (5px strip along perimeter)
    edge_thr = 16.0
    def _side_cov(strip: np.ndarray, axis_proj: int) -> float:
        if strip.size == 0:
            return 0.0
        # Max gradient across the 5px thickness along the side length
        profile = strip.max(axis=axis_proj)
        return float((profile >= edge_thr).mean())

    t_cov = _side_cov(sobel[max(0, y1 - 3) : min(h, y1 + 4), x1 + 4 : max(x1 + 5, x2 - 4)], 0)
    b_cov = _side_cov(sobel[max(0, y2 - 4) : min(h, y2 + 3), x1 + 4 : max(x1 + 5, x2 - 4)], 0)
    l_cov = _side_cov(sobel[y1 + 4 : max(y1 + 5, y2 - 4), max(0, x1 - 3) : min(w, x1 + 4)], 1)
    r_cov = _side_cov(sobel[y1 + 4 : max(y1 + 5, y2 - 4), max(0, x2 - 4) : min(w, x2 + 3)], 1)

    side_covs = [t_cov, b_cov, l_cov, r_cov]
    closed_sides = sum(1 for c in side_covs if c >= 0.48)
    min_side = min(side_covs)

    # Interior non-text Lab vs outer ring Lab & global bg_lab_med
    in_m = np.zeros((h, w), dtype=bool)
    in_m[y1 + 3 : max(y1 + 4, y2 - 3), x1 + 3 : max(x1 + 4, x2 - 3)] = True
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
    if int(in_clean.sum()) >= 40 and int(ring_clean.sum()) >= 40:
        in_med = np.median(img_lab[in_clean], axis=0)
        out_med = np.median(img_lab[ring_clean], axis=0)
        de_ring = float(np.linalg.norm(in_med - out_med))
        de_bg = float(np.linalg.norm(in_med - bg_lab_med))

    # Rule 1 decision:
    # - True closed card: all 4 sides closed (>=0.48), OR 3 sides closed with real interior fill contrast (de_ring >= 11.0)!
    # - Open decorative bracket (e.g. top+bottom arrows only, left/right open, same bg fill inside as outside): REJECT!
    is_closed = (closed_sides == 4) or (closed_sides >= 3 and de_ring >= 11.5) or (de_ring >= 15.0 and sum(c >= 0.35 for c in side_covs) >= 3)
    # Extra open-bracket guard: if interior matches both outer ring AND global bg (< 7.5) and at least 1 side is completely open (< 0.28)
    if de_ring < 7.5 and de_bg < 10.0 and min_side < 0.28:
        is_closed = False

    return {
        "is_closed": bool(is_closed),
        "closed_sides": int(closed_sides),
        "side_covs": [round(c, 3) for c in side_covs],
        "de_ring": round(de_ring, 2),
        "de_bg": round(de_bg, 2),
    }


def detect_grid_table_structures(
    proposals: list[dict[str, Any]],
    img_lab: np.ndarray,
    sobel: np.ndarray,
    bg_lab_med: np.ndarray,
    text_mask: np.ndarray,
) -> list[dict[str, Any]]:
    """규칙 4: 2D 격자·표(M x N) 구조를 검출하고 부분 중복 하위 셀을 일관 통합한다.

    - 밀착형 석판/표(Eco S13 3x3 타일 등): 부모 표를 `TABLE_UNIFIED`로 지정하고,
      내부 격자 줄눈 마스크(`grid_divider_mask`)와 셀 영역(`cell_boxes`)을 메타로 부착하여
      중복 하위 `ui_container` 2~3개가 찢어져 나오는 문제를 100% 차단한다.
    """
    h, w = img_lab.shape[:2]
    out = [dict(p) for p in proposals]
    unified_tables: list[dict[str, Any]] = []

    for idx, p in enumerate(out):
        bx1, by1, bx2, by2 = [int(round(v)) for v in p["bbox"]]
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(w, bx2), min(h, by2)
        bw, bh = bx2 - bx1, by2 - by1
        # Must be large enough to host at least a 2x2 grid of cells
        if bw < 220 or bh < 140 or bw * bh > int(w * h * 0.65):
            continue

        sub_sob = sobel[by1:by2, bx1:bx2]
        sub_txt = text_mask[by1:by2, bx1:bx2] > 127
        # Suppress text interior when searching for structural table divider lines
        txt_dil = cv2.dilate(sub_txt.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
        clean_sob = np.where(txt_dil, 0.0, sub_sob)

        # Horizontal & vertical continuous divider projections inside inner [8%..92%] span
        y_lo, y_hi = int(bh * 0.12), int(bh * 0.88)
        x_lo, x_hi = int(bw * 0.12), int(bw * 0.88)
        if y_hi <= y_lo + 20 or x_hi <= x_lo + 20:
            continue

        h_prof = (clean_sob[y_lo:y_hi, x_lo:x_hi] >= 18.0).mean(axis=1)
        v_prof = (clean_sob[y_lo:y_hi, x_lo:x_hi] >= 18.0).mean(axis=0)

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

        h_lines = [y_lo + r for r in _find_peaks(h_prof, thr=0.45, min_gap=max(32, int(bh * 0.14)))]
        v_lines = [x_lo + c for c in _find_peaks(v_prof, thr=0.42, min_gap=max(50, int(bw * 0.14)))]

        # Also count text-bearing rows/cols: a true table has >= 2 internal h_lines AND >= 1 internal v_line (or vice versa)
        has_grid = (len(h_lines) >= 2 and len(v_lines) >= 1) or (len(h_lines) >= 1 and len(v_lines) >= 2)
        if not has_grid:
            continue

        # Build cell subzones
        ys_grid = [by1] + [by1 + r for r in h_lines] + [by2]
        xs_grid = [bx1] + [bx1 + c for c in v_lines] + [bx2]

        # [v9.1c Zero-Regression] Keep horizontal dividers intact (`Eco S13` row colors stay isolated!),
        # and segment ONLY vertical dividers per row-span so merged headers (`Eco S13` top) aren't locked!
        div_mask = np.zeros((h, w), dtype=np.uint8)
        for ry in h_lines:
            gy = by1 + ry
            div_mask[max(by1, gy - 4) : min(by2, gy + 5), bx1:bx2] = 255
        for cx in v_lines:
            gx = bx1 + cx
            for ri in range(len(ys_grid) - 1):
                sy0, sy1 = ys_grid[ri], ys_grid[ri + 1]
                ly0, ly1 = max(0, sy0 - by1), min(bh, sy1 - by1)
                if ly1 > ly0 + 8 and float((clean_sob[ly0:ly1, max(0, cx - 3) : min(bw, cx + 4)] >= 18.0).any(axis=1).mean()) >= 0.38:
                    div_mask[sy0:sy1, max(bx1, gx - 4) : min(bx2, gx + 5)] = 255

        cells = []
        for ri in range(len(ys_grid) - 1):
            for ci in range(len(xs_grid) - 1):
                cy0, cy1 = ys_grid[ri], ys_grid[ri + 1]
                cx0, cx1 = xs_grid[ci], xs_grid[ci + 1]
                if (cx1 - cx0) >= 30 and (cy1 - cy0) >= 22:
                    cells.append([cx0, cy0, cx1, cy1])

        if len(cells) >= 4:
            out[idx]["is_unified_table"] = True
            out[idx]["grid_divider_mask"] = div_mask
            out[idx]["table_cells"] = cells
            unified_tables.append(out[idx])

    if not unified_tables:
        return out

    # Suppress partial duplicate child UI containers sitting inside a unified table!
    # (Eliminates Eco S13 where 2 of 9 tiles popped out as duplicate ui_containers!)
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
    """규칙 1 + 규칙 3: 열린 장식 브래킷 강등 및 전역 좌우 대칭(Bilateral) All-or-None 일관화.

    - 닫힌 4변 경계와 내부 채움 색차가 모두 없는 열린 브래킷(`Ren S11 obj_004/007` 등)을 L0로 강등
    - 진정한 닫힌 UI 카드가 좌우 대칭축에 짝(DINOv2 cos >= 0.72 + 닫힌 4변 경계 + 텍스트)을 가지는데
      누락된 경우 자동 대칭 보충 제안
    """
    w, h = img_wh
    img_lab = fmaps["img_lab"]
    sobel = fmaps["sobel"]
    bg_lab_med = fmaps["bg_lab_med"]
    dino_feats = fmaps["dino_feats"]
    d_rel = fmaps["d_rel"]

    kept: list[dict[str, Any]] = []
    for p in proposals:
        # Step 1: Rule 1 — Open decorative bracket rejection for UI-card proposals
        if p.get("is_ui_card") and p.get("source") not in ("ui_card_locked",):
            bx1, by1, bx2, by2 = [int(round(v)) for v in p["bbox"]]
            bx1, by1 = max(0, bx1), max(0, by1)
            bx2, by2 = min(w, bx2), min(h, by2)
            d_mean = float(np.mean(d_rel[by1:by2, bx1:bx2])) if (bx2 > bx1 and by2 > by1) else 0.0
            cb = check_closed_boundary_4sides(p["bbox"], img_lab, sobel, bg_lab_med, text_mask)
            p["boundary_check"] = cb
            if (not cb["is_closed"]) and d_mean < 0.14:
                # Open decorative bracket floating on background -> keep on L0 cleanly!
                continue
        kept.append(p)

    # Step 2: Rule 3 — Bilateral mirror symmetry completion for verified closed UI cards
    added: list[dict[str, Any]] = []
    for p in kept:
        if not p.get("is_ui_card"):
            continue
        bx1, by1, bx2, by2 = p["bbox"]
        bw, bh = bx2 - bx1, by2 - by1
        cx = 0.5 * (bx1 + bx2)
        # Only probe off-center cards (distance from slide center >= 8% width)
        if abs(cx - 0.5 * w) < 0.08 * w or bw > 0.46 * w or bw < 90 or bh < 50:
            continue

        mx1 = float(w) - bx2
        mx2 = float(w) - bx1
        m_box = [max(0.0, mx1), by1, min(float(w), mx2), by2]
        if (m_box[2] - m_box[0]) < bw * 0.80:
            continue

        # Already exists?
        if any(_box_iou(m_box, q["bbox"]) >= 0.40 for q in kept + added):
            continue

        # Must contain text AND pass closed 4-side boundary AND high DINOv2 similarity
        ix1, iy1, ix2, iy2 = [int(round(v)) for v in m_box]
        txt_px = int((text_mask[iy1:iy2, ix1:ix2] > 127).sum())
        if txt_px < 60:
            continue
        cb_m = check_closed_boundary_4sides(m_box, img_lab, sobel, bg_lab_med, text_mask)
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
    """규칙 2 (Anti-Swallow Guard): 장식 바가 배경 위 떠있는 맨 텍스트를 삼킨 경우 텍스트 영역을 절삭하거나 기각한다.

    (예: Ren S06 `obj_008` 금색 바가 바로 위 다크 에메랄드 배경 위 `"Talent Journey"` 글자를 삼킨 사례)
    Returns:
        (keep_object, cleaned_mask_b)
    """
    ys, xs = np.where(mask_b)
    if xs.size < 80:
        return False, mask_b
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x2 - x1, y2 - y1
    aspect = bw / float(max(1, bh))

    # Reject ultra-thin non-closed decorative lines/borders (Ren S12 `terrace` 493x29 etc.)
    if (min(bw, bh) <= 22 and aspect >= 9.0) or (min(bw, bh) <= 18 and (bh / float(max(1, bw))) >= 9.0):
        return False, mask_b

    # Check if an object has text pixels inside it where the local non-text strip around that text
    # matches the slide background (de_bg < 11) while the actual physical bar is far from bg (de_bg > 25)
    txt_in = mask_b & (text_mask > 127)
    if int(txt_in.sum()) < 40:
        return True, mask_b

    txt_ratio = float(txt_in.sum()) / float(max(1, int(mask_b.sum())))
    # If >52% of a small/elongated non-UI mask is text + its immediate halo, it's a text-only swallow!
    if (not is_ui_card) and txt_ratio >= 0.48 and bh <= 90:
        # Check if the surrounding 10px ring around the text inside the bbox matches bg_lab_med
        txt_dil = cv2.dilate(txt_in.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 127
        ring_bg_check = txt_dil & (~(cv2.dilate(txt_in.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127)) & (~mask_b)
        if int(ring_bg_check.sum()) >= 30:
            ring_de = float(np.linalg.norm(np.median(img_lab[ring_bg_check], axis=0) - bg_lab_med))
            if ring_de < 12.0:
                # Trim the swallowed text region from the bar mask!
                trimmed = mask_b & (~cv2.dilate(txt_in.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127)
                if int(trimmed.sum()) < max(120, int(mask_b.sum() * 0.25)):
                    return False, mask_b
                return True, trimmed

    return True, mask_b
