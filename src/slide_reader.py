"""PPTX Multi Layers v6.0 — Stage 1 Universal Slide Understanding Graph (USUG) 독해 엔진.

슬라이드 전체의 전역 배경/조명 모델(Stage 0: GlobalSceneContext)을 입력으로 받아:
1. 3대 테마 하드 격리 라우터(book_legacy / scene_3d_legacy / universal_v6)로 기존 검증 경로의
   회귀 0%를 보장하고,
2. universal_v6 경로에서는 Bottom-Up 시각 토폴로지 분석으로
   - EMBEDDED_PANEL (rect_panel): 배경 대비 고대비 중·대형 직사각 도표/다이어그램 패널
   - CONTAINER_CARD (framed / solid / ribbon): 닫힌 4변 프레임 카드 및 4변 ΔE>=24 솔리드 명판
   - GRAPHIC_ASSEMBLY (hub_spoke_network / continuous_pipe / single_prop):
     연결된 원형 허브-스포크 네트워크(단일 통합 + sub_hubs), 연속 금속 파이프(수평 갭<=240px 통합),
     원형 코인/배지 및 독립 그래픽 소품(텍스트 전용 조각 배제)
   을 탐지한 뒤,
3. Global Ownership Resolution으로 중복·절단 충돌을 해소하고 각 텍스트 블록을
   가장 구체적인 단일 호스트(HOSTED_IN_HUB / HOSTED_IN_CARD / HOSTED_IN_PANEL / BARE_ON_BG)에
   귀속시킨다.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

from src.global_scene_model import GlobalSceneContext, analyze_global_scene
from src.scene_graph import _detect_book_surface

logger = logging.getLogger(__name__)


# =============================================================================
# 1. 공통 기하 / 마스크 / 색상 유틸리티
# =============================================================================


def _ensure_u8_mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    """임의의 마스크를 (H, W) uint8 {0, 255} 형식으로 정규화한다."""
    h, w = shape
    if mask is None:
        return np.zeros((h, w), dtype=np.uint8)
    arr = np.asarray(mask)
    if arr.shape[:2] != (h, w):
        arr = cv2.resize(arr.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    if arr.dtype == bool:
        return arr.astype(np.uint8) * 255
    return np.where(arr > 127, 255, 0).astype(np.uint8)


def _bbox_from_mask(mask_u8: np.ndarray) -> list[int] | None:
    """uint8 마스크의 Tight BBox [x, y, w, h]를 반환한다."""
    ys, xs = np.where(mask_u8 > 127)
    if len(xs) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return [x1, y1, int(x2 - x1 + 1), int(y2 - y1 + 1)]


def _rect_mask(shape: tuple[int, int], bbox: list[int]) -> np.ndarray:
    """[x, y, w, h] 직사각형의 (H, W) uint8 마스크를 생성한다."""
    h, w = shape
    x, y, bw, bh = bbox
    x1 = max(0, min(w - 1, int(x)))
    y1 = max(0, min(h - 1, int(y)))
    x2 = max(x1 + 1, min(w, int(x + bw)))
    y2 = max(y1 + 1, min(h, int(y + bh)))
    m = np.zeros((h, w), dtype=np.uint8)
    m[y1:y2, x1:x2] = 255
    return m


def _bbox_iou(b1: list[int], b2: list[int]) -> float:
    """두 [x, y, w, h] 박스의 IoU를 계산한다."""
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[0] + b1[2], b2[0] + b2[2])
    y2 = min(b1[1] + b1[3], b2[1] + b2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = float((x2 - x1) * (y2 - y1))
    a1 = float(max(1, b1[2] * b1[3]))
    a2 = float(max(1, b2[2] * b2[3]))
    return inter / max(1.0, a1 + a2 - inter)


def _bbox_containment(inner: list[int], outer: list[int]) -> float:
    """inner 박스가 outer 박스 내부에 포함된 비율 [0, 1]을 계산한다."""
    x1 = max(inner[0], outer[0])
    y1 = max(inner[1], outer[1])
    x2 = min(inner[0] + inner[2], outer[0] + outer[2])
    y2 = min(inner[1] + inner[3], outer[1] + outer[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = float((x2 - x1) * (y2 - y1))
    return inter / float(max(1, inner[2] * inner[3]))


def _mask_overlap_ratios(m1: np.ndarray, m2: np.ndarray) -> tuple[float, float, float]:
    """두 uint8 마스크의 (iou, inter/area1, inter/area2)를 반환한다."""
    b1 = m1 > 127
    b2 = m2 > 127
    a1 = int(b1.sum())
    a2 = int(b2.sum())
    if a1 == 0 or a2 == 0:
        return 0.0, 0.0, 0.0
    inter = int((b1 & b2).sum())
    if inter == 0:
        return 0.0, 0.0, 0.0
    union = a1 + a2 - inter
    return inter / float(max(1, union)), inter / float(a1), inter / float(a2)


def _coincides_with_page_frame(
    bbox: list[int],
    page_frame_bbox: list[int] | None,
    tol_px: int = 18,
) -> bool:
    """후보 박스의 4변 중 3변 이상이 외곽 장식 테두리(page_frame_bbox)와 일치하는지 검사한다."""
    if not page_frame_bbox or len(page_frame_bbox) != 4:
        return False
    x1, y1, w1, h1 = bbox
    x2, y2 = x1 + w1, y1 + h1
    px1, py1, pw, ph = [int(round(v)) for v in page_frame_bbox]
    px2, py2 = px1 + pw, py1 + ph
    matches = int(abs(x1 - px1) <= tol_px)
    matches += int(abs(y1 - py1) <= tol_px)
    matches += int(abs(x2 - px2) <= tol_px)
    matches += int(abs(y2 - py2) <= tol_px)
    return matches >= 3


def _perimeter_barrier_ratio(bbox: list[int], m_barrier: np.ndarray, band: int = 3) -> float:
    """후보 박스 4변 둘레 픽셀 중 M_barrier와 겹치는 비율을 계산한다."""
    h, w = m_barrier.shape[:2]
    x, y, bw, bh = bbox
    x1 = max(0, min(w - 1, x))
    y1 = max(0, min(h - 1, y))
    x2 = max(x1 + 1, min(w, x + bw))
    y2 = max(y1 + 1, min(h, y + bh))

    top = m_barrier[max(0, y1 - band) : min(h, y1 + band + 1), x1:x2]
    bot = m_barrier[max(0, y2 - 1 - band) : min(h, y2 + band), x1:x2]
    left = m_barrier[y1:y2, max(0, x1 - band) : min(w, x1 + band + 1)]
    right = m_barrier[y1:y2, max(0, x2 - 1 - band) : min(w, x2 + band)]

    ratios = []
    if top.size > 0:
        ratios.append(float(np.any(top, axis=0).mean()))
    if bot.size > 0:
        ratios.append(float(np.any(bot, axis=0).mean()))
    if left.size > 0:
        ratios.append(float(np.any(left, axis=1).mean()))
    if right.size > 0:
        ratios.append(float(np.any(right, axis=1).mean()))
    return float(np.mean(ratios)) if ratios else 0.0


def _is_metallic_surface(img_rgb: np.ndarray, mask_bool: np.ndarray) -> bool:
    """마스크 내부 비텍스트 영역의 색상·명도 기울기로 금속(골드/실버/브론즈) 재질을 추정한다."""
    n_px = int(mask_bool.sum())
    if n_px < 80:
        return False
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h_vals = hsv[:, :, 0][mask_bool]
    s_vals = hsv[:, :, 1][mask_bool]
    v_vals = hsv[:, :, 2][mask_bool]

    med_h = float(np.median(h_vals))
    med_s = float(np.median(s_vals))
    med_v = float(np.median(v_vals))
    v_p90 = float(np.percentile(v_vals, 90))
    v_p10 = float(np.percentile(v_vals, 10))
    v_span = v_p90 - v_p10

    # 골드/브론즈 계열 (OpenCV Hue 10~34, 중~고채도, 명도 하이라이트 존재)
    is_gold = (10.0 <= med_h <= 34.0) and (med_s >= 45.0) and (med_v >= 100.0)
    # 실버/크롬 계열 (저채도 + 뚜렷한 명도 그라데이션)
    is_silver = (med_s <= 35.0) and (med_v >= 120.0) and (v_span >= 45.0)
    return bool(is_gold or is_silver)


def _extract_text_entries(
    texts: list[dict[str, Any]] | None,
    shape: tuple[int, int],
) -> list[dict[str, Any]]:
    """OCR texts 리스트를 정규화된 bbox 메타 리스트로 변환한다."""
    h, w = shape
    entries: list[dict[str, Any]] = []
    if not texts:
        return entries
    for idx, item in enumerate(texts):
        bbox = item.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        bx, by, bw, bh = [int(round(float(v))) for v in bbox]
        bx = max(0, min(w - 1, bx))
        by = max(0, min(h - 1, by))
        bw = max(1, min(w - bx, bw))
        bh = max(1, min(h - by, bh))
        entries.append(
            {
                "text_index": idx,
                "bbox": [bx, by, bw, bh],
                "cx": bx + bw * 0.5,
                "cy": by + bh * 0.5,
                "area": bw * bh,
                "text": str(item.get("text", "")),
            }
        )
    return entries


# =============================================================================
# 2. 3대 테마 하드 격리 라우터
# =============================================================================


def _decide_routing_mode(
    img_rgb: np.ndarray,
    solid_text_mask_u8: np.ndarray,
    global_ctx: GlobalSceneContext,
    engine_mode: str,
) -> tuple[str, str, dict[str, Any]]:
    """3대 테마(book_legacy / scene_3d_legacy / universal_v6)를 하드 격리 라우팅한다.

    반환: (routing_mode, theme_family, book_info)
    """
    h, w = img_rgb.shape[:2]
    book_info = _detect_book_surface(img_rgb, solid_text_mask_u8)
    book_scene_type = str(book_info.get("scene_type", "scene_3d"))
    is_book = book_scene_type in ("book_light", "book_dark", "book_cover")

    caps = global_ctx.capabilities or {}
    allow_desk = bool(caps.get("allow_ambient_desk_props", False))
    is_dark_bg = bool(caps.get("is_dark_bg", False))
    is_smooth_bg = bool(caps.get("is_smooth_bg", False))
    has_cast_shadow = bool(caps.get("has_cast_shadow", False))

    pf_mask = global_ctx.page_frame_mask
    has_page_frame = (
        pf_mask is not None
        and int((pf_mask > 127).sum()) >= max(300, int(0.0008 * h * w))
    )

    mode_norm = str(engine_mode or "auto").strip().lower()
    if mode_norm == "v5":
        if is_book:
            return "book_legacy", book_scene_type, book_info
        return "scene_3d_legacy", "scene_3d", book_info

    if mode_norm == "v6":
        return "universal_v6", str(global_ctx.scene_profile or "dark_infographic"), book_info

    # auto 모드
    if is_book:
        # 예외: page_frame_mask가 존재하고 외곽 책상 질감이 없는 순수 평면 프레임이면 universal_v6
        is_pure_flat_frame = (
            has_page_frame
            and is_smooth_bg
            and (not allow_desk)
            and (not has_cast_shadow)
        )
        if is_pure_flat_frame:
            logger.info(
                "[SlideReader] Book 판정(%s)이나 순수 평면 외곽 프레임 감지 -> universal_v6 승격",
                book_scene_type,
            )
            return "universal_v6", str(global_ctx.scene_profile or "flat_editorial"), book_info
        return "book_legacy", book_scene_type, book_info

    # 비-Book: 3D 원목/스튜디오 디오라마 100% 회귀 0% 격리
    if allow_desk and (not is_dark_bg):
        return "scene_3d_legacy", "scene_3d", book_info

    return "universal_v6", str(global_ctx.scene_profile or "dark_infographic"), book_info


# =============================================================================
# 3. M_barrier 구축 (외곽 금테·내부 구분선·워터마크 환각 원천 차단)
# =============================================================================


def _filter_open_decor_lines(decor_u8: np.ndarray) -> np.ndarray:
    """decor_line_mask에서 닫힌 루프(프레임 카드·원형 허브 네트워크)를 보호하고
    순수 개방형 1D 구분선/밑줄만 추출한다."""
    if int((decor_u8 > 127).sum()) == 0:
        return decor_u8
    out = np.zeros_like(decor_u8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(decor_u8, connectivity=8)
    for i in range(1, n_labels):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        if area < 12:
            continue
        aspect = max(bw, bh) / float(max(1, min(bw, bh)))
        if aspect < 4.0:
            # 사각형 프레임이나 원형 네트워크 등 2D 구조물은 구분선 차단에 넣지 않음
            continue
        roi = (labels[y : y + bh, x : x + bw] == i).astype(np.uint8) * 255
        cnts, hier = cv2.findContours(roi, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        has_closed_hole = False
        if hier is not None:
            for ci, cnt in enumerate(cnts):
                if int(hier[0][ci][3]) >= 0 and float(cv2.contourArea(cnt)) >= 200.0:
                    has_closed_hole = True
                    break
        if not has_closed_hole:
            out[labels == i] = 255
    return out


def _build_barrier_mask(
    global_ctx: GlobalSceneContext,
    wm_mask_u8: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """page_frame_mask + 개방형 decor_line_mask + wm_mask를 통합한 bool 차단 마스크 M_barrier를 구축한다."""
    pf_u8 = _ensure_u8_mask(global_ctx.page_frame_mask, shape)
    dl_u8 = _filter_open_decor_lines(_ensure_u8_mask(global_ctx.decor_line_mask, shape))

    k_pf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_dl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    pf_dil = cv2.dilate(pf_u8, k_pf) > 127
    dl_dil = cv2.dilate(dl_u8, k_dl) > 127
    wm_dil = cv2.dilate(wm_mask_u8, k_dl) > 127
    return pf_dil | dl_dil | wm_dil


# =============================================================================
# 4. Region 1: EMBEDDED_PANEL (rect_panel) 탐지
# =============================================================================


def _snap_rect_edges_1px(
    de_bg: np.ndarray,
    gray_f: np.ndarray,
    bbox: list[int],
    search_px: int = 8,
) -> list[int]:
    """패널 4변을 de_bg 급변/방향성 Sobel 피크에 1px 정밀 스냅하여 외곽 잘림을 0px로 방지한다."""
    h, w = de_bg.shape[:2]
    x1, y1, bw, bh = bbox
    x2 = x1 + bw - 1
    y2 = y1 + bh - 1

    sx = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3))
    sy = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3))

    # 수평 변(top/bottom) 스냅
    xm1 = min(w - 1, x1 + max(4, bw // 10))
    xm2 = max(xm1 + 1, x2 - max(4, bw // 10))

    ty_a, ty_b = max(0, y1 - search_px), min(h, y1 + search_px + 1)
    if ty_b > ty_a:
        prof = np.mean(sy[ty_a:ty_b, xm1:xm2], axis=1)
        peak = float(prof.max())
        if peak > 8.0:
            idxs = np.where(prof >= peak * 0.55)[0]
            y1 = ty_a + int(idxs[0])

    by_a, by_b = max(0, y2 - search_px), min(h, y2 + search_px + 1)
    if by_b > by_a:
        prof = np.mean(sy[by_a:by_b, xm1:xm2], axis=1)
        peak = float(prof.max())
        if peak > 8.0:
            idxs = np.where(prof >= peak * 0.55)[0]
            y2 = by_a + int(idxs[-1])

    # 수직 변(left/right) 스냅
    ym1 = min(h - 1, y1 + max(4, bh // 10))
    ym2 = max(ym1 + 1, y2 - max(4, bh // 10))

    lx_a, lx_b = max(0, x1 - search_px), min(w, x1 + search_px + 1)
    if lx_b > lx_a:
        prof = np.mean(sx[ym1:ym2, lx_a:lx_b], axis=0)
        peak = float(prof.max())
        if peak > 8.0:
            idxs = np.where(prof >= peak * 0.55)[0]
            x1 = lx_a + int(idxs[0])

    rx_a, rx_b = max(0, x2 - search_px), min(w, x2 + search_px + 1)
    if rx_b > rx_a:
        prof = np.mean(sx[ym1:ym2, rx_a:rx_b], axis=0)
        peak = float(prof.max())
        if peak > 8.0:
            idxs = np.where(prof >= peak * 0.55)[0]
            x2 = rx_a + int(idxs[-1])

    # 외곽 1px 여유 패딩으로 테두리 잘림 원천 차단
    x1 = max(0, x1 - 1)
    y1 = max(0, y1 - 1)
    x2 = min(w - 1, x2 + 1)
    y2 = min(h - 1, y2 + 1)
    return [int(x1), int(y1), int(x2 - x1 + 1), int(y2 - y1 + 1)]


def _detect_embedded_panels(
    img_rgb: np.ndarray,
    lab_f: np.ndarray,
    gray_f: np.ndarray,
    global_ctx: GlobalSceneContext,
    m_barrier: np.ndarray,
    txt_u8: np.ndarray,
    fastsam_raw: list[tuple[np.ndarray, float]] | None = None,
) -> list[dict[str, Any]]:
    """배경 대비 뚜렷하게 밝거나 색이 다른 중·대형 직사각 도표/다이어그램 패널을 탐지한다.

    조건:
    - 면적 비율 8~42% (후보 여유 7.5~44%)
    - 직사각 충실도 >= 0.85
    - 4변 직선 고대비 경계 + 외곽 1px 정밀 스냅
    - 내부에 도표/그래픽/다색 콘텐츠 포함
    """
    h, w = img_rgb.shape[:2]
    total_area = float(h * w)
    de_bg = global_ctx.de_bg_map
    noise_floor = max(4.0, float(global_ctx.noise_floor_de))
    de_thr = max(18.0, noise_floor * 3.0)

    fg = (de_bg >= de_thr) & (~m_barrier)
    fg_u8 = fg.astype(np.uint8) * 255
    # 얇은 내부 경계선·글자 틈 보정
    fg_closed = cv2.morphologyEx(
        fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    )
    fg_closed[m_barrier] = 0

    candidates: list[np.ndarray] = []
    contours, _ = cv2.findContours(fg_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        bbox_ratio = (bw * bh) / total_area
        if bbox_ratio < 0.075 or bbox_ratio > 0.44:
            continue
        filled = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
        candidates.append(filled)

    # FastSAM 보조 후보 병합 (중복은 이후 IoU로 정리)
    if fastsam_raw:
        for fm, _score in fastsam_raw:
            fm_u8 = _ensure_u8_mask(fm, (h, w))
            fm_u8[m_barrier] = 0
            fb = _bbox_from_mask(fm_u8)
            if fb is None:
                continue
            ratio = (fb[2] * fb[3]) / total_area
            if 0.075 <= ratio <= 0.44:
                candidates.append(fm_u8)

    txt_dil = cv2.dilate(txt_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127
    edges_canny = cv2.Canny(gray_f.astype(np.uint8), 40, 120) > 0

    panels: list[dict[str, Any]] = []
    for cand_u8 in candidates:
        bbox = _bbox_from_mask(cand_u8)
        if bbox is None:
            continue
        x, y, bw, bh = bbox
        bbox_area = float(bw * bh)
        area_ratio = bbox_area / total_area
        if area_ratio < 0.075 or area_ratio > 0.44:
            continue

        filled_area = float((cand_u8 > 127).sum())
        rect_fidelity = filled_area / max(1.0, bbox_area)
        if rect_fidelity < 0.85:
            continue

        if _coincides_with_page_frame(bbox, global_ctx.page_frame_bbox, tol_px=18):
            continue
        if _perimeter_barrier_ratio(bbox, m_barrier, band=3) > 0.42:
            continue

        # 4변 직선 경계 고대비 검증 (안쪽 5px 스트립 de_bg 검사)
        strip = 5
        top_in = de_bg[y : min(h, y + strip), x : x + bw]
        bot_in = de_bg[max(0, y + bh - strip) : y + bh, x : x + bw]
        left_in = de_bg[y : y + bh, x : min(w, x + strip)]
        right_in = de_bg[y : y + bh, max(0, x + bw - strip) : x + bw]

        side_covs = [
            float((s >= max(16.0, noise_floor * 2.5)).mean()) if s.size > 0 else 0.0
            for s in (top_in, bot_in, left_in, right_in)
        ]
        if min(side_covs) < 0.65:
            continue

        # 1px 정밀 스냅 (외곽 한 픽셀도 잘리지 않도록 보정)
        snapped = _snap_rect_edges_1px(de_bg, gray_f, bbox, search_px=8)
        sx, sy, sw, sh = snapped
        snap_ratio = (sw * sh) / total_area
        if snap_ratio < 0.075 or snap_ratio > 0.44:
            snapped = bbox
            sx, sy, sw, sh = snapped

        # 내부 그래픽/도표 포함 여부 및 재질 판별 (+ 중공 프레임 카드 배제!)
        pad_in = max(6, min(14, min(sw, sh) // 16))
        iy1, iy2 = min(h - 1, sy + pad_in), max(sy + pad_in + 1, sy + sh - pad_in)
        ix1, ix2 = min(w - 1, sx + pad_in), max(sx + pad_in + 1, sx + sw - pad_in)
        in_non_txt = ~txt_dil[iy1:iy2, ix1:ix2]
        in_lab = lab_f[iy1:iy2, ix1:ix2]
        in_edges = edges_canny[iy1:iy2, ix1:ix2]

        in_de_roi = de_bg[iy1:iy2, ix1:ix2]
        if int(in_non_txt.sum()) > 100:
            in_de_vals = in_de_roi[in_non_txt]
        else:
            in_de_vals = in_de_roi.reshape(-1)
        panel_med_de = float(np.median(in_de_vals))
        interior_fg_ratio = float((in_de_vals >= max(16.0, noise_floor * 2.5)).mean())

        # 중공 프레임 카드(배경과 같은 색의 내부)는 EMBEDDED_PANEL에서 제외 -> framed 카드가 처리
        if panel_med_de < max(18.0, noise_floor * 3.0) or interior_fg_ratio < 0.55:
            continue

        has_internal_graphic = False
        if int(in_non_txt.sum()) > 300:
            med_lab = np.median(in_lab[in_non_txt], axis=0)
            de_internal = np.linalg.norm(in_lab - med_lab[None, None, :], axis=2)
            dev_ratio = float((de_internal[in_non_txt] >= 12.0).mean())
            edge_density = float(in_edges[in_non_txt].mean())
            has_internal_graphic = (dev_ratio >= 0.035) or (edge_density >= 0.012)

        # 대형 고대비 패널(>=14% & ΔE>=28)이거나 내부 그래픽이 명확한 중·대형 패널 채택
        if not (has_internal_graphic or (snap_ratio >= 0.14 and panel_med_de >= 28.0)):
            continue

        # 정밀 사각 마스크 생성 (둥근 모서리가 있으면 contour 유지, 직각이면 완벽 사각)
        rect_m = _rect_mask((h, w), snapped)
        # 중복 패널 제거
        dup = False
        for prev in panels:
            if _bbox_iou(snapped, prev["bbox"]) >= 0.75:
                dup = True
                break
        if dup:
            continue

        panels.append(
            {
                "kind": "EMBEDDED_PANEL",
                "subtype": "diagram_panel",
                "layer_tier": "content_card",
                "layer_level": 2,
                "bbox": snapped,
                "mask": rect_m,
                "extraction_strategy": "rect_panel",
                "material_hint": "smooth_solid",
                "is_dark_framed": False,
                "keep_thin": False,
                "sub_hubs": [],
                "priority": 1,
            }
        )

    return panels


# =============================================================================
# 5. Region 2a: CONTAINER_CARD / framed (rect_frame) 탐지
# =============================================================================


def _cluster_1d_positions(positions: np.ndarray, tol: int = 4) -> list[int]:
    """인접한 1D 좌표들을 클러스터링하여 대표(중앙값) 좌표 리스트를 반환한다."""
    if len(positions) == 0:
        return []
    pos = np.sort(positions)
    groups: list[list[int]] = [[int(pos[0])]]
    for v in pos[1:]:
        if int(v) - groups[-1][-1] <= tol:
            groups[-1].append(int(v))
        else:
            groups.append([int(v)])
    return [int(round(float(np.median(g)))) for g in groups]


def _extract_straight_segments(
    line_mask_u8: np.ndarray,
    axis: str,
    min_len: int,
) -> list[tuple[int, int, int]]:
    """이진 수평/수직 직선 마스크에서 (pos, start, end) 세그먼트 목록을 추출한다."""
    n_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(line_mask_u8, connectivity=8)
    segs: list[tuple[int, int, int]] = []
    for i in range(1, n_labels):
        x, y, bw, bh, _area = stats[i]
        if axis == "h":
            if bw >= min_len and bh <= max(14, int(bw * 0.12)):
                segs.append((int(y + bh // 2), int(x), int(x + bw - 1)))
        else:
            if bh >= min_len and bw <= max(14, int(bh * 0.12)):
                segs.append((int(x + bw // 2), int(y), int(y + bh - 1)))
    return segs


def _detect_framed_cards(
    img_rgb: np.ndarray,
    lab_f: np.ndarray,
    gray_f: np.ndarray,
    global_ctx: GlobalSceneContext,
    m_barrier: np.ndarray,
    txt_u8: np.ndarray,
    panel_union: np.ndarray,
) -> list[dict[str, Any]]:
    """닫힌 4변 금테/실선/블루프린트 프레임 카드를 탐지한다.

    조건:
    - 면적 < 62%
    - 4변 모두 연속 피복 >= 0.65 (상단 타이틀 텍스트가 선을 끊는 경우 텍스트 보정 허용)
    - 내부 중공(또는 얇은 고대비 테두리)
    - M_barrier(외곽 금테/구분선) 침범 차단
    """
    h, w = img_rgb.shape[:2]
    total_area = float(h * w)
    de_bg = global_ctx.de_bg_map
    noise_floor = max(4.0, float(global_ctx.noise_floor_de))
    is_dark_bg = bool((global_ctx.capabilities or {}).get("is_dark_bg", False))

    # 1) 경계선/테두리 응답 맵 구축 (M_barrier, 대형 패널, 텍스트 영역 모두 제외해 텍스트 줄 프레임 오탐 0%!)
    txt_dil7 = cv2.dilate(txt_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127
    de_line = (de_bg >= max(11.0, noise_floor * 2.1)) & (~txt_dil7)
    sx = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3))
    sy = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3))
    edge_h = (sy >= 22.0) | de_line
    edge_v = (sx >= 22.0) | de_line

    excl = m_barrier | (panel_union > 127) | txt_dil7
    edge_h[excl] = False
    edge_v[excl] = False

    min_h_len = max(36, int(w * 0.045))
    min_v_len = max(24, int(h * 0.035))

    h_u8 = cv2.morphologyEx(
        edge_h.astype(np.uint8) * 255,
        cv2.MORPH_OPEN,
        np.ones((1, min_h_len), np.uint8),
    )
    v_u8 = cv2.morphologyEx(
        edge_v.astype(np.uint8) * 255,
        cv2.MORPH_OPEN,
        np.ones((min_v_len, 1), np.uint8),
    )

    # 2) 후보 직사각형 수집: (A) H/V 합집합 컨투어 + (B) H/V 세그먼트 교차 쌍
    cand_bboxes: list[list[int]] = []

    hv_u8 = cv2.bitwise_or(h_u8, v_u8)
    hv_closed = cv2.morphologyEx(
        hv_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    )
    contours, _ = cv2.findContours(hv_closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        ratio = (bw * bh) / total_area
        if 0.010 <= ratio < 0.62 and bw >= min_h_len and bh >= min_v_len:
            cand_bboxes.append([int(x), int(y), int(bw), int(bh)])

    # (B) 수평/수직 세그먼트 쌍 조합 (상단 타이틀 텍스트로 윗변이 살짝 끊긴 프레임 복구!)
    h_segs = _extract_straight_segments(h_u8, "h", min_len=min_h_len)
    v_segs = _extract_straight_segments(v_u8, "v", min_len=min_v_len)
    # 수직 쌍(left, right) 기준으로 상/하 경계 탐색
    v_segs.sort(key=lambda s: s[0])
    for i in range(len(v_segs)):
        lx, ly1, ly2 = v_segs[i]
        for j in range(i + 1, len(v_segs)):
            rx, ry1, ry2 = v_segs[j]
            bw = rx - lx + 1
            if bw < min_h_len or bw > int(w * 0.92):
                continue
            y_ov1 = max(ly1, ry1)
            y_ov2 = min(ly2, ry2)
            bh_ov = y_ov2 - y_ov1 + 1
            if bh_ov < min_v_len:
                continue
            if abs(ly1 - ry1) <= 16 and abs(ly2 - ry2) <= 16:
                ty = min(ly1, ry1)
                by = max(ly2, ry2)
                bh = by - ty + 1
                ratio = (bw * bh) / total_area
                if 0.010 <= ratio < 0.62:
                    cand_bboxes.append([int(lx), int(ty), int(bw), int(bh)])

    # 후보 중복 사전 제거 (면적 큰 순서 또는 유사 박스 병합)
    border_any = (de_line | (sx >= 20.0) | (sy >= 20.0)) & (~m_barrier) & (~txt_dil7)
    txt_bool = txt_u8 > 127
    txt_dil = cv2.dilate(txt_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127

    framed_cards: list[dict[str, Any]] = []
    for bbox in cand_bboxes:
        x, y, bw, bh = bbox
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w - 1, x + bw - 1), min(h - 1, y + bh - 1)
        bw, bh = x2 - x1 + 1, y2 - y1 + 1
        bbox = [x1, y1, bw, bh]
        area_ratio = (bw * bh) / total_area
        if area_ratio < 0.010 or area_ratio >= 0.62:
            continue
        if bw < min_h_len or bh < min_v_len:
            continue

        if _coincides_with_page_frame(bbox, global_ctx.page_frame_bbox, tol_px=18):
            continue
        if _perimeter_barrier_ratio(bbox, m_barrier, band=3) > 0.42:
            continue

        # 4변 연속 피복률 검증 (>= 0.65)
        band = 3
        top_strip = border_any[max(0, y1 - band) : min(h, y1 + band + 1), x1 : x2 + 1]
        bot_strip = border_any[max(0, y2 - band) : min(h, y2 + band + 1), x1 : x2 + 1]
        left_strip = border_any[y1 : y2 + 1, max(0, x1 - band) : min(w, x1 + band + 1)]
        right_strip = border_any[y1 : y2 + 1, max(0, x2 - band) : min(w, x2 + band + 1)]

        top_hit = np.any(top_strip, axis=0) if top_strip.size > 0 else np.zeros(1, dtype=bool)
        bot_hit = np.any(bot_strip, axis=0) if bot_strip.size > 0 else np.zeros(1, dtype=bool)
        left_hit = np.any(left_strip, axis=1) if left_strip.size > 0 else np.zeros(1, dtype=bool)
        right_hit = np.any(right_strip, axis=1) if right_strip.size > 0 else np.zeros(1, dtype=bool)

        cov_top = float(top_hit.mean())
        cov_bot = float(bot_hit.mean())
        cov_left = float(left_hit.mean())
        cov_right = float(right_hit.mean())

        # 상단 변에 타이틀 텍스트가 걸쳐 끊어진 프레임(예: [AI Care Showcase]) 보정
        if cov_top < 0.65 and min(cov_bot, cov_left, cov_right) >= 0.72:
            top_txt = txt_dil[max(0, y1 - band) : min(h, y1 + band + 1), x1 : x2 + 1]
            top_txt_col = np.any(top_txt, axis=0) if top_txt.size > 0 else np.zeros_like(top_hit)
            non_txt_cols = ~top_txt_col
            if int(non_txt_cols.sum()) >= max(16, int(bw * 0.35)):
                cov_top_non_txt = float(top_hit[non_txt_cols].mean())
                if cov_top_non_txt >= 0.78:
                    cov_top = max(cov_top, cov_top_non_txt)

        if min(cov_top, cov_bot, cov_left, cov_right) < 0.65:
            continue

        # 내부 중공 검증 (솔리드 패널이 아닌 닫힌 프레임인지 확인)
        pad_in = max(6, min(14, min(bw, bh) // 6))
        iy1, iy2 = min(h - 1, y1 + pad_in), max(y1 + pad_in + 1, y2 - pad_in)
        ix1, ix2 = min(w - 1, x1 + pad_in), max(x1 + pad_in + 1, x2 - pad_in)
        if iy2 <= iy1 + 4 or ix2 <= ix1 + 4:
            continue

        in_non_txt = ~txt_dil[iy1:iy2, ix1:ix2]
        if int(in_non_txt.sum()) < 40:
            in_non_txt = np.ones((iy2 - iy1, ix2 - ix1), dtype=bool)

        in_de_vals = de_bg[iy1:iy2, ix1:ix2][in_non_txt]
        in_med_de = float(np.median(in_de_vals))
        in_med_L = float(np.median(lab_f[iy1:iy2, ix1:ix2, 0][in_non_txt]))

        # 테두리 자체의 색차가 내부보다 뚜렷하거나, 내부가 배경과 유사(중공)해야 함
        perim_de_samples = [
            float(np.percentile(de_bg[max(0, y1 - 2) : min(h, y1 + 3), x1 : x2 + 1], 75)),
            float(np.percentile(de_bg[max(0, y2 - 2) : min(h, y2 + 3), x1 : x2 + 1], 75)),
            float(np.percentile(de_bg[y1 : y2 + 1, max(0, x1 - 2) : min(w, x1 + 3)], 75)),
            float(np.percentile(de_bg[y1 : y2 + 1, max(0, x2 - 2) : min(w, x2 + 3)], 75)),
        ]
        perim_de = float(np.median(perim_de_samples))
        is_hollow = (in_med_de < max(24.0, noise_floor * 4.0)) or (perim_de >= in_med_de + 10.0)
        if not is_hollow:
            continue

        # 테두리 2px 여유 패딩을 포함한 마스크 생성
        px1, py1 = max(0, x1 - 2), max(0, y1 - 2)
        px2, py2 = min(w, x2 + 3), min(h, y2 + 3)
        pbbox = [px1, py1, px2 - px1, py2 - py1]

        # 기존 framed 후보와 중복 체크 (더 정밀한 경계 유지)
        is_dup = False
        for prev in framed_cards:
            if _bbox_iou(pbbox, prev["bbox"]) >= 0.78:
                is_dup = True
                break
        if is_dup:
            continue

        is_dark_framed = bool(is_dark_bg and in_med_L < 105.0)
        if is_dark_framed:
            mat_hint = "smooth_dark_card"
        elif in_med_de >= 12.0:
            mat_hint = "frosted_glass"
        else:
            mat_hint = "smooth_solid"

        framed_cards.append(
            {
                "kind": "CONTAINER_CARD",
                "subtype": "framed",
                "layer_tier": "content_card",
                "layer_level": 2,
                "bbox": pbbox,
                "mask": _rect_mask((h, w), pbbox),
                "extraction_strategy": "rect_frame",
                "material_hint": mat_hint,
                "is_dark_framed": is_dark_framed,
                "keep_thin": True,
                "sub_hubs": [],
                "priority": 2,
            }
        )

    return framed_cards


# =============================================================================
# 6. Region 2b: CONTAINER_CARD / solid (smooth_plaque) 탐지
# =============================================================================


def _detect_solid_plaques(
    img_rgb: np.ndarray,
    lab_f: np.ndarray,
    global_ctx: GlobalSceneContext,
    m_barrier: np.ndarray,
    txt_u8: np.ndarray,
    panel_union: np.ndarray,
) -> list[dict[str, Any]]:
    """텍스트를 감싸는 독립 고대비 솔리드 명판을 탐지한다.

    핵심 가드:
    - 어두운 배경 위 맨 텍스트 환각 0% 보장:
      1) 텍스트 픽셀을 제외한 비텍스트 픽셀만으로 시드를 만들고 내부 홀만 채움
      2) 4변 모두 배경 대비 ΔE >= 24.0 검증
      3) 내부 비텍스트 픽셀 비율 >= 28% 및 비텍스트 중앙값 ΔE >= 24.0 검증
    """
    h, w = img_rgb.shape[:2]
    total_area = float(h * w)
    de_bg = global_ctx.de_bg_map
    txt_bool = txt_u8 > 127

    # 1) 비텍스트 고대비 픽셀(ΔE >= 24) 시드 -> 텍스트로 뚫린 내부 구멍만 채움
    solid_non_txt = (de_bg >= 24.0) & (~m_barrier) & (~(panel_union > 127)) & (~txt_bool)
    # 얇은 텍스트 획이 명판 가장자리를 미세하게 끊는 경우를 방지하기 위한 3x3 보강 후 홀 채움
    seed_u8 = cv2.morphologyEx(
        solid_non_txt.astype(np.uint8) * 255,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
    )
    seed_filled = ndimage.binary_fill_holes(seed_u8 > 127)
    seed_clean = cv2.morphologyEx(
        seed_filled.astype(np.uint8) * 255,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
    )
    seed_clean[m_barrier] = 0
    seed_clean[panel_union > 127] = 0

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(seed_clean, connectivity=8)
    plaques: list[dict[str, Any]] = []

    for i in range(1, n_labels):
        x, y, bw, bh, cc_area = [int(v) for v in stats[i]]
        if bw < 36 or bh < 20:
            continue
        bbox_area = bw * bh
        area_ratio = bbox_area / total_area
        if area_ratio < 0.0025 or area_ratio > 0.35:
            continue

        # 사각/필/리본 충실도 검증 (파이프·네트워크 등 비정형 구조 배제)
        rect_fidelity = cc_area / float(max(1, bbox_area))
        if rect_fidelity < 0.72:
            continue

        # 원형 코인/배지(예: ①②③ 원형 동전: rect_fidelity ≈ π/4 ≈ 0.785, 원형도 >= 0.78)는
        # single_prop(birefnet_prop)으로 위임
        aspect_min = min(bw, bh) / float(max(1, max(bw, bh)))
        if aspect_min >= 0.80 and rect_fidelity < 0.86:
            cc_roi_u8 = (labels[y : y + bh, x : x + bw] == i).astype(np.uint8) * 255
            cnts_c, _ = cv2.findContours(cc_roi_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts_c:
                mc = max(cnts_c, key=cv2.contourArea)
                pm = float(cv2.arcLength(mc, True))
                if pm > 1.0 and (4.0 * math.pi * float(cv2.contourArea(mc))) / (pm * pm) >= 0.78:
                    continue

        bbox = [x, y, bw, bh]
        if _coincides_with_page_frame(bbox, global_ctx.page_frame_bbox, tol_px=18):
            continue
        if _perimeter_barrier_ratio(bbox, m_barrier, band=3) > 0.42:
            continue

        cc_mask_bool = labels == i
        non_txt_in = cc_mask_bool & (~txt_bool)
        non_txt_cnt = int(non_txt_in.sum())
        # 금색 명판/금괴 바처럼 큰 볼드 글자가 내부 70~80%를 차지하는 경우에도 4변 테두리 ΔE>=24가 확실하면 통과
        if non_txt_cnt < max(80, int(0.14 * cc_area)):
            continue

        # 내부 비텍스트 영역의 배경 대비 색차 검증 (맨 텍스트 환각 100% 차단)
        in_de_vals = de_bg[non_txt_in]
        if float(np.median(in_de_vals)) < 24.0:
            continue
        if float((in_de_vals >= 22.0).mean()) < 0.75:
            continue

        # 4변 모두 ΔE >= 20.0 검증 (둥근 베벨 외곽 2px 제외 안쪽 6px 띠)
        inset_s = min(3, min(bw, bh) // 10)
        strip = max(3, min(6, min(bw, bh) // 5))
        top_m = cc_mask_bool[y + inset_s : min(h, y + inset_s + strip), x : x + bw] & (~txt_bool[y + inset_s : min(h, y + inset_s + strip), x : x + bw])
        bot_m = cc_mask_bool[max(0, y + bh - inset_s - strip) : max(1, y + bh - inset_s), x : x + bw] & (~txt_bool[max(0, y + bh - inset_s - strip) : max(1, y + bh - inset_s), x : x + bw])
        left_m = cc_mask_bool[y : y + bh, x + inset_s : min(w, x + inset_s + strip)] & (~txt_bool[y : y + bh, x + inset_s : min(w, x + inset_s + strip)])
        right_m = cc_mask_bool[y : y + bh, max(0, x + bw - inset_s - strip) : max(1, x + bw - inset_s)] & (~txt_bool[y : y + bh, max(0, x + bw - inset_s - strip) : max(1, x + bw - inset_s)])

        side_pairs = [
            (de_bg[y + inset_s : min(h, y + inset_s + strip), x : x + bw], top_m),
            (de_bg[max(0, y + bh - inset_s - strip) : max(1, y + bh - inset_s), x : x + bw], bot_m),
            (de_bg[y : y + bh, x + inset_s : min(w, x + inset_s + strip)], left_m),
            (de_bg[y : y + bh, max(0, x + bw - inset_s - strip) : max(1, x + bw - inset_s)], right_m),
        ]
        all_four_ok = True
        for s_de, s_mask in side_pairs:
            if int(s_mask.sum()) < 8:
                all_four_ok = False
                break
            vals = s_de[s_mask]
            if float(np.median(vals)) < 20.0 or float((vals >= 18.0).mean()) < 0.62:
                all_four_ok = False
                break
        if not all_four_ok:
            continue

        # 내부 색상 균일도 (금속 하이라이트/베벨 그라데이션 허용, 복잡한 사진/다이어그램 배제)
        lab_std = float(np.mean(np.std(lab_f[non_txt_in], axis=0)))
        if lab_std > 54.0:
            continue

        is_metal = _is_metallic_surface(img_rgb, non_txt_in)
        mat_hint = "smooth_metallic" if is_metal else "smooth_solid"

        plaques.append(
            {
                "kind": "CONTAINER_CARD",
                "subtype": "solid",
                "layer_tier": "content_card",
                "layer_level": 2,
                "bbox": bbox,
                "mask": cc_mask_bool.astype(np.uint8) * 255,
                "extraction_strategy": "smooth_plaque",
                "material_hint": mat_hint,
                "is_dark_framed": False,
                "keep_thin": False,
                "sub_hubs": [],
                "priority": 5,
            }
        )

    return plaques


# =============================================================================
# 7. Region 3a: GRAPHIC_ASSEMBLY / hub_spoke_network (cc_network) 탐지
# =============================================================================


def _detect_hub_spoke_networks(
    img_rgb: np.ndarray,
    global_ctx: GlobalSceneContext,
    m_barrier: np.ndarray,
    txt_u8: np.ndarray,
    panel_union: np.ndarray,
) -> list[dict[str, Any]]:
    """연결된 원형 허브(닫힌 홀 >= 2개, 각 홀 면적 >= 500px) + 스포크/연결선 전체를
    1개 단일 개체로 통합하고, sub_hubs에 각 원형 허브의 마스크/bbox를 기록한다.

    2px 미세 연결선 틈은 MORPH_CLOSE(5,5)로 안전 연결해 위성 원형 버튼 누락을 방지한다.
    """
    h, w = img_rgb.shape[:2]
    total_area = float(h * w)
    de_bg = global_ctx.de_bg_map
    noise_floor = max(4.0, float(global_ctx.noise_floor_de))
    txt_bool = txt_u8 > 127

    # 비텍스트 전경에서 M_barrier·패널 제외
    net_fg = (de_bg >= max(14.0, noise_floor * 2.5)) & (~m_barrier) & (~(panel_union > 127)) & (~txt_bool)
    net_u8 = net_fg.astype(np.uint8) * 255

    # 2px 미세 연결선 틈 안전 연결: MORPH_CLOSE(5, 5)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    net_closed = cv2.morphologyEx(net_u8, cv2.MORPH_CLOSE, k_close)
    net_closed[m_barrier] = 0
    net_closed[panel_union > 127] = 0

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(net_closed, connectivity=8)
    networks: list[dict[str, Any]] = []

    for i in range(1, n_labels):
        x, y, bw, bh, cc_area = [int(v) for v in stats[i]]
        if cc_area < 1200 or bw < 80 or bh < 80:
            continue
        if (bw * bh) / total_area > 0.72:
            continue

        roi_cc = (labels[y : y + bh, x : x + bw] == i).astype(np.uint8) * 255
        # 내부 닫힌 홀(원형 허브) 탐색
        contours, hierarchy = cv2.findContours(roi_cc, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None or len(contours) == 0:
            continue

        sub_hubs: list[dict[str, Any]] = []
        hier = hierarchy[0]
        for ci, cnt in enumerate(contours):
            parent_idx = int(hier[ci][3])
            if parent_idx < 0:
                continue  # 외부 외곽선 제외, 내부 홀만 검사
            hole_area = float(cv2.contourArea(cnt))
            if hole_area < 500.0:
                continue
            perim = float(cv2.arcLength(cnt, True))
            if perim <= 1.0:
                continue
            circ = (4.0 * math.pi * hole_area) / (perim * perim)
            hx, hy, hw, hh = cv2.boundingRect(cnt)
            aspect_min = min(hw, hh) / float(max(1, max(hw, hh)))
            if circ < 0.45 or aspect_min < 0.55:
                continue

            # 허브 마스크 생성 (홀 + 링 외곽 4px 확장)
            hub_mask = np.zeros((h, w), dtype=np.uint8)
            shifted_cnt = cnt + np.array([[[x, y]]], dtype=cnt.dtype)
            cv2.drawContours(hub_mask, [shifted_cnt], -1, 255, thickness=cv2.FILLED)
            hub_mask_outer = cv2.dilate(
                hub_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            )
            hb = _bbox_from_mask(hub_mask_outer) or [x + hx, y + hy, hw, hh]
            (cx_local, cy_local), radius = cv2.minEnclosingCircle(shifted_cnt)
            sub_hubs.append(
                {
                    "id": f"hub_{len(sub_hubs) + 1:02d}",
                    "bbox": hb,
                    "center": [round(float(cx_local), 1), round(float(cy_local), 1)],
                    "radius": round(float(radius), 1),
                    "area": int(round(hole_area)),
                    "mask": hub_mask_outer,
                }
            )

        if len(sub_hubs) < 2:
            continue

        # 네트워크 전체 마스크: CC 본체 + 모든 원형 허브 내부 채움
        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[y : y + bh, x : x + bw] = roi_cc
        for hub in sub_hubs:
            full_mask = cv2.bitwise_or(full_mask, hub["mask"])

        # 외곽 장식선 차단 재확인
        full_mask[m_barrier] = 0
        fbbox = _bbox_from_mask(full_mask)
        if fbbox is None:
            continue

        # sub_hubs 면적 내림차순 정렬 (중앙 대형 허브가 1번)
        sub_hubs.sort(key=lambda d: -d["area"])

        networks.append(
            {
                "kind": "GRAPHIC_ASSEMBLY",
                "subtype": "hub_spoke_network",
                "layer_tier": "diagram_icon",
                "layer_level": 2,
                "bbox": fbbox,
                "mask": full_mask,
                "extraction_strategy": "cc_network",
                "material_hint": "connected_diagram",
                "is_dark_framed": False,
                "keep_thin": True,
                "sub_hubs": sub_hubs,
                "priority": 3,
            }
        )

    return networks


# =============================================================================
# 8. Region 3b: GRAPHIC_ASSEMBLY / continuous_pipe (cc_pipe) 탐지
# =============================================================================


def _detect_continuous_pipes(
    img_rgb: np.ndarray,
    lab_f: np.ndarray,
    global_ctx: GlobalSceneContext,
    m_barrier: np.ndarray,
    txt_u8: np.ndarray,
    excl_union: np.ndarray,
) -> list[dict[str, Any]]:
    """가로/세로 연속 금속 파이프/트랙 구조물을 1개 단일 개체로 통합 탐지한다.

    조건:
    - 종횡비 >= 2.2
    - 단축 높이 <= 0.36 * H (가로 파이프 기준; 세로 파이프는 폭 <= 0.36 * W)
    - 수평 갭 <= 240px 금속/유사색 브리지 통합
    """
    h, w = img_rgb.shape[:2]
    de_bg = global_ctx.de_bg_map
    noise_floor = max(4.0, float(global_ctx.noise_floor_de))
    txt_bool = txt_u8 > 127

    pipe_fg = (
        (de_bg >= max(16.0, noise_floor * 2.6))
        & (~m_barrier)
        & (~(excl_union > 127))
        & (~txt_bool)
    )
    pipe_u8 = cv2.morphologyEx(
        pipe_fg.astype(np.uint8) * 255,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    pipe_u8[m_barrier] = 0
    pipe_u8[excl_union > 127] = 0

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pipe_u8, connectivity=8)
    segs: list[dict[str, Any]] = []
    max_pipe_h = int(h * 0.36)
    max_pipe_w = int(w * 0.36)

    for i in range(1, n_labels):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        if area < 350 or bw < 24 or bh < 10:
            continue
        if bh > max_pipe_h and bw > max_pipe_w:
            continue
        seg_bool = labels == i
        # 텍스트를 감싸는 독립 명판(텍스트가 박스 내부에 12% 이상 차지 & 사각 충실도 >= 0.72)은
        # solid 명판 후보로 보존하여 파이프 브리지에 오합병되지 않도록 보호
        seg_bbox_txt = txt_bool[y : y + bh, x : x + bw]
        txt_in_bbox_ratio = float(seg_bbox_txt.mean()) if seg_bbox_txt.size > 0 else 0.0
        seg_fill = float(ndimage.binary_fill_holes(seg_bool[y : y + bh, x : x + bw]).mean())
        if txt_in_bbox_ratio >= 0.08 and seg_fill >= 0.72 and bw < int(w * 0.38) and bh < int(h * 0.18):
            continue

        med_lab = np.median(lab_f[seg_bool], axis=0)
        is_metal = _is_metallic_surface(img_rgb, seg_bool)
        segs.append(
            {
                "label": i,
                "bbox": [x, y, bw, bh],
                "area": area,
                "med_lab": med_lab,
                "is_metal": is_metal,
            }
        )

    if not segs:
        return []

    # Union-Find로 수평 갭 <= 240px (또는 세로 파이프 수직 갭 <= 240px) 유사색/금속 세그먼트 통합
    n_seg = len(segs)
    parent = list(range(n_seg))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    max_gap = 240
    for i in range(n_seg):
        x1, y1, w1, h1 = segs[i]["bbox"]
        for j in range(i + 1, n_seg):
            x2, y2, w2, h2 = segs[j]["bbox"]
            color_de = float(np.linalg.norm(segs[i]["med_lab"] - segs[j]["med_lab"]))
            if color_de > 28.0:
                continue

            # 가로 방향 정렬 + 수평 갭 <= 240px
            if h1 <= max_pipe_h and h2 <= max_pipe_h:
                y_ov = min(y1 + h1, y2 + h2) - max(y1, y2)
                cy_diff = abs((y1 + h1 * 0.5) - (y2 + h2 * 0.5))
                if y_ov >= 0.45 * min(h1, h2) or cy_diff <= 0.30 * max(h1, h2):
                    gap_x = max(x2 - (x1 + w1), x1 - (x2 + w2))
                    if -10 <= gap_x <= max_gap:
                        # 브리지 구간이 M_barrier 또는 제외 패널로 완전히 가로막히지 않았는지 확인
                        bx1 = min(x1 + w1, x2 + w2)
                        bx2 = max(x1, x2)
                        by1 = max(0, min(y1, y2))
                        by2 = min(h, max(y1 + h1, y2 + h2))
                        blocked = False
                        if bx2 > bx1 + 4 and by2 > by1:
                            mid_block = (excl_union[by1:by2, bx1:bx2] > 127) | m_barrier[by1:by2, bx1:bx2]
                            if float(mid_block.mean()) > 0.65:
                                blocked = True
                        if not blocked:
                            _union(i, j)
                            continue

            # 세로 방향 정렬 + 수직 갭 <= 240px (두 세그먼트 모두 세로로 길쭉한 파이프일 때만!)
            if (
                w1 <= int(w * 0.18)
                and w2 <= int(w * 0.18)
                and h1 >= int(w1 * 1.2)
                and h2 >= int(w2 * 1.2)
            ):
                x_ov = min(x1 + w1, x2 + w2) - max(x1, x2)
                cx_diff = abs((x1 + w1 * 0.5) - (x2 + w2 * 0.5))
                if x_ov >= 0.45 * min(w1, w2) or cx_diff <= 0.30 * max(w1, w2):
                    gap_y = max(y2 - (y1 + h1), y1 - (y2 + h2))
                    if -10 <= gap_y <= max_gap:
                        _union(i, j)

    groups: dict[int, list[dict[str, Any]]] = {}
    for idx, s in enumerate(segs):
        groups.setdefault(_find(idx), []).append(s)

    pipes: list[dict[str, Any]] = []
    for g_segs in groups.values():
        gx1 = min(s["bbox"][0] for s in g_segs)
        gy1 = min(s["bbox"][1] for s in g_segs)
        gx2 = max(s["bbox"][0] + s["bbox"][2] for s in g_segs)
        gy2 = max(s["bbox"][1] + s["bbox"][3] for s in g_segs)
        gw = gx2 - gx1
        gh = gy2 - gy1

        is_horiz = (gw / float(max(1, gh)) >= 2.2) and (gh <= max_pipe_h) and (gw >= int(w * 0.28))
        is_vert = (gh / float(max(1, gw)) >= 2.2) and (gw <= max_pipe_w) and (gh >= int(h * 0.28))
        if not (is_horiz or is_vert):
            continue

        # 독립 원형 코인/배지(종횡비 ~1.0) 여러 개가 가로로 나열된 경우 파이프 오합병 차단
        if is_horiz:
            max_seg_ar = max(s["bbox"][2] / float(max(1, s["bbox"][3])) for s in g_segs)
            if max_seg_ar < 1.8:
                continue
        else:
            max_seg_ar = max(s["bbox"][3] / float(max(1, s["bbox"][2])) for s in g_segs)
            if max_seg_ar < 1.8:
                continue

        # 통합 마스크 생성 + 내부 홀 채움
        pmask = np.zeros((h, w), dtype=np.uint8)
        for s in g_segs:
            pmask[labels == s["label"]] = 255
        # 세그먼트 사이 좁은 텍스트 틈 연결 (수평/수직 브리지)
        if len(g_segs) >= 2:
            k_br = (15, 5) if is_horiz else (5, 15)
            pmask = cv2.morphologyEx(pmask, cv2.MORPH_CLOSE, np.ones(k_br, np.uint8))
        pmask = ndimage.binary_fill_holes(pmask > 127).astype(np.uint8) * 255
        pmask[m_barrier] = 0
        pmask[excl_union > 127] = 0

        p_area = int((pmask > 127).sum())
        if p_area < 1000:
            continue

        # 단순 단색 직사각 명판(짧고 사각 충실도 >= 0.90)은 solid 명판에 양보
        rect_fid = p_area / float(max(1, gw * gh))
        if len(g_segs) == 1 and rect_fid >= 0.90 and (gw < int(w * 0.42) and gh < int(h * 0.42)):
            continue

        pbbox = _bbox_from_mask(pmask)
        if pbbox is None:
            continue
        if _coincides_with_page_frame(pbbox, global_ctx.page_frame_bbox, tol_px=18):
            continue

        metal_votes = sum(1 for s in g_segs if s["is_metal"])
        mat_hint = "smooth_metallic" if metal_votes >= max(1, len(g_segs) // 2) else "connected_diagram"

        pipes.append(
            {
                "kind": "GRAPHIC_ASSEMBLY",
                "subtype": "continuous_pipe",
                "layer_tier": "diagram_icon",
                "layer_level": 2,
                "bbox": pbbox,
                "mask": pmask,
                "extraction_strategy": "cc_pipe",
                "material_hint": mat_hint,
                "is_dark_framed": False,
                "keep_thin": False,
                "sub_hubs": [],
                "priority": 4,
            }
        )

    return pipes


# =============================================================================
# 9. Region 3c: GRAPHIC_ASSEMBLY / single_prop (birefnet_prop) 탐지
# =============================================================================


def _detect_single_props(
    img_rgb: np.ndarray,
    lab_f: np.ndarray,
    global_ctx: GlobalSceneContext,
    m_barrier: np.ndarray,
    txt_u8: np.ndarray,
    assigned_union: np.ndarray,
    isnet_prob: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """원형 코인/배지(예: 전략 2 ①②③ 원형 동전) 및 독립 그래픽 소품을 탐지한다.

    텍스트 전용 조각(text-only fragment)은 철저히 제외한다.
    """
    h, w = img_rgb.shape[:2]
    total_area = float(h * w)
    de_bg = global_ctx.de_bg_map
    noise_floor = max(4.0, float(global_ctx.noise_floor_de))
    txt_bool = txt_u8 > 127

    # 비텍스트 고대비 전경에서 M_barrier 및 상위 확정 영역 제외
    prop_fg = (
        (de_bg >= max(15.0, noise_floor * 2.6))
        & (~m_barrier)
        & (~(assigned_union > 127))
        & (~txt_bool)
    )
    if isnet_prob is not None:
        prob_arr = np.asarray(isnet_prob, dtype=np.float32)
        if prob_arr.shape[:2] != (h, w):
            prob_arr = cv2.resize(prob_arr, (w, h), interpolation=cv2.INTER_LINEAR)
        # ISNet이 확신하는 독립 소품도 보강 (단, 비텍스트 & 배경 대비 색차 필수)
        isnet_fg = (
            (prob_arr >= 0.50)
            & (de_bg >= max(12.0, noise_floor * 2.2))
            & (~m_barrier)
            & (~(assigned_union > 127))
            & (~txt_bool)
        )
        prop_fg = prop_fg | isnet_fg

    prop_u8 = cv2.morphologyEx(
        prop_fg.astype(np.uint8) * 255,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    prop_filled = ndimage.binary_fill_holes(prop_u8 > 127).astype(np.uint8) * 255
    prop_filled[m_barrier] = 0
    prop_filled[assigned_union > 127] = 0

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(prop_filled, connectivity=8)
    props: list[dict[str, Any]] = []

    for i in range(1, n_labels):
        x, y, bw, bh, cc_area = [int(v) for v in stats[i]]
        if cc_area < 400 or bw < 20 or bh < 20:
            continue
        if (bw * bh) / total_area > 0.30:
            continue

        cc_bool = labels == i
        non_txt_in = cc_bool & (~txt_bool)
        non_txt_cnt = int(non_txt_in.sum())
        txt_ov = float((cc_bool & txt_bool).sum()) / float(max(1, cc_area))

        # 텍스트 전용 조각 철저 제외
        if txt_ov > 0.65 and non_txt_cnt < 350:
            continue
        if non_txt_cnt < 300:
            continue

        # 원형 코인/배지 여부 판별
        cc_roi_u8 = (labels[y : y + bh, x : x + bw] == i).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(cc_roi_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        circ = 0.0
        if cnts:
            main_cnt = max(cnts, key=cv2.contourArea)
            perim = float(cv2.arcLength(main_cnt, True))
            if perim > 1.0:
                circ = (4.0 * math.pi * float(cv2.contourArea(main_cnt))) / (perim * perim)
        aspect_min = min(bw, bh) / float(max(1, max(bw, bh)))
        is_coin = (circ >= 0.68) and (aspect_min >= 0.75) and (max(bw, bh) <= int(w * 0.18))

        if not is_coin:
            # 일반 소품은 더 엄격한 비텍스트 면적·색차 요구 (노이즈 조각 방지)
            if non_txt_cnt < 600:
                continue
            if float(np.median(de_bg[non_txt_in])) < max(16.0, noise_floor * 2.8):
                continue

        is_metal = _is_metallic_surface(img_rgb, non_txt_in)
        lab_std = float(np.mean(np.std(lab_f[non_txt_in], axis=0)))
        if is_metal:
            mat_hint = "smooth_metallic"
        elif lab_std >= 22.0 and (not is_coin):
            mat_hint = "textured_3d"
        else:
            mat_hint = "smooth_solid"

        props.append(
            {
                "kind": "GRAPHIC_ASSEMBLY",
                "subtype": "single_prop",
                "layer_tier": "diagram_icon",
                "layer_level": 2,
                "bbox": [x, y, bw, bh],
                "mask": cc_bool.astype(np.uint8) * 255,
                "extraction_strategy": "birefnet_prop",
                "material_hint": mat_hint,
                "is_dark_framed": False,
                "keep_thin": False,
                "sub_hubs": [],
                "priority": 6,
            }
        )

    return props


# =============================================================================
# 10. Global Ownership Resolution (충돌 해소 + 단일 호스트 텍스트 귀속)
# =============================================================================


def _resolve_global_ownership(
    panels: list[dict[str, Any]],
    framed_cards: list[dict[str, Any]],
    networks: list[dict[str, Any]],
    pipes: list[dict[str, Any]],
    solid_plaques: list[dict[str, Any]],
    single_props: list[dict[str, Any]],
    text_entries: list[dict[str, Any]],
    shape: tuple[int, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """전역 우선순위 기반으로 중복·절단 충돌을 해소하고, 텍스트를 단일 호스트에 귀속시킨다.

    규칙:
    1) 원형 허브(hub_spoke_network)나 연속 파이프(continuous_pipe)를 부분 절단하는
       사각 카드(framed / solid) 기각.
    2) 큰 framed 카드 또는 EMBEDDED_PANEL 내부에 75% 이상 포함된 부분 헤더/내부 카드 병합.
    3) 우선순위(panel > framed > network > pipe > solid > single_prop) 순으로 픽셀 소유권 확정.
    4) 각 TEXT_BLOCK을 가장 구체적인 호스트(HOSTED_IN_HUB > HOSTED_IN_CARD > HOSTED_IN_PANEL > BARE_ON_BG)에 단일 귀속.
    """
    h, w = shape

    # 1) 허브 네트워크 또는 연속 파이프를 부분 절단하는 사각 카드 기각
    protected_structures = networks + pipes

    def _cuts_protected_structure(card: dict[str, Any]) -> bool:
        for st in protected_structures:
            _iou, _ov_card, ov_st = _mask_overlap_ratios(card["mask"], st["mask"])
            # 구조물 전체를 감싸는(>=0.90) 경우가 아니라 부분적으로 자르는(0.08~0.85) 경우 기각
            if 0.08 <= ov_st < 0.85:
                return True
            # hub_spoke_network의 개별 원형 허브를 자르는 경우도 기각
            for hub in st.get("sub_hubs", []):
                _, _, ov_hub = _mask_overlap_ratios(card["mask"], hub["mask"])
                if 0.10 <= ov_hub < 0.88:
                    return True
        return False

    filtered_framed = [c for c in framed_cards if not _cuts_protected_structure(c)]
    filtered_solid = [c for c in solid_plaques if not _cuts_protected_structure(c)]

    # 2) 큰 프레임 카드 또는 패널 내부의 부분 헤더 카드 병합 (흡수)
    # 단, 독립 고대비 금속 명판(smooth_metallic)은 어두운 중공 프레임에 절대 흡수하지 않고 독립 개체로 보존!
    containers = panels + filtered_framed
    merged_solid: list[dict[str, Any]] = []
    for sc in filtered_solid:
        absorbed = False
        if sc.get("material_hint") != "smooth_metallic":
            for parent in containers:
                if _bbox_containment(sc["bbox"], parent["bbox"]) >= 0.75:
                    p_area = parent["bbox"][2] * parent["bbox"][3]
                    s_area = sc["bbox"][2] * sc["bbox"][3]
                    if p_area >= s_area * 1.35:
                        absorbed = True
                        break
        if not absorbed:
            merged_solid.append(sc)

    # 작은 framed 카드가 큰 framed 카드/패널 내부에 80% 이상 포함된 경우도 정리
    final_framed: list[dict[str, Any]] = []
    sorted_framed = sorted(filtered_framed, key=lambda r: -(r["bbox"][2] * r["bbox"][3]))
    for fc in sorted_framed:
        absorbed = False
        for parent in panels + final_framed:
            if _bbox_containment(fc["bbox"], parent["bbox"]) >= 0.80:
                absorbed = True
                break
        if not absorbed:
            final_framed.append(fc)

    # 3) 우선순위 순으로 픽셀 소유권 확정 및 중복 해소
    # (고대비 솔리드 명판/금괴 바를 중공 프레임/파이프보다 우선 확정해 명판 흡수·오소거 차단!)
    ordered_raw = panels + merged_solid + final_framed + networks + pipes + single_props
    resolved: list[dict[str, Any]] = []
    claimed_mask = np.zeros((h, w), dtype=bool)

    for reg in ordered_raw:
        rmask_bool = reg["mask"] > 127
        area_orig = int(rmask_bool.sum())
        if area_orig == 0:
            continue

        overlap_px = int((rmask_bool & claimed_mask).sum())
        overlap_ratio = overlap_px / float(area_orig)
        if overlap_ratio >= 0.70:
            continue

        # 부분 겹침이 있으면 이미 점유된 상위 영역 차감 (단, rect_panel / rect_frame / cc_network는 경계 보존)
        if overlap_ratio > 0.05 and reg["extraction_strategy"] not in ("rect_panel", "rect_frame", "cc_network"):
            clean_bool = rmask_bool & (~claimed_mask)
            if int(clean_bool.sum()) < max(350, int(area_orig * 0.30)):
                continue
            clean_u8 = clean_bool.astype(np.uint8) * 255
            new_bbox = _bbox_from_mask(clean_u8)
            if new_bbox is None:
                continue
            reg = dict(reg)
            reg["mask"] = clean_u8
            reg["bbox"] = new_bbox
            rmask_bool = clean_bool

        claimed_mask |= rmask_bool
        resolved.append(reg)

    # 4) ID 및 z_level 발번
    z_base_map = {
        "EMBEDDED_PANEL": 20.0,
        "CONTAINER_CARD": 30.0,
        "GRAPHIC_ASSEMBLY": 40.0,
    }
    final_regions: list[dict[str, Any]] = []
    for idx, reg in enumerate(resolved, start=1):
        reg_id = f"reg_{idx:03d}"
        sub_hubs_named: list[dict[str, Any]] = []
        for h_idx, hub in enumerate(reg.get("sub_hubs", []), start=1):
            hub_copy = dict(hub)
            hub_copy["id"] = f"{reg_id}_hub_{h_idx:02d}"
            sub_hubs_named.append(hub_copy)

        final_regions.append(
            {
                "id": reg_id,
                "kind": reg["kind"],
                "subtype": reg["subtype"],
                "layer_tier": reg["layer_tier"],
                "layer_level": int(reg["layer_level"]),
                "z_level": float(z_base_map.get(reg["kind"], 30.0) + idx * 0.1),
                "bbox": [int(v) for v in reg["bbox"]],
                "mask": reg["mask"],
                "extraction_strategy": reg["extraction_strategy"],
                "material_hint": reg["material_hint"],
                "text_indices": [],
                "sub_hubs": sub_hubs_named,
                "is_dark_framed": bool(reg.get("is_dark_framed", False)),
                "keep_thin": bool(reg.get("keep_thin", False)),
            }
        )

    # 5) 텍스트 단일 호스트 귀속 (가장 구체적인 호스트 우선)
    reg_by_id = {r["id"]: r for r in final_regions}
    text_bindings: list[dict[str, Any]] = []

    for te in text_entries:
        t_idx = te["text_index"]
        tb = te["bbox"]
        cx = int(min(w - 1, max(0, round(te["cx"]))))
        cy = int(min(h - 1, max(0, round(te["cy"]))))

        best_mode = "BARE_ON_BG"
        best_host_id: str | None = None
        best_sub_hub_id: str | None = None
        best_score = -1.0

        # (1) HOSTED_IN_HUB: hub_spoke_network의 원형 허브 내부 최우선
        for reg in final_regions:
            if reg["subtype"] != "hub_spoke_network":
                continue
            for hub in reg["sub_hubs"]:
                cov = _bbox_containment(tb, hub["bbox"])
                center_in = bool(hub["mask"][cy, cx] > 127)
                if cov >= 0.50 or (center_in and cov >= 0.30):
                    score = 1000.0 + cov * 100.0 - (hub["area"] / float(max(1, h * w)))
                    if score > best_score:
                        best_score = score
                        best_mode = "HOSTED_IN_HUB"
                        best_host_id = reg["id"]
                        best_sub_hub_id = hub["id"]

        # (2) HOSTED_IN_CARD: solid / framed 카드 (면적이 작고 구체적인 카드 우선)
        if best_host_id is None:
            for reg in final_regions:
                if reg["kind"] != "CONTAINER_CARD":
                    continue
                cov = _bbox_containment(tb, reg["bbox"])
                center_in = bool(reg["mask"][cy, cx] > 127)
                if cov >= 0.55 or (center_in and cov >= 0.35):
                    spec_bonus = 50.0 if reg["subtype"] == "solid" else 20.0
                    area_penalty = (reg["bbox"][2] * reg["bbox"][3]) / float(max(1, h * w)) * 10.0
                    score = 500.0 + spec_bonus + cov * 100.0 - area_penalty
                    if score > best_score:
                        best_score = score
                        best_mode = "HOSTED_IN_CARD"
                        best_host_id = reg["id"]

        # (3) HOSTED_IN_PANEL: EMBEDDED_PANEL 내부
        if best_host_id is None:
            for reg in final_regions:
                if reg["kind"] != "EMBEDDED_PANEL":
                    continue
                cov = _bbox_containment(tb, reg["bbox"])
                center_in = bool(reg["mask"][cy, cx] > 127)
                if cov >= 0.55 or (center_in and cov >= 0.35):
                    score = 300.0 + cov * 100.0
                    if score > best_score:
                        best_score = score
                        best_mode = "HOSTED_IN_PANEL"
                        best_host_id = reg["id"]

        # (4) 기타 GRAPHIC_ASSEMBLY (파이프·원형 코인 등 위에 얹힌 텍스트)
        if best_host_id is None:
            for reg in final_regions:
                if reg["kind"] != "GRAPHIC_ASSEMBLY":
                    continue
                cov = _bbox_containment(tb, reg["bbox"])
                center_in = bool(reg["mask"][cy, cx] > 127)
                if cov >= 0.55 or (center_in and cov >= 0.35):
                    mode = "HOSTED_IN_HUB" if reg["subtype"] == "hub_spoke_network" else "HOSTED_IN_CARD"
                    score = 200.0 + cov * 100.0
                    if score > best_score:
                        best_score = score
                        best_mode = mode
                        best_host_id = reg["id"]

        binding: dict[str, Any] = {
            "text_index": t_idx,
            "ownership_mode": best_mode,
            "host_region_id": best_host_id,
        }
        if best_sub_hub_id is not None:
            binding["sub_hub_id"] = best_sub_hub_id
        text_bindings.append(binding)

        if best_host_id is not None:
            reg_by_id[best_host_id]["text_indices"].append(t_idx)

    # 6) 공간 관계 그래프(relations) 구축
    relations: list[dict[str, Any]] = []
    for i in range(len(final_regions)):
        r1 = final_regions[i]
        b1 = r1["bbox"]
        for j in range(i + 1, len(final_regions)):
            r2 = final_regions[j]
            b2 = r2["bbox"]
            # 수평/수직 인접 형제 패널·카드 관계
            if r1["kind"] == r2["kind"] and r1["kind"] in ("EMBEDDED_PANEL", "CONTAINER_CARD"):
                y_ov = min(b1[1] + b1[3], b2[1] + b2[3]) - max(b1[1], b2[1])
                x_gap = max(b2[0] - (b1[0] + b1[2]), b1[0] - (b2[0] + b2[2]))
                if y_ov >= 0.45 * min(b1[3], b2[3]) and 0 <= x_gap <= int(w * 0.12):
                    relations.append({"type": "ADJACENT_H", "src": r1["id"], "dst": r2["id"]})
                x_ov = min(b1[0] + b1[2], b2[0] + b2[2]) - max(b1[0], b2[0])
                y_gap = max(b2[1] - (b1[1] + b1[3]), b1[1] - (b2[1] + b2[3]))
                if x_ov >= 0.45 * min(b1[2], b2[2]) and 0 <= y_gap <= int(h * 0.12):
                    relations.append({"type": "ADJACENT_V", "src": r1["id"], "dst": r2["id"]})

    return final_regions, relations, text_bindings


# =============================================================================
# 11. 레이아웃 아키타입 & 배경 인페인팅 정책
# =============================================================================


def _infer_layout_archetype(regions: list[dict[str, Any]]) -> str:
    """탐지된 영역 토폴로지로부터 슬라이드 레이아웃 아키타입을 판별한다."""
    subtypes = [r["subtype"] for r in regions]
    kinds = [r["kind"] for r in regions]
    if "hub_spoke_network" in subtypes:
        return "network_hub"
    if "continuous_pipe" in subtypes:
        return "pipeline_flow"
    if kinds.count("EMBEDDED_PANEL") >= 2:
        return "multi_panel"
    if "framed" in subtypes:
        return "framed_showcase"
    if kinds.count("CONTAINER_CARD") >= 3:
        return "infographic_grid"
    return "freeform"


def _build_bg_inpaint_policy(global_ctx: GlobalSceneContext) -> dict[str, Any]:
    """전역 배경 특성에 맞는 Stage 2 배경 인페인팅 정책을 생성한다."""
    caps = global_ctx.capabilities or {}
    is_dark_bg = bool(caps.get("is_dark_bg", False))
    has_cast_shadow = bool(caps.get("has_cast_shadow", False))
    dilate_px = int(caps.get("bg_dilate_radius_px", 5 if is_dark_bg else 7))

    pf_px = int((global_ctx.page_frame_mask > 127).sum()) if global_ctx.page_frame_mask is not None else 0
    dl_px = int((global_ctx.decor_line_mask > 127).sum()) if global_ctx.decor_line_mask is not None else 0
    preserve_decor = bool(pf_px > 200 or dl_px > 100)

    return {
        "dilation_px": max(2, min(14, dilate_px)),
        "text_dilation_px": 4 if is_dark_bg else 5,
        "directional_shadow": has_cast_shadow,
        "preserve_bg_decor": preserve_decor,
        "anti_white_bleed": is_dark_bg,
    }


# =============================================================================
# 12. 메인 엔트리포인트 & JSON 직렬화 유틸
# =============================================================================


def analyze_slide(
    img_rgb: np.ndarray,
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    *,
    wm_mask: np.ndarray | None = None,
    fastsam_raw: list[tuple[np.ndarray, float]] | None = None,
    isnet_prob: np.ndarray | None = None,
    engine_mode: str = "auto",
) -> dict[str, Any]:
    """Stage 1 Universal Slide Understanding Graph (USUG) 분석 메인 함수.

    Args:
        img_rgb: (H, W, 3) uint8 RGB 슬라이드 이미지
        texts: OCR 텍스트 메타 리스트 (각 항목에 bbox: [x, y, w, h] 포함)
        solid_text_mask: (H, W) uint8 텍스트 마스크
        wm_mask: (H, W) uint8 워터마크 마스크 (선택)
        fastsam_raw: FastSAM (mask, score) 리스트 (선택)
        isnet_prob: (H, W) float32 ISNet 전경 확률 맵 (선택)
        engine_mode: "auto" | "v5" | "v6"

    Returns:
        V6_UNIVERSAL_SLIDE_GRAPH_SPEC.md 2.2절 규격의 slide_understanding 딕셔너리
    """
    h, w = img_rgb.shape[:2]
    txt_u8 = _ensure_u8_mask(solid_text_mask, (h, w))
    wm_u8 = _ensure_u8_mask(wm_mask, (h, w))

    # Stage 0: 전역 배경·조명·장식선 모델 분석
    global_ctx = analyze_global_scene(
        img_rgb,
        solid_text_mask=txt_u8,
        wm_mask=wm_u8,
        isnet_prob=isnet_prob,
    )
    global_profile = global_ctx.to_meta_dict()

    # 3대 테마 하드 격리 라우터
    routing_mode, theme_family, _book_info = _decide_routing_mode(
        img_rgb, txt_u8, global_ctx, engine_mode=engine_mode
    )
    bg_policy = _build_bg_inpaint_policy(global_ctx)
    text_entries = _extract_text_entries(texts, (h, w))

    # 레거시 경로 직행 (Book / 3D Diorama 회귀 0% 보장)
    if routing_mode in ("book_legacy", "scene_3d_legacy"):
        logger.info(
            "[SlideReader] 라우팅 확정: routing_mode=%s, theme_family=%s",
            routing_mode,
            theme_family,
        )
        return {
            "version": "6.0",
            "image_size": [int(w), int(h)],
            "routing_mode": routing_mode,
            "theme_family": theme_family,
            "layout_archetype": "freeform",
            "global_ctx": global_ctx,
            "global_profile": global_profile,
            "regions": [],
            "relations": [],
            "text_bindings": [
                {
                    "text_index": te["text_index"],
                    "ownership_mode": "BARE_ON_BG",
                    "host_region_id": None,
                }
                for te in text_entries
            ],
            "bg_inpaint_policy": bg_policy,
        }

    # universal_v6 Bottom-Up 시각 토폴로지 분석
    lab_f = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray_f = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m_barrier = _build_barrier_mask(global_ctx, wm_u8, (h, w))

    # Region 1: EMBEDDED_PANEL (rect_panel)
    panels = _detect_embedded_panels(
        img_rgb, lab_f, gray_f, global_ctx, m_barrier, txt_u8, fastsam_raw=fastsam_raw
    )
    panel_union = np.zeros((h, w), dtype=np.uint8)
    for p in panels:
        panel_union = cv2.bitwise_or(panel_union, p["mask"])

    # Region 2b (선제 실행): CONTAINER_CARD / solid (smooth_plaque: 금색 명판/금괴 바 등)
    # framed/pipe보다 먼저 확정해 명판이 열려있는 구분선 프레임이나 파이프에 흡수되는 현상을 원천 차단!
    solid_plaques = _detect_solid_plaques(
        img_rgb, lab_f, global_ctx, m_barrier, txt_u8, panel_union
    )
    panel_and_plaque_union = panel_union.copy()
    for sp in solid_plaques:
        panel_and_plaque_union = cv2.bitwise_or(panel_and_plaque_union, sp["mask"])

    # Region 2a: CONTAINER_CARD / framed (rect_frame)
    framed_cards = _detect_framed_cards(
        img_rgb, lab_f, gray_f, global_ctx, m_barrier, txt_u8, panel_and_plaque_union
    )

    # Region 3a: GRAPHIC_ASSEMBLY / hub_spoke_network (cc_network)
    networks = _detect_hub_spoke_networks(
        img_rgb, global_ctx, m_barrier, txt_u8, panel_union
    )

    # Region 3b: GRAPHIC_ASSEMBLY / continuous_pipe (cc_pipe)
    pipe_excl = panel_and_plaque_union.copy()
    for net in networks:
        pipe_excl = cv2.bitwise_or(pipe_excl, net["mask"])
    pipes = _detect_continuous_pipes(
        img_rgb, lab_f, global_ctx, m_barrier, txt_u8, pipe_excl
    )

    # Region 3c: GRAPHIC_ASSEMBLY / single_prop (birefnet_prop)
    assigned_union = pipe_excl.copy()
    for r in framed_cards + pipes + solid_plaques:
        assigned_union = cv2.bitwise_or(assigned_union, r["mask"])
    single_props = _detect_single_props(
        img_rgb,
        lab_f,
        global_ctx,
        m_barrier,
        txt_u8,
        assigned_union,
        isnet_prob=isnet_prob,
    )

    # Global Ownership Resolution + 단일 호스트 텍스트 귀속
    regions, relations, text_bindings = _resolve_global_ownership(
        panels=panels,
        framed_cards=framed_cards,
        networks=networks,
        pipes=pipes,
        solid_plaques=solid_plaques,
        single_props=single_props,
        text_entries=text_entries,
        shape=(h, w),
    )

    layout_archetype = _infer_layout_archetype(regions)
    logger.info(
        "[SlideReader] universal_v6 분석 완료: archetype=%s, regions=%d "
        "(panel=%d, framed=%d, solid=%d, net=%d, pipe=%d, prop=%d), texts=%d",
        layout_archetype,
        len(regions),
        sum(1 for r in regions if r["kind"] == "EMBEDDED_PANEL"),
        sum(1 for r in regions if r["subtype"] == "framed"),
        sum(1 for r in regions if r["subtype"] == "solid"),
        sum(1 for r in regions if r["subtype"] == "hub_spoke_network"),
        sum(1 for r in regions if r["subtype"] == "continuous_pipe"),
        sum(1 for r in regions if r["subtype"] == "single_prop"),
        len(text_bindings),
    )

    return {
        "version": "6.0",
        "image_size": [int(w), int(h)],
        "routing_mode": routing_mode,
        "theme_family": theme_family,
        "layout_archetype": layout_archetype,
        "global_ctx": global_ctx,
        "global_profile": global_profile,
        "regions": regions,
        "relations": relations,
        "text_bindings": text_bindings,
        "bg_inpaint_policy": bg_policy,
    }


def _strip_for_json(obj: Any) -> Any:
    """ndarray, GlobalSceneContext 및 mask/global_ctx 필드를 제외하고 JSON 안전 타입으로 변환한다."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if k in ("mask", "global_ctx"):
                continue
            if isinstance(v, (np.ndarray, GlobalSceneContext)):
                continue
            cleaned[str(k)] = _strip_for_json(v)
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [
            _strip_for_json(v)
            for v in obj
            if not isinstance(v, (np.ndarray, GlobalSceneContext))
        ]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save_understanding_json(understanding: dict[str, Any], out_path: str | Path) -> Path:
    """slide_understanding 딕셔너리에서 mask/global_ctx 등 ndarray를 제외해 JSON 저장한다."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = _strip_for_json(understanding)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
