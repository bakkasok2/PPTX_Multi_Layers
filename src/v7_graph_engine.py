"""PPTX Multi Layers v7.0 — Three-Layer Semantic Object Graph (3L-SOG) 엔진.

docs/V7_THREE_LAYER_GRAPH_SPEC.md (2.1절) 인터페이스 계약을 100% 준수한다.

주요 기능:
1. Stage 0 연동 (`src.global_scene_model.analyze_global_scene`)으로 전역 씬 프로파일,
   조명 불변 색차맵(`de_bg_map`), 배경 노이즈 플로어(`noise_floor_de`) 확보.
2. 배경 기하 구조 실측 (`bg_boundary_info`):
   - 상단 벽면/보케 vs 하단 책상 수평 경계선 `y_horizon` (0.18H..0.55H) 추정.
   - 원목 책상 위 초록/차콜 데스크 매트 존재 여부(`has_desk_mat`) 및 4꼭짓점 사다리꼴(`mat_poly`) 추정.
3. 기울어진 호스트 UI 노드 탐지 (`glass_bar`, `tile_3d`, `speech_bubble`, `ribbon`):
   - `cv2.minAreaRect` 기반 회전 사각형(`obb_center`, `obb_size`, `obb_poly`, `angle_deg`) 산출.
   - `|angle_deg| < 2.0`은 `0.0°`로 스냅, 화면 y-down 시계방향 `+` 규약 통일.
4. 비-UI L1 물리 사물 노드 및 외곽 소품 탐색 힌트(`outer_prop_hints`) 생성.
5. 그래프 엣지 추론 (`HOSTS_TEXT`, `SIBLING_OF`, `OCCLUDES`) + 텍스트 회전 동기화(`synced_texts`)
   + Kahn 위상 정렬 박리 순서(`peeling_order`) 산출 및 JSON 직렬화.
"""

from __future__ import annotations

import copy
import heapq
import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.global_scene_model import GlobalSceneContext, analyze_global_scene

logger = logging.getLogger(__name__)


# =============================================================================
# 1. 공통 기하 / 마스크 유틸리티
# =============================================================================


_SEMANTIC_TO_TIER: dict[str, tuple[str, int, str]] = {
    "glass_bar": ("ui_glass_bar", 3, "frosted_glass"),
    "tile_3d": ("ui_tile_3d", 3, "matte_card"),
    "speech_bubble": ("ui_speech_bubble", 3, "frosted_glass"),
    "ribbon": ("ui_ribbon", 3, "paper_ribbon"),
    "potted_plant": ("foreground_prop", 2, "botanical"),
    "desk_lamp": ("foreground_prop", 2, "metallic_lamp"),
    "diorama_map": ("diorama_prop", 2, "wood_3d"),
    "diorama_prop": ("diorama_prop", 2, "studio_prop"),
}

_UI_CLASSES = {"glass_bar", "tile_3d", "speech_bubble", "ribbon"}

_FLOAT_PRIORITY: dict[str, int] = {
    "glass_bar": 4,
    "speech_bubble": 4,
    "tile_3d": 3,
    "ribbon": 3,
    "desk_lamp": 2,
    "potted_plant": 2,
    "diorama_prop": 1,
    "diorama_map": 1,
}


def _to_rgb_u8(img_rgb: np.ndarray) -> np.ndarray:
    """입력을 (H, W, 3) uint8 RGB 배열로 정규화한다."""
    if img_rgb.ndim == 2:
        img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
    elif img_rgb.shape[2] == 4:
        img_rgb = img_rgb[:, :, :3]
    if img_rgb.dtype != np.uint8:
        if float(img_rgb.max()) <= 1.0:
            img_rgb = np.clip(img_rgb * 255.0, 0, 255).astype(np.uint8)
        else:
            img_rgb = np.clip(img_rgb, 0, 255).astype(np.uint8)
    return img_rgb


def _norm_mask_u8(mask: np.ndarray | None, h: int, w: int) -> np.ndarray:
    """마스크를 (H, W) uint8 (0 또는 255)로 정규화한다."""
    if mask is None:
        return np.zeros((h, w), dtype=np.uint8)
    m = mask
    if m.ndim == 3:
        m = m[:, :, 0]
    if m.shape[:2] != (h, w):
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    if m.dtype == bool:
        return m.astype(np.uint8) * 255
    thr = 127 if float(m.max()) > 1.0 else 0
    return (m > thr).astype(np.uint8) * 255


def _norm_prob_f32(prob: np.ndarray | None, h: int, w: int) -> np.ndarray | None:
    """확률 맵을 (H, W) float32 [0.0, 1.0]으로 정규화한다."""
    if prob is None:
        return None
    p = prob.astype(np.float32)
    if p.ndim == 3:
        p = p[:, :, 0]
    if p.shape[:2] != (h, w):
        p = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
    if float(p.max()) > 1.0:
        p = p / 255.0
    return np.clip(p, 0.0, 1.0)


def _bbox_xyxy(bbox: list[int]) -> tuple[int, int, int, int]:
    return int(bbox[0]), int(bbox[1]), int(bbox[0] + bbox[2]), int(bbox[1] + bbox[3])


def _bbox_iou(b1: list[int], b2: list[int]) -> float:
    ax1, ay1, ax2, ay2 = _bbox_xyxy(b1)
    bx1, by1, bx2, by2 = _bbox_xyxy(b2)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area1 = max(1, (ax2 - ax1) * (ay2 - ay1))
    area2 = max(1, (bx2 - bx1) * (by2 - by1))
    return float(inter) / float(area1 + area2 - inter)


def _bbox_gap(b1: list[int], b2: list[int]) -> float:
    ax1, ay1, ax2, ay2 = _bbox_xyxy(b1)
    bx1, by1, bx2, by2 = _bbox_xyxy(b2)
    dx = max(0, max(ax1 - bx2, bx1 - ax2))
    dy = max(0, max(ay1 - by2, by1 - ay2))
    return float(math.hypot(dx, dy))


def _mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    b1 = m1 > 127
    b2 = m2 > 127
    inter = int((b1 & b2).sum())
    if inter <= 0:
        return 0.0
    union = int((b1 | b2).sum())
    return float(inter) / float(max(1, union))


def _order_quad_clockwise(pts: np.ndarray) -> np.ndarray:
    """4개 꼭짓점을 [TL, TR, BR, BL] 시계방향(화면 y-down 기준)으로 정렬한다."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    # y-down 좌표계에서 atan2 증가 방향이 시계방향
    order = np.argsort(angles)
    cw = pts[order]

    # 시작점(TL) 선택: 상위 2개 점 중 x가 작은 점 (동률 시 x+y 최소)
    sums = cw[:, 0] + cw[:, 1]
    tl_idx = int(np.argmin(sums))
    cw = np.roll(cw, -tl_idx, axis=0)
    return cw


def _estimate_quad_horizontal_angle(hull: np.ndarray) -> float | None:
    """볼록 껍질에서 4꼭짓점 사다리꼴을 근사해 상·하변 평균 기울기([-45, +45]°)를 추정한다."""
    perim = float(cv2.arcLength(hull, True))
    if perim < 40.0:
        return None
    quad: np.ndarray | None = None
    for eps in (0.015, 0.02, 0.025, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(hull, eps * perim, True)
        if len(approx) == 4:
            quad = _order_quad_clockwise(approx.reshape(4, 2).astype(np.float32))
            break
    if quad is None:
        return None

    # 상변(TL->TR)과 하변(BL->BR) 각도 계산
    top_ang = math.degrees(math.atan2(float(quad[1, 1] - quad[0, 1]), float(quad[1, 0] - quad[0, 0])))
    bot_ang = math.degrees(math.atan2(float(quad[2, 1] - quad[3, 1]), float(quad[2, 0] - quad[3, 0])))
    if abs(top_ang) > 45.0 or abs(bot_ang) > 45.0:
        return None
    if abs(top_ang - bot_ang) <= 6.5:
        return 0.5 * (top_ang + bot_ang)
    return None


def _compute_obb_from_mask(
    mask_u8: np.ndarray,
    *,
    snap_deg: float = 2.0,
    prefer_quad_angle: bool = False,
) -> dict[str, Any]:
    """이진 마스크로부터 cv2.minAreaRect 기반 OBB 기하 정보를 산출한다.

    반환:
      bbox: [x, y, w, h]
      obb_center: [cx, cy]
      obb_size: [ow, oh]
      obb_poly: [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] (TL, TR, BR, BL 시계방향)
      angle_deg: float in [-45.0, +45.0], |angle| < snap_deg -> 0.0
      solidity: float
      rectangularity: float
    """
    h, w = mask_u8.shape[:2]
    m_bin = (mask_u8 > 127).astype(np.uint8)
    contours, _ = cv2.findContours(m_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {
            "bbox": [0, 0, 1, 1],
            "obb_center": [0.5, 0.5],
            "obb_size": [1.0, 1.0],
            "obb_poly": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            "angle_deg": 0.0,
            "solidity": 0.0,
            "rectangularity": 0.0,
        }

    all_pts = np.vstack(contours)
    x, y, bw, bh = cv2.boundingRect(all_pts)
    area_px = float(m_bin.sum())
    hull = cv2.convexHull(all_pts)
    hull_area = max(1.0, float(cv2.contourArea(hull)))
    solidity = float(np.clip(area_px / hull_area, 0.0, 1.0))

    rect = cv2.minAreaRect(hull)
    box = cv2.boxPoints(rect)
    quad = _order_quad_clockwise(box)

    # 상단 변 벡터(TL -> TR) 기준 각도를 [-45, +45]로 정규화
    # 90도 단위 회전이 필요하면 꼭짓점을 순환 이동
    dx = float(quad[1, 0] - quad[0, 0])
    dy = float(quad[1, 1] - quad[0, 1])
    raw_angle = math.degrees(math.atan2(dy, dx))

    while raw_angle > 45.0:
        quad = np.roll(quad, 1, axis=0)
        dx = float(quad[1, 0] - quad[0, 0])
        dy = float(quad[1, 1] - quad[0, 1])
        raw_angle = math.degrees(math.atan2(dy, dx))
    while raw_angle < -45.0:
        quad = np.roll(quad, -1, axis=0)
        dx = float(quad[1, 0] - quad[0, 0])
        dy = float(quad[1, 1] - quad[0, 1])
        raw_angle = math.degrees(math.atan2(dy, dx))

    ow = float(math.hypot(quad[1, 0] - quad[0, 0], quad[1, 1] - quad[0, 1]))
    oh = float(math.hypot(quad[3, 0] - quad[0, 0], quad[3, 1] - quad[0, 1]))
    obb_area = max(1.0, ow * oh)
    rectangularity = float(np.clip(area_px / obb_area, 0.0, 1.0))

    # 원근 사다리꼴 카드(UI 호스트)에서 minAreaRect가 측변 수렴에 끌릴 때 상·하변 평균 각도로 보정
    if prefer_quad_angle and solidity >= 0.86:
        q_ang = _estimate_quad_horizontal_angle(hull)
        if q_ang is not None and abs(q_ang) >= snap_deg:
            raw_angle = q_ang
            # 보정된 각도로 회전 OBB 폴리곤 재투영
            cx_tmp = float(quad[:, 0].mean())
            cy_tmp = float(quad[:, 1].mean())
            pts_f = hull.reshape(-1, 2).astype(np.float32)
            rad = math.radians(-raw_angle)
            c_r, s_r = math.cos(rad), math.sin(rad)
            rx = (pts_f[:, 0] - cx_tmp) * c_r - (pts_f[:, 1] - cy_tmp) * s_r
            ry = (pts_f[:, 0] - cx_tmp) * s_r + (pts_f[:, 1] - cy_tmp) * c_r
            lx1, lx2 = float(rx.min()), float(rx.max())
            ly1, ly2 = float(ry.min()), float(ry.max())
            loc_box = np.array([[lx1, ly1], [lx2, ly1], [lx2, ly2], [lx1, ly2]], dtype=np.float32)
            c_f, s_f = math.cos(-rad), math.sin(-rad)
            quad = np.empty_like(loc_box)
            quad[:, 0] = loc_box[:, 0] * c_f - loc_box[:, 1] * s_f + cx_tmp
            quad[:, 1] = loc_box[:, 0] * s_f + loc_box[:, 1] * c_f + cy_tmp
            ow = max(1.0, lx2 - lx1)
            oh = max(1.0, ly2 - ly1)

    angle_deg = 0.0 if abs(raw_angle) < snap_deg else round(float(raw_angle), 2)

    # angle_deg == 0.0 스냅 시 축정렬 폴리곤으로 깔끔하게 정리
    cx = float(quad[:, 0].mean())
    cy = float(quad[:, 1].mean())
    if angle_deg == 0.0:
        x1_f, y1_f = float(x), float(y)
        x2_f, y2_f = float(x + bw), float(y + bh)
        quad = np.array(
            [[x1_f, y1_f], [x2_f, y1_f], [x2_f, y2_f], [x1_f, y2_f]],
            dtype=np.float32,
        )
        cx = 0.5 * (x1_f + x2_f)
        cy = 0.5 * (y1_f + y2_f)
        ow = float(bw)
        oh = float(bh)
    else:
        quad[:, 0] = np.clip(quad[:, 0], 0.0, float(w))
        quad[:, 1] = np.clip(quad[:, 1], 0.0, float(h))

    return {
        "bbox": [int(x), int(y), int(bw), int(bh)],
        "obb_center": [round(cx, 2), round(cy, 2)],
        "obb_size": [round(ow, 2), round(oh, 2)],
        "obb_poly": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in quad],
        "angle_deg": float(angle_deg),
        "solidity": round(solidity, 4),
        "rectangularity": round(rectangularity, 4),
    }


def _normalize_scene_profile(raw_profile: str, bg_boundary_info: dict[str, Any]) -> str:
    """설계서 4종 scene_profile 값으로 정규화한다."""
    valid = {"diorama_3d", "dark_infographic", "book_spread", "flat_editorial"}
    if bg_boundary_info.get("has_desk_mat") or (
        bg_boundary_info.get("y_horizon") is not None and raw_profile != "book_spread"
    ):
        return "diorama_3d"
    if raw_profile in valid:
        return raw_profile
    return "flat_editorial"


# =============================================================================
# 2. 배경 기하 구조 실측 (y_horizon, has_desk_mat, mat_poly)
# =============================================================================


def _detect_background_geometry(
    img_rgb: np.ndarray,
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    isnet_prob: np.ndarray | None,
    scene_ctx: GlobalSceneContext,
) -> dict[str, Any]:
    """상단 벽면/보케 vs 하단 책상 수평 경계선(y_horizon) 및 데스크 매트 사다리꼴(mat_poly)을 추정한다."""
    h, w = img_rgb.shape[:2]
    hs = max(90, h // 2)
    ws = max(160, w // 2)
    scale_x = float(w) / float(ws)
    scale_y = float(h) / float(hs)

    rgb_s = cv2.resize(img_rgb, (ws, hs), interpolation=cv2.INTER_AREA)
    blur_s = cv2.GaussianBlur(rgb_s, (5, 5), 1.2)
    lab_s = cv2.cvtColor(blur_s, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv_s = cv2.cvtColor(blur_s, cv2.COLOR_RGB2HSV)

    txt_s = cv2.resize(solid_text_mask, (ws, hs), interpolation=cv2.INTER_NEAREST) > 127
    wm_s = cv2.resize(wm_mask, (ws, hs), interpolation=cv2.INTER_NEAREST) > 127
    fg_excl = txt_s | wm_s
    if isnet_prob is not None:
        isnet_s = cv2.resize(isnet_prob, (ws, hs), interpolation=cv2.INTER_AREA)
        fg_excl = fg_excl | (isnet_s > 0.68)

    # --- (1) y_horizon 추정 (0.18H .. 0.55H) ---
    y_min = max(12, int(round(hs * 0.18)))
    y_max = min(hs - 12, int(round(hs * 0.55)))
    band = max(8, int(round(hs * 0.035)))
    gap = max(3, int(round(hs * 0.01)))

    # 열 단위로 상하 대역 Lab 색차 + 수직 에지 강도 측정
    gray_s = cv2.cvtColor(blur_s, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sy_s = np.abs(cv2.Sobel(gray_s, cv2.CV_32F, 0, 1, ksize=3))

    row_scores = np.zeros(y_max - y_min, dtype=np.float32)
    row_covs = np.zeros(y_max - y_min, dtype=np.float32)
    row_des = np.zeros(y_max - y_min, dtype=np.float32)

    valid_bg = ~fg_excl
    for idx, y in enumerate(range(y_min, y_max)):
        y_up1 = max(0, y - gap - band)
        y_up2 = max(y_up1 + 1, y - gap)
        y_dn1 = min(hs - 1, y + gap)
        y_dn2 = min(hs, y + gap + band)

        up_valid = valid_bg[y_up1:y_up2, :]
        dn_valid = valid_bg[y_dn1:y_dn2, :]
        col_ok = (up_valid.sum(axis=0) >= max(2, band // 3)) & (dn_valid.sum(axis=0) >= max(2, band // 3))
        if int(col_ok.sum()) < int(ws * 0.22):
            continue

        up_mean = lab_s[y_up1:y_up2, :, :].mean(axis=0)
        dn_mean = lab_s[y_dn1:y_dn2, :, :].mean(axis=0)
        de_col = np.linalg.norm(dn_mean - up_mean, axis=1)
        de_valid = de_col[col_ok]

        med_de = float(np.median(de_valid))
        cov = float((de_valid >= 11.0).mean())
        edge_med = float(np.median(sy_s[max(0, y - 2) : min(hs, y + 3), col_ok]))
        row_des[idx] = med_de
        row_covs[idx] = cov
        row_scores[idx] = med_de * (0.4 + cov) + 0.25 * edge_med

    y_horizon: int | None = None
    if row_scores.size > 0:
        best_i = int(np.argmax(row_scores))
        best_de = float(row_des[best_i])
        best_cov = float(row_covs[best_i])
        # 평면 단색 슬라이드 오탐 방지: 상/하 영역 색차와 수평 피복률 모두 유의미해야 함
        if best_de >= 12.0 and best_cov >= 0.35:
            y_horizon = int(round((y_min + best_i) * scale_y))
            y_horizon = max(int(h * 0.18), min(int(h * 0.55), y_horizon))

    # --- (2) has_desk_mat & mat_poly 추정 ---
    has_desk_mat = False
    mat_poly: list[list[int]] | None = None

    y_desk_s = int(round(y_horizon / scale_y)) if y_horizon is not None else int(round(hs * 0.24))
    y_desk_s = max(int(hs * 0.14), min(int(hs * 0.52), y_desk_s))

    r_s = rgb_s[:, :, 0].astype(np.int16)
    g_s = rgb_s[:, :, 1].astype(np.int16)
    b_s = rgb_s[:, :, 2].astype(np.int16)
    h_ch = hsv_s[:, :, 0]
    s_ch = hsv_s[:, :, 1]
    v_ch = hsv_s[:, :, 2]

    lower_region = np.zeros((hs, ws), dtype=bool)
    lower_region[max(0, y_desk_s - int(hs * 0.08)) :, :] = True

    # 비마스크(텍스트/워터마크/강전경 제외) 픽셀에서 초록 또는 차콜 매트 후보 탐색
    non_fg = ~fg_excl
    # 초록 데스크 매트: 녹색~청록 계열(H∈[36, 102]), 중간 채도, R보다 G가 우세
    green_mat = (
        lower_region
        & non_fg
        & (h_ch >= 36)
        & (h_ch <= 102)
        & (s_ch >= 14)
        & (s_ch <= 145)
        & (v_ch >= 30)
        & (v_ch <= 175)
        & (g_s >= r_s)
        & (g_s >= b_s - 4)
    )
    # 차콜 데스크 매트: 저채도 어두운 중성 톤(S<=38, V∈[32, 120])
    charcoal_mat = (
        lower_region
        & non_fg
        & (s_ch <= 38)
        & (v_ch >= 32)
        & (v_ch <= 120)
    )

    # 원목/책상 바닥 톤 단서(하단/좌우 테두리에 따뜻한 갈색 목재가 존재하는지 확인)
    wood_mask = (
        lower_region
        & (r_s > g_s + 6)
        & (g_s > b_s + 6)
        & (s_ch >= 28)
        & (v_ch >= 45)
        & (v_ch <= 215)
    )
    wood_ratio = float(wood_mask.sum()) / float(max(1, int(lower_region.sum())))

    # 초록 매트가 충분하면 우선 채택, 아니면 원목 배경 위 차콜 매트 확인
    cand_mat = green_mat
    if float(green_mat.sum()) / float(hs * ws) < 0.12:
        if wood_ratio >= 0.08 and float(charcoal_mat.sum()) / float(hs * ws) >= 0.14:
            cand_mat = charcoal_mat

    cand_ratio = float(cand_mat.sum()) / float(hs * ws)
    # 전체 배경이 단색 초록/어두운 슬라이드(wood_ratio == 0 and y_horizon is None)인 경우 오탐 방지
    if 0.12 <= cand_ratio <= 0.80 and (wood_ratio >= 0.03 or y_horizon is not None):
        # 내부 소품(지도/타일 등) 구멍을 메우되 외곽 매트 경계는 유지
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        m_u8 = cand_mat.astype(np.uint8) * 255
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k_open)
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k_close)

        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
        best_lbl = 0
        best_area = 0
        for lbl in range(1, num_l):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area > best_area:
                best_area = area
                best_lbl = lbl

        if best_lbl > 0 and float(best_area) / float(hs * ws) >= 0.14:
            comp = (labels == best_lbl).astype(np.uint8) * 255
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                hull = cv2.convexHull(np.vstack(contours))
                hull_area = float(cv2.contourArea(hull))
                hull_ratio = hull_area / float(hs * ws)
                if 0.18 <= hull_ratio <= 0.88:
                    quad_s = _fit_trapezoid_quad(hull, ws, hs)
                    if quad_s is not None:
                        quad_full = np.zeros((4, 2), dtype=np.float32)
                        quad_full[:, 0] = np.clip(quad_s[:, 0] * scale_x, 0.0, float(w - 1))
                        quad_full[:, 1] = np.clip(quad_s[:, 1] * scale_y, 0.0, float(h - 1))
                        quad_full = _order_quad_clockwise(quad_full)
                        has_desk_mat = True
                        mat_poly = [[int(round(p[0])), int(round(p[1]))] for p in quad_full]

                        # y_horizon이 아직 미확정이라면 매트 상단 변의 평균 y로 보강
                        if y_horizon is None:
                            top_y = int(round(0.5 * (mat_poly[0][1] + mat_poly[1][1])))
                            if int(h * 0.16) <= top_y <= int(h * 0.55):
                                y_horizon = top_y

    return {
        "y_horizon": y_horizon,
        "has_desk_mat": bool(has_desk_mat),
        "mat_poly": mat_poly,
    }


def _fit_trapezoid_quad(hull: np.ndarray, ws: int, hs: int) -> np.ndarray | None:
    """Convex hull로부터 가장 잘 맞는 4꼭짓점 사다리꼴을 추정한다."""
    perim = float(cv2.arcLength(hull, True))
    if perim < 20.0:
        return None

    # 1) Douglas-Peucker epsilon 스윕으로 정확한 4꼭짓점 탐색
    best_quad: np.ndarray | None = None
    for eps_ratio in (0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.065, 0.08):
        approx = cv2.approxPolyDP(hull, eps_ratio * perim, True)
        if len(approx) == 4:
            best_quad = approx.reshape(4, 2).astype(np.float32)
            break

    # 2) 실패 시 극값 코너(TL/TR/BR/BL) 투영으로 4꼭짓점 추출
    if best_quad is None:
        pts = hull.reshape(-1, 2).astype(np.float32)
        if pts.shape[0] < 4:
            return None
        s_sum = pts[:, 0] + pts[:, 1]
        s_diff = pts[:, 0] - pts[:, 1]
        tl = pts[int(np.argmin(s_sum))]
        br = pts[int(np.argmax(s_sum))]
        tr = pts[int(np.argmax(s_diff))]
        bl = pts[int(np.argmin(s_diff))]
        best_quad = np.stack([tl, tr, br, bl], axis=0)

    best_quad = _order_quad_clockwise(best_quad)
    # 퇴화 사각형 방지
    q_area = float(cv2.contourArea(best_quad.astype(np.float32)))
    if q_area < 0.08 * float(ws * hs):
        return None
    return best_quad


# =============================================================================
# 3. 기울어진 호스트 UI 노드 탐지 (glass_bar, tile_3d, speech_bubble, ribbon)
# =============================================================================


def _text_center_and_bbox(t: dict[str, Any]) -> tuple[float, float, list[int]]:
    tb = t.get("bbox") or [0, 0, 1, 1]
    x, y, bw, bh = [int(round(float(v))) for v in tb[:4]]
    bw = max(1, bw)
    bh = max(1, bh)
    return x + 0.5 * bw, y + 0.5 * bh, [x, y, bw, bh]


def _texts_inside_mask(
    mask_u8: np.ndarray,
    texts: list[dict[str, Any]],
) -> list[int]:
    """마스크 내부에 포함되는 텍스트 인덱스 목록을 반환한다."""
    h, w = mask_u8.shape[:2]
    m_dil = cv2.dilate(
        (mask_u8 > 127).astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    ) > 127
    inside: list[int] = []
    for idx, t in enumerate(texts):
        cx, cy, (tx, ty, tw, th) = _text_center_and_bbox(t)
        x1, y1 = max(0, tx), max(0, ty)
        x2, y2 = min(w, tx + tw), min(h, ty + th)
        if x2 <= x1 or y2 <= y1:
            continue
        cov = float(m_dil[y1:y2, x1:x2].mean())
        icx = max(0, min(w - 1, int(round(cx))))
        icy = max(0, min(h - 1, int(round(cy))))
        if cov >= 0.55 or (m_dil[icy, icx] and cov >= 0.35):
            inside.append(idx)
    return inside


def _check_four_side_boundary(
    gray: np.ndarray,
    obb_poly: list[list[float]],
    solid_text_mask: np.ndarray,
) -> int:
    """OBB 4변 중 유의미한 밝기/에지 경계가 관측되는 변의 개수(0~4)를 반환한다."""
    h, w = gray.shape[:2]
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    em = np.hypot(gx, gy)
    txt_b = solid_text_mask > 127

    sides_ok = 0
    pts = np.asarray(obb_poly, dtype=np.float32)
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        length = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if length < 12.0:
            continue
        n_samp = max(12, min(64, int(length / 4.0)))
        ts = np.linspace(0.1, 0.9, n_samp)
        xs = np.clip(np.round(p0[0] + ts * (p1[0] - p0[0])).astype(int), 2, w - 3)
        ys = np.clip(np.round(p0[1] + ts * (p1[1] - p0[1])).astype(int), 2, h - 3)

        # 각 샘플 점 주변 5x5 최대 에지 강도 (텍스트 픽셀 제외)
        hits = 0
        valid = 0
        for sx, sy in zip(xs, ys):
            if txt_b[sy, sx]:
                continue
            valid += 1
            local_max = float(em[sy - 2 : sy + 3, sx - 2 : sx + 3].max())
            if local_max >= 24.0:
                hits += 1
        if valid >= 4 and (float(hits) / float(valid)) >= 0.42:
            sides_ok += 1
    return sides_ok


def _classify_ui_host(
    img_rgb: np.ndarray,
    mask_u8: np.ndarray,
    obb: dict[str, Any],
    h: int,
    w: int,
) -> str:
    """UI 호스트 노드를 glass_bar / speech_bubble / ribbon / tile_3d 중 하나로 분류한다."""
    cx, cy = obb["obb_center"]
    ow, oh = obb["obb_size"]
    aspect = ow / max(1.0, oh)
    solidity = float(obb["solidity"])
    rectangularity = float(obb["rectangularity"])

    # 1) 상단 반투명 유리 제목바: cy < 0.34H, w/h >= 1.8
    if cy < 0.34 * h and aspect >= 1.8:
        return "glass_bar"

    # 2) 하단 종이 리본: cy > 0.72H, w/h >= 2.6
    if cy > 0.72 * h and aspect >= 2.6:
        return "ribbon"

    # 3) 말풍선: 오목한 삼각형 꼬리 돌출이 명확한 경우 (볼록 사다리꼴 3D 타일은 solidity >= 0.90)
    if 0.68 <= solidity <= 0.86 and rectangularity < 0.78 and aspect >= 1.15:
        return "speech_bubble"

    # 4) 기본: 3D 사각 타일
    return "tile_3d"


def _fallback_extract_host_mask_for_cluster(
    img_rgb: np.ndarray,
    lab_f32: np.ndarray,
    gray_f32: np.ndarray,
    solid_text_mask: np.ndarray,
    cluster_indices: list[int],
    texts: list[dict[str, Any]],
) -> np.ndarray | None:
    """FastSAM이 놓친 호스트 UI(특히 반투명 glass_bar 또는 타일)를 고대비/색상 영역 성장으로 탐지한다."""
    h, w = img_rgb.shape[:2]
    xs1, ys1, xs2, ys2 = [], [], [], []
    for idx in cluster_indices:
        _, _, (tx, ty, tw, th) = _text_center_and_bbox(texts[idx])
        xs1.append(tx)
        ys1.append(ty)
        xs2.append(tx + tw)
        ys2.append(ty + th)
    tx1, ty1, tx2, ty2 = min(xs1), min(ys1), max(xs2), max(ys2)
    tw, th = max(1, tx2 - tx1), max(1, ty2 - ty1)

    # 탐색 ROI 확장
    pad_x = max(24, int(round(tw * 0.35)))
    pad_y = max(20, int(round(th * 0.65)))
    rx1 = max(0, tx1 - pad_x)
    ry1 = max(0, ty1 - pad_y)
    rx2 = min(w, tx2 + pad_x)
    ry2 = min(h, ty2 + pad_y)
    if rx2 - rx1 < 24 or ry2 - ry1 < 18:
        return None

    # 텍스트 박스 내부 비-텍스트 픽셀에서 호스트 표면 대표 Lab 추출
    inner_non_txt = solid_text_mask[ty1:ty2, tx1:tx2] < 127
    if int(inner_non_txt.sum()) < 25:
        return None
    seed_lab = np.median(lab_f32[ty1:ty2, tx1:tx2][inner_non_txt], axis=0)

    # ROI 내 호스트 대표색과의 Lab 색차 계산
    roi_lab = lab_f32[ry1:ry2, rx1:rx2]
    de_seed = np.linalg.norm(roi_lab - seed_lab[None, None, :], axis=2)

    # ROI 외곽 테두리(배경 후보) 대비 색차가 충분해야 실제 UI 호스트로 인정
    rh, rw = roi_lab.shape[:2]
    border_mask = np.zeros((rh, rw), dtype=bool)
    b_m = max(3, min(10, min(rh, rw) // 8))
    border_mask[:b_m, :] = True
    border_mask[rh - b_m :, :] = True
    border_mask[:, :b_m] = True
    border_mask[:, rw - b_m :] = True
    bg_de_med = float(np.median(de_seed[border_mask]))
    if bg_de_med < 14.0:
        return None

    # 동적 임계값으로 연결성분 성장 (텍스트 픽셀은 내부 브리지로 허용)
    thr = float(np.clip(bg_de_med * 0.55, 11.0, 26.0))
    roi_txt = solid_text_mask[ry1:ry2, rx1:rx2] > 127
    cand = (de_seed <= thr) | roi_txt

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cand_u8 = cv2.morphologyEx(cand.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k5)
    cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)
    # 텍스트 중심이 속한 컴포넌트 선택
    lcx = int(round(0.5 * (tx1 + tx2) - rx1))
    lcy = int(round(0.5 * (ty1 + ty2) - ry1))
    lcx = max(0, min(rw - 1, lcx))
    lcy = max(0, min(rh - 1, lcy))
    target_lbl = int(labels[lcy, lcx])
    if target_lbl == 0:
        # 텍스트 영역 내 최빈 라벨 선택
        sub_lbls = labels[ty1 - ry1 : ty2 - ry1, tx1 - rx1 : tx2 - rx1]
        nz = sub_lbls[sub_lbls > 0]
        if nz.size == 0:
            return None
        vals, cnts = np.unique(nz, return_counts=True)
        target_lbl = int(vals[int(np.argmax(cnts))])

    comp = (labels == target_lbl).astype(np.uint8) * 255
    # ROI 외곽 테두리 3변 이상 닿아 넘쳤으면 배경 누수 -> 기각
    touches = sum(
        [
            bool(comp[0, :].any()),
            bool(comp[-1, :].any()),
            bool(comp[:, 0].any()),
            bool(comp[:, -1].any()),
        ]
    )
    if touches >= 3:
        return None

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[ry1:ry2, rx1:rx2] = comp
    obb = _compute_obb_from_mask(full_mask, snap_deg=2.0, prefer_quad_angle=True)
    _, cy_fb = obb["obb_center"]
    ow_fb, oh_fb = obb["obb_size"]
    is_upper_glass_cand = (cy_fb < 0.34 * h) and ((ow_fb / max(1.0, oh_fb)) >= 1.8)
    min_rect = 0.56 if is_upper_glass_cand else 0.62
    min_sides = 2 if is_upper_glass_cand else 3
    if obb["rectangularity"] < min_rect or obb["solidity"] < 0.70:
        return None

    sides_ok = _check_four_side_boundary(gray_f32, obb["obb_poly"], solid_text_mask)
    if sides_ok < min_sides:
        return None

    return full_mask


def _detect_ui_host_nodes(
    img_rgb: np.ndarray,
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    fastsam_raw: list[tuple[np.ndarray, float]],
) -> list[dict[str, Any]]:
    """텍스트 클러스터를 중심으로 기울어진 호스트 UI 노드(glass_bar/tile_3d/speech_bubble/ribbon)를 탐지한다."""
    h, w = img_rgb.shape[:2]
    total_area = float(h * w)
    if not texts:
        return []

    gray_f32 = cv2.cvtColor(cv2.GaussianBlur(img_rgb, (3, 3), 0.7), cv2.COLOR_RGB2GRAY).astype(np.float32)
    lab_f32 = cv2.cvtColor(cv2.GaussianBlur(img_rgb, (3, 3), 0.7), cv2.COLOR_RGB2LAB).astype(np.float32)

    # 1) FastSAM 후보 중 직사각/카드형 UI 컨테이너 선별
    candidates: list[dict[str, Any]] = []
    for raw_m, conf in fastsam_raw or []:
        m_u8 = _norm_mask_u8(raw_m, h, w)
        area = int((m_u8 > 127).sum())
        area_ratio = float(area) / total_area
        if not (0.008 <= area_ratio <= 0.34):
            continue

        t_indices = _texts_inside_mask(m_u8, texts)
        if not t_indices:
            continue

        obb = _compute_obb_from_mask(m_u8, snap_deg=2.0, prefer_quad_angle=True)
        _, cy_c = obb["obb_center"]
        ow_c, oh_c = obb["obb_size"]
        is_upper_glass = (cy_c < 0.34 * h) and ((ow_c / max(1.0, oh_c)) >= 1.8)
        min_rect_c = 0.56 if is_upper_glass else 0.66
        min_sol_c = 0.68 if is_upper_glass else 0.72
        if obb["solidity"] < min_sol_c or obb["rectangularity"] < min_rect_c:
            continue

        # 4변 경계 검증 (반투명 유리바는 2변 이상, 타일/리본/말풍선은 3변 이상 경계 보유)
        sides_ok = _check_four_side_boundary(gray_f32, obb["obb_poly"], solid_text_mask)
        min_sides_c = 2 if is_upper_glass else 3
        if sides_ok < min_sides_c:
            continue

        # 점수: 직사각형 정합도 + 솔리디티 + 경계 지지 + FastSAM 신뢰도
        score = (
            0.38 * obb["rectangularity"]
            + 0.28 * obb["solidity"]
            + 0.20 * (sides_ok / 4.0)
            + 0.14 * float(np.clip(conf, 0.0, 1.0))
        )
        candidates.append(
            {
                "mask": m_u8,
                "area": area,
                "obb": obb,
                "text_indices": sorted(set(t_indices)),
                "score": score,
                "sides_ok": sides_ok,
            }
        )

    # Atomic-First 선별:
    # 큰 마스크가 2개 이상의 독립된 작은 후보 마스크(각각 텍스트 포함, 서로 IoU < 0.25)를 포함하면 큰 마스크 제외
    keep_flags = [True] * len(candidates)
    for i, big in enumerate(candidates):
        sub_kids = []
        big_set = set(big["text_indices"])
        if len(big_set) < 2:
            continue
        for j, small in enumerate(candidates):
            if i == j or small["area"] >= big["area"] * 0.78:
                continue
            small_set = set(small["text_indices"])
            if small_set.issubset(big_set) and small["obb"]["rectangularity"] >= 0.72:
                sub_kids.append(j)
        # 서로 겹치지 않는 하위 카드 2개 이상이 존재하면 big은 복수 카드 병합체
        disjoint = []
        for j in sub_kids:
            if all(_mask_iou(candidates[j]["mask"], candidates[k]["mask"]) < 0.25 for k in disjoint):
                disjoint.append(j)
        if len(disjoint) >= 2:
            keep_flags[i] = False

    filtered = [c for c, ok in zip(candidates, keep_flags) if ok]
    # 중복 후보 NMS (점수 우선, 동점 시 더 타이트한 면적 우선)
    filtered.sort(key=lambda c: (c["score"], -c["area"]), reverse=True)
    selected: list[dict[str, Any]] = []
    assigned_texts: set[int] = set()

    for cand in filtered:
        if any(_mask_iou(cand["mask"], s["mask"]) >= 0.35 for s in selected):
            continue
        # 이미 배정된 텍스트와 대부분 겹치면 스킵
        new_texts = [t for t in cand["text_indices"] if t not in assigned_texts]
        if not new_texts:
            continue
        cand["text_indices"] = new_texts
        selected.append(cand)
        assigned_texts.update(new_texts)

    # 2) FastSAM에 잡히지 않은 미배정 텍스트 클러스터에 대해 고대비/색상 영역 성장 폴백
    unassigned = [i for i in range(len(texts)) if i not in assigned_texts]
    if unassigned:
        clusters = _cluster_unassigned_texts(unassigned, texts, h, w)
        for cl in clusters:
            fb_mask = _fallback_extract_host_mask_for_cluster(
                img_rgb, lab_f32, gray_f32, solid_text_mask, cl, texts
            )
            if fb_mask is None:
                continue
            if any(_mask_iou(fb_mask, s["mask"]) >= 0.35 for s in selected):
                continue
            obb = _compute_obb_from_mask(fb_mask, snap_deg=2.0, prefer_quad_angle=True)
            t_in = [i for i in _texts_inside_mask(fb_mask, texts) if i not in assigned_texts]
            if not t_in:
                t_in = list(cl)
            selected.append(
                {
                    "mask": fb_mask,
                    "area": int((fb_mask > 127).sum()),
                    "obb": obb,
                    "text_indices": sorted(set(t_in)),
                    "score": 0.72,
                    "sides_ok": 4,
                }
            )
            assigned_texts.update(t_in)

    # 3) UI 노드 객체 생성 및 분류
    ui_nodes: list[dict[str, Any]] = []
    class_counts: dict[str, int] = defaultdict(int)
    selected.sort(key=lambda c: (c["obb"]["bbox"][1], c["obb"]["bbox"][0]))

    for item in selected:
        obb = item["obb"]
        sem_cls = _classify_ui_host(img_rgb, item["mask"], obb, h, w)
        class_counts[sem_cls] += 1
        tier, level, mat_hint = _SEMANTIC_TO_TIER[sem_cls]
        node_id = f"{sem_cls}_{class_counts[sem_cls]:02d}"
        ui_nodes.append(
            {
                "id": node_id,
                "layer": "L1_OBJECTS",
                "semantic_class": sem_cls,
                "layer_tier": tier,
                "layer_level": level,
                "bbox": obb["bbox"],
                "obb_center": obb["obb_center"],
                "obb_size": obb["obb_size"],
                "obb_poly": obb["obb_poly"],
                "angle_deg": obb["angle_deg"],
                "mask": item["mask"],
                "text_indices": item["text_indices"],
                "material_hint": mat_hint,
                "z_rank": 0,
                "needs_amodal": False,
            }
        )

    return ui_nodes


def _cluster_unassigned_texts(
    indices: list[int],
    texts: list[dict[str, Any]],
    h: int,
    w: int,
) -> list[list[int]]:
    """미배정 텍스트를 근접도 + 회전각 유사성으로 클러스터링한다."""
    if not indices:
        return []
    parent = {i: i for i in indices}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    info = {i: _text_center_and_bbox(texts[i]) for i in indices}
    for pos_a in range(len(indices)):
        ia = indices[pos_a]
        _, _, ba = info[ia]
        ang_a = float(texts[ia].get("rotation_deg", 0.0))
        for pos_b in range(pos_a + 1, len(indices)):
            ib = indices[pos_b]
            _, _, bb = info[ib]
            ang_b = float(texts[ib].get("rotation_deg", 0.0))
            if abs(ang_a - ang_b) > 7.5:
                continue
            # 수평 겹침 및 수직 간격 검사
            ax1, ay1, ax2, ay2 = _bbox_xyxy(ba)
            bx1, by1, bx2, by2 = _bbox_xyxy(bb)
            ov_x = max(0, min(ax2, bx2) - max(ax1, bx1))
            min_w = max(1, min(ba[2], bb[2]))
            v_gap = max(0, max(ay1 - by2, by1 - ay2))
            max_v = max(28, int(round(max(ba[3], bb[3]) * 1.15)))
            if (ov_x / float(min_w)) >= 0.30 and v_gap <= max_v:
                union(ia, ib)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in indices:
        groups[find(i)].append(i)
    return [sorted(g) for g in groups.values()]


# =============================================================================
# 4. 비-UI 물리 사물 노드 및 외곽 소품 힌트(outer_prop_hints) 탐지
# =============================================================================


def _green_foliage_ratio(img_rgb: np.ndarray, mask_u8: np.ndarray) -> float:
    """마스크 내 녹색 식물(잎/줄기) 픽셀 비율을 반환한다."""
    m = mask_u8 > 127
    cnt = int(m.sum())
    if cnt < 20:
        return 0.0
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    r = img_rgb[:, :, 0].astype(np.int16)
    g = img_rgb[:, :, 1].astype(np.int16)
    b = img_rgb[:, :, 2].astype(np.int16)
    green = (
        m
        & (hsv[:, :, 0] >= 25)
        & (hsv[:, :, 0] <= 95)
        & (hsv[:, :, 1] >= 20)
        & (hsv[:, :, 2] >= 28)
        & (g >= r - 4)
        & (g > b + 4)
    )
    return float(green.sum()) / float(cnt)


def _classify_non_ui_prop(
    img_rgb: np.ndarray,
    mask_u8: np.ndarray,
    obb: dict[str, Any],
    h: int,
    w: int,
) -> str:
    """비-UI 물리 사물을 desk_lamp / potted_plant / diorama_map / diorama_prop으로 분류한다."""
    x, y, bw, bh = obb["bbox"]
    cx, cy = obb["obb_center"]
    area_ratio = float((mask_u8 > 127).sum()) / float(h * w)

    # 1) 우상단 스탠드 램프: 우상단 영역 + 강한 하이라이트(조명 반사)
    if cx >= 0.66 * w and cy <= 0.45 * h and area_ratio >= 0.015:
        roi_v = cv2.cvtColor(img_rgb[y : y + bh, x : x + bw], cv2.COLOR_RGB2HSV)[:, :, 2]
        sub_m = mask_u8[y : y + bh, x : x + bw] > 127
        if int(sub_m.sum()) > 0 and float((roi_v[sub_m] >= 225).mean()) >= 0.04:
            return "desk_lamp"

    # 2) 화분/식물: 외곽(좌측/상단/우측)에 위치하며 녹색 잎 비율 >= 10%
    is_outer = (x < 0.26 * w) or (y < 0.34 * h) or ((x + bw) > 0.74 * w)
    if is_outer and area_ratio <= 0.16:
        if _green_foliage_ratio(img_rgb, mask_u8) >= 0.10:
            return "potted_plant"

    # 3) 중앙 3D 지도/메인 조형물
    if 0.26 * w <= cx <= 0.80 * w and 0.24 * h <= cy <= 0.84 * h and area_ratio >= 0.045:
        return "diorama_map"

    return "diorama_prop"


def _detect_non_ui_nodes_and_outer_hints(
    img_rgb: np.ndarray,
    ui_nodes: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    isnet_prob: np.ndarray | None,
    fastsam_raw: list[tuple[np.ndarray, float]],
    scene_ctx: GlobalSceneContext,
    bg_boundary_info: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """비-UI L1 사물 노드와 외곽 소품(화분·꽃·램프·실타래·도구 등) 개별 추출 힌트 bbox를 생성한다."""
    h, w = img_rgb.shape[:2]
    total_area = float(h * w)

    # UI 호스트 통합 마스크
    ui_union = np.zeros((h, w), dtype=bool)
    for n in ui_nodes:
        ui_union |= (n["mask"] > 127)
    wm_b = wm_mask > 127
    txt_b = solid_text_mask > 127

    de_map = scene_ctx.de_bg_map
    noise_de = float(scene_ctx.noise_floor_de)
    de_thr = max(14.0, noise_de * 1.45)

    # 1) FastSAM 기반 비-UI 사물 후보 선별
    prop_cands: list[dict[str, Any]] = []
    for raw_m, conf in fastsam_raw or []:
        m_u8 = _norm_mask_u8(raw_m, h, w)
        m_b = m_u8 > 127
        area = int(m_b.sum())
        area_ratio = float(area) / total_area
        # 너무 작은 잡음이나 배경/매트 전체 크기 제외
        if not (0.0025 <= area_ratio <= 0.36):
            continue
        # 워터마크/UI 호스트와 과도하게 겹치면 제외
        if float((m_b & wm_b).sum()) / float(max(1, area)) > 0.35:
            continue
        if float((m_b & ui_union).sum()) / float(max(1, area)) > 0.45:
            continue

        # 순수 배경(낮은 색차 & 낮은 IS-Net 확률) 제외
        mean_de = float(de_map[m_b].mean())
        mean_isnet = float(isnet_prob[m_b].mean()) if isnet_prob is not None else 0.0
        if mean_de < de_thr and mean_isnet < 0.32:
            continue

        # 데스크 매트 자체와 거의 동일한 대형 마스크 제외
        if bg_boundary_info.get("has_desk_mat") and bg_boundary_info.get("mat_poly") is not None:
            mat_m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mat_m, [np.asarray(bg_boundary_info["mat_poly"], dtype=np.int32)], 255)
            if _mask_iou(m_u8, mat_m) >= 0.52:
                continue

        # UI 마스크 부분 차감
        clean_b = m_b & (~ui_union) & (~wm_b)
        if int(clean_b.sum()) < int(0.0020 * total_area):
            continue
        clean_u8 = clean_b.astype(np.uint8) * 255
        obb = _compute_obb_from_mask(clean_u8, snap_deg=2.0)

        # 점수: IS-Net + 색차 + FastSAM 신뢰도
        score = (
            0.45 * min(1.0, mean_de / 35.0)
            + 0.35 * mean_isnet
            + 0.20 * float(np.clip(conf, 0.0, 1.0))
        )
        prop_cands.append(
            {
                "mask": clean_u8,
                "area": int(clean_b.sum()),
                "obb": obb,
                "score": score,
            }
        )

    # Atomic-First NMS
    prop_cands.sort(key=lambda c: (c["score"], -c["area"]), reverse=True)
    selected_props: list[dict[str, Any]] = []
    for cand in prop_cands:
        if any(_mask_iou(cand["mask"], s["mask"]) >= 0.45 for s in selected_props):
            continue
        selected_props.append(cand)

    non_ui_nodes: list[dict[str, Any]] = []
    class_counts: dict[str, int] = defaultdict(int)
    selected_props.sort(key=lambda c: (c["obb"]["bbox"][1], c["obb"]["bbox"][0]))

    for item in selected_props:
        obb = item["obb"]
        sem_cls = _classify_non_ui_prop(img_rgb, item["mask"], obb, h, w)
        class_counts[sem_cls] += 1
        tier, level, mat_hint = _SEMANTIC_TO_TIER[sem_cls]
        node_id = f"{sem_cls}_{class_counts[sem_cls]:02d}"
        non_ui_nodes.append(
            {
                "id": node_id,
                "layer": "L1_OBJECTS",
                "semantic_class": sem_cls,
                "layer_tier": tier,
                "layer_level": level,
                "bbox": obb["bbox"],
                "obb_center": obb["obb_center"],
                "obb_size": obb["obb_size"],
                "obb_poly": obb["obb_poly"],
                "angle_deg": obb["angle_deg"],
                "mask": item["mask"],
                "text_indices": [],
                "material_hint": mat_hint,
                "z_rank": 0,
                "needs_amodal": False,
            }
        )

    # 2) 외곽 소품 힌트(outer_prop_hints) 수집:
    #    (a) 외곽에 위치한 비-UI 노드들 (화분·램프·꽃·실타래·도구 등)
    hint_bboxes: list[list[int]] = []
    for n in non_ui_nodes:
        bx, by, bw, bh = n["bbox"]
        is_outer = (
            n["semantic_class"] in ("potted_plant", "desk_lamp")
            or bx < int(w * 0.24)
            or by < int(h * 0.30)
            or (bx + bw) > int(w * 0.74)
            or (by + bh) > int(h * 0.84)
        )
        if is_outer:
            hint_bboxes.append([int(bx), int(by), int(bw), int(bh)])

    #    (b) FastSAM이 놓친 외곽 소품(좌측 꽃/화분, 상단 소형 화분, 우측 실타래/조각도/핀셋 등) 보강
    outer_zone = np.zeros((h, w), dtype=bool)
    outer_zone[:, : int(w * 0.24)] = True
    outer_zone[: int(h * 0.34), :] = True
    outer_zone[:, int(w * 0.72) :] = True
    outer_zone[int(h * 0.78) :, int(w * 0.65) :] = True

    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    r_ch = img_rgb[:, :, 0].astype(np.int16)
    g_ch = img_rgb[:, :, 1].astype(np.int16)
    b_ch = img_rgb[:, :, 2].astype(np.int16)

    # 식물/꽃/밝은 소품/고대비 외곽 소품 단서
    foliage_cue = (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 22) & (g_ch > b_ch + 6)
    warm_flower_or_tool = (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 95) & (de_map >= max(16.0, noise_de * 1.6))
    bright_cue = (hsv[:, :, 2] >= 205) & (de_map >= max(14.0, noise_de * 1.4))
    sal_cue = (isnet_prob >= 0.35) if isnet_prob is not None else np.zeros((h, w), dtype=bool)

    covered = ui_union | wm_b | txt_b
    for n in non_ui_nodes:
        covered |= (n["mask"] > 127)

    # 데스크 매트 평탄 내부는 제외(외곽 소품만 포착)
    residual = outer_zone & (~covered) & (sal_cue | (de_map >= max(20.0, noise_de * 1.9)) | foliage_cue | warm_flower_or_tool | bright_cue)

    # 1/2 스케일 연결성분으로 깔끔한 보강 힌트 추출
    hs, ws = max(90, h // 2), max(160, w // 2)
    res_s = cv2.resize(residual.astype(np.uint8) * 255, (ws, hs), interpolation=cv2.INTER_NEAREST)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    res_s = cv2.morphologyEx(res_s, cv2.MORPH_OPEN, k_open)
    res_s = cv2.morphologyEx(res_s, cv2.MORPH_CLOSE, k_close)

    num_l, _, stats, _ = cv2.connectedComponentsWithStats(res_s, connectivity=8)
    sx = float(w) / float(ws)
    sy = float(h) / float(hs)
    min_hint_area = int(0.0014 * hs * ws)
    max_hint_area = int(0.18 * hs * ws)

    for lbl in range(1, num_l):
        area_s = int(stats[lbl, cv2.CC_STAT_AREA])
        if not (min_hint_area <= area_s <= max_hint_area):
            continue
        bx = max(0, int(round(stats[lbl, cv2.CC_STAT_LEFT] * sx)))
        by = max(0, int(round(stats[lbl, cv2.CC_STAT_TOP] * sy)))
        bw = min(w - bx, max(12, int(round(stats[lbl, cv2.CC_STAT_WIDTH] * sx))))
        bh = min(h - by, max(12, int(round(stats[lbl, cv2.CC_STAT_HEIGHT] * sy))))
        cand_box = [bx, by, bw, bh]
        if any(_bbox_iou(cand_box, hb) >= 0.45 for hb in hint_bboxes):
            continue
        hint_bboxes.append(cand_box)

    # 최종 힌트 bbox 정렬 (좌상단 -> 우하단)
    hint_bboxes.sort(key=lambda b: (b[0] // max(1, w // 4), b[1], b[0]))
    return non_ui_nodes, hint_bboxes


# =============================================================================
# 5. 그래프 엣지 추론 (HOSTS_TEXT, SIBLING_OF, OCCLUDES) & Kahn 위상 정렬
# =============================================================================


def _build_hosts_text_and_sync(
    nodes: list[dict[str, Any]],
    texts: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """HOSTS_TEXT 엣지를 생성하고 호스트 각도와 OCR 각도를 교차 검증해 synced_texts를 만든다.

    교차 검증 규칙:
    - |Δθ| <= 2.5° : 가중 융합 (0.60 * θ_host + 0.40 * θ_ocr, |결과| < 2.0 -> 0.0)
    - 2.5° < |Δθ| <= 8.0° : 호스트 각도로 스냅 (θ_host)
    - |Δθ| > 8.0° : OCR 각도 유지
    """
    synced_texts = [copy.deepcopy(t) for t in (texts or [])]
    edges: list[dict[str, Any]] = []

    for node in nodes:
        if node["semantic_class"] not in _UI_CLASSES:
            continue
        theta_host = float(node["angle_deg"])
        for t_idx in node.get("text_indices", []):
            if not (0 <= t_idx < len(synced_texts)):
                continue
            t_item = synced_texts[t_idx]
            theta_ocr = float(t_item.get("rotation_deg", 0.0))
            delta = abs(theta_host - theta_ocr)

            if delta <= 2.5:
                fused = round(0.60 * theta_host + 0.40 * theta_ocr, 2)
                if abs(fused) < 2.0:
                    fused = 0.0
                sync_mode = "fused"
            elif delta <= 8.0:
                fused = round(theta_host, 2)
                sync_mode = "snapped"
            else:
                fused = round(theta_ocr, 2)
                sync_mode = "kept"

            t_item["rotation_deg"] = float(fused)
            t_item["host_node_id"] = node["id"]
            edges.append(
                {
                    "type": "HOSTS_TEXT",
                    "src": node["id"],
                    "dst": str(t_item.get("id", f"txt_{t_idx:03d}")),
                    "text_index": int(t_idx),
                    "host_angle_deg": round(theta_host, 2),
                    "ocr_angle_deg": round(theta_ocr, 2),
                    "fused_angle_deg": float(fused),
                    "sync_mode": sync_mode,
                }
            )

    return edges, synced_texts


def _build_sibling_edges(
    nodes: list[dict[str, Any]],
    w: int,
    h: int,
) -> list[dict[str, Any]]:
    """유사 크기·간격의 인접 타일/화분 쌍에 병합 금지(must_not_merge=True) SIBLING_OF 엣지를 부여한다."""
    edges: list[dict[str, Any]] = []
    sibling_classes = {"tile_3d", "potted_plant", "speech_bubble"}
    max_global_gap = 0.18 * float(max(w, h))

    for i in range(len(nodes)):
        a = nodes[i]
        cls_a = a["semantic_class"]
        if cls_a not in sibling_classes:
            continue
        ax, ay, aw, ah = a["bbox"]
        area_a = float(max(1, aw * ah))

        for j in range(i + 1, len(nodes)):
            b = nodes[j]
            if b["semantic_class"] != cls_a:
                continue
            bx, by, bw, bh = b["bbox"]
            area_b = float(max(1, bw * bh))

            area_ratio = area_a / area_b
            w_ratio = float(aw) / float(max(1, bw))
            h_ratio = float(ah) / float(max(1, bh))
            if not (0.45 <= area_ratio <= 2.25 and 0.50 <= w_ratio <= 2.0 and 0.50 <= h_ratio <= 2.0):
                continue

            gap = _bbox_gap(a["bbox"], b["bbox"])
            local_lim = 0.95 * float(max(min(aw, ah), min(bw, bh)))
            if gap <= min(max_global_gap, local_lim):
                edges.append(
                    {
                        "type": "SIBLING_OF",
                        "src": a["id"],
                        "dst": b["id"],
                        "must_not_merge": True,
                        "gap_px": round(gap, 1),
                        "reason": f"adjacent_{cls_a}_pair",
                    }
                )
    return edges


def _t_junction_front_score(
    gray_f32: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    contact_band: np.ndarray,
) -> float:
    """접촉 대역(contact_band)에서 A의 경계 연속성이 B보다 강한 정도(>0이면 A 우세)를 반환한다."""
    if int(contact_band.sum()) < 8:
        return 0.0
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edge_a = (cv2.morphologyEx(mask_a, cv2.MORPH_GRADIENT, k3) > 127) & contact_band
    edge_b = (cv2.morphologyEx(mask_b, cv2.MORPH_GRADIENT, k3) > 127) & contact_band

    gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3)
    em = np.hypot(gx, gy)

    score_a = float(em[edge_a].mean()) if int(edge_a.sum()) >= 3 else 0.0
    score_b = float(em[edge_b].mean()) if int(edge_b.sum()) >= 3 else 0.0
    return score_a - score_b


def _creates_cycle(adj: dict[str, set[str]], src: str, dst: str) -> bool:
    """방향 그래프에 src -> dst 추가 시 사이클이 생기는지 검사한다."""
    if src == dst:
        return True
    visited: set[str] = set()
    stack = [dst]
    while stack:
        cur = stack.pop()
        if cur == src:
            return True
        if cur in visited:
            continue
        visited.add(cur)
        stack.extend(adj.get(cur, ()))
    return False


def _build_occludes_and_peeling_order(
    img_rgb: np.ndarray,
    nodes: list[dict[str, Any]],
    h: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """UI 부유 우선순위 + T-junction + 접지 y좌표 기반 OCCLUDES 엣지와 Kahn 위상 정렬 peeling_order를 생성한다."""
    if not nodes:
        return [], []

    gray_f32 = cv2.cvtColor(cv2.GaussianBlur(img_rgb, (3, 3), 0.7), cv2.COLOR_RGB2GRAY).astype(np.float32)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    dil_masks = [cv2.dilate(n["mask"], k5) > 127 for n in nodes]
    edges: list[dict[str, Any]] = []
    adj: dict[str, set[str]] = defaultdict(set)
    in_degree: dict[str, int] = {n["id"]: 0 for n in nodes}
    node_by_id = {n["id"]: n for n in nodes}

    for i in range(len(nodes)):
        a = nodes[i]
        ax1, ay1, ax2, ay2 = _bbox_xyxy(a["bbox"])
        prio_a = _FLOAT_PRIORITY.get(a["semantic_class"], 1)

        for j in range(i + 1, len(nodes)):
            b = nodes[j]
            bx1, by1, bx2, by2 = _bbox_xyxy(b["bbox"])
            # 빠른 bbox 교차(마진 4px) 필터
            if min(ax2 + 4, bx2 + 4) <= max(ax1 - 4, bx1 - 4) or min(ay2 + 4, by2 + 4) <= max(ay1 - 4, by1 - 4):
                continue

            contact = dil_masks[i] & dil_masks[j]
            ov_px = int(contact.sum())
            if ov_px < 15:
                continue

            prio_b = _FLOAT_PRIORITY.get(b["semantic_class"], 1)
            y_diff = ay2 - by2  # 양수면 A가 화면 아래(카메라에 더 가까움)

            # 앞/뒤 판정: (1) 부유 UI 우선순위, (2) 큰 접지 y2 차이, (3) T-junction 경계 연속성
            if prio_a != prio_b:
                # 예외: 하단 전경 소품이 타일보다 0.06H 이상 훨씬 앞(아래)에 접지한 경우
                if prio_a > prio_b and (by2 - ay2) > int(0.06 * h) and a["semantic_class"] == "tile_3d":
                    front, back, reason = b, a, "foreground_ground_y2"
                elif prio_b > prio_a and (ay2 - by2) > int(0.06 * h) and b["semantic_class"] == "tile_3d":
                    front, back, reason = a, b, "foreground_ground_y2"
                elif prio_a > prio_b:
                    front, back, reason = a, b, "ui_floating_priority"
                else:
                    front, back, reason = b, a, "ui_floating_priority"
            else:
                tj = _t_junction_front_score(gray_f32, a["mask"], b["mask"], contact)
                if abs(y_diff) >= max(10, int(0.015 * h)):
                    if y_diff > 0:
                        front, back, reason = a, b, "ground_contact_y2"
                    else:
                        front, back, reason = b, a, "ground_contact_y2"
                elif abs(tj) >= 6.0:
                    if tj > 0:
                        front, back, reason = a, b, "t_junction_continuity"
                    else:
                        front, back, reason = b, a, "t_junction_continuity"
                else:
                    if y_diff >= 0:
                        front, back, reason = a, b, "ground_contact_y2"
                    else:
                        front, back, reason = b, a, "ground_contact_y2"

            fid, bid = front["id"], back["id"]
            if bid in adj[fid] or _creates_cycle(adj, fid, bid):
                continue
            adj[fid].add(bid)
            in_degree[bid] += 1
            back["needs_amodal"] = True
            edges.append(
                {
                    "type": "OCCLUDES",
                    "src": fid,
                    "dst": bid,
                    "amodal": True,
                    "reason": reason,
                    "overlap_px": ov_px,
                }
            )

    # Kahn 위상 정렬 (앞쪽 개체를 먼저 박리: 높은 layer_level -> 높은 부유 우선순위 -> 큰 y2 -> 작은 x)
    def _peel_key(nid: str) -> tuple[int, int, int, int, str]:
        nd = node_by_id[nid]
        x, y, bw, bh = nd["bbox"]
        return (
            -int(nd["layer_level"]),
            -_FLOAT_PRIORITY.get(nd["semantic_class"], 1),
            -(y + bh),
            x,
            nid,
        )

    heap: list[tuple[tuple[int, int, int, int, str], str]] = []
    for nid, deg in in_degree.items():
        if deg == 0:
            heapq.heappush(heap, (_peel_key(nid), nid))

    peeling_order: list[str] = []
    while heap:
        _, cur = heapq.heappop(heap)
        peeling_order.append(cur)
        for nxt in adj.get(cur, ()):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                heapq.heappush(heap, (_peel_key(nxt), nxt))

    # 방어적 누락 노드 보정
    if len(peeling_order) < len(nodes):
        rem = [n["id"] for n in nodes if n["id"] not in set(peeling_order)]
        rem.sort(key=_peel_key)
        peeling_order.extend(rem)

    # z_rank 부여: 뒤쪽 개체(마지막 박리) = 0, 앞쪽 개체(최초 박리) = N - 1
    total_n = len(peeling_order)
    for rank_idx, nid in enumerate(peeling_order):
        node_by_id[nid]["z_rank"] = total_n - 1 - rank_idx

    return edges, peeling_order


# =============================================================================
# 6. JSON 직렬화 및 메인 엔트리포인트
# =============================================================================


def _to_json_safe(obj: Any) -> Any:
    """ndarray/numpy 스칼라를 JSON 직렬화 가능한 순수 파이썬 타입으로 변환한다."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items() if k != "mask"}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def build_v7_three_layer_graph(
    img_rgb: np.ndarray,
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    isnet_prob: np.ndarray | None,
    fastsam_raw: list[tuple[np.ndarray, float]],
    out_dir: Path | str | None = None,
) -> dict[str, Any]:
    """PPTX Multi Layers v7.0 — 3-Layer Semantic Object Graph(3L-SOG)를 구축한다.

    Args:
        img_rgb: (H, W, 3) uint8 RGB 슬라이드 이미지.
        texts: text_ocr.extract_text_layers 결과 텍스트 딕셔너리 리스트.
        solid_text_mask: (H, W) uint8 텍스트 잉크 마스크.
        wm_mask: (H, W) uint8 워터마크 마스크.
        isnet_prob: (H, W) float32 [0, 1] IS-Net 전경 확률맵 (선택).
        fastsam_raw: [(mask_u8, conf), ...] FastSAM 원시 세그멘테이션 결과.
        out_dir: 주어지면 `out_dir / "v7_scene_graph.json"`에 mask 제외 JSON 저장.

    Returns:
        설계서 2.1절 규격의 graph_res 딕셔너리.
    """
    img = _to_rgb_u8(img_rgb)
    h, w = img.shape[:2]
    txt_mask = _norm_mask_u8(solid_text_mask, h, w)
    wm_u8 = _norm_mask_u8(wm_mask, h, w)
    prob_f32 = _norm_prob_f32(isnet_prob, h, w)
    texts_in = list(texts or [])

    # Stage 0: 전역 조명·배경·프로파일 분석
    scene_ctx = analyze_global_scene(img, txt_mask, wm_u8, isnet_prob=prob_f32)

    # 배경 기하 구조 실측 (y_horizon, has_desk_mat, mat_poly)
    bg_boundary_info = _detect_background_geometry(img, txt_mask, wm_u8, prob_f32, scene_ctx)
    scene_profile = _normalize_scene_profile(scene_ctx.scene_profile, bg_boundary_info)

    # 기울어진 호스트 UI 노드 탐지 (glass_bar, tile_3d, speech_bubble, ribbon)
    ui_nodes = _detect_ui_host_nodes(img, texts_in, txt_mask, fastsam_raw)

    # 비-UI 물리 사물 노드 및 외곽 소품 탐색 힌트 생성
    non_ui_nodes, outer_prop_hints = _detect_non_ui_nodes_and_outer_hints(
        img,
        ui_nodes,
        txt_mask,
        wm_u8,
        prob_f32,
        fastsam_raw,
        scene_ctx,
        bg_boundary_info,
    )

    all_nodes = ui_nodes + non_ui_nodes

    # 그래프 엣지 추론 + 텍스트 각도 동기화 + Kahn 위상 정렬
    hosts_edges, synced_texts = _build_hosts_text_and_sync(all_nodes, texts_in)
    sibling_edges = _build_sibling_edges(all_nodes, w, h)
    occludes_edges, peeling_order = _build_occludes_and_peeling_order(img, all_nodes, h)

    all_edges = hosts_edges + sibling_edges + occludes_edges

    graph_json_path: str | None = None
    graph_res: dict[str, Any] = {
        "version": "7.0",
        "schema": "3L-SOG",
        "image_size": [int(w), int(h)],
        "scene_profile": scene_profile,
        "nodes": all_nodes,
        "edges": all_edges,
        "synced_texts": synced_texts,
        "outer_prop_hints": outer_prop_hints,
        "bg_boundary_info": bg_boundary_info,
        "peeling_order": peeling_order,
        "graph_json_path": graph_json_path,
    }

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        json_path = out_p / "v7_scene_graph.json"
        graph_res["graph_json_path"] = str(json_path)
        payload = _to_json_safe(graph_res)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        logger.info("v7 3L-SOG JSON 저장 완료: %s (nodes=%d, edges=%d)", json_path, len(all_nodes), len(all_edges))

    return graph_res
