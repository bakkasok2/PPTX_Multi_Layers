"""PPTX Magic Layer v4.0 Scene Graph(장면 그래프) 구축 및 Amodal 박리 계획 엔진.

슬라이드 이미지로부터 명시적 장면 그래프 G = (V, E)를 구축한다.
- 노드(V):
  - L0: background (순수 원목/리넨/크림 바닥)
  - L1: base_surface (밝은 펼친 책 book_light, 어두운 차콜 책 book_dark, 표지 책 book_cover)
  - L2: book_prop (책 위 대형 물리 소품 — 예: slide_015 좌측 대형 회중시계),
        content_card / diagram_icon (후속 박리 단계용 표준 슬롯)
  - L3: foreground_prop (우상단/좌상단 나뭇가지 botanical_branch, 좌하단 작은 회중시계 pocket_watch)
  - L4: text (편집 가능 텍스트 레이어 메타)
- 엣지(E):
  - CONTAINS(parent, child): 책(L1)이 책 위 소품(L2)을 포함
  - OCCLUDES(upper, lower, amodal_inpaint=True): 상위 개체가 하위 개체를 가림
    (예: botanical_branch --OCCLUDES--> large_pocket_watch)
  - ABOVE(upper, lower): 최종 PPTX Z-order 순서
- 위상 정렬:
  - OCCLUDES 엣지를 최우선 제약으로 Kahn 위상 정렬을 수행하여
    '상위 가림 개체 선제거 -> LaMa Amodal 복원 -> 가려졌던 하위 개체 완전 추출'
    실행 계획(peeling_order, amodal_targets)을 생성한다.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# =============================================================================
# 1. 기하 / 마스크 보조 유틸
# =============================================================================


def _bbox_xywh_to_xyxy(bbox: list[int]) -> tuple[int, int, int, int]:
    """[x, y, w, h] 좌표를 (x1, y1, x2, y2)로 변환한다."""
    x, y, w, h = bbox
    return int(x), int(y), int(x + w), int(y + h)


def _bbox_gap_distance(b1: list[int], b2: list[int]) -> float:
    """두 [x, y, w, h] 바운딩 박스 사이의 최단 유클리드 거리를 반환한다(겹치면 0.0)."""
    ax1, ay1, ax2, ay2 = _bbox_xywh_to_xyxy(b1)
    bx1, by1, bx2, by2 = _bbox_xywh_to_xyxy(b2)
    dx = max(0, max(ax1 - bx2, bx1 - ax2))
    dy = max(0, max(ay1 - by2, by1 - ay2))
    return float(np.hypot(dx, dy))


def _bbox_intersects(b1: list[int], b2: list[int]) -> bool:
    """두 [x, y, w, h] 바운딩 박스가 1px 이상 겹치는지 확인한다."""
    ax1, ay1, ax2, ay2 = _bbox_xywh_to_xyxy(b1)
    bx1, by1, bx2, by2 = _bbox_xywh_to_xyxy(b2)
    return (min(ax2, bx2) > max(ax1, bx1)) and (min(ay2, by2) > max(ay1, by1))


def _build_text_mask_from_items(
    h: int,
    w: int,
    texts: list[dict[str, Any]] | None,
    text_mask_u8: np.ndarray | None,
) -> tuple[np.ndarray, bool]:
    """입력 text_mask_u8 또는 texts 리스트로부터 (H, W) uint8 텍스트 마스크를 구성한다.

    Returns:
        (mask_u8, has_text_info): 텍스트 마스크와 텍스트 정보 제공 여부.
    """
    if text_mask_u8 is not None and text_mask_u8.shape[:2] == (h, w):
        return (text_mask_u8 > 127).astype(np.uint8) * 255, True

    mask = np.zeros((h, w), dtype=np.uint8)
    if not texts:
        return mask, False

    for item in texts:
        bbox = item.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        x, y, bw, bh = [int(round(float(v))) for v in bbox[:4]]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w, x + max(1, bw))
        y2 = min(h, y + max(1, bh))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 255
    return mask, True


def _strict_green_foliage_mask(img_rgb: np.ndarray) -> np.ndarray:
    """나무 책상/베이지 종이 오탐을 0%로 억제한 엄격 녹색 식물(잎/줄기) 마스크를 반환한다."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    r = img_rgb[:, :, 0].astype(np.int16)
    g = img_rgb[:, :, 1].astype(np.int16)
    b = img_rgb[:, :, 2].astype(np.int16)
    # 유칼립투스/녹색 식물 잎: H∈[32, 95], S>=22, V∈[30, 230], G > R, G > B + 6
    return (
        (hsv[:, :, 0] >= 32)
        & (hsv[:, :, 0] <= 95)
        & (hsv[:, :, 1] >= 22)
        & (hsv[:, :, 2] >= 30)
        & (hsv[:, :, 2] <= 230)
        & (g > r)
        & (g > b + 6)
    )


def _relaxed_green_foliage_mask(img_rgb: np.ndarray) -> np.ndarray:
    """선택된 코너 내부에서 잎/줄기 전체 ROI 바운딩 박스를 잡기 위한 완화된 녹색 식물 마스크."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    r = img_rgb[:, :, 0].astype(np.int16)
    g = img_rgb[:, :, 1].astype(np.int16)
    b = img_rgb[:, :, 2].astype(np.int16)
    return (
        (hsv[:, :, 0] >= 25)
        & (hsv[:, :, 0] <= 95)
        & (hsv[:, :, 1] >= 18)
        & (hsv[:, :, 2] >= 28)
        & (hsv[:, :, 2] <= 235)
        & (g >= r - 4)
        & (g > b + 4)
    )


# =============================================================================
# 2. L1 책(Base Surface) 통일 정밀 탐지 (밝은 책 / 어두운 차콜 책 / 표지 책 / 3D 씬)
# =============================================================================


def _detect_book_surface(
    img_rgb: np.ndarray,
    text_mask_u8: np.ndarray,
) -> dict[str, Any]:
    """좌/우 외곽 배경 대비 색차(ΔE) + 4변 최외곽 직선 에지 프로파일로 책을 1px 정밀 탐지한다.

    - slide_003/004/007 처럼 내부 그래프/박스가 많은 슬라이드에서도
      바깥쪽(outermost)에서 안쪽으로 첫 연속 경계를 탐색하므로 내부 축소 버그가 원천 차단된다.
    - slide_013 어두운 차콜 책(L < 75)도 배경 대비 ΔE + 4변 직선 에지로 동일하게 탐지한다.
    - slide_001 표지 책(left_x == 0)은 좌측 외곽 종이색 일치 + 상단 수평선 연속성으로 분기한다.
    - survival_v2_r5 3D 디오라마는 4변 직선 에지 강도 미달로 scene_3d로 정확히 분기한다.
    """
    h, w = img_rgb.shape[:2]

    # 0) 중앙 저채도(무채색 종이) 비율 검사: 밝은 책/어두운 차콜 책/표지 책 모두 S<55 비율 >= 0.40,
    #    반면 3D 디오라마(survival_v2_r5)는 유채색 매트/소품으로 S<55 비율 < 0.15
    hsv_raw = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    low_sat_ratio = float(
        (hsv_raw[int(h * 0.20) : int(h * 0.80), int(w * 0.20) : int(w * 0.80), 1] < 55).mean()
    )
    if low_sat_ratio < 0.38:
        return {
            "scene_type": "scene_3d",
            "book_bbox": None,
            "is_dark_book": False,
            "paper_lab": None,
        }

    # 나무결/리넨 고주파 텍스처 억제를 위한 가벼운 가우시안 블러
    blur = cv2.GaussianBlur(img_rgb, (5, 5), 1.2)
    lab = cv2.cvtColor(blur, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(blur, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 8px 간격 양측 색차(ΔE_step): 나무결 노이즈는 0에 가깝고, 책 외곽 경계만 뚜렷한 피크 형성
    step = 8
    de_v = np.zeros((h, w), dtype=np.float32)
    de_v[step : h - step, :] = np.linalg.norm(lab[step * 2 :, :] - lab[: h - step * 2, :], axis=2)
    de_h = np.zeros((h, w), dtype=np.float32)
    de_h[:, step : w - step] = np.linalg.norm(lab[:, step * 2 :] - lab[:, : w - step * 2], axis=2)

    # 1px 정밀 스냅용 방향성 Sobel (텍스트 영역은 소폭 억제하되 외곽 경계는 보존)
    sy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    sx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    if text_mask_u8 is not None and int((text_mask_u8 > 127).sum()) > 0:
        txt_dil = cv2.dilate(text_mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 127
        # 책 외곽(상/하/좌/우 바깥쪽 15%)은 텍스트 억제 대상에서 제외
        inner_guard = np.zeros((h, w), dtype=bool)
        inner_guard[int(h * 0.14) : int(h * 0.86), int(w * 0.16) : int(w * 0.84)] = True
        excl = txt_dil & inner_guard
        sy[excl] = 0.0
        sx[excl] = 0.0

    # --- 1) 상단 수평 경계 (y ∈ [18, 0.14H], 중앙 x ∈ [0.22W, 0.70W]) ---
    xm1, xm2 = int(w * 0.22), int(w * 0.70)
    ty_s, ty_e = 18, int(h * 0.14)
    top_prof = np.median(de_v[ty_s:ty_e, xm1:xm2], axis=1)
    top_cov = np.mean((de_v[ty_s:ty_e, xm1:xm2] > 14.0).astype(np.float32), axis=1)
    top_sy_all = np.mean(sy[ty_s:ty_e, xm1:xm2], axis=1)
    # 크림 배경 위 표지 책(slide_001)은 ΔE가 8~14로 부드럽지만 수평 직선 에지(sy)가 뚜렷함
    t_idx = int(np.argmax(top_prof * (0.25 + top_cov) + top_sy_all * 0.5))
    top_y_coarse = ty_s + t_idx
    top_sy_med = float(
        np.median(np.max(sy[max(0, top_y_coarse - 6) : min(h, top_y_coarse + 7), xm1:xm2], axis=0))
    )
    top_ok = (
        ((float(top_prof[t_idx]) > 14.0) and (float(top_cov[t_idx]) > 0.50) and (top_sy_med >= 40.0))
        or ((float(top_prof[t_idx]) > 7.0) and (top_sy_med >= 48.0))
    )

    if top_ok:
        a, b = max(12, top_y_coarse - 9), min(ty_e + 8, top_y_coarse + 8)
        top_sy_row = np.mean(sy[a:b, xm1:xm2], axis=1)
        peak_val = float(top_sy_row.max())
        outer_t = np.where(top_sy_row >= peak_val * 0.60)[0]
        top_y = a + int(outer_t[0]) if len(outer_t) > 0 else (a + int(np.argmax(top_sy_row)))
        top_y = max(10, top_y - 2)
    else:
        top_y = 0

    # --- 2) 하단 수평 경계 (y ∈ [0.85H, H-10], 최외곽 연속 세그먼트의 최강 피크) ---
    by_s, by_e = int(h * 0.85), h - 10
    bot_prof = np.median(de_v[by_s:by_e, xm1:xm2], axis=1)
    bot_cov = np.mean((de_v[by_s:by_e, xm1:xm2] > 14.0).astype(np.float32), axis=1)
    bot_sy_all = np.mean(sy[by_s:by_e, xm1:xm2], axis=1)
    b_cands = np.where((bot_prof > 14.0) & (bot_cov > 0.50))[0]
    bot_ok = False
    bot_y = h - 1
    if len(b_cands) > 0:
        # 연속 세그먼트로 분리 후 최외곽(아래쪽) 세그먼트부터 직선 강도 검증
        splits_b = np.where(np.diff(b_cands) > 10)[0] + 1
        b_segments = np.split(b_cands, splits_b)
        b_score = bot_prof * bot_cov + bot_sy_all * 0.8
        for seg in reversed(b_segments):
            best_b = int(seg[int(np.argmax(b_score[seg]))])
            bot_y_coarse = by_s + best_b
            bot_sy_med = float(
                np.median(np.max(sy[max(0, bot_y_coarse - 6) : min(h, bot_y_coarse + 7), xm1:xm2], axis=0))
            )
            if bot_sy_med >= 38.0:
                bot_ok = True
                a, b = max(by_s, bot_y_coarse - 8), min(h - 6, bot_y_coarse + 9)
                bot_sy_row = np.mean(sy[a:b, xm1:xm2], axis=1)
                bot_y = a + int(np.argmax(bot_sy_row))
                bot_y = min(h - 4, bot_y + 4)
                break

    # --- 3) 우측 수직 경계 (x ∈ [0.78W, W-25], 최외곽 연속 세그먼트의 최강 피크) ---
    ym1_r = max(top_y + 40, int(h * 0.35))  # 우상단 나뭇가지 간섭 배제
    ym2_r = min(bot_y - 40, int(h * 0.88))
    rx_s, rx_e = int(w * 0.78), w - 25
    r_prof = np.median(de_h[ym1_r:ym2_r, rx_s:rx_e], axis=0)
    r_cov = np.mean((de_h[ym1_r:ym2_r, rx_s:rx_e] > 12.0).astype(np.float32), axis=0)
    r_sx_all = np.mean(sx[ym1_r:ym2_r, rx_s:rx_e], axis=0)
    r_cands = np.where((r_prof > 12.0) & (r_cov > 0.55))[0]
    right_ok = False
    right_x = w - 1
    if len(r_cands) > 0:
        splits_r = np.where(np.diff(r_cands) > 10)[0] + 1
        r_segments = np.split(r_cands, splits_r)
        r_score = r_prof * r_cov + r_sx_all * 0.8
        for seg in reversed(r_segments):
            best_r = int(seg[int(np.argmax(r_score[seg]))])
            rx_coarse = rx_s + best_r
            r_sx_med = float(
                np.median(np.max(sx[ym1_r:ym2_r, max(0, rx_coarse - 6) : min(w, rx_coarse + 7)], axis=1))
            )
            if r_sx_med >= 50.0:
                a, b = max(rx_s, rx_coarse - 8), min(w - 6, rx_coarse + 10)
                r_sx_col = np.mean(sx[ym1_r:ym2_r, a:b], axis=0)
                right_x = a + int(np.argmax(r_sx_col))
                right_x = min(w - 2, right_x + 4)
                right_ok = True
                break

    # 상단/하단/우측 중 하나라도 직선 책 경계가 없으면 3D 씬으로 분기
    if not (top_ok and bot_ok and right_ok):
        return {
            "scene_type": "scene_3d",
            "book_bbox": None,
            "is_dark_book": False,
            "paper_lab": None,
        }

    # --- 4) 좌측 수직 경계 (x ∈ [25, 0.22W], 가장 바깥쪽 작은 x 우선 + 직선 강도 검증) ---
    ym1_l = max(top_y + 40, int(h * 0.15))
    ym2_l = min(bot_y - 120, int(h * 0.72))  # 좌하단 시계 간섭 배제
    lx_s, lx_e = 25, int(w * 0.22)
    l_prof = np.median(de_h[ym1_l:ym2_l, lx_s:lx_e], axis=0)
    l_cov = np.mean((de_h[ym1_l:ym2_l, lx_s:lx_e] > 10.0).astype(np.float32), axis=0)
    l_cands = np.where((l_prof > 10.0) & (l_cov > 0.55))[0]

    # 좌측 외곽 vs 중앙 Lab 색차 계산 (표지 책 판별용)
    bg_l_lab = np.median(lab[int(h * 0.15) : int(h * 0.65), : int(w * 0.085)].reshape(-1, 3), axis=0)
    center_lab = np.median(lab[int(h * 0.25) : int(h * 0.75), int(w * 0.25) : int(w * 0.75)].reshape(-1, 3), axis=0)
    de_center_left = float(np.linalg.norm(center_lab - bg_l_lab))

    left_x = 0
    for idx_l in range(len(l_cands)):
        cx = lx_s + int(l_cands[idx_l])
        l_sx_med = float(
            np.median(np.max(sx[ym1_l:ym2_l, max(0, cx - 5) : min(w, cx + 6)], axis=1))
        )
        # 나무결/그림자 약한 에지(예: slide_010 x=51, sx=28) 차단!
        if l_sx_med >= 55.0:
            win_e = min(len(l_prof), int(l_cands[idx_l]) + 18)
            lx_coarse = lx_s + int(l_cands[idx_l]) + int(np.argmax((l_prof * l_cov)[int(l_cands[idx_l]) : win_e]))
            a, b = max(10, lx_coarse - 12), min(int(w * 0.24), lx_coarse + 8)
            l_sx_col = np.mean(sx[ym1_l:ym2_l, a:b], axis=0)
            peak_val = float(l_sx_col.max())
            outer_l = np.where(l_sx_col >= peak_val * 0.50)[0]
            cand_lx = a + int(outer_l[0]) if len(outer_l) > 0 else (a + int(np.argmax(l_sx_col)))
            cand_lx = max(0, cand_lx - 4)

            # 표지 책(slide_001) 판별: 좌측 외곽이 책 본체와 같은 종이색(dE < 8.5) AND 상단 수평선이 좌측 끝까지 연장
            tb1, tb2 = max(0, top_y - 6), min(h, top_y + 10)
            lt_sy_med = (
                float(np.median(np.max(sy[tb1:tb2, 15 : max(17, cand_lx - 15)], axis=0)))
                if cand_lx > 50
                else 0.0
            )
            if de_center_left < 8.5 and lt_sy_med >= 30.0:
                left_x = 0
            else:
                left_x = cand_lx
            break

    bw = int(right_x - left_x + 1)
    bh = int(bot_y - top_y + 1)
    area_ratio = (bw * bh) / float(h * w)
    if area_ratio < 0.35 or area_ratio > 0.96:
        return {
            "scene_type": "scene_3d",
            "book_bbox": None,
            "is_dark_book": False,
            "paper_lab": None,
        }

    # 책 내부 대표 종이색(Lab) 재계산 (텍스트 제외)
    in_y1, in_y2 = min(h - 1, top_y + 25), max(top_y + 26, bot_y - 25)
    in_x1, in_x2 = min(w - 1, left_x + 25), max(left_x + 26, right_x - 25)
    in_non_txt = text_mask_u8[in_y1:in_y2, in_x1:in_x2] < 127
    if int(in_non_txt.sum()) > 500:
        paper_lab = np.median(lab[in_y1:in_y2, in_x1:in_x2][in_non_txt], axis=0)
    else:
        paper_lab = center_lab

    # 책 내부 종이 균일도 & 3D 스튜디오 보케/스탠드 램프 가드:
    # 실제 펼친 책/표지 책(book_light/book_dark/book_cover)은 내부 채도 중앙값이 낮고(<=36),
    # 고채도(S>55) 픽셀 비율이 낮으며(<=0.24), 종이색 균일도(paper_lab 대비 ΔE<18)가 높다(>=0.46).
    # 반면 3D 디오라마/폴라로이드 슬라이드(예: slide_011, slide_015)는 내부 고채도 미니어처 비율이
    # 높고 종이 균일도가 현저히 낮으며, 우상단 스탠드 조명 광원 하이라이트(V>=245)를 가진다.
    in_hsv = hsv_raw[in_y1:in_y2, in_x1:in_x2]
    in_lab = lab[in_y1:in_y2, in_x1:in_x2]
    de_paper = np.linalg.norm(in_lab - paper_lab[None, None, :], axis=2)
    if int(in_non_txt.sum()) > 500:
        in_s_vals = in_hsv[:, :, 1][in_non_txt]
        in_med_s = float(np.median(in_s_vals))
        in_high_sat_ratio = float((in_s_vals > 55).mean())
        paper_uniformity = float((de_paper[in_non_txt] < 18.0).mean())
    else:
        in_med_s = float(np.median(in_hsv[:, :, 1]))
        in_high_sat_ratio = float((in_hsv[:, :, 1] > 55).mean())
        paper_uniformity = float((de_paper < 18.0).mean())

    tr_lamp_px = int((hsv_raw[0 : int(h * 0.35), int(w * 0.72) : w, 2] >= 245).sum())
    has_studio_lamp = tr_lamp_px >= max(1800, int(h * w * 0.0018))

    if (
        in_high_sat_ratio > 0.40
        or in_med_s > 48.0
        or paper_uniformity < 0.28
        or (has_studio_lamp and (paper_uniformity < 0.42 or in_high_sat_ratio > 0.30))
    ):
        return {
            "scene_type": "scene_3d",
            "book_bbox": None,
            "is_dark_book": False,
            "paper_lab": None,
        }

    is_dark = bool(float(paper_lab[0]) < 85.0)
    if left_x == 0:
        scene_type = "book_cover"
    elif is_dark:
        scene_type = "book_dark"
    else:
        scene_type = "book_light"

    return {
        "scene_type": scene_type,
        "book_bbox": [int(left_x), int(top_y), int(bw), int(bh)],
        "is_dark_book": is_dark,
        "paper_lab": [round(float(v), 2) for v in paper_lab.tolist()],
    }


# =============================================================================
# 3. L3 전경 소품 탐지 (나뭇가지 코너 자동 판별 + 좌하단 작은 회중시계)
# =============================================================================


def _detect_botanical_branch(
    img_rgb: np.ndarray,
    book_bbox: list[int] | None,
) -> dict[str, Any] | None:
    """상단 좌/우 영역의 엄격 녹색 식물 밀도를 비교해 실제 나뭇가지 위치와 bbox를 판별한다.

    - slide_001~014: corner="top_right"
    - slide_015: corner="top_left" (우상단에 책 테두리 오탐 0건!)
    - 녹색 식물이 없는 슬라이드: None
    """
    h, w = img_rgb.shape[:2]
    strict_g = _strict_green_foliage_mask(img_rgb)

    # 상단 0~30% 구간에서 좌상단(x: 0.15~0.58W) vs 우상단(x: 0.58~1.0W) 엄격 녹색 픽셀 밀도 비교
    y_top_end = int(h * 0.30)
    x_tl1, x_tl2 = int(w * 0.15), int(w * 0.58)
    x_tr1, x_tr2 = int(w * 0.58), w

    tl_px = int(strict_g[0:y_top_end, x_tl1:x_tl2].sum())
    tr_px = int(strict_g[0:y_top_end, x_tr1:x_tr2].sum())

    min_pixels = max(3500, int(h * w * 0.0033))
    if max(tl_px, tr_px) < min_pixels:
        return None

    if tl_px > tr_px * 1.25:
        corner = "top_left"
        rx1, ry1, rx2, ry2 = int(w * 0.15), 0, int(w * 0.60), int(h * 0.44)
    else:
        corner = "top_right"
        rx1, ry1, rx2, ry2 = int(w * 0.58), 0, w, int(h * 0.68)

    # 선택된 코너 ROI 내에서 엄격 녹색 잎 연결 성분을 시드로 완화된 녹색/줄기 영역 통합
    roi_strict = strict_g[ry1:ry2, rx1:rx2].astype(np.uint8) * 255
    roi_strict = cv2.morphologyEx(
        roi_strict, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    roi_strict = cv2.morphologyEx(
        roi_strict, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )

    num, labels, stats, _ = cv2.connectedComponentsWithStats(roi_strict, connectivity=8)
    cand_mask = np.zeros_like(roi_strict)
    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        cy = int(stats[cid, cv2.CC_STAT_TOP])
        if area >= 250 and cy < int((ry2 - ry1) * 0.85):
            cand_mask[labels == cid] = 255

    # 상단/외곽 프레임과 연결된 메인 나뭇가지 클러스터만 채택 (책 내부 동떨어진 초록 아이콘 배제!)
    bridged = cv2.dilate(cand_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65)))
    b_num, b_labels, b_stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    valid_mask = np.zeros_like(cand_mask)
    rh, rw = cand_mask.shape[:2]
    for bcid in range(1, b_num):
        top_y_c = int(b_stats[bcid, cv2.CC_STAT_TOP])
        right_x_c = int(b_stats[bcid, cv2.CC_STAT_LEFT] + b_stats[bcid, cv2.CC_STAT_WIDTH])
        touches_border = (top_y_c <= 45) or (corner == "top_right" and right_x_c >= rw - 45)
        if touches_border:
            valid_mask[(b_labels == bcid) & (cand_mask > 0)] = 255

    if int((valid_mask > 0).sum()) < min_pixels // 2:
        return None

    # 바운딩 박스 계산 + 줄기/잎 여백 패딩
    ys, xs = np.where(valid_mask > 0)
    pad_x, pad_y = 22, 20
    bx1 = max(rx1, rx1 + int(xs.min()) - pad_x)
    by1 = max(0, ry1 + int(ys.min()) - pad_y)
    bx2 = min(w, rx1 + int(xs.max()) + 1 + pad_x)
    by2 = min(h, ry1 + int(ys.max()) + 1 + pad_y)

    # 상단 프레임 밖에서 내려오는 나뭇가지이므로 상단 25px 이내면 y=0에 스냅
    if by1 <= 28:
        by1 = 0
    if corner == "top_right" and bx2 >= w - 28:
        bx2 = w

    return {
        "id": "n_branch",
        "kind": "foreground_prop",
        "subtype": "botanical_branch",
        "level": 3,
        "corner": corner,
        "bbox": [int(bx1), int(by1), int(bx2 - bx1), int(by2 - by1)],
        "green_pixels": int(tl_px if corner == "top_left" else tr_px),
    }


def _detect_corner_watch(
    img_rgb: np.ndarray,
    scene_type: str,
    book_bbox: list[int] | None,
) -> dict[str, Any] | None:
    """좌하단 작은 회중시계(pocket_watch) 노드를 탐지한다."""
    if scene_type == "scene_3d" or book_bbox is None:
        return None

    h, w = img_rgb.shape[:2]
    bx, by, bw, bh = book_bbox
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    if scene_type == "book_cover":
        # 표지 책(slide_001)은 좌하단 종이 위에 시계가 놓여 있음
        rx1, ry1, rx2, ry2 = int(w * 0.04), int(h * 0.54), int(w * 0.28), int(h * 0.94)
        ref_lab = np.median(lab[int(h * 0.25) : int(h * 0.50), int(w * 0.05) : int(w * 0.25)].reshape(-1, 3), axis=0)
    else:
        # 펼친 책(slide_002~015): 좌하단 원목/리넨 외곽 (x < book_left + 75, y > 0.62H)
        rx1, ry1, rx2, ry2 = 0, int(h * 0.62), min(int(w * 0.25), max(160, bx + 75)), h
        ref_lab = np.median(lab[int(h * 0.18) : int(h * 0.55), : max(30, min(115, bx - 15))].reshape(-1, 3), axis=0)

    roi_lab = lab[ry1:ry2, rx1:rx2]
    roi_gray = gray[ry1:ry2, rx1:rx2]
    de = np.linalg.norm(roi_lab - ref_lab[None, None, :], axis=2)
    edges = cv2.Canny(roi_gray, 55, 160)

    # 배경과 뚜렷한 색차(>20) 또는 강한 금속성 에지 덩어리
    fg = ((de > 20.0) | (edges > 0)).astype(np.uint8) * 255
    # 책 내부 영역(book_cover 제외)이 단순 종이색으로 딸려오는 것 방지
    if scene_type != "book_cover" and bx > 20:
        # 책 안쪽(bx + 10 이후)에서는 에지 밀도가 있는 체인/시계만 허용
        book_in_x = max(0, (bx + 10) - rx1)
        if book_in_x < fg.shape[1]:
            edge_dil = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            fg[:, book_in_x:] = cv2.bitwise_and(fg[:, book_in_x:], edge_dil[:, book_in_x:])

    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    num, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num <= 1:
        return None

    best_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[best_idx, cv2.CC_STAT_AREA])
    if area < 3500:
        return None

    comp = labels == best_idx
    edge_density = float((edges[comp] > 0).mean())
    if edge_density < 0.08:
        return None

    cx = rx1 + int(stats[best_idx, cv2.CC_STAT_LEFT])
    cy = ry1 + int(stats[best_idx, cv2.CC_STAT_TOP])
    cw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
    ch = int(stats[best_idx, cv2.CC_STAT_HEIGHT])

    pad = 10
    x1 = max(0, cx - pad)
    y1 = max(0, cy - pad)
    x2 = min(w, cx + cw + pad)
    y2 = min(h, cy + ch + pad)

    return {
        "id": "n_watch_corner",
        "kind": "foreground_prop",
        "subtype": "pocket_watch",
        "level": 3,
        "bbox": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
    }


# =============================================================================
# 4. L2 책 위 대형 소품(book_prop) 탐지 (예: slide_015 좌측 대형 회중시계)
# =============================================================================


def _detect_book_props(
    img_rgb: np.ndarray,
    scene_type: str,
    book_bbox: list[int] | None,
    paper_lab: list[float] | None,
    text_mask_u8: np.ndarray,
    has_text_info: bool,
) -> list[dict[str, Any]]:
    """펼친 책 좌/우 페이지 중 텍스트가 거의 없고 고대비 복합/금속성 대형 덩어리가 있으면 book_prop 노드로 탐지한다."""
    if scene_type not in ("book_light", "book_dark") or book_bbox is None or paper_lab is None:
        return []

    h, w = img_rgb.shape[:2]
    img_area = float(h * w)
    bx, by, bw, bh = book_bbox

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    p_lab = np.array(paper_lab, dtype=np.float32)
    de = np.linalg.norm(lab - p_lab[None, None, :], axis=2)

    # 나뭇가지 녹색 픽셀 제외 (나뭇가지가 책 위를 덮은 영역을 book_prop으로 오탐 방지)
    green_mask = _relaxed_green_foliage_mask(img_rgb)
    edges = cv2.Canny(gray, 50, 150)

    mid_x = bx + bw // 2
    pages = [
        ("left", bx + 16, mid_x - 10),
        ("right", mid_x + 10, bx + bw - 16),
    ]

    props: list[dict[str, Any]] = []
    for side, x1, x2 in pages:
        y1, y2 = by + 22, by + bh - 16
        if x2 <= x1 + 40 or y2 <= y1 + 40:
            continue

        # 1) 페이지 텍스트 면적 비율 체크 (< 3.5%)
        if has_text_info:
            txt_ratio = float((text_mask_u8[y1:y2, x1:x2] > 127).mean())
            if txt_ratio >= 0.035:
                continue

        # 2) 종이색 대비 고대비(ΔE > 22) 비텍스트·비녹색 전경 덩어리 추출
        fg = (de[y1:y2, x1:x2] > 22.0) & (~green_mask[y1:y2, x1:x2]) & (text_mask_u8[y1:y2, x1:x2] < 127)
        fg_u8 = fg.astype(np.uint8) * 255
        fg_u8 = cv2.morphologyEx(
            fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        )
        fg_u8 = cv2.morphologyEx(
            fg_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )

        num, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
        if num <= 1:
            continue

        best_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        comp_area = float(stats[best_idx, cv2.CC_STAT_AREA])
        area_ratio = comp_area / img_area

        # 면적 기준: 전체 슬라이드 면적의 8% ~ 35% (텍스트 정보 미제공 시 11% 이상으로 보수적)
        min_area_r = 0.08 if has_text_info else 0.11
        if area_ratio < min_area_r or area_ratio > 0.35:
            continue

        comp_mask = labels == best_idx
        edge_density = float((edges[y1:y2, x1:x2][comp_mask] > 0).mean())
        gray_std = float(np.std(gray[y1:y2, x1:x2][comp_mask]))

        # 단순 단색 카드/도형 배제: 고주파 디테일(edg >= 0.14) + 복합 명도 대비(std >= 48)
        if edge_density < 0.14 or gray_std < 48.0:
            continue

        cx = x1 + int(stats[best_idx, cv2.CC_STAT_LEFT])
        cy = y1 + int(stats[best_idx, cv2.CC_STAT_TOP])
        cw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[best_idx, cv2.CC_STAT_HEIGHT])

        # 원형/금속성 회중시계 여부 판별 (종횡비 0.45~1.25 + 높은 내부 에지 밀도)
        aspect = cw / max(1.0, float(ch))
        is_watch_like = (0.45 <= aspect <= 1.25) and (edge_density >= 0.16)
        subtype = "large_pocket_watch" if is_watch_like else "physical_prop"
        node_id = "n_watch_large" if is_watch_like and len(props) == 0 else f"n_book_prop_{side}"

        pad = 12
        px1 = max(bx, cx - pad)
        py1 = max(by, cy - pad)
        px2 = min(bx + bw, cx + cw + pad)
        py2 = min(by + bh, cy + ch + pad)

        props.append(
            {
                "id": node_id,
                "kind": "book_prop",
                "subtype": subtype,
                "level": 2,
                "side": side,
                "bbox": [int(px1), int(py1), int(px2 - px1), int(py2 - py1)],
                "area_ratio": round(area_ratio, 4),
                "edge_density": round(edge_density, 4),
                "gray_std": round(gray_std, 2),
            }
        )

    return props


# =============================================================================
# 5. 관계 엣지(CONTAINS, OCCLUDES, ABOVE) 구축 & 위상 정렬(peeling_order)
# =============================================================================


def compute_peeling_order(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    include_l2_slots: bool = True,
) -> list[str]:
    """OCCLUDES 엣지를 최우선 선행 제약으로 하는 Kahn 위상 정렬 박리 순서를 계산한다.

    - OCCLUDES(A -> B): 반드시 A를 B보다 먼저 박리(A -> LaMa Amodal 복원 -> B).
    - 동순위 노드 간에는 level 내림차순(L3 -> L2 -> L1 -> L0)으로 결정론적 정렬.
    """
    node_map: dict[str, dict[str, Any]] = {n["id"]: n for n in nodes}

    # 책 모드에서 후속 L2 카드/도식 박리 슬롯을 포함해 전체 파이프라인 실행 계획 완성
    all_ids = [n["id"] for n in nodes if n.get("level", 0) <= 3]
    level_of: dict[str, int] = {n["id"]: int(n.get("level", 0)) for n in nodes}

    if include_l2_slots and "n_book" in node_map:
        for slot_id in ("n_cards", "n_diagrams"):
            if slot_id not in all_ids:
                all_ids.append(slot_id)
                level_of[slot_id] = 2

    # 유향 그래프(선행 -> 후행) 구축
    adj: dict[str, set[str]] = defaultdict(set)
    indeg: dict[str, int] = {nid: 0 for nid in all_ids}

    def _add_dep(src: str, dst: str) -> None:
        if src in indeg and dst in indeg and src != dst and dst not in adj[src]:
            adj[src].add(dst)
            indeg[dst] += 1

    # 1) OCCLUDES 엣지: occluder가 항상 target보다 먼저 박리되어야 함
    for e in edges:
        if e.get("type") == "OCCLUDES":
            _add_dep(str(e["src"]), str(e["dst"]))

    # 2) 레벨 계층 제약: L3 -> L2 -> L1 -> L0
    for u in all_ids:
        for v in all_ids:
            if level_of[u] > level_of[v]:
                _add_dep(u, v)

    # 동순위 결정론적 우선순위 (n_branch 최우선 -> n_watch_corner -> n_watch_large -> n_cards -> n_diagrams -> n_book -> n_bg)
    tie_priority = {
        "n_branch": 0,
        "n_watch_corner": 1,
        "n_watch_large": 2,
        "n_cards": 3,
        "n_diagrams": 4,
        "n_book": 5,
        "n_bg": 6,
    }

    ready = [nid for nid, deg in indeg.items() if deg == 0]
    order: list[str] = []

    while ready:
        ready.sort(key=lambda nid: (-level_of.get(nid, 0), tie_priority.get(nid, 50), nid))
        cur = ready.pop(0)
        order.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)

    # 사이클 안전 폴백 (발생 불가하지만 방어적 처리)
    if len(order) < len(all_ids):
        remaining = [nid for nid in all_ids if nid not in order]
        remaining.sort(key=lambda nid: (-level_of.get(nid, 0), tie_priority.get(nid, 50), nid))
        order.extend(remaining)

    return order


def _build_edges_and_plan(
    nodes: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    """노드 간 CONTAINS / OCCLUDES / ABOVE 엣지 및 Amodal 실행 계획을 생성한다."""
    edges: list[dict[str, Any]] = []
    amodal_targets: list[dict[str, Any]] = []

    by_id = {n["id"]: n for n in nodes}
    n_book = by_id.get("n_book")
    n_branch = by_id.get("n_branch")
    n_watch_corner = by_id.get("n_watch_corner")
    book_props = [n for n in nodes if n.get("kind") == "book_prop"]

    # 1) CONTAINS: 책(n_book) -> 책 위 소품(book_prop)
    if n_book is not None:
        for prop in book_props:
            edges.append({"type": "CONTAINS", "src": n_book["id"], "dst": prop["id"]})

    # 2) OCCLUDES: 나뭇가지(n_branch) -> 책 위 대형 소품(book_prop) (겹치거나 25px 이내 근접 시!)
    if n_branch is not None:
        for prop in book_props:
            gap = _bbox_gap_distance(n_branch["bbox"], prop["bbox"])
            if gap <= 25.0:
                edges.append(
                    {
                        "type": "OCCLUDES",
                        "src": n_branch["id"],
                        "dst": prop["id"],
                        "amodal_inpaint": True,
                        "gap_px": round(gap, 1),
                    }
                )
                amodal_targets.append(
                    {
                        "occluder": n_branch["id"],
                        "target": prop["id"],
                        "target_subtype": prop.get("subtype", ""),
                        "gap_px": round(gap, 1),
                    }
                )

        # 나뭇가지 -> 책(n_book) 겹침
        if n_book is not None and _bbox_intersects(n_branch["bbox"], n_book["bbox"]):
            edges.append(
                {
                    "type": "OCCLUDES",
                    "src": n_branch["id"],
                    "dst": n_book["id"],
                    "amodal_inpaint": True,
                }
            )

    # 3) OCCLUDES: 좌하단 작은 회중시계 -> 책(n_book) 겹침
    if n_watch_corner is not None and n_book is not None:
        if _bbox_intersects(n_watch_corner["bbox"], n_book["bbox"]):
            edges.append(
                {
                    "type": "OCCLUDES",
                    "src": n_watch_corner["id"],
                    "dst": n_book["id"],
                    "amodal_inpaint": True,
                }
            )

    # 4) ABOVE (Z-order): 상위 레벨 -> 인접 하위 레벨
    level_nodes: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for n in nodes:
        level_nodes[int(n.get("level", 0))].append(n)
    sorted_levels = sorted(level_nodes.keys(), reverse=True)
    for i in range(len(sorted_levels) - 1):
        hi_lvl, lo_lvl = sorted_levels[i], sorted_levels[i + 1]
        for u in level_nodes[hi_lvl]:
            for v in level_nodes[lo_lvl]:
                edges.append({"type": "ABOVE", "src": u["id"], "dst": v["id"]})

    peeling_order = compute_peeling_order(nodes, edges, include_l2_slots=(n_book is not None))
    return edges, peeling_order, amodal_targets


# =============================================================================
# 5-B. v5.0 3D 씬(scene_3d) Text-Anchored Semantic Scene Graph 엔진
# =============================================================================


def _lazy_geom_helpers():
    """`ui_card_extractor`의 기하 분류 및 로컬 마스크 헬퍼를 지연 임포트한다."""
    try:
        from src.ui_card_extractor import (
            _extract_local_object_mask,
            classify_object_geometry,
        )
    except ImportError:
        from ui_card_extractor import (
            _extract_local_object_mask,
            classify_object_geometry,
        )
    return classify_object_geometry, _extract_local_object_mask


def _compute_rim_and_edge_maps(
    img_rgb: np.ndarray,
    text_mask_u8: np.ndarray,
) -> dict[str, np.ndarray]:
    """scene_3d UI 도형 경계 스냅용 방향성 Sobel, Lab 색차, 밝은 림(R_rim) 맵을 계산한다."""
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(img_rgb, (3, 3), 0.8)
    lab = cv2.cvtColor(blur, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sx = np.abs(gx)
    sy = np.abs(gy)

    # 밝은 반투명 림 응답 R_rim: 국소 평균보다 밝은 얇은 테두리 + 높은 휘도
    l_ch = lab[:, :, 0]
    l_blur = cv2.GaussianBlur(l_ch, (15, 15), 4.0)
    rim_pos = np.clip(l_ch - l_blur, 0.0, 60.0)
    rim_bright = np.clip((l_ch - 140.0) / 80.0, 0.0, 1.0)
    r_rim = rim_pos * (0.4 + 0.6 * rim_bright)

    # 6px 양측 Lab 색차 스텝
    step = 6
    de_v = np.zeros((h, w), dtype=np.float32)
    de_v[step : h - step, :] = np.linalg.norm(
        lab[step * 2 :, :] - lab[: h - step * 2, :], axis=2
    )
    de_h = np.zeros((h, w), dtype=np.float32)
    de_h[:, step : w - step] = np.linalg.norm(
        lab[:, step * 2 :] - lab[:, : w - step * 2], axis=2
    )

    # 텍스트 내부 에지 억제 버전 (호스트 경계 탐색 시 텍스트 글자 획 간섭 방지)
    sx_clean = sx.copy()
    sy_clean = sy.copy()
    if text_mask_u8 is not None and int((text_mask_u8 > 127).sum()) > 0:
        t_dil = cv2.dilate(
            text_mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        ) > 127
        sx_clean[t_dil] = 0.0
        sy_clean[t_dil] = 0.0

    return {
        "gray": gray,
        "lab": lab,
        "hsv": hsv,
        "gx": gx,
        "gy": gy,
        "sx": sx,
        "sy": sy,
        "sx_clean": sx_clean,
        "sy_clean": sy_clean,
        "r_rim": r_rim,
        "de_v": de_v,
        "de_h": de_h,
    }


def _cluster_texts_for_scene_3d(
    h: int,
    w: int,
    texts: list[dict[str, Any]] | None,
    sy_clean: np.ndarray,
) -> list[dict[str, Any]]:
    """입력 텍스트 라인들을 공간 근접성 + 수평 경계선(강한 Sobel Y 차단) 기준으로 클러스터링한다."""
    if not texts:
        return []

    items: list[dict[str, Any]] = []
    for idx, t in enumerate(texts):
        bbox = t.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        x, y, bw, bh = [int(round(float(v))) for v in bbox[:4]]
        if bw <= 2 or bh <= 2:
            continue
        # 우하단 워터마크 영역 제외
        if x > int(w * 0.86) and y > int(h * 0.91):
            continue
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + bw), min(h, y + bh)
        if x2 <= x1 or y2 <= y1:
            continue
        items.append(
            {
                "idx": idx,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "bw": x2 - x1,
                "bh": y2 - y1,
                "cx": 0.5 * (x1 + x2),
                "cy": 0.5 * (y1 + y2),
                "text": str(t.get("text") or ""),
            }
        )

    n = len(items)
    if n == 0:
        return []

    parent = list(range(n))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        a = items[i]
        for j in range(i + 1, n):
            b = items[j]
            # 수평 겹침 또는 중심 정렬 확인
            ov_x1 = max(a["x1"], b["x1"])
            ov_x2 = min(a["x2"], b["x2"])
            ov_w = max(0, ov_x2 - ov_x1)
            min_w = max(1, min(a["bw"], b["bw"]))
            h_overlap = ov_w / float(min_w)
            cx_diff = abs(a["cx"] - b["cx"])
            if h_overlap < 0.22 and cx_diff > max(a["bw"], b["bw"]) * 0.42:
                continue

            # 계단식 말풍선(예: S->A->B) 오병합 차단 가드:
            # 같은 문단/카드 내부 줄은 좌측/중앙/우측 중 하나로 정렬되거나 한쪽이 다른 쪽 x범위에 포함된다.
            # 두 박스가 좌우로 뚜렷하게 어긋나(staggered) 돌출되면서 좌측/중심 오프셋이 모두 크면 분리한다.
            left_diff = abs(a["x1"] - b["x1"])
            staggered_right = (b["x1"] > a["x1"] + 40) and (b["x2"] > a["x2"] + 20)
            staggered_left = (a["x1"] > b["x1"] + 40) and (a["x2"] > b["x2"] + 20)
            if (staggered_right or staggered_left) and left_diff > 45 and cx_diff > 45:
                continue

            # 수직 간격 검사
            v_gap = max(0, max(a["y1"] - b["y2"], b["y1"] - a["y2"]))
            # 같은 줄이거나 매우 가까운 줄
            min_h = max(12, min(a["bh"], b["bh"]))
            max_v_gap = max(16, int(round(min_h * 0.85)))
            if v_gap > max_v_gap:
                continue

            # 강한 수평 경계선(Sobel Y) 차단 검사 (서로 다른 카드/타일 병합 방지)
            if v_gap >= 5:
                top_item, bot_item = (a, b) if a["y1"] <= b["y1"] else (b, a)
                gy1 = max(0, top_item["y2"] - 1)
                gy2 = min(h, bot_item["y1"] + 1)
                gx1 = max(0, min(top_item["x1"], bot_item["x1"]))
                gx2 = min(w, max(top_item["x2"], bot_item["x2"]))
                if gy2 > gy1 and gx2 > gx1 + 10:
                    band_sy = sy_clean[gy1:gy2, gx1:gx2]
                    row_med = np.median(band_sy, axis=1)
                    row_cov = np.mean((band_sy > 32.0).astype(np.float32), axis=1)
                    if float(np.max(row_med)) >= 36.0 and float(np.max(row_cov)) >= 0.48:
                        continue

            _union(i, j)

    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for i, item in enumerate(items):
        groups[_find(i)].append(item)

    clusters: list[dict[str, Any]] = []
    for members in groups.values():
        x1 = min(m["x1"] for m in members)
        y1 = min(m["y1"] for m in members)
        x2 = max(m["x2"] for m in members)
        y2 = max(m["y2"] for m in members)
        text_indices = sorted(m["idx"] for m in members)
        clusters.append(
            {
                "bbox": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
                "cx": 0.5 * (x1 + x2),
                "cy": 0.5 * (y1 + y2),
                "text_indices": text_indices,
                "text_preview": " / ".join(m["text"].replace("\n", " ") for m in members)[:80],
            }
        )

    # 결정론적 정렬 (위->아래, 좌->우)
    clusters.sort(key=lambda c: (c["y1"] // 25, c["x1"]))
    return clusters


def _snap_rect_edge_1d(
    profile: np.ndarray,
    cov: np.ndarray,
    prefer_outer: bool = False,
    first_strong: bool = True,
    min_score: float = 18.0,
) -> tuple[int | None, float]:
    """1D 경계 프로파일(텍스트에서 바깥 방향 인덱스 0..N-1)에서 최적 경계 오프셋과 점수를 반환한다.

    - prefer_outer=True: 최외곽 유리 림(2중 테두리)까지 확장 스냅.
    - first_strong=True: 텍스트 바로 바깥쪽의 첫 번째 강한 연속 경계 피크에서 정지
      (인접 타일이나 배경 물체로 넘어가는 오버슈트 원천 차단).
    """
    if profile.size == 0:
        return None, 0.0
    score = profile * (0.35 + 0.65 * cov)
    best_val = float(np.max(score))
    if best_val < min_score:
        return None, best_val

    if prefer_outer:
        cands = np.where((score >= max(min_score, best_val * 0.45)) & (cov >= 0.40))[0]
        if len(cands) > 0:
            return int(cands[-1]), float(score[cands[-1]])
        idx = int(np.argmax(score))
        return idx, float(score[idx])

    if first_strong:
        # 강한 연속 경계 후보들을 연속 세그먼트로 분리해 가장 안쪽(첫 번째) 세그먼트의 피크 선택
        thr = max(min_score * 2.2, best_val * 0.42)
        strong = np.where((score >= thr) & (cov >= 0.42))[0]
        if len(strong) > 0:
            splits = np.where(np.diff(strong) > 6)[0] + 1
            first_seg = np.split(strong, splits)[0]
            best_in_seg = int(first_seg[int(np.argmax(score[first_seg]))])
            return best_in_seg, float(score[best_in_seg])

    idx = int(np.argmax(score))
    return idx, float(score[idx])


def _snap_rect_edge_finite_frame(
    profile: np.ndarray,
    cov: np.ndarray,
    *,
    min_score: float,
    outer_window: tuple[int, int] | None = None,
    lab_strip: np.ndarray | None = None,
    inner_lab: np.ndarray | None = None,
    bg_lab: np.ndarray | None = None,
) -> tuple[int | None, float, int | None]:
    """1차 최근접 강경계 `d_in`을 찾고, `outer_window=(min_gap, max_gap)`가 주어지면
    유한 프레임 두께 창 `[d_in + min_gap, d_in + max_gap]` 내에서만 2차 외곽 프레임 피크로 승격한다.

    - 중간 띠(`[d_in + 2, d_cand - 1]`)가 빈 배경 보케로 돌아간 경우 승격을 거부한다.
    - 단일 경계의 감쇠 꼬리(계곡 없는 단조 감소)로의 오승격을 차단한다.

    Returns:
        (final_offset, final_score, primary_inner_offset)
    """
    d_in, sc_in = _snap_rect_edge_1d(
        profile, cov, prefer_outer=False, first_strong=True, min_score=min_score
    )
    if d_in is None or outer_window is None:
        return d_in, sc_in, d_in

    score = profile * (0.35 + 0.65 * cov)
    min_gap, max_gap = outer_window
    w_lo = d_in + min_gap
    w_hi = min(len(score), d_in + max_gap + 1)
    if w_lo >= w_hi:
        return d_in, sc_in, d_in

    sub_sc = score[w_lo:w_hi]
    sub_cov = cov[w_lo:w_hi]
    sc_thr = max(min_score * 1.25, sc_in * 0.35)
    cands = np.where((sub_sc >= sc_thr) & (sub_cov >= 0.45))[0]
    if len(cands) == 0:
        return d_in, sc_in, d_in

    d_cand = w_lo + int(cands[int(np.argmax(sub_sc[cands]))])
    cand_sc = float(score[d_cand])
    cand_cov = float(cov[d_cand])

    # 1) 계곡(Valley) 검증: 단일 경계의 단조 감쇠 꼬리 오승격 차단
    mid_scores = score[d_in + 1 : d_cand]
    if mid_scores.size > 0 and float(np.min(mid_scores)) >= cand_sc * 0.88:
        return d_in, sc_in, d_in

    # 2) 중간 띠 빈 배경 보케 복귀 거부:
    #    [d_in + 2, d_cand - 1] 색상이 바깥 배경(beyond) 또는 전역 보케 배경(bg_lab)으로
    #    이미 돌아가 버렸으면 별도 인접 물체로의 점프로 판단해 승격 거부
    if lab_strip is not None and lab_strip.shape[0] > d_cand:
        mid_s = min(d_cand - 1, d_in + 2)
        mid_e = max(mid_s + 1, d_cand - 1)
        mid_lab = np.median(lab_strip[mid_s:mid_e].reshape(-1, 3), axis=0)

        bey_s = min(lab_strip.shape[0] - 1, d_cand + 3)
        bey_e = min(lab_strip.shape[0], d_cand + 10)
        beyond_lab = np.median(
            lab_strip[bey_s : max(bey_s + 1, bey_e)].reshape(-1, 3), axis=0
        )

        de_mid_beyond = float(np.linalg.norm(mid_lab - beyond_lab))
        de_mid_inner = (
            float(np.linalg.norm(mid_lab - inner_lab))
            if inner_lab is not None
            else 999.0
        )
        de_mid_bg = (
            float(np.linalg.norm(mid_lab - bg_lab))
            if bg_lab is not None
            else 999.0
        )

        if de_mid_beyond < 6.0 and de_mid_inner > 20.0:
            return d_in, sc_in, d_in
        if (
            bg_lab is not None
            and de_mid_bg < 11.0
            and de_mid_inner > 25.0
            and (de_mid_beyond < 20.0 or cand_cov < 0.95)
        ):
            return d_in, sc_in, d_in
        if (
            bg_lab is not None
            and float(mid_lab[0]) < float(bg_lab[0]) + 12.0
            and de_mid_bg < 16.0
            and cand_cov < 0.80
        ):
            return d_in, sc_in, d_in

    return d_cand, cand_sc, d_in


def _snap_host_rect_around_cluster(
    cluster: dict[str, Any],
    maps: dict[str, np.ndarray],
    h: int,
    w: int,
    *,
    fastsam_raw: Any = None,
    text_mask_u8: np.ndarray | None = None,
) -> dict[str, Any]:
    """텍스트 클러스터 바깥쪽으로 방향성 Sobel + R_rim + Lab ΔE를 이용해 호스트 사각 경계를 스냅하고,
    로컬 객체 마스크 기하 분류(`geom_type`, `quad_init`, `rotation_deg`) 및 폴라로이드 프레임 보호를 수행한다.
    """
    tx1, ty1, tx2, ty2 = cluster["x1"], cluster["y1"], cluster["x2"], cluster["y2"]
    tw, th = max(1, tx2 - tx1), max(1, ty2 - ty1)
    cy_ratio = cluster["cy"] / float(h)

    sy = maps["sy_clean"]
    sx = maps["sx_clean"]
    r_rim = maps["r_rim"]
    de_v = maps["de_v"]
    de_h = maps["de_h"]
    lab_map = maps["lab"]

    # 상단 제목바 / 하단 리본 후보는 좌우 여백 탐색 범위를 넉넉히 허용하고,
    # 유한 프레임 두께 창 내에서만 2차 외곽 프레임 피크로 승격한다.
    is_top_band = cy_ratio < 0.25
    is_bot_band = cy_ratio > 0.78 and tw >= int(w * 0.30)
    outer_frame_win: tuple[int, int] | None = None
    if is_top_band:
        max_up = min(ty1, max(44, int(h * 0.075)))
        max_dn = min(h - ty2, max(44, int(h * 0.075)))
        max_lr = min(int(w * 0.12), max(85, int(tw * 0.24)))
        outer_frame_win = (5, 24)
    elif is_bot_band:
        max_up = min(ty1, max(36, int(h * 0.06)))
        max_dn = min(h - ty2, max(40, int(h * 0.065)))
        max_lr = min(int(w * 0.14), max(100, int(tw * 0.25)))
        outer_frame_win = (5, 18)
    else:
        max_up = min(ty1, max(28, min(52, int(th * 0.72))))
        max_dn = min(h - ty2, max(34, min(60, int(th * 0.85))))
        max_lr = min(int(w * 0.085), max(48, min(95, int(tw * 0.36))))

    # 내부 대표색(inner_lab) 및 상/좌우 보케 배경 대표색(bg_lab) 추정 (유한 프레임 승격 검증용)
    inner_lab: np.ndarray | None = None
    bg_lab: np.ndarray | None = None
    if outer_frame_win is not None:
        in_roi_lab = lab_map[ty1:ty2, tx1:tx2]
        if text_mask_u8 is not None:
            nt_in = text_mask_u8[ty1:ty2, tx1:tx2] < 127
            if int(nt_in.sum()) >= 20:
                inner_lab = np.median(in_roi_lab[nt_in], axis=0)
        if inner_lab is None and in_roi_lab.size > 0:
            inner_lab = np.median(in_roi_lab.reshape(-1, 3), axis=0)

        if is_top_band:
            bg_samples = np.concatenate(
                [
                    lab_map[int(h * 0.04) : int(h * 0.22), int(w * 0.02) : int(w * 0.07)].reshape(-1, 3),
                    lab_map[int(h * 0.04) : int(h * 0.22), int(w * 0.93) : int(w * 0.98)].reshape(-1, 3),
                ],
                axis=0,
            )
        else:
            bg_samples = np.concatenate(
                [
                    lab_map[int(h * 0.76) : int(h * 0.95), int(w * 0.02) : int(w * 0.07)].reshape(-1, 3),
                    lab_map[int(h * 0.76) : int(h * 0.95), int(w * 0.93) : int(w * 0.98)].reshape(-1, 3),
                ],
                axis=0,
            )
        if bg_samples.size > 0:
            bg_lab = np.median(bg_samples, axis=0)

    # 1) 상단 경계 탐색 (ty1 - 4 에서 위로)
    top_s = max(0, ty1 - max_up)
    top_e = max(top_s + 1, ty1 - 3)
    top_sy = sy[top_s:top_e, tx1:tx2]
    top_rim = r_rim[top_s:top_e, tx1:tx2]
    top_de = de_v[top_s:top_e, tx1:tx2]
    top_comb = (top_sy * 0.75 + top_rim * 1.65 + top_de * 0.85)[::-1]
    top_prof = np.median(top_comb, axis=1)
    top_cov = np.mean((top_comb > 20.0).astype(np.float32), axis=1)
    top_lab_strip = lab_map[top_s:top_e, tx1:tx2][::-1] if outer_frame_win is not None else None
    t_off, t_sc, t_in_off = _snap_rect_edge_finite_frame(
        top_prof,
        top_cov,
        min_score=14.0,
        outer_window=outer_frame_win,
        lab_strip=top_lab_strip,
        inner_lab=inner_lab,
        bg_lab=bg_lab,
    )
    y1 = (top_e - 1 - t_off) if t_off is not None else max(0, ty1 - max(12, int(th * 0.25)))
    y1_in = (top_e - 1 - t_in_off) if t_in_off is not None else y1

    # 2) 하단 경계 탐색 (ty2 + 3 에서 아래로)
    bot_s = min(h - 1, ty2 + 3)
    bot_e = min(h, ty2 + max_dn)
    bot_sy = sy[bot_s:bot_e, tx1:tx2]
    bot_rim = r_rim[bot_s:bot_e, tx1:tx2]
    bot_de = de_v[bot_s:bot_e, tx1:tx2]
    bot_comb = bot_sy * 0.75 + bot_rim * 1.65 + bot_de * 0.85
    bot_prof = np.median(bot_comb, axis=1)
    bot_cov = np.mean((bot_comb > 20.0).astype(np.float32), axis=1)
    bot_lab_strip = lab_map[bot_s:bot_e, tx1:tx2] if outer_frame_win is not None else None
    b_off, b_sc, b_in_off = _snap_rect_edge_finite_frame(
        bot_prof,
        bot_cov,
        min_score=14.0,
        outer_window=outer_frame_win,
        lab_strip=bot_lab_strip,
        inner_lab=inner_lab,
        bg_lab=bg_lab,
    )
    y2 = (bot_s + b_off) if b_off is not None else min(h, ty2 + max(14, int(th * 0.28)))
    y2_in = (bot_s + b_in_off) if b_in_off is not None else y2

    # 좌우 탐색에 사용할 수직 구간 (확정된 1차 내부 y1_in..y2_in 기준)
    vy1 = min(h - 2, max(y1_in + 4, ty1 - 4))
    vy2 = max(vy1 + 4, min(y2_in - 4, ty2 + 4))

    # 3) 좌측 경계 탐색 (tx1 - 3 에서 왼쪽으로)
    left_s = max(0, tx1 - max_lr)
    left_e = max(left_s + 1, tx1 - 3)
    left_sx = sx[vy1:vy2, left_s:left_e]
    left_rim = r_rim[vy1:vy2, left_s:left_e]
    left_de = de_h[vy1:vy2, left_s:left_e]
    left_comb = (left_sx * 0.75 + left_rim * 1.65 + left_de * 0.85)[:, ::-1]
    left_prof = np.median(left_comb, axis=0)
    left_cov = np.mean((left_comb > 18.0).astype(np.float32), axis=0)
    left_lab_strip = (
        np.transpose(lab_map[vy1:vy2, left_s:left_e][:, ::-1], (1, 0, 2))
        if outer_frame_win is not None
        else None
    )
    l_off, l_sc, l_in_off = _snap_rect_edge_finite_frame(
        left_prof,
        left_cov,
        min_score=12.0,
        outer_window=outer_frame_win,
        lab_strip=left_lab_strip,
        inner_lab=inner_lab,
        bg_lab=bg_lab,
    )
    x1 = (left_e - 1 - l_off) if l_off is not None else max(0, tx1 - max(18, int(tw * 0.12)))
    x1_in = (left_e - 1 - l_in_off) if l_in_off is not None else x1

    # 4) 우측 경계 탐색 (tx2 + 3 에서 오른쪽으로)
    right_s = min(w - 1, tx2 + 3)
    right_e = min(w, tx2 + max_lr)
    right_sx = sx[vy1:vy2, right_s:right_e]
    right_rim = r_rim[vy1:vy2, right_s:right_e]
    right_de = de_h[vy1:vy2, right_s:right_e]
    right_comb = right_sx * 0.75 + right_rim * 1.65 + right_de * 0.85
    right_prof = np.median(right_comb, axis=0)
    right_cov = np.mean((right_comb > 18.0).astype(np.float32), axis=0)
    right_lab_strip = (
        np.transpose(lab_map[vy1:vy2, right_s:right_e], (1, 0, 2))
        if outer_frame_win is not None
        else None
    )
    r_off, r_sc, r_in_off = _snap_rect_edge_finite_frame(
        right_prof,
        right_cov,
        min_score=12.0,
        outer_window=outer_frame_win,
        lab_strip=right_lab_strip,
        inner_lab=inner_lab,
        bg_lab=bg_lab,
    )
    x2 = (right_s + r_off) if r_off is not None else min(w, tx2 + max(18, int(tw * 0.12)))
    x2_in = (right_s + r_in_off) if r_in_off is not None else x2

    # 테두리 림 응답 점수 계산 (상/하/좌/우 5px 띠의 최대 R_rim 중앙값)
    rim_vals: list[float] = []
    if y1 + 3 < h and x2 > x1 + 8:
        rim_vals.append(float(np.median(np.max(r_rim[max(0, y1 - 2) : min(h, y1 + 3), x1 + 4 : x2 - 4], axis=0))))
    if y2 - 3 >= 0 and x2 > x1 + 8:
        rim_vals.append(float(np.median(np.max(r_rim[max(0, y2 - 3) : min(h, y2 + 2), x1 + 4 : x2 - 4], axis=0))))
    if x1 + 3 < w and y2 > y1 + 8:
        rim_vals.append(float(np.median(np.max(r_rim[y1 + 4 : y2 - 4, max(0, x1 - 2) : min(w, x1 + 3)], axis=1))))
    if x2 - 3 >= 0 and y2 > y1 + 8:
        rim_vals.append(float(np.median(np.max(r_rim[y1 + 4 : y2 - 4, max(0, x2 - 3) : min(w, x2 + 2)], axis=1))))
    rim_score = float(np.mean(rim_vals)) if rim_vals else 0.0
    # 4변 중 꼬리 결손(Gap)이 있을 수 있는 1변을 제외한 상위 3변의 최소값
    rim_top3_min = float(sorted(rim_vals)[1]) if len(rim_vals) == 4 else 0.0

    # 최소 안전 패딩 보장
    x1 = max(0, min(x1, tx1 - 6))
    y1 = max(0, min(y1, ty1 - 6))
    x2 = min(w, max(x2, tx2 + 6))
    y2 = min(h, max(y2, ty2 + 6))

    # [v5.2.2] 밝은 명판(금색 바 등)이 어두운 배경으로 좌/우 과확장되는 현상 방지
    lab_map = maps["lab"]
    if not is_top_band and (x2 - x1) > int(tw * 1.35):
        inner_nt = (maps["r_rim"][ty1:ty2, tx1:tx2] >= 0)  # 영역 유효성 확인
        if (ty2 - ty1) >= 12 and (tx2 - tx1) >= 20:
            plaque_lab = np.median(lab_map[ty1:ty2, tx1:tx2].reshape(-1, 3), axis=0)
            col_med = np.median(lab_map[max(y1 + 4, ty1) : min(y2 - 4, ty2), x1:x2], axis=0)
            col_de = np.linalg.norm(col_med - plaque_lab, axis=1)
            r_start = max(0, tx2 - x1)
            run = 0
            for xi in range(r_start, len(col_de)):
                if col_de[xi] > 28.0:
                    run += 1
                    if run >= 8:
                        x2 = min(x2, x1 + xi - run + 6)
                        break
                else:
                    run = 0

    # [v7.0] 로컬 객체 마스크 기하 분류(마름모·회전 사각형·원근 사변형·원형) + 폴라로이드 프레임 보호
    geom_type = "axis_rect"
    quad_init_list: list[list[float]] | None = None
    rotation_deg = 0.0

    try:
        classify_object_geometry, _extract_local_object_mask = _lazy_geom_helpers()
        snap_area = max(1, (x2 - x1) * (y2 - y1))
        img_area = float(h * w)
        anchor_area = max(1, (tx2 - tx1) * (ty2 - ty1))
        polaroid_ginfo: dict[str, Any] | None = None

        # 폴라로이드 프레임 보호 (s11 등): 텍스트가 하단 캡션 띠에 갇혔을 때
        # FastSAM에서 전체 폴라로이드 외곽 마스크가 rotated_rect_or_quad로 탐지되면 전체 프레임을 quad_init으로 채택
        if fastsam_raw and not is_top_band and not is_bot_band:
            best_pol_sc = 0.0
            for item in fastsam_raw:
                fm = item[0] if isinstance(item, (tuple, list)) else item
                if not isinstance(fm, np.ndarray) or fm.shape[:2] != (h, w):
                    continue
                fm_b = fm > 127
                f_area = int(fm_b.sum())
                area_r = f_area / img_area
                if area_r < 0.012 or area_r > 0.42:
                    continue
                cov_t = float(fm_b[ty1:ty2, tx1:tx2].sum()) / float(anchor_area)
                if cov_t < 0.65:
                    continue
                if f_area < int(snap_area * 1.45) or f_area > int(snap_area * 9.0):
                    continue
                ys_f, xs_f = np.where(fm_b)
                if len(xs_f) < 400:
                    continue
                fy1, fy2 = int(ys_f.min()), int(ys_f.max()) + 1
                fx1, fx2 = int(xs_f.min()), int(xs_f.max()) + 1
                fw_f, fh_f = fx2 - fx1, fy2 - fy1
                if fw_f > int(w * 0.55) or fh_f > int(h * 0.82):
                    continue
                # 캡션 띠 위쪽으로 확장되는 폴라로이드 프레임 형태 확인
                if (y1 - fy1) < max(24, int(th * 0.8)):
                    continue
                g_pol = classify_object_geometry(fm_b.astype(np.uint8) * 255)
                if g_pol.get("geom_type") == "rotated_rect_or_quad" and float(g_pol.get("iou_quad", 0.0)) >= 0.84:
                    sc_p = float(g_pol["iou_quad"]) * cov_t
                    if sc_p > best_pol_sc:
                        best_pol_sc = sc_p
                        polaroid_ginfo = g_pol

        if polaroid_ginfo is not None and polaroid_ginfo.get("quad_init") is not None:
            ginfo = polaroid_ginfo
        else:
            # 일반 로컬 마스크 추출 (FastSAM 우선 -> Lab CC 폴백)
            dummy_rgb = np.zeros((h, w, 3), dtype=np.uint8)
            local_mask = _extract_local_object_mask(
                dummy_rgb,
                maps,
                (x1, y1, x2, y2),
                anchor_bbox=(tx1, ty1, tx2, ty2),
                solid_text_mask=text_mask_u8,
                fastsam_raw=fastsam_raw,
            )
            ginfo = classify_object_geometry(local_mask) if local_mask is not None else None

        if isinstance(ginfo, dict):
            geom_type = str(ginfo.get("geom_type", "axis_rect"))
            rotation_deg = float(ginfo.get("angle_deg", 0.0))
            q_arr = ginfo.get("quad_init")
            if q_arr is not None:
                q_np = np.asarray(q_arr, dtype=np.float32).reshape(4, 2)
                quad_init_list = [[round(float(px), 2), round(float(py), 2)] for px, py in q_np]
                if geom_type in ("diamond", "rotated_rect_or_quad"):
                    qx1 = max(0, int(np.floor(float(q_np[:, 0].min()))))
                    qy1 = max(0, int(np.floor(float(q_np[:, 1].min()))))
                    qx2 = min(w, int(np.ceil(float(q_np[:, 0].max()))))
                    qy2 = min(h, int(np.ceil(float(q_np[:, 1].max()))))
                    if (qx2 - qx1) >= 16 and (qy2 - qy1) >= 16:
                        x1, y1, x2, y2 = qx1, qy1, qx2, qy2
    except Exception as exc:
        logger.debug("로컬 기하 분류 스킵(기본 axis_rect 유지): %s", exc)

    return {
        "bbox": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
        "inner_bbox": [
            int(max(0, min(x1_in, tx1 - 4))),
            int(max(0, min(y1_in, ty1 - 4))),
            int(max(2, min(w, max(x2_in, tx2 + 4)) - max(0, min(x1_in, tx1 - 4)))),
            int(max(2, min(h, max(y2_in, ty2 + 4)) - max(0, min(y1_in, ty1 - 4)))),
        ],
        "x1": int(x1),
        "y1": int(y1),
        "x2": int(x2),
        "y2": int(y2),
        "edge_scores": {
            "top": round(t_sc, 2),
            "bottom": round(b_sc, 2),
            "left": round(l_sc, 2),
            "right": round(r_sc, 2),
        },
        "rim_score": round(rim_score, 2),
        "rim_min": round(rim_top3_min, 2),
        "geom_type": geom_type,
        "quad_init": quad_init_list,
        "rotation_deg": round(rotation_deg, 2),
    }


def _detect_speech_bubble_tail(
    body_bbox: list[int],
    maps: dict[str, np.ndarray],
    text_mask_u8: np.ndarray,
    h: int,
    w: int,
) -> tuple[str | None, list[int], float]:
    """본체 사각형 4변의 테두리 결손(Gap)과 외곽 삼각형 꼬리(pointer_dir)를 감지한다.

    - 꼬리는 테두리 직선 구간에 국소 결손(Gap)을 만들며, 바깥으로 갈수록 폭이 좁아지는
      V자 삼각형 형태(taper)와 양측 대각선 림 응답(V-shape diagonal rim)을 동시에 띤다.
    - 반투명 유리 말풍선에서 배경/인접 말풍선에 의한 약한 `de_body` 오탐을 차단하기 위해
      외곽 림 결손(Gap) + V자 대각선 림 응답 + 국소 테이퍼가 함께 뒷받침되지 않으면
      약한 힌트를 강제 반환하지 않는다.
    """
    bx, by, bw, bh = body_bbox
    bx1, by1, bx2, by2 = bx, by, bx + bw, by + bh
    lab = maps["lab"]
    r_rim = maps["r_rim"]
    sx = maps["sx"]
    sy = maps["sy"]
    gx = maps.get("gx")
    gy = maps.get("gy")
    if gx is None or gy is None:
        gx = cv2.Sobel(maps["gray"], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(maps["gray"], cv2.CV_32F, 0, 1, ksize=3)

    in_y1, in_y2 = min(h - 1, by1 + 6), max(by1 + 7, by2 - 6)
    in_x1, in_x2 = min(w - 1, bx1 + 6), max(bx1 + 7, bx2 - 6)
    roi_t = text_mask_u8[in_y1:in_y2, in_x1:in_x2] < 127
    if int(roi_t.sum()) < 30:
        return None, list(body_bbox), 0.0
    body_lab = np.median(lab[in_y1:in_y2, in_x1:in_x2][roi_t], axis=0)

    tail_len = 24
    best_dir: str | None = None
    best_score = 0.0
    best_ext_bbox = list(body_bbox)

    def _v_diag_rim_strength(roi_rim: np.ndarray, roi_gx: np.ndarray, roi_gy: np.ndarray) -> float:
        """V자 꼬리 양측 빗변(`gx*gy > 0` 및 `gx*gy < 0`)의 대각선 림 응답 최소값을 계산한다."""
        if roi_rim.size < 16:
            return 0.0
        diag_mask = (np.abs(roi_gx) >= 10.0) & (np.abs(roi_gy) >= 10.0)
        pos_diag = roi_rim * (diag_mask & ((roi_gx * roi_gy) > 0.0)).astype(np.float32)
        neg_diag = roi_rim * (diag_mask & ((roi_gx * roi_gy) < 0.0)).astype(np.float32)
        return float(min(np.percentile(pos_diag, 96), np.percentile(neg_diag, 96)))

    def _eval_side(direction: str) -> tuple[float, list[int]]:
        if direction in ("bottom", "top"):
            if direction == "bottom":
                sy1, sy2 = min(h, by2 + 1), min(h, by2 + tail_len)
                rim_y1, rim_y2 = max(0, by2 - 3), min(h, by2 + 3)
            else:
                sy1, sy2 = max(0, by1 - tail_len), max(0, by1 - 1)
                rim_y1, rim_y2 = max(0, by1 - 3), min(h, by1 + 3)
            sx1, sx2 = max(0, bx1 + 12), min(w, bx2 - 12)
            if sy2 - sy1 < 8 or sx2 - sx1 < 30:
                return 0.0, list(body_bbox)

            band_lab = lab[sy1:sy2, sx1:sx2]
            bg_band_lab = np.median(band_lab.reshape(-1, 3), axis=0)
            de_body = np.linalg.norm(band_lab - body_lab[None, None, :], axis=2)
            de_bg = np.linalg.norm(band_lab - bg_band_lab[None, None, :], axis=2)
            tail_px = ((de_body < 34.0) & (de_bg > 11.0)).astype(np.uint8)
            col_sum = np.sum(tail_px, axis=0)
            active_cols = int((col_sum >= 3).sum())
            if active_cols < 6 or active_cols > int((sx2 - sx1) * 0.42):
                return 0.0, list(body_bbox)
            peak_h = int(np.max(col_sum))
            if peak_h < 6:
                return 0.0, list(body_bbox)
            pk_x = int(np.argmax(col_sum))

            # 1) 테두리 결손(Gap) 검증: 꼬리 밑변 위치에서 본체 림이 뚜렷하게 끊어짐
            rim_line = np.max(r_rim[rim_y1:rim_y2, sx1:sx2], axis=0)
            rim_med = float(np.median(rim_line))
            local_rim = float(np.min(rim_line[max(0, pk_x - 8) : min(len(rim_line), pk_x + 9)]))
            has_gap = (rim_med >= 8.0) and (local_rim < rim_med * 0.65) and (local_rim < 12.0)

            # 2) V자 대각선 림 응답 검증 (양측 대각 빗변 모두 림 응답 존재)
            ex1, ex2 = max(0, sx1 + pk_x - 16), min(w, sx1 + pk_x + 17)
            v_diag_rim = _v_diag_rim_strength(
                r_rim[sy1:sy2, ex1:ex2], gx[sy1:sy2, ex1:ex2], gy[sy1:sy2, ex1:ex2]
            )
            has_v_diag_rim = v_diag_rim >= 5.5

            # 3) 국소 삼각형 테이퍼링 검증: pk_x 인근에서 본체 쪽 폭 > 바깥쪽 폭
            loc_px = tail_px[:, max(0, pk_x - 16) : min(tail_px.shape[1], pk_x + 17)]
            near_rows = loc_px[:4, :] if direction == "bottom" else loc_px[-4:, :]
            far_rows = (
                loc_px[min(peak_h - 1, 8) : min(loc_px.shape[0], 14), :]
                if direction == "bottom"
                else loc_px[max(0, loc_px.shape[0] - 14) : max(1, loc_px.shape[0] - 8), :]
            )
            w_near = float(np.mean(np.sum(near_rows, axis=1))) if near_rows.size else 0.0
            w_far = float(np.mean(np.sum(far_rows, axis=1))) if far_rows.size else 0.0
            has_taper = (w_near >= 5.0) and (w_near > w_far * 1.20)

            # 외곽 림 결손(Gap) + V자 대각선 림 응답 + 국소 테이퍼 미충족 시 오탐 차단
            if not (has_gap and has_v_diag_rim and has_taper):
                return 0.0, list(body_bbox)

            taper_bonus = 18.0
            gap_bonus = 24.0
            diag_edge = float(np.mean(sx[sy1:sy2, ex1:ex2]))
            # 말풍선 꼬리는 주로 bottom/left/right 방향(top 방향은 배경 오브젝트 오탐 억제 위해 약간 페널티)
            dir_bias = -12.0 if direction == "top" else 0.0
            sc = peak_h * 1.2 + diag_edge * 0.30 + v_diag_rim * 0.8 + taper_bonus + gap_bonus + dir_bias
            if direction == "bottom":
                ext_y2 = min(h, by2 + min(tail_len, peak_h + 6))
                return sc, [bx1, by1, bx2 - bx1, ext_y2 - by1]
            ext_y1 = max(0, by1 - min(tail_len, peak_h + 6))
            return sc, [bx1, ext_y1, bx2 - bx1, by2 - ext_y1]

        # left / right
        if direction == "left":
            sx1, sx2 = max(0, bx1 - tail_len), max(0, bx1 - 1)
            rim_x1, rim_x2 = max(0, bx1 - 3), min(w, bx1 + 3)
        else:
            sx1, sx2 = min(w, bx2 + 1), min(w, bx2 + tail_len)
            rim_x1, rim_x2 = max(0, bx2 - 3), min(w, bx2 + 3)
        sy1, sy2 = max(0, by1 + 8), min(h, by2 - 8)
        if sx2 - sx1 < 8 or sy2 - sy1 < 24:
            return 0.0, list(body_bbox)

        band_lab = lab[sy1:sy2, sx1:sx2]
        bg_band_lab = np.median(band_lab.reshape(-1, 3), axis=0)
        de_body = np.linalg.norm(band_lab - body_lab[None, None, :], axis=2)
        de_bg = np.linalg.norm(band_lab - bg_band_lab[None, None, :], axis=2)
        tail_px = ((de_body < 34.0) & (de_bg > 11.0)).astype(np.uint8)
        row_sum = np.sum(tail_px, axis=1)
        active_rows = int((row_sum >= 3).sum())
        if active_rows < 6 or active_rows > int((sy2 - sy1) * 0.46):
            return 0.0, list(body_bbox)
        peak_w = int(np.max(row_sum))
        if peak_w < 6:
            return 0.0, list(body_bbox)
        pk_y = int(np.argmax(row_sum))

        # 1) 테두리 결손(Gap) 검증
        rim_line = np.max(r_rim[sy1:sy2, rim_x1:rim_x2], axis=1)
        rim_med = float(np.median(rim_line))
        local_rim = float(np.min(rim_line[max(0, pk_y - 8) : min(len(rim_line), pk_y + 9)]))
        has_gap = (rim_med >= 8.0) and (local_rim < rim_med * 0.65) and (local_rim < 12.0)

        # 2) V자 대각선 림 응답 검증
        ey1, ey2 = max(0, sy1 + pk_y - 16), min(h, sy1 + pk_y + 17)
        v_diag_rim = _v_diag_rim_strength(
            r_rim[ey1:ey2, sx1:sx2], gx[ey1:ey2, sx1:sx2], gy[ey1:ey2, sx1:sx2]
        )
        has_v_diag_rim = v_diag_rim >= 5.5

        # 3) 국소 삼각형 테이퍼링 검증
        loc_px = tail_px[max(0, pk_y - 16) : min(tail_px.shape[0], pk_y + 17), :]
        near_cols = loc_px[:, -4:] if direction == "left" else loc_px[:, :4]
        far_cols = (
            loc_px[:, max(0, loc_px.shape[1] - 14) : max(1, loc_px.shape[1] - 8)]
            if direction == "left"
            else loc_px[:, min(peak_w - 1, 8) : min(loc_px.shape[1], 14)]
        )
        h_near = float(np.mean(np.sum(near_cols, axis=0))) if near_cols.size else 0.0
        h_far = float(np.mean(np.sum(far_cols, axis=0))) if far_cols.size else 0.0
        has_taper = (h_near >= 5.0) and (h_near > h_far * 1.20)

        # 외곽 림 결손(Gap) + V자 대각선 림 응답 + 국소 테이퍼 미충족 시 오탐 차단
        if not (has_gap and has_v_diag_rim and has_taper):
            return 0.0, list(body_bbox)

        taper_bonus = 18.0
        gap_bonus = 24.0
        diag_edge = float(np.mean(sy[ey1:ey2, sx1:sx2]))
        sc = peak_w * 1.2 + diag_edge * 0.30 + v_diag_rim * 0.8 + taper_bonus + gap_bonus
        if direction == "left":
            ext_x1 = max(0, bx1 - min(tail_len, peak_w + 6))
            return sc, [ext_x1, by1, bx2 - ext_x1, by2 - by1]
        ext_x2 = min(w, bx2 + min(tail_len, peak_w + 6))
        return sc, [bx1, by1, ext_x2 - bx1, by2 - by1]

    for d in ("bottom", "left", "right", "top"):
        sc, ext_box = _eval_side(d)
        if sc > best_score:
            best_score = sc
            best_dir = d
            best_ext_bbox = ext_box

    if best_score >= 22.0 and best_dir is not None:
        return best_dir, best_ext_bbox, round(best_score, 2)
    return None, list(body_bbox), round(best_score, 2)


def _has_real_card_container(
    bx1: int,
    by1: int,
    bx2: int,
    by2: int,
    maps: dict[str, np.ndarray],
    text_mask_u8: np.ndarray,
    h: int,
    w: int,
    rim_score: float = 0.0,
    rim_min: float = 0.0,
    quad_init: Any = None,
    geom_type: str | None = None,
) -> tuple[bool, float, int]:
    """텍스트 주변에 실제로 시각적 카드/타일/유리바/테두리 박스가 존재하는지 4변 독립 검증한다.

    - `quad_init`이 있고 `geom_type in ("diamond", "rotated_rect_or_quad")`이면 AABB 4변 대신
      `quad_init`의 4개 실제 빗변 스트립에서 Lab 색차(`de_s >= 13.0`) 또는 방향성 에지(`|∇I · n_k| >= 28.0`)를 검증한다.
    - 그 외는 기존 AABB 4변 독립 검증을 수행한다.
    """
    bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
    lab = maps["lab"]
    sy = maps["sy_clean"]
    sx = maps["sx_clean"]
    r_rim = maps["r_rim"]

    use_quad_sides = (
        quad_init is not None
        and geom_type in ("diamond", "rotated_rect_or_quad")
    )

    if use_quad_sides:
        q_np = np.asarray(quad_init, dtype=np.float32).reshape(4, 2)
        poly_m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly_m, [np.round(q_np).astype(np.int32)], 255)
        in_nt_q = (poly_m > 127) & (text_mask_u8 < 127)
        if int(in_nt_q.sum()) < 25:
            return False, 0.0, 0
        in_med = np.median(lab[in_nt_q], axis=0)

        gx_map = maps.get("gx")
        gy_map = maps.get("gy")
        if gx_map is None or gy_map is None:
            gx_map = cv2.Sobel(maps["gray"], cv2.CV_32F, 1, 0, ksize=3)
            gy_map = cv2.Sobel(maps["gray"], cv2.CV_32F, 0, 1, ksize=3)

        centroid = np.mean(q_np, axis=0)
        valid_sides = 0
        side_des: list[float] = []
        for k in range(4):
            pa = q_np[k].astype(np.float64)
            pb = q_np[(k + 1) % 4].astype(np.float64)
            lk = max(1.0, float(np.linalg.norm(pb - pa)))
            tk = (pb - pa) / lk
            nk = np.array([tk[1], -tk[0]], dtype=np.float64)
            mid_k = 0.5 * (pa + pb)
            if float(np.dot(mid_k - centroid, nk)) < 0.0:
                nk = -nk

            m_s = max(14, min(40, int(round(lk / 3.0))))
            s_vals = np.linspace(0.12, 0.88, m_s)
            pts = pa[None, :] + s_vals[:, None] * (pb - pa)[None, :]

            # (a) 빗변 바깥쪽 스트립(+4..+16px) Lab 색차
            t_out = np.array([5.0, 9.0, 13.0, 16.0], dtype=np.float64)
            ox = np.clip(np.round(pts[:, 0:1] + t_out[None, :] * nk[0]).astype(np.int32), 0, w - 1)
            oy = np.clip(np.round(pts[:, 1:2] + t_out[None, :] * nk[1]).astype(np.int32), 0, h - 1)
            ont = text_mask_u8[oy, ox] < 127
            de_s = 0.0
            if int(ont.sum()) >= 12:
                out_med = np.median(lab[oy, ox][ont], axis=0)
                de_s = float(np.linalg.norm(in_med - out_med))
            side_des.append(de_s)

            # (b) 빗변 위(±2px) 방향성 에지 |∇I · n_k| >= 28.0 검증
            t_band = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)
            ex = np.clip(np.round(pts[:, 0:1] + t_band[None, :] * nk[0]).astype(np.int32), 0, w - 1)
            ey = np.clip(np.round(pts[:, 1:2] + t_band[None, :] * nk[1]).astype(np.int32), 0, h - 1)
            g_dir = np.abs(gx_map[ey, ex] * nk[0] + gy_map[ey, ex] * nk[1])
            band_e = np.maximum(g_dir, r_rim[ey, ex] * 1.5)
            band_t = (text_mask_u8[ey, ex] < 127).astype(np.float32)
            line_max = np.max(band_e * band_t, axis=1)
            edge_ok = float(np.mean(line_max >= 28.0)) >= 0.50

            if de_s >= 13.0 or edge_ok:
                valid_sides += 1
    else:
        ix1, iy1 = min(bx2 - 1, bx1 + 4), min(by2 - 1, by1 + 4)
        ix2, iy2 = max(ix1 + 1, bx2 - 4), max(iy1 + 1, by2 - 4)
        in_nt = text_mask_u8[iy1:iy2, ix1:ix2] < 127
        if int(in_nt.sum()) < 25:
            return False, 0.0, 0
        in_med = np.median(lab[iy1:iy2, ix1:ix2][in_nt], axis=0)

        pad_m = max(4, min(14, int(min(bw, bh) * 0.12)))
        side_specs = [
            # (name, edge_band_slice, outer_slice, is_horiz)
            ("top", (max(0, by1 - 2), min(h, by1 + 3), bx1 + pad_m, bx2 - pad_m), (max(0, by1 - 20), max(0, by1 - 5), bx1, bx2), True),
            ("bot", (max(0, by2 - 3), min(h, by2 + 2), bx1 + pad_m, bx2 - pad_m), (min(h, by2 + 5), min(h, by2 + 20), bx1, bx2), True),
            ("left", (by1 + pad_m, by2 - pad_m, max(0, bx1 - 2), min(w, bx1 + 3)), (by1, by2, max(0, bx1 - 20), max(0, bx1 - 5)), False),
            ("right", (by1 + pad_m, by2 - pad_m, max(0, bx2 - 3), min(w, bx2 + 2)), (by1, by2, min(w, bx2 + 5), min(w, bx2 + 20)), False),
        ]

        valid_sides = 0
        side_des = []
        for _sname, (ey1, ey2, ex1, ex2), (oy1, oy2, ox1, ox2), is_h in side_specs:
            # (a) 해당 변 바깥 스트립과의 Lab 색차
            de_s = 0.0
            if oy2 > oy1 and ox2 > ox1:
                ont = text_mask_u8[oy1:oy2, ox1:ox2] < 127
                if int(ont.sum()) >= 20:
                    out_med = np.median(lab[oy1:oy2, ox1:ox2][ont], axis=0)
                    de_s = float(np.linalg.norm(in_med - out_med))
            side_des.append(de_s)

            # (b) 해당 변의 연속 에지/림 비율 (가죽/나무 미세 노이즈 16~25 제외, 진짜 직선 경계 >= 32.0만 인정)
            edge_ok = False
            if ey2 > ey1 and ex2 > ex1:
                e_map = sy if is_h else sx
                band_e = np.maximum(e_map[ey1:ey2, ex1:ex2], r_rim[ey1:ey2, ex1:ex2] * 1.5)
                band_t = text_mask_u8[ey1:ey2, ex1:ex2] < 127
                if band_e.size > 0:
                    axis = 0 if is_h else 1
                    line_max = np.max(band_e * band_t, axis=axis)
                    if float(np.mean(line_max >= 32.0)) >= 0.55:
                        edge_ok = True

            if de_s >= 13.0 or edge_ok:
                valid_sides += 1

    # 전역 배경 대표색과의 비교: 배경 위 맨 텍스트가 인접 카드 1~2변만 스쳐 통과하는 현상 차단
    margin_samples = np.concatenate(
        [
            lab[int(h * 0.14) : int(h * 0.86), int(w * 0.03) : int(w * 0.06)].reshape(-1, 3),
            lab[int(h * 0.14) : int(h * 0.86), int(w * 0.94) : int(w * 0.97)].reshape(-1, 3),
        ],
        axis=0,
    )
    global_bg_lab = np.median(margin_samples, axis=0) if margin_samples.size > 0 else in_med
    de_global_bg = float(np.linalg.norm(in_med - global_bg_lab))
    de_valid_sides = sum(1 for d in side_des if d >= 13.0)

    med_de = float(np.median(side_des)) if side_des else 0.0
    # 내부가 전역 배경과 거의 동일(de_global_bg < 8.5)하고 색차 통과 변이 3개 미만인 경우:
    # 슬라이드 외곽 테두리·인접 이미지 경계 3변만 스쳐 가짜 카드/유리바가 환각 생성되는 현상을 원천 차단!
    # 진짜 닫힌 어두운 배너/프레임이라면 4변 모두가 연속 에지/림(valid_sides == 4)이어야만 통과시킨다.
    if de_global_bg < 8.5 and de_valid_sides < 3:
        if valid_sides < 4 or rim_min < 10.0:
            return False, med_de, valid_sides

    has_container = (
        (valid_sides >= 3 and (med_de >= 14.5 or rim_min >= 15.0))
        or (rim_score >= 16.0 and rim_min >= 8.0 and med_de >= 8.0)
    )
    return has_container, med_de, valid_sides


def _has_3d_bottom_bevel(
    bx1: int,
    by1: int,
    bx2: int,
    by2: int,
    maps: dict[str, np.ndarray],
    text_mask_u8: np.ndarray,
    h: int,
    w: int,
    rim_min: float = 0.0,
) -> bool:
    """불투명 3D 입체 타일의 하단 어두운 두께(베벨) 띠 존재 여부를 판별한다.

    - 4변 균일 밝은 유리 림(rim_min >= 18.0)이 뚜렷한 순수 프로스티드 유리 카드는 제외.
    - 본체 바로 아래 [by2+1 : by2+9] 띠가 본체 내부 대비 충분히 어둡고(L_inner - L_bevel >= 20.0),
      유사 색조(ΔC <= 24.0)이며, 상단 대칭 띠 [by1-9 : by1-1]에는 동일한 어두운 두께가 없을 때
      (dL_bot - dL_top >= 20.0, 균일한 베벨 면 stdL_bot <= 24.0) 불투명 3D 입체 타일로 판정한다.
    """
    if rim_min >= 18.0:
        return False
    bw = bx2 - bx1
    bh = by2 - by1
    if bw < 24 or bh < 16:
        return False
    lab = maps["lab"]
    roi_t = text_mask_u8[by1:by2, bx1:bx2] < 127
    if int(roi_t.sum()) < 30:
        return False
    inner_lab = np.median(lab[by1:by2, bx1:bx2][roi_t], axis=0)

    pad_x = max(6, int(bw * 0.12))
    x_lo = min(bx2 - 1, bx1 + pad_x)
    x_hi = max(x_lo + 1, bx2 - pad_x)
    if (x_hi - x_lo) < 6:
        return False

    bot_y1 = min(h, by2 + 1)
    bot_y2 = min(h, by2 + 9)
    if (bot_y2 - bot_y1) < 2:
        return False
    bot_band = lab[bot_y1:bot_y2, x_lo:x_hi]
    bot_lab = np.median(bot_band.reshape(-1, 3), axis=0)
    dL_bot = float(inner_lab[0] - bot_lab[0])
    if dL_bot < 20.0:
        return False
    dC_bot = float(np.linalg.norm(inner_lab[1:] - bot_lab[1:]))
    if dC_bot > 24.0:
        return False
    stdL_bot = float(np.std(bot_band[:, :, 0]))
    if stdL_bot > 24.0:
        return False

    top_y1 = max(0, by1 - 9)
    top_y2 = max(0, by1 - 1)
    if (top_y2 - top_y1) >= 2:
        top_band = lab[top_y1:top_y2, x_lo:x_hi]
        dL_top = float(inner_lab[0] - np.median(top_band[:, :, 0]))
    else:
        dL_top = 0.0
    if (dL_bot - dL_top) < 20.0:
        return False

    return True


def _classify_ui_host(
    cluster: dict[str, Any],
    snap: dict[str, Any],
    maps: dict[str, np.ndarray],
    text_mask_u8: np.ndarray,
    h: int,
    w: int,
) -> dict[str, Any] | None:
    """스냅된 호스트 박스를 4종 UI 도형(ui_glass_bar, ui_ribbon, ui_speech_bubble, ui_tile_3d) 중 하나로 분류한다."""
    bx, by, bw, bh = snap["bbox"]
    bx1, by1, bx2, by2 = bx, by, bx + bw, by + bh
    area_ratio = (bw * bh) / float(h * w)
    if area_ratio < 0.0025:
        return None

    aspect = bw / max(1.0, float(bh))
    cx_ratio = (bx1 + bx2) * 0.5 / float(w)
    cy_ratio = (by1 + by2) * 0.5 / float(h)
    rim_score = float(snap["rim_score"])
    rim_min = float(snap.get("rim_min", 0.0))
    geom_type = str(snap.get("geom_type") or "axis_rect")
    quad_init = snap.get("quad_init")
    rotation_deg = float(snap.get("rotation_deg", 0.0))

    # [v7.0] 원형/타원형(ellipse_circle)으로 판정된 객체는 사각 UI 카드로 절단 금지
    if geom_type == "ellipse_circle":
        return None

    # [v7.1] 원통형 3D 유리컵 오분류 차단: 세로형(aspect < 0.90, bh >= 120)이면서
    # 상·하단 20% 구간의 수평 직선 에지 커버리지가 0.45 미만(타원형 림)이면 diorama_prop 유지
    if aspect < 0.90 and bh >= 120:
        band_h_20 = max(6, int(round(bh * 0.20)))
        pad_x_cyl = max(2, int(round(bw * 0.10)))
        cx1_cyl = max(0, bx1 + pad_x_cyl)
        cx2_cyl = min(w, bx2 - pad_x_cyl)
        if cx2_cyl > cx1_cyl + 8:
            e_horiz_cyl = np.maximum(maps["sy_clean"], maps["r_rim"] * 1.5)
            top_b_cyl = e_horiz_cyl[max(0, by1) : min(h, by1 + band_h_20), cx1_cyl:cx2_cyl]
            bot_b_cyl = e_horiz_cyl[max(0, by2 - band_h_20) : min(h, by2), cx1_cyl:cx2_cyl]
            top_cov_cyl = (
                float(np.max(np.mean((top_b_cyl >= 22.0).astype(np.float32), axis=1)))
                if top_b_cyl.size > 0
                else 0.0
            )
            bot_cov_cyl = (
                float(np.max(np.mean((bot_b_cyl >= 22.0).astype(np.float32), axis=1)))
                if bot_b_cyl.size > 0
                else 0.0
            )
            if 0.5 * (top_cov_cyl + bot_cov_cyl) < 0.45:
                return None

    # [v5.2 핵심 가드 1] 원형 숫자 메달/배지("1","2","3" 등 단일 숫자)는 사각 ui_tile_3d가 아닌 3D/원형 소품(diorama_prop)으로 보존
    joined_txt = str(cluster.get("text_preview") or "").replace("/", "").strip()
    if len(joined_txt) <= 2 and joined_txt.isdigit() and 0.60 <= aspect <= 1.65:
        return None

    # [v5.2.6 핵심 가드 1B] 원형 허브/배지("거점 병원", "동네 의원", "스마트 돌봄존" 등 원형 테두리 내부 텍스트)는
    # 사각 ui_tile_3d로 자르지 않고 원형 네트워크/소품(diorama_prop)으로 보존
    if 0.58 <= aspect <= 1.72 and max(bw, bh) <= 230 and min(bw, bh) >= 36:
        lab_c_chk = maps["lab"]
        _ms_chk = np.concatenate(
            [
                lab_c_chk[int(h * 0.14) : int(h * 0.86), int(w * 0.02) : int(w * 0.05)].reshape(-1, 3),
                lab_c_chk[int(h * 0.14) : int(h * 0.86), int(w * 0.95) : int(w * 0.98)].reshape(-1, 3),
            ],
            axis=0,
        )
        _gbg = np.median(_ms_chk, axis=0) if _ms_chk.size > 0 else np.array([25.0, 128.0, 128.0], dtype=np.float32)
        cx_c, cy_c = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
        rad_c = max(bw, bh) * 0.52
        # 원 바깥 4모서리가 배경색과 유사하고, 8방향 원주 링이 배경 대비 뚜렷하면 원형 노드!
        c_pts = [
            (max(0, bx1 - 2), max(0, by1 - 2)),
            (min(w - 1, bx2 + 2), max(0, by1 - 2)),
            (max(0, bx1 - 2), min(h - 1, by2 + 2)),
            (min(w - 1, bx2 + 2), min(h - 1, by2 + 2)),
        ]
        bg_corners = 0
        for px_c, py_c in c_pts:
            patch_c = lab_c_chk[max(0, py_c - 3) : min(h, py_c + 4), max(0, px_c - 3) : min(w, px_c + 4)]
            if patch_c.size > 0 and float(np.linalg.norm(np.median(patch_c.reshape(-1, 3), axis=0) - _gbg)) < 14.0:
                bg_corners += 1
        ring_hits = 0
        for k_ang in range(8):
            ang = k_ang * (np.pi / 4.0)
            best_de = 0.0
            for rf in (0.78, 0.90, 1.02, 1.14):
                rx_c = int(round(cx_c + np.cos(ang) * rad_c * rf))
                ry_c = int(round(cy_c + np.sin(ang) * rad_c * rf))
                if 0 <= rx_c < w and 0 <= ry_c < h:
                    best_de = max(best_de, float(np.linalg.norm(lab_c_chk[ry_c, rx_c] - _gbg)))
            if best_de >= 22.0:
                ring_hits += 1
        if bg_corners >= 3 and ring_hits >= 6:
            return None

    # [v5.2 핵심 가드 2] 배경 위 맨 텍스트(floating bare text)에 가짜 사각 카드가 환각 생성되는 것을 원천 차단
    has_container, de_io, border_sides = _has_real_card_container(
        bx1,
        by1,
        bx2,
        by2,
        maps,
        text_mask_u8,
        h,
        w,
        rim_score=rim_score,
        rim_min=rim_min,
        quad_init=quad_init,
        geom_type=geom_type,
    )
    if not has_container:
        return None

    # 내부 비텍스트 영역의 색상/채도/휘도 통계
    hsv = maps["hsv"]
    lab = maps["lab"]
    roi_t = text_mask_u8[by1:by2, bx1:bx2] < 127
    if int(roi_t.sum()) >= 30:
        med_s = float(np.median(hsv[by1:by2, bx1:bx2, 1][roi_t]))
        med_l = float(np.median(lab[by1:by2, bx1:bx2, 0][roi_t]))
        std_l = float(np.std(lab[by1:by2, bx1:bx2, 0][roi_t]))
    else:
        med_s, med_l, std_l = 40.0, 150.0, 20.0

    geom_attrs: dict[str, Any] = {
        "geom_type": geom_type,
        "quad_init": quad_init,
        "rotation_deg": round(rotation_deg, 2),
    }

    # 1) ui_glass_bar: 상단(cy < 0.25H) 가로 반투명 유리 제목바 (w/h >= 2.2, 어두운 배경 위 맨 텍스트 오탐 차단 위해 med_l >= 75)
    if cy_ratio < 0.25 and aspect >= 2.2 and med_l >= 75.0 and (bw >= int(w * 0.24) or rim_score >= 6.0):
        # [v7.3] 상단 바 외곽 14px 이질 프레임 띠 검증 (s15 상단 원목 액자 명판 테두리 보호)
        is_framed_plaque = False
        if bw >= int(w * 0.24):
            cx1_p = bx1 + max(16, int(bw * 0.08))
            cx2_p = bx2 - max(16, int(bw * 0.08))
            cy1_p = by1 + max(14, int(bh * 0.22))
            cy2_p = by2 - max(14, int(bh * 0.22))
            if cx2_p > cx1_p + 20 and cy2_p > cy1_p + 12:
                nt_p = text_mask_u8[cy1_p:cy2_p, cx1_p:cx2_p] < 127
                if int(nt_p.sum()) >= 30:
                    core_lab_p = np.median(lab[cy1_p:cy2_p, cx1_p:cx2_p][nt_p], axis=0)
                    e_horiz_p = np.maximum(maps["sy_clean"], maps["r_rim"] * 1.5)
                    e_vert_p = np.maximum(maps["sx_clean"], maps["r_rim"] * 1.5)
                    pad_x_p = max(8, int(bw * 0.06))
                    pad_y_p = max(6, int(bh * 0.12))
                    plaque_specs = [
                        (by1, min(by2, by1 + 14), bx1 + pad_x_p, bx2 - pad_x_p, e_horiz_p, 1),
                        (max(by1, by2 - 14), by2, bx1 + pad_x_p, bx2 - pad_x_p, e_horiz_p, 1),
                        (by1 + pad_y_p, by2 - pad_y_p, bx1, min(bx2, bx1 + 16), e_vert_p, 0),
                        (by1 + pad_y_p, by2 - pad_y_p, max(bx1, bx2 - 16), bx2, e_vert_p, 0),
                    ]
                    plaque_hits = 0
                    for fy1, fy2, fx1, fx2, emap_p, axis_p in plaque_specs:
                        if fy2 <= fy1 + 2 or fx2 <= fx1 + 2:
                            continue
                        band_lab_p = np.median(lab[fy1:fy2, fx1:fx2].reshape(-1, 3), axis=0)
                        de_p = float(np.linalg.norm(band_lab_p - core_lab_p))
                        eb_p = emap_p[fy1:fy2, fx1:fx2]
                        max_cov_p = float(np.max(np.mean((eb_p >= 22.0).astype(np.float32), axis=axis_p)))
                        if de_p >= 20.0 and max_cov_p >= 0.50:
                            plaque_hits += 1
                    if plaque_hits >= 3:
                        is_framed_plaque = True

        return {
            "kind": "ui_glass_bar",
            "semantic_type": "ui_glass_bar",
            "level": 3,
            "bbox": [bx, by, bw, bh],
            "attrs": {
                "text_indices": cluster["text_indices"],
                "material": "frosted_glass",
                "grid_group": None,
                "pointer_dir": None,
                "rim_score": rim_score,
                "is_framed_plaque": is_framed_plaque,
                **geom_attrs,
            },
        }

    # 2-A) [v7.2 -> v7.3] 하단 4변 원목/메탈 액자 배너 판별 게이트 (ui_ribbon 분기 직전):
    #      내부 종이 경계(inner_bbox) 바깥 d ∈ [6, 18]px에서 4변 중 3변 이상이
    #      이질적인 외곽 프레임 띠(ΔE(frame_band, paper) >= 22.0) + 직선 에지 커버리지 >= 0.55이면
    #      톱니 종이 리본(ui_ribbon)이 아닌 framed_banner 3D 액자 타일(ui_tile_3d)로 분류한다.
    if (
        cy_ratio > 0.72
        and aspect >= 2.5
        and bw >= int(w * 0.36)
        and abs(cx_ratio - 0.50) < 0.16
        and med_s < 145.0
        and med_l > 105.0
    ):
        ibx, iby, ibw, ibh = snap.get("inner_bbox") or [bx, by, bw, bh]
        ix1_f, iy1_f = max(0, int(ibx)), max(0, int(iby))
        ix2_f, iy2_f = min(w, int(ibx + ibw)), min(h, int(iby + ibh))
        in_y1_f, in_y2_f = min(iy2_f - 1, iy1_f + 4), max(iy1_f + 1, iy2_f - 4)
        in_x1_f, in_x2_f = min(ix2_f - 1, ix1_f + 4), max(ix1_f + 1, ix2_f - 4)
        nt_paper = text_mask_u8[in_y1_f:in_y2_f, in_x1_f:in_x2_f] < 127
        if int(nt_paper.sum()) >= 30:
            paper_lab = np.median(lab[in_y1_f:in_y2_f, in_x1_f:in_x2_f][nt_paper], axis=0)
            e_horiz_f = np.maximum(maps["sy_clean"], maps["r_rim"] * 1.5)
            e_vert_f = np.maximum(maps["sx_clean"], maps["r_rim"] * 1.5)
            pad_x_f = max(8, int((ix2_f - ix1_f) * 0.06))
            pad_y_f = max(6, int((iy2_f - iy1_f) * 0.12))
            frame_sides_specs = [
                (max(0, iy1_f - 18), max(0, iy1_f - 6), ix1_f + pad_x_f, ix2_f - pad_x_f, e_horiz_f, 1),
                (min(h, iy2_f + 6), min(h, iy2_f + 18), ix1_f + pad_x_f, ix2_f - pad_x_f, e_horiz_f, 1),
                (iy1_f + pad_y_f, iy2_f - pad_y_f, max(0, ix1_f - 18), max(0, ix1_f - 6), e_vert_f, 0),
                (iy1_f + pad_y_f, iy2_f - pad_y_f, min(w, ix2_f + 6), min(w, ix2_f + 18), e_vert_f, 0),
            ]
            framed_side_hits = 0
            for fy1, fy2, fx1, fx2, emap_f, axis_f in frame_sides_specs:
                if fy2 <= fy1 + 2 or fx2 <= fx1 + 2:
                    continue
                band_lab_f = np.median(lab[fy1:fy2, fx1:fx2].reshape(-1, 3), axis=0)
                de_fp = float(np.linalg.norm(band_lab_f - paper_lab))
                eb_f = emap_f[fy1:fy2, fx1:fx2]
                max_cov_f = float(np.max(np.mean((eb_f >= 24.0).astype(np.float32), axis=axis_f)))
                if de_fp >= 22.0 and max_cov_f >= 0.55:
                    framed_side_hits += 1

            if framed_side_hits < 3:
                # 2차 검증: bbox 자체가 이미 외곽 원목 액자까지 포괄한 경우, 내부 14px 외곽 프레임 띠 vs 중앙 크림 코어 비교
                cx1_i = bx1 + max(16, int(bw * 0.08))
                cx2_i = bx2 - max(16, int(bw * 0.08))
                cy1_i = by1 + max(14, int(bh * 0.22))
                cy2_i = by2 - max(14, int(bh * 0.22))
                if cx2_i > cx1_i + 20 and cy2_i > cy1_i + 12:
                    nt_c = text_mask_u8[cy1_i:cy2_i, cx1_i:cx2_i] < 127
                    if int(nt_c.sum()) >= 30:
                        core_lab_f = np.median(lab[cy1_i:cy2_i, cx1_i:cx2_i][nt_c], axis=0)
                        in_frame_specs = [
                            (by1, min(by2, by1 + 14), bx1 + pad_x_f, bx2 - pad_x_f, e_horiz_f, 1),
                            (max(by1, by2 - 14), by2, bx1 + pad_x_f, bx2 - pad_x_f, e_horiz_f, 1),
                            (by1 + pad_y_f, by2 - pad_y_f, bx1, min(bx2, bx1 + 16), e_vert_f, 0),
                            (by1 + pad_y_f, by2 - pad_y_f, max(bx1, bx2 - 16), bx2, e_vert_f, 0),
                        ]
                        in_hits = 0
                        for fy1, fy2, fx1, fx2, emap_f, axis_f in in_frame_specs:
                            if fy2 <= fy1 + 2 or fx2 <= fx1 + 2:
                                continue
                            band_lab_f = np.median(lab[fy1:fy2, fx1:fx2].reshape(-1, 3), axis=0)
                            de_fp = float(np.linalg.norm(band_lab_f - core_lab_f))
                            eb_f = emap_f[fy1:fy2, fx1:fx2]
                            max_cov_f = float(np.max(np.mean((eb_f >= 22.0).astype(np.float32), axis=axis_f)))
                            if de_fp >= 22.0 and max_cov_f >= 0.50:
                                in_hits += 1
                        framed_side_hits = max(framed_side_hits, in_hits)

            if framed_side_hits >= 3:
                return {
                    "kind": "ui_tile_3d",
                    "semantic_type": "ui_tile_3d",
                    "level": 2,
                    "bbox": [int(bx1), int(by1), int(bx2 - bx1), int(by2 - by1)],
                    "attrs": {
                        "text_indices": cluster["text_indices"],
                        "material": "framed_banner",
                        "grid_group": None,
                        "pointer_dir": None,
                        "grid_row": None,
                        "grid_col": None,
                        "is_amodal_interpolated": False,
                        "framed_sides": framed_side_hits,
                        "med_sat": round(med_s, 1),
                        "med_L": round(med_l, 1),
                        "std_L": round(std_l, 1),
                        "rim_score": rim_score,
                        "rim_min": rim_min,
                        **geom_attrs,
                    },
                }

    # 2-B) ui_ribbon: 하단(cy > 0.72H) 중앙 가로 저채도 톱니/물결 종이 리본 (w/h >= 2.5, 폭 >= 0.36W)
    if (
        cy_ratio > 0.72
        and aspect >= 2.5
        and bw >= int(w * 0.36)
        and abs(cx_ratio - 0.50) < 0.16
        and med_s < 85.0
        and med_l > 120.0
    ):
        # 좌우 끝단 톱니/배너 여유 탐색 확장
        rx1, rx2 = bx1, bx2
        de_h = maps["de_h"]
        for dx in range(1, min(42, bx1)):
            if float(np.median(de_h[by1 + 6 : by2 - 6, bx1 - dx])) > 14.0:
                rx1 = bx1 - dx
        for dx in range(1, min(42, w - bx2)):
            if float(np.median(de_h[by1 + 6 : by2 - 6, bx2 + dx - 1])) > 14.0:
                rx2 = bx2 + dx
        return {
            "kind": "ui_ribbon",
            "semantic_type": "ui_ribbon",
            "level": 3,
            "bbox": [int(rx1), int(by1), int(rx2 - rx1), int(by2 - by1)],
            "attrs": {
                "text_indices": cluster["text_indices"],
                "material": "paper_ribbon",
                "grid_group": None,
                "pointer_dir": None,
                "med_sat": round(med_s, 1),
                "med_L": round(med_l, 1),
                **geom_attrs,
            },
        }

    # 3) ui_speech_bubble: 4변 균일 밝은 유리 림 + 저채도 반투명 본체
    #    [v7.3] 하단 3D 입체 베벨 두께 띠가 감지된 불투명 3D 타일은 말풍선 진입 원천 차단
    has_3d_bevel = _has_3d_bottom_bevel(
        bx1, by1, bx2, by2, maps, text_mask_u8, h, w, rim_min=rim_min
    )
    #    (밝은 스탠드 조명 인근 백색 반투명 말풍선은 본체 휘도가 매우 높아(med_l >= 195)
    #     림 대비가 다소 완만할 수 있으므로 완화된 림 기준을 병행한다.)
    is_frosted_body = (not has_3d_bevel) and (
        (
            rim_score >= 19.5
            and rim_min >= 12.0
            and med_s < 75.0
            and med_l >= 120.0
            and bh >= 58
        )
        or (
            rim_score >= 15.5
            and rim_min >= 6.0
            and med_s < 75.0
            and med_l >= 195.0
            and bh >= 58
        )
    )
    # [v7.1 -> v7.3] 따뜻한 원목 배경 투과 말풍선 분기 (s04 A/B등급 등)
    # - tail_score == 0.0인데 rim_score >= 12.0만으로 승격하는 지름길 차단
    # - 반드시 (not has_3d_bevel) AND (warm_tail_res[2] >= 18.0 OR (rim_min >= 8.0 and std_L < 22.0))
    is_warm_wood_bubble = False
    warm_tail_res: tuple[str | None, list[int], float] | None = None
    if (
        (not has_3d_bevel)
        and (not is_frosted_body)
        and (med_l >= 165.0 and med_s < 130.0 and bh >= 52)
    ):
        warm_tail_res = _detect_speech_bubble_tail(
            [bx, by, bw, bh], maps, text_mask_u8, h, w
        )
        if warm_tail_res[2] >= 18.0 or (rim_score >= 12.0 and rim_min >= 8.0 and std_l < 22.0):
            is_warm_wood_bubble = True

    if is_frosted_body or is_warm_wood_bubble:
        if warm_tail_res is not None:
            tail_dir, ext_bbox, tail_score = warm_tail_res
        else:
            tail_dir, ext_bbox, tail_score = _detect_speech_bubble_tail(
                [bx, by, bw, bh], maps, text_mask_u8, h, w
            )
        return {
            "kind": "ui_speech_bubble",
            "semantic_type": "ui_speech_bubble",
            "level": 3,
            "bbox": ext_bbox,
            "attrs": {
                "text_indices": cluster["text_indices"],
                "material": "frosted_glass",
                "grid_group": None,
                "pointer_dir": tail_dir,
                "body_bbox": [bx, by, bw, bh],
                "med_sat": round(med_s, 1),
                "med_L": round(med_l, 1),
                "std_L": round(std_l, 1),
                "rim_score": rim_score,
                "rim_min": rim_min,
                "tail_score": tail_score,
                **geom_attrs,
            },
        }

    # 4) ui_tile_3d: 3D 입체 사각 타일 / 소형 라벨 타일
    # [v7.2] 소형 단독 건물/도로 위 간판(예: s04 건물 위 라벨) 가짜 ui_tile_3d 승격 차단:
    #        bh < 46이고 4변 3D 베벨/림이 뚜렷하지 않으면(rim_min < 6.0) 디오라마 내부로 유지한다.
    #        (s02, s03의 3D 격자 타일은 bh >= 50이거나 뚜렷한 4변 3D 림 rim_min >= 11 이상이므로 보존)
    if (
        bh < 46
        and geom_type not in ("diamond", "rotated_rect_or_quad")
        and rim_min < 6.0
        and (border_sides < 3 or area_ratio < 0.008)
    ):
        return None

    # 마름모/회전 사변형은 추출기 Stage C가 하향 빗변 베벨을 직접 확장하므로 하드 패딩(+6) 생략!
    bevel_y2 = by2 if geom_type in ("diamond", "rotated_rect_or_quad") else min(h, by2 + 6)
    return {
        "kind": "ui_tile_3d",
        "semantic_type": "ui_tile_3d",
        "level": 2,
        "bbox": [int(bx1), int(by1), int(bx2 - bx1), int(bevel_y2 - by1)],
        "attrs": {
            "text_indices": cluster["text_indices"],
            "material": "matte_tile",
            "grid_group": None,
            "pointer_dir": None,
            "grid_row": None,
            "grid_col": None,
            "is_amodal_interpolated": False,
            "has_3d_bevel": has_3d_bevel,
            "med_sat": round(med_s, 1),
            "med_L": round(med_l, 1),
            "std_L": round(std_l, 1),
            "rim_score": rim_score,
            "rim_min": rim_min,
            **geom_attrs,
        },
    }


def _align_tile_grids_and_amodal_restore(
    tile_nodes: list[dict[str, Any]],
    maps: dict[str, np.ndarray],
    text_mask_u8: np.ndarray,
    h: int,
    w: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """ui_tile_3d 노드들을 동일 행/열 격자로 정합하고, 가려진 타일 bbox를 형제 타일 추세로 보간 복원한다.

    Returns:
        (grid_groups, grid_edges, occluded_tile_hints)
    """
    if len(tile_nodes) < 2:
        return [], [], []

    # 1) 행(row) 클러스터링: 중심 y 근접성 기준
    sorted_by_y = sorted(tile_nodes, key=lambda n: n["bbox"][1] + n["bbox"][3] * 0.5)
    rows: list[list[dict[str, Any]]] = []
    for node in sorted_by_y:
        cy = node["bbox"][1] + node["bbox"][3] * 0.5
        bh = node["bbox"][3]
        placed = False
        for row in rows:
            ref_cy = float(np.mean([r["bbox"][1] + r["bbox"][3] * 0.5 for r in row]))
            ref_h = float(np.mean([r["bbox"][3] for r in row]))
            if abs(cy - ref_cy) <= max(24.0, 0.58 * min(bh, ref_h)):
                row.append(node)
                placed = True
                break
        if not placed:
            rows.append([node])

    # 각 행 내부를 좌->우(x1) 정렬
    for row in rows:
        row.sort(key=lambda n: n["bbox"][0])

    # 격자 조건: 2개 이상 행이 존재하거나 한 행에 2개 이상 타일이 존재
    multi_rows = [r for r in rows if len(r) >= 2]
    if not multi_rows and len(rows) < 2:
        return [], [], []

    # 열(col) 인덱스 부여: 가장 타일이 많은 행의 중심 x를 기준으로 열 매칭
    # [v7.1] 격자 열 정렬 수평 게이트: 중심/좌변 오프셋 초과 시 동일 열 병합 금지
    def _same_col_horiz_ok(box_a: list[int], box_b: list[int]) -> bool:
        x1_a, w_a = float(box_a[0]), float(max(1, box_a[2]))
        x1_b, w_b = float(box_b[0]), float(max(1, box_b[2]))
        cx_a = x1_a + 0.5 * w_a
        cx_b = x1_b + 0.5 * w_b
        min_w = min(w_a, w_b)
        return (
            abs(cx_a - cx_b) <= max(32.0, 0.25 * min_w)
            and abs(x1_a - x1_b) <= max(40.0, 0.30 * min_w)
        )

    max_cols = max(len(r) for r in rows)
    ref_row = max(rows, key=len)
    col_centers = [n["bbox"][0] + n["bbox"][2] * 0.5 for n in ref_row]

    grid_edges: list[dict[str, Any]] = []
    cols_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    next_col_idx = max_cols

    for r_idx, row in enumerate(rows):
        used_cols: set[int] = set()
        for c_pos, node in enumerate(row):
            if row is ref_row:
                c_idx = c_pos
            else:
                ncx = node["bbox"][0] + node["bbox"][2] * 0.5
                cand_cols = [
                    c
                    for c in range(max_cols)
                    if c not in used_cols
                    and _same_col_horiz_ok(node["bbox"], ref_row[c]["bbox"])
                ]
                if cand_cols:
                    c_idx = min(cand_cols, key=lambda c: abs(ncx - col_centers[c]))
                    if cols_map[c_idx] and not all(
                        _same_col_horiz_ok(node["bbox"], prev["bbox"])
                        for prev in cols_map[c_idx]
                    ):
                        c_idx = next_col_idx
                        next_col_idx += 1
                else:
                    c_idx = next_col_idx
                    next_col_idx += 1
            used_cols.add(c_idx)
            node["attrs"]["grid_group"] = 0
            node["attrs"]["grid_row"] = r_idx
            node["attrs"]["grid_col"] = c_idx
            cols_map[c_idx].append(node)

    # 동일 행 인접 ALIGNED_GRID 엣지
    for r_idx, row in enumerate(rows):
        for i in range(len(row) - 1):
            grid_edges.append(
                {
                    "type": "ALIGNED_GRID",
                    "src": row[i]["id"],
                    "dst": row[i + 1]["id"],
                    "axis": "row",
                    "row": r_idx,
                }
            )

    # 동일 열 인접 ALIGNED_GRID 엣지
    for c_idx, col_nodes in cols_map.items():
        col_nodes.sort(key=lambda n: n["bbox"][1])
        for i in range(len(col_nodes) - 1):
            grid_edges.append(
                {
                    "type": "ALIGNED_GRID",
                    "src": col_nodes[i]["id"],
                    "dst": col_nodes[i + 1]["id"],
                    "axis": "col",
                    "col": c_idx,
                }
            )

    # 2) 형제 타일 격자 정합 기반 가려진 타일 BBox 보간 복원 + 가림 힌트 생성
    occluded_hints: list[dict[str, Any]] = []
    lab = maps["lab"]

    # 같은 행의 대표 높이/y1/y2로 행 정합 + 같은 열의 너비/우측 끝 추세 비교
    for c_idx, col_nodes in cols_map.items():
        if len(col_nodes) < 2:
            continue
        # [v5.2.3] 실제로 같은 세로 격자 열을 이루는 타일끼리만 보간
        # (상단 소형 명판 245px와 하단 전폭 배너 1093px가 같은 열로 묶여 과확장되는 버그 원천 차단)
        widths = [n["bbox"][2] for n in col_nodes]
        heights = [n["bbox"][3] for n in col_nodes]
        if max(widths) > min(widths) * 1.95:
            continue
        ys_sorted = sorted(col_nodes, key=lambda n: n["bbox"][1])
        max_v_gap = max(
            ys_sorted[k + 1]["bbox"][1] - (ys_sorted[k]["bbox"][1] + ys_sorted[k]["bbox"][3])
            for k in range(len(ys_sorted) - 1)
        )
        if max_v_gap > max(150, int(np.median(heights) * 2.4)):
            continue
        med_w = float(np.median(widths))
        med_h = float(np.median(heights))

        # 열 내 형제 타일들의 너비/높이 추세 비교 (좌측 소형 라벨 타일은 같은 열끼리만 비교!)
        for node in col_nodes:
            bx, by, bw, bh = node["bbox"]
            bx1, by1, bx2, by2 = bx, by, bx + bw, by + bh

            target_x1, target_x2 = bx1, bx2
            target_y1, target_y2 = by1, by2
            interpolated = False

            # 같은 열 형제 높이 중앙값과 비교: 현재 높이가 82% 미만으로 축소되었을 때만 보간
            if bh < med_h * 0.82:
                diff_h = int(round(med_h - bh))
                target_y2 = min(h, by2 + diff_h)
                interpolated = True

            # 같은 열 형제 너비 중앙값과 비교: 현재 너비가 86% 미만이면 원근 보간 확장
            if bw < med_w * 0.86:
                diff = int(round(med_w - bw))
                sib_x1 = float(np.median([n["bbox"][0] for n in col_nodes if n["id"] != node["id"]]))
                sib_x2 = float(np.median([n["bbox"][0] + n["bbox"][2] for n in col_nodes if n["id"] != node["id"]]))
                if (sib_x2 - bx2) > (bx1 - sib_x1):
                    target_x2 = min(w, bx2 + diff)
                else:
                    target_x1 = max(0, bx1 - diff)
                interpolated = True

            # 모서리 가림(Occlusion) 시각 검사:
            # 둥근 코너/3D 베벨 그림자 오탐을 배제하기 위해 상단면 안쪽(6px inset) 4모서리에서
            # 타일 중앙 대표색 대비 고대비(ΔE > 32) + 강한 에지(edge_mag > 35) 침범이 있는 경우만 판정
            cx1, cy1 = bx1 + max(6, bw // 4), by1 + max(6, bh // 4)
            cx2, cy2 = bx2 - max(6, bw // 4), by2 - max(10, bh // 3)
            center_non_t = text_mask_u8[cy1:cy2, cx1:cx2] < 127
            occluded_corners: list[str] = []
            if int(center_non_t.sum()) >= 30 and bw >= 180:
                tile_lab = np.median(lab[cy1:cy2, cx1:cx2][center_non_t], axis=0)
                em_map = np.hypot(maps["sx"], maps["sy"])
                cw_c = max(18, int(bw * 0.18))
                ch_c = max(14, int(bh * 0.30))
                inset = 6
                corners = {
                    "top_left": (bx1 + inset, by1 + inset, bx1 + inset + cw_c, by1 + inset + ch_c),
                    "top_right": (bx2 - inset - cw_c, by1 + inset, bx2 - inset, by1 + inset + ch_c),
                    "bottom_left": (bx1 + inset, by2 - 12 - ch_c, bx1 + inset + cw_c, by2 - 12),
                    "bottom_right": (bx2 - inset - cw_c, by2 - 12 - ch_c, bx2 - inset, by2 - 12),
                }
                for cname, (ux1, uy1, ux2, uy2) in corners.items():
                    ux1, uy1 = max(0, ux1), max(0, uy1)
                    ux2, uy2 = min(w, ux2), min(h, uy2)
                    if ux2 <= ux1 + 6 or uy2 <= uy1 + 6:
                        continue
                    c_non_t = text_mask_u8[uy1:uy2, ux1:ux2] < 127
                    if int(c_non_t.sum()) < 25:
                        continue
                    c_de = np.linalg.norm(
                        lab[uy1:uy2, ux1:ux2] - tile_lab[None, None, :], axis=2
                    )
                    c_em = em_map[uy1:uy2, ux1:ux2]
                    intrusion_ratio = float(((c_de > 32.0) & (c_em > 28.0))[c_non_t].mean())
                    if intrusion_ratio >= 0.14:
                        occluded_corners.append(cname)

            if interpolated:
                node["bbox"] = [
                    int(target_x1),
                    int(target_y1),
                    int(target_x2 - target_x1),
                    int(target_y2 - target_y1),
                ]
                node["attrs"]["is_amodal_interpolated"] = True

            if occluded_corners or interpolated:
                node["attrs"]["occluded_corners"] = occluded_corners
                occluded_hints.append(
                    {
                        "tile_id": node["id"],
                        "occluded_corners": occluded_corners,
                        "interpolated": interpolated,
                    }
                )

    grid_groups = [
        {
            "id": 0,
            "rows": len(rows),
            "cols": max_cols,
            "node_ids": [n["id"] for r in rows for n in r],
        }
    ]
    return grid_groups, grid_edges, occluded_hints


def _detect_connector_arrows(
    tile_nodes: list[dict[str, Any]],
    diorama_props: list[dict[str, Any]],
    maps: dict[str, np.ndarray],
    h: int,
    w: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """인접 ui_tile_3d 쌍 또는 중앙 diorama_prop 쌍 사이의 화살표/연결 막대 노드를 탐지한다.

    - Case 1: 동일 행(y-overlap >= 50%)의 인접 ui_tile_3d 쌍 사이 갭(40~160px+)에서 화살표 탐지.
      동일 갭 열(column)에서 1개 이상의 화살표가 확정되고 나머지 행의 갭에도 유의미한
      에지/색차가 존재하면 형제 화살표(sibling arrow)로 일관되게 등록한다.
    - Case 2: 타일이 없는 3D 조형물(diorama_prop) 간 연결 막대 탐지.
    """
    connectors: list[dict[str, Any]] = []
    conn_edges: list[dict[str, Any]] = []
    lab = maps["lab"]
    sx = maps["sx"]
    sy = maps["sy"]
    edge_mag = np.hypot(sx, sy)

    # Case 1: 동일 행의 인접 ui_tile_3d 쌍 사이 수평 갭(예: slide_003 중앙 화살표 3개)
    by_row: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for n in tile_nodes:
        r = n["attrs"].get("grid_row")
        if r is not None:
            by_row[int(r)].append(n)

    max_gap_w = max(160, int(w * 0.16))
    # 동일 갭 열(col_pair)별 1차 탐지 결과 및 미탐지 후보 보관
    col_detected: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    col_missed: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)

    for r_idx in sorted(by_row.keys()):
        row = sorted(by_row[r_idx], key=lambda n: n["bbox"][0])
        for i in range(len(row) - 1):
            a, b = row[i], row[i + 1]
            ax1, ay1, ax2, ay2 = _bbox_xywh_to_xyxy(a["bbox"])
            bx1, by1, bx2, by2 = _bbox_xywh_to_xyxy(b["bbox"])

            # 동일 행 y-overlap >= 50% 검증
            ov_y = max(0, min(ay2, by2) - max(ay1, by1))
            min_h = max(1, min(ay2 - ay1, by2 - by1))
            if (ov_y / float(min_h)) < 0.50:
                continue

            gap_w = bx1 - ax2
            if gap_w < 40 or gap_w > max_gap_w:
                continue

            # 두 타일의 수직 교집합 구간을 우선 사용해 인접 행 경계선/홈 침범 방지
            iy1 = max(ay1, by1)
            iy2 = min(ay2, by2)
            if (iy2 - iy1) >= 24:
                gy1 = max(0, iy1 + 4)
                gy2 = min(h, iy2 - 4)
            else:
                gy1 = max(0, min(ay1, by1) + 4)
                gy2 = min(h, max(ay2, by2) - 4)
            gx1 = max(0, ax2 + 2)
            gx2 = min(w, bx1 - 2)
            if gy2 <= gy1 + 14 or gx2 <= gx1 + 16:
                continue

            col_a = a["attrs"].get("grid_col")
            col_b = b["attrs"].get("grid_col")
            if col_a is not None and col_b is not None:
                col_key = (int(col_a), int(col_b))
            else:
                col_key = (int(round((ax2 + bx1) * 0.5 / 80.0)), -1)

            # 열별(column-wise) 상/하단 가장자리 색을 배경 기준색으로 삼아
            # 좌/우 재질이 다른 바닥(예: 콘크리트|원목 경계)에서도 중앙 화살표만 정확히 분리
            roi_lab = lab[gy1:gy2, gx1:gx2]
            roi_em = edge_mag[gy1:gy2, gx1:gx2]
            gh = gy2 - gy1
            gw = gx2 - gx1
            band_h = max(3, min(8, gh // 6))
            col_top_ref = np.median(roi_lab[:band_h, :, :], axis=0)   # (gw, 3)
            col_bot_ref = np.median(roi_lab[-band_h:, :, :], axis=0)  # (gw, 3)
            de_top = np.linalg.norm(roi_lab - col_top_ref[None, :, :], axis=2)
            de_bot = np.linalg.norm(roi_lab - col_bot_ref[None, :, :], axis=2)
            de_bg = np.minimum(de_top, de_bot)

            fg = ((de_bg > 15.0) | ((roi_em > 48.0) & (de_bg > 7.0))).astype(np.uint8) * 255
            # 수평 화살표 본체를 연결하되 위/아래 수평 홈 선과의 수직 결합을 억제하는 (7, 5) 커널
            fg = cv2.morphologyEx(
                fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5))
            )
            fg = cv2.morphologyEx(
                fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            )

            num, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)

            # 중앙 수직 대역에 걸쳐 있고 수평으로 긴(arrow 형태) 최대 성분 선택
            best_cid = -1
            best_area = 0
            for cid in range(1, num):
                area = int(stats[cid, cv2.CC_STAT_AREA])
                cw = int(stats[cid, cv2.CC_STAT_WIDTH])
                ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
                ctop = int(stats[cid, cv2.CC_STAT_TOP])
                ccy = ctop + ch * 0.5
                # 화살표는 갭 중앙부에 위치하며, 갭 너비의 45% 이상을 가로지름 (세로로 바닥을 뚫지 않음)
                if (
                    area >= 400
                    and cw >= int(gw * 0.45)
                    and ch >= 14
                    and ch <= int(gh * 0.94)
                    and (gh * 0.22 <= ccy <= gh * 0.78)
                ):
                    if area > best_area:
                        best_area = area
                        best_cid = cid

            detected_bbox: list[int] | None = None
            if best_cid >= 0:
                # 에지 밀도 및 수평성(가로/세로 비율) 검증 (단순 세로 바닥 경계선 오탐 차단)
                comp = labels == best_cid
                comp_w = int(stats[best_cid, cv2.CC_STAT_WIDTH])
                comp_h = int(stats[best_cid, cv2.CC_STAT_HEIGHT])
                if (comp_w / max(1.0, float(comp_h))) >= 0.75 and float(
                    (roi_em[comp] > 28.0).mean()
                ) >= 0.14:
                    cx1 = gx1 + int(stats[best_cid, cv2.CC_STAT_LEFT])
                    cy1 = gy1 + int(stats[best_cid, cv2.CC_STAT_TOP])
                    cw = int(stats[best_cid, cv2.CC_STAT_WIDTH])
                    ch = int(stats[best_cid, cv2.CC_STAT_HEIGHT])
                    pad = 4
                    nx1, ny1 = max(0, cx1 - pad), max(0, cy1 - pad)
                    nx2, ny2 = min(w, cx1 + cw + pad), min(h, cy1 + ch + pad)
                    detected_bbox = [int(nx1), int(ny1), int(nx2 - nx1), int(ny2 - ny1)]

            if detected_bbox is not None:
                col_detected[col_key].append(
                    {
                        "row": r_idx,
                        "a": a,
                        "b": b,
                        "bbox": detected_bbox,
                        "gx1": gx1,
                        "gy1": gy1,
                        "gx2": gx2,
                        "gy2": gy2,
                        "sibling_inferred": False,
                    }
                )
            else:
                col_missed[col_key].append(
                    {
                        "row": r_idx,
                        "a": a,
                        "b": b,
                        "ax2": ax2,
                        "bx1": bx1,
                        "gx1": gx1,
                        "gy1": gy1,
                        "gx2": gx2,
                        "gy2": gy2,
                        "gap_w": gap_w,
                        "de_bg": de_bg,
                        "roi_em": roi_em,
                        "fg": fg,
                    }
                )

    # 2차: 동일 갭 열(column)에서 1개 이상의 화살표가 확정되었을 때,
    # 나머지 행의 갭에도 유의미한 에지/색차가 존재하면 형제 화살표로 일관되게 등록
    all_row_arrows: list[dict[str, Any]] = []
    for col_key, det_list in col_detected.items():
        all_row_arrows.extend(det_list)
        missed_list = col_missed.get(col_key, [])
        if not det_list or not missed_list:
            continue

        ref_x1 = int(round(float(np.median([d["bbox"][0] for d in det_list]))))
        ref_x2 = int(round(float(np.median([d["bbox"][0] + d["bbox"][2] for d in det_list]))))
        ref_h = int(round(float(np.median([d["bbox"][3] for d in det_list]))))
        ref_rel_cy = float(
            np.median(
                [
                    (d["bbox"][1] + d["bbox"][3] * 0.5 - d["gy1"])
                    / max(1.0, float(d["gy2"] - d["gy1"]))
                    for d in det_list
                ]
            )
        )

        for m in missed_list:
            gx1, gy1, gx2, gy2 = m["gx1"], m["gy1"], m["gx2"], m["gy2"]
            gh = gy2 - gy1
            de_bg = m["de_bg"]
            roi_em = m["roi_em"]

            # 중앙 수직 대역(상/하 12% 제외)에서 유의미한 에지/색차 존재 검증
            my1 = max(0, int(gh * 0.12))
            my2 = min(gh, max(my1 + 8, int(gh * 0.88)))
            mid_em = roi_em[my1:my2, :]
            mid_de = de_bg[my1:my2, :]
            em_ratio = float((mid_em > 28.0).mean()) if mid_em.size > 0 else 0.0
            de_p85 = float(np.percentile(mid_de, 85)) if mid_de.size > 0 else 0.0
            de_max = float(mid_de.max()) if mid_de.size > 0 else 0.0

            if em_ratio < 0.14 or (de_p85 < 12.0 and de_max < 22.0):
                continue

            # 수평 범위: 현재 갭과 형제 화살표 x 범위를 정합 (좌측 타일 과도 침범 제한)
            max_left_ext = max(48, int(m["gap_w"] * 0.70))
            nx1 = max(0, max(m["ax2"] - max_left_ext, min(m["ax2"] - 2, ref_x1)))
            nx2 = min(w, min(m["bx1"] + 20, max(m["bx1"] + 2, ref_x2)))
            if nx2 <= nx1 + 24:
                nx1, nx2 = max(0, gx1 - 4), min(w, gx2 + 4)

            # 수직 범위: 현재 갭 중앙부 fg 활성 행 우선, 과확장 시 형제 높이/상대중심으로 스냅
            fg_mid = m["fg"][my1:my2, :]
            row_fg_cov = np.mean(fg_mid > 0, axis=1) if fg_mid.size > 0 else np.array([])
            active_rows = np.where(row_fg_cov >= 0.35)[0]
            est_h = max(24, min(gh, ref_h))
            if len(active_rows) >= 10:
                ry_a = gy1 + my1 + int(active_rows[0])
                ry_b = gy1 + my1 + int(active_rows[-1]) + 1
                act_h = ry_b - ry_a
                if 20 <= act_h <= int(gh * 0.88):
                    ny1 = max(0, ry_a - 4)
                    ny2 = min(h, ry_b + 4)
                else:
                    mid_y = gy1 + ref_rel_cy * gh
                    ny1 = max(0, int(round(mid_y - est_h * 0.5)))
                    ny2 = min(h, int(round(mid_y + est_h * 0.5)))
            else:
                mid_y = gy1 + ref_rel_cy * gh
                ny1 = max(0, int(round(mid_y - est_h * 0.5)))
                ny2 = min(h, int(round(mid_y + est_h * 0.5)))

            all_row_arrows.append(
                {
                    "row": m["row"],
                    "a": m["a"],
                    "b": m["b"],
                    "bbox": [int(nx1), int(ny1), int(nx2 - nx1), int(ny2 - ny1)],
                    "sibling_inferred": True,
                }
            )

    # 행 순서 -> 좌->우 순서로 결정론적 정렬 후 노드 및 CONNECTS 엣지 등록
    all_row_arrows.sort(key=lambda d: (d["row"], d["bbox"][0]))
    for item in all_row_arrows:
        a, b = item["a"], item["b"]
        cid_str = f"n_connector_arrow_{len(connectors)}"
        attrs: dict[str, Any] = {
            "subtype": "arrow",
            "direction": "right",
            "src_node": a["id"],
            "dst_node": b["id"],
        }
        if item.get("sibling_inferred"):
            attrs["sibling_inferred"] = True
        connectors.append(
            {
                "id": cid_str,
                "kind": "connector_arrow",
                "semantic_type": "connector_arrow",
                "level": 2,
                "bbox": item["bbox"],
                "attrs": attrs,
            }
        )
        conn_edges.append(
            {
                "type": "CONNECTS",
                "src": cid_str,
                "dst": a["id"],
                "role": "from",
            }
        )
        conn_edges.append(
            {
                "type": "CONNECTS",
                "src": cid_str,
                "dst": b["id"],
                "role": "to",
            }
        )

    # Case 2: 타일이 없는 3D 조형물(diorama_prop) 간 연결 막대 (예: slide_006 황동 막대)
    if not connectors and len(diorama_props) >= 2:
        for i in range(len(diorama_props)):
            for j in range(i + 1, len(diorama_props)):
                pa, pb = diorama_props[i], diorama_props[j]
                paw, pah = int(pa["bbox"][2]), int(pa["bbox"][3])
                pbw, pbh = int(pb["bbox"][2]), int(pb["bbox"][3])
                # 가로로 긴 파이프/배너형 구조물은 연결 막대로 쪼개지 않고 하나의 연속 구조물로 유지
                if (paw / max(1.0, float(pah))) > 1.85 or (pbw / max(1.0, float(pbh))) > 1.85:
                    continue
                if paw > int(w * 0.28) or pbw > int(w * 0.28):
                    continue
                gap = _bbox_gap_distance(pa["bbox"], pb["bbox"])
                # 이미 맞닿은 연속 구조물(예: 수평 파이프 좌/우 조각)은 연결 막대로 자르지 않음
                if gap < 24 or gap > int(w * 0.14):
                    continue
                ax1, ay1, ax2, ay2 = _bbox_xywh_to_xyxy(pa["bbox"])
                bx1, by1, bx2, by2 = _bbox_xywh_to_xyxy(pb["bbox"])
                acx, acy = (ax1 + ax2) * 0.5, (ay1 + ay2) * 0.5
                bcx, bcy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
                # 두 조형물 중심을 잇는 중간 띠 영역 검사
                mx1 = int(max(0, min(acx, bcx) + abs(bcx - acx) * 0.25))
                mx2 = int(min(w, max(acx, bcx) - abs(bcx - acx) * 0.25))
                my1 = int(max(0, min(acy, bcy) - 22))
                my2 = int(min(h, max(acy, bcy) + 22))
                if mx2 <= mx1 + 36 or my2 <= my1 + 16:
                    continue
                roi_em = edge_mag[my1:my2, mx1:mx2]
                if float((roi_em > 45.0).mean()) >= 0.12:
                    cid_str = f"n_connector_arrow_{len(connectors)}"
                    connectors.append(
                        {
                            "id": cid_str,
                            "kind": "connector_arrow",
                            "semantic_type": "connector_arrow",
                            "level": 2,
                            "bbox": [mx1, my1, mx2 - mx1, my2 - my1],
                            "attrs": {
                                "subtype": "rod",
                                "direction": "diagonal",
                                "src_node": pa["id"],
                                "dst_node": pb["id"],
                            },
                        }
                    )
                    conn_edges.append(
                        {"type": "CONNECTS", "src": cid_str, "dst": pa["id"], "role": "from"}
                    )
                    conn_edges.append(
                        {"type": "CONNECTS", "src": cid_str, "dst": pb["id"], "role": "to"}
                    )

    return connectors, conn_edges


def _detect_margin_ambient_props(
    img_rgb: np.ndarray,
    maps: dict[str, np.ndarray],
    h: int,
    w: int,
    is_dark_flat_bg: bool = False,
    keep_ambient_in_bg: bool = False,
) -> list[dict[str, Any]]:
    """외곽 장식 소품(좌측 화분, 우상단 스탠드 램프, 우측 실타래/도구, 좌하단·우하단 소품)을 탐지한다."""
    ambient: list[dict[str, Any]] = []
    if is_dark_flat_bg:
        return ambient
    keep_flag = bool(keep_ambient_in_bg)
    hsv = maps["hsv"]
    lab = maps["lab"]
    edge_mag = np.hypot(maps["sx"], maps["sy"])

    # 1) 좌측 외곽 화분/식물 (x < 0.15W, y ∈ [0.15H, 0.72H])
    green = _relaxed_green_foliage_mask(img_rgb)
    lx2 = int(w * 0.15)
    ly1, ly2 = int(h * 0.14), int(h * 0.74)
    left_g = green[ly1:ly2, 0:lx2]
    if int(left_g.sum()) >= max(800, int(h * w * 0.0008)):
        ys, xs = np.where(left_g)
        ax1 = 0
        ay1 = max(0, ly1 + int(ys.min()) - 12)
        ax2 = min(int(w * 0.16), int(xs.max()) + 24)
        ay2 = min(int(h * 0.80), ly1 + int(ys.max()) + 85)  # 화분 본체까지 포함
        ambient.append(
            {
                "id": "n_ambient_left",
                "kind": "margin_ambient_prop",
                "semantic_type": "margin_ambient_prop",
                "level": 3,
                "bbox": [int(ax1), int(ay1), int(ax2 - ax1), int(ay2 - ay1)],
                "attrs": {"region": "left_plants", "keep_in_bg": keep_flag},
            }
        )

    # 2) 우상단 스탠드 램프 (x > 0.74W, y < 0.45H): 강한 조명 전구(V > 235) + 램프 갓
    rx1, ry2 = int(w * 0.74), int(h * 0.45)
    bright_bulb = hsv[0:ry2, rx1:w, 2] >= 235
    if int(bright_bulb.sum()) >= max(600, int(h * w * 0.0006)):
        ambient.append(
            {
                "id": "n_ambient_top_right",
                "kind": "margin_ambient_prop",
                "semantic_type": "margin_ambient_prop",
                "level": 3,
                "bbox": [int(rx1), 0, int(w - rx1), int(ry2)],
                "attrs": {"region": "top_right_lamp", "keep_in_bg": keep_flag},
            }
        )

    # 3) 우측 하단 실타래/도구 (x > 0.86W, y ∈ [0.46H, 0.92H])
    tx1, ty1, ty2 = int(w * 0.86), int(h * 0.46), int(h * 0.92)
    tool_em = edge_mag[ty1:ty2, tx1:w]
    if float((tool_em > 35.0).mean()) >= 0.14:
        ambient.append(
            {
                "id": "n_ambient_right",
                "kind": "margin_ambient_prop",
                "semantic_type": "margin_ambient_prop",
                "level": 3,
                "bbox": [int(tx1), int(ty1), int(w - tx1), int(ty2 - ty1)],
                "attrs": {"region": "right_tools", "keep_in_bg": keep_flag},
            }
        )

    # 하단 중앙 기준색 기반 전경/에지 외곽 소품 마스크 (노트·연필·꽃·화분)
    ref_patch = lab[int(h * 0.86) : int(h * 0.97), int(w * 0.30) : int(w * 0.70)].reshape(-1, 3)
    if ref_patch.shape[0] > 0:
        bg_ref_lab = np.median(ref_patch, axis=0)
    else:
        bg_ref_lab = np.median(lab.reshape(-1, 3), axis=0)
    de_desk = np.linalg.norm(lab - bg_ref_lab[None, None, :], axis=2)
    prop_seed = ((edge_mag > 32.0) & (de_desk > 16.0)) | green
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    min_prop_px = max(900, int(h * w * 0.001))

    # 4) 좌하단 외곽 소품 (x < 0.26W, y > 0.72H)
    bl_x2 = int(w * 0.26)
    bl_y1 = int(h * 0.72)
    bl_em_ratio = float((edge_mag[bl_y1:h, 0:bl_x2] > 32.0).mean())
    if bl_em_ratio >= 0.12:
        bl_mask = prop_seed[bl_y1:h, 0:bl_x2].astype(np.uint8) * 255
        bl_mask = cv2.morphologyEx(bl_mask, cv2.MORPH_CLOSE, k_close)
        bl_mask = cv2.morphologyEx(bl_mask, cv2.MORPH_OPEN, k_open)
        if int((bl_mask > 0).sum()) >= min_prop_px:
            ys, xs = np.where(bl_mask > 0)
            ax1 = max(0, int(xs.min()) - 8)
            ay1 = max(bl_y1, bl_y1 + int(ys.min()) - 8)
            ax2 = min(bl_x2, int(xs.max()) + 10)
            ay2 = min(h, bl_y1 + int(ys.max()) + 10)
            if (ax2 - ax1) >= 24 and (ay2 - ay1) >= 24:
                ambient.append(
                    {
                        "id": "n_ambient_bottom_left",
                        "kind": "margin_ambient_prop",
                        "semantic_type": "margin_ambient_prop",
                        "level": 3,
                        "bbox": [int(ax1), int(ay1), int(ax2 - ax1), int(ay2 - ay1)],
                        "attrs": {"region": "bottom_left_props", "keep_in_bg": keep_flag},
                    }
                )

    # 5) 우하단 외곽 소품 (x > 0.74W, y > 0.68H, 워터마크 구역 [0.90H:, 0.84W:] 제외)
    br_x1 = int(w * 0.74)
    br_y1 = int(h * 0.68)
    br_valid = np.ones((h - br_y1, w - br_x1), dtype=bool)
    wm_y0 = max(0, int(h * 0.90) - br_y1)
    wm_x0 = max(0, int(w * 0.84) - br_x1)
    br_valid[wm_y0:, wm_x0:] = False
    br_em_vals = edge_mag[br_y1:h, br_x1:w][br_valid]
    br_em_ratio = float((br_em_vals > 32.0).mean()) if br_em_vals.size > 0 else 0.0
    if br_em_ratio >= 0.12:
        br_mask = (prop_seed[br_y1:h, br_x1:w] & br_valid).astype(np.uint8) * 255
        br_mask = cv2.morphologyEx(br_mask, cv2.MORPH_CLOSE, k_close)
        br_mask = cv2.morphologyEx(br_mask, cv2.MORPH_OPEN, k_open)
        br_mask[~br_valid] = 0
        if int((br_mask > 0).sum()) >= min_prop_px:
            ys, xs = np.where(br_mask > 0)
            ax1 = max(br_x1, br_x1 + int(xs.min()) - 8)
            ay1 = max(br_y1, br_y1 + int(ys.min()) - 8)
            ax2 = min(w, br_x1 + int(xs.max()) + 10)
            ay2 = min(h, br_y1 + int(ys.max()) + 10)
            if (ax2 - ax1) >= 24 and (ay2 - ay1) >= 24:
                ambient.append(
                    {
                        "id": "n_ambient_bottom_right",
                        "kind": "margin_ambient_prop",
                        "semantic_type": "margin_ambient_prop",
                        "level": 3,
                        "bbox": [int(ax1), int(ay1), int(ax2 - ax1), int(ay2 - ay1)],
                        "attrs": {"region": "bottom_right_props", "keep_in_bg": keep_flag},
                    }
                )

    return ambient


def _detect_diorama_base_and_props(
    img_rgb: np.ndarray,
    maps: dict[str, np.ndarray],
    ui_nodes: list[dict[str, Any]],
    ambient_nodes: list[dict[str, Any]],
    fastsam_raw: Any,
    isnet_prob: np.ndarray | None,
    h: int,
    w: int,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """중앙 받침 판(diorama_base) 및 3D 조형물(diorama_prop) 노드를 탐지한다."""
    tile_nodes = [n for n in ui_nodes if n["kind"] == "ui_tile_3d"]
    diorama_base: dict[str, Any] | None = None

    # 1) diorama_base: 3D 타일 그리드가 존재하면 타일 군집을 받치는 중앙 판(콘크리트/원목)을 스냅
    if len(tile_nodes) >= 2:
        tx1 = min(n["bbox"][0] for n in tile_nodes)
        ty1 = min(n["bbox"][1] for n in tile_nodes)
        tx2 = max(n["bbox"][0] + n["bbox"][2] for n in tile_nodes)
        ty2 = max(n["bbox"][1] + n["bbox"][3] for n in tile_nodes)
        # 받침 판은 타일 군집보다 좌/우/상/하로 여유를 가짐
        bx1 = max(int(w * 0.05), tx1 - int(w * 0.045))
        by1 = max(int(h * 0.28), ty1 - int(h * 0.06))
        bx2 = min(int(w * 0.94), tx2 + int(w * 0.045))
        by2 = min(int(h * 0.93), ty2 + int(h * 0.09))
        diorama_base = {
            "id": "n_diorama_base",
            "kind": "diorama_base",
            "semantic_type": "diorama_base",
            "level": 1,
            "bbox": [int(bx1), int(by1), int(bx2 - bx1), int(by2 - by1)],
            "attrs": {"material": "base_slab", "contains_tiles": len(tile_nodes)},
        }

    # 2) diorama_prop: UI 및 외곽 장식 소품을 제외한 중앙 3D 조형물 탐지
    excl_mask = np.zeros((h, w), dtype=bool)
    for n in ui_nodes:
        # ui_tile_3d는 가림 소품이 모서리에 올라올 수 있으므로,
        # 비-타일 UI(glass_bar, speech_bubble, ribbon)만 완전 마스킹하고 타일은 85% 내부만 마스킹
        x1, y1, x2, y2 = _bbox_xywh_to_xyxy(n["bbox"])
        if n["kind"] == "ui_tile_3d":
            px = max(4, (x2 - x1) // 10)
            py = max(4, (y2 - y1) // 6)
            excl_mask[min(h, y1 + py) : max(0, y2 - py), min(w, x1 + px) : max(0, x2 - px)] = True
        else:
            excl_mask[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = True
    for n in ambient_nodes:
        x1, y1, x2, y2 = _bbox_xywh_to_xyxy(n["bbox"])
        excl_mask[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = True

    props: list[dict[str, Any]] = []
    # 중앙 작업 대역
    cx1, cy1, cx2, cy2 = int(w * 0.14), int(h * 0.16), int(w * 0.88), int(h * 0.86)

    if isnet_prob is not None and isnet_prob.shape[:2] == (h, w):
        fg_bin = (isnet_prob > 0.45) & (~excl_mask)
    else:
        # 자체 Lab 대비 + 에지 밀도 기반 중앙 3D 조형물 마스크
        lab = maps["lab"]
        edge_mag = np.hypot(maps["sx"], maps["sy"])
        # 책상 배경 기준색(좌하단/하단 중앙)
        bg_sample = lab[int(h * 0.88) : int(h * 0.96), int(w * 0.15) : int(w * 0.85)].reshape(-1, 3)
        bg_lab = np.median(bg_sample, axis=0)
        de_bg = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)
        fg_bin = ((de_bg > 22.0) & (edge_mag > 28.0)) & (~excl_mask)

    fg_u8 = np.zeros((h, w), dtype=np.uint8)
    fg_u8[cy1:cy2, cx1:cx2] = (fg_bin[cy1:cy2, cx1:cx2]).astype(np.uint8) * 255
    fg_u8 = cv2.morphologyEx(
        fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    )
    fg_u8 = cv2.morphologyEx(
        fg_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )

    num, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    img_area = float(h * w)
    lab_map = maps["lab"]
    try:
        classify_object_geometry, _ = _lazy_geom_helpers()
    except Exception:
        classify_object_geometry = None

    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        area_r = area / img_area
        if area_r < 0.008 or area_r > 0.35:
            continue
        px = int(stats[cid, cv2.CC_STAT_LEFT])
        py = int(stats[cid, cv2.CC_STAT_TOP])
        pw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ph = int(stats[cid, cv2.CC_STAT_HEIGHT])
        p_attrs: dict[str, Any] = {"area_ratio": round(area_r, 4)}

        # 텍스트 없는 마름모/회전 사변형 도형 -> ui_tile_3d 승격 후보 판정
        if classify_object_geometry is not None:
            comp_mask = (labels == cid).astype(np.uint8) * 255
            g_prop = classify_object_geometry(comp_mask)
            g_type = str(g_prop.get("geom_type", "freeform_3d"))
            if g_type in ("diamond", "rotated_rect_or_quad") and float(g_prop.get("iou_quad", 0.0)) >= 0.86:
                comp_lab = lab_map[labels == cid]
                lab_std = float(np.mean(np.std(comp_lab, axis=0))) if comp_lab.size > 0 else 999.0
                if lab_std < 45.0 and g_prop.get("quad_init") is not None:
                    q_np = np.asarray(g_prop["quad_init"], dtype=np.float32).reshape(4, 2)
                    p_attrs["_promote_to_ui_tile"] = True
                    p_attrs["geom_type"] = g_type
                    p_attrs["quad_init"] = [[round(float(qx), 2), round(float(qy), 2)] for qx, qy in q_np]
                    p_attrs["rotation_deg"] = round(float(g_prop.get("angle_deg", 0.0)), 2)
                    p_attrs["lab_std"] = round(lab_std, 2)

        props.append(
            {
                "id": f"n_diorama_prop_{len(props)}",
                "kind": "diorama_prop",
                "semantic_type": "diorama_prop",
                "level": 2,
                "bbox": [px, py, pw, ph],
                "attrs": p_attrs,
            }
        )

    # 크기 내림차순 후 최대 8개 유지 (결정론적 정렬)
    props.sort(key=lambda n: -n["attrs"]["area_ratio"])
    props = props[:8]
    for idx, p in enumerate(props):
        p["id"] = f"n_diorama_prop_{idx}"

    return diorama_base, props


def _compute_scene_3d_peeling_order(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> list[str]:
    """scene_3d용 Kahn 위상 정렬 박리 순서를 계산한다 (keep_in_bg=True 노드만 배경 보호로 제외)."""
    peelable = [
        n
        for n in nodes
        if int(n.get("level", 0)) <= 3 and not n.get("attrs", {}).get("keep_in_bg", False)
    ]
    all_ids = [n["id"] for n in peelable]
    level_of = {n["id"]: int(n.get("level", 0)) for n in peelable}
    kind_of = {n["id"]: str(n.get("kind", "")) for n in peelable}

    adj: dict[str, set[str]] = defaultdict(set)
    indeg: dict[str, int] = {nid: 0 for nid in all_ids}

    def _add_dep(src: str, dst: str) -> None:
        if src in indeg and dst in indeg and src != dst and dst not in adj[src]:
            adj[src].add(dst)
            indeg[dst] += 1

    # 1) OCCLUDES 엣지 최우선 제약
    for e in edges:
        if e.get("type") == "OCCLUDES":
            _add_dep(str(e["src"]), str(e["dst"]))

    # 2) 레벨 계층 제약: L3 -> L2 -> L1 -> L0
    for u in all_ids:
        for v in all_ids:
            if level_of[u] > level_of[v]:
                _add_dep(u, v)

    kind_priority = {
        "ui_speech_bubble": 0,
        "ui_ribbon": 1,
        "ui_glass_bar": 2,
        "margin_ambient_prop": 3,
        "diorama_prop": 4,
        "connector_arrow": 5,
        "ui_tile_3d": 6,
        "diorama_base": 7,
        "environment_bg": 8,
    }

    ready = [nid for nid, deg in indeg.items() if deg == 0]
    order: list[str] = []
    while ready:
        ready.sort(
            key=lambda nid: (
                -level_of.get(nid, 0),
                kind_priority.get(kind_of.get(nid, ""), 50),
                nid,
            )
        )
        cur = ready.pop(0)
        order.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)

    if len(order) < len(all_ids):
        rem = [nid for nid in all_ids if nid not in order]
        rem.sort(
            key=lambda nid: (
                -level_of.get(nid, 0),
                kind_priority.get(kind_of.get(nid, ""), 50),
                nid,
            )
        )
        order.extend(rem)

    return order


def _merge_speech_bubble_headers(
    ui_nodes: list[dict[str, Any]],
    text_cluster_nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    maps: dict[str, np.ndarray],
    text_mask_u8: np.ndarray,
    h: int,
    w: int,
) -> list[dict[str, Any]]:
    """동일 ui_speech_bubble 사각 프레임 내부에 수직으로 바로 붙어 있는(갭 < 18px)
    상단 소제목 헤더 띠와 하단 본문 말풍선을 하나의 ui_speech_bubble 노드로 병합한다.
    """
    bubbles = [n for n in ui_nodes if n["kind"] == "ui_speech_bubble"]
    if not bubbles:
        return ui_nodes

    removed_to_target: dict[str, str] = {}

    for b_node in bubbles:
        if b_node["id"] in removed_to_target:
            continue
        b_body = b_node["attrs"].get("body_bbox") or b_node["bbox"]
        bx1, by1, bx2, by2 = _bbox_xywh_to_xyxy(b_body)
        bw = max(1, bx2 - bx1)
        b_cy = 0.5 * (by1 + by2)

        for h_node in ui_nodes:
            hid = h_node["id"]
            if hid == b_node["id"] or hid in removed_to_target:
                continue
            if h_node["kind"] not in ("ui_glass_bar", "ui_tile_3d", "ui_speech_bubble"):
                continue

            h_box = h_node["attrs"].get("body_bbox") or h_node["bbox"]
            hx1, hy1, hx2, hy2 = _bbox_xywh_to_xyxy(h_box)
            hw = max(1, hx2 - hx1)
            h_cy = 0.5 * (hy1 + hy2)

            # 슬라이드 최상단 대제목바는 절대 병합하지 않는다
            if hy1 < int(h * 0.14) and hw > int(w * 0.35):
                continue

            # H가 B 바로 위에 위치하고 수직 갭 < 18px (겹침 포함)
            if h_cy >= b_cy or hy1 >= by1 + 25:
                continue
            v_gap = by1 - hy2
            if v_gap >= 18:
                continue

            # 동일 사각 프레임 좌우 정렬 검증
            ov_x = max(0, min(hx2, bx2) - max(hx1, bx1))
            h_ov_ratio = ov_x / float(max(1, min(hw, bw)))
            if h_ov_ratio < 0.72:
                continue
            same_frame_lr = (abs(hx1 - bx1) <= 32 and abs(hx2 - bx2) <= 32) or (
                hx1 >= bx1 - 15 and hx2 <= bx2 + 15 and hw >= bw * 0.65
            )
            if not same_frame_lr:
                continue

            # 통합 본체 사각형으로 병합 후 말풍선 꼬리 재탐지
            mx1, my1 = min(hx1, bx1), min(hy1, by1)
            mx2, my2 = max(hx2, bx2), max(hy2, by2)
            merged_body = [int(mx1), int(my1), int(mx2 - mx1), int(my2 - my1)]
            tail_dir, ext_bbox, tail_score = _detect_speech_bubble_tail(
                merged_body, maps, text_mask_u8, h, w
            )

            b_node["bbox"] = ext_bbox
            b_node["attrs"]["body_bbox"] = merged_body
            b_node["attrs"]["pointer_dir"] = tail_dir
            b_node["attrs"]["tail_score"] = tail_score
            b_node["attrs"]["text_indices"] = sorted(
                set(
                    list(b_node["attrs"].get("text_indices") or [])
                    + list(h_node["attrs"].get("text_indices") or [])
                )
            )
            removed_to_target[hid] = b_node["id"]
            # 갱신된 본체 좌표 반영
            bx1, by1, bx2, by2 = mx1, my1, mx2, my2
            bw = max(1, bx2 - bx1)
            b_cy = 0.5 * (by1 + by2)

    if not removed_to_target:
        return ui_nodes

    # 제거된 헤더 노드를 가리키던 text_cluster 및 TEXT_HOSTED_BY 엣지를 병합 대상 말풍선으로 재연결
    for tc in text_cluster_nodes:
        host_id = tc.get("attrs", {}).get("host_node_id")
        if host_id in removed_to_target:
            tc["attrs"]["host_node_id"] = removed_to_target[host_id]
    for e in edges:
        if e.get("type") == "TEXT_HOSTED_BY" and e.get("dst") in removed_to_target:
            e["dst"] = removed_to_target[e["dst"]]

    return [n for n in ui_nodes if n["id"] not in removed_to_target]


def _build_scene_3d_graph(
    img_rgb: np.ndarray,
    texts: list[dict[str, Any]] | None,
    text_mask_u8: np.ndarray,
    has_text_info: bool,
    fastsam_raw: Any = None,
    isnet_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """scene_3d 전용 v5.0 Text-Anchored Semantic Scene Graph를 구축한다."""
    h, w = img_rgb.shape[:2]
    maps = _compute_rim_and_edge_maps(img_rgb, text_mask_u8)

    # 0) L0 순수 배경 노드
    nodes: list[dict[str, Any]] = [
        {
            "id": "n_bg",
            "kind": "environment_bg",
            "semantic_type": "environment_bg",
            "level": 0,
            "bbox": [0, 0, int(w), int(h)],
            "attrs": {},
        }
    ]

    # 1) 텍스트 클러스터링 + 호스트 UI 도형 4종 발견
    clusters = _cluster_texts_for_scene_3d(h, w, texts, maps["sy_clean"]) if has_text_info else []
    ui_nodes: list[dict[str, Any]] = []
    text_cluster_nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    kind_counters: dict[str, int] = defaultdict(int)
    for c_idx, cluster in enumerate(clusters):
        snap = _snap_host_rect_around_cluster(
            cluster, maps, h, w, fastsam_raw=fastsam_raw, text_mask_u8=text_mask_u8
        )
        ui_info = _classify_ui_host(cluster, snap, maps, text_mask_u8, h, w)
        tc_id = f"n_text_cluster_{c_idx}"
        host_id: str | None = None

        if ui_info is not None:
            k = ui_info["kind"]
            nid = f"n_{k}_{kind_counters[k]}"
            kind_counters[k] += 1
            ui_node = {
                "id": nid,
                "kind": k,
                "semantic_type": ui_info["semantic_type"],
                "level": ui_info["level"],
                "bbox": ui_info["bbox"],
                "attrs": ui_info["attrs"],
            }
            ui_nodes.append(ui_node)
            host_id = nid
            edges.append(
                {
                    "type": "TEXT_HOSTED_BY",
                    "src": tc_id,
                    "dst": nid,
                    "text_indices": cluster["text_indices"],
                }
            )

        text_cluster_nodes.append(
            {
                "id": tc_id,
                "kind": "text_cluster",
                "semantic_type": "text_cluster",
                "level": 4,
                "bbox": cluster["bbox"],
                "attrs": {
                    "text_indices": cluster["text_indices"],
                    "host_node_id": host_id,
                    "text_preview": cluster["text_preview"],
                },
            }
        )

    # 1-A2) [v7.1 -> v7.3] 수직 격자 비교표 보호·역강등 + 형제 말풍선 승격 패스:
    #       - 판정 풀을 모든 비-유리바 UI 노드(ui_tile_3d + ui_speech_bubble)로 확장하여
    #         3행 이상 수직 열 또는 2행 이상 + 동일 행 인접 3D 타일 비교표 열을 grid_col_ids로 보호한다.
    #       - grid_col_ids 소속 노드 중 tail_score < 18.0으로 오분류된 ui_speech_bubble은
    #         즉시 ui_tile_3d(material="matte_tile", level=2)로 역강등 복원한다.
    #       - 형제 말풍선 승격 시드는 실제 꼬리(tail_score >= 18.0) 또는 확정 프로스티드 유리
    #         (rim_score >= 19.5) 시드(및 시드에서 연쇄 승격된 노드)만 인정한다.
    if any(n["kind"] == "ui_speech_bubble" for n in ui_nodes):
        grid_pool = [
            n
            for n in ui_nodes
            if n["kind"] in ("ui_tile_3d", "ui_speech_bubble")
            and (n.get("attrs") or {}).get("material") != "framed_banner"
        ]
        # 수직 다중 행 격자 열(예: s03 3x3 비교표 타일) 소속 노드 식별
        grid_col_ids: set[str] = set()
        for t1 in grid_pool:
            b1 = (t1.get("attrs") or {}).get("body_bbox") or t1["bbox"]
            cx1_t = b1[0] + 0.5 * b1[2]
            same_col = []
            for t2 in grid_pool:
                b2 = (t2.get("attrs") or {}).get("body_bbox") or t2["bbox"]
                cx2_t = b2[0] + 0.5 * b2[2]
                if (
                    abs(cx2_t - cx1_t) <= max(28.0, 0.22 * min(b1[2], b2[2]))
                    and abs(b2[2] - b1[2]) <= max(38.0, 0.25 * max(b1[2], b2[2]))
                ):
                    same_col.append(t2)

            if len(same_col) < 2:
                continue

            # 동일 행에 인접한 3D 타일(비교표 인접 열)이 존재하는지 확인
            same_col_ids_tmp = {str(tc.get("id", "")) for tc in same_col}
            has_row_adj_tile = False
            for tc in same_col:
                bc = (tc.get("attrs") or {}).get("body_bbox") or tc["bbox"]
                tc_y1, tc_y2 = bc[1], bc[1] + bc[3]
                tc_x1, tc_x2 = bc[0], bc[0] + bc[2]
                for other in grid_pool:
                    if str(other.get("id", "")) in same_col_ids_tmp:
                        continue
                    if other["kind"] != "ui_tile_3d":
                        continue
                    bo = other["bbox"]
                    oy1, oy2 = bo[1], bo[1] + bo[3]
                    ox1, ox2 = bo[0], bo[0] + bo[2]
                    v_ov = max(0, min(tc_y2, oy2) - max(tc_y1, oy1))
                    min_h = max(1, min(bc[3], bo[3]))
                    h_gap = max(0, max(tc_x1, ox1) - min(tc_x2, ox2))
                    if (v_ov / float(min_h)) >= 0.40 and h_gap <= max(120, int(w * 0.22)):
                        has_row_adj_tile = True
                        break
                if has_row_adj_tile:
                    break

            # 순수 고대비 프로스티드 유리 카드 3단 적층(예: s13 우측 3단 유리 카드, 인접 3D 타일 없음)은 보호
            all_pure_glass = all(
                tc["kind"] == "ui_speech_bubble"
                and float((tc.get("attrs") or {}).get("rim_score", 0.0)) >= 25.0
                and float((tc.get("attrs") or {}).get("rim_min", 0.0)) >= 20.0
                for tc in same_col
            )
            if (len(same_col) >= 3 and (has_row_adj_tile or not all_pure_glass)) or (
                len(same_col) >= 2 and has_row_adj_tile
            ):
                for tc in same_col:
                    grid_col_ids.add(str(tc.get("id", "")))

        # 수직 격자 열에 속한 노드가 tail_score < 18.0으로 ui_speech_bubble 오분류된 경우 즉시 ui_tile_3d 역강등 복원
        for n in ui_nodes:
            if n["kind"] != "ui_speech_bubble":
                continue
            if str(n.get("id", "")) not in grid_col_ids:
                continue
            n_attrs = n.get("attrs") or {}
            if float(n_attrs.get("tail_score", 0.0)) >= 18.0:
                continue
            body_box = list(n_attrs.get("body_bbox") or n["bbox"])
            bx_d, by_d, bw_d, bh_d = [int(v) for v in body_box]
            geom_d = str(n_attrs.get("geom_type") or "axis_rect")
            bevel_y2_d = (
                by_d + bh_d
                if geom_d in ("diamond", "rotated_rect_or_quad")
                else min(h, by_d + bh_d + 6)
            )
            n["kind"] = "ui_tile_3d"
            n["semantic_type"] = "ui_tile_3d"
            n["level"] = 2
            n["bbox"] = [bx_d, by_d, bw_d, max(2, bevel_y2_d - by_d)]
            n_attrs["material"] = "matte_tile"
            n_attrs["pointer_dir"] = None
            n_attrs["grid_group"] = None
            n_attrs["grid_row"] = None
            n_attrs["grid_col"] = None
            n_attrs["is_amodal_interpolated"] = False
            n_attrs["demoted_grid_tile"] = True

        promoted_any = True
        while promoted_any:
            promoted_any = False
            confirmed_bubbles = [
                n
                for n in ui_nodes
                if n["kind"] == "ui_speech_bubble"
                and str(n.get("id", "")) not in grid_col_ids
                and (
                    float((n.get("attrs") or {}).get("tail_score", 0.0)) >= 18.0
                    or float((n.get("attrs") or {}).get("rim_score", 0.0)) >= 19.5
                    or bool((n.get("attrs") or {}).get("promoted_sibling_bubble", False))
                )
            ]
            if not confirmed_bubbles:
                break
            for n in ui_nodes:
                if n["kind"] != "ui_tile_3d":
                    continue
                if str(n.get("id", "")) in grid_col_ids:
                    continue
                n_attrs = n.get("attrs") or {}
                if n_attrs.get("material") == "framed_banner":
                    continue
                if (
                    float(n_attrs.get("med_L", 0.0)) < 160.0
                    or float(n_attrs.get("med_sat", 999.0)) >= 135.0
                    or float(n_attrs.get("rim_score", 0.0)) < 10.0
                ):
                    continue
                if not any(
                    _bbox_gap_distance(n["bbox"], b["bbox"]) <= 60.0
                    for b in confirmed_bubbles
                ):
                    continue
                body_box = list(n["bbox"])
                if str(n_attrs.get("geom_type") or "axis_rect") not in ("diamond", "rotated_rect_or_quad"):
                    body_box[3] = max(16, int(body_box[3]) - 6)
                tail_dir, ext_bbox, tail_score = _detect_speech_bubble_tail(
                    body_box, maps, text_mask_u8, h, w
                )
                n["kind"] = "ui_speech_bubble"
                n["semantic_type"] = "ui_speech_bubble"
                n["level"] = 3
                n["bbox"] = ext_bbox
                n_attrs["material"] = "frosted_glass"
                n_attrs["body_bbox"] = body_box
                n_attrs["pointer_dir"] = tail_dir
                n_attrs["tail_score"] = tail_score
                n_attrs["grid_group"] = None
                n_attrs["grid_row"] = None
                n_attrs["grid_col"] = None
                n_attrs["promoted_sibling_bubble"] = True
                promoted_any = True

    # 1-B) 동일 ui_speech_bubble 사각 프레임 내부 상단 헤더 띠 + 하단 본문 중복 분할 병합
    ui_nodes = _merge_speech_bubble_headers(
        ui_nodes, text_cluster_nodes, edges, maps, text_mask_u8, h, w
    )

    # 2) ui_tile_3d 격자 정합(ALIGNED_GRID) + 가려진 타일 bbox 보간 복원
    #    (단독 하단 액자 배너 framed_banner는 격자 정합 대상에서 제외)
    tile_nodes = [
        n
        for n in ui_nodes
        if n["kind"] == "ui_tile_3d"
        and (n.get("attrs") or {}).get("material") != "framed_banner"
    ]
    grid_groups, grid_edges, occluded_tile_hints = _align_tile_grids_and_amodal_restore(
        tile_nodes, maps, text_mask_u8, h, w
    )
    edges.extend(grid_edges)

    # 3) 외곽 보호 소품(margin_ambient_prop) + 중앙 받침 판(diorama_base) + 3D 조형물(diorama_prop)
    ambient_nodes = _detect_margin_ambient_props(img_rgb, maps, h, w)
    diorama_base, diorama_props = _detect_diorama_base_and_props(
        img_rgb, maps, ui_nodes, ambient_nodes, fastsam_raw, isnet_prob, h, w
    )

    # 3-B) 텍스트 없는 마름모/회전 사변형 diorama_prop -> ui_tile_3d 승격
    kept_props: list[dict[str, Any]] = []
    for prop in diorama_props:
        p_attrs = prop.get("attrs") or {}
        if p_attrs.get("_promote_to_ui_tile") and p_attrs.get("quad_init") is not None:
            q_np = np.asarray(p_attrs["quad_init"], dtype=np.float32).reshape(4, 2)
            qx1 = max(0, int(np.floor(float(q_np[:, 0].min()))))
            qy1 = max(0, int(np.floor(float(q_np[:, 1].min()))))
            qx2 = min(w, int(np.ceil(float(q_np[:, 0].max()))))
            qy2 = min(h, int(np.ceil(float(q_np[:, 1].max()))))
            nid = f"n_ui_tile_3d_{kind_counters['ui_tile_3d']}"
            kind_counters["ui_tile_3d"] += 1
            promoted_tile = {
                "id": nid,
                "kind": "ui_tile_3d",
                "semantic_type": "ui_tile_3d",
                "level": 2,
                "bbox": [qx1, qy1, max(2, qx2 - qx1), max(2, qy2 - qy1)],
                "attrs": {
                    "text_indices": [],
                    "material": "matte_tile",
                    "grid_group": None,
                    "pointer_dir": None,
                    "grid_row": None,
                    "grid_col": None,
                    "is_amodal_interpolated": False,
                    "geom_type": str(p_attrs["geom_type"]),
                    "quad_init": p_attrs["quad_init"],
                    "rotation_deg": float(p_attrs.get("rotation_deg", 0.0)),
                    "promoted_from_diorama_prop": True,
                },
            }
            ui_nodes.append(promoted_tile)
            tile_nodes.append(promoted_tile)
        else:
            kept_props.append(prop)
    diorama_props = kept_props

    # 4) 연결자(connector_arrow) 탐지 + CONNECTS 엣지
    connector_nodes, conn_edges = _detect_connector_arrows(
        tile_nodes, diorama_props, maps, h, w
    )
    edges.extend(conn_edges)

    # 5) 전체 노드 조립
    if diorama_base is not None:
        nodes.append(diorama_base)
    nodes.extend(diorama_props)
    nodes.extend(ui_nodes)
    nodes.extend(connector_nodes)
    nodes.extend(ambient_nodes)
    nodes.extend(text_cluster_nodes)

    # 6) OCCLUDES 엣지 및 amodal_targets 생성
    amodal_targets: list[dict[str, Any]] = []
    by_id = {n["id"]: n for n in nodes}

    # (a) 가려진 ui_tile_3d에 대해 겹치거나 근접한 diorama_prop -> OCCLUDES(amodal_inpaint=True)
    for hint in occluded_tile_hints:
        t_node = by_id.get(hint["tile_id"])
        if t_node is None:
            continue
        matched_occluder = False
        for prop in diorama_props:
            gap = _bbox_gap_distance(prop["bbox"], t_node["bbox"])
            if gap <= 18.0:
                edges.append(
                    {
                        "type": "OCCLUDES",
                        "src": prop["id"],
                        "dst": t_node["id"],
                        "amodal_inpaint": True,
                        "gap_px": round(gap, 1),
                        "occluded_corners": hint["occluded_corners"],
                    }
                )
                amodal_targets.append(
                    {
                        "occluder": prop["id"],
                        "target": t_node["id"],
                        "target_subtype": "ui_tile_3d",
                        "gap_px": round(gap, 1),
                        "occluded_corners": hint["occluded_corners"],
                    }
                )
                matched_occluder = True
        if not matched_occluder and hint["occluded_corners"]:
            # 인접 3D 소품이 작아 별도 diorama_prop에 잡히지 않은 경우에도 amodal 복원 타깃으로 등록
            amodal_targets.append(
                {
                    "occluder": "foreground_3d_detail",
                    "target": t_node["id"],
                    "target_subtype": "ui_tile_3d",
                    "gap_px": 0.0,
                    "occluded_corners": hint["occluded_corners"],
                }
            )

    # (b) 상위 레벨(L3 UI)이 하위 diorama_prop / diorama_base 와 겹치면 OCCLUDES 기록
    l3_ui = [n for n in ui_nodes if n["level"] == 3]
    for u in l3_ui:
        for prop in diorama_props:
            if _bbox_intersects(u["bbox"], prop["bbox"]):
                edges.append(
                    {
                        "type": "OCCLUDES",
                        "src": u["id"],
                        "dst": prop["id"],
                        "amodal_inpaint": True,
                        "gap_px": 0.0,
                    }
                )
                amodal_targets.append(
                    {
                        "occluder": u["id"],
                        "target": prop["id"],
                        "target_subtype": "diorama_prop",
                        "gap_px": 0.0,
                    }
                )

    # 7) ABOVE (Z-order): 상위 레벨 -> 인접 하위 레벨 (level <= 3, keep_in_bg=True 제외)
    level_nodes: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for n in nodes:
        if int(n.get("level", 0)) <= 3 and not n.get("attrs", {}).get("keep_in_bg", False):
            level_nodes[int(n.get("level", 0))].append(n)
    sorted_levels = sorted(level_nodes.keys(), reverse=True)
    for i in range(len(sorted_levels) - 1):
        hi_lvl, lo_lvl = sorted_levels[i], sorted_levels[i + 1]
        for u in level_nodes[hi_lvl]:
            for v in level_nodes[lo_lvl]:
                edges.append({"type": "ABOVE", "src": u["id"], "dst": v["id"]})

    # 8) Kahn 위상 정렬 박리 순서
    peeling_order = _compute_scene_3d_peeling_order(nodes, edges)

    graph = {
        "version": "5.0",
        "image_size": [int(w), int(h)],
        "theme_family": "scene_3d",
        "scene_type": "scene_3d",
        "book_bbox": None,
        "is_dark_book": False,
        "paper_lab": None,
        "nodes": nodes,
        "edges": edges,
        "peeling_order": peeling_order,
        "amodal_targets": amodal_targets,
        "grid_groups": grid_groups,
    }

    logger.info(
        "v5.0 Scene Graph(scene_3d) 구축 완료: nodes=%d (ui=%d, conn=%d, prop=%d, ambient=%d), amodal=%d",
        len(nodes),
        len(ui_nodes),
        len(connector_nodes),
        len(diorama_props),
        len(ambient_nodes),
        len(amodal_targets),
    )
    return graph


# =============================================================================
# 6. 공개 진입점 및 조회 헬퍼
# =============================================================================


def build_scene_graph(
    img_rgb: np.ndarray,
    texts: list[dict[str, Any]] | None = None,
    text_mask_u8: np.ndarray | None = None,
    *,
    fastsam_raw: Any = None,
    isnet_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """슬라이드 이미지로부터 명시적 장면 그래프 G = (V, E)와 Amodal 박리 계획을 생성한다.

    - book_light / book_dark / book_cover: 기존 v4.0 동작을 단 1줄 변경 없이 완전 격리 유지.
    - scene_3d: v5.0 Text-Anchored Semantic Scene Graph 엔진으로 분기.

    Args:
        img_rgb: (H, W, 3) RGB uint8 슬라이드 이미지.
        texts: OCR 텍스트 아이템 리스트 (각 항목에 'bbox': [x, y, w, h] 포함 가능).
        text_mask_u8: (H, W) uint8 텍스트 마스크 (None이면 texts로부터 자동 생성).
        fastsam_raw: (선택) scene_3d에서 전달되는 FastSAM raw 결과.
        isnet_prob: (선택) scene_3d에서 전달되는 IS-Net 전경 확률 맵 (H, W).

    Returns:
        JSON 직렬화 가능한 scene_graph 딕셔너리.
    """
    h, w = img_rgb.shape[:2]
    tmask, has_text_info = _build_text_mask_from_items(h, w, texts, text_mask_u8)

    # 1) L1 책(Base Surface) 및 scene_type 탐지
    book_info = _detect_book_surface(img_rgb, tmask)
    scene_type: str = book_info["scene_type"]

    # Hard Branch Isolation: scene_3d만 v5.0 분기, book_*는 v4.0 100% 무회귀 유지
    if scene_type == "scene_3d":
        return _build_scene_3d_graph(
            img_rgb=img_rgb,
            texts=texts,
            text_mask_u8=tmask,
            has_text_info=has_text_info,
            fastsam_raw=fastsam_raw,
            isnet_prob=isnet_prob,
        )

    book_bbox: list[int] | None = book_info["book_bbox"]
    is_dark_book: bool = book_info["is_dark_book"]
    paper_lab: list[float] | None = book_info["paper_lab"]

    # 2) 노드 리스트 구성 (L0 -> L1 -> L2 -> L3)
    nodes: list[dict[str, Any]] = [
        {
            "id": "n_bg",
            "kind": "background",
            "level": 0,
            "bbox": [0, 0, int(w), int(h)],
        }
    ]

    if book_bbox is not None:
        nodes.append(
            {
                "id": "n_book",
                "kind": "base_surface",
                "subtype": scene_type,
                "level": 1,
                "bbox": book_bbox,
                "is_dark": is_dark_book,
            }
        )

    # 3) L2 책 위 대형 소품(book_prop) 탐지
    book_props = _detect_book_props(
        img_rgb=img_rgb,
        scene_type=scene_type,
        book_bbox=book_bbox,
        paper_lab=paper_lab,
        text_mask_u8=tmask,
        has_text_info=has_text_info,
    )
    nodes.extend(book_props)

    # 4) L3 전경 소품 탐지 (나뭇가지 + 좌하단 회중시계)
    if scene_type != "scene_3d":
        branch_node = _detect_botanical_branch(img_rgb, book_bbox)
        if branch_node is not None:
            nodes.append(branch_node)

        watch_corner_node = _detect_corner_watch(img_rgb, scene_type, book_bbox)
        if watch_corner_node is not None:
            nodes.append(watch_corner_node)

    # 5) 엣지 구축 + 위상 정렬 실행 계획 생성
    edges, peeling_order, amodal_targets = _build_edges_and_plan(nodes)

    graph = {
        "version": "4.0",
        "image_size": [int(w), int(h)],
        "scene_type": scene_type,
        "book_bbox": book_bbox,
        "is_dark_book": is_dark_book,
        "paper_lab": paper_lab,
        "nodes": nodes,
        "edges": edges,
        "peeling_order": peeling_order,
        "amodal_targets": amodal_targets,
    }

    logger.info(
        "Scene Graph 구축 완료: scene_type=%s, book_bbox=%s, nodes=%d, amodal_targets=%d",
        scene_type,
        book_bbox,
        len(nodes),
        len(amodal_targets),
    )
    return graph


def get_node(scene_graph: dict[str, Any], node_id: str) -> dict[str, Any] | None:
    """scene_graph에서 특정 id의 노드를 반환한다."""
    for n in scene_graph.get("nodes", []):
        if n.get("id") == node_id:
            return n
    return None


def get_nodes_by_kind(scene_graph: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    """scene_graph에서 특정 kind의 노드 리스트를 반환한다."""
    return [n for n in scene_graph.get("nodes", []) if n.get("kind") == kind]


def get_occluders_for(scene_graph: dict[str, Any], target_id: str) -> list[str]:
    """특정 target_id를 가리는(OCCLUDES) 모든 상위 occluder id 리스트를 반환한다."""
    return [
        str(e["src"])
        for e in scene_graph.get("edges", [])
        if e.get("type") == "OCCLUDES" and e.get("dst") == target_id
    ]
