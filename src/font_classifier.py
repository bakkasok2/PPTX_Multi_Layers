"""글꼴 시각 스타일 자동 분류기 및 스마트 서체 정책(제목=맑은고딕 Bold, 일반=맑은고딕 vs 눈누 유사서체) 모듈."""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from src.font_manager import ensure_font_installed, get_system_malgun_font

logger = logging.getLogger(__name__)

# 동일 프로세스 내 눈누 폰트 반복 조회/설치 방지 캐시
_NOONNU_FONT_CACHE: dict[str, dict[str, Any]] = {}


def _get_cached_noonnu_font(font_id: str) -> dict[str, Any]:
    if font_id not in _NOONNU_FONT_CACHE:
        _NOONNU_FONT_CACHE[font_id] = ensure_font_installed(font_id, allow_fallback=True)
    return _NOONNU_FONT_CACHE[font_id]


def _analyze_visual_font_features(ink_mask: np.ndarray, ink_h: float) -> dict[str, float]:
    """글자 잉크 이진 마스크(0/255)에서 명조·손글씨·고딕·디스플레이 판별용 시각 특징 추출."""
    default = {
        "stroke_cv": 0.0,
        "vh_ratio": 1.0,
        "baseline_jitter": 0.0,
        "height_cv": 0.0,
        "fg_pixels": 0.0,
    }
    if ink_mask is None or ink_mask.size == 0:
        return default

    mask_u8 = (ink_mask > 0).astype(np.uint8) * 255
    fg_count = int(np.count_nonzero(mask_u8))
    if fg_count < 80 or ink_h < 12.0:
        default["fg_pixels"] = float(fg_count)
        return default

    # 1. 2x 업스케일 후 Distance Transform 기반 획 두께 변동계수(stroke_cv) 및 가로/세로 획 비대칭(vh_ratio) 정밀 측정
    mask_2x = cv2.resize(mask_u8, (mask_u8.shape[1] * 2, mask_u8.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    dt = cv2.distanceTransform(mask_2x, cv2.DIST_L2, 3)
    fg_dt = dt[mask_2x > 0]
    mean_dt = float(np.mean(fg_dt)) if fg_dt.size else 1.0
    std_dt = float(np.std(fg_dt)) if fg_dt.size else 0.0
    stroke_cv = std_dt / max(0.5, mean_dt)

    # 수평/수직 형태학 오프닝으로 가로획·세로획 분리 후 각각의 평균 반지름 비교
    k_len = max(5, int(round(ink_h * 2.0 * 0.20)))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_len))
    h_strokes = cv2.morphologyEx(mask_2x, cv2.MORPH_OPEN, h_kernel)
    v_strokes = cv2.morphologyEx(mask_2x, cv2.MORPH_OPEN, v_kernel)

    h_only = cv2.bitwise_and(h_strokes, cv2.bitwise_not(v_strokes))
    v_only = cv2.bitwise_and(v_strokes, cv2.bitwise_not(h_strokes))

    h_vals = dt[h_only > 0]
    v_vals = dt[v_only > 0]
    if h_vals.size >= 40 and v_vals.size >= 40:
        r_h = float(np.mean(h_vals))
        r_v = float(np.mean(v_vals))
        vh_ratio = r_v / max(0.5, r_h)
    else:
        vh_ratio = 1.0

    # 2. 한글 자소를 세로 결합한 뒤 불릿/따옴표 제외 '완전한 한글 음절 크기' CC만으로 baseline_jitter 측정
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(round(ink_h * 0.55)))))
    merged_syl = cv2.dilate(mask_u8, k_v, iterations=1)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(merged_syl, connectivity=8)
    bottoms: list[float] = []
    heights: list[float] = []
    for i in range(1, num_labels):
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        area = int(stats[i, cv2.CC_STAT_AREA])
        # 불릿(•/·)·따옴표·쉼표 등 소형 구두점 CC 제외
        if ch >= ink_h * 0.65 and cw >= max(4, int(ink_h * 0.32)) and area >= 35:
            cy_bot = float(stats[i, cv2.CC_STAT_TOP] + ch)
            bottoms.append(cy_bot)
            heights.append(float(ch))

    if len(bottoms) >= 4:
        baseline_jitter = float(np.std(bottoms)) / max(1.0, ink_h)
        height_cv = float(np.std(heights)) / max(1.0, float(np.mean(heights)))
    else:
        baseline_jitter = 0.0
        height_cv = 0.0

    return {
        "stroke_cv": round(stroke_cv, 4),
        "vh_ratio": round(vh_ratio, 4),
        "baseline_jitter": round(baseline_jitter, 4),
        "height_cv": round(height_cv, 4),
        "fg_pixels": float(fg_count),
    }


def classify_text_style(
    ink_mask: np.ndarray,
    ink_h: float,
    is_title: bool,
    stroke_ratio: float,
    role_hint: str | None = None,
    is_bold_hint: bool | None = None,
    contrast_l: float | None = None,
) -> dict[str, Any]:
    """텍스트 블록의 역할 및 시각 글꼴 스타일을 분류하고 최적 서체(맑은 고딕 또는 눈누 유사서체)를 반환.

    스마트 서체 정책:
    1. 슬라이드 제목(`is_title=True`): 무조건 `Malgun Gothic` Bold (`C:\\Windows\\Fonts\\malgunbd.ttf`)
    2. 일반 텍스트:
       - 명조/세리프(가로/세로 획 비대칭 + 높은 획 두께 변동) → 눈누 `maruburi` (마루부리)
       - 손글씨/감성체(기준선 및 글자 높이 불규칙) → 눈누 `leeseoyun` (이서윤체)
       - 매우 굵은 장식 디스플레이(대형 강조 수치/타이틀) → 눈누 `gmarketsans` (지마켓 산스)
       - 고딕/산세리프 유사(기본) → `Malgun Gothic` (`malgun.ttf` / `malgunbd.ttf`)
    """
    # 1. 슬라이드 제목은 예외 없이 맑은 고딕 Bold 적용
    if is_title:
        malgun_bd = get_system_malgun_font(bold=True)
        return {
            "role": "title",
            "detected_style": "gothic",
            "font_source": "system",
            "font_id": malgun_bd["font_id"],
            "font_name": malgun_bd["family_name"],
            "ttf_path": malgun_bd["ttf_path"],
            "bold": True,
            "font_reason": "슬라이드 제목 → 맑은 고딕 Bold",
        }

    low_readability = (contrast_l is not None and float(contrast_l) < 118.0) or (ink_h <= 17.0)
    is_bold = bool(is_bold_hint) if is_bold_hint is not None else (
        (stroke_ratio >= 0.132) or (ink_h >= 22.0 and stroke_ratio >= 0.105)
    )
    if low_readability:
        is_bold = True
    role = role_hint or ("heading" if ink_h >= 22.0 else "body")

    feats = _analyze_visual_font_features(ink_mask, ink_h)
    stroke_cv = feats["stroke_cv"]
    vh_ratio = feats["vh_ratio"]
    baseline_jitter = feats["baseline_jitter"]
    height_cv = feats["height_cv"]

    # 2. 비고딕 스타일 판별 (뚜렷한 시각 근거 동반 시에만 비고딕 분류, 단독 stroke_cv 오판 제거)
    detected_style = "gothic"
    if ink_h >= 18.0 and feats["fg_pixels"] >= 120:
        # 대형 극굵은 디스플레이(예: 카드 대형 강조 지표 60.2%, 0.490, -27.3%, 역전 현상 등)
        if ink_h >= 27.0 and stroke_ratio >= 0.155:
            detected_style = "display"
        # 명조/세리프: 뚜렷한 가로/세로 획 비대칭(vh_ratio >= 1.24) + 세리프 획 변동(stroke_cv >= 0.37) + 굵은 고딕 제외
        elif vh_ratio >= 1.24 and stroke_cv >= 0.37 and stroke_ratio <= 0.130:
            detected_style = "serif"
        # 진짜 손글씨: 불릿/따옴표 제외 음절 기준선 및 높이 불규칙성이 매우 뚜렷할 때만
        elif baseline_jitter >= 0.16 and height_cv >= 0.25:
            detected_style = "handwriting"

    # 3. 스타일별 서체 매칭
    if detected_style == "serif":
        try:
            finfo = _get_cached_noonnu_font("maruburi")
            # 명조(마루부리)는 획이 가늘어 PowerPoint에서 흐릿해지기 쉬우므로 가독성 확보를 위해 Bold 보강
            serif_bold = is_bold or (stroke_ratio < 0.125) or (ink_h <= 28.0)
            return {
                "role": role,
                "detected_style": "serif",
                "font_source": "noonnu",
                "font_id": finfo["font_id"],
                "font_name": finfo["family_name"],
                "ttf_path": finfo["ttf_path"],
                "bold": serif_bold,
                "font_reason": f"명조/세리프 스타일(vh={vh_ratio:.2f}) → 눈누 마루부리{' Bold' if serif_bold else ''}",
            }
        except Exception as e:
            logger.warning("눈누 maruburi 매칭 실패, 맑은 고딕 폴백: %s", e)

    elif detected_style == "handwriting":
        try:
            finfo = _get_cached_noonnu_font("leeseoyun")
            return {
                "role": role,
                "detected_style": "handwriting",
                "font_source": "noonnu",
                "font_id": finfo["font_id"],
                "font_name": finfo["family_name"],
                "ttf_path": finfo["ttf_path"],
                "bold": False,
                "font_reason": f"손글씨 스타일(jitter={baseline_jitter:.2f}) → 눈누 이서윤체",
            }
        except Exception as e:
            logger.warning("눈누 leeseoyun 매칭 실패, 맑은 고딕 폴백: %s", e)

    elif detected_style == "display":
        try:
            finfo = _get_cached_noonnu_font("gmarketsans")
            return {
                "role": role,
                "detected_style": "display",
                "font_source": "noonnu",
                "font_id": finfo["font_id"],
                "font_name": finfo["family_name"],
                "ttf_path": finfo["ttf_path"],
                "bold": True,
                "font_reason": f"굵은 디스플레이 스타일(sr={stroke_ratio:.2f}) → 눈누 지마켓산스",
            }
        except Exception as e:
            logger.warning("눈누 gmarketsans 매칭 실패, 맑은 고딕 폴백: %s", e)

    # 기본값: 고딕/산세리프 유사 → Windows 내장 맑은 고딕
    malgun = get_system_malgun_font(bold=is_bold)
    return {
        "role": role,
        "detected_style": "gothic",
        "font_source": "system",
        "font_id": malgun["font_id"],
        "font_name": malgun["family_name"],
        "ttf_path": malgun["ttf_path"],
        "bold": is_bold,
        "font_reason": "고딕 유사 → 맑은 고딕 Bold" if is_bold else "고딕 유사 → 맑은 고딕",
    }
