"""실제 글자 잉크 치수 측정 및 TTF PIL 실렌더링 이진 탐색 기반 정밀 폰트 크기 보정 모듈."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from PIL import ImageFont

logger = logging.getLogger(__name__)


@lru_cache(maxsize=512)
def _load_pil_font(font_ttf_path: str, pixel_size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_ttf_path, size=max(4, pixel_size))


def _bgr_to_hex(bgr: np.ndarray) -> str:
    b, g, r = [int(np.clip(round(v), 0, 255)) for v in bgr]
    return f"#{r:02X}{g:02X}{b:02X}"


def extract_ink_mask_and_attributes(
    crop_bgr: np.ndarray,
    inner_margin: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> dict[str, Any]:
    """크롭된 텍스트 줄 이미지에서 실제 잉크 마스크, 잉크 치수, 코어 글자 색상, Bold 여부를 정밀 추출.

    배경/전경 반전 방지 원리:
    - 텍스트 박스 내부(ROI)에서는 항상 배경 픽셀이 다수(55~90%)이고 글자 잉크가 소수(10~45%)이다.
    - Lab 공간 K-means(k=2) 또는 Otsu 이진화 후, ROI 내부 면적 비율과 ROI 바로 외곽 링(border) 일치도를
      함께 평가하여 배경 클러스터와 전경(글자 잉크) 클러스터를 오인식 없이 분리한다.
    """
    h, w = crop_bgr.shape[:2]
    if h < 3 or w < 3:
        return {
            "ink_mask": np.zeros((h, w), dtype=np.uint8),
            "ink_bbox": (0, 0, w, h),
            "ink_w": float(w),
            "ink_h": float(h),
            "color_hex": "#222222",
            "bold": False,
            "stroke_ratio": 0.0,
            "is_dark_bg": False,
            "contrast_l": 180.0,
        }

    mt, mb, ml, mr = inner_margin
    y0, y1 = min(mt, h - 1), max(mt + 1, h - mb)
    x0, x1 = min(ml, w - 1), max(ml + 1, w - mr)
    roi_bgr = crop_bgr[y0:y1, x0:x1]
    rh, rw = roi_bgr.shape[:2]

    # 1. ROI 내부 Lab 공간에서 2-클러스터(배경 vs 글자) 분리
    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    pixels_lab = roi_lab.reshape(-1, 3)

    if pixels_lab.shape[0] >= 16:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
        _, labels, centers = cv2.kmeans(
            pixels_lab, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS
        )
        labels_2d = labels.reshape(rh, rw)

        # 배경 클러스터 판별: ROI 최외곽 1px 테두리에서 더 많이 나타나는 클러스터 우선 + 면적 비율 고려
        border_labels = np.concatenate(
            [
                labels_2d[0, :],
                labels_2d[-1, :],
                labels_2d[:, 0],
                labels_2d[:, -1],
            ]
        )
        b0 = float(np.mean(border_labels == 0))
        a0 = float(np.mean(labels_2d == 0))
        score0 = b0 * 0.65 + a0 * 0.35
        bg_cluster = 0 if score0 >= 0.5 else 1
        fg_cluster = 1 - bg_cluster

        bg_lab = centers[bg_cluster]
        fg_lab = centers[fg_cluster]
        center_dist = float(np.linalg.norm(fg_lab - bg_lab))
    else:
        bg_lab = np.median(pixels_lab, axis=0)
        fg_lab = bg_lab
        center_dist = 0.0

    # 2. 배경 중심색 대비 Lab 거리 맵 계산 (ROI 기준)
    diff = roi_lab - bg_lab.reshape(1, 1, 3)
    dist_roi = np.sqrt(np.sum(diff * diff, axis=2))

    # 어두운 배경 위 밝은/금색 글자 극성 판별 (예: 차콜 책 위 금색 제목, 다크 카드 위 흰/금색 본문)
    is_dark_bg_light_fg = bool(bg_lab[0] < 105.0 and fg_lab[0] > bg_lab[0] + 35.0)

    # 클러스터 거리의 48% 지점을 정밀 잉크 임계값, 30% 지점을 인페인팅용 넉넉한 임계값으로 사용
    thresh = max(14.0, center_dist * 0.48)
    sub_mask = (dist_roi >= thresh).astype(np.uint8) * 255
    if is_dark_bg_light_fg:
        # 다크 배경 위 밝은/금색 글자는 엠보싱 외곽 글로우와 안티앨리어싱까지 빈틈없이 포착하도록 상한 캡 적용
        inpaint_thresh = min(max(10.0, center_dist * 0.22), 26.0)
        sub_inpaint_mask = (dist_roi >= inpaint_thresh).astype(np.uint8) * 255
        # 금색 엠보싱 글자 바로 인접(5px 이내)의 어두운 드롭 섀도우도 인페인팅 마스크에 포함
        if np.any(sub_mask > 0):
            near_fg = cv2.dilate(
                sub_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=1
            )
            drop_shadow = (
                (bg_lab[0] - roi_lab[:, :, 0] >= 10.0) & (near_fg > 0)
            ).astype(np.uint8) * 255
            sub_inpaint_mask = cv2.bitwise_or(sub_inpaint_mask, drop_shadow)
    else:
        inpaint_thresh = max(10.0, center_dist * 0.30)
        sub_inpaint_mask = (dist_roi >= inpaint_thresh).astype(np.uint8) * 255

    # 전경 픽셀이 너무 적으면 임계값 완화
    if int(np.count_nonzero(sub_mask)) < max(5, int(rh * rw * 0.015)):
        low_t = max(10.0, float(np.percentile(dist_roi, 82)))
        sub_mask = (dist_roi >= low_t).astype(np.uint8) * 255
        sub_inpaint_mask = (dist_roi >= max(8.0, low_t * 0.7)).astype(np.uint8) * 255

    # 3. 수평/수직 투영 프로파일로 실제 잉크 경계(ink_x, ink_y, ink_w, ink_h) 정밀 측정
    row_proj = np.sum(sub_mask > 0, axis=1)
    col_proj = np.sum(sub_mask > 0, axis=0)
    max_row = int(row_proj.max()) if row_proj.size else 0
    max_col = int(col_proj.max()) if col_proj.size else 0

    if max_row > 0 and max_col > 0:
        # 상하 가장자리 미세 노이즈(최대 투영의 6% 미만) 컷하여 실제 글자 잉크 높이 정밀 측정
        row_cut = max(1, int(max_row * 0.06))
        col_cut = max(1, int(max_col * 0.04))
        ys = np.where(row_proj >= row_cut)[0]
        xs = np.where(col_proj >= col_cut)[0]
        if ys.size > 0 and xs.size > 0:
            iy0, iy1 = int(ys[0]), int(ys[-1]) + 1
            ix0, ix1 = int(xs[0]), int(xs[-1]) + 1
        else:
            iy0, iy1, ix0, ix1 = 0, rh, 0, rw
    else:
        iy0, iy1, ix0, ix1 = 0, rh, 0, rw

    ink_w = max(1.0, float(ix1 - ix0))
    ink_h = max(1.0, float(iy1 - iy0))
    ink_bbox = (x0 + ix0, y0 + iy0, int(ink_w), int(ink_h))

    # 전체 크롭 크기의 마스크 복원
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    roi_mask[y0:y1, x0:x1] = sub_mask
    roi_inpaint_mask = np.zeros((h, w), dtype=np.uint8)
    roi_inpaint_mask[y0:y1, x0:x1] = sub_inpaint_mask

    # 4. Distance Transform 획 중심 코어 픽셀에서 선명한 글자 원색(HEX) 추출
    fg_indices = sub_mask > 0
    contrast_l = 180.0
    fg_core_l = 0.0
    if np.any(fg_indices):
        fg_bgrs = roi_bgr[fg_indices]
        fg_labs = roi_lab[fg_indices]
        dt = cv2.distanceTransform(sub_mask.astype(np.uint8), cv2.DIST_L2, 5)
        fg_dt = dt[fg_indices]
        dt_cut = float(np.percentile(fg_dt, 50))
        core_mask = fg_dt >= dt_cut
        if int(np.count_nonzero(core_mask)) >= 6:
            core_bgrs = fg_bgrs[core_mask]
            core_labs = fg_labs[core_mask]
        else:
            core_bgrs = fg_bgrs
            core_labs = fg_labs

        core_chroma = np.hypot(core_labs[:, 1] - 128.0, core_labs[:, 2] - 128.0)
        if float(np.median(core_chroma)) >= 22.0:
            chroma_cut = float(np.percentile(core_chroma, 50))
            vivid_mask = core_chroma >= chroma_cut
            vivid_bgrs = core_bgrs[vivid_mask]
            vivid_labs = core_labs[vivid_mask]
            if vivid_bgrs.shape[0] > 0:
                med_bgr = np.median(vivid_bgrs, axis=0).astype(np.float32)
                fg_core_l = float(np.median(vivid_labs[:, 0]))
            else:
                med_bgr = np.median(core_bgrs, axis=0).astype(np.float32)
                fg_core_l = float(np.median(core_labs[:, 0]))
        else:
            med_bgr = np.median(core_bgrs, axis=0).astype(np.float32)
            fg_core_l = float(np.median(core_labs[:, 0]))

        # 밝은 배경 위 어두운 무채색 글자의 안티앨리어싱 물빠짐 보정 (선명한 차콜/블랙 유지)
        ch_span = float(np.max(med_bgr) - np.min(med_bgr))
        if not is_dark_bg_light_fg and float(np.max(med_bgr)) < 110.0:
            if ch_span < 28.0:
                med_bgr = med_bgr * 0.86
        elif is_dark_bg_light_fg and ch_span < 28.0 and fg_core_l > 175.0:
            # 반투명 물/유리 배경 위 흰 글자 청회색 번짐 보정: 무채색화 + 명도 1.08x 클램핑으로 순백 근접 복원
            mean_v = float(np.mean(med_bgr))
            neutral_bgr = med_bgr * 0.35 + mean_v * 0.65
            med_bgr = np.clip(neutral_bgr * 1.08, 0.0, 255.0)
            if float(np.min(med_bgr)) >= 235.0:
                med_bgr = np.array([255.0, 255.0, 255.0], dtype=np.float32)
        color_hex = _bgr_to_hex(med_bgr)
        contrast_l = abs(fg_core_l - float(bg_lab[0]))
    else:
        bg_luma = float(bg_lab[0])
        color_hex = "#FFFFFF" if bg_luma < 128 else "#222222"

    # 5. Distance Transform 기반 획 두께 비율 + 저대비 가독성 기반 Bold 판정 (2x 업스케일로 양자화 튐 제거)
    stroke_ratio = 0.0
    bold = False
    if np.any(sub_mask > 0) and ink_h >= 6.0:
        sub_mask_2x = cv2.resize(
            sub_mask, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST
        )
        dist_tr = cv2.distanceTransform(sub_mask_2x, cv2.DIST_L2, 5)
        fg_dt = dist_tr[sub_mask_2x > 0]
        if fg_dt.size > 0:
            radius_px = float(np.percentile(fg_dt, 85)) / 2.0
            stroke_width = radius_px * 2.0
            stroke_ratio = stroke_width / ink_h
            sr_thresh = float(np.interp(ink_h, [14.0, 20.0, 28.0], [0.138, 0.130, 0.112]))
            contrast_thresh = 115.0
            if is_dark_bg_light_fg and fg_core_l > 175.0 and ink_w <= ink_h * 12.0:
                # 반투명 배경 위 밝은 단문 라벨('예산 1조 원' 등) Bold 임계값 소폭 완화
                sr_thresh *= 0.90
                contrast_thresh = 128.0
            bold = (stroke_ratio >= sr_thresh) or (contrast_l < contrast_thresh)

    return {
        "ink_mask": roi_mask,
        "inpaint_mask": roi_inpaint_mask,
        "sub_mask": sub_mask,
        "ink_bbox": ink_bbox,
        "ink_w": ink_w,
        "ink_h": ink_h,
        "color_hex": color_hex,
        "bold": bold,
        "stroke_ratio": round(stroke_ratio, 4),
        "is_dark_bg": is_dark_bg_light_fg,
        "contrast_l": round(contrast_l, 1),
    }


def calibrate_font_size_pt(
    text: str,
    ink_h_px: float,
    ink_w_px: float,
    slide_height_in: float,
    img_height_px: int,
    font_ttf_path: str,
    safety_factor: float = 0.995,
    is_bold: bool = False,
) -> float:
    """실제 글자 잉크 치수 + 실제 설치된 TTF의 PIL 렌더링 이진 탐색으로 원본에 최대한 가까운 정밀 폰트 크기(pt) 산출.

    - PIL FreeType `getbbox(text)`로 실제 렌더링 잉크 높이(render_h)와 너비(render_w)를 측정.
    - `render_h <= target_h` AND `render_w <= target_w`를 만족하는 최대 font_px를 4x 오버샘플링 이진 탐색.
    - 원본 대비 시각적 크기를 1:1에 가깝게 유지(`safety_factor=0.995`, 폭 3% 허용).
    """
    clean_text = (text or "").strip()
    if not clean_text or img_height_px <= 0 or slide_height_in <= 0:
        return 10.0

    pt_per_px = (float(slide_height_in) * 72.0) / float(img_height_px)
    # 미세 안티앨리어싱 보정 최소화하여 원본 크기 1:1 근접 유지
    eff_ink_h = max(5.0, float(ink_h_px) - (0.4 if ink_h_px <= 18.0 else 0.15))
    target_h = max(4.0, eff_ink_h)
    target_w = max(4.0, float(ink_w_px)) * 1.03

    oversample = 4
    low = 4.0
    high = max(120.0, target_h * 2.8)
    best_px = target_h

    try:
        _load_pil_font(font_ttf_path, 24)
        for _ in range(20):
            mid = (low + high) * 0.5
            pil_font = _load_pil_font(font_ttf_path, int(round(mid * oversample)))
            bbox = pil_font.getbbox(clean_text)
            if not bbox:
                high = mid
                continue
            render_w = (bbox[2] - bbox[0]) / float(oversample)
            render_h = (bbox[3] - bbox[1]) / float(oversample)

            if render_h <= target_h and render_w <= target_w:
                best_px = mid
                low = mid
            else:
                high = mid
    except Exception as e:
        logger.warning("PIL TTF 폰트 렌더링 보정 실패(%s), 비율 폴백 적용: %s", font_ttf_path, e)
        best_px = target_h / 0.78

    # Bold 적용 시 진짜 Bold TTF(malgunbd 등)가 아닌 Regular TTF이면 PowerPoint 합성 볼드 미세 보정(-1%)
    ttf_low = (font_ttf_path or "").lower()
    is_native_bold_ttf = ("malgunbd" in ttf_low) or ("bold" in ttf_low)
    eff_safety = float(safety_factor) * (0.99 if (is_bold and not is_native_bold_ttf) else 1.0)
    font_pt = best_px * pt_per_px * eff_safety
    return round(float(np.clip(font_pt, 5.0, 120.0)), 1)
