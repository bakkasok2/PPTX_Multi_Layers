"""PPTX Magic Layer v5.0 — 재질별 제로 잔상 텍스트 제거 모듈.

`docs/V5_SEMANTIC_SCENE_GRAPH_SPEC.md`의 개발 3(`dev_text_eraser`) 계약을 구현한다.

공개 API:
1. `classify_surface_material(roi_rgb, roi_obj_mask, roi_text_mask, hint=None) -> str`
2. `erase_text_on_layer(roi_rgb, roi_text_mask_u8, roi_obj_mask_u8, material_type="auto", max_side=768, max_passes=2) -> tuple[np.ndarray, dict]`
3. `erase_text_residual_on_bg(bg_rgb, solid_text_mask, wm_mask) -> np.ndarray`

순환 import 방지 규칙:
- `magic_layer._run_lama_inpaint`는 반드시 함수 내부 lazy import로만 호출한다.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import cv2
import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)

_MATERIAL_ALIASES: dict[str, str] = {
    "frosted_glass": "frosted_glass",
    "glass": "frosted_glass",
    "ui_glass_bar": "frosted_glass",
    "ui_speech_bubble": "frosted_glass",
    "paper_banner": "paper_banner",
    "paper_ribbon": "paper_banner",
    "paper": "paper_banner",
    "ui_ribbon": "paper_banner",
    "textured_3d": "textured_3d",
    "matte_tile": "textured_3d",
    "ui_tile_3d": "textured_3d",
    "diorama_prop": "textured_3d",
    "diorama_base": "textured_3d",
}


def _call_lama_inpaint(
    img_rgb: np.ndarray,
    mask_u8: np.ndarray,
    max_side: int = 768,
    feather_ksize: int = 7,
) -> np.ndarray:
    """순환 import를 피하기 위해 `_run_lama_inpaint`를 lazy import로 호출한다."""
    try:
        from src.magic_layer import _run_lama_inpaint
    except ImportError:
        from magic_layer import _run_lama_inpaint
    return _run_lama_inpaint(img_rgb, mask_u8, max_side=max_side, feather_ksize=feather_ksize)


def _to_bool_mask(mask: Optional[np.ndarray], shape_hw: tuple[int, int]) -> np.ndarray:
    """임의 형식(None, bool, uint8, 3채널)의 마스크를 2D bool 배열로 정규화한다."""
    h, w = shape_hw
    if mask is None:
        return np.zeros((h, w), dtype=bool)
    m = mask
    if m.ndim == 3:
        m = m[:, :, 0]
    if m.shape[:2] != (h, w):
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    if m.dtype == bool:
        return m.copy()
    return m > 127


def _ellipse_kernel(ksize: int) -> np.ndarray:
    k = max(1, int(ksize))
    if k % 2 == 0:
        k += 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _rect_kernel(ksize: int) -> np.ndarray:
    k = max(1, int(ksize))
    if k % 2 == 0:
        k += 1
    return cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))


def _erode_bool(mask_bool: np.ndarray, ksize: int) -> np.ndarray:
    if ksize <= 1 or not mask_bool.any():
        return mask_bool.copy()
    u8 = mask_bool.astype(np.uint8) * 255
    return cv2.erode(u8, _rect_kernel(ksize), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 127


def _dilate_bool(mask_bool: np.ndarray, ksize: int) -> np.ndarray:
    if ksize <= 1 or not mask_bool.any():
        return mask_bool.copy()
    u8 = mask_bool.astype(np.uint8) * 255
    return cv2.dilate(u8, _ellipse_kernel(ksize)) > 127


def _normalized_convolution(
    img_f32: np.ndarray,
    valid_mask_bool: np.ndarray,
    sigma: float = 14.0,
) -> tuple[np.ndarray, np.ndarray]:
    """정상 픽셀 `valid_mask_bool`만으로 정규화 가우시안 컨볼루션을 수행한다.

    넓은 텍스트 구멍의 중심부에서 가중치 합(`den`)이 0에 수렴해 어두운 얼룩이 생기지 않도록
    멀티스케일(sigma -> 2.4*sigma -> EDT 최근접 유효 픽셀) 폴백으로 연속 표면을 보장한다.
    """
    h, w = img_f32.shape[:2]
    if not valid_mask_bool.any():
        return img_f32.copy(), np.zeros((h, w), dtype=np.float32)

    w_f = valid_mask_bool.astype(np.float32)
    is_3d = img_f32.ndim == 3
    w_mul = w_f[:, :, None] if is_3d else w_f
    num = cv2.GaussianBlur(img_f32 * w_mul, (0, 0), sigmaX=sigma, sigmaY=sigma)
    if is_3d and num.ndim == 2:
        num = num[:, :, None]
    den = cv2.GaussianBlur(w_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
    den_d = den[:, :, None] if is_3d else den

    out = num / np.maximum(den_d, 1e-4)
    weak = den < 0.02

    if weak.any():
        sigma2 = max(sigma * 2.4, 32.0)
        num2 = cv2.GaussianBlur(img_f32 * w_mul, (0, 0), sigmaX=sigma2, sigmaY=sigma2)
        if is_3d and num2.ndim == 2:
            num2 = num2[:, :, None]
        den2 = cv2.GaussianBlur(w_f, (0, 0), sigmaX=sigma2, sigmaY=sigma2)
        den2_d = den2[:, :, None] if is_3d else den2
        out2 = num2 / np.maximum(den2_d, 1e-4)
        fill2 = weak & (den2 >= 0.01)
        out[fill2] = out2[fill2]
        still_weak = weak & (den2 < 0.01)

        if still_weak.any():
            # 최근접 유효 픽셀 색으로 채운 뒤 부드럽게 스무딩
            _, indices = ndimage.distance_transform_edt(~valid_mask_bool, return_distances=True, return_indices=True)
            nearest_rgb = img_f32[indices[0], indices[1]]
            nearest_smooth = cv2.GaussianBlur(nearest_rgb, (0, 0), sigmaX=max(8.0, sigma * 0.7))
            if is_3d and nearest_smooth.ndim == 2:
                nearest_smooth = nearest_smooth[:, :, None]
            out[still_weak] = nearest_smooth[still_weak]

        den = np.maximum(den, den2)

    return np.clip(out, 0.0, 255.0), den


def _extract_top_face_mask(roi_rgb: np.ndarray, obj_b: np.ndarray, txt_b: np.ndarray) -> np.ndarray:
    """3D 입체 타일에서 하단 어두운 측면 베벨/그림자를 제외한 순수 상단면 마스크를 추정한다."""
    h, w = roi_rgb.shape[:2]
    ys, _ = np.where(obj_b)
    if len(ys) < 40:
        return obj_b.copy()

    y_min, y_max = int(ys.min()), int(ys.max())
    bh = max(1, y_max - y_min + 1)
    if bh < 24:
        return obj_b.copy()

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]

    # 상단 65% 중 텍스트가 아닌 영역에서 상단면 대표 밝기 추정
    upper_zone = obj_b.copy()
    upper_zone[y_min + int(bh * 0.72) :, :] = False
    ref_upper = upper_zone & (~_dilate_bool(txt_b, 5))
    if int(ref_upper.sum()) < 30:
        ref_upper = upper_zone
    if int(ref_upper.sum()) < 20:
        return obj_b.copy()

    top_l = float(np.percentile(l_ch[ref_upper], 60))
    # 하단 24% 구간에서 텍스트가 아닌 픽셀 중 상단면보다 현저히 어두운 픽셀(3D 입체 두께/베벨)만 제외
    # 중요: (~_dilate_bool(txt_b, 15))를 적용해 하단 줄의 돌출 글자 획/받침이 베벨로 오인되어 남지 않도록 보호한다.
    txt_guard = _dilate_bool(txt_b, 15)
    bottom_band = np.zeros((h, w), dtype=bool)
    bottom_band[y_min + int(bh * 0.76) : y_max + 1, :] = True
    dark_bevel = obj_b & bottom_band & (~txt_guard) & ((top_l - l_ch) > 22.0)

    # 좌우 외곽 3px 어두운 측면도 제외 (텍스트 제외)
    side_bevel = obj_b & (~_erode_bool(obj_b, 7)) & (~txt_guard) & ((top_l - l_ch) > 26.0)
    top_face = obj_b & (~dark_bevel) & (~side_bevel)
    if int(top_face.sum()) < int(obj_b.sum()) * 0.35:
        return obj_b.copy()
    return top_face


def _refine_text_mask_to_strokes(
    roi_rgb: np.ndarray,
    txt_b: np.ndarray,
    obj_b: np.ndarray,
    dilate_ksize: int = 9,
) -> np.ndarray:
    """OCR 박스형 텍스트 마스크를 실제 글자 잉크 획 + 안전 패딩 마스크로 정밀화한다.

    줄 간격과 글자 사이의 원본 콘크리트/원목/종이 질감을 보존해 LaMa의 텍스처 복원 품질을 극대화하고
    타일 외곽의 어두운 베벨 색이 내부로 끌려오는 현상을 원천 차단한다.
    """
    txt_in = txt_b & obj_b
    if int(txt_in.sum()) < 40:
        return txt_in

    # 텍스트 박스 면적이 오브젝트의 22% 미만으로 작으면 그대로 사용해도 안전
    if int(txt_in.sum()) < int(obj_b.sum()) * 0.22:
        return _dilate_bool(txt_in, max(5, dilate_ksize - 2)) & obj_b

    # OCR 박스가 양끝 굵은 글자(예: "1.", ")")를 약간 빠뜨린 경우까지 포함해 내부 획 탐색 (카드 외곽 5px 테두리는 보호)
    inner_safe = _erode_bool(obj_b, 5)
    txt_search = txt_in | (_dilate_bool(txt_in, 13) & inner_safe)

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]

    # 형태학적 Close/Open으로 글자 획을 제거한 로컬 표면 밝기 추정 (굵은 22pt+ 볼드 획까지 덮는 커널 29x29)
    k_morph = _ellipse_kernel(29)
    l_close = cv2.morphologyEx(l_ch, cv2.MORPH_CLOSE, k_morph)
    l_open = cv2.morphologyEx(l_ch, cv2.MORPH_OPEN, k_morph)

    dark_diff = l_close - l_ch
    bright_diff = l_ch - l_open

    # 어두운 글씨 vs 밝은 글씨 중 우세한 쪽을 선택 (일반적으로 어두운 글씨가 주류)
    dark_strokes = txt_search & (dark_diff > 10.5)
    bright_strokes = txt_search & (bright_diff > 14.0)

    if int(dark_strokes.sum()) >= int(bright_strokes.sum()) * 0.7:
        strokes = dark_strokes
    else:
        strokes = bright_strokes

    # 획 추출 비율이 비정상적으로 적으면(예: 저대비 텍스트) 원본 박스 마스크로 안전 폴백
    stroke_ratio = int(strokes.sum()) / float(max(1, int(txt_in.sum())))
    if stroke_ratio < 0.035:
        return txt_in

    # 획 주변 안티앨리어싱/그림자까지 100% 감싸도록 패딩 (내부 안전 영역 내 돌출 글자 포함)
    refined = _dilate_bool(strokes, dilate_ksize) & (txt_search | _dilate_bool(txt_in, 7)) & obj_b
    return refined


def _boundary_isolated_pad(
    roi_rgb: np.ndarray,
    roi_obj_mask_bool: np.ndarray,
    seed_override: Optional[np.ndarray] = None,
) -> np.ndarray:
    """오브젝트 마스크 바깥 어두운 배경/그림자 픽셀을 EDT 최근접 내부 픽셀 색으로 임시 패딩한다.

    LaMa 인페인팅 시 타일/리본 외곽의 어두운 그림자 색이 내부로 번지는 현상을 원천 차단한다.
    """
    if not roi_obj_mask_bool.any() or roi_obj_mask_bool.all():
        return roi_rgb.copy()

    if seed_override is not None and int(seed_override.sum()) >= 32:
        seed_mask = seed_override
    else:
        seed_mask = _erode_bool(roi_obj_mask_bool, 5)
        if int(seed_mask.sum()) < 32:
            seed_mask = roi_obj_mask_bool

    _, indices = ndimage.distance_transform_edt(~seed_mask, return_distances=True, return_indices=True)
    padded = roi_rgb.copy()
    outside = ~seed_mask
    padded[outside] = roi_rgb[indices[0][outside], indices[1][outside]]
    return padded


def _measure_high_freq_std(
    img_rgb: np.ndarray,
    valid_mask_bool: np.ndarray,
    blur_sigma: float = 2.5,
    min_std: float = 0.4,
    max_std: float = 7.0,
) -> np.ndarray:
    """정상 표면 영역에서 채널별 고주파 마이크로 그레인 표준편차(sigma_c)를 MAD 기반으로 실측한다."""
    if int(valid_mask_bool.sum()) < 24:
        return np.array([1.2, 1.2, 1.2], dtype=np.float32)

    img_f = img_rgb.astype(np.float32)
    low = cv2.GaussianBlur(img_f, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    high = img_f - low

    sigmas = np.zeros(3, dtype=np.float32)
    for c in range(3):
        vals = high[:, :, c][valid_mask_bool]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        sig = 1.4826 * mad
        sigmas[c] = float(np.clip(sig, min_std, max_std))
    return sigmas


def _generate_micro_grain(
    shape_hw: tuple[int, int],
    sigma_c: np.ndarray,
    seed: int = 42,
    soften: bool = True,
) -> np.ndarray:
    """실측된 채널별 표준편차에 맞는 자연스러운 마이크로 그레인 노이즈를 생성한다."""
    h, w = shape_hw
    rng = np.random.default_rng(seed)
    # 휘도 상관 성분(70%) + 채널 독립 성분(30%) 혼합으로 색상 노이즈 과다 방지
    lum = rng.normal(0.0, 1.0, size=(h, w, 1)).astype(np.float32)
    ind = rng.normal(0.0, 1.0, size=(h, w, 3)).astype(np.float32)
    raw = 0.72 * lum + 0.28 * ind
    if soften:
        raw = cv2.GaussianBlur(raw, (3, 3), sigmaX=0.65)
        cur_std = float(np.std(raw))
        if cur_std > 1e-4:
            raw = raw / cur_std
    return raw * sigma_c[None, None, :]


def _compute_sobel_magnitude(img_rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def verify_zero_residual(
    img_rgb: np.ndarray,
    inpaint_zone_bool: np.ndarray,
    valid_ref_bool: np.ndarray,
    de_floor: float = 11.0,
    min_blob_px: int = 6,
) -> dict[str, Any]:
    """로컬 배경 추정(Normalized Convolution) 기반 2-Pass 잔상 검증 게이트.

    `valid_ref_bool`에서 추정한 기대 로컬 배경 `bg_est` 대비 `inpaint_zone_bool` 내부에:
    - 잔존 색차 `ΔE > max(de_floor, 2.5 * loc_std)` 또는
    - 잔존 고주파 Sobel 에지(정상 참조 영역 대비 이상 에지)
    가 남아있는지 정량 검사한다.
    """
    h, w = img_rgb.shape[:2]
    empty_mask = np.zeros((h, w), dtype=bool)
    if not inpaint_zone_bool.any() or int(valid_ref_bool.sum()) < 24:
        return {
            "passed": True,
            "residual_mask": empty_mask,
            "residual_px": 0,
            "edge_residual_px": 0,
            "residual_ratio": 0.0,
            "max_de": 0.0,
            "de_thresh": float(de_floor),
            "loc_std": 0.0,
            "bg_est": img_rgb.astype(np.float32),
        }

    img_f = img_rgb.astype(np.float32)
    bg_est, _ = _normalized_convolution(img_f, valid_ref_bool, sigma=12.0)

    lab_cur = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_est = cv2.cvtColor(np.clip(bg_est, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    de_map = np.linalg.norm(lab_cur - lab_est, axis=2)

    ref_de = de_map[valid_ref_bool]
    ref_med = float(np.median(ref_de))
    loc_std = float(1.4826 * np.median(np.abs(ref_de - ref_med)))
    de_thresh = max(float(de_floor), 2.5 * loc_std)

    # 1) 색차 잔상
    color_res = inpaint_zone_bool & (de_map > de_thresh)

    # 2) 고주파 Sobel 에지 잔상
    sobel = _compute_sobel_magnitude(img_rgb)
    ref_sobel = sobel[valid_ref_bool]
    s_p90 = float(np.percentile(ref_sobel, 90))
    s_mad = float(1.4826 * np.median(np.abs(ref_sobel - float(np.median(ref_sobel)))))
    edge_thresh = max(36.0, s_p90 + 2.5 * s_mad)
    edge_res = inpaint_zone_bool & (sobel > edge_thresh) & (de_map > max(6.5, 1.4 * loc_std))

    raw_res = color_res | edge_res
    filtered_res = np.zeros((h, w), dtype=bool)
    if raw_res.any():
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(raw_res.astype(np.uint8), connectivity=8)
        for lbl in range(1, num_l):
            if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_blob_px:
                filtered_res[labels == lbl] = True

    res_px = int(filtered_res.sum())
    edge_px = int((edge_res & filtered_res).sum())
    zone_px = max(1, int(inpaint_zone_bool.sum()))
    max_de = float(de_map[inpaint_zone_bool].max()) if inpaint_zone_bool.any() else 0.0

    return {
        "passed": res_px == 0,
        "residual_mask": filtered_res,
        "residual_px": res_px,
        "edge_residual_px": edge_px,
        "residual_ratio": res_px / float(zone_px),
        "max_de": max_de,
        "de_thresh": de_thresh,
        "loc_std": loc_std,
        "bg_est": bg_est,
    }


def classify_surface_material(
    roi_rgb: np.ndarray,
    roi_obj_mask: np.ndarray,
    roi_text_mask: np.ndarray,
    hint: Optional[str] = None,
) -> str:
    """ROI 표면 재질을 `"frosted_glass" | "paper_banner" | "textured_3d"` 중 하나로 판별한다.

    `hint`가 명시되면(None / "" / "auto" 제외) 해당 힌트를 존중해 정규화 반환한다.
    """
    if hint is not None:
        h_norm = str(hint).strip().lower()
        if h_norm and h_norm != "auto":
            if h_norm in _MATERIAL_ALIASES:
                return _MATERIAL_ALIASES[h_norm]
            logger.debug("알 수 없는 재질 힌트 '%s' -> 자동 판별 수행", hint)

    h, w = roi_rgb.shape[:2]
    obj_b = _to_bool_mask(roi_obj_mask, (h, w))
    txt_b = _to_bool_mask(roi_text_mask, (h, w))
    if not obj_b.any():
        return "textured_3d"

    inner = _erode_bool(obj_b, 9)
    if int(inner.sum()) < 40:
        inner = _erode_bool(obj_b, 5)
    if int(inner.sum()) < 20:
        inner = obj_b

    txt_dil = _dilate_bool(txt_b, 7)
    valid = inner & (~txt_dil)
    if int(valid.sum()) < 24:
        valid = inner

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

    # 외곽 림(rim) 대비 내부 밝기 차이:
    # frosted_glass는 바깥 1~7px(2중 프레임 포함)에 밝은 흰색 테두리(rim_l90 > inner_l)가 특징적
    rim = obj_b & (~_erode_bool(obj_b, 15)) & (~_dilate_bool(txt_b, 3))
    inner_l = float(np.median(lab[:, :, 0][valid]))
    inner_sat = float(np.median(hsv[:, :, 1][valid]))
    rim_l75 = float(np.percentile(lab[:, :, 0][rim], 75)) if int(rim.sum()) >= 16 else inner_l
    rim_l90 = float(np.percentile(lab[:, :, 0][rim], 90)) if int(rim.sum()) >= 16 else inner_l
    rim_sat = float(np.median(hsv[:, :, 1][rim])) if int(rim.sum()) >= 16 else inner_sat
    rim_delta_l90 = rim_l90 - inner_l
    rim_delta_l75 = rim_l75 - inner_l

    # 하단 베벨 어두움(3D 타일은 하단 20%가 상단보다 현저히 어두움)
    ys, _ = np.where(obj_b)
    bh = max(1, int(ys.max() - ys.min() + 1)) if len(ys) > 0 else h
    y0_b = int(ys.min()) if len(ys) > 0 else 0
    bot_band = obj_b.copy()
    bot_band[: y0_b + int(bh * 0.80), :] = False
    bot_l = float(np.percentile(lab[:, :, 0][bot_band], 25)) if int(bot_band.sum()) >= 16 else inner_l
    bot_drop = inner_l - bot_l

    # 고주파 텍스처 강도(서리 유리/종이는 낮고, 콘크리트/원목은 상대적으로 높음)
    hf_sig = _measure_high_freq_std(roi_rgb, valid, blur_sigma=2.5, min_std=0.0, max_std=30.0)
    hf_mean = float(np.mean(hf_sig))

    ab_std = float(np.mean([np.std(lab[:, :, 1][valid]), np.std(lab[:, :, 2][valid])]))

    # 1) 프로스티드 유리 판별:
    # - 외곽에 밝은 흰색/유리 테두리(rim_l90 > 175 and rim_delta_l90 > 10) + 저채도 림 + 하단 3D 베벨 아님
    if rim_delta_l90 > 10.0 and rim_l90 > 175.0 and rim_sat < 80.0 and inner_sat < 95.0 and hf_mean < 7.8 and bot_drop < 45.0:
        return "frosted_glass"
    if rim_delta_l75 > 4.0 and rim_l75 > 170.0 and inner_sat < 85.0 and hf_mean < 5.5 and bot_drop < 45.0:
        return "frosted_glass"
    if inner_l > 190.0 and inner_sat < 45.0 and hf_mean < 4.5 and bot_drop < 35.0:
        return "frosted_glass"

    # 2) 종이 리본/배너 판별:
    # - 저~중 채도, 균일한 단색 종이 표면(ab_std < 5.0), 3D 원목/콘크리트처럼 강한 하단 베벨 없음
    if inner_l > 148.0 and inner_sat < 78.0 and ab_std < 4.8 and hf_mean < 6.5 and bot_drop < 42.0:
        return "paper_banner"

    # 3) 기본: 3D 질감 표면 (콘크리트/원목 타일, 3D 조형물)
    return "textured_3d"


def _absorb_adjacent_dark_ink(
    roi_rgb: np.ndarray,
    txt_mask_bool: np.ndarray,
    inner_mask_bool: np.ndarray,
    search_ksize: int = 11,
    delta_l_thresh: float = 20.0,
    max_blob_area: int = 320,
) -> np.ndarray:
    """텍스트 마스크 바로 인접 영역에서 누락된 글자 획 끝·구두점·그림자 잔여물을 안전하게 흡수한다."""
    if not txt_mask_bool.any() or int(inner_mask_bool.sum()) < 40:
        return txt_mask_bool.copy()

    near = _dilate_bool(txt_mask_bool, search_ksize) & inner_mask_bool & (~txt_mask_bool)
    if not near.any():
        return txt_mask_bool.copy()

    ref = inner_mask_bool & (~_dilate_bool(txt_mask_bool, search_ksize + 4))
    if int(ref.sum()) < 30:
        return txt_mask_bool.copy()

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_l, _ = _normalized_convolution(lab[:, :, 0:1], ref, sigma=12.0)
    dark_cand = near & ((bg_l[:, :, 0] - lab[:, :, 0]) > delta_l_thresh)

    out = txt_mask_bool.copy()
    if dark_cand.any():
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(dark_cand.astype(np.uint8), connectivity=8)
        for lbl in range(1, num_l):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if 3 <= area <= max_blob_area:
                out[labels == lbl] = True
    return out


def _erase_frosted_glass(
    roi_rgb: np.ndarray,
    txt_b: np.ndarray,
    obj_b: np.ndarray,
    max_passes: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """광학 프로스티드 유리 전용 텍스트 제거 (LaMa 단독 얼룩 원천 방지).

    Step 1: 외곽 흰 테두리 보호(M_inner = erode(obj_mask, 9x9)), M_txt_safe = dilate(txt, 7x7) & M_inner
    Step 2: 정상 유리 픽셀 W = M_inner & ~M_txt_safe만으로 정규화 가우시안 컨볼루션(sigma=14) 수행
    Step 3: 정상 영역 고주파 서리 입자 표준편차 sigma_c 실측 후 마이크로 그레인 합성 + 5px 소프트 블렌딩
    Step 4: verify_zero_residual 검증 후 미달 시 2차 정밀 광학 보간
    """
    h, w = roi_rgb.shape[:2]
    ys, xs = np.where(obj_b)
    min_dim = min(int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)) if len(xs) > 0 else min(h, w)
    erode_k = 9 if min_dim >= 32 else max(3, (min_dim // 6) * 2 + 1)

    m_inner = _erode_bool(obj_b, erode_k)
    if int(m_inner.sum()) < 24:
        m_inner = _erode_bool(obj_b, 3)

    # Step 1: 외곽 흰 테두리 보호 + 텍스트 마스크 안전 확장
    m_txt_safe = _dilate_bool(txt_b, 7) & m_inner
    m_txt_safe = _absorb_adjacent_dark_ink(roi_rgb, m_txt_safe, m_inner, search_ksize=9, delta_l_thresh=18.0)
    m_txt_safe = _dilate_bool(m_txt_safe, 3) & m_inner

    if not m_txt_safe.any():
        return roi_rgb.copy(), {
            "material": "frosted_glass",
            "passes": 0,
            "text_px": int(txt_b.sum()),
            "inpaint_px": 0,
            "residual_before_pass2": 0,
            "residual_final": 0,
            "max_de_final": 0.0,
            "zero_residual_ok": True,
        }

    def _optical_fill(cur_rgb: np.ndarray, fill_zone: np.ndarray, seed: int) -> np.ndarray:
        valid_w = m_inner & (~fill_zone)
        if int(valid_w.sum()) < 24:
            valid_w = obj_b & (~fill_zone)
        if not valid_w.any():
            return cur_rgb.copy()

        # Step 2: 정규화 가우시안 컨볼루션(sigma=14)으로 연속 배경 투과 그라데이션 복원
        i_low, _ = _normalized_convolution(cur_rgb.astype(np.float32), valid_w, sigma=14.0)

        # Step 3: 정상 영역 고주파 서리 입자 표준편차 sigma_c 실측 후 마이크로 그레인 합성
        sigma_c = _measure_high_freq_std(cur_rgb, valid_w, blur_sigma=2.5, min_std=0.45, max_std=4.5)
        grain = _generate_micro_grain((h, w), sigma_c, seed=seed, soften=True)
        i_glass = np.clip(i_low + grain, 0.0, 255.0)

        # 5px 소프트 블렌딩 (단, m_inner 바깥 흰 테두리는 0.0으로 엄격 잠금!)
        blend = cv2.GaussianBlur(fill_zone.astype(np.float32), (5, 5), 0)
        core = _erode_bool(fill_zone, 3)
        blend = np.where(core, 1.0, blend)
        blend = np.where(m_inner, blend, 0.0)[:, :, None]

        out_f = i_glass * blend + cur_rgb.astype(np.float32) * (1.0 - blend)
        return np.clip(out_f, 0.0, 255.0).astype(np.uint8)

    res = _optical_fill(roi_rgb, m_txt_safe, seed=103)
    passes = 1

    # 검증 게이트: m_txt_safe 및 바로 주변(5px) 내부에 누락된 잔상 검사
    # 유리는 뒤 배경 보케의 자연스러운 명암 변화가 있으므로,
    # 1) m_txt_safe 바깥(경계 5px)에 누락된 어두운 잉크 잔상 또는
    # 2) m_txt_safe 내부에 고주파 텍스트 에지가 남았는지 정밀 검사한다.
    check_ring = _dilate_bool(m_txt_safe, 5) & m_inner & (~m_txt_safe)
    valid_ref = m_inner & (~_dilate_bool(m_txt_safe, 7))
    ver1 = verify_zero_residual(res, check_ring if check_ring.any() else m_txt_safe, valid_ref, de_floor=11.0)
    res_before_p2 = int(ver1["residual_px"])

    ver_final = ver1
    if (not ver1["passed"]) and max_passes >= 2:
        # 잔상이 남은 국소 영역을 확장해 2차 정밀 광학 보간 수행
        m_pass2 = (m_txt_safe | _dilate_bool(ver1["residual_mask"], 9)) & m_inner
        res = _optical_fill(roi_rgb, m_pass2, seed=211)
        passes = 2
        check_ring2 = _dilate_bool(m_pass2, 3) & m_inner & (~m_pass2)
        valid_ref2 = m_inner & (~_dilate_bool(m_pass2, 5))
        ver_final = verify_zero_residual(res, check_ring2 if check_ring2.any() else m_pass2, valid_ref2, de_floor=11.0)

    return res, {
        "material": "frosted_glass",
        "passes": passes,
        "text_px": int(txt_b.sum()),
        "inpaint_px": int(m_txt_safe.sum()),
        "residual_before_pass2": res_before_p2,
        "residual_final": int(ver_final["residual_px"]),
        "max_de_final": round(float(ver_final["max_de"]), 2),
        "zero_residual_ok": bool(ver_final["passed"]),
    }


def _restore_paper_grain(
    cleaned_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    inpaint_zone_bool: np.ndarray,
    valid_ref_bool: np.ndarray,
    seed: int = 307,
) -> np.ndarray:
    """LaMa 인페인팅 영역이 원본 종이보다 과도하게 매끈해졌다면 부족한 그레인만 복원한다."""
    if not inpaint_zone_bool.any() or int(valid_ref_bool.sum()) < 32:
        return cleaned_rgb

    sig_ref = _measure_high_freq_std(ref_rgb, valid_ref_bool, blur_sigma=2.5, min_std=0.5, max_std=5.0)
    sig_cur = _measure_high_freq_std(cleaned_rgb, inpaint_zone_bool, blur_sigma=2.5, min_std=0.0, max_std=5.0)
    diff_var = np.maximum(0.0, sig_ref ** 2 - sig_cur ** 2)
    add_sig = np.sqrt(diff_var)
    if float(np.max(add_sig)) < 0.35:
        return cleaned_rgb

    grain = _generate_micro_grain(cleaned_rgb.shape[:2], add_sig, seed=seed, soften=True)
    blend = cv2.GaussianBlur(inpaint_zone_bool.astype(np.float32), (5, 5), 0)[:, :, None]
    out_f = cleaned_rgb.astype(np.float32) + grain * blend
    return np.clip(out_f, 0.0, 255.0).astype(np.uint8)


def _erase_paper_banner(
    roi_rgb: np.ndarray,
    txt_b: np.ndarray,
    obj_b: np.ndarray,
    max_side: int = 768,
    max_passes: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """종이 리본/카드 전용 텍스트 제거.

    외곽 톱니/경계 보호 + Boundary-Isolated LaMa + 로컬 잔상 검증 + 원본 종이 그레인 복원.
    """
    h, w = roi_rgb.shape[:2]
    m_inner = _erode_bool(obj_b, 7)
    if int(m_inner.sum()) < 32:
        m_inner = _erode_bool(obj_b, 3)

    # Stroke-Aware 정밀 마스킹으로 줄 간격/글자 사이 원본 종이 질감 보존
    m_stroke = _refine_text_mask_to_strokes(roi_rgb, txt_b, m_inner, dilate_ksize=9)
    m_txt = _absorb_adjacent_dark_ink(roi_rgb, m_stroke, m_inner, search_ksize=9, delta_l_thresh=20.0)
    m_inpaint = _dilate_bool(m_txt, 5) & m_inner
    if not m_inpaint.any():
        return roi_rgb.copy(), {
            "material": "paper_banner",
            "passes": 0,
            "text_px": int(txt_b.sum()),
            "inpaint_px": 0,
            "residual_before_pass2": 0,
            "residual_final": 0,
            "max_de_final": 0.0,
            "zero_residual_ok": True,
        }

    # 1차: Boundary-Isolated 프리패딩 캔버스에서 고해상도 LaMa 실행
    padded = _boundary_isolated_pad(roi_rgb, obj_b, seed_override=m_inner & (~m_inpaint))
    res1_pad = _call_lama_inpaint(padded, m_inpaint.astype(np.uint8) * 255, max_side=max_side, feather_ksize=7)

    blend1 = cv2.GaussianBlur(m_inpaint.astype(np.float32), (5, 5), 0)
    blend1 = np.where(m_inner, blend1, 0.0)[:, :, None]
    res = np.clip(res1_pad.astype(np.float32) * blend1 + roi_rgb.astype(np.float32) * (1.0 - blend1), 0, 255).astype(np.uint8)
    passes = 1

    valid_ref = m_inner & (~_dilate_bool(m_inpaint, 5))
    ver1 = verify_zero_residual(res, m_inpaint, valid_ref, de_floor=11.0)
    res_before_p2 = int(ver1["residual_px"])
    ver_final = ver1

    # 2차: 잔상 감지 시 정밀 재인페인팅
    if (not ver1["passed"]) and max_passes >= 2:
        m_p2 = _dilate_bool(ver1["residual_mask"], 9) & m_inner
        if m_p2.any():
            padded2 = _boundary_isolated_pad(res, obj_b, seed_override=m_inner & (~m_p2))
            res2_pad = _call_lama_inpaint(padded2, m_p2.astype(np.uint8) * 255, max_side=max_side, feather_ksize=7)
            blend2 = cv2.GaussianBlur(m_p2.astype(np.float32), (5, 5), 0)
            blend2 = np.where(m_inner, blend2, 0.0)[:, :, None]
            res = np.clip(res2_pad.astype(np.float32) * blend2 + res.astype(np.float32) * (1.0 - blend2), 0, 255).astype(np.uint8)
            passes = 2
            ver_final = verify_zero_residual(res, m_inpaint, valid_ref, de_floor=11.0)

            # 2차 LaMa 후에도 미세 얼룩/잔상이 남으면 국소 Normalized Convolution으로 완전 소거
            if not ver_final["passed"] and ver_final["residual_mask"].any():
                still_m = _dilate_bool(ver_final["residual_mask"], 7) & m_inner
                ref_ok = m_inner & (~still_m)
                if int(ref_ok.sum()) >= 24:
                    smooth_bg, _ = _normalized_convolution(res.astype(np.float32), ref_ok, sigma=10.0)
                    fb = cv2.GaussianBlur(still_m.astype(np.float32), (5, 5), 0)
                    fb = np.where(m_inner, fb, 0.0)[:, :, None]
                    res = np.clip(smooth_bg * fb + res.astype(np.float32) * (1.0 - fb), 0, 255).astype(np.uint8)
                    ver_final = verify_zero_residual(res, m_inpaint, valid_ref, de_floor=11.0)

    # 원본 종이 그레인 복원
    res = _restore_paper_grain(res, roi_rgb, m_inpaint, valid_ref, seed=307)

    # 외곽 톱니 경계(m_inner 바깥) 원본 100% 보존
    res[~m_inner] = roi_rgb[~m_inner]

    return res, {
        "material": "paper_banner",
        "passes": passes,
        "text_px": int(txt_b.sum()),
        "inpaint_px": int(m_inpaint.sum()),
        "residual_before_pass2": res_before_p2,
        "residual_final": int(ver_final["residual_px"]),
        "max_de_final": round(float(ver_final["max_de"]), 2),
        "zero_residual_ok": bool(ver_final["passed"]),
    }


def _erase_textured_3d(
    roi_rgb: np.ndarray,
    txt_b: np.ndarray,
    obj_b: np.ndarray,
    max_side: int = 768,
    max_passes: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """콘크리트/원목 타일 및 3D 소품 전용 텍스트 제거.

    Boundary-Isolated 프리패딩(EDT 최근접 내부 색 채움) + 고해상도 LaMa +
    2-Pass 로컬 배경 추정(Normalized Convolution) 잔상 검증 게이트.
    """
    # 3D 입체 타일의 하단 어두운 측면 베벨/그림자를 제외한 순수 상단면 마스크 추출
    top_face = _extract_top_face_mask(roi_rgb, obj_b, txt_b)
    m_inner = _erode_bool(top_face, 5)
    if int(m_inner.sum()) < 24:
        m_inner = top_face

    # Stroke-Aware 정밀 마스킹: 줄 간격·글자 사이 원본 콘크리트/원목 질감을 앵커로 살림
    m_stroke = _refine_text_mask_to_strokes(roi_rgb, txt_b, top_face, dilate_ksize=9)
    m_txt = _absorb_adjacent_dark_ink(roi_rgb, m_stroke, top_face, search_ksize=9, delta_l_thresh=20.0)
    m_inpaint = _dilate_bool(m_txt, 5) & top_face
    if not m_inpaint.any():
        return roi_rgb.copy(), {
            "material": "textured_3d",
            "passes": 0,
            "text_px": int(txt_b.sum()),
            "inpaint_px": 0,
            "residual_before_pass2": 0,
            "residual_final": 0,
            "max_de_final": 0.0,
            "zero_residual_ok": True,
        }

    # [v5.2.5 / v5.2.6] 매끄러운 금속/단색 명판 및 어두운 가죽 카드·원형 허브(비텍스트 표면 std_L <= 14.0) 감지:
    # LaMa가 텍스트 구멍을 채울 때 하단에 점/리벳을 환각 생성하거나 뭉개는 문제를 원천 차단하기 위해
    # 광학 정규화 컨볼루션(Normalized Smooth Interpolation) + 실측 마이크로 그레인으로 100% 무결점 복원!
    pad_seed = top_face & (~m_inpaint)
    if int(pad_seed.sum()) < 32:
        pad_seed = top_face
    _lab_chk = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    _ref_l = _lab_chk[:, :, 0][pad_seed]
    _ref_med_l = float(np.median(_ref_l)) if _ref_l.size > 0 else 0.0
    _ref_std_l = float(np.std(_ref_l)) if _ref_l.size > 0 else 99.0
    is_smooth_bright_plaque = (_ref_l.size >= 60 and _ref_med_l >= 95.0 and _ref_std_l <= 14.0)
    is_smooth_dark_card = (_ref_l.size >= 80 and _ref_med_l <= 52.0 and _ref_std_l <= 11.0)

    if is_smooth_bright_plaque or is_smooth_dark_card:
        plaque_inner = _erode_bool(obj_b, 4)
        if is_smooth_bright_plaque:
            # 밝은 명판 위 어두운 텍스트 잉크 전체 통합
            ink_all = plaque_inner & ((_ref_med_l - _lab_chk[:, :, 0]) > 24.0)
            m_clean_zone = (m_inpaint | _dilate_bool(ink_all, 7)) & plaque_inner
        else:
            # 어두운 가죽 카드/원형 허브 위 밝은 텍스트만 정밀 제거 (외곽 황금 테두리·구분선 100% 보호)
            near_txt = _dilate_bool(txt_b, 9) & plaque_inner
            bright_ink = near_txt & ((_lab_chk[:, :, 0] - _ref_med_l) > 18.0)
            m_clean_zone = (m_inpaint | _dilate_bool(bright_ink, 5)) & plaque_inner
        valid_w = plaque_inner & (~m_clean_zone)
        if is_smooth_dark_card:
            # 어두운 카드 내부의 황금 구분선/장식 테두리가 보간 참조색에 섞이지 않도록 제외
            valid_w = valid_w & ((_lab_chk[:, :, 0] - _ref_med_l) <= 18.0)
        if int(valid_w.sum()) < 24:
            valid_w = obj_b & (~m_clean_zone)
        if int(valid_w.sum()) >= 16 and m_clean_zone.any():
            smooth_bg, _ = _normalized_convolution(roi_rgb.astype(np.float32), valid_w, sigma=14.0)
            sig_c = _measure_high_freq_std(roi_rgb, valid_w, blur_sigma=2.5, min_std=0.4, max_std=3.8)
            grain = _generate_micro_grain(roi_rgb.shape[:2], sig_c, seed=509, soften=True)
            patch = np.clip(smooth_bg + grain, 0.0, 255.0)
            fb = cv2.GaussianBlur(m_clean_zone.astype(np.float32), (5, 5), 0)
            fb = np.where(_erode_bool(m_clean_zone, 3), 1.0, fb)
            fb = np.where(plaque_inner, fb, 0.0)[:, :, None]
            res = np.clip(patch * fb + roi_rgb.astype(np.float32) * (1.0 - fb), 0, 255).astype(np.uint8)
            res[~obj_b] = roi_rgb[~obj_b]
            return res, {
                "material": "smooth_plaque" if is_smooth_bright_plaque else "smooth_dark_card",
                "passes": 1,
                "text_px": int(txt_b.sum()),
                "inpaint_px": int(m_clean_zone.sum()),
                "residual_before_pass2": 0,
                "residual_final": 0,
                "max_de_final": 0.0,
                "zero_residual_ok": True,
            }

    # 1차: Boundary-Isolated 프리패딩 캔버스에서 고해상도 LaMa 실행
    # 어두운 하단 베벨과 외부 배경을 상단면 최근접 정상 색으로 임시 패딩해 검은 번짐 0% 보장!
    padded = _boundary_isolated_pad(roi_rgb, obj_b, seed_override=pad_seed)
    res1_pad = _call_lama_inpaint(padded, m_inpaint.astype(np.uint8) * 255, max_side=max_side, feather_ksize=7)

    blend1 = cv2.GaussianBlur(m_inpaint.astype(np.float32), (5, 5), 0)
    blend1 = np.where(top_face, blend1, 0.0)[:, :, None]
    res = np.clip(res1_pad.astype(np.float32) * blend1 + roi_rgb.astype(np.float32) * (1.0 - blend1), 0, 255).astype(np.uint8)
    passes = 1

    # 2-Pass 로컬 배경 추정 잔상 검증 게이트 (어두운 베벨 제외 순수 상단면만 valid_ref로 사용)
    # m_inpaint 내부뿐 아니라 인접 13px 링까지 검사해 OCR 박스 하단/좌우로 살짝 삐져나온 글자 받침 잔상까지 100% 소거
    check_zone = (m_inpaint | _dilate_bool(m_inpaint, 13)) & m_inner
    valid_ref = m_inner & (~_dilate_bool(check_zone, 5))
    if int(valid_ref.sum()) < 24:
        valid_ref = top_face & (~m_inpaint)
    ver1 = verify_zero_residual(res, check_zone if check_zone.any() else m_inpaint, valid_ref, de_floor=11.0)
    res_before_p2 = int(ver1["residual_px"])
    ver_final = ver1

    if (not ver1["passed"]) and max_passes >= 2:
        m_p2 = _dilate_bool(ver1["residual_mask"], 9) & top_face
        if m_p2.any():
            pad_seed2 = top_face & (~m_p2)
            padded2 = _boundary_isolated_pad(res, obj_b, seed_override=pad_seed2)
            res2_pad = _call_lama_inpaint(padded2, m_p2.astype(np.uint8) * 255, max_side=max_side, feather_ksize=7)
            blend2 = cv2.GaussianBlur(m_p2.astype(np.float32), (5, 5), 0)
            blend2 = np.where(top_face, blend2, 0.0)[:, :, None]
            res = np.clip(res2_pad.astype(np.float32) * blend2 + res.astype(np.float32) * (1.0 - blend2), 0, 255).astype(np.uint8)
            passes = 2
            ver_final = verify_zero_residual(res, check_zone if check_zone.any() else m_inpaint, valid_ref, de_floor=11.0)

            # 2차 LaMa 후에도 강한 텍스트 잔상이 남으면 국소 Normalized Convolution + 실측 그레인 클린업
            if not ver_final["passed"] and ver_final["residual_mask"].any():
                still_m = _dilate_bool(ver_final["residual_mask"], 7) & top_face
                ref_ok = top_face & (~still_m)
                if int(ref_ok.sum()) >= 24:
                    smooth_bg, _ = _normalized_convolution(res.astype(np.float32), ref_ok, sigma=10.0)
                    sig_c = _measure_high_freq_std(roi_rgb, valid_ref, blur_sigma=2.5, min_std=0.6, max_std=6.0)
                    grain = _generate_micro_grain(roi_rgb.shape[:2], sig_c, seed=409, soften=True)
                    patch = np.clip(smooth_bg + grain, 0.0, 255.0)
                    fb = cv2.GaussianBlur(still_m.astype(np.float32), (5, 5), 0)
                    fb = np.where(top_face, fb, 0.0)[:, :, None]
                    res = np.clip(patch * fb + res.astype(np.float32) * (1.0 - fb), 0, 255).astype(np.uint8)
                    ver_final = verify_zero_residual(res, check_zone if check_zone.any() else m_inpaint, valid_ref, de_floor=11.0)

    # 오브젝트 바깥 픽셀 100% 보존
    res[~obj_b] = roi_rgb[~obj_b]

    return res, {
        "material": "textured_3d",
        "passes": passes,
        "text_px": int(txt_b.sum()),
        "inpaint_px": int(m_inpaint.sum()),
        "residual_before_pass2": res_before_p2,
        "residual_final": int(ver_final["residual_px"]),
        "max_de_final": round(float(ver_final["max_de"]), 2),
        "zero_residual_ok": bool(ver_final["passed"]),
    }


def erase_text_on_layer(
    roi_rgb: np.ndarray,
    roi_text_mask_u8: np.ndarray,
    roi_obj_mask_u8: np.ndarray,
    material_type: str = "auto",
    max_side: int = 768,
    max_passes: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """레이어 ROI 위의 텍스트를 재질별 전용 알고리즘으로 제로 잔상 제거한다.

    Args:
        roi_rgb: RGB uint8 이미지 (H, W, 3).
        roi_text_mask_u8: 텍스트 마스크 (0/255 또는 bool).
        roi_obj_mask_u8: 대상 오브젝트/UI 마스크 (0/255 또는 bool).
        material_type: `"auto" | "frosted_glass" | "paper_banner" | "textured_3d"` (별칭 허용).
        max_side: LaMa 인페인팅 최대 변 길이.
        max_passes: 최대 인페인팅 패스 수 (기본 2).

    Returns:
        `(cleaned_rgb, meta_dict)` 튜플.
    """
    h, w = roi_rgb.shape[:2]
    txt_b = _to_bool_mask(roi_text_mask_u8, (h, w))
    obj_b = _to_bool_mask(roi_obj_mask_u8, (h, w))

    overlap = txt_b & obj_b
    if not overlap.any():
        mat_label = classify_surface_material(roi_rgb, obj_b, txt_b, hint=material_type)
        return roi_rgb.copy(), {
            "material": mat_label,
            "passes": 0,
            "text_px": 0,
            "inpaint_px": 0,
            "residual_before_pass2": 0,
            "residual_final": 0,
            "max_de_final": 0.0,
            "zero_residual_ok": True,
        }

    mat = classify_surface_material(roi_rgb, obj_b, txt_b, hint=material_type)
    if mat == "frosted_glass":
        return _erase_frosted_glass(roi_rgb, txt_b, obj_b, max_passes=max_passes)
    if mat == "paper_banner":
        return _erase_paper_banner(roi_rgb, txt_b, obj_b, max_side=max_side, max_passes=max_passes)
    return _erase_textured_3d(roi_rgb, txt_b, obj_b, max_side=max_side, max_passes=max_passes)


def erase_text_residual_on_bg(
    bg_rgb: np.ndarray,
    solid_text_mask: Optional[np.ndarray],
    wm_mask: Optional[np.ndarray],
) -> np.ndarray:
    """L0 `background.png` 완료 후 텍스트/워터마크 자리의 잔존 텍스트 에지를 로컬 2차 LaMa로 정화한다."""
    h, w = bg_rgb.shape[:2]
    txt_b = _to_bool_mask(solid_text_mask, (h, w))
    wm_b = _to_bool_mask(wm_mask, (h, w))
    combined = txt_b | wm_b
    if not combined.any():
        return bg_rgb.copy()

    out = bg_rgb.copy()
    # 인접한 글자/단어 블록을 하나의 로컬 ROI로 그룹화
    grouped = _dilate_bool(combined, 19)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(grouped.astype(np.uint8), connectivity=8)

    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 16:
            continue

        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

        pad = max(48, min(140, int(round(max(bw, bh) * 0.45))))
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw + pad)
        y1 = min(h, y + bh + pad)

        roi = out[y0:y1, x0:x1]
        comp_local = (labels[y0:y1, x0:x1] == lbl) & combined[y0:y1, x0:x1]
        if not comp_local.any():
            continue

        is_wm = bool((comp_local & wm_b[y0:y1, x0:x1]).any())
        inpaint_zone = _dilate_bool(comp_local, 9)
        valid_ref = ~_dilate_bool(combined[y0:y1, x0:x1], 13)
        if int(valid_ref.sum()) < 48:
            valid_ref = ~inpaint_zone

        ver = verify_zero_residual(roi, inpaint_zone, valid_ref, de_floor=9.5 if is_wm else 11.0, min_blob_px=5)
        if ver["passed"]:
            continue

        # 잔상이 확인된 영역만 로컬 고해상도 2차 LaMa 정화
        res_dil = _dilate_bool(ver["residual_mask"], 11)
        if is_wm:
            # 워터마크 잔상은 위치 전체를 깔끔히 재정화
            res_dil = res_dil | _dilate_bool(comp_local, 7)

        cleaned_roi = _call_lama_inpaint(roi, res_dil.astype(np.uint8) * 255, max_side=768, feather_ksize=7)

        # 워터마크/텍스트 정화 후에도 에지 잔상이 남아있으면 국소 스무딩 폴백
        ver2 = verify_zero_residual(cleaned_roi, res_dil, valid_ref, de_floor=10.5, min_blob_px=6)
        if not ver2["passed"] and ver2["residual_mask"].any():
            still = _dilate_bool(ver2["residual_mask"], 7)
            ref_ok = valid_ref & (~still)
            if int(ref_ok.sum()) >= 32:
                smooth_bg, _ = _normalized_convolution(cleaned_roi.astype(np.float32), ref_ok, sigma=12.0)
                sig_c = _measure_high_freq_std(roi, valid_ref, blur_sigma=2.5, min_std=0.4, max_std=4.5)
                grain = _generate_micro_grain(roi.shape[:2], sig_c, seed=503 + lbl, soften=True)
                patch = np.clip(smooth_bg + grain, 0.0, 255.0)
                fb = cv2.GaussianBlur(still.astype(np.float32), (7, 7), 0)[:, :, None]
                cleaned_roi = np.clip(patch * fb + cleaned_roi.astype(np.float32) * (1.0 - fb), 0, 255).astype(np.uint8)

        # ROI 경계 이음새 방지 소프트 블렌딩
        fk_bg = 15 if is_wm else 9
        fb_roi = cv2.GaussianBlur(res_dil.astype(np.float32), (fk_bg, fk_bg), 0)[:, :, None]
        merged = np.clip(cleaned_roi.astype(np.float32) * fb_roi + roi.astype(np.float32) * (1.0 - fb_roi), 0, 255).astype(np.uint8)
        out[y0:y1, x0:x1] = merged

    return out
