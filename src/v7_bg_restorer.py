"""PPTX Multi Layers v7.0 — 순수 심플 배경(L0) 3-Stage 구조 보존 복원 모듈.

`docs/V7_THREE_LAYER_GRAPH_SPEC.md` 2.3절 인터페이스 계약을 100% 구현한다.

공개 API:
    restore_v7_simple_background(
        img_rgb,
        orig_rgb_raw,
        all_objects_mask,
        solid_text_mask,
        wm_mask,
        isnet_prob,
        fastsam_raw,
        bg_boundary_info,
        *,
        lama_fn,
        br_corner_fn=None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]

핵심 파이프라인:
    1. 전경 전량 제거 마스크 `M_all_fg` 구축:
       - `all_objects_mask` + `solid_text_mask`(+17x17) + `wm_mask`(+19x19)
       - 외곽 소품 잔여 픽셀(프레임 좌/우/상단 띠의 고 IS-Net >= 0.25 또는 고에지/전구 V >= 235 잔해;
         단 우하단 의자 등받이 등 저에지/흐린 배경 요소는 과도하게 건드리지 않음)
       - 방향성 접촉 그림자(하단 +18px 및 타원 35x35 링 중 주변 배경 대비 ΔL < -14인 실제 그림자)
       - `margin_ambient_prop` 보호 차감을 절대 수행하지 않아 화분·스탠드 램프·실타래·꽃·도구가
         모두 제거된 순수 빈 책상/매트 배경을 생성한다.
    2. Stage 0: `bg_boundary_info`에서 `y_horizon` 및 `mat_poly` 수신 (미제공 시 비마스크 픽셀 기반 자동 추정)
    3. Stage 1 (Pass 1): 상단 벽면·조명 독립 복원 (`y < y_horizon + 28`)
       - 램프 전구(`V >= 235` + 24px 헤일로) 및 상단 소품 제거
       - 비마스크 상단 벽면의 저주파 2D 조명장(Normalized Convolution `sigma=40`)으로 초기 채움 후
         상단 ROI `lama_fn` 실행 → 하단 매트/원목 색 번짐 및 노란 전구 얼룩 0%
    4. Stage 2 (Pass 2): 하단 책상·초록 매트 경계선 보존 복원 (`y >= y_horizon - 16`)
       - 하단 마스크 비율 >= 0.22 이고 `mat_poly` 검출 시:
         매트 내부/원목 외부 인라이어 각각 1차 조명 평면 피팅(`a*x + b*y + c`) + 미세 고주파 그레인 합성으로
         `prior_lower`를 구축하고, 전체 마스크를 생으로 LaMa에 넣지 않고
         (a) `mat_poly` 외곽 테두리 ±20px, (b) `M_all_fg` 외곽 경계 띠(폭 32px), (c) `y_horizon ± 18px` 접합 띠만
         `lama_fn`으로 자연 융합 → 매트 직선 경계 100% 보존 + 중앙 얼룩 0%
       - 단일 재질 하단 또는 소면적(< 0.22)은 2-Pass 로컬→전역 `lama_fn` 실행
    5. Stage 3: `src.text_eraser.erase_text_residual_on_bg` 잔상 정화 + 대칭 우하단 모서리 복원
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

import cv2
import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 기본 유틸리티
# ---------------------------------------------------------------------------

def _to_bool_mask(mask: Optional[np.ndarray], shape_hw: tuple[int, int]) -> np.ndarray:
    """임의 형식(None, bool, uint8, float, 3채널) 마스크를 (H, W) bool 배열로 정규화한다."""
    h, w = shape_hw
    if mask is None:
        return np.zeros((h, w), dtype=bool)
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[:, :, 0]
    if m.shape[:2] != (h, w):
        m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    if m.dtype == bool:
        return m.copy()
    if np.issubdtype(m.dtype, np.floating):
        return m > 0.5
    return m > 127


def _to_prob_map(prob: Optional[np.ndarray], shape_hw: tuple[int, int]) -> Optional[np.ndarray]:
    """IS-Net 확률 맵을 (H, W) float32 [0.0, 1.0] 범위로 정규화한다."""
    if prob is None:
        return None
    h, w = shape_hw
    p = np.asarray(prob, dtype=np.float32)
    if p.ndim == 3:
        p = p[:, :, 0]
    if p.shape[:2] != (h, w):
        p = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
    if float(p.max()) > 1.5:
        p = p / 255.0
    return np.clip(p, 0.0, 1.0)


def _ellipse_kernel(ksize: int) -> np.ndarray:
    k = max(1, int(ksize))
    if k % 2 == 0:
        k += 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _dilate_bool(mask_bool: np.ndarray, ksize: int) -> np.ndarray:
    if ksize <= 1 or not mask_bool.any():
        return mask_bool.copy()
    return cv2.dilate(mask_bool.astype(np.uint8) * 255, _ellipse_kernel(ksize)) > 127


def _erode_bool(mask_bool: np.ndarray, ksize: int) -> np.ndarray:
    if ksize <= 1 or not mask_bool.any():
        return mask_bool.copy()
    return cv2.erode(
        mask_bool.astype(np.uint8) * 255,
        _ellipse_kernel(ksize),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 127


def _call_lama(
    lama_fn: Callable,
    img_rgb: np.ndarray,
    mask_u8: np.ndarray,
    *,
    max_side: int = 1024,
    feather_ksize: int = 9,
) -> np.ndarray:
    """DI로 주입된 `lama_fn`을 안전하게 호출한다(키워드 인자 및 2인자 시그니처 모두 호환)."""
    if int((mask_u8 > 127).sum()) == 0:
        return img_rgb.copy()
    try:
        out = lama_fn(img_rgb, mask_u8, max_side=max_side, feather_ksize=feather_ksize)
    except TypeError:
        try:
            out = lama_fn(img_rgb, mask_u8, max_side=max_side)
        except TypeError:
            out = lama_fn(img_rgb, mask_u8)
    if out is None or out.shape[:2] != img_rgb.shape[:2]:
        return img_rgb.copy()
    return np.clip(out, 0, 255).astype(np.uint8)


def _normalized_convolution(
    img_f32: np.ndarray,
    valid_mask_bool: np.ndarray,
    sigma: float = 40.0,
) -> np.ndarray:
    """유효 배경 픽셀 `valid_mask_bool`만으로 저주파 2D 조명장을 복원하는 정규화 가우시안 컨볼루션.

    넓은 구멍 중앙에서 가중치 합이 0에 수렴해 검게 꺼지는 현상을 막기 위해
    sigma -> 2.5*sigma -> EDT 최근접 유효 픽셀 순의 3단계 멀티스케일 폴백을 적용한다.
    """
    if not valid_mask_bool.any():
        return img_f32.copy()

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
        sigma2 = max(sigma * 2.5, 64.0)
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
            _, indices = ndimage.distance_transform_edt(
                ~valid_mask_bool, return_distances=True, return_indices=True
            )
            nearest = img_f32[indices[0], indices[1]]
            nearest_smooth = cv2.GaussianBlur(nearest, (0, 0), sigmaX=max(12.0, sigma * 0.5))
            if is_3d and nearest_smooth.ndim == 2:
                nearest_smooth = nearest_smooth[:, :, None]
            out[still_weak] = nearest_smooth[still_weak]

    return np.clip(out, 0.0, 255.0)


def _compute_gradient_magnitude(img_rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def _measure_high_freq_std(
    img_rgb: np.ndarray,
    valid_mask_bool: np.ndarray,
    blur_sigma: float = 2.5,
    min_std: float = 0.4,
    max_std: float = 4.2,
) -> np.ndarray:
    """유효 배경 영역에서 채널별 고주파 마이크로 그레인 표준편차를 MAD 기반으로 실측한다."""
    if int(valid_mask_bool.sum()) < 32:
        return np.array([1.2, 1.2, 1.2], dtype=np.float32)

    img_f = img_rgb.astype(np.float32)
    low = cv2.GaussianBlur(img_f, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    high = img_f - low

    sigmas = np.zeros(3, dtype=np.float32)
    for c in range(3):
        vals = high[:, :, c][valid_mask_bool]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        sigmas[c] = float(np.clip(1.4826 * mad, min_std, max_std))
    return sigmas


def _generate_micro_grain(
    shape_hw: tuple[int, int],
    sigma_c: np.ndarray,
    seed: int = 707,
    anisotropic_x: float = 1.0,
) -> np.ndarray:
    """실측 표준편차에 맞는 자연스러운 미세 고주파 그레인을 생성한다."""
    h, w = shape_hw
    rng = np.random.default_rng(seed)
    lum = rng.normal(0.0, 1.0, size=(h, w, 1)).astype(np.float32)
    ind = rng.normal(0.0, 1.0, size=(h, w, 3)).astype(np.float32)
    raw = 0.74 * lum + 0.26 * ind
    sx = max(0.55, 0.7 * float(anisotropic_x))
    sy = 0.7
    raw = cv2.GaussianBlur(raw, (0, 0), sigmaX=sx, sigmaY=sy)
    cur_std = float(np.std(raw))
    if cur_std > 1e-4:
        raw = raw / cur_std
    return raw * sigma_c[None, None, :]


# ---------------------------------------------------------------------------
# Step 1: 전경 전량 제거 마스크 M_all_fg 구축
# ---------------------------------------------------------------------------

def _build_all_fg_mask(
    img_rgb: np.ndarray,
    all_objects_mask: np.ndarray,
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    isnet_prob: Optional[np.ndarray],
    fastsam_raw: Optional[list[tuple[np.ndarray, float]]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """외곽 소품 + 방향성 접촉 그림자 + 텍스트 + 워터마크를 전량 포함하는 `M_all_fg` 구축.

    중요: `margin_ambient_prop` 보호 차감을 절대 수행하지 않는다.
    """
    h, w = img_rgb.shape[:2]
    obj_b = _to_bool_mask(all_objects_mask, (h, w))
    txt_b = _to_bool_mask(solid_text_mask, (h, w))
    wm_b = _to_bool_mask(wm_mask, (h, w))
    prob = _to_prob_map(isnet_prob, (h, w))

    # 1) 기본 전경 + 텍스트(+17x17) + 워터마크(+19x19)
    obj_core = _dilate_bool(obj_b, 5)
    txt_exp = _dilate_bool(txt_b, 17)
    wm_exp = _dilate_bool(wm_b, 19)

    # 2) 외곽 소품 잔여 픽셀 탐색 (좌/우/상단 띠)
    # 우하단 저에지/흐린 배경 요소(예: 의자 등받이) 보호 마스크
    grad_mag = _compute_gradient_magnitude(img_rgb)
    grad_smooth = cv2.GaussianBlur(grad_mag, (15, 15), 0)

    br_zone = np.zeros((h, w), dtype=bool)
    br_zone[int(h * 0.68) :, int(w * 0.65) :] = True
    # 우하단 중 저에지(흐린 out-of-focus) 영역은 외곽 소품 자동 확장에서 보호
    br_soft_bg_guard = br_zone & (grad_smooth < 24.0) & (~wm_exp) & (~obj_b)

    border_band = np.zeros((h, w), dtype=bool)
    border_band[: int(h * 0.30), :] = True        # 상단 띠
    border_band[:, : int(w * 0.24)] = True        # 좌측 띠
    border_band[:, int(w * 0.76) :] = True        # 우측 띠
    border_band &= ~br_soft_bg_guard

    outer_residual = np.zeros((h, w), dtype=bool)

    # 2a) 고 IS-Net 확률(>= 0.25) 잔여 픽셀
    if prob is not None:
        outer_isnet = border_band & (prob >= 0.25)
        if outer_isnet.any():
            outer_residual |= _dilate_bool(outer_isnet, 7) & (~br_soft_bg_guard)

    # 2b) 상단 램프 전구 / 강광원 잔해 (V >= 235 + 헤일로)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    v_ch = hsv[:, :, 2]
    top_band = np.zeros((h, w), dtype=bool)
    top_band[: int(h * 0.38), :] = True

    # 상단 배경이 전체적으로 흰 슬라이드(중앙 V >= 210)가 아닐 때만 전구(V >= 235) 포착
    top_ref = top_band & (~obj_core) & (~txt_exp)
    top_med_v = float(np.median(v_ch[top_ref])) if int(top_ref.sum()) >= 64 else 128.0
    bulb_mask = np.zeros((h, w), dtype=bool)
    if top_med_v < 210.0:
        bulb_core = top_band & (v_ch >= 235) & (~txt_exp)
        if int(bulb_core.sum()) >= 25:
            # 전구 코어 + 24px 헤일로(커널 49x49)
            bulb_mask = _dilate_bool(bulb_core, 49) & (~br_soft_bg_guard)
            outer_residual |= bulb_mask

    # 2c) 외곽 고에지 잔해 (FastSAM 외곽 세그먼트 보강)
    if fastsam_raw:
        img_area = float(h * w)
        for seg_item in fastsam_raw:
            if not isinstance(seg_item, (tuple, list)) or len(seg_item) < 1:
                continue
            seg_b = _to_bool_mask(seg_item[0], (h, w))
            seg_area = int(seg_b.sum())
            if seg_area < 80 or seg_area > int(img_area * 0.22):
                continue
            # 우하단 저에지 보호 영역에 대부분 걸친 흐린 배경 세그먼트는 스킵
            if float((seg_b & br_soft_bg_guard).sum()) / float(seg_area) > 0.35:
                continue
            border_overlap = float((seg_b & border_band).sum()) / float(seg_area)
            if border_overlap < 0.45:
                continue
            seg_grad = float(np.percentile(grad_mag[seg_b], 85))
            seg_prob = float(prob[seg_b].mean()) if prob is not None else 0.0
            if seg_prob >= 0.20 or seg_grad >= 34.0:
                outer_residual |= _dilate_bool(seg_b, 5) & (~br_soft_bg_guard)

    # 외곽 소품 잔여 노이즈(극소 점) 제거
    if outer_residual.any():
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(
            outer_residual.astype(np.uint8), connectivity=8
        )
        cleaned_outer = np.zeros((h, w), dtype=bool)
        for lbl in range(1, num_l):
            if int(stats[lbl, cv2.CC_STAT_AREA]) >= 36:
                cleaned_outer[labels == lbl] = True
        outer_residual = cleaned_outer

    # 3) 방향성 접촉 그림자 정밀 흡수
    # 대상: 객체 + 외곽 소품 코어 (하단 +18px 및 타원 35x35 링 중 주변 배경 대비 ΔL < -14)
    fg_for_shadow = obj_core | outer_residual
    shadow_mask = np.zeros((h, w), dtype=bool)

    if fg_for_shadow.any():
        # 하단 +18px 방향성 확장 (수직 아래 18px + 좌우 9px)
        k_down = np.zeros((37, 19), dtype=np.uint8)
        k_down[18:, :] = 1
        down_exp = cv2.dilate(fg_for_shadow.astype(np.uint8) * 255, k_down) > 127

        # 타원 35x35 주변 링
        omni_exp = _dilate_bool(fg_for_shadow, 35)
        shadow_ring = (down_exp | omni_exp) & (~fg_for_shadow) & (~br_soft_bg_guard)

        if shadow_ring.any():
            # 주변 실제 배경에서 기대 밝기(L) 추정
            bg_ref = (~_dilate_bool(fg_for_shadow | txt_exp | wm_exp, 37)) & (~br_soft_bg_guard)
            if int(bg_ref.sum()) < 200:
                bg_ref = ~(fg_for_shadow | txt_exp | wm_exp)

            if int(bg_ref.sum()) >= 64:
                lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
                l_ch = lab[:, :, 0]
                bg_l_est = _normalized_convolution(l_ch, bg_ref, sigma=28.0)
                delta_l = l_ch - bg_l_est

                raw_shadow = shadow_ring & (delta_l < -14.0)
                if raw_shadow.any():
                    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(
                        raw_shadow.astype(np.uint8), connectivity=8
                    )
                    for lbl in range(1, num_l):
                        if int(stats[lbl, cv2.CC_STAT_AREA]) >= 20:
                            shadow_mask[labels == lbl] = True
                    if shadow_mask.any():
                        shadow_mask = _dilate_bool(shadow_mask, 7) & (~br_soft_bg_guard)

    # 최종 전경 전량 제거 마스크 (margin_ambient_prop 보호 차감 절대 금지!)
    m_all_fg = obj_core | txt_exp | wm_exp | outer_residual | shadow_mask

    # 작은 틈새 구멍 정리 (7x7 close)
    if m_all_fg.any():
        closed = cv2.morphologyEx(
            m_all_fg.astype(np.uint8) * 255,
            cv2.MORPH_CLOSE,
            _ellipse_kernel(7),
        ) > 127
        # 우하단 저에지 보호 구역이 close로 불필요하게 침범되지 않도록 가드
        m_all_fg = (closed & (~br_soft_bg_guard)) | m_all_fg

    meta = {
        "obj_px": int(obj_core.sum()),
        "text_px": int(txt_exp.sum()),
        "wm_px": int(wm_exp.sum()),
        "outer_residual_px": int(outer_residual.sum()),
        "bulb_px": int(bulb_mask.sum()),
        "shadow_px": int(shadow_mask.sum()),
        "total_fg_px": int(m_all_fg.sum()),
        "fg_ratio": round(float(m_all_fg.mean()), 4),
    }
    return m_all_fg, meta


# ---------------------------------------------------------------------------
# Stage 0: y_horizon & mat_poly 수신 / 자동 추정
# ---------------------------------------------------------------------------

def _sanitize_mat_poly(
    mat_poly_raw: Any,
    shape_hw: tuple[int, int],
) -> Optional[np.ndarray]:
    """입력 `mat_poly`를 유효한 (N, 2) int32 폴리곤으로 정규화한다."""
    if mat_poly_raw is None:
        return None
    try:
        pts = np.asarray(mat_poly_raw, dtype=np.float32).reshape(-1, 2)
    except Exception:
        return None
    if len(pts) < 3:
        return None
    h, w = shape_hw
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    poly_i32 = np.round(pts).astype(np.int32)
    area = abs(float(cv2.contourArea(poly_i32)))
    if area < float(h * w) * 0.04:
        return None
    return poly_i32


def _estimate_y_horizon(
    img_rgb: np.ndarray,
    valid_bg: np.ndarray,
) -> tuple[int, bool]:
    """비마스크 배경 픽셀의 수직 색상 전이 프로파일로 상단 벽면-하단 책상 경계 `y_horizon`을 추정한다."""
    h, w = img_rgb.shape[:2]
    y_min = max(16, int(h * 0.08))
    y_max = min(h - 32, int(h * 0.55))
    if y_max <= y_min + 20:
        return int(h * 0.22), False

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    row_med = np.full((h, 3), np.nan, dtype=np.float32)
    row_cnt = np.zeros(h, dtype=np.int32)

    for y in range(h):
        cols = valid_bg[y]
        cnt = int(cols.sum())
        row_cnt[y] = cnt
        if cnt >= max(16, int(w * 0.04)):
            row_med[y] = np.median(lab[y, cols], axis=0)

    # 결측 행 선형 보간
    valid_rows = np.where(~np.isnan(row_med[:, 0]))[0]
    if len(valid_rows) < 20:
        return int(h * 0.22), False

    for c in range(3):
        row_med[:, c] = np.interp(np.arange(h), valid_rows, row_med[valid_rows, c])

    win = max(10, int(h * 0.025))
    best_y = int(h * 0.22)
    best_score = 0.0

    for y in range(y_min, y_max):
        up0 = max(0, y - win)
        dn1 = min(h, y + win)
        up_mean = row_med[up0:y].mean(axis=0)
        dn_mean = row_med[y:dn1].mean(axis=0)
        diff = float(np.linalg.norm(dn_mean - up_mean))
        # 상단/하단 모두 충분한 관측이 있는 행에 약간의 가중치
        obs_w = min(1.0, float(row_cnt[up0:dn1].mean()) / max(1.0, w * 0.15))
        score = diff * (0.6 + 0.4 * obs_w)
        if score > best_score:
            best_score = score
            best_y = y

    has_clear = best_score >= 8.5
    if not has_clear:
        return int(h * 0.22), False
    return int(best_y), True


def _estimate_mat_poly(
    img_rgb: np.ndarray,
    valid_bg: np.ndarray,
    y_horizon: int,
) -> Optional[np.ndarray]:
    """하단 비마스크 영역에서 데스크 매트(초록/차콜 등 균일 중앙 매트) 사다리꼴을 자동 추정한다."""
    h, w = img_rgb.shape[:2]
    lower_valid = valid_bg.copy()
    lower_valid[: max(0, y_horizon), :] = False
    n_lower = int(lower_valid.sum())
    if n_lower < int(h * w * 0.05):
        return None

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

    # 하단 중앙부(매트 예상 위치)와 좌/우/최하단 가장자리(원목 책상 예상 위치)의 색 비교
    center_zone = np.zeros((h, w), dtype=bool)
    center_zone[y_horizon + int((h - y_horizon) * 0.10) : int(h * 0.88), int(w * 0.15) : int(w * 0.85)] = True
    edge_zone = np.zeros((h, w), dtype=bool)
    edge_zone[y_horizon:, : int(w * 0.12)] = True
    edge_zone[y_horizon:, int(w * 0.88) :] = True
    edge_zone[int(h * 0.90) :, :] = True

    c_px = lower_valid & center_zone
    e_px = lower_valid & edge_zone
    if int(c_px.sum()) < 200 or int(e_px.sum()) < 150:
        return None

    # 초록/청록/차콜 계열 매트 픽셀 우선 시드 탐색
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green_charcoal = (
        ((h_ch >= 32) & (h_ch <= 105) & (s_ch >= 18) & (v_ch >= 20) & (v_ch <= 215))
        | ((s_ch <= 42) & (v_ch >= 22) & (v_ch <= 125))
    )
    seed_mat = c_px & green_charcoal
    if int(seed_mat.sum()) < 150:
        seed_mat = c_px

    # 외곽 책상 시드는 매트 후보(green_charcoal)가 아닌 픽셀을 우선 사용해 매트-책상 혼입 방지
    seed_edge = e_px & (~green_charcoal)
    if int(seed_edge.sum()) < 120:
        seed_edge = e_px

    mat_med_lab = np.median(lab[seed_mat], axis=0)
    edge_med_lab = np.median(lab[seed_edge], axis=0)

    # 중앙 매트와 외곽 책상 색차가 충분해야 이중 재질(매트+책상)로 인정
    if float(np.linalg.norm(mat_med_lab - edge_med_lab)) < 11.0:
        return None

    # 조명 그라데이션(L 변화)에 강건하도록 L 가중치를 완화한 Lab 거리 사용
    w_lab = np.array([0.45, 1.0, 1.0], dtype=np.float32)
    d_mat = np.linalg.norm((lab - mat_med_lab[None, None, :]) * w_lab[None, None, :], axis=2)
    d_edge = np.linalg.norm((lab - edge_med_lab[None, None, :]) * w_lab[None, None, :], axis=2)

    cand = lower_valid & (d_mat < d_edge * 0.90) & (d_mat < 28.0)
    if int(cand.sum()) < int(n_lower * 0.16):
        return None

    # 노이즈 제거 및 큰 연결요소 병합(전경 마스크로 인해 끊긴 매트 조각을 convex hull로 통합)
    cand_u8 = cv2.morphologyEx(cand.astype(np.uint8) * 255, cv2.MORPH_OPEN, _ellipse_kernel(7))
    cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_CLOSE, _ellipse_kernel(21))

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats((cand_u8 > 127).astype(np.uint8), connectivity=8)
    kept = np.zeros((h, w), dtype=np.uint8)
    min_comp = max(300, int(n_lower * 0.02))
    for lbl in range(1, num_l):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_comp:
            kept[labels == lbl] = 255

    ys, xs = np.where(kept > 127)
    if len(xs) < 300:
        return None

    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    hull = cv2.convexHull(pts)
    peri = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, 0.025 * peri, True).reshape(-1, 2)
    if len(approx) < 4:
        approx = hull.reshape(-1, 2)

    poly = _sanitize_mat_poly(approx, (h, w))
    if poly is None:
        return None

    # 매트 면적이 하단 전체의 15% ~ 92% 사이인지 검증
    poly_area = abs(float(cv2.contourArea(poly)))
    lower_area = float(max(1, (h - y_horizon) * w))
    if not (0.15 <= (poly_area / lower_area) <= 0.92):
        return None
    return poly


def _resolve_bg_boundary(
    img_rgb: np.ndarray,
    m_all_fg: np.ndarray,
    bg_boundary_info: Optional[dict[str, Any]],
) -> tuple[int, bool, Optional[np.ndarray], bool]:
    """Stage 0: `bg_boundary_info`에서 `y_horizon`/`mat_poly`를 수신하거나 내부 자동 추정한다.

    Returns:
        (y_horizon, has_desk_mat, mat_poly_i32_or_None, auto_estimated_flag)
    """
    h, w = img_rgb.shape[:2]
    info = bg_boundary_info if isinstance(bg_boundary_info, dict) else {}

    valid_bg = ~m_all_fg
    auto_estimated = False

    y_h_raw = info.get("y_horizon")
    if y_h_raw is not None:
        try:
            y_horizon = int(round(float(y_h_raw)))
        except Exception:
            y_horizon = -1
        if not (int(h * 0.05) <= y_horizon <= int(h * 0.65)):
            y_horizon, _ = _estimate_y_horizon(img_rgb, valid_bg)
            auto_estimated = True
    else:
        y_horizon, _ = _estimate_y_horizon(img_rgb, valid_bg)
        auto_estimated = True

    mat_poly = _sanitize_mat_poly(info.get("mat_poly"), (h, w))
    has_desk_mat_raw = info.get("has_desk_mat")

    if mat_poly is not None:
        has_desk_mat = True
    elif has_desk_mat_raw is False:
        has_desk_mat = False
    else:
        mat_poly = _estimate_mat_poly(img_rgb, valid_bg, y_horizon)
        has_desk_mat = mat_poly is not None
        if has_desk_mat:
            auto_estimated = True

    return int(y_horizon), bool(has_desk_mat), mat_poly, auto_estimated


# ---------------------------------------------------------------------------
# Stage 1 (Pass 1): 상단 벽면·조명 독립 복원
# ---------------------------------------------------------------------------

def _restore_stage1_upper_wall(
    img_rgb: np.ndarray,
    m_all_fg: np.ndarray,
    y_horizon: int,
    *,
    lama_fn: Callable,
) -> tuple[np.ndarray, int, bool]:
    """상단 밴드(`y < y_horizon + 28`)를 독립 크롭해 2D 조명장 초기 채움 + 상단 ROI LaMa 실행."""
    h, w = img_rgb.shape[:2]
    y_top_end = min(h, max(32, int(y_horizon) + 28))

    top_img = img_rgb[:y_top_end, :].copy()
    top_mask = m_all_fg[:y_top_end, :].copy()

    # 상단 벽면에서 램프 전구(V >= 235 + 24px 헤일로) 확실히 포함
    hsv_top = cv2.cvtColor(top_img, cv2.COLOR_RGB2HSV)
    v_top = hsv_top[:, :, 2]
    valid_top_init = ~top_mask
    top_med_v = float(np.median(v_top[valid_top_init])) if int(valid_top_init.sum()) >= 64 else 128.0
    if top_med_v < 210.0:
        bulb_top = v_top >= 235
        if int(bulb_top.sum()) >= 16:
            top_mask |= _dilate_bool(bulb_top, 49)

    if not top_mask.any():
        return top_img, 0, False

    valid_top = ~top_mask
    top_f = top_img.astype(np.float32)

    if int(valid_top.sum()) >= 32:
        # 비마스크 상단 벽면에서 저주파 2D 조명장(Normalized Convolution sigma=40)으로 초기 채움
        illum_field = _normalized_convolution(top_f, valid_top, sigma=40.0)
        sig_c = _measure_high_freq_std(top_img, valid_top, blur_sigma=2.5, min_std=0.35, max_std=3.2)
        grain = _generate_micro_grain(top_img.shape[:2], sig_c, seed=101)
        init_fill = np.clip(illum_field + grain, 0.0, 255.0).astype(np.uint8)
    else:
        # 상단 거의 전체가 마스킹된 극단적 예외: 상단 10% 또는 전체 중앙값으로 안전 폴백
        med_color = np.median(img_rgb[:y_top_end, :].reshape(-1, 3), axis=0).astype(np.uint8)
        init_fill = np.broadcast_to(med_color[None, None, :], top_img.shape).copy()

    # 초기 채움 캔버스: 마스크 내부를 순수 상단 벽면 2D 조명장으로 선행 치환 → 전구 노란기/하단 매트 색 번짐 0%
    top_pre = top_img.copy()
    top_pre[top_mask] = init_fill[top_mask]

    # 상단 ROI 독립 LaMa 실행
    top_lama = _call_lama(
        lama_fn,
        top_pre,
        top_mask.astype(np.uint8) * 255,
        max_side=1024,
        feather_ksize=9,
    )

    # 상단 마스크 비율이 매우 크면(> 45%) 조명장 안정성 보강(극단적 색 번짐 방지)
    mask_ratio = float(top_mask.mean())
    if mask_ratio > 0.45 and int(valid_top.sum()) >= 32:
        # 경계 24px는 LaMa 우선, 깊은 내부는 조명장 35% 안정화 블렌딩
        dist_in = ndimage.distance_transform_edt(top_mask).astype(np.float32)
        stab_w = np.clip((dist_in - 20.0) / 36.0, 0.0, 0.35)[:, :, None]
        top_lama = np.clip(
            top_lama.astype(np.float32) * (1.0 - stab_w) + init_fill.astype(np.float32) * stab_w,
            0.0,
            255.0,
        ).astype(np.uint8)

    # 비마스크 상단 벽면 선명도 100% 보존 + 부드러운 경계 블렌딩
    fb = cv2.GaussianBlur(top_mask.astype(np.float32), (9, 9), 0)[:, :, None]
    top_clean = np.clip(
        top_lama.astype(np.float32) * fb + top_img.astype(np.float32) * (1.0 - fb),
        0.0,
        255.0,
    ).astype(np.uint8)

    return top_clean, 1, True


# ---------------------------------------------------------------------------
# Stage 2 (Pass 2): 하단 책상·초록 매트 경계선 보존 복원
# ---------------------------------------------------------------------------

def _fit_2d_lighting_plane(
    img_rgb: np.ndarray,
    inlier_mask: np.ndarray,
    *,
    anisotropic_x: float = 1.0,
    seed: int = 202,
) -> np.ndarray:
    """인라이어 픽셀에서 1차 조명 평면 `a*x + b*y + c` 피팅 + 실측 미세 고주파 그레인을 합성한다."""
    h, w = img_rgb.shape[:2]
    ys, xs = np.where(inlier_mask)
    if len(xs) < 24:
        med = np.median(img_rgb.reshape(-1, 3), axis=0).astype(np.float32)
        plane = np.broadcast_to(med[None, None, :], (h, w, 3)).copy()
        return np.clip(plane, 0.0, 255.0).astype(np.uint8)

    # 연산 효율을 위해 인라이어가 매우 많으면 균등 서브샘플링 (최대 16,000점)
    n_pts = len(xs)
    if n_pts > 16000:
        step = max(1, n_pts // 16000)
        xs_s = xs[::step]
        ys_s = ys[::step]
    else:
        xs_s = xs
        ys_s = ys

    # 좌표 정규화 [-1, 1] → 수치 안정성 확보
    nx_s = (xs_s.astype(np.float64) / max(1.0, float(w - 1))) * 2.0 - 1.0
    ny_s = (ys_s.astype(np.float64) / max(1.0, float(h - 1))) * 2.0 - 1.0
    vals_s = img_rgb[ys_s, xs_s].astype(np.float64)

    # 로버스트 필터링: 휘도 기준 10~90 백분위 인라이어로 그림자/하이라이트 아웃라이어 배제
    lum_s = 0.299 * vals_s[:, 0] + 0.587 * vals_s[:, 1] + 0.114 * vals_s[:, 2]
    lo_p, hi_p = np.percentile(lum_s, [10.0, 90.0])
    keep = (lum_s >= lo_p) & (lum_s <= hi_p)
    if int(keep.sum()) >= 24:
        nx_f, ny_f, vals_f = nx_s[keep], ny_s[keep], vals_s[keep]
    else:
        nx_f, ny_f, vals_f = nx_s, ny_s, vals_s

    A = np.stack([nx_f, ny_f, np.ones_like(nx_f)], axis=1)  # (N, 3)

    # 전체 그리드 생성
    grid_x = (np.arange(w, dtype=np.float32) / max(1.0, float(w - 1))) * 2.0 - 1.0
    grid_y = (np.arange(h, dtype=np.float32) / max(1.0, float(h - 1))) * 2.0 - 1.0
    gx, gy = np.meshgrid(grid_x, grid_y)

    plane = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        coef, _, _, _ = np.linalg.lstsq(A, vals_f[:, c], rcond=None)
        a_c, b_c, c_c = float(coef[0]), float(coef[1]), float(coef[2])
        # 기울기 과적합 방지: 채널별 인라이어 [p2, p98] 범위 기반 완만한 클램핑
        p_lo, p_hi = np.percentile(vals_s[:, c], [2.0, 98.0])
        pad_c = max(12.0, (p_hi - p_lo) * 0.25)
        ch_plane = a_c * gx + b_c * gy + c_c
        plane[:, :, c] = np.clip(ch_plane, max(0.0, p_lo - pad_c), min(255.0, p_hi + pad_c))

    sig_c = _measure_high_freq_std(img_rgb, inlier_mask, blur_sigma=2.5, min_std=0.4, max_std=3.8)
    grain = _generate_micro_grain((h, w), sig_c, seed=seed, anisotropic_x=anisotropic_x)
    return np.clip(plane + grain, 0.0, 255.0).astype(np.uint8)


def _restore_stage2_lower_desk(
    canvas_rgb: np.ndarray,
    m_all_fg: np.ndarray,
    y_horizon: int,
    has_desk_mat: bool,
    mat_poly: Optional[np.ndarray],
    *,
    lama_fn: Callable,
) -> tuple[np.ndarray, int, str, float]:
    """하단 밴드(`y >= y_horizon - 16`) 복원: 대면적+매트 시 Prior + 좁은 경계 LaMa, 그 외 2-Pass LaMa."""
    h, w = canvas_rgb.shape[:2]
    y_bot_start = max(0, int(y_horizon) - 16)
    y_h_local = max(0, int(y_horizon) - y_bot_start)

    bot_img = canvas_rgb[y_bot_start:, :].copy()
    bot_h, bot_w = bot_img.shape[:2]
    bot_mask = m_all_fg[y_bot_start:, :].copy()

    # 상단 겹침 구간(벽면)은 Stage 1에서 이미 복원 완료되었으므로, 하단 책상 영역의 마스크 비율 산출
    desk_only = np.zeros((bot_h, bot_w), dtype=bool)
    desk_only[y_h_local:, :] = True
    desk_mask = bot_mask & desk_only
    lower_mask_ratio = float(desk_mask.sum()) / float(max(1, int(desk_only.sum())))

    if not desk_mask.any():
        return bot_img, 0, "skip_clean", lower_mask_ratio

    lama_calls = 0

    # 분기 A: 하단 마스크 비율 >= 0.22 이고 mat_poly가 검출된 경우 → 구조 보존 Prior + 좁은 경계 LaMa
    if lower_mask_ratio >= 0.22 and has_desk_mat and mat_poly is not None:
        local_poly = mat_poly.copy()
        local_poly[:, 1] = np.clip(local_poly[:, 1] - y_bot_start, 0, bot_h - 1)

        mat_mask_u8 = np.zeros((bot_h, bot_w), dtype=np.uint8)
        cv2.fillPoly(mat_mask_u8, [local_poly], 255)
        mat_mask_bot = (mat_mask_u8 > 127) & desk_only
        wood_mask_bot = desk_only & (~mat_mask_bot)

        # 인라이어 추출 (경계 오염 방지를 위해 7px 침식 우선)
        mat_inlier = _erode_bool(mat_mask_bot, 7) & (~bot_mask)
        if int(mat_inlier.sum()) < 64:
            mat_inlier = mat_mask_bot & (~bot_mask)

        wood_inlier = _erode_bool(wood_mask_bot, 7) & (~bot_mask)
        if int(wood_inlier.sum()) < 64:
            wood_inlier = wood_mask_bot & (~bot_mask)

        if int(mat_inlier.sum()) >= 32 and int(wood_inlier.sum()) >= 32:
            # 1) 매트 내부 / 원목 외부 각각 1차 조명 평면 피팅 + 미세 고주파 그레인 합성
            mat_prior = _fit_2d_lighting_plane(bot_img, mat_inlier, anisotropic_x=1.0, seed=211)
            wood_prior = _fit_2d_lighting_plane(bot_img, wood_inlier, anisotropic_x=2.2, seed=307)

            # 2) prior_lower 조립 (벽면 겹침 구간 y_local < y_h_local 은 Stage 1 결과 유지)
            prior_lower = bot_img.copy()
            fill_mat = desk_mask & mat_mask_bot
            fill_wood = desk_mask & wood_mask_bot
            prior_lower[fill_mat] = mat_prior[fill_mat]
            prior_lower[fill_wood] = wood_prior[fill_wood]

            # 3) 좁은 경계 띠 3종만 LaMa로 자연 융합
            # (a) mat_poly 외곽 테두리 ±20px (원래 객체가 덮던 경계 주변만)
            mat_edge = np.zeros((bot_h, bot_w), dtype=np.uint8)
            cv2.polylines(mat_edge, [local_poly], isClosed=True, color=255, thickness=2)
            mat_border_band = _dilate_bool(mat_edge > 127, 41) & _dilate_bool(desk_mask, 25) & desk_only

            # (b) M_all_fg 외곽 경계 띠 (폭 32px: 내부 16px + 외부 16px)
            fg_boundary_band = (
                _dilate_bool(desk_mask, 33) & (~_erode_bool(desk_mask, 33)) & desk_only
            )

            # (c) y_horizon ± 18px 접합 띠
            horizon_band = np.zeros((bot_h, bot_w), dtype=bool)
            hy0 = max(0, y_h_local - 18)
            hy1 = min(bot_h, y_h_local + 19)
            horizon_band[hy0:hy1, :] = True
            horizon_band &= _dilate_bool(bot_mask, 21)

            seam_mask = mat_border_band | fg_boundary_band | horizon_band

            if seam_mask.any():
                fused = _call_lama(
                    lama_fn,
                    prior_lower,
                    seam_mask.astype(np.uint8) * 255,
                    max_side=1024,
                    feather_ksize=9,
                )
                lama_calls += 1

                # seam_mask 내부는 LaMa 융합 결과, 나머지 desk_mask 내부는 prior_lower 유지
                fb_seam = cv2.GaussianBlur(seam_mask.astype(np.float32), (9, 9), 0)[:, :, None]
                combined_prior = np.clip(
                    fused.astype(np.float32) * fb_seam + prior_lower.astype(np.float32) * (1.0 - fb_seam),
                    0.0,
                    255.0,
                ).astype(np.uint8)
            else:
                combined_prior = prior_lower

            # 비마스크 원본 픽셀(seam_mask 바깥) 100% 보존
            edit_zone = desk_mask | seam_mask
            fb_edit = cv2.GaussianBlur(edit_zone.astype(np.float32), (7, 7), 0)[:, :, None]
            bot_clean = np.clip(
                combined_prior.astype(np.float32) * fb_edit + bot_img.astype(np.float32) * (1.0 - fb_edit),
                0.0,
                255.0,
            ).astype(np.uint8)

            return bot_clean, lama_calls, "prior_narrow_seam_lama", lower_mask_ratio

    # 분기 B: 단일 재질 하단 또는 소면적(< 0.22) → 2-Pass 로컬 → 전역 LaMa
    work = bot_img.copy()

    # Pass 2a: 로컬 연결요소별 고해상도 LaMa (중소형 객체/텍스트/그림자)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(desk_mask.astype(np.uint8), connectivity=8)
    local_done = np.zeros((bot_h, bot_w), dtype=bool)
    bot_area = float(bot_h * bot_w)

    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 32 or area > int(bot_area * 0.18):
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

        pad = max(48, min(140, int(round(max(bw, bh) * 0.45))))
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(bot_w, x + bw + pad)
        y1 = min(bot_h, y + bh + pad)

        comp_local = (labels[y0:y1, x0:x1] == lbl)
        roi = work[y0:y1, x0:x1]
        roi_clean = _call_lama(
            lama_fn,
            roi,
            comp_local.astype(np.uint8) * 255,
            max_side=768,
            feather_ksize=7,
        )
        lama_calls += 1

        fb_l = cv2.GaussianBlur(comp_local.astype(np.float32), (7, 7), 0)[:, :, None]
        work[y0:y1, x0:x1] = np.clip(
            roi_clean.astype(np.float32) * fb_l + roi.astype(np.float32) * (1.0 - fb_l),
            0.0,
            255.0,
        ).astype(np.uint8)
        local_done[y0:y1, x0:x1] |= comp_local

    # Pass 2b: 잔여 대면적 또는 전체 경계 융합용 전역 LaMa
    remaining = desk_mask & (~local_done)
    if remaining.any():
        global_mask = remaining
    else:
        # 로컬 패스로 모두 처리된 경우 경계 띠만 전역 1회 정돈 (이음새 제거)
        global_mask = _dilate_bool(desk_mask, 11) & (~_erode_bool(desk_mask, 11)) & desk_only

    if global_mask.any():
        global_clean = _call_lama(
            lama_fn,
            work,
            global_mask.astype(np.uint8) * 255,
            max_side=1024,
            feather_ksize=9,
        )
        lama_calls += 1
        fb_g = cv2.GaussianBlur(global_mask.astype(np.float32), (9, 9), 0)[:, :, None]
        work = np.clip(
            global_clean.astype(np.float32) * fb_g + work.astype(np.float32) * (1.0 - fb_g),
            0.0,
            255.0,
        ).astype(np.uint8)

    return work, lama_calls, "two_pass_local_global_lama", lower_mask_ratio


# ---------------------------------------------------------------------------
# Stage 3: 잔상 정화 + 대칭 우하단 모서리 복원
# ---------------------------------------------------------------------------

def _run_stage3_postclean(
    bg_rgb: np.ndarray,
    orig_rgb_raw: np.ndarray,
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    br_corner_fn: Optional[Callable],
) -> tuple[np.ndarray, bool, bool]:
    """텍스트 잔상 Zero-Residual 정화 + 대칭 우하단 모서리 자동 복원."""
    h, w = bg_rgb.shape[:2]
    txt_b = _to_bool_mask(solid_text_mask, (h, w))
    wm_b = _to_bool_mask(wm_mask, (h, w))
    txt_u8 = txt_b.astype(np.uint8) * 255
    wm_u8 = wm_b.astype(np.uint8) * 255

    out = bg_rgb.copy()
    text_residual_cleaned = False

    if txt_b.any() or wm_b.any():
        try:
            try:
                from src.text_eraser import erase_text_residual_on_bg
            except ImportError:
                from text_eraser import erase_text_residual_on_bg

            try:
                out = erase_text_residual_on_bg(out, txt_u8, wm_u8, prefer_optical=False)
                text_residual_cleaned = True
            except Exception as exc_lama:
                logger.warning("erase_text_residual_on_bg(LaMa) 실패 → optical 폴백: %s", exc_lama)
                out = erase_text_residual_on_bg(out, txt_u8, wm_u8, prefer_optical=True)
                text_residual_cleaned = True
        except Exception as exc:
            logger.warning("erase_text_residual_on_bg 호출 건너뜀: %s", exc)

    br_restored = False
    if br_corner_fn is not None and wm_b.any():
        try:
            res = br_corner_fn(orig_rgb_raw, out, wm_u8)
            if isinstance(res, tuple) and len(res) >= 2:
                cand_img, flag = res[0], bool(res[1])
                if isinstance(cand_img, np.ndarray) and cand_img.shape[:2] == (h, w):
                    out = np.clip(cand_img, 0, 255).astype(np.uint8)
                    br_restored = flag
            elif isinstance(res, np.ndarray) and res.shape[:2] == (h, w):
                out = np.clip(res, 0, 255).astype(np.uint8)
                br_restored = True
        except Exception as exc:
            logger.warning("br_corner_fn 호출 실패(무시하고 진행): %s", exc)

    return out, text_residual_cleaned, br_restored


# ---------------------------------------------------------------------------
# 공개 엔트리포인트 (설계서 2.3절 계약 100% 준수)
# ---------------------------------------------------------------------------

def restore_v7_simple_background(
    img_rgb: np.ndarray,
    orig_rgb_raw: np.ndarray,
    all_objects_mask: np.ndarray,
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    isnet_prob: np.ndarray | None,
    fastsam_raw: list[tuple[np.ndarray, float]],
    bg_boundary_info: dict[str, Any] | None,
    *,
    lama_fn: Callable,
    br_corner_fn: Callable | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """v7.0 순수 심플 배경(L0) 3-Stage 구조 보존 복원기.

    Args:
        img_rgb: 현재 작업 RGB uint8 이미지 (H, W, 3).
        orig_rgb_raw: 워터마크/전처리 전 원본 RGB uint8 이미지 (H, W, 3).
        all_objects_mask: 추출된 모든 L1 오브젝트 합집합 마스크 (H, W).
        solid_text_mask: L2 텍스트 영역 마스크 (H, W).
        wm_mask: 워터마크 영역 마스크 (H, W).
        isnet_prob: IS-Net 전경 확률 맵 (H, W) 또는 None.
        fastsam_raw: FastSAM 세그먼트 리스트 `[(mask, score), ...]`.
        bg_boundary_info: `{"y_horizon": int|None, "has_desk_mat": bool, "mat_poly": list|None}` 또는 None.
        lama_fn: DI 주입 LaMa 인페인팅 함수.
        br_corner_fn: DI 주입 대칭 우하단 모서리 복원 함수 (옵션).

    Returns:
        `(clean_bg_rgb, bg_remove_mask_u8, bg_meta)` 튜플.
    """
    h, w = img_rgb.shape[:2]
    src_rgb = np.clip(img_rgb, 0, 255).astype(np.uint8)
    raw_rgb = (
        np.clip(orig_rgb_raw, 0, 255).astype(np.uint8)
        if (orig_rgb_raw is not None and orig_rgb_raw.shape[:2] == (h, w))
        else src_rgb
    )

    # 1. 전경 전량 제거 마스크 M_all_fg 구축 (margin_ambient_prop 보호 차감 절대 금지)
    m_all_fg, fg_meta = _build_all_fg_mask(
        src_rgb,
        all_objects_mask,
        solid_text_mask,
        wm_mask,
        isnet_prob,
        fastsam_raw,
    )
    bg_remove_mask_u8 = m_all_fg.astype(np.uint8) * 255

    if not m_all_fg.any():
        clean_bg, txt_cleaned, br_restored = _run_stage3_postclean(
            src_rgb, raw_rgb, solid_text_mask, wm_mask, br_corner_fn
        )
        return clean_bg, bg_remove_mask_u8, {
            "version": "7.0",
            **fg_meta,
            "y_horizon": None,
            "has_desk_mat": False,
            "mat_poly": None,
            "boundary_auto_estimated": False,
            "stage1_applied": False,
            "stage2_mode": "skip_empty",
            "lower_mask_ratio": 0.0,
            "lama_calls": 0,
            "text_residual_cleaned": txt_cleaned,
            "br_corner_restored": br_restored,
        }

    # 2. Stage 0: y_horizon & mat_poly 수신 (또는 내부 자동 추정)
    y_horizon, has_desk_mat, mat_poly, auto_est = _resolve_bg_boundary(
        src_rgb, m_all_fg, bg_boundary_info
    )

    # 3. 데스크 매트가 없는 일반 슬라이드(S09, S15 등)는 상/하단 분할 시 수평 단절선(Horizontal Seam)이
    #    생길 수 있으므로 전체 화면 단일 패스 LaMa로 이음새 0% 복원!
    if not has_desk_mat:
        canvas = _call_lama(
            lama_fn,
            src_rgb,
            m_all_fg.astype(np.uint8) * 255,
            max_side=1024,
            feather_ksize=9,
        )
        lama_s1 = 1
        lama_s2 = 0
        stage1_applied = True
        stage2_mode = "single_pass_full_lama"
        lower_mask_ratio = float(m_all_fg.mean())
    else:
        # 3. Stage 1 (Pass 1): 상단 벽면·조명 독립 복원 (y < y_horizon + 28)
        y_top_end = min(h, max(32, int(y_horizon) + 28))
        top_clean, lama_s1, stage1_applied = _restore_stage1_upper_wall(
            src_rgb, m_all_fg, y_horizon, lama_fn=lama_fn
        )

        canvas = src_rgb.copy()
        canvas[:y_top_end, :] = top_clean

        # 4. Stage 2 (Pass 2): 하단 책상·초록 매트 경계선 보존 복원 (y >= y_horizon - 16)
        y_bot_start = max(0, int(y_horizon) - 16)
        bot_clean, lama_s2, stage2_mode, lower_mask_ratio = _restore_stage2_lower_desk(
            canvas,
            m_all_fg,
            y_horizon,
            has_desk_mat,
            mat_poly,
            lama_fn=lama_fn,
        )

        # 상단(Stage 1)과 하단(Stage 2) 겹침 구간 부드러운 수직 블렌딩
        overlap_h = max(0, y_top_end - y_bot_start)
        if overlap_h >= 4:
            ramp = np.linspace(0.0, 1.0, overlap_h, dtype=np.float32)[:, None, None]
            blended_ov = np.clip(
                bot_clean[:overlap_h, :].astype(np.float32) * ramp
                + canvas[y_bot_start:y_top_end, :].astype(np.float32) * (1.0 - ramp),
                0.0,
                255.0,
            ).astype(np.uint8)
            canvas[y_bot_start:y_top_end, :] = blended_ov
            if y_top_end < h:
                canvas[y_top_end:, :] = bot_clean[overlap_h:, :]
        else:
            canvas[y_bot_start:, :] = bot_clean

    # 5. Stage 3: 잔상 Zero-Residual 정화 + 대칭 우하단 모서리 자동 복원
    clean_bg, txt_cleaned, br_restored = _run_stage3_postclean(
        canvas, raw_rgb, solid_text_mask, wm_mask, br_corner_fn
    )

    bg_meta: dict[str, Any] = {
        "version": "7.0",
        **fg_meta,
        "y_horizon": int(y_horizon),
        "has_desk_mat": bool(has_desk_mat),
        "mat_poly": mat_poly.tolist() if mat_poly is not None else None,
        "boundary_auto_estimated": bool(auto_est),
        "stage1_applied": bool(stage1_applied),
        "stage2_mode": str(stage2_mode),
        "lower_mask_ratio": round(float(lower_mask_ratio), 4),
        "lama_calls": int(lama_s1 + lama_s2),
        "text_residual_cleaned": bool(txt_cleaned),
        "br_corner_restored": bool(br_restored),
    }
    return clean_bg, bg_remove_mask_u8, bg_meta
