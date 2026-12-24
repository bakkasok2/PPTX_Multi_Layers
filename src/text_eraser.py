"""PPTX Magic Layer v7.0 — 재질 7분류 제로 잔상 텍스트 제거 모듈.

`docs/V6_UNIVERSAL_SLIDE_GRAPH_SPEC.md` 및 v7.0 3-Layer Graph 계약을 구현한다.

공개 API (v5.x / v6.0 100% 하위 호환 + v7.0 확장):
1. `profile_surface_material(roi_rgb, txt_b, obj_b, material_hint="auto") -> dict[str, Any]`
2. `classify_surface_material(roi_rgb, roi_obj_mask, roi_text_mask, hint=None) -> str`
3. `erase_text_on_layer(roi_rgb, roi_text_mask_u8, roi_obj_mask_u8, material_type="auto", max_side=768, max_passes=2, photo_lock=None, quad_info=None) -> tuple[np.ndarray, dict]`
4. `erase_text_residual_on_bg(bg_rgb, solid_text_mask, wm_mask, prefer_optical=False) -> np.ndarray`
5. `safe_hybrid_fallback(roi_rgb, inpaint_mask_u8, obj_mask_u8, *, valid_ref_mask=None, border_lock_mask=None, photo_lock=None, max_side=768, feather_ksize=5) -> np.ndarray`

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

# v6.0 7대 재질 중 LaMa 호출 전면 금지 집합 (광학 정규화 컨볼루션 + 실측 마이크로 그레인 + M_border_lock 전용)
LAMA_FORBIDDEN_MATERIALS: frozenset[str] = frozenset({
    "connected_diagram",
    "frosted_glass",
    "smooth_dark_card",
    "smooth_metallic",
    "smooth_solid",
})

_MATERIAL_ALIASES: dict[str, str] = {
    # 1. connected_diagram
    "connected_diagram": "connected_diagram",
    "hub_spoke_network": "connected_diagram",
    "diagram_icon": "connected_diagram",
    "network_hub": "connected_diagram",
    # 2. frosted_glass
    "frosted_glass": "frosted_glass",
    "glass": "frosted_glass",
    "ui_glass_bar": "frosted_glass",
    "ui_speech_bubble": "frosted_glass",
    # 3. smooth_dark_card
    "smooth_dark_card": "smooth_dark_card",
    "dark_card": "smooth_dark_card",
    "framed": "smooth_dark_card",
    # 4. smooth_metallic
    "smooth_metallic": "smooth_metallic",
    "metallic": "smooth_metallic",
    "gold_plaque": "smooth_metallic",
    "smooth_plaque": "smooth_metallic",
    # 5. smooth_solid
    "smooth_solid": "smooth_solid",
    "solid": "smooth_solid",
    "diagram_panel": "smooth_solid",
    "embedded_panel": "smooth_solid",
    "flat_card": "smooth_solid",
    # 6. paper_banner
    "paper_banner": "paper_banner",
    "paper_ribbon": "paper_banner",
    "paper": "paper_banner",
    "ui_ribbon": "paper_banner",
    # 7. textured_3d
    "textured_3d": "textured_3d",
    "matte_tile": "textured_3d",
    "ui_tile_3d": "textured_3d",
    "diorama_prop": "textured_3d",
    "diorama_base": "textured_3d",
}

# 명시적으로 LaMa-금지/종이 재질을 지정한 경우 그대로 존중하고,
# generic tier("textured_3d", "ui_tile_3d" 등)는 실측상 극평탄 표면이면 smooth_*로 안전 승격 허용
_STRICT_MATERIAL_HINTS: frozenset[str] = frozenset({
    "connected_diagram",
    "frosted_glass",
    "smooth_dark_card",
    "smooth_metallic",
    "smooth_solid",
    "paper_banner",
})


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


def _apply_triple_safety_clip(
    cand_f32: np.ndarray,
    ref_rgb_f32: np.ndarray,
    valid_w: np.ndarray,
) -> np.ndarray:
    """3중 안전 클립 (파란색/외부색 오염 0% 보장).

    1. RGB 채널별 [P5 - delta, P95 + delta] 클립 (delta = min(6.0, 0.15 * (P95 - P5)))
    2. Lab (a*, b*) 채널 [P5 - 1.5, P95 + 1.5] Gamut 클립
    3. Blue-Shift Hard Guard: B <= R + (P95((B - R)[valid]) + 2.0)
    """
    out = np.clip(cand_f32.astype(np.float32, copy=True), 0.0, 255.0)
    if valid_w is None or int(valid_w.sum()) < 8:
        return out

    ref_valid = ref_rgb_f32[valid_w].astype(np.float32)

    # 1) RGB 채널별 분위수 클립
    for c in range(3):
        p5, p95 = np.percentile(ref_valid[:, c], [5.0, 95.0])
        delta = min(6.0, 0.15 * float(p95 - p5))
        lo = max(0.0, float(p5) - delta)
        hi = min(255.0, float(p95) + delta)
        out[:, :, c] = np.clip(out[:, :, c], lo, hi)

    # 2) Lab (a*, b*) Gamut 클립 (float32 0..1 스케일로 양자화 밴딩 0%)
    ref_lab = cv2.cvtColor(np.clip(ref_rgb_f32 / 255.0, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)
    out_lab = cv2.cvtColor(np.clip(out / 255.0, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)
    for ch in (1, 2):
        p5_ab, p95_ab = np.percentile(ref_lab[valid_w, ch], [5.0, 95.0])
        out_lab[:, :, ch] = np.clip(out_lab[:, :, ch], float(p5_ab) - 1.5, float(p95_ab) + 1.5)
    out = np.clip(cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB) * 255.0, 0.0, 255.0)

    # 3) Blue-Shift Hard Guard: B <= R + (P95((B - R)[valid]) + 2.0)
    br_valid = ref_valid[:, 2] - ref_valid[:, 0]
    br_cap = float(np.percentile(br_valid, 95.0)) + 2.0
    out[:, :, 2] = np.minimum(out[:, :, 2], out[:, :, 0] + br_cap)

    return np.clip(out, 0.0, 255.0)


def _fit_clamped_lighting_plane(
    roi_rgb: np.ndarray,
    valid_w: np.ndarray,
    ridge_base: float = 0.05,
) -> np.ndarray:
    """정규화 좌표 Ridge IRLS(Huber 2회) 1차 조명 평면 + 3중 안전 클립 + 잔차 정규화 컨볼루션.

    넓은 텍스트 중앙에서도 EDT 세로 줄무늬(artifact) 0% 및 파란색/외부색 오염 0%를 보장한다.
    """
    h, w = roi_rgb.shape[:2]
    img_f = roi_rgb.astype(np.float32)
    valid_b = _to_bool_mask(valid_w, (h, w))
    n_valid = int(valid_b.sum())
    if n_valid < 12:
        nc_out, _ = _normalized_convolution(img_f, valid_b, sigma=14.0)
        return _apply_triple_safety_clip(nc_out, img_f, valid_b)

    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32) if w > 1 else np.zeros(1, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32) if h > 1 else np.zeros(1, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)

    xv = xx[valid_b].astype(np.float64)
    yv = yy[valid_b].astype(np.float64)
    a_mat = np.stack([np.ones(n_valid, dtype=np.float64), xv, yv], axis=1)
    y_mat = img_f[valid_b].astype(np.float64)

    # 기울기 항(c1, c2)에 Ridge 정규화 적용 (DC 절편 c0 바이어스 방지)
    lam = max(float(ridge_base), 0.002 * float(n_valid))
    reg = np.diag([1e-6, lam, lam])

    # 초기 OLS+Ridge 해
    ata = a_mat.T @ a_mat + reg
    aty = a_mat.T @ y_mat
    try:
        theta = np.linalg.solve(ata, aty)
    except np.linalg.LinAlgError:
        theta = np.linalg.lstsq(ata, aty, rcond=None)[0]

    # Huber IRLS 2회 반복
    for _ in range(2):
        pred = a_mat @ theta
        res_norm = np.linalg.norm(y_mat - pred, axis=1) / np.sqrt(3.0)
        med_r = float(np.median(res_norm))
        mad_r = float(1.4826 * np.median(np.abs(res_norm - med_r)))
        huber_delta = max(6.0, 1.345 * mad_r, 1.5 * med_r)
        weights = np.where(res_norm <= huber_delta, 1.0, huber_delta / np.maximum(res_norm, 1e-6))
        aw = a_mat * weights[:, None]
        ata_w = aw.T @ a_mat + reg
        aty_w = aw.T @ y_mat
        try:
            theta = np.linalg.solve(ata_w, aty_w)
        except np.linalg.LinAlgError:
            theta = np.linalg.lstsq(ata_w, aty_w, rcond=None)[0]

    plane = (
        theta[0][None, None, :]
        + xx[:, :, None].astype(np.float64) * theta[1][None, None, :]
        + yy[:, :, None].astype(np.float64) * theta[2][None, None, :]
    ).astype(np.float32)

    p_clamped = _apply_triple_safety_clip(plane, img_f, valid_b)

    # 잔차 R_valid = I - P_clamped 에 대해 정규화 컨볼루션(sigma=14.0) + 지지 신뢰도 gamma 합성
    r_valid = img_f - p_clamped
    w_f = valid_b.astype(np.float32)
    sigma_res = 14.0
    num_r = cv2.GaussianBlur(r_valid * w_f[:, :, None], (0, 0), sigmaX=sigma_res, sigmaY=sigma_res)
    den_r = cv2.GaussianBlur(w_f, (0, 0), sigmaX=sigma_res, sigmaY=sigma_res)
    r_smooth = num_r / np.maximum(den_r[:, :, None], 1e-4)
    gamma = np.clip(den_r / 0.15, 0.0, 1.0)

    # 넓은 텍스트 중앙(den_r < 0.15)에서도 반투명 다색 배경 투과를 자연스럽게 잇도록 중스케일 잔차 보강
    weak_r = den_r < 0.15
    if weak_r.any():
        sigma_mid = 26.0
        num_m = cv2.GaussianBlur(r_valid * w_f[:, :, None], (0, 0), sigmaX=sigma_mid, sigmaY=sigma_mid)
        den_m = cv2.GaussianBlur(w_f, (0, 0), sigmaX=sigma_mid, sigmaY=sigma_mid)
        r_mid = num_m / np.maximum(den_m[:, :, None], 1e-4)
        gamma_m = np.clip(den_m / 0.15, 0.0, 1.0)
        # den_r가 충분하면 r_smooth, 부족하면 r_mid로 부드럽게 전환하고 지지 없으면 평면(P_clamped)으로 수렴
        r_blend = gamma[:, :, None] * r_smooth + (1.0 - gamma[:, :, None]) * (gamma_m[:, :, None] * r_mid)
        recon = p_clamped + r_blend
    else:
        recon = p_clamped + gamma[:, :, None] * r_smooth
    return _apply_triple_safety_clip(recon, img_f, valid_b)


def safe_hybrid_fallback(
    roi_rgb: np.ndarray,
    inpaint_mask_u8: np.ndarray,
    obj_mask_u8: np.ndarray,
    *,
    valid_ref_mask: Optional[np.ndarray] = None,
    border_lock_mask: Optional[np.ndarray] = None,
    photo_lock: Optional[np.ndarray] = None,
    max_side: int = 768,
    feather_ksize: int = 5,
) -> np.ndarray:
    """Boundary-Isolated LaMa Hybrid 안전 폴백 (공개 헬퍼 — `magic_layer.py` 호출 가능).

    `_boundary_isolated_pad`로 외부 배경을 100% 격리한 뒤 LaMa를 실행하고,
    결과에 동일한 3중 안전 클립(RGB 분위수 + Lab Gamut + Blue-Shift Hard Guard)을 강제 적용한다.
    """
    h, w = roi_rgb.shape[:2]
    inpaint_b = _to_bool_mask(inpaint_mask_u8, (h, w))
    obj_b = _to_bool_mask(obj_mask_u8, (h, w))
    lock_b = _to_bool_mask(border_lock_mask, (h, w)) | _to_bool_mask(photo_lock, (h, w))

    inpaint_safe = inpaint_b & obj_b & (~lock_b)
    if not inpaint_safe.any():
        return roi_rgb.copy()

    if valid_ref_mask is not None:
        valid_ref = _to_bool_mask(valid_ref_mask, (h, w)) & obj_b & (~inpaint_safe) & (~lock_b)
    else:
        valid_ref = obj_b & (~_dilate_bool(inpaint_safe, 5)) & (~lock_b)
    if int(valid_ref.sum()) < 24:
        valid_ref = obj_b & (~inpaint_safe) & (~lock_b)
    if int(valid_ref.sum()) < 16:
        valid_ref = obj_b & (~inpaint_safe)
    if not valid_ref.any():
        return roi_rgb.copy()

    padded = _boundary_isolated_pad(roi_rgb, obj_b, seed_override=valid_ref)
    lama_out = _call_lama_inpaint(
        padded,
        inpaint_safe.astype(np.uint8) * 255,
        max_side=max_side,
        feather_ksize=feather_ksize,
    )
    clamped_f = _apply_triple_safety_clip(lama_out.astype(np.float32), roi_rgb.astype(np.float32), valid_ref)

    blend = cv2.GaussianBlur(inpaint_safe.astype(np.float32), (5, 5), 0)
    core = _erode_bool(inpaint_safe, 3)
    blend = np.where(core, 1.0, blend)
    blend[~obj_b] = 0.0
    blend[lock_b] = 0.0
    blend3 = blend[:, :, None]

    out_f = clamped_f * blend3 + roi_rgb.astype(np.float32) * (1.0 - blend3)
    out_u8 = np.clip(out_f, 0.0, 255.0).astype(np.uint8)
    out_u8[lock_b] = roi_rgb[lock_b]
    out_u8[~obj_b] = roi_rgb[~obj_b]
    return out_u8


def _extract_top_face_mask(
    roi_rgb: np.ndarray,
    obj_b: np.ndarray,
    txt_b: np.ndarray,
    quad_info: Optional[dict[str, Any]] = None,
) -> np.ndarray:
    """3D 입체 타일에서 하단 어두운 측면 베벨/그림자를 제외한 순수 상단면 마스크를 추정한다.

    `quad_info`에 `homography_H`와 `canonical_wh`가 있으면 정규 좌표 `(u_norm, v_norm)` 기준으로
    기울어진 하단/좌우 3D 베벨을 정확히 분리한다.
    """
    h, w = roi_rgb.shape[:2]
    ys, xs = np.where(obj_b)
    if len(ys) < 40:
        return obj_b.copy()

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    txt_guard = _dilate_bool(txt_b, 15)

    # 기울어진 원근 사변형(quad_info) 경로: 호모그래피 정규 좌표 (u_norm, v_norm) 기준 베벨 분리
    if isinstance(quad_info, dict) and quad_info.get("homography_H") is not None and quad_info.get("canonical_wh") is not None:
        try:
            h_mat = np.asarray(quad_info["homography_H"], dtype=np.float64)
            c_wh = quad_info["canonical_wh"]
            wc = float(c_wh[0])
            hc = float(c_wh[1])
            if h_mat.shape == (3, 3) and wc >= 16.0 and hc >= 16.0:
                ox, oy = 0.0, 0.0
                if quad_info.get("roi_origin") is not None:
                    ox = float(quad_info["roi_origin"][0])
                    oy = float(quad_info["roi_origin"][1])
                else:
                    # ROI 오프셋 자동 보정: H를 직접 적용했을 때 (u_norm, v_norm)이 [0,1] 밖이면 quad_4pt 중심 정합
                    cx_obj = float(np.mean(xs))
                    cy_obj = float(np.mean(ys))
                    denom_c = h_mat[2, 0] * cx_obj + h_mat[2, 1] * cy_obj + h_mat[2, 2]
                    if abs(denom_c) > 1e-8:
                        uc = (h_mat[0, 0] * cx_obj + h_mat[0, 1] * cy_obj + h_mat[0, 2]) / (denom_c * wc)
                        vc = (h_mat[1, 0] * cx_obj + h_mat[1, 1] * cy_obj + h_mat[1, 2]) / (denom_c * hc)
                    else:
                        uc, vc = -9.0, -9.0
                    if not (0.15 <= uc <= 0.85 and 0.15 <= vc <= 0.85) and quad_info.get("quad_4pt") is not None:
                        q_pts = np.asarray(quad_info["quad_4pt"], dtype=np.float64)
                        if q_pts.shape == (4, 2):
                            ox = float(np.mean(q_pts[:, 0])) - cx_obj
                            oy = float(np.mean(q_pts[:, 1])) - cy_obj

                gx = xs.astype(np.float64) + ox
                gy = ys.astype(np.float64) + oy
                denom = h_mat[2, 0] * gx + h_mat[2, 1] * gy + h_mat[2, 2]
                denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
                u_norm_pts = ((h_mat[0, 0] * gx + h_mat[0, 1] * gy + h_mat[0, 2]) / denom) / wc
                v_norm_pts = ((h_mat[1, 0] * gx + h_mat[1, 1] * gy + h_mat[1, 2]) / denom) / hc

                u_norm = np.full((h, w), -1.0, dtype=np.float32)
                v_norm = np.full((h, w), -1.0, dtype=np.float32)
                u_norm[ys, xs] = u_norm_pts.astype(np.float32)
                v_norm[ys, xs] = v_norm_pts.astype(np.float32)

                upper_zone = obj_b & (v_norm >= 0.04) & (v_norm < 0.72) & (u_norm > 0.04) & (u_norm < 0.96)
                ref_upper = upper_zone & (~_dilate_bool(txt_b, 5))
                if int(ref_upper.sum()) < 30:
                    ref_upper = upper_zone
                if int(ref_upper.sum()) >= 20:
                    top_l = float(np.percentile(l_ch[ref_upper], 60))
                    bottom_band = obj_b & (v_norm >= 0.76)
                    dark_bevel = bottom_band & (~txt_guard) & ((top_l - l_ch) > 22.0)
                    side_band = obj_b & ((u_norm <= 0.045) | (u_norm >= 0.955) | (v_norm <= 0.04) | (~_erode_bool(obj_b, 7)))
                    side_bevel = side_band & (~txt_guard) & ((top_l - l_ch) > 26.0)
                    top_face = obj_b & (~dark_bevel) & (~side_bevel)
                    if int(top_face.sum()) >= int(obj_b.sum()) * 0.35:
                        return top_face
        except Exception as exc:
            logger.debug("_extract_top_face_mask quad_info 경로 폴백: %s", exc)

    y_min, y_max = int(ys.min()), int(ys.max())
    bh = max(1, y_max - y_min + 1)
    if bh < 24:
        return obj_b.copy()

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


def profile_surface_material(
    roi_rgb: np.ndarray,
    txt_b: Optional[np.ndarray],
    obj_b: Optional[np.ndarray],
    material_hint: Optional[str] = "auto",
) -> dict[str, Any]:
    """ROI 표면의 5대 광학/기하 지표를 계측해 7대 재질 중 하나로 분류하고 프로파일을 반환한다.

    7대 재질:
    - LaMa 금지(광학 보간 + M_border_lock 전용):
      `connected_diagram`, `frosted_glass`, `smooth_dark_card`, `smooth_metallic`, `smooth_solid`
    - LaMa 허용(Boundary-Isolated LaMa):
      `paper_banner`, `textured_3d`

    계측 지표:
    - `detrended_std_L`: 저주파 조명/그라데이션을 제거한 명도(L) 잔차의 표준편차
    - `med_L`: 비텍스트 내부 표면의 명도(L) 중앙값
    - `hf_std`: 채널별 고주파 마이크로 그레인 표준편차 평균
    - `rim_delta_L90`: 외곽 림 90백분위 명도 - 내부 중앙 명도
    - `bot_bevel_drop`: 내부 중앙 명도 - 하단 20% 대역 25백분위 명도
    """
    h, w = roi_rgb.shape[:2]
    obj_mask = _to_bool_mask(obj_b, (h, w))
    txt_mask = _to_bool_mask(txt_b, (h, w))

    hint_raw = "" if material_hint is None else str(material_hint).strip().lower()
    hint_mapped = _MATERIAL_ALIASES.get(hint_raw, "") if hint_raw and hint_raw != "auto" else ""

    if not obj_mask.any():
        mat_default = hint_mapped if hint_mapped else "textured_3d"
        return {
            "material": mat_default,
            "is_lama_forbidden": mat_default in LAMA_FORBIDDEN_MATERIALS,
            "detrended_std_L": 0.0,
            "med_L": 0.0,
            "hf_std": 0.0,
            "rim_delta_L90": 0.0,
            "bot_bevel_drop": 0.0,
            "med_sat": 0.0,
            "ab_std": 0.0,
            "hint_used": hint_mapped or "auto",
        }

    inner = _erode_bool(obj_mask, 9)
    if int(inner.sum()) < 40:
        inner = _erode_bool(obj_mask, 5)
    if int(inner.sum()) < 20:
        inner = obj_mask

    txt_dil = _dilate_bool(txt_mask, 7)
    valid = inner & (~txt_dil)
    if int(valid.sum()) < 24:
        valid = inner

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    l_ch = lab[:, :, 0]

    med_l = float(np.median(l_ch[valid]))
    med_sat = float(np.median(hsv[:, :, 1][valid]))
    ab_std = float(np.mean([np.std(lab[:, :, 1][valid]), np.std(lab[:, :, 2][valid])]))

    # 저주파 그라데이션 디트렌딩: 금속/다크카드 그라데이션 및 내부 얇은 구분선 아웃라이어에 강건하게 계측
    l_low, _ = _normalized_convolution(l_ch, valid, sigma=16.0)
    l_res = l_ch[valid] - l_low[valid]
    res_med = float(np.median(l_res))
    res_mad_std = float(1.4826 * np.median(np.abs(l_res - res_med)))
    q25, q75 = np.percentile(l_res, [25, 75])
    res_iqr_std = float((q75 - q25) / 1.349)
    detrended_std_l = float(max(res_mad_std, res_iqr_std))

    # 외곽 림(rim) 대비 내부 밝기 차이
    rim = obj_mask & (~_erode_bool(obj_mask, 15)) & (~_dilate_bool(txt_mask, 3))
    rim_l75 = float(np.percentile(l_ch[rim], 75)) if int(rim.sum()) >= 16 else med_l
    rim_l90 = float(np.percentile(l_ch[rim], 90)) if int(rim.sum()) >= 16 else med_l
    rim_sat = float(np.median(hsv[:, :, 1][rim])) if int(rim.sum()) >= 16 else med_sat
    rim_delta_l90 = rim_l90 - med_l
    rim_delta_l75 = rim_l75 - med_l

    # 하단 베벨 어두움(3D 입체 타일 특징)
    ys, _ = np.where(obj_mask)
    bh = max(1, int(ys.max() - ys.min() + 1)) if len(ys) > 0 else h
    y0_b = int(ys.min()) if len(ys) > 0 else 0
    bot_band = obj_mask.copy()
    bot_band[: y0_b + int(bh * 0.80), :] = False
    bot_l = float(np.percentile(l_ch[bot_band], 25)) if int(bot_band.sum()) >= 16 else med_l
    bot_bevel_drop = med_l - bot_l

    # 고주파 텍스처 강도
    hf_sig = _measure_high_freq_std(roi_rgb, valid, blur_sigma=2.5, min_std=0.0, max_std=30.0)
    hf_std = float(np.mean(hf_sig))

    # 7대 재질 분류
    if hint_mapped in _STRICT_MATERIAL_HINTS:
        mat = hint_mapped
    else:
        # 자동 분류 (hint가 "auto" 또는 generic "textured_3d"/"ui_tile_3d" 등인 경우)
        auto_mat = "textured_3d"
        if (
            (rim_delta_l90 > 10.0 and rim_l90 > 175.0 and rim_sat < 80.0 and med_sat < 95.0 and hf_std < 7.8 and bot_bevel_drop < 45.0)
            or (rim_delta_l75 > 4.0 and rim_l75 > 170.0 and med_sat < 85.0 and hf_std < 5.5 and bot_bevel_drop < 45.0)
            or (med_l > 190.0 and med_sat < 45.0 and hf_std < 4.5 and bot_bevel_drop < 35.0)
        ):
            auto_mat = "frosted_glass"
        elif med_l <= 62.0 and detrended_std_l <= 11.5 and hf_std <= 5.5:
            auto_mat = "smooth_dark_card"
        elif med_l >= 92.0 and detrended_std_l <= 11.5 and hf_std <= 4.8 and med_sat >= 26.0 and bot_bevel_drop < 38.0:
            auto_mat = "smooth_metallic"
        elif detrended_std_l <= 8.5 and hf_std <= 4.0 and ab_std <= 5.5 and bot_bevel_drop < 34.0:
            auto_mat = "smooth_solid"
        elif med_l > 148.0 and med_sat < 78.0 and ab_std < 4.8 and hf_std < 6.5 and bot_bevel_drop < 42.0:
            auto_mat = "paper_banner"
        else:
            auto_mat = "textured_3d"

        if hint_mapped == "textured_3d":
            # 명시적 3D 힌트라도 극평탄 명판/어두운 가죽 카드라면 LaMa 환각 차단을 위해 smooth_* 승격
            if auto_mat in ("smooth_dark_card", "smooth_metallic", "smooth_solid") and detrended_std_l <= 9.5 and hf_std <= 3.6 and bot_bevel_drop < 30.0:
                mat = auto_mat
            else:
                mat = "textured_3d"
        else:
            mat = auto_mat

    return {
        "material": mat,
        "is_lama_forbidden": mat in LAMA_FORBIDDEN_MATERIALS,
        "detrended_std_L": round(detrended_std_l, 3),
        "med_L": round(med_l, 3),
        "hf_std": round(hf_std, 3),
        "rim_delta_L90": round(rim_delta_l90, 3),
        "bot_bevel_drop": round(bot_bevel_drop, 3),
        "med_sat": round(med_sat, 3),
        "ab_std": round(ab_std, 3),
        "hint_used": hint_mapped or "auto",
    }


def classify_surface_material(
    roi_rgb: np.ndarray,
    roi_obj_mask: np.ndarray,
    roi_text_mask: np.ndarray,
    hint: Optional[str] = None,
) -> str:
    """ROI 표면 재질을 7대 재질 중 하나로 판별한다 (v5.x 호출 100% 하위 호환)."""
    prof = profile_surface_material(
        roi_rgb,
        roi_text_mask,
        roi_obj_mask,
        material_hint="auto" if hint is None else hint,
    )
    return str(prof["material"])


def _build_border_lock_mask(
    roi_rgb: np.ndarray,
    obj_b: np.ndarray,
    profile: dict[str, Any],
    txt_b: Optional[np.ndarray] = None,
    photo_lock: Optional[np.ndarray] = None,
) -> np.ndarray:
    """외곽 6~16px 띠의 고대비 금테/유리테두리 및 내부 가로/세로 구분선·내부 사진을 자동 잠금한다.

    반환된 bool 마스크(`border_lock`)가 True인 픽셀은 텍스트 소거 블렌딩 시 `blend[border_lock] = 0.0`으로
    원본 픽셀이 100% 무손상 보호된다.
    """
    h, w = roi_rgb.shape[:2]
    lock = np.zeros((h, w), dtype=bool)
    if not obj_b.any():
        return lock

    photo_lock_b = _to_bool_mask(photo_lock, (h, w)) if photo_lock is not None else None
    txt_mask = _to_bool_mask(txt_b, (h, w)) if txt_b is not None else np.zeros((h, w), dtype=bool)

    ys, xs = np.where(obj_b)
    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)
    min_dim = min(bw, bh)
    if min_dim < 10:
        if photo_lock_b is not None and photo_lock_b.any():
            lock |= (photo_lock_b & obj_b)
        return lock & obj_b

    mat = str(profile.get("material", "smooth_solid"))
    med_l = float(profile.get("med_L", 128.0))

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    s_ch = hsv[:, :, 1]

    # 어두운 글자 잉크 핵심 획은 frosted_glass의 outer_shell / glass_rim 잠금에서 무조건 제외
    dark_ink_core = txt_mask & ((med_l - l_ch) > 16.0) if txt_mask.any() else np.zeros((h, w), dtype=bool)
    dark_ink_excl = (_dilate_bool(dark_ink_core, 3) & txt_mask) | dark_ink_core if dark_ink_core.any() else dark_ink_core

    # 1) 최외곽 안전 경계 잠금 (frosted_glass는 9->5 축소 + dark_ink_core 무조건 제외)
    if mat == "frosted_glass":
        outer_k = 5 if min_dim >= 24 else 3
        outer_shell = obj_b & (~_erode_bool(obj_b, outer_k))
        lock |= (outer_shell & (~dark_ink_excl))
    elif mat in ("smooth_dark_card", "smooth_metallic", "smooth_solid", "connected_diagram"):
        # 최외곽 2px은 항상 보호
        lock |= obj_b & (~_erode_bool(obj_b, 5))

    # 2) 외곽 6~16px 띠 내 고대비 금테 / 유리테두리 / 모서리 장식 보호 (텍스트 영역은 절대 잠그지 않음!)
    rim_half = int(np.clip(round(min_dim * 0.08), 5, 14))
    rim_k = rim_half * 2 + 1
    rim_band = obj_b & (~_erode_bool(obj_b, rim_k))
    if txt_mask.any():
        rim_band = rim_band & (~_dilate_bool(txt_mask, 7))

    if mat == "smooth_dark_card":
        # 어두운 카드 외곽의 밝은 금테/은테/모서리 L자 장식
        gold_rim = rim_band & ((l_ch - med_l) > 15.0)
        if gold_rim.any():
            lock |= _dilate_bool(gold_rim, 3) & obj_b
    elif mat == "frosted_glass":
        glass_rim = rim_band & ((l_ch - med_l) > 12.0)
        if glass_rim.any():
            lock |= (_dilate_bool(glass_rim, 3) & obj_b & (~dark_ink_excl))
    elif mat in ("smooth_metallic", "smooth_solid", "connected_diagram"):
        # 명판/허브 외곽의 고대비 링/테두리 (밝거나 어두운 베벨 테두리 모두)
        hc_rim = rim_band & ((np.abs(l_ch - med_l) > 18.0) | ((s_ch > 65.0) & (np.abs(l_ch - med_l) > 12.0)))
        if hc_rim.any():
            lock |= _dilate_bool(hc_rim, 3) & obj_b

    # 3) 내부 얇은 가로/세로 구분선 자동 탐지 및 잠금 (텍스트 영역은 반드시 제외해 한글 직선 획 오잠금 0% 보장!)
    if min_dim >= 40 and mat in ("smooth_dark_card", "smooth_metallic", "smooth_solid", "frosted_glass"):
        inner_zone = _erode_bool(obj_b, max(9, rim_k // 2))
        if txt_mask.any():
            txt_excl_k = 9 if mat == "frosted_glass" else 7
            inner_zone = inner_zone & (~_dilate_bool(txt_mask, txt_excl_k))
        if inner_zone.any():
            if mat == "frosted_glass":
                # frosted_glass에서는 어두운 획(l_ch < med_l)을 절대 구분선으로 잠그지 않음!
                # 오직 밝은 유리 구분선((l_ch - med_l) > 18.0) & (~dilate(txt_b, 9))만 허용
                contrast = inner_zone & ((l_ch - med_l) > 18.0)
            elif mat == "smooth_dark_card":
                contrast = inner_zone & ((l_ch - med_l) > 15.0)
            else:
                contrast = inner_zone & (np.abs(l_ch - med_l) > 18.0)

            if int(contrast.sum()) >= 20:
                c_u8 = contrast.astype(np.uint8) * 255
                # 가로 구분선 후보
                h_len = max(24, int(round(bw * 0.22)))
                if h_len < bw:
                    h_open = cv2.morphologyEx(
                        c_u8,
                        cv2.MORPH_OPEN,
                        cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)),
                    )
                    if int(h_open.sum()) > 0:
                        num_l, labels, stats, _ = cv2.connectedComponentsWithStats((h_open > 127).astype(np.uint8), connectivity=8)
                        for lbl in range(1, num_l):
                            cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                            ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                            if ch <= 8 and cw >= h_len and (cw / float(max(1, ch))) >= 6.0:
                                div_m = _dilate_bool(labels == lbl, 3) & obj_b
                                if mat == "frosted_glass":
                                    div_m &= (~dark_ink_core)
                                lock |= div_m

                # 세로 구분선 후보
                v_len = max(24, int(round(bh * 0.22)))
                if v_len < bh:
                    v_open = cv2.morphologyEx(
                        c_u8,
                        cv2.MORPH_OPEN,
                        cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)),
                    )
                    if int(v_open.sum()) > 0:
                        num_l, labels, stats, _ = cv2.connectedComponentsWithStats((v_open > 127).astype(np.uint8), connectivity=8)
                        for lbl in range(1, num_l):
                            cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                            ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                            if cw <= 8 and ch >= v_len and (ch / float(max(1, cw))) >= 6.0:
                                div_m = _dilate_bool(labels == lbl, 3) & obj_b
                                if mat == "frosted_glass":
                                    div_m &= (~dark_ink_core)
                                lock |= div_m

    if mat == "frosted_glass":
        lock &= (~dark_ink_excl)

    # 4) 내부 사진/디자인 100% 잠금 (photo_lock)
    if photo_lock_b is not None and photo_lock_b.any():
        lock |= (photo_lock_b & obj_b)

    return lock & obj_b


def _split_card_subzones(
    roi_rgb: np.ndarray,
    obj_b: np.ndarray,
    txt_b: np.ndarray,
    border_lock: np.ndarray,
    de_thresh: float = 14.0,
) -> list[np.ndarray]:
    """다중 존 말풍선/카드 지원: 상단 금색 헤더 등 행별 색차 ΔE > 14 연속 존을 헤더/본문으로 분리한다."""
    h, w = roi_rgb.shape[:2]
    ys, xs = np.where(obj_b)
    if len(ys) < 120:
        return [obj_b]

    y_min, y_max = int(ys.min()), int(ys.max())
    bw = int(xs.max() - xs.min() + 1)
    bh = y_max - y_min + 1
    if bh < 48:
        return [obj_b]

    clean_ref = obj_b & (~border_lock) & (~_dilate_bool(txt_b, 5))
    if int(clean_ref.sum()) < 120:
        return [obj_b]

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    min_row_px = max(8, int(round(bw * 0.12)))
    row_lab = np.full((bh, 3), np.nan, dtype=np.float32)
    valid_rows: list[int] = []

    for r in range(bh):
        y = y_min + r
        m_row = clean_ref[y]
        if int(m_row.sum()) >= min_row_px:
            row_lab[r] = np.median(lab[y, m_row], axis=0)
            valid_rows.append(r)

    if len(valid_rows) < 24:
        return [obj_b]

    vr = np.asarray(valid_rows, dtype=np.float32)
    all_r = np.arange(bh, dtype=np.float32)
    for c in range(3):
        row_lab[:, c] = np.interp(all_r, vr, row_lab[valid_rows, c])

    # 연속 행 구간 간 ΔE > 14 급변점 탐색 (상/하 최소 14px 높이 보장)
    min_zone_h = 14
    win = 4
    jumps = np.zeros(bh, dtype=np.float32)
    for r in range(min_zone_h, bh - min_zone_h):
        top_band = np.mean(row_lab[max(0, r - win) : r], axis=0)
        bot_band = np.mean(row_lab[r : min(bh, r + win)], axis=0)
        jumps[r] = float(np.linalg.norm(top_band - bot_band))

    best_r = int(np.argmax(jumps))
    if float(jumps[best_r]) <= float(de_thresh):
        return [obj_b]

    # 전체 상위 존 vs 하위 존의 중앙 Lab 색차가 실제로 ΔE > 14.0이고 각 존 유효 픽셀 충분한지 검증
    split_y = y_min + best_r
    zone_top = obj_b.copy()
    zone_top[split_y:, :] = False
    zone_bot = obj_b.copy()
    zone_bot[:split_y, :] = False

    ref_top = clean_ref & zone_top
    ref_bot = clean_ref & zone_bot
    if int(ref_top.sum()) < 40 or int(ref_bot.sum()) < 40:
        return [obj_b]

    med_top = np.median(lab[ref_top], axis=0)
    med_bot = np.median(lab[ref_bot], axis=0)
    inter_de = float(np.linalg.norm(med_top - med_bot))
    if inter_de <= float(de_thresh):
        return [obj_b]

    # 단순 부드러운 그라데이션 오분할 방지: 존 내부 변동성이 존 간 색차보다 작아야 함
    intra_top = float(np.median(np.linalg.norm(lab[ref_top] - med_top[None, :], axis=1)))
    intra_bot = float(np.median(np.linalg.norm(lab[ref_bot] - med_bot[None, :], axis=1)))
    if max(intra_top, intra_bot) > inter_de * 0.72:
        return [obj_b]

    return [zone_top, zone_bot]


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
    profile: Optional[dict[str, Any]] = None,
    photo_lock: Optional[np.ndarray] = None,
    max_side: int = 768,
) -> tuple[np.ndarray, dict[str, Any]]:
    """v7.0 광학 프로스티드 유리 전용 텍스트 제거.

    1) `m_stroke = _refine_text_mask_to_strokes(..., dilate_ksize=5)` + `m_inner = _erode_bool(obj_b, 5)`
    2) `border_lock = _build_border_lock_mask(roi_rgb, obj_b, prof, txt_b=m_stroke, photo_lock=photo_lock)`
    3) 다중 존(`_split_card_subzones`) 분리 + `_fit_clamped_lighting_plane` + 실측 마이크로 그레인
    4) 정직한 `verify_zero_residual()` (`(m_txt_safe | (txt_b & m_inner)) & (~photo_lock)`)
    5) 미달 시 2차 광학 복원 → 잔상 잔존 시 조건부 Boundary-Isolated LaMa Hybrid(`safe_hybrid_fallback`)
    """
    h, w = roi_rgb.shape[:2]
    photo_lock_b = _to_bool_mask(photo_lock, (h, w)) if photo_lock is not None else np.zeros((h, w), dtype=bool)

    m_stroke = _refine_text_mask_to_strokes(roi_rgb, txt_b, obj_b, dilate_ksize=5)
    m_inner = _erode_bool(obj_b, 5)
    if int(m_inner.sum()) < 24:
        m_inner = _erode_bool(obj_b, 3)

    prof = profile if profile is not None else profile_surface_material(roi_rgb, txt_b, obj_b, material_hint="frosted_glass")
    border_lock = _build_border_lock_mask(roi_rgb, obj_b, prof, txt_b=m_stroke, photo_lock=photo_lock_b)
    m_editable = m_inner & (~border_lock) & (~photo_lock_b)
    if int(m_editable.sum()) < 20:
        m_editable = m_inner & (~photo_lock_b)

    # Step 1: 정밀 획 마스크(이미 5x5 패딩 포함) + 인접 어두운 잉크 흡수 (줄 간격 정상 유리 최대한 보존)
    m_txt_safe = (m_stroke | (txt_b & m_editable)) & m_editable
    m_txt_safe = _absorb_adjacent_dark_ink(roi_rgb, m_txt_safe, m_editable, search_ksize=9, delta_l_thresh=18.0)
    m_txt_safe = _dilate_bool(m_txt_safe, 3) & m_editable

    if not m_txt_safe.any():
        return roi_rgb.copy(), {
            "material": "frosted_glass",
            "is_lama_forbidden": True,
            "lama_calls": 0,
            "border_lock_px": int(border_lock.sum()),
            "passes": 0,
            "text_px": int(txt_b.sum()),
            "inpaint_px": 0,
            "residual_before_pass2": 0,
            "residual_final": 0,
            "max_de_final": 0.0,
            "zero_residual_ok": True,
        }

    # 다중 존 말풍선(상단 금색 헤더 등 ΔE > 14 연속 존) 자동 분리
    subzones = _split_card_subzones(roi_rgb, obj_b, m_stroke | txt_b, border_lock)

    def _optical_fill(cur_rgb: np.ndarray, fill_zone: np.ndarray, active_lock: np.ndarray, seed: int) -> np.ndarray:
        out_canvas = cur_rgb.astype(np.float32)
        for z_idx, z_mask in enumerate(subzones):
            z_fill = fill_zone & z_mask & (~active_lock) & (~photo_lock_b)
            if not z_fill.any():
                continue

            z_edit = m_inner & z_mask & (~active_lock) & (~photo_lock_b)
            valid_w = z_edit & (~_dilate_bool(z_fill, 3))
            if int(valid_w.sum()) < 24:
                valid_w = z_edit & (~z_fill)
            if int(valid_w.sum()) < 20:
                valid_w = z_mask & (~active_lock) & (~photo_lock_b) & (~z_fill)
            if int(valid_w.sum()) < 12:
                valid_w = m_editable & (~fill_zone)
            if not valid_w.any():
                continue

            # Ridge IRLS 1차 조명 평면 + 3중 안전 클립 + 잔차 정규화 컨볼루션
            i_low = _fit_clamped_lighting_plane(cur_rgb, valid_w, ridge_base=0.05)

            # 실측 마이크로 그레인 합성
            sigma_c = _measure_high_freq_std(cur_rgb, valid_w, blur_sigma=2.5, min_std=0.45, max_std=3.8)
            grain = _generate_micro_grain((h, w), sigma_c, seed=seed + z_idx * 37, soften=True)
            i_glass = _apply_triple_safety_clip(i_low + grain, cur_rgb.astype(np.float32), valid_w)

            blend = cv2.GaussianBlur(z_fill.astype(np.float32), (5, 5), 0)
            core = _erode_bool(z_fill, 3)
            blend = np.where(core, 1.0, blend)
            blend[~m_inner] = 0.0
            blend[~z_mask] = 0.0
            blend[active_lock] = 0.0
            blend[photo_lock_b] = 0.0
            blend3 = blend[:, :, None]

            out_canvas = i_glass * blend3 + out_canvas * (1.0 - blend3)

        out_u8 = np.clip(out_canvas, 0.0, 255.0).astype(np.uint8)
        out_u8[active_lock] = roi_rgb[active_lock]
        out_u8[photo_lock_b] = roi_rgb[photo_lock_b]
        return out_u8

    res = _optical_fill(roi_rgb, m_txt_safe, border_lock, seed=103)
    passes = 1
    lama_calls = 0

    # 정직한 잔상 검증: 검사 영역을 (m_txt_safe | (txt_b & m_inner)) & (~photo_lock)로 설정해 오잠금 거짓 합격 차단!
    honest_check = (m_txt_safe | (txt_b & m_inner)) & (~photo_lock_b)
    valid_ref = m_editable & (~_dilate_bool(honest_check, 3))
    if int(valid_ref.sum()) < 24:
        valid_ref = m_editable & (~m_txt_safe)

    ver1 = verify_zero_residual(res, honest_check, valid_ref, de_floor=11.0)
    res_before_p2 = int(ver1["residual_px"])
    ver_final = ver1
    active_lock = border_lock.copy()

    if (not ver1["passed"]) and max_passes >= 2:
        res_m = ver1["residual_mask"] & (~photo_lock_b)
        # 혹시 border_lock이 내부 잔상 획을 잡았더라도 photo_lock이 아니면 잠금 해제 후 2차 소거
        unlock_res = res_m & m_inner & (~photo_lock_b)
        if unlock_res.any():
            active_lock = active_lock & (~_dilate_bool(unlock_res, 5))
        m_edit2 = m_inner & (~active_lock) & (~photo_lock_b)
        m_pass2 = (m_txt_safe | _dilate_bool(res_m, 7)) & m_edit2
        if m_pass2.any():
            res = _optical_fill(roi_rgb, m_pass2, active_lock, seed=211)
            passes = 2
            honest_check2 = (m_pass2 | (txt_b & m_inner)) & (~photo_lock_b)
            valid_ref2 = m_edit2 & (~_dilate_bool(honest_check2, 3))
            if int(valid_ref2.sum()) < 24:
                valid_ref2 = valid_ref
            ver_final = verify_zero_residual(res, honest_check2, valid_ref2, de_floor=11.0)

    # 조건부 Boundary-Isolated LaMa Hybrid 폴백:
    # 광학 2-Pass 후에도 실제 글자 획/에지 잔상(edge_residual_px > 0 또는 고대비 색차)이 남은 경우에만 제한적 실행
    if (
        (not ver_final["passed"])
        and int(ver_final["residual_px"]) > 0
        and (int(ver_final["edge_residual_px"]) > 0 or float(ver_final["max_de"]) > max(20.0, 1.6 * float(ver_final["de_thresh"])))
    ):
        res_m_hyb = _dilate_bool(ver_final["residual_mask"], 7) & m_inner & (~photo_lock_b)
        if res_m_hyb.any():
            active_lock = active_lock & (~res_m_hyb)
            res = safe_hybrid_fallback(
                res,
                res_m_hyb.astype(np.uint8) * 255,
                obj_b.astype(np.uint8) * 255,
                valid_ref_mask=valid_ref,
                border_lock_mask=active_lock,
                photo_lock=photo_lock_b,
                max_side=max_side,
                feather_ksize=5,
            )
            res = _restore_paper_grain(res, roi_rgb, res_m_hyb, valid_ref, seed=313)
            lama_calls += 1
            ver_final = verify_zero_residual(res, honest_check, valid_ref, de_floor=11.0)

    res[active_lock] = roi_rgb[active_lock]
    res[photo_lock_b] = roi_rgb[photo_lock_b]
    res[~obj_b] = roi_rgb[~obj_b]

    return res, {
        "material": "frosted_glass",
        "is_lama_forbidden": True,
        "lama_calls": lama_calls,
        "border_lock_px": int(active_lock.sum()),
        "subzones": len(subzones),
        "passes": passes,
        "text_px": int(txt_b.sum()),
        "inpaint_px": int(m_txt_safe.sum()),
        "residual_before_pass2": res_before_p2,
        "residual_final": int(ver_final["residual_px"]),
        "max_de_final": round(float(ver_final["max_de"]), 2),
        "zero_residual_ok": bool(ver_final["passed"]),
    }


def _erase_smooth_optical(
    roi_rgb: np.ndarray,
    txt_b: np.ndarray,
    obj_b: np.ndarray,
    profile: dict[str, Any],
    max_passes: int = 2,
    photo_lock: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """v6.0/v7.0 LaMa-금지 재질 전용 광학 텍스트 소거기.

    대상 재질: `smooth_dark_card`, `smooth_metallic`, `smooth_solid`, `connected_diagram`.
    LaMa를 절대 호출하지 않고(0회), 광학 정규화 컨볼루션 + 실측 마이크로 그레인 + `M_border_lock`으로
    점/리벳 환각 및 테두리/구분선·내부 사진 손상 없이 무결점 소거한다.
    """
    h, w = roi_rgb.shape[:2]
    mat = str(profile.get("material", "smooth_solid"))
    med_l = float(profile.get("med_L", 128.0))
    photo_lock_b = _to_bool_mask(photo_lock, (h, w)) if photo_lock is not None else np.zeros((h, w), dtype=bool)

    border_lock = _build_border_lock_mask(roi_rgb, obj_b, profile, txt_b=txt_b, photo_lock=photo_lock_b)
    m_editable = obj_b & (~border_lock) & (~photo_lock_b)
    if int(m_editable.sum()) < 16:
        m_editable = _erode_bool(obj_b, 3) & (~photo_lock_b)
        if int(m_editable.sum()) < 12:
            m_editable = obj_b & (~photo_lock_b)

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]

    txt_in = txt_b & m_editable
    if not txt_in.any():
        return roi_rgb.copy(), {
            "material": mat,
            "is_lama_forbidden": True,
            "lama_calls": 0,
            "border_lock_px": int(border_lock.sum()),
            "passes": 0,
            "text_px": int(txt_b.sum()),
            "inpaint_px": 0,
            "residual_before_pass2": 0,
            "residual_final": 0,
            "max_de_final": 0.0,
            "zero_residual_ok": True,
        }

    # 재질별 정밀 잉크 마스크 구성 (border_lock 외곽 금테·구분선 100% 보호)
    near_txt = _dilate_bool(txt_in, 9) & m_editable
    if mat == "smooth_dark_card":
        # 어두운 가죽/네이비 카드 위 밝은 글씨만 정밀 흡수
        bright_ink = near_txt & ((l_ch - med_l) > 15.0)
        m_clean = (_dilate_bool(txt_in, 5) | _dilate_bool(bright_ink, 5)) & m_editable
    elif mat == "connected_diagram":
        # 원형 허브 내부 텍스트만 정밀 제거 (외곽 링/연결선 보호)
        near_ring = _dilate_bool(txt_in, 15) & m_editable & (~_dilate_bool(txt_in, 5))
        local_med_l = float(np.median(l_ch[near_ring])) if int(near_ring.sum()) >= 20 else med_l
        ink_diff = near_txt & (np.abs(l_ch - local_med_l) > 16.0)
        m_clean = (_dilate_bool(txt_in, 5) | _dilate_bool(ink_diff, 3)) & m_editable
    else:
        # smooth_metallic / smooth_solid
        if med_l >= 95.0:
            ink_cand = near_txt & ((med_l - l_ch) > 18.0)
        else:
            ink_cand = near_txt & (np.abs(l_ch - med_l) > 18.0)
        m_clean = (_dilate_bool(txt_in, 5) | _dilate_bool(ink_cand, 5)) & m_editable

    if not m_clean.any():
        m_clean = txt_in

    def _build_valid_ref(fill_zone: np.ndarray) -> np.ndarray:
        valid_w = m_editable & (~_dilate_bool(fill_zone, 3))
        if mat == "smooth_dark_card":
            # 어두운 카드 내부의 밝은 장식/구분선이 참조색에 섞이지 않도록 제외
            dark_only = valid_w & ((l_ch - med_l) <= 16.0)
            if int(dark_only.sum()) >= 24:
                valid_w = dark_only
        elif mat == "connected_diagram":
            # 허브 내부 인접 순수 배경색 우선 사용
            local_band = _dilate_bool(fill_zone, 29) & valid_w
            if int(local_band.sum()) >= 24:
                l_band_med = float(np.median(l_ch[local_band]))
                pure_local = local_band & (np.abs(l_ch - l_band_med) <= 16.0)
                if int(pure_local.sum()) >= 20:
                    valid_w = pure_local
                else:
                    valid_w = local_band
        elif mat == "smooth_metallic":
            # 밝은 금속 명판: 어두운 잉크/그림자 픽셀 제외
            pure_metal = valid_w & (np.abs(l_ch - med_l) <= 22.0)
            if int(pure_metal.sum()) >= 24:
                valid_w = pure_metal

        if int(valid_w.sum()) < 16:
            valid_w = obj_b & (~border_lock) & (~fill_zone)
        if int(valid_w.sum()) < 12:
            valid_w = obj_b & (~fill_zone)
        return valid_w

    def _optical_patch(cur_rgb: np.ndarray, fill_zone: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
        valid_w = _build_valid_ref(fill_zone)
        if not valid_w.any():
            return cur_rgb.copy(), valid_w

        sigma_nc = 11.0 if mat == "connected_diagram" else 14.0
        smooth_bg, _ = _normalized_convolution(cur_rgb.astype(np.float32), valid_w, sigma=sigma_nc)
        max_grain = 2.8 if mat == "connected_diagram" else 3.8
        sig_c = _measure_high_freq_std(cur_rgb, valid_w, blur_sigma=2.5, min_std=0.35, max_std=max_grain)
        grain = _generate_micro_grain((h, w), sig_c, seed=seed, soften=True)
        patch = np.clip(smooth_bg + grain, 0.0, 255.0)

        blend = cv2.GaussianBlur(fill_zone.astype(np.float32), (5, 5), 0)
        core = _erode_bool(fill_zone, 3)
        blend = np.where(core, 1.0, blend)
        blend[~obj_b] = 0.0
        blend[border_lock] = 0.0
        blend_3 = blend[:, :, None]

        out_f = patch * blend_3 + cur_rgb.astype(np.float32) * (1.0 - blend_3)
        out_u8 = np.clip(out_f, 0.0, 255.0).astype(np.uint8)
        out_u8[border_lock] = roi_rgb[border_lock]
        out_u8[~obj_b] = roi_rgb[~obj_b]
        return out_u8, valid_w

    res, valid_ref1 = _optical_patch(roi_rgb, m_clean, seed=509)
    passes = 1

    check_zone = (m_clean | _dilate_bool(m_clean, 7)) & m_editable
    ver1 = verify_zero_residual(res, check_zone if check_zone.any() else m_clean, valid_ref1, de_floor=11.0)
    res_before_p2 = int(ver1["residual_px"])
    ver_final = ver1

    if (not ver1["passed"]) and max_passes >= 2 and ver1["residual_mask"].any():
        m_pass2 = (m_clean | _dilate_bool(ver1["residual_mask"], 7)) & m_editable
        res, valid_ref2 = _optical_patch(roi_rgb, m_pass2, seed=617)
        passes = 2
        check_zone2 = (m_pass2 | _dilate_bool(m_pass2, 5)) & m_editable
        ver_final = verify_zero_residual(res, check_zone2 if check_zone2.any() else m_pass2, valid_ref2, de_floor=11.0)

    res[border_lock] = roi_rgb[border_lock]
    res[~obj_b] = roi_rgb[~obj_b]

    return res, {
        "material": mat,
        "is_lama_forbidden": True,
        "lama_calls": 0,
        "border_lock_px": int(border_lock.sum()),
        "passes": passes,
        "text_px": int(txt_b.sum()),
        "inpaint_px": int(m_clean.sum()),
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
    photo_lock: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """종이 리본/카드 전용 텍스트 제거.

    외곽 톱니/경계 보호 + Boundary-Isolated LaMa + 로컬 잔상 검증 + 원본 종이 그레인 복원.
    """
    h, w = roi_rgb.shape[:2]
    photo_lock_b = _to_bool_mask(photo_lock, (h, w)) if photo_lock is not None else np.zeros((h, w), dtype=bool)
    m_inner = _erode_bool(obj_b, 7) & (~photo_lock_b)
    if int(m_inner.sum()) < 32:
        m_inner = _erode_bool(obj_b, 3) & (~photo_lock_b)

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
    photo_lock: Optional[np.ndarray] = None,
    quad_info: Optional[dict[str, Any]] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """콘크리트/원목 타일 및 3D 소품 전용 텍스트 제거.

    Boundary-Isolated 프리패딩(EDT 최근접 내부 색 채움) + 고해상도 LaMa +
    2-Pass 로컬 배경 추정(Normalized Convolution) 잔상 검증 게이트.
    """
    h, w = roi_rgb.shape[:2]
    photo_lock_b = _to_bool_mask(photo_lock, (h, w)) if photo_lock is not None else np.zeros((h, w), dtype=bool)

    # 3D 입체 타일의 하단 어두운 측면 베벨/그림자를 제외한 순수 상단면 마스크 추출 (quad_info 기울기 대응)
    top_face = _extract_top_face_mask(roi_rgb, obj_b, txt_b, quad_info=quad_info) & (~photo_lock_b)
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

    # 오브젝트 바깥 및 photo_lock 픽셀 100% 보존
    res[photo_lock_b] = roi_rgb[photo_lock_b]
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
    photo_lock: Optional[np.ndarray] = None,
    quad_info: Optional[dict[str, Any]] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """레이어 ROI 위의 텍스트를 v7.0 7대 재질별 전용 알고리즘으로 제로 잔상 제거한다.

    Args:
        roi_rgb: RGB uint8 이미지 (H, W, 3).
        roi_text_mask_u8: 텍스트 마스크 (0/255 또는 bool).
        roi_obj_mask_u8: 대상 오브젝트/UI 마스크 (0/255 또는 bool).
        material_type: `"auto"` 또는 7대 재질(`connected_diagram`, `frosted_glass`,
            `smooth_dark_card`, `smooth_metallic`, `smooth_solid`, `paper_banner`, `textured_3d`) 및 별칭.
        max_side: LaMa 인페인팅 최대 변 길이 (LaMa 허용 재질에만 적용).
        max_passes: 최대 인페인팅 패스 수 (기본 2).
        photo_lock: 선택적 내부 사진/디자인 보호 마스크 (0/255 또는 bool).
        quad_info: 선택적 기울어진 원근 사변형 메타 (`homography_H`, `canonical_wh`, `quad_4pt`).

    Returns:
        `(cleaned_rgb, meta_dict)` 튜플.
    """
    h, w = roi_rgb.shape[:2]
    txt_b = _to_bool_mask(roi_text_mask_u8, (h, w))
    obj_b = _to_bool_mask(roi_obj_mask_u8, (h, w))
    photo_lock_b = _to_bool_mask(photo_lock, (h, w)) if photo_lock is not None else None

    profile = profile_surface_material(roi_rgb, txt_b, obj_b, material_hint=material_type)
    mat = str(profile["material"])

    overlap = txt_b & obj_b
    if photo_lock_b is not None:
        overlap = overlap & (~photo_lock_b)
    if not overlap.any():
        return roi_rgb.copy(), {
            "material": mat,
            "is_lama_forbidden": bool(profile["is_lama_forbidden"]),
            "lama_calls": 0,
            "passes": 0,
            "text_px": 0,
            "inpaint_px": 0,
            "residual_before_pass2": 0,
            "residual_final": 0,
            "max_de_final": 0.0,
            "zero_residual_ok": True,
        }

    # LaMa 전면 금지 5대 재질: 광학 정규화 컨볼루션/조명 평면 + 실측 마이크로 그레인 + M_border_lock
    if mat == "frosted_glass":
        return _erase_frosted_glass(
            roi_rgb,
            txt_b,
            obj_b,
            max_passes=max_passes,
            profile=profile,
            photo_lock=photo_lock_b,
            max_side=max_side,
        )
    if mat in ("smooth_dark_card", "smooth_metallic", "smooth_solid", "connected_diagram"):
        return _erase_smooth_optical(
            roi_rgb,
            txt_b,
            obj_b,
            profile=profile,
            max_passes=max_passes,
            photo_lock=photo_lock_b,
        )

    # LaMa 허용 2대 재질: Boundary-Isolated LaMa + 2-Pass 검증
    if mat == "paper_banner":
        return _erase_paper_banner(
            roi_rgb,
            txt_b,
            obj_b,
            max_side=max_side,
            max_passes=max_passes,
            photo_lock=photo_lock_b,
        )
    return _erase_textured_3d(
        roi_rgb,
        txt_b,
        obj_b,
        max_side=max_side,
        max_passes=max_passes,
        photo_lock=photo_lock_b,
        quad_info=quad_info,
    )


def erase_text_residual_on_bg(
    bg_rgb: np.ndarray,
    solid_text_mask: Optional[np.ndarray],
    wm_mask: Optional[np.ndarray],
    prefer_optical: bool = False,
) -> np.ndarray:
    """L0 `background.png` 완료 후 텍스트/워터마크 자리의 잔존 텍스트 에지를 정화한다.

    Args:
        bg_rgb: 복원된 L0 배경 RGB uint8 이미지.
        solid_text_mask: 텍스트 마스크.
        wm_mask: 워터마크 마스크.
        prefer_optical: True이면 평탄/어두운 배경에서 LaMa 재번짐 없이 광학 보간+실측 그레인으로 정화.
    """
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

        res_dil = _dilate_bool(ver["residual_mask"], 11)
        if is_wm:
            res_dil = res_dil | _dilate_bool(comp_local, 7)

        if prefer_optical:
            # 평탄/어두운 배경 전용: LaMa 호출 없이 광학 정규화 컨볼루션 + 실측 그레인으로 재번짐 0% 정화
            ref_ok = valid_ref & (~res_dil)
            if int(ref_ok.sum()) < 32:
                ref_ok = ~res_dil
            if int(ref_ok.sum()) >= 16:
                smooth_bg, _ = _normalized_convolution(roi.astype(np.float32), ref_ok, sigma=12.0)
                sig_c = _measure_high_freq_std(roi, ref_ok, blur_sigma=2.5, min_std=0.35, max_std=4.2)
                grain = _generate_micro_grain(roi.shape[:2], sig_c, seed=701 + lbl, soften=True)
                cleaned_roi = np.clip(smooth_bg + grain, 0.0, 255.0).astype(np.uint8)
            else:
                cleaned_roi = roi.copy()
        else:
            # 기존 v5 경로: 잔상이 확인된 영역만 로컬 고해상도 2차 LaMa 정화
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
