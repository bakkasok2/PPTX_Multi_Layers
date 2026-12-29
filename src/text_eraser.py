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


def _multiscale_normalized_convolution(
    img_f32: np.ndarray,
    valid_mask_bool: np.ndarray,
    sigmas: tuple[float, ...] = (6.0, 12.0, 24.0, 48.0),
    gamma_denom: float = 0.25,
    fallback_val: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """EDT 수직 외삽 없이 4단계 멀티스케일 정규화 컨볼루션(NC)을 계층 가중 결합한다.

    각 스케일 k에서 `gamma_k = clip(D_k / gamma_denom, 0, 1)`로 잔여 가중치를 계층 분배하여
    세로 바코드 줄무늬(EDT artifact) 0% 및 넓은 구멍 중심부의 매끄러운 연속 표면을 보장한다.
    """
    h, w = img_f32.shape[:2]
    is_3d = img_f32.ndim == 3
    if not valid_mask_bool.any():
        if fallback_val is not None:
            return fallback_val.astype(np.float32, copy=True), np.zeros((h, w), dtype=np.float32)
        return img_f32.copy(), np.zeros((h, w), dtype=np.float32)

    w_f = valid_mask_bool.astype(np.float32)
    w_mul = w_f[:, :, None] if is_3d else w_f
    weighted_img = img_f32 * w_mul

    acc = np.zeros_like(img_f32, dtype=np.float32)
    rem = np.ones((h, w), dtype=np.float32)
    den_max = np.zeros((h, w), dtype=np.float32)
    denom_safe = max(float(gamma_denom), 1e-4)

    for sigma_k in sigmas:
        s = float(sigma_k)
        num_k = cv2.GaussianBlur(weighted_img, (0, 0), sigmaX=s, sigmaY=s)
        if is_3d and num_k.ndim == 2:
            num_k = num_k[:, :, None]
        den_k = cv2.GaussianBlur(w_f, (0, 0), sigmaX=s, sigmaY=s)
        den_k_d = den_k[:, :, None] if is_3d else den_k
        est_k = num_k / np.maximum(den_k_d, 1e-4)

        gamma_k = np.clip(den_k / denom_safe, 0.0, 1.0)
        contrib = rem * gamma_k
        contrib_d = contrib[:, :, None] if is_3d else contrib
        acc += contrib_d * est_k
        rem *= (1.0 - gamma_k)
        den_max = np.maximum(den_max, den_k)

    if float(rem.max()) > 1e-4:
        rem_d = rem[:, :, None] if is_3d else rem
        if fallback_val is not None:
            fb = fallback_val.astype(np.float32)
        else:
            if is_3d:
                med = np.median(img_f32[valid_mask_bool], axis=0).astype(np.float32)
                fb = np.broadcast_to(med[None, None, :], img_f32.shape)
            else:
                med_s = float(np.median(img_f32[valid_mask_bool]))
                fb = np.full((h, w), med_s, dtype=np.float32)
        acc += rem_d * fb

    return acc, den_max


def _normalized_convolution(
    img_f32: np.ndarray,
    valid_mask_bool: np.ndarray,
    sigma: float = 14.0,
) -> tuple[np.ndarray, np.ndarray]:
    """정상 픽셀 `valid_mask_bool`만으로 멀티스케일 정규화 가우시안 컨볼루션을 수행한다.

    EDT 최근접 외삽을 완전히 배제하고 4단계 멀티스케일 NC + 유효 중앙값 폴백으로
    바코드 줄무늬 없는 연속 표면을 보장한다.
    """
    s0 = max(4.0, float(sigma) * 0.5)
    sigmas = (s0, float(sigma), max(24.0, float(sigma) * 2.0), max(48.0, float(sigma) * 3.6))
    out, den = _multiscale_normalized_convolution(
        img_f32,
        valid_mask_bool,
        sigmas=sigmas,
        gamma_denom=0.25,
        fallback_val=None,
    )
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
    residual_sigmas: tuple[float, ...] = (6.0, 12.0, 24.0, 48.0),
    gamma_denom: float = 0.25,
) -> np.ndarray:
    """정규화 좌표 Ridge IRLS(Huber 2회) 1차 조명 평면 + 멀티스케일 NC + 3중 안전 클립.

    EDT 수직 외삽을 완전히 배제하고 `residual_sigmas` 계층 가중 정규화 컨볼루션
    (`gamma_k = clip(D_k / gamma_denom, 0, 1)`)으로 세로 바코드 줄무늬 0% 및
    파란색/외부색 오염 0%를 보장한다.
    """
    h, w = roi_rgb.shape[:2]
    img_f = roi_rgb.astype(np.float32)
    valid_b = _to_bool_mask(valid_w, (h, w))
    n_valid = int(valid_b.sum())
    if n_valid < 12:
        nc_out, _ = _multiscale_normalized_convolution(
            img_f,
            valid_b,
            sigmas=residual_sigmas,
            gamma_denom=gamma_denom,
            fallback_val=None,
        )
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

    # 잔차 R = I - P_clamped 에 대해 멀티스케일 정규화 컨볼루션 계층 가중 결합
    # 지지 신뢰도 부족 영역(rem > 0)은 잔차 0(즉 1차 조명 평면 P_clamped)으로 자연스럽게 수렴
    r_valid = img_f - p_clamped
    r_zero = np.zeros_like(r_valid, dtype=np.float32)
    r_blend, _ = _multiscale_normalized_convolution(
        r_valid,
        valid_b,
        sigmas=residual_sigmas,
        gamma_denom=gamma_denom,
        fallback_val=r_zero,
    )
    recon = p_clamped + r_blend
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

    # EDT 베벨 오염 봉쇄: valid_ref가 외곽 13px 베벨 띠에만 편중(valid_core_ratio < 0.08)되면
    # LaMa/EDT를 중단하고 광학 멀티스케일 NC(_optical_matte_inpaint)로 안전 폴백
    inner_core_13 = _erode_bool(obj_b, 27)
    valid_core_ratio = float((valid_ref & inner_core_13).sum()) / float(max(1, int(valid_ref.sum())))
    if valid_core_ratio < 0.08:
        ref_opt = valid_ref & _erode_bool(obj_b, 7)
        if int(ref_opt.sum()) < 24:
            ref_opt = valid_ref
        out_opt = _optical_matte_inpaint(
            roi_rgb,
            inpaint_safe,
            obj_b & (~lock_b),
            ref_opt,
            lock_b,
            seed=409,
        )
        out_opt[lock_b] = roi_rgb[lock_b]
        out_opt[~obj_b] = roi_rgb[~obj_b]
        return out_opt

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
                        # Interior-Core & Frame-Lock 보강: 외곽 프레임 띠의 이질 색상(갈색 마분지 프레임/베벨) 100% 배제
                        core_zone = top_face & (u_norm >= 0.15) & (u_norm <= 0.85) & (v_norm >= 0.15) & (v_norm <= 0.82)
                        core_ref = core_zone & (~_dilate_bool(txt_b, 5))
                        if int(core_ref.sum()) < 24:
                            core_ref = core_zone & (~txt_b)
                        if int(core_ref.sum()) < 24:
                            core_ref = core_zone
                        if int(core_ref.sum()) >= 20:
                            med_core = np.median(lab[core_ref], axis=0)
                            de_core = np.linalg.norm(lab - med_core[None, None, :], axis=2)
                            frame_band = obj_b & ((u_norm <= 0.10) | (u_norm >= 0.90) | (v_norm <= 0.10) | (v_norm >= 0.86))
                            frame_seed = frame_band & (~txt_b) & (de_core > 14.0)
                            frame_excl = frame_seed.copy()
                            if int(frame_seed.sum()) >= 12:
                                frame_lab = np.median(lab[frame_seed], axis=0)
                                de_frame = np.linalg.norm(lab - frame_lab[None, None, :], axis=2)
                                frame_excl = frame_excl | (frame_band & (de_core > 14.0) & (de_frame <= 18.0))
                            cand_top = top_face & (~frame_excl)
                            if int(cand_top.sum()) >= 120:
                                top_face = cand_top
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
        top_face = obj_b.copy()

    # Interior-Core & Frame-Lock 보강 (quad_info 미제공 경로)
    core_zone = top_face & _erode_bool(obj_b, 19)
    core_ref = core_zone & (~_dilate_bool(txt_b, 5))
    if int(core_ref.sum()) < 24:
        core_ref = core_zone & (~txt_b)
    if int(core_ref.sum()) < 24:
        core_ref = core_zone
    if int(core_ref.sum()) >= 20:
        med_core = np.median(lab[core_ref], axis=0)
        de_core = np.linalg.norm(lab - med_core[None, None, :], axis=2)
        frame_band = obj_b & (~_erode_bool(obj_b, 25))
        frame_seed = frame_band & (~txt_b) & (de_core > 14.0)
        frame_excl = frame_seed.copy()
        if int(frame_seed.sum()) >= 12:
            frame_lab = np.median(lab[frame_seed], axis=0)
            de_frame = np.linalg.norm(lab - frame_lab[None, None, :], axis=2)
            frame_excl = frame_excl | (frame_band & (de_core > 14.0) & (de_frame <= 18.0))
        cand_top = top_face & (~frame_excl)
        if int(cand_top.sum()) >= 120:
            top_face = cand_top
    return top_face


def _refine_text_mask_to_strokes(
    roi_rgb: np.ndarray,
    txt_b: np.ndarray,
    obj_b: np.ndarray,
    dilate_ksize: int = 9,
) -> np.ndarray:
    """OCR 박스형 텍스트 마스크를 실제 글자 잉크 획 + 안전 패딩 마스크로 정밀화한다.

    줄 간격과 글자 사이의 원본 콘크리트/원목/종이 질감을 보존해 복원 품질을 극대화하고
    타일 외곽의 어두운 베벨 색·유채색 그래픽 선이 내부로 끌려오는 현상을 원천 차단한다.
    """
    txt_in = txt_b & obj_b
    if int(txt_in.sum()) < 40:
        return txt_in

    # 텍스트 박스 면적이 극소(80px 미만)면 그대로 사용해도 안전 (대형 객체 위 소형 간판은 정밀 획 추출 유지)
    if int(txt_in.sum()) < 80:
        return _dilate_bool(txt_in, max(3, dilate_ksize)) & obj_b

    # Stroke-First 탐색 팽창 축소(13x13 -> 5x5 & inner_safe): 외곽 어두운 베벨·나무 밑동·도로 홈 오흡수 0%
    inner_safe = _erode_bool(obj_b, 5)
    txt_search = txt_in | (_dilate_bool(txt_in, 5) & inner_safe)
    ext_only = txt_search & (~txt_in)

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]

    # 글자/텍스트 높이 비례 적응 커널 clamp(odd(0.55 * median_cc_h), 9, 17)로 자간·행간 청정 앵커 보존
    num_t, _, stats_t, _ = cv2.connectedComponentsWithStats(txt_in.astype(np.uint8), connectivity=8)
    cc_heights = [
        int(stats_t[i, cv2.CC_STAT_HEIGHT])
        for i in range(1, num_t)
        if int(stats_t[i, cv2.CC_STAT_AREA]) >= 6
    ]
    if not cc_heights and num_t > 1:
        cc_heights = [int(stats_t[i, cv2.CC_STAT_HEIGHT]) for i in range(1, num_t)]
    median_cc_h = float(np.median(cc_heights)) if cc_heights else 20.0
    k_val = int(round(0.55 * median_cc_h))
    if k_val % 2 == 0:
        k_val += 1
    k_val = max(9, min(17, k_val))
    k_morph = _ellipse_kernel(k_val)

    l_close = cv2.morphologyEx(l_ch, cv2.MORPH_CLOSE, k_morph)
    l_open = cv2.morphologyEx(l_ch, cv2.MORPH_OPEN, k_morph)

    dark_diff = l_close - l_ch
    bright_diff = l_ch - l_open

    # 비텍스트 표면의 자체 질감(원목 결 등) 대비에 맞춰 획 임계값을 적응 보정하되,
    # 외곽 5px 베벨/그림자를 제외한 내부 참조 + 상한(20.0/24.0)으로 원목/콘크리트 위 글자 획 누락 원천 차단!
    bg_ref_inner = _erode_bool(obj_b, 5) & (~_dilate_bool(txt_in, 5))
    bg_ref = bg_ref_inner if int(bg_ref_inner.sum()) >= 40 else (obj_b & (~_dilate_bool(txt_in, 5)))
    if int(bg_ref.sum()) >= 40:
        p95_bg_dark = float(np.percentile(dark_diff[bg_ref], 95.0))
        p95_bg_bright = float(np.percentile(bright_diff[bg_ref], 95.0))
        dark_thresh = min(20.0, max(10.5, p95_bg_dark + 5.0))
        bright_thresh = min(24.0, max(14.0, p95_bg_bright + 5.0))
    else:
        dark_thresh = 10.5
        bright_thresh = 14.0

    # 어두운 글씨 vs 밝은 글씨 중 우세한 쪽을 선택 (일반적으로 어두운 글씨가 주류)
    dark_strokes = txt_search & (dark_diff > dark_thresh)
    bright_strokes = txt_search & (bright_diff > bright_thresh)

    # [v7.1] 배경 명도 대조 기반 획 극성 불변식 (흰 종이 위 밀집 검정 글씨에서 흰 종이를 bright_strokes로 역선택하는 버그 원천 차단!)
    bg_l_pol = float(np.median(l_ch[bg_ref])) if int(bg_ref.sum()) >= 20 else float(np.median(l_ch[obj_b]))
    dark_true = dark_strokes & ((bg_l_pol - l_ch) > 10.0)
    bright_true = bright_strokes & ((l_ch - bg_l_pol) > 10.0)
    if int(dark_true.sum()) >= int(bright_true.sum()) * 0.7:
        strokes = dark_true if int(dark_true.sum()) >= 8 else dark_strokes
        active_diff = dark_diff
        active_thresh = dark_thresh
        is_dark_polarity = True
    else:
        strokes = bright_true if int(bright_true.sum()) >= 8 else bright_strokes
        active_diff = bright_diff
        active_thresh = bright_thresh
        is_dark_polarity = False

    # [v7.0/v7.1] 타이포그래피 잉크 밀도 불변식 (다중 줄 병합 solid_text_mask 오브리징 원천 차단):
    in_txt_ratio = int((strokes & txt_in).sum()) / float(max(1, int(txt_in.sum())))
    if in_txt_ratio > 0.52 and int(txt_in.sum()) >= 400:
        k_fine = _ellipse_kernel(9)
        if is_dark_polarity:
            fine_diff = cv2.morphologyEx(l_ch, cv2.MORPH_CLOSE, k_fine) - l_ch
            pol_ok = (bg_l_pol - l_ch) > 8.0
        else:
            fine_diff = l_ch - cv2.morphologyEx(l_ch, cv2.MORPH_OPEN, k_fine)
            pol_ok = (l_ch - bg_l_pol) > 8.0
        p52_fine = float(np.percentile(fine_diff[txt_in], 52.0))
        fine_thr = max(active_thresh, p52_fine)
        fine_strokes = txt_search & (fine_diff > fine_thr) & pol_ok
        if int((fine_strokes & txt_in).sum()) >= max(24, int(0.08 * int(txt_in.sum()))):
            strokes = fine_strokes

    # 확장 영역(ext_only)에서 외곽 어두운 띠(ΔE > 35) 및 유채색 그래픽 선(Δab > 16) 제외
    if ext_only.any() and strokes.any():
        local_ring = _dilate_bool(txt_in, 15) & obj_b & (~_dilate_bool(txt_in, 5))
        host_ref = local_ring if int(local_ring.sum()) >= 30 else bg_ref
        if int(host_ref.sum()) >= 20:
            host_lab = np.median(lab[host_ref], axis=0)
            de_host = np.linalg.norm(lab - host_lab[None, None, :], axis=2)
            dab_host = np.hypot(lab[:, :, 1] - host_lab[1], lab[:, :, 2] - host_lab[2])

            ys_o, xs_o = np.where(obj_b)
            min_dim_o = min(int(ys_o.max() - ys_o.min() + 1), int(xs_o.max() - xs_o.min() + 1)) if len(ys_o) > 0 else 0
            rim_k = max(9, min(21, int(round(min_dim_o * 0.22)) | 1))
            outer_rim = obj_b & (~_erode_bool(obj_b, rim_k))

            outer_dark_band = ext_only & outer_rim & (de_host > 35.0)
            ink_in_txt = strokes & txt_in
            if int(ink_in_txt.sum()) >= 8:
                ink_ab = np.median(lab[ink_in_txt][:, 1:3], axis=0)
                dab_ink_vs_host = float(np.hypot(ink_ab[0] - host_lab[1], ink_ab[1] - host_lab[2]))
                if dab_ink_vs_host > 12.0:
                    dab_from_ink = np.hypot(lab[:, :, 1] - ink_ab[0], lab[:, :, 2] - ink_ab[1])
                    chromatic_line = ext_only & (dab_host > 16.0) & (dab_from_ink > 14.0)
                else:
                    chromatic_line = ext_only & (dab_host > 16.0)
            else:
                chromatic_line = ext_only & (dab_host > 16.0)

            strokes = strokes & (~(outer_dark_band | chromatic_line))

    # 확장 영역에서 검출된 strokes 연결 성분 중 원본 txt_in과 직접 겹치거나 거리 <= 2px인 성분만 유지
    if strokes.any() and (strokes & ext_only).any():
        dist_to_txt = ndimage.distance_transform_edt(~txt_in)
        num_s, labels_s = cv2.connectedComponents(strokes.astype(np.uint8), connectivity=8)
        kept_strokes = np.zeros_like(strokes, dtype=bool)
        for lbl in range(1, num_s):
            comp = labels_s == lbl
            if (comp & txt_in).any():
                kept_strokes |= comp
            elif float(dist_to_txt[comp].min()) <= 2.0 and int(comp.sum()) <= 64:
                kept_strokes |= comp
        strokes = kept_strokes

    # 획 추출 비율이 비정상적으로 적으면(예: 저대비 텍스트) 원본 박스 마스크로 안전 폴백
    stroke_ratio = int(strokes.sum()) / float(max(1, int(txt_in.sum())))
    if stroke_ratio < 0.035:
        return txt_in

    # 획 주변 안티앨리어싱/그림자까지 100% 감싸도록 패딩 (내부 안전 영역 내 돌출 글자 포함)
    refined = _dilate_bool(strokes, dilate_ksize) & (txt_search | _dilate_bool(txt_in, 5)) & obj_b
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
    de_floor: float = 12.0,
    min_blob_px: int = 8,
    orig_rgb: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Dual Quality Gate 1: 멀티스케일 NC 기대 배경 `B_hat` 기반 제로 잔상 검증.

    `valid_ref_bool`에서 4단계 멀티스케일 NC로 추정한 기대 배경 `B_hat` 대비 `inpaint_zone_bool` 내부에:
    - 색차 `de_map > max(de_floor, 2.8 * loc_std)` (기본 `de_floor=12.0`)
    - `orig_rgb` 제공 시 원본 잉크 잔존율 `||I_out - B_hat|| / (||I_orig - B_hat|| + 1.0) > 0.28`
    - 8-연결 성분 면적 `>= min_blob_px` (기본 `8px`)
    조건을 모두 만족하는 실제 잔상만 정량 검출해 유리바/투과 배경 오탐 0%를 달성한다.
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
    bg_est, _ = _multiscale_normalized_convolution(
        img_f,
        valid_ref_bool,
        sigmas=(4.0, 8.0, 16.0, 32.0),
        gamma_denom=0.18,
        fallback_val=None,
    )
    bg_est = np.clip(bg_est, 0.0, 255.0)

    lab_cur = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_est = cv2.cvtColor(bg_est.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    de_map = np.linalg.norm(lab_cur - lab_est, axis=2)

    ref_de = de_map[valid_ref_bool]
    ref_med = float(np.median(ref_de))
    loc_std = float(1.4826 * np.median(np.abs(ref_de - ref_med)))
    de_thresh = max(float(de_floor), 2.8 * loc_std)

    # 1) 기대 배경 대비 색차 잔상
    color_res = inpaint_zone_bool & (de_map > de_thresh)

    # 2) 원본 잉크 잔존율 필터 (orig_rgb 제공 시 투과 배경/조명 변화로 인한 유리바 오탐 0% 차단)
    if orig_rgb is not None and orig_rgb.shape == img_rgb.shape:
        lab_orig = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        orig_de = np.linalg.norm(lab_orig - lab_est, axis=2)
        ink_retention = de_map / (orig_de + 1.0)
        # [v7.0] 원본 자체가 기대 배경과 뚜렷한 잉크 대비(orig_de >= max(14.0, de_thresh))를 가진 픽셀만 잔상으로 인정
        # -> 투과 유리 배경(s11/s12/s14)의 정상적인 보케·기둥 변화를 잔상으로 오인해 Pass 2가 사각 블록으로 팽창하는 현상 0% 차단!
        color_res = color_res & (orig_de >= max(14.0, de_thresh)) & (ink_retention > 0.28)
        raw_res = color_res
        edge_res = np.zeros((h, w), dtype=bool)
    else:
        # 레거시 호출(orig_rgb 미제공): 색차 + 고주파 Sobel 에지 잔상 병행 검사
        sobel = _compute_sobel_magnitude(img_rgb)
        ref_sobel = sobel[valid_ref_bool]
        s_p90 = float(np.percentile(ref_sobel, 90))
        s_mad = float(1.4826 * np.median(np.abs(ref_sobel - float(np.median(ref_sobel)))))
        edge_thresh = max(36.0, s_p90 + 2.5 * s_mad)
        edge_res = inpaint_zone_bool & (sobel > edge_thresh) & (de_map > max(7.0, 1.5 * loc_std))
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


def verify_surface_fidelity(
    out_rgb: np.ndarray,
    orig_rgb: np.ndarray,
    mask_b: np.ndarray,
    ref_b: np.ndarray,
) -> dict[str, Any]:
    """Dual Quality Gate 2: 표면 충실도 검증 (바코드 줄무늬·텍스처 보존·Lab 드리프트).

    통과 기준 (3개 모두 충족):
    1. 바코드 줄무늬 지수: `|log2(R_bar(M) / R_bar(V))| <= 0.65`
       (여기서 `R_bar(S) = (mean(|Gx[S]|) + 0.25) / (mean(|Gy[S]|) + 0.25)`)
    2. 고주파 텍스처 보존비: `0.45 <= sigma_hf(M) / sigma_hf(V) <= 1.85`
    3. Lab 드리프트: `|med(dL)| <= 6.0` AND `||med(dab)|| <= 4.5`
    """
    h, w = out_rgb.shape[:2]
    m_b = _to_bool_mask(mask_b, (h, w))
    v_b = _to_bool_mask(ref_b, (h, w))
    if int(m_b.sum()) < 16 or int(v_b.sum()) < 24:
        return {
            "passed": True,
            "barcode_index": 0.0,
            "barcode_ok": True,
            "hf_ratio": 1.0,
            "hf_ok": True,
            "dL_med": 0.0,
            "dab_norm": 0.0,
            "lab_ok": True,
        }

    m_eval = _erode_bool(m_b, 3)
    if int(m_eval.sum()) < 16:
        m_eval = m_b
    v_eval = _erode_bool(v_b, 3)
    if int(v_eval.sum()) < 24:
        v_eval = v_b

    # 1) 바코드 줄무늬 지수: |log2(R_bar(M) / R_bar(V))| <= 0.65
    gray_out = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray_orig = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx_out = np.abs(cv2.Sobel(gray_out, cv2.CV_32F, 1, 0, ksize=3))
    gy_out = np.abs(cv2.Sobel(gray_out, cv2.CV_32F, 0, 1, ksize=3))
    gx_orig = np.abs(cv2.Sobel(gray_orig, cv2.CV_32F, 1, 0, ksize=3))
    gy_orig = np.abs(cv2.Sobel(gray_orig, cv2.CV_32F, 0, 1, ksize=3))

    r_bar_m = (float(np.mean(gx_out[m_eval])) + 0.25) / (float(np.mean(gy_out[m_eval])) + 0.25)
    r_bar_v = (float(np.mean(gx_orig[v_eval])) + 0.25) / (float(np.mean(gy_orig[v_eval])) + 0.25)
    barcode_idx = float(abs(np.log2(max(r_bar_m, 1e-4) / max(r_bar_v, 1e-4))))
    barcode_ok = barcode_idx <= 0.65

    # 2) 고주파 텍스처 보존비: 0.45 <= sigma_hf(M) / sigma_hf(V) <= 1.85
    sig_m = float(np.mean(_measure_high_freq_std(out_rgb, m_eval, blur_sigma=2.5, min_std=0.05, max_std=40.0)))
    sig_v = float(np.mean(_measure_high_freq_std(orig_rgb, v_eval, blur_sigma=2.5, min_std=0.05, max_std=40.0)))
    hf_ratio = sig_m / max(sig_v, 0.25)
    hf_ok = (0.45 <= hf_ratio <= 1.85) or (sig_v < 0.35 and sig_m < 0.85)

    # 3) Lab 드리프트: |med(dL)| <= 6.0 & ||med(dab)|| <= 4.5
    b_hat, _ = _multiscale_normalized_convolution(
        orig_rgb.astype(np.float32),
        v_b,
        sigmas=(6.0, 12.0, 24.0, 48.0),
        gamma_denom=0.25,
        fallback_val=None,
    )
    lab_out = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_bhat = cv2.cvtColor(np.clip(b_hat, 0.0, 255.0).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    dl_med = float(np.median(lab_out[m_eval, 0] - lab_bhat[m_eval, 0]))
    da_med = float(np.median(lab_out[m_eval, 1] - lab_bhat[m_eval, 1]))
    db_med = float(np.median(lab_out[m_eval, 2] - lab_bhat[m_eval, 2]))
    dab_norm = float(np.hypot(da_med, db_med))
    lab_ok = (abs(dl_med) <= 6.0) and (dab_norm <= 4.5)

    return {
        "passed": bool(barcode_ok and hf_ok and lab_ok),
        "barcode_index": round(barcode_idx, 4),
        "barcode_ok": bool(barcode_ok),
        "hf_ratio": round(hf_ratio, 4),
        "hf_ok": bool(hf_ok),
        "dL_med": round(dl_med, 3),
        "dab_norm": round(dab_norm, 3),
        "lab_ok": bool(lab_ok),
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
    if photo_lock_b is not None and photo_lock_b.any():
        txt_mask = txt_mask & (~photo_lock_b)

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

    # [v7.1] 외곽 6~12px 띠(erode 13 & ~erode 25) 내부에 실제 연속 직선 에지(p90 >= 28)가 감지된 불투명 프레임만 판별
    # (순수 1~2px 유리 하이라이트 림의 dist=3~4px Sobel 번짐으로 S11/S12가 has_opaque_frame=True로 오판되는 현상 0% 차단!)
    has_opaque_frame = False
    if mat == "frosted_glass" and min_dim >= 32:
        inner_frame_band = _erode_bool(obj_b, 13) & (~_erode_bool(obj_b, 25))
        if txt_mask.any():
            inner_frame_band_clean = inner_frame_band & (~_dilate_bool(txt_mask, 5))
        else:
            inner_frame_band_clean = inner_frame_band
        if int(inner_frame_band_clean.sum()) >= 40:
            sobel_f = _compute_sobel_magnitude(roi_rgb)
            if float(np.percentile(sobel_f[inner_frame_band_clean], 90.0)) >= 28.0:
                edge_u8 = (inner_frame_band_clean & (sobel_f > 32.0)).astype(np.uint8) * 255
                h_len_f = max(20, int(round(bw * 0.30)))
                v_len_f = max(20, int(round(bh * 0.30)))
                has_h_edge = False
                has_v_edge = False
                if h_len_f < bw:
                    eh = cv2.dilate(edge_u8, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
                    h_op = cv2.morphologyEx(eh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len_f, 1)))
                    has_h_edge = int((h_op > 127).sum()) >= h_len_f
                if v_len_f < bh:
                    ev = cv2.dilate(edge_u8, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)))
                    v_op = cv2.morphologyEx(ev, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len_f)))
                    has_v_edge = int((v_op > 127).sum()) >= v_len_f
                has_opaque_frame = bool(has_h_edge or has_v_edge)

    # 어두운 글자 잉크 핵심 획은 frosted_glass(불투명 프레임 제외)의 outer_shell / glass_rim 잠금에서 제외
    dark_ink_core = txt_mask & ((med_l - l_ch) > 16.0) if txt_mask.any() else np.zeros((h, w), dtype=bool)
    dark_ink_excl = (_dilate_bool(dark_ink_core, 3) & txt_mask) | dark_ink_core if dark_ink_core.any() else dark_ink_core
    allow_dark_unlock = (mat == "frosted_glass") and (not has_opaque_frame)

    # 1) 최외곽 안전 경계 잠금 (frosted_glass는 9->5 축소 + 불투명 프레임이 아닐 때만 dark_ink_excl 제외)
    if mat == "frosted_glass":
        outer_k = 5 if min_dim >= 24 else 3
        outer_shell = obj_b & (~_erode_bool(obj_b, outer_k))
        lock |= (outer_shell & (~dark_ink_excl)) if allow_dark_unlock else outer_shell
    elif mat in ("smooth_dark_card", "smooth_metallic", "smooth_solid", "connected_diagram"):
        # 최외곽 2px은 항상 보호
        lock |= obj_b & (~_erode_bool(obj_b, 5))

    # 2) 외곽 6~16px 띠 내 고대비 금테 / 유리테두리 / 모서리 장식 보호 (텍스트 영역은 절대 잠그지 않음!)
    rim_half = int(np.clip(round(min_dim * 0.08), 5, 14))
    rim_k = rim_half * 2 + 1
    rim_band = obj_b & (~_erode_bool(obj_b, rim_k))
    if txt_mask.any() and (not has_opaque_frame):
        rim_band = rim_band & (~_dilate_bool(txt_mask, 7))

    if mat == "smooth_dark_card":
        # 어두운 카드 외곽의 밝은 금테/은테/모서리 L자 장식
        gold_rim = rim_band & ((l_ch - med_l) > 15.0)
        if gold_rim.any():
            lock |= _dilate_bool(gold_rim, 3) & obj_b
    elif mat == "frosted_glass":
        if has_opaque_frame:
            # S04 이중 림/액자: 기존 9~14px 양방향 고대비 림 잠금 100% 유지
            glass_rim = rim_band & (np.abs(l_ch - med_l) > 12.0)
            if glass_rim.any():
                lock |= (_dilate_bool(glass_rim, 3) & obj_b)
        else:
            # [v7.1] 순수 반투명 유리(S11/S12/S14): 외곽 3px 내 밝은 유리 하이라이트(l_ch - med_l > 14)만 잠금!
            # 유리 뒤 어두운 기둥/테이블 음영을 10~14px 둥근 사각형으로 잠가 단차를 만들던 버그 100% 제거!
            thin_rim_band = obj_b & (~_erode_bool(obj_b, 7))
            if txt_mask.any():
                thin_rim_band = thin_rim_band & (~_dilate_bool(txt_mask, 3))
            glass_rim = thin_rim_band & ((l_ch - med_l) > 14.0)
            if glass_rim.any():
                lock |= (glass_rim & obj_b & (~dark_ink_excl))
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

    if allow_dark_unlock:
        lock &= (~dark_ink_excl)

    # 4) 내부 사진/디자인 100% 잠금 (photo_lock — dark_ink_excl 해제 이후 적용해 절대 해제 불가!)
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
    """다중 존 말풍선/카드 지원: 1D 행 중앙값 분할(금색 헤더 등) + 2D 내접 알약/배지 존 분할."""
    h, w = roi_rgb.shape[:2]
    ys, xs = np.where(obj_b)
    if len(ys) < 120:
        return [obj_b]

    y_min, y_max = int(ys.min()), int(ys.max())
    bw = int(xs.max() - xs.min() + 1)
    bh = y_max - y_min + 1
    if bh < 32:
        return [obj_b]

    clean_ref = obj_b & (~border_lock) & (~_dilate_bool(txt_b, 5))
    if int(clean_ref.sum()) < 80:
        return [obj_b]

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # 1단계: 기존 1D 행 중앙값 분할 (상단 헤더/하단 본문 ΔE > de_thresh)
    zones_1d: list[np.ndarray] = [obj_b]
    if bh >= 48 and int(clean_ref.sum()) >= 120:
        min_row_px = max(8, int(round(bw * 0.12)))
        row_lab = np.full((bh, 3), np.nan, dtype=np.float32)
        valid_rows: list[int] = []

        for r in range(bh):
            y = y_min + r
            m_row = clean_ref[y]
            if int(m_row.sum()) >= min_row_px:
                row_lab[r] = np.median(lab[y, m_row], axis=0)
                valid_rows.append(r)

        if len(valid_rows) >= 24:
            vr = np.asarray(valid_rows, dtype=np.float32)
            all_r = np.arange(bh, dtype=np.float32)
            for c in range(3):
                row_lab[:, c] = np.interp(all_r, vr, row_lab[valid_rows, c])

            min_zone_h = 14
            win = 4
            jumps = np.zeros(bh, dtype=np.float32)
            for r in range(min_zone_h, bh - min_zone_h):
                top_band = np.mean(row_lab[max(0, r - win) : r], axis=0)
                bot_band = np.mean(row_lab[r : min(bh, r + win)], axis=0)
                jumps[r] = float(np.linalg.norm(top_band - bot_band))

            best_r = int(np.argmax(jumps))
            if float(jumps[best_r]) > float(de_thresh):
                split_y = y_min + best_r
                zone_top = obj_b.copy()
                zone_top[split_y:, :] = False
                zone_bot = obj_b.copy()
                zone_bot[:split_y, :] = False

                ref_top = clean_ref & zone_top
                ref_bot = clean_ref & zone_bot
                if int(ref_top.sum()) >= 40 and int(ref_bot.sum()) >= 40:
                    med_top = np.median(lab[ref_top], axis=0)
                    med_bot = np.median(lab[ref_bot], axis=0)
                    inter_de = float(np.linalg.norm(med_top - med_bot))
                    if inter_de > float(de_thresh):
                        intra_top = float(np.median(np.linalg.norm(lab[ref_top] - med_top[None, :], axis=1)))
                        intra_bot = float(np.median(np.linalg.norm(lab[ref_bot] - med_bot[None, :], axis=1)))
                        if max(intra_top, intra_bot) <= inter_de * 0.72:
                            zones_1d = [zone_top, zone_bot]

    # 2단계: 2D 내접 알약/배지 존 분할 (txt_b 각 연결 성분/줄 그룹 2~10px 로컬 링 vs 카드 본체 ΔE >= 10.0)
    sobel_mag = _compute_sobel_magnitude(roi_rgb)
    final_zones: list[np.ndarray] = []

    for z_base in zones_1d:
        txt_z = txt_b & z_base
        clean_z = clean_ref & z_base
        if (not txt_z.any()) or int(clean_z.sum()) < 100 or int(z_base.sum()) < 800:
            final_zones.append(z_base)
            continue

        # [v6.9] 외곽 13px 프레임/베젤을 제외한 순수 본체 색으로 body_lab 추정 -> 단일 배너 오분할(s04/s15) 원천 차단
        clean_z_core = clean_z & _erode_bool(z_base, 13)
        body_lab = np.median(lab[clean_z_core], axis=0) if int(clean_z_core.sum()) >= 60 else np.median(lab[clean_z], axis=0)
        # 같은 줄/단어 내 글자들을 소형 가로 커널(7x3)로 묶어 배지 단위 그룹 구성
        grp_u8 = cv2.dilate(txt_z.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)))
        grp_b = (grp_u8 > 127) & z_base
        num_g, labels_g = cv2.connectedComponents(grp_b.astype(np.uint8), connectivity=8)

        z_rem = z_base.copy()
        pills: list[np.ndarray] = []

        for g_lbl in range(1, num_g):
            comp_i = (labels_g == g_lbl) & txt_z & z_rem
            if int(comp_i.sum()) < 12:
                continue

            # 바로 바깥 2~10px 로컬 링(좁은 배지 경계 넘침 방지를 위해 2~6px 우선, 부족 시 2~10px 사용)
            inner_excl = _dilate_bool(comp_i, 5)
            ring_tight = _dilate_bool(comp_i, 13) & (~inner_excl) & z_rem & (~border_lock) & (~txt_b)
            if int(ring_tight.sum()) >= 30:
                ring_i = ring_tight
            else:
                ring_i = _dilate_bool(comp_i, 21) & (~inner_excl) & z_rem & (~border_lock) & (~txt_b)
            if int(ring_i.sum()) < 20:
                continue

            ring_lab = np.median(lab[ring_i], axis=0)
            de_ring_vs_body = float(np.linalg.norm(ring_lab - body_lab))
            if de_ring_vs_body < 10.0:
                continue

            # Lab 색차(ΔE <= 12.0, 본체 침범 방지 상한 적용) + Sobel 에지 장벽 기반 2D Region Growing
            color_tol = min(12.0, max(6.0, de_ring_vs_body * 0.75))
            de_to_ring = np.linalg.norm(lab - ring_lab[None, None, :], axis=2)
            ring_seed = ring_i & (de_to_ring <= color_tol)
            if int(ring_seed.sum()) < 12:
                ring_seed = ring_i

            ring_sobel_p75 = float(np.percentile(sobel_mag[ring_seed], 75.0))
            edge_barrier = max(28.0, min(65.0, ring_sobel_p75 * 2.2 + 12.0))

            color_ok = z_rem & (~border_lock) & (de_to_ring <= color_tol)
            grow_domain = (color_ok & (sobel_mag <= edge_barrier)) | ring_seed | comp_i
            _, lbl_grow = cv2.connectedComponents(grow_domain.astype(np.uint8), connectivity=8)
            seed_lbls = np.unique(lbl_grow[ring_seed])
            seed_lbls = seed_lbls[seed_lbls > 0]
            if seed_lbls.size == 0:
                continue

            z_pill = np.isin(lbl_grow, seed_lbls)
            z_pill = ndimage.binary_fill_holes(z_pill) & z_rem
            # 1px Sobel 경계선 내부 색 일치 픽셀 복구 후 홀 채움
            z_pill = (z_pill | (_dilate_bool(z_pill, 3) & color_ok)) & z_rem
            z_pill = ndimage.binary_fill_holes(z_pill) & z_rem

            area = int(z_pill.sum())
            if area < 400 or area > int(z_base.sum() * 0.48):
                continue

            # [v6.9] 실제 내접 알약/배지(예: s14 상단 베이지 배지)는 외곽 2px 경계에 뚜렷한 Sobel 단차 존재
            pill_rim = _dilate_bool(z_pill, 3) & (~_erode_bool(z_pill, 3)) & z_base
            if int(pill_rim.sum()) < 16 or float(np.percentile(sobel_mag[pill_rim], 65.0)) < 15.0:
                continue

            py, px = np.where(z_pill)
            pw = int(px.max() - px.min() + 1)
            ph = int(py.max() - py.min() + 1)
            rect_ext = area / float(max(1, pw * ph))
            if rect_ext < 0.55:
                continue

            pill_clean = z_pill & (~border_lock) & (~_dilate_bool(txt_b, 3))
            rem_clean = (z_rem & (~z_pill)) & (~border_lock) & (~_dilate_bool(txt_b, 3))
            if int(pill_clean.sum()) < 40 or int(rem_clean.sum()) < 60:
                continue

            med_pill = np.median(lab[pill_clean], axis=0)
            med_rem = np.median(lab[rem_clean], axis=0)
            if float(np.linalg.norm(med_pill - med_rem)) < 10.0:
                continue

            pills.append(z_pill)
            z_rem = z_rem & (~z_pill)

        if pills:
            if z_rem.any():
                final_zones.append(z_rem)
            final_zones.extend(pills)
        else:
            final_zones.append(z_base)

    return final_zones if final_zones else [obj_b]


def _absorb_adjacent_dark_ink(
    roi_rgb: np.ndarray,
    txt_mask_bool: np.ndarray,
    inner_mask_bool: np.ndarray,
    search_ksize: int = 5,
    delta_l_thresh: float = 20.0,
    max_blob_area: int = 320,
    lock_mask_bool: Optional[np.ndarray] = None,
) -> np.ndarray:
    """텍스트 마스크 바로 인접 영역에서 누락된 글자 획 끝·구두점·그림자 잔여물을 안전하게 흡수한다.

    - `lock_mask_bool`(`border_lock`/`photo_lock_b`)에 8-이웃 접촉하는 후보 CC 제외
    - 인접 텍스트 잉크 색과 `ΔE_ab <= 18.0` 일관성 가드로 유채색 테두리/아이콘 오흡수 0% 차단
    """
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

    lock_nb8 = None
    if lock_mask_bool is not None and lock_mask_bool.any():
        lock_nb8 = cv2.dilate(lock_mask_bool.astype(np.uint8) * 255, _rect_kernel(3)) > 127

    ink_px = txt_mask_bool & ((bg_l[:, :, 0] - lab[:, :, 0]) > max(10.0, delta_l_thresh * 0.5))
    if int(ink_px.sum()) < 8:
        ink_px = txt_mask_bool
    ink_ab = np.median(lab[ink_px][:, 1:3], axis=0)

    out = txt_mask_bool.copy()
    if dark_cand.any():
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(dark_cand.astype(np.uint8), connectivity=8)
        for lbl in range(1, num_l):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if not (3 <= area <= max_blob_area):
                continue
            comp = labels == lbl
            if lock_nb8 is not None and (comp & lock_nb8).any():
                continue
            comp_ab = np.median(lab[comp][:, 1:3], axis=0)
            de_ab = float(np.hypot(comp_ab[0] - ink_ab[0], comp_ab[1] - ink_ab[1]))
            if de_ab > 18.0:
                continue
            out[comp] = True
    return out


def _expand_clipped_line_chars(
    roi_rgb: np.ndarray,
    txt_b: np.ndarray,
    editable_b: np.ndarray,
    border_lock_b: np.ndarray,
    is_dark_ink: bool,
) -> np.ndarray:
    """[v8.1 그래프 기둥 2B] 동일 수평 행 잘린 글자 추적 그래프 (Same-Line Horizontal Continuation Graph).

    OCR 박스가 행 시작·끝 1~2글자(`AI`, `영`, `)`, `학`, `황금`, `원격`, `현`, `체ㅌ`)를
    잘라낸 경우, 각 텍스트 라인과 정확히 같은 수평 대역 `[y1-2..y2+2]`의 좌·우를 `border_lock_b`
    장벽 전까지 탐색해 동일 극성·동일 잉크 색·유사 높이의 인접 글자 성분만 정밀 흡수한다.
    """
    h, w = roi_rgb.shape[:2]
    txt_in = txt_b & editable_b
    if int(txt_in.sum()) < 12:
        return txt_b

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    ab_ch = lab[:, :, 1:3]

    # 수평 행 단위 연결 성분 구성 (가로 15px 팽창으로 단어 간격 연결)
    line_u8 = cv2.dilate(txt_in.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))
    num_ln, lbl_ln, st_ln, _ = cv2.connectedComponentsWithStats(line_u8, connectivity=8)

    out = txt_b.copy()
    lock_nb = _dilate_bool(border_lock_b, 3) if border_lock_b.any() else np.zeros((h, w), dtype=bool)
    non_txt_edit = editable_b & (~_dilate_bool(txt_in, 5)) & (~lock_nb)
    if int(non_txt_edit.sum()) < 24:
        return out

    for lid in range(1, num_ln):
        # [v8.1] 팽창된 line_u8이 아닌 실제 원본 txt_in 픽셀에서 정확한 행 경계(lx, ly, lw, lh) 계측!
        orig_line_m = (lbl_ln == lid) & txt_in
        ys_ol, xs_ol = np.where(orig_line_m)
        if xs_ol.size < 8:
            continue
        lx = int(xs_ol.min())
        ly = int(ys_ol.min())
        lw = int(xs_ol.max() - lx + 1)
        lh = int(ys_ol.max() - ly + 1)
        if lh < 8 or lh > int(h * 0.65) or lw < 6:
            continue

        # 행 로컬 배경 기준 휘도 측정 (대형 제목 '황금 청사진' 등 2글자 잘림까지 포괄하도록 최대 240px 탐색)
        by1 = max(0, ly - 6)
        by2 = min(h, ly + lh + 6)
        pad_x_srch = min(240, max(60, int(lh * 3.0)))
        bx1 = max(0, lx - pad_x_srch)
        bx2 = min(w, lx + lw + pad_x_srch)

        band_bg = non_txt_edit[by1:by2, bx1:bx2]
        if int(band_bg.sum()) < 20:
            continue
        loc_bg_l = float(np.median(l_ch[by1:by2, bx1:bx2][band_bg]))
        loc_bg_ab = np.median(ab_ch[by1:by2, bx1:bx2][band_bg], axis=0)

        # 행 내부 실제 잉크 색도 표본 측정
        line_box = txt_in[max(0, ly) : min(h, ly + lh), max(0, lx) : min(w, lx + lw)]
        line_l = l_ch[max(0, ly) : min(h, ly + lh), max(0, lx) : min(w, lx + lw)]
        line_ab = ab_ch[max(0, ly) : min(h, ly + lh), max(0, lx) : min(w, lx + lw)]
        ink_sel = line_box & ((loc_bg_l - line_l) > 14.0 if is_dark_ink else (line_l - loc_bg_l) > 14.0)
        if int(ink_sel.sum()) < 8:
            continue
        ink_ab = np.median(line_ab[ink_sel], axis=0)

        # 정확히 같은 수평 행 [ly-3 .. ly+lh+3]의 좌·우 확장 대역에서 잉크 후보 검출
        sy1 = max(0, ly - 3)
        sy2 = min(h, ly + lh + 3)
        sub_edit = editable_b[sy1:sy2, bx1:bx2] & (~lock_nb[sy1:sy2, bx1:bx2])
        sub_l = l_ch[sy1:sy2, bx1:bx2]
        sub_ab = ab_ch[sy1:sy2, bx1:bx2]

        pol_match = (loc_bg_l - sub_l) > 15.0 if is_dark_ink else (sub_l - loc_bg_l) > 15.0
        ab_to_ink = np.linalg.norm(sub_ab - ink_ab[None, None, :], axis=2)
        ab_to_bg = np.linalg.norm(sub_ab - loc_bg_ab[None, None, :], axis=2)
        cand = sub_edit & pol_match & (ab_to_ink <= 26.0) & ((ab_to_bg >= 4.0) | (np.abs(sub_l - loc_bg_l) > 20.0))
        if not cand.any():
            continue

        # 좌측·우측 방향으로 border_lock 장벽을 넘지 않는 인접 글자(절반 잘린 글자 포함!) 연쇄 흡수
        n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
        rel_lx1 = lx - bx1
        rel_lx2 = lx + lw - bx1
        max_char_gap = max(36, min(115, int(lh * 1.55)))

        left_cands = []
        right_cands = []
        # 0) 다중 행 문단 내부에 누락된 단어(예: Ren_S01 '황금', Ren_S04/S07 '원격', Eco_S06 '체ㅌ') 흡수:
        # 원본 블록 bbox [rel_lx1..rel_lx2, sy1..sy2] 내부에서 orig_line_m과 max_char_gap 이내 &
        # 동일 잉크 극성·색도·적정 글자 크기인 고립 문자 성분을 자동 흡수!
        orig_in_sub = orig_line_m[sy1:sy2, bx1:bx2]
        dist_to_orig = ndimage.distance_transform_edt(~orig_in_sub)
        for cid in range(1, n_c):
            cx = int(st_c[cid, cv2.CC_STAT_LEFT])
            cy = int(st_c[cid, cv2.CC_STAT_TOP])
            cw = int(st_c[cid, cv2.CC_STAT_WIDTH])
            ch = int(st_c[cid, cv2.CC_STAT_HEIGHT])
            ca = int(st_c[cid, cv2.CC_STAT_AREA])
            if ca < 6 or ch > int(lh * 1.40) or cw > int(lh * 2.4):
                continue
            if cw > max(36, int(lh * 1.8)) and ch <= 4:
                continue
            # 블록 내부에 있는 누락 단어/글자 (orig_line_m과 아직 겹치지 않으나 블록 bbox 내부 & 근접)
            if cx >= rel_lx1 - 4 and (cx + cw) <= rel_lx2 + 4:
                comp_full = lbl_c == cid
                if (not (comp_full & orig_in_sub).any()) and float(dist_to_orig[comp_full].min()) <= max_char_gap:
                    out[sy1:sy2, bx1:bx2] |= _dilate_bool(comp_full, 5) & editable_b[sy1:sy2, bx1:bx2]
                continue
            # 좌측 후보: 원본 행 좌측 경계 바깥에 있거나 경계에 절반 걸친 글자('AI'의 I, '영' 등) 포함
            if cx < rel_lx1 and (cx + cw) <= rel_lx1 + max(14, int(lh * 0.65)):
                dist_l = max(0, rel_lx1 - (cx + cw))
                left_cands.append((dist_l, cid, cx, cy, cw, ch))
            elif (cx + cw) > rel_lx2 and cx >= rel_lx2 - max(14, int(lh * 0.65)):
                dist_r = max(0, cx - rel_lx2)
                right_cands.append((dist_r, cid, cx, cy, cw, ch))

        # 좌측 연쇄 확장
        cur_left = rel_lx1
        for _, cid, cx, cy, cw, ch in sorted(left_cands, key=lambda t: t[0]):
            gap = cur_left - (cx + cw)
            if gap > max_char_gap:
                break
            if cur_left > cx + cw and lock_nb[sy1:sy2, bx1 + cx + cw : bx1 + cur_left].any():
                break
            comp_full = lbl_c == cid
            out[sy1:sy2, bx1:bx2] |= _dilate_bool(comp_full, 5) & editable_b[sy1:sy2, bx1:bx2]
            cur_left = min(cur_left, cx)

        # 우측 연쇄 확장
        cur_right = rel_lx2
        for _, cid, cx, cy, cw, ch in sorted(right_cands, key=lambda t: t[0]):
            gap = cx - cur_right
            if gap > max_char_gap:
                break
            if cx > cur_right and lock_nb[sy1:sy2, bx1 + cur_right : bx1 + cx].any():
                break
            comp_full = lbl_c == cid
            out[sy1:sy2, bx1:bx2] |= _dilate_bool(comp_full, 5) & editable_b[sy1:sy2, bx1:bx2]
            cur_right = max(cur_right, cx + cw)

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
    """v7.0 광학 프로스티드 유리 전용 텍스트 제거 (LaMa 0회 완전 봉인).

    1) `m_stroke = _refine_text_mask_to_strokes(..., dilate_ksize=3)` + `m_inner = _erode_bool(obj_b, 3)`
    2) `border_lock = _build_border_lock_mask(roi_rgb, obj_b, prof, txt_b=(txt_b & ~photo_lock_b), photo_lock=photo_lock_b)`
    3) 1D 헤더 + 2D 내접 알약/배지(`_split_card_subzones`) 분리 및 `Z_pill` 외곽 2px 경계선 `border_lock` 자동 편입
    4) 다색 보케 자동 감지(`bokeh_de_p90 > 8.0 or ab_std > 3.0`): 국소 미세 멀티스케일 NC `(4,8,16,32)` +
       국소 24px 평균 기준 소프트 클립 + `(9,9), sigmaX=2.2` 페더 블렌딩으로 다색 반투명 보케 100% 보존
    5) Pass 2 `active_lock` 절대 해제 금지 + `3x3` 확장 + `_dilate_bool(txt_b, 5) & m_editable` Hard Clamp.
    """
    _ = max_side  # 하위 호환 시그니처 유지 (LaMa 영구 금지)
    h, w = roi_rgb.shape[:2]
    photo_lock_b = _to_bool_mask(photo_lock, (h, w)) if photo_lock is not None else np.zeros((h, w), dtype=bool)

    # [v7.1/v8.1] 순수 프로스티드 유리 전용 획 스케일 추출 + 대형 볼드 숫자 적응형 멀티 반경 그래프:
    # 일반 본문(max_h < 34px)은 k=9 그대로 유지(Survival S11/S12/S14 0% 회귀),
    # 대형 KPI 숫자(60.2%, 0.541, 1.85배 등 max_h >= 34px)는 k_big(15~31) + 직접 로컬 배경 색차 보강으로
    # 두꺼운 획 중앙이 비지 않고 100% 완전히 포착!
    lab_fg_init = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_fg_init = lab_fg_init[:, :, 0]
    txt_in_fg = txt_b & obj_b & (~photo_lock_b)
    k_stroke_fg = _ellipse_kernel(9)
    dark_diff_fg = cv2.morphologyEx(l_fg_init, cv2.MORPH_CLOSE, k_stroke_fg) - l_fg_init
    bright_diff_fg = l_fg_init - cv2.morphologyEx(l_fg_init, cv2.MORPH_OPEN, k_stroke_fg)

    # 대형 디스플레이 글자(높이 >= 34px) 자동 감지 시 대형 획 커널 추가
    max_txt_h_fg = 0
    if txt_in_fg.any():
        _nt_fg, _, _st_fg, _ = cv2.connectedComponentsWithStats(txt_in_fg.astype(np.uint8), connectivity=8)
        for _ti in range(1, _nt_fg):
            if int(_st_fg[_ti, cv2.CC_STAT_AREA]) >= 120:
                max_txt_h_fg = max(max_txt_h_fg, int(_st_fg[_ti, cv2.CC_STAT_HEIGHT]))
    if max_txt_h_fg >= 34:
        k_big_sz = max(15, min(31, int(round(max_txt_h_fg * 0.42)) | 1))
        k_big_fg = _ellipse_kernel(k_big_sz)
        dark_diff_fg = np.maximum(dark_diff_fg, cv2.morphologyEx(l_fg_init, cv2.MORPH_CLOSE, k_big_fg) - l_fg_init)
        bright_diff_fg = np.maximum(bright_diff_fg, l_fg_init - cv2.morphologyEx(l_fg_init, cv2.MORPH_OPEN, k_big_fg))

    bg_ref_fg = _erode_bool(obj_b, 7) & (~_dilate_bool(txt_in_fg, 5)) & (~photo_lock_b)
    if int(bg_ref_fg.sum()) >= 40:
        d_thr_fg = min(11.5, max(8.0, float(np.percentile(dark_diff_fg[bg_ref_fg], 85.0)) + 3.0))
        b_thr_fg = min(15.0, max(11.0, float(np.percentile(bright_diff_fg[bg_ref_fg], 85.0)) + 3.5))
    else:
        d_thr_fg, b_thr_fg = 9.0, 12.0

    inner_safe_fg = _erode_bool(obj_b, 3) & (~photo_lock_b)
    txt_search_fg = txt_in_fg | (_dilate_bool(txt_in_fg, 3) & inner_safe_fg)
    dark_s_fg = txt_search_fg & (dark_diff_fg > d_thr_fg)
    bright_s_fg = txt_search_fg & (bright_diff_fg > b_thr_fg)
    # [v7.1] 극성 오판 원천 차단: 어두운 배경 위 흰 글씨(s14 상단 바 등)에서 글자 사이 배경 틈이
    # MORPH_CLOSE(dark_s_fg)로 잡혀 극성이 뒤집히지 않도록 배경 기준 휘도(bg_l_fg)와 직접 비교!
    bg_l_ref_mask = bg_ref_fg if int(bg_ref_fg.sum()) >= 24 else (obj_b & (~txt_in_fg))
    bg_l_fg = float(np.median(l_fg_init[bg_l_ref_mask])) if int(bg_l_ref_mask.sum()) >= 12 else 128.0
    if int(bg_l_ref_mask.sum()) >= 12:
        dark_true_fg = dark_s_fg & ((bg_l_fg - l_fg_init) > 10.0)
        bright_true_fg = bright_s_fg & ((l_fg_init - bg_l_fg) > 10.0)
        is_dark_txt_fg = int(dark_true_fg.sum()) >= int(bright_true_fg.sum()) * 0.85
    else:
        is_dark_txt_fg = int(dark_s_fg.sum()) >= int(bright_s_fg.sum()) * 0.7
    raw_strokes_fg = dark_s_fg if is_dark_txt_fg else bright_s_fg
    # 대형 디스플레이 글자(max_txt_h >= 34px)의 두꺼운 내부 코어를 로컬 배경 휘도 비교로 100% 보강
    if max_txt_h_fg >= 34 and int(bg_l_ref_mask.sum()) >= 24:
        direct_core = txt_in_fg & ((bg_l_fg - l_fg_init) > 20.0 if is_dark_txt_fg else (l_fg_init - bg_l_fg) > 20.0)
        raw_strokes_fg = raw_strokes_fg | direct_core
    if int(raw_strokes_fg.sum()) < max(12, int(0.035 * max(1, int(txt_in_fg.sum())))):
        m_stroke = txt_in_fg
        raw_strokes_fg = txt_in_fg
    else:
        pad_k_fg = 5 if max_txt_h_fg >= 34 else 3
        m_stroke = _dilate_bool(raw_strokes_fg, pad_k_fg) & (txt_search_fg | _dilate_bool(txt_in_fg, pad_k_fg)) & obj_b

    m_inner = _erode_bool(obj_b, 3)
    if int(m_inner.sum()) < 24:
        m_inner = obj_b.copy()

    prof = profile if profile is not None else profile_surface_material(roi_rgb, txt_b, obj_b, material_hint="frosted_glass")
    border_lock = _build_border_lock_mask(roi_rgb, obj_b, prof, txt_b=(txt_b & (~photo_lock_b)), photo_lock=photo_lock_b)

    # 다중 존 말풍선(상단 금색 헤더 1D + 2D 내접 알약/배지) 자동 분리 및 Z_pill 외곽 2px 경계선 잠금
    subzones = _split_card_subzones(roi_rgb, obj_b, m_stroke | txt_b, border_lock)
    for z_mask in subzones:
        iface = _dilate_bool(z_mask, 3) & (~z_mask) & obj_b
        if iface.any():
            iy, ix = np.where(iface)
            if (int(iy.max() - iy.min() + 1) > 6) and (int(ix.max() - ix.min() + 1) > 6):
                if int(z_mask.sum()) < int(obj_b.sum() * 0.65):
                    pill_rim = z_mask & (~_erode_bool(z_mask, 5))
                    border_lock = border_lock | pill_rim

    m_editable = m_inner & (~border_lock) & (~photo_lock_b)
    if int(m_editable.sum()) < 20:
        m_editable = m_inner & (~photo_lock_b)

    # Step 1: Stroke-Aware 정밀 마스킹 + 동일 행 잘린 글자 추적 그래프 + 인접 잉크 흡수
    txt_expanded_fg = _expand_clipped_line_chars(roi_rgb, txt_b, m_editable, border_lock | photo_lock_b, is_dark_ink=is_dark_txt_fg)
    extra_line_fg = (txt_expanded_fg & (~txt_b)) & m_editable
    txt_edit = txt_b & m_editable
    stroke_edit = m_stroke & m_editable
    stroke_ratio = int(stroke_edit.sum()) / float(max(1, int(txt_edit.sum())))
    if stroke_ratio < 0.035:
        m_txt_safe = txt_edit | extra_line_fg
    else:
        m_txt_safe = stroke_edit | extra_line_fg
    m_txt_safe = _absorb_adjacent_dark_ink(
        roi_rgb,
        m_txt_safe,
        m_editable,
        search_ksize=3,
        delta_l_thresh=22.0,
        lock_mask_bool=(border_lock | photo_lock_b),
    )
    m_txt_safe = m_txt_safe & m_editable

    if not m_txt_safe.any():
        return roi_rgb.copy(), {
            "material": "frosted_glass",
            "is_lama_forbidden": True,
            "lama_calls": 0,
            "border_lock_px": int(border_lock.sum()),
            "subzones": len(subzones),
            "passes": 0,
            "text_px": int(txt_b.sum()),
            "inpaint_px": 0,
            "residual_before_pass2": 0,
            "residual_final": 0,
            "max_de_final": 0.0,
            "zero_residual_ok": True,
            "fidelity_ok": True,
            "barcode_index": 0.0,
        }

    def _optical_fill(cur_rgb: np.ndarray, fill_zone: np.ndarray, active_lock: np.ndarray, seed: int) -> np.ndarray:
        out_canvas = cur_rgb.astype(np.float32)
        cur_f = cur_rgb.astype(np.float32)

        for z_idx, z_mask in enumerate(subzones):
            z_fill = fill_zone & z_mask & (~active_lock) & (~photo_lock_b)
            if not z_fill.any():
                continue

            z_edit = m_inner & z_mask & (~active_lock) & (~photo_lock_b)
            # [v7.1] 1px AA 버퍼 제외(~dilate(z_fill, 3))로 경계 1px 검은 점선/실선 오염 0% 차단 +
            # 행간/자간 청정 투과 유리 앵커 100% 보존!
            valid_w = z_edit & (~_dilate_bool(z_fill, 3))
            if int(valid_w.sum()) < 24:
                valid_w = z_edit & (~z_fill)
            if int(valid_w.sum()) < 20:
                valid_w = z_mask & (~active_lock) & (~photo_lock_b) & (~z_fill)
            if int(valid_w.sum()) < 12:
                valid_w = m_editable & (~fill_zone)
            if not valid_w.any():
                continue

            i_low, _ = _multiscale_normalized_convolution(
                cur_f,
                valid_w,
                sigmas=(2.5, 5.0, 10.0, 20.0, 40.0),
                gamma_denom=0.16,
                fallback_val=None,
            )
            i_low_smooth = cv2.GaussianBlur(i_low, (3, 3), sigmaX=0.75)
            sigma_c = _measure_high_freq_std(cur_rgb, valid_w, blur_sigma=2.5, min_std=0.35, max_std=2.4)
            grain = _generate_micro_grain((h, w), sigma_c, seed=seed + z_idx * 37, soften=True)
            cand_glass = i_low_smooth + grain

            loc_mean, _ = _multiscale_normalized_convolution(
                cur_f,
                valid_w,
                sigmas=(16.0, 32.0),
                gamma_denom=0.18,
                fallback_val=None,
            )
            loc_sq = (cur_f - loc_mean) ** 2
            loc_var, _ = _multiscale_normalized_convolution(
                loc_sq,
                valid_w,
                sigmas=(16.0, 32.0),
                gamma_denom=0.18,
                fallback_val=np.full_like(loc_sq, 36.0),
            )
            soft_tol = np.maximum(14.0, 2.5 * np.sqrt(np.maximum(loc_var, 0.0)))
            i_glass = np.clip(cand_glass, loc_mean - soft_tol, loc_mean + soft_tol)
            i_glass = _harmonic_boundary_match(i_glass, cur_f, z_fill, valid_w)

            # 핵심 획 픽셀(raw_strokes_fg)을 완전 불투명(1.0)으로 보강해 1~2px 얇은 획의 50% 반투명 잔상 제거!
            blend = cv2.GaussianBlur(z_fill.astype(np.float32), (5, 5), sigmaX=1.0)
            core = _erode_bool(z_fill, 3) | (raw_strokes_fg & z_fill)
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

    # [v7.1] Gate 1: 행간/자간 청정 투과 유리를 valid_ref에 100% 유지 (~dilate(m_txt_safe, 3))
    # -> 외곽 기준 bg_est와의 ΔE 오차로 정상 투과 유리가 수천~만 픽셀 오탐되는 Pass 2 붕괴 원천 차단!
    active_lock = border_lock.copy()
    honest_check = (m_txt_safe | (txt_b & m_editable)) & (~active_lock) & (~photo_lock_b)
    valid_ref = m_editable & (~_dilate_bool(m_txt_safe, 3))
    if int(valid_ref.sum()) < 24:
        valid_ref = m_editable & (~m_txt_safe)

    def _verify_zero_res_subzones(cur_rgb: np.ndarray, chk_m: np.ndarray, ref_m: np.ndarray) -> dict[str, Any]:
        if len(subzones) <= 1:
            return verify_zero_residual(cur_rgb, chk_m, ref_m, de_floor=11.0, min_blob_px=4, orig_rgb=roi_rgb)
        comb_res = np.zeros((h, w), dtype=bool)
        tot_px = 0
        max_de = 0.0
        for z_m in subzones:
            zc = chk_m & z_m
            if not zc.any():
                continue
            zr = ref_m & z_m
            if int(zr.sum()) < 24:
                zr = z_m & (~active_lock) & (~photo_lock_b) & (~zc)
            if int(zr.sum()) < 24:
                zr = ref_m
            vz = verify_zero_residual(cur_rgb, zc, zr, de_floor=11.0, min_blob_px=4, orig_rgb=roi_rgb)
            comb_res |= vz["residual_mask"]
            tot_px += int(vz["residual_px"])
            max_de = max(max_de, float(vz["max_de"]))
        return {
            "passed": tot_px == 0,
            "residual_mask": comb_res,
            "residual_px": tot_px,
            "max_de": max_de,
        }

    ver1 = _verify_zero_res_subzones(res, honest_check, valid_ref)
    res_before_p2 = int(ver1["residual_px"])
    ver_final = ver1
    final_mask = m_txt_safe

    # [v7.1] 고주파 획 대비 게이트 Pass 2: 저주파 투과 배경(기둥·보케, sd<=4)은 0% 오탐, 실제 잔여 글자/점(sd>8.5)만 소거!
    l_res1 = cv2.cvtColor(res, cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 0]
    sd_res1 = (
        (cv2.morphologyEx(l_res1, cv2.MORPH_CLOSE, k_stroke_fg) - l_res1)
        if is_dark_txt_fg
        else (l_res1 - cv2.morphologyEx(l_res1, cv2.MORPH_OPEN, k_stroke_fg))
    )
    res_m = (
        (ver1["residual_mask"] | (honest_check & (sd_res1 > 10.5)))
        & (sd_res1 > 8.5)
        & (~active_lock)
        & (~photo_lock_b)
    )
    if res_m.any() and max_passes >= 2:
        hard_clamp = _dilate_bool(txt_b, 3) & m_editable
        m_pass2 = (m_txt_safe | _dilate_bool(res_m, 3)) & hard_clamp
        if m_pass2.any():
            res = _optical_fill(roi_rgb, m_pass2, active_lock, seed=211)
            passes = 2
            final_mask = m_pass2
            honest_check2 = (m_pass2 | (txt_b & m_editable)) & (~active_lock) & (~photo_lock_b)
            valid_ref2 = m_editable & (~_dilate_bool(m_pass2, 3))
            if int(valid_ref2.sum()) < 24:
                valid_ref2 = valid_ref
            ver_final = _verify_zero_res_subzones(res, honest_check2, valid_ref2)
            valid_ref = valid_ref2

    res[active_lock] = roi_rgb[active_lock]
    res[photo_lock_b] = roi_rgb[photo_lock_b]
    res[~obj_b] = roi_rgb[~obj_b]

    # Gate 2: 표면 충실도 계측 (다중 존/알약 교차 오탐 0%)
    if len(subzones) <= 1:
        fid = verify_surface_fidelity(res, roi_rgb, final_mask, valid_ref)
    else:
        fid_ok_all = True
        fid_bar_max = 0.0
        for z_m in subzones:
            zm_fill = final_mask & z_m
            if int(zm_fill.sum()) < 16:
                continue
            zm_ref = valid_ref & z_m
            if int(zm_ref.sum()) < 24:
                zm_ref = z_m & (~active_lock) & (~photo_lock_b) & (~zm_fill)
            if int(zm_ref.sum()) < 24:
                zm_ref = valid_ref
            fz = verify_surface_fidelity(res, roi_rgb, zm_fill, zm_ref)
            fid_ok_all = fid_ok_all and bool(fz["passed"])
            fid_bar_max = max(fid_bar_max, float(fz["barcode_index"]))
        fid = {"passed": fid_ok_all, "barcode_index": round(fid_bar_max, 4)}

    return res, {
        "material": "frosted_glass",
        "is_lama_forbidden": True,
        "lama_calls": lama_calls,
        "border_lock_px": int(active_lock.sum()),
        "subzones": len(subzones),
        "passes": passes,
        "text_px": int(txt_b.sum()),
        "inpaint_px": int(final_mask.sum()),
        "residual_before_pass2": res_before_p2,
        "residual_final": int(ver_final["residual_px"]),
        "max_de_final": round(float(ver_final["max_de"]), 2),
        "zero_residual_ok": bool(ver_final["passed"]),
        "fidelity_ok": bool(fid["passed"]),
        "barcode_index": float(fid["barcode_index"]),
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

    # [v8.1 그래프 기둥 1] smooth_dark_card 양극성(밝은 할로 + 어두운 양각 그림자) + 4스케일 광학 소거 그래프!
    if mat == "smooth_dark_card":
        # 외곽 4px 물리 테두리만 절대 잠금하고, 내부 OCR 텍스트와 겹친 border_lock은 해제(상/외/수·원격·현·Step 3 오잠금 0%!)
        outer_4px = obj_b & (~_erode_bool(obj_b, 9))
        border_lock = (border_lock & (~_dilate_bool(txt_b, 3))) | (border_lock & outer_4px)
        m_editable = obj_b & (~border_lock) & (~photo_lock_b)
        if int(m_editable.sum()) < 16:
            m_editable = _erode_bool(obj_b, 3) & (~photo_lock_b)
        # 동일 수평 행 잘린 밝은 글자(`원격`, `현`, `상/외/수` 등) 자동 추적 흡수
        txt_b = _expand_clipped_line_chars(roi_rgb, txt_b, m_editable, border_lock | photo_lock_b, is_dark_ink=False)
        txt_in = txt_b & m_editable

    # 재질별 정밀 잉크 마스크 구성 (border_lock 외곽 금테·구분선 100% 보호)
    near_txt = _dilate_bool(txt_in, 11 if mat == "smooth_dark_card" else 9) & m_editable
    if mat == "smooth_dark_card":
        # 순수 어두운 배경 휘도(35백분위수) 기준 양극성 흡수: 밝은 잉크+금빛 할로(>6.5) AND 어두운 양각 그림자(<-5.0)!
        pure_dark_sample = m_editable & (~_dilate_bool(txt_in, 9))
        bg_l_pure = float(np.percentile(l_ch[pure_dark_sample], 35.0)) if int(pure_dark_sample.sum()) >= 32 else med_l
        bipolar_ink = near_txt & (((l_ch - bg_l_pure) > 6.5) | ((bg_l_pure - l_ch) > 5.0))
        m_clean = (_dilate_bool(txt_in, 7) | _dilate_bool(bipolar_ink, 5)) & m_editable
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
        pad_ref = 5 if mat == "smooth_dark_card" else 3
        valid_w = m_editable & (~_dilate_bool(fill_zone, pad_ref))
        if mat == "smooth_dark_card":
            # 순수 어두운 배경만 참조 앵커로 엄격 정화 (금빛 할로·양각 그림자 유입 0%!)
            dark_only = valid_w & (np.abs(l_ch - bg_l_pure) <= 9.0)
            if int(dark_only.sum()) >= 32:
                valid_w = dark_only
            else:
                dark_loose = valid_w & ((l_ch - bg_l_pure) <= 12.0)
                if int(dark_loose.sum()) >= 24:
                    valid_w = dark_loose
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

        cur_f = cur_rgb.astype(np.float32)
        if mat == "smooth_dark_card":
            # [v8.1] 4스케일 광학 정규화 컨볼루션 + 하모닉 경계 매칭 -> 밀집 다중행 문단 중앙 점/얼룩 0%!
            smooth_bg, _ = _multiscale_normalized_convolution(
                cur_f,
                valid_w,
                sigmas=(6.0, 14.0, 28.0, 56.0),
                gamma_denom=0.18,
                fallback_val=None,
            )
            smooth_bg = _harmonic_boundary_match(smooth_bg, cur_f, fill_zone, valid_w)
            max_grain = 2.0
        else:
            sigma_nc = 11.0 if mat == "connected_diagram" else 14.0
            smooth_bg, _ = _normalized_convolution(cur_f, valid_w, sigma=sigma_nc)
            max_grain = 2.8 if mat == "connected_diagram" else 3.8
        sig_c = _measure_high_freq_std(cur_rgb, valid_w, blur_sigma=2.5, min_std=0.30, max_std=max_grain)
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


def _measure_surface_metrics_on_face(
    roi_rgb: np.ndarray,
    valid_ref: np.ndarray,
) -> tuple[float, float]:
    """비텍스트 유효 표면에서 `detrended_std_L` 및 `hf_std`를 계측한다."""
    if int(valid_ref.sum()) < 24:
        return 99.0, 99.0

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    l_low, _ = _multiscale_normalized_convolution(
        l_ch,
        valid_ref,
        sigmas=(8.0, 16.0, 32.0),
        gamma_denom=0.25,
        fallback_val=None,
    )
    l_res = l_ch[valid_ref] - l_low[valid_ref]
    res_med = float(np.median(l_res))
    res_mad_std = float(1.4826 * np.median(np.abs(l_res - res_med)))
    q25, q75 = np.percentile(l_res, [25, 75])
    res_iqr_std = float((q75 - q25) / 1.349)
    detrended_std_l = float(max(res_mad_std, res_iqr_std))

    hf_sig = _measure_high_freq_std(roi_rgb, valid_ref, blur_sigma=2.5, min_std=0.0, max_std=30.0)
    hf_std = float(np.mean(hf_sig))
    return detrended_std_l, hf_std


def _measure_structure_tensor_anisotropy(
    roi_rgb: np.ndarray,
    valid_mask_bool: np.ndarray,
) -> tuple[float, float, float]:
    """디트렌딩된 비텍스트 표면에서 Structure Tensor 이방성 `A`, 주 결 방향 `theta_deg`, `lam1`을 계산한다.

    선형 조명 그라데이션 오탐을 차단하기 위해 고주파 디트렌딩(`L - lowpass`) 후 기울기를 계측한다.
    반환: `(anisotropy, theta_deg, lam1)`
    - `anisotropy = (lam1 - lam2) / (lam1 + lam2 + 1e-6)`
    - `theta_deg`: 주 결(tangent) 방향 각도 (`[-90, 90)`, 수평/수직 근접 시 0°/90° 스냅)
    """
    if int(valid_mask_bool.sum()) < 48:
        return 0.0, 0.0, 0.0

    v_core = _erode_bool(valid_mask_bool, 5)
    if int(v_core.sum()) < 36:
        v_core = _erode_bool(valid_mask_bool, 3)
    if int(v_core.sum()) < 36:
        v_core = valid_mask_bool

    gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    low, _ = _multiscale_normalized_convolution(
        gray,
        valid_mask_bool,
        sigmas=(4.0, 8.0),
        gamma_denom=0.22,
        fallback_val=None,
    )
    hp = gray - low

    gx = cv2.Sobel(hp, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(hp, cv2.CV_32F, 0, 1, ksize=3)

    gxv = gx[v_core]
    gyv = gy[v_core]
    jxx = float(np.mean(gxv * gxv))
    jyy = float(np.mean(gyv * gyv))
    jxy = float(np.mean(gxv * gyv))

    trace = jxx + jyy
    disc = float(np.hypot(jxx - jyy, 2.0 * jxy))
    lam1 = 0.5 * (trace + disc)
    lam2 = max(0.0, 0.5 * (trace - disc))
    anisotropy = float((lam1 - lam2) / (lam1 + lam2 + 1e-6))

    # 주 기울기 방향 phi_grad에 수직인 방향이 주 결(grain) 방향 theta
    phi_grad = 0.5 * float(np.arctan2(2.0 * jxy, jxx - jyy))
    theta = phi_grad + 0.5 * float(np.pi)
    theta_deg = float(np.degrees(theta))
    # [-90, 90) 정규화
    while theta_deg >= 90.0:
        theta_deg -= 180.0
    while theta_deg < -90.0:
        theta_deg += 180.0

    # 수평/수직 근접 시 0° / 90° 스냅
    if abs(theta_deg) <= 12.0:
        theta_deg = 0.0
    elif abs(abs(theta_deg) - 90.0) <= 12.0:
        theta_deg = 90.0

    return anisotropy, theta_deg, lam1


def _harmonic_boundary_match(
    cand_f32: np.ndarray,
    orig_rgb_f32: np.ndarray,
    fill_safe: np.ndarray,
    valid_clean: np.ndarray,
) -> np.ndarray:
    """[v6.9] 경계 앵커 하모닉 색상·명도 연속 보정 (스티커 단차·색상 언밸런스 0.0 달성).

    `fill_safe` 바로 바깥 4px 청정 링(`b_ring`)에서 실측한 `(orig - cand)` 오차를
    멀티스케일 정규화 컨볼루션으로 내부에 매끄럽게 확산해 경계 불연속을 0으로 수렴시킨다.
    """
    b_ring = _dilate_bool(fill_safe, 9) & (~fill_safe) & valid_clean
    if int(b_ring.sum()) < 16:
        return np.clip(cand_f32, 0.0, 255.0)
    err = orig_rgb_f32 - cand_f32
    max_abs_err = np.max(np.abs(err), axis=2)
    b_ring_ok = b_ring & (max_abs_err <= 45.0)
    if int(b_ring_ok.sum()) < 12:
        b_ring_ok = b_ring & (max_abs_err <= 60.0)
    if int(b_ring_ok.sum()) < 12:
        return np.clip(cand_f32, 0.0, 255.0)
    err_smooth, _ = _multiscale_normalized_convolution(
        err,
        b_ring_ok,
        sigmas=(3.0, 6.0, 14.0, 32.0),
        gamma_denom=0.18,
        fallback_val=np.zeros_like(err),
    )
    return np.clip(cand_f32 + err_smooth, 0.0, 255.0)


def _optical_matte_inpaint(
    roi_rgb: np.ndarray,
    fill_mask: np.ndarray,
    target_face: np.ndarray,
    valid_ref: np.ndarray,
    photo_lock_b: np.ndarray,
    seed: int = 509,
    clean_paper_mode: bool = False,
) -> np.ndarray:
    """분기 A (매트/단색/미세질감 타일·배너·곡면 두루마리·흰 종이 영수증): LaMa 0회, 국소 멀티스케일 NC + 하모닉 경계 정합."""
    h, w = roi_rgb.shape[:2]
    fill_safe = fill_mask & target_face & (~photo_lock_b)
    if not fill_safe.any() or int(valid_ref.sum()) < 16:
        return roi_rgb.copy()

    orig_f = roi_rgb.astype(np.float32)
    local_ref = target_face & (~_dilate_bool(fill_safe, 3)) & (~photo_lock_b)
    if int(local_ref.sum()) < 24:
        local_ref = valid_ref

    # [v7.1] 밝은 흰색 종이 영수증(s10_m01 등) 전용 국소 조명 포락선(local envelope) 모델:
    # 전역 p75_l-12 컷오프 폐기 -> 25x25 국소 닫힘 포락선으로 하단 자연 음영(L=180~210)을 0 단차로 추종하면서 점선/잉크만 배제!
    if clean_paper_mode:
        lab_p = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        hsv_p = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        l_p = lab_p[:, :, 0]
        l_for_env = np.where(local_ref & (hsv_p[:, :, 1] <= 48.0), l_p, 0.0).astype(np.float32)
        l_env = cv2.dilate(l_for_env, _ellipse_kernel(25))
        pure_paper = local_ref & (l_p >= (l_env - 16.0)) & (hsv_p[:, :, 1] <= 48.0)
        if int(pure_paper.sum()) >= 40:
            local_ref = pure_paper
        i_plane = _fit_clamped_lighting_plane(roi_rgb, local_ref, ridge_base=0.08)
        i_local, _ = _multiscale_normalized_convolution(
            orig_f,
            local_ref,
            sigmas=(8.0, 16.0, 32.0, 56.0),
            gamma_denom=0.20,
            fallback_val=i_plane,
        )
        i_low_smooth = cv2.GaussianBlur(i_local, (5, 5), sigmaX=1.2)
        sig_c = _measure_high_freq_std(roi_rgb, local_ref, blur_sigma=2.5, min_std=0.35, max_std=1.8)
        grain = _generate_micro_grain((h, w), sig_c, seed=seed, soften=True)
        patch = _harmonic_boundary_match(i_low_smooth + grain, orig_f, fill_safe, local_ref)
    else:
        i_plane = _fit_clamped_lighting_plane(roi_rgb, valid_ref, ridge_base=0.05)
        i_local, _ = _multiscale_normalized_convolution(
            orig_f,
            local_ref,
            sigmas=(3.0, 6.0, 14.0, 32.0),
            gamma_denom=0.18,
            fallback_val=i_plane,
        )
        i_low_smooth = cv2.GaussianBlur(i_local, (3, 3), sigmaX=0.80)
        sig_c = _measure_high_freq_std(roi_rgb, valid_ref, blur_sigma=2.5, min_std=0.35, max_std=3.0)
        grain = _generate_micro_grain((h, w), sig_c, seed=seed, soften=True)
        patch = _harmonic_boundary_match(i_low_smooth + grain, orig_f, fill_safe, local_ref)

    blend = cv2.GaussianBlur(fill_safe.astype(np.float32), (7, 7), sigmaX=1.5)
    core = _erode_bool(fill_safe, 3)
    blend = np.where(core, 1.0, blend)
    blend[~target_face] = 0.0
    blend[photo_lock_b] = 0.0
    blend3 = blend[:, :, None]

    out_f = patch * blend3 + orig_f * (1.0 - blend3)
    out_u8 = np.clip(out_f, 0.0, 255.0).astype(np.uint8)
    out_u8[photo_lock_b] = roi_rgb[photo_lock_b]
    return out_u8


def _anisotropic_wood_inpaint(
    roi_rgb: np.ndarray,
    fill_mask: np.ndarray,
    target_face: np.ndarray,
    valid_ref: np.ndarray,
    theta_deg: float,
    photo_lock_b: np.ndarray,
    seed: int = 521,
) -> np.ndarray:
    """분기 B (방향성 원목 타일): LaMa 0회, 주 결 방향 회전 정렬 + 이방성 NC + 동일 행(v) 1D 고주파 결 전이."""
    h, w = roi_rgb.shape[:2]
    fill_safe = fill_mask & target_face & (~photo_lock_b)
    if not fill_safe.any() or int(valid_ref.sum()) < 24:
        return _optical_matte_inpaint(roi_rgb, fill_mask, target_face, valid_ref, photo_lock_b, seed=seed)

    # 수평/수직 근접 시 0° / 90° 스냅
    angle = float(theta_deg)
    if abs(angle) <= 12.0:
        angle = 0.0
    elif abs(abs(angle) - 90.0) <= 12.0:
        angle = 90.0

    # 1) 주 결 방향이 수평(u축)이 되도록 회전 정렬
    mat_inv = None
    if angle == 0.0:
        rot_img = roi_rgb.copy()
        rot_fill = fill_safe.copy()
        rot_valid = valid_ref.copy()
    elif angle == 90.0:
        rot_img = cv2.rotate(roi_rgb, cv2.ROTATE_90_CLOCKWISE)
        rot_fill = cv2.rotate(fill_safe.astype(np.uint8) * 255, cv2.ROTATE_90_CLOCKWISE) > 127
        rot_valid = cv2.rotate(valid_ref.astype(np.uint8) * 255, cv2.ROTATE_90_CLOCKWISE) > 127
    else:
        rad = np.deg2rad(angle)
        cos_a = abs(float(np.cos(rad)))
        sin_a = abs(float(np.sin(rad)))
        rw = max(w, int(np.ceil(w * cos_a + h * sin_a)))
        rh = max(h, int(np.ceil(h * cos_a + w * sin_a)))
        mat_f = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        mat_f[0, 2] += (rw - w) * 0.5
        mat_f[1, 2] += (rh - h) * 0.5
        mat_inv = cv2.invertAffineTransform(mat_f)
        rot_img = cv2.warpAffine(roi_rgb, mat_f, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rot_fill = cv2.warpAffine(
            fill_safe.astype(np.uint8) * 255, mat_f, (rw, rh), flags=cv2.INTER_NEAREST, borderValue=0
        ) > 127
        rot_valid = cv2.warpAffine(
            valid_ref.astype(np.uint8) * 255, mat_f, (rw, rh), flags=cv2.INTER_NEAREST, borderValue=0
        ) > 127

    rh_cur, rw_cur = rot_img.shape[:2]
    if not rot_valid.any() or not rot_fill.any():
        return _optical_matte_inpaint(roi_rgb, fill_mask, target_face, valid_ref, photo_lock_b, seed=seed)

    rot_f = rot_img.astype(np.float32)
    w_f = rot_valid.astype(np.float32)
    w_mul = w_f[:, :, None]
    weighted = rot_f * w_mul

    # 2) 결 방향 긴 커널 이방성 NC: (sigma_u=18.0, sigma_v=1.6) -> 폴백 (36.0, 2.4) -> 광폭 (72.0, 4.0)
    base_uv = np.zeros_like(rot_f, dtype=np.float32)
    rem = np.ones((rh_cur, rw_cur), dtype=np.float32)
    for sig_u, sig_v in ((18.0, 1.6), (36.0, 2.4), (72.0, 4.0)):
        num_k = cv2.GaussianBlur(weighted, (0, 0), sigmaX=sig_u, sigmaY=sig_v)
        den_k = cv2.GaussianBlur(w_f, (0, 0), sigmaX=sig_u, sigmaY=sig_v)
        est_k = num_k / np.maximum(den_k[:, :, None], 1e-4)
        gamma_k = np.clip(den_k / 0.20, 0.0, 1.0)
        contrib = rem * gamma_k
        base_uv += contrib[:, :, None] * est_k
        rem *= (1.0 - gamma_k)

    if float(rem.max()) > 1e-4:
        med_col = np.median(rot_f[rot_valid], axis=0).astype(np.float32)
        base_uv += rem[:, :, None] * med_col[None, None, :]

    # 3) 동일 행(v) 고주파 1D 결 전이 (마스크된 base_uv 기반 잔차로 텍스트 오염/밝기 드리프트 0% 보장)
    hf_uv = rot_f - base_uv
    hf_transfer = np.zeros_like(rot_f, dtype=np.float32)

    fill_rows = np.where(rot_fill.any(axis=1))[0]
    for v in fill_rows:
        u_val = np.where(rot_valid[v])[0]
        if len(u_val) < 8:
            continue
        u_fill = np.where(rot_fill[v])[0]
        n_v = len(u_val)
        period = max(1, 2 * n_v - 2)
        phase = (u_fill + (int(v) * 3 + seed)) % period
        idx = np.where(phase < n_v, phase, period - phase)
        hf_transfer[v, u_fill, :] = hf_uv[v, u_val[idx], :]

    recon_rot = _apply_triple_safety_clip(base_uv + hf_transfer, rot_f, rot_valid)

    # 4) 역회전 복원
    if angle == 0.0:
        recon_orig = recon_rot
    elif angle == 90.0:
        recon_orig = cv2.rotate(recon_rot, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        recon_orig = cv2.warpAffine(
            recon_rot, mat_inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    blend = cv2.GaussianBlur(fill_safe.astype(np.float32), (5, 5), 0)
    core = _erode_bool(fill_safe, 3)
    blend = np.where(core, 1.0, blend)
    blend[~target_face] = 0.0
    blend[photo_lock_b] = 0.0
    blend3 = blend[:, :, None]

    orig_f = roi_rgb.astype(np.float32)
    recon_orig = _harmonic_boundary_match(recon_orig, orig_f, fill_safe, valid_ref)
    out_f = recon_orig * blend3 + orig_f * (1.0 - blend3)
    out_u8 = np.clip(out_f, 0.0, 255.0).astype(np.uint8)
    out_u8[photo_lock_b] = roi_rgb[photo_lock_b]
    return out_u8


def _erase_paper_banner(
    roi_rgb: np.ndarray,
    txt_b: np.ndarray,
    obj_b: np.ndarray,
    max_side: int = 768,
    max_passes: int = 2,
    photo_lock: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """종이 리본/카드/하단 배너 전용 텍스트 제거.

    - 이중 팽창 제거(`dilate_ksize=5` + 최대 `3x3` 단일 미세 패딩)
    - 매트/미세질감(`detrended_std_L <= 14.0 and hf_std <= 6.5`): 분기 A (LaMa 0회, 4단계 멀티스케일 NC + 1차 평면 + 실측 그레인)
    - 고복잡도 질감: 단일 Boundary-Isolated LaMa (최대 1회) + Gate 2(`verify_surface_fidelity`) FAIL 시 광학 롤백.
    """
    h, w = roi_rgb.shape[:2]
    photo_lock_b = _to_bool_mask(photo_lock, (h, w)) if photo_lock is not None else np.zeros((h, w), dtype=bool)
    m_inner = _erode_bool(obj_b, 5) & (~photo_lock_b)
    if int(m_inner.sum()) < 32:
        m_inner = _erode_bool(obj_b, 3) & (~photo_lock_b)

    # 이중 팽창 제거: Stroke-Aware 정밀 마스킹(5x5) + 3x3 미세 패딩으로 글자 사이 원본 질감 100% 보존
    m_stroke = _refine_text_mask_to_strokes(roi_rgb, txt_b, m_inner, dilate_ksize=5)
    m_txt = _absorb_adjacent_dark_ink(
        roi_rgb,
        m_stroke,
        m_inner,
        search_ksize=5,
        delta_l_thresh=20.0,
        lock_mask_bool=photo_lock_b,
    )
    m_inpaint = _dilate_bool(m_txt, 3) & m_inner
    if not m_inpaint.any():
        return roi_rgb.copy(), {
            "material": "paper_banner",
            "branch": "empty",
            "lama_calls": 0,
            "passes": 0,
            "text_px": int(txt_b.sum()),
            "inpaint_px": 0,
            "residual_before_pass2": 0,
            "residual_final": 0,
            "max_de_final": 0.0,
            "zero_residual_ok": True,
            "fidelity_ok": True,
            "gate2_rollback": False,
        }

    valid_ref = m_inner & (~_dilate_bool(m_inpaint, 3))
    if int(valid_ref.sum()) < 24:
        valid_ref = m_inner & (~m_inpaint)

    detrended_std_l, hf_std = _measure_surface_metrics_on_face(roi_rgb, valid_ref)

    # 분기 A: 매트/단색/미세질감 배너(예: s04 하단 배너) -> LaMa 0회, 4단계 멀티스케일 NC + 1차 평면 + 실측 그레인
    if detrended_std_l <= 14.0 and hf_std <= 6.5:
        res = _optical_matte_inpaint(roi_rgb, m_inpaint, m_inner, valid_ref, photo_lock_b, seed=307)
        passes = 1
        ver1 = verify_zero_residual(res, m_inpaint, valid_ref, de_floor=12.0, min_blob_px=8, orig_rgb=roi_rgb)
        res_before_p2 = int(ver1["residual_px"])
        ver_final = ver1
        if (not ver1["passed"]) and max_passes >= 2 and ver1["residual_mask"].any():
            m_p2 = (m_inpaint | _dilate_bool(ver1["residual_mask"], 5)) & m_inner
            valid_ref2 = m_inner & (~_dilate_bool(m_p2, 3))
            if int(valid_ref2.sum()) < 24:
                valid_ref2 = valid_ref
            res = _optical_matte_inpaint(roi_rgb, m_p2, m_inner, valid_ref2, photo_lock_b, seed=317)
            passes = 2
            ver_final = verify_zero_residual(res, m_p2, valid_ref2, de_floor=12.0, min_blob_px=8, orig_rgb=roi_rgb)
            valid_ref = valid_ref2

        res[~m_inner] = roi_rgb[~m_inner]
        res[photo_lock_b] = roi_rgb[photo_lock_b]
        fid = verify_surface_fidelity(res, roi_rgb, m_inpaint, valid_ref)
        return res, {
            "material": "paper_banner",
            "branch": "A_matte_optical",
            "lama_calls": 0,
            "passes": passes,
            "text_px": int(txt_b.sum()),
            "inpaint_px": int(m_inpaint.sum()),
            "residual_before_pass2": res_before_p2,
            "residual_final": int(ver_final["residual_px"]),
            "max_de_final": round(float(ver_final["max_de"]), 2),
            "zero_residual_ok": bool(ver_final["passed"]),
            "fidelity_ok": bool(fid["passed"]),
            "gate2_rollback": False,
        }

    # 고복잡도 종이 질감: 단일 패딩 + 최대 1회 Boundary-Isolated LaMa + Gate 2 FAIL 시 광학 롤백
    padded = _boundary_isolated_pad(roi_rgb, obj_b, seed_override=valid_ref)
    res_lama_pad = _call_lama_inpaint(padded, m_inpaint.astype(np.uint8) * 255, max_side=max_side, feather_ksize=5)
    blend1 = cv2.GaussianBlur(m_inpaint.astype(np.float32), (5, 5), 0)
    blend1 = np.where(m_inner, blend1, 0.0)[:, :, None]
    res_lama = np.clip(res_lama_pad.astype(np.float32) * blend1 + roi_rgb.astype(np.float32) * (1.0 - blend1), 0, 255).astype(np.uint8)
    res_lama = _restore_paper_grain(res_lama, roi_rgb, m_inpaint, valid_ref, seed=307)
    res_lama[~m_inner] = roi_rgb[~m_inner]
    res_lama[photo_lock_b] = roi_rgb[photo_lock_b]

    fid_lama = verify_surface_fidelity(res_lama, roi_rgb, m_inpaint, valid_ref)
    gate2_rollback = False
    if fid_lama["passed"]:
        res = res_lama
        fid_final = fid_lama
    else:
        # Gate 2 FAIL -> LaMa 결과 즉시 폐기 & 광학 멀티스케일 NC 결과로 롤백
        gate2_rollback = True
        res = _optical_matte_inpaint(roi_rgb, m_inpaint, m_inner, valid_ref, photo_lock_b, seed=331)
        res[~m_inner] = roi_rgb[~m_inner]
        res[photo_lock_b] = roi_rgb[photo_lock_b]
        fid_final = verify_surface_fidelity(res, roi_rgb, m_inpaint, valid_ref)

    ver_final = verify_zero_residual(res, m_inpaint, valid_ref, de_floor=12.0, min_blob_px=8, orig_rgb=roi_rgb)
    return res, {
        "material": "paper_banner",
        "branch": "C_complex_paper_rollback" if gate2_rollback else "C_complex_paper_lama",
        "lama_calls": 1,
        "passes": 1,
        "text_px": int(txt_b.sum()),
        "inpaint_px": int(m_inpaint.sum()),
        "residual_before_pass2": int(ver_final["residual_px"]),
        "residual_final": int(ver_final["residual_px"]),
        "max_de_final": round(float(ver_final["max_de"]), 2),
        "zero_residual_ok": bool(ver_final["passed"]),
        "fidelity_ok": bool(fid_final["passed"]),
        "gate2_rollback": gate2_rollback,
    }


def _extract_text_host_subsurface(
    roi_rgb: np.ndarray,
    obj_b: np.ndarray,
    txt_b: np.ndarray,
    photo_lock_b: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, bool]:
    """복합 재질(코르크+영수증, 바다+폴라로이드 여백 등)에서 텍스트 호스트 서브표면만 자동 격리한다.

    텍스트 인접 청정 링(`dilate 15 & ~dilate 5 & obj_b`)의 대표 Lab(`host_lab`) 대비
    `obj_b` 내 `ΔE > max(22.0, 3.5*host_mad)` 픽셀이 `>= 12%`이면 복합 재질로 판정하고,
    `ring` 인라이어 시드 기반 Lab(`ΔE <= max(18.0, 3.0*host_mad)`) + Sobel 장벽 8-연결
    `sub_surface`를 추출해 반환한다.
    """
    work_obj = (obj_b & (~photo_lock_b)) if (photo_lock_b is not None and photo_lock_b.any()) else obj_b
    txt_in = txt_b & work_obj
    if int(work_obj.sum()) < 100 or (not txt_in.any()):
        return work_obj.copy(), False

    ring = _dilate_bool(txt_in, 15) & (~_dilate_bool(txt_in, 5)) & work_obj
    if int(ring.sum()) < 24:
        ring = _dilate_bool(txt_in, 21) & (~_dilate_bool(txt_in, 3)) & work_obj
    if int(ring.sum()) < 20:
        return work_obj.copy(), False

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ring_labs = lab[ring]
    host_lab = np.median(ring_labs, axis=0)
    de_ring = np.linalg.norm(ring_labs - host_lab[None, :], axis=1)
    host_mad = float(1.4826 * np.median(np.abs(de_ring - float(np.median(de_ring)))))

    de_out_thresh = max(22.0, 3.5 * host_mad)
    de_all = np.linalg.norm(lab - host_lab[None, None, :], axis=2)

    obj_non_txt = work_obj & (~_dilate_bool(txt_in, 5))
    if int(obj_non_txt.sum()) < 40:
        obj_non_txt = work_obj
    outlier_ratio = float((de_all[obj_non_txt] > de_out_thresh).mean())
    if outlier_ratio < 0.12:
        return work_obj.copy(), False

    de_inlier_thresh = max(18.0, 3.0 * host_mad)
    ring_inliers = ring & (de_all <= de_inlier_thresh)
    if int(ring_inliers.sum()) < 16:
        ring_inliers = ring

    sobel_mag = _compute_sobel_magnitude(roi_rgb)
    ring_s90 = float(np.percentile(sobel_mag[ring_inliers], 90.0))
    sobel_barrier = max(35.0, ring_s90 * 2.2 + 12.0)

    # [v7.1] 저채도 밝은 종이(영수증 등) 호스트에서는 색도 일관성(Δab<=12, S<=48)이 유지되는 하단 자연 음영(-65<=ΔL<=30)을
    # color_inlier에 포함하고, 고채도 이질 재질(코르크/나무 프레임 S>48)만 outlier_like로 엄격 격리!
    hsv_sub = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    host_sat = float(np.median(hsv_sub[ring, 1]))
    is_low_sat_bright_host = bool(host_lab[0] >= 175.0 and host_sat <= 45.0)
    if is_low_sat_bright_host:
        d_l_sub = lab[:, :, 0] - host_lab[0]
        d_ab_sub = np.hypot(lab[:, :, 1] - host_lab[1], lab[:, :, 2] - host_lab[2])
        color_inlier = work_obj & (
            ((de_all <= min(de_inlier_thresh, 26.0)) & (hsv_sub[:, :, 1] <= 55.0))
            | ((d_l_sub >= -65.0) & (d_l_sub <= 30.0) & (d_ab_sub <= 12.0) & (hsv_sub[:, :, 1] <= 48.0))
        )
        outlier_px = obj_non_txt & (de_all > de_out_thresh) & ((hsv_sub[:, :, 1] > 52.0) | (d_ab_sub > 14.0))
    else:
        color_inlier = work_obj & (de_all <= de_inlier_thresh)
        outlier_px = obj_non_txt & (de_all > de_out_thresh)
    outlier_like = np.zeros_like(work_obj, dtype=bool)
    if int(outlier_px.sum()) >= 20:
        outlier_lab = np.median(lab[outlier_px], axis=0)
        # [v6.9] 단색 곡면 두루마리(s10_m02)의 부드러운 명도 음영 오판 차단:
        # 실제 복합 재질(코르크+영수증, 바다+폴라로이드)은 뚜렷한 색도차(Δab >= 10.0) 또는 선명한 재질 경계 존재
        dab_out_host = float(np.hypot(outlier_lab[1] - host_lab[1], outlier_lab[2] - host_lab[2]))
        out_border = _dilate_bool(outlier_px, 3) & (~outlier_px) & work_obj
        med_border_sobel = float(np.median(sobel_mag[out_border])) if int(out_border.sum()) >= 12 else 0.0
        if dab_out_host < 10.0 and med_border_sobel < 24.0:
            return work_obj.copy(), False
        de_outlier = np.linalg.norm(lab - outlier_lab[None, None, :], axis=2)
        if is_low_sat_bright_host:
            # 다색 이질 배경(나무 액자 + 주황 코르크 + 황동 압정 등)을 단일 중앙값뿐 아니라 고채도 ΔE 이탈 영역 전체로 격리
            raw_out = work_obj & (
                (de_outlier <= 18.0)
                | ((de_all > de_out_thresh) & (hsv_sub[:, :, 1] > 52.0))
            ) & (hsv_sub[:, :, 1] > 48.0)
        else:
            raw_out = work_obj & (de_outlier <= 18.0)
        # 텍스트 획 내부가 어두운 베벨/사진 색과 우연히 같아 구멍이 뚫리는 현상 원천 차단:
        # 연결 성분 중 비텍스트 외곽 비율 >= 60% & 면적 >= 50px인 실제 이질 재질 영역만 outlier_like로 확정!
        num_o, lbl_o, st_o, _ = cv2.connectedComponentsWithStats(raw_out.astype(np.uint8), connectivity=8)
        obj_outer_ring = work_obj & (~_erode_bool(work_obj, 9))
        for ol in range(1, num_o):
            oa = int(st_o[ol, cv2.CC_STAT_AREA])
            if oa < 50:
                continue
            comp_o = lbl_o == ol
            # [v8.1] 내부에 고립된 작은 미탐지 글자(예: Ren_S01 '황금')가 외곽 프레임과 우연히 색이 같아
            # outlier_like로 오인되어 work_face에서 구멍 뚫리는 현상 차단:
            # 외곽 경계(obj_outer_ring)에 닿거나 대형 면적(>= 3500px)인 실제 이질 재질만 outlier_like 확정!
            if oa < 3500 and (not (comp_o & obj_outer_ring).any()):
                continue
            outside_txt_ratio = int((comp_o & (~txt_in)).sum()) / float(max(1, oa))
            if outside_txt_ratio >= 0.60:
                outlier_like |= comp_o

    # txt_in 중 외곽 이질 재질(갈색 프레임/코르크/바다 등)에 걸친 픽셀은 절대 시드/확장 영역에 포함하지 않음
    txt_non_outlier = txt_in & (~outlier_like)
    grow_mask = (color_inlier & (sobel_mag <= sobel_barrier)) | ring_inliers | txt_non_outlier
    _, labels = cv2.connectedComponents(grow_mask.astype(np.uint8), connectivity=8)
    seed_labels = np.unique(labels[ring_inliers])
    seed_labels = seed_labels[seed_labels > 0]
    if seed_labels.size == 0:
        return work_obj.copy(), False

    sub_surface = np.isin(labels, seed_labels)
    sub_surface = ndimage.binary_fill_holes(sub_surface) & work_obj & (~outlier_like)
    sub_surface = (sub_surface | (_dilate_bool(sub_surface, 3) & color_inlier)) & work_obj & (~outlier_like)
    sub_surface = ndimage.binary_fill_holes(sub_surface) & work_obj & (~outlier_like)

    sub_clean = sub_surface & (~_dilate_bool(txt_in, 3))
    if int(sub_surface.sum()) < 80 or int(sub_clean.sum()) < 32:
        return work_obj.copy(), False

    return sub_surface, True


def _detect_dashed_divider_lock(
    roi_rgb: np.ndarray,
    surface_mask: np.ndarray,
    quad_info: Optional[dict[str, Any]] = None,
) -> np.ndarray:
    """[v7.1] 수평 및 기울어진 무채색 점선 구분선(예: 영수증 점선)을 정류 좌표계에서 위상 검출해 100% 잠금한다."""
    h, w = roi_rgb.shape[:2]
    empty = np.zeros((h, w), dtype=bool)
    if int(surface_mask.sum()) < 400:
        return empty

    # 1) quad_info 호모그래피 또는 minAreaRect 주각도로 수평 정류(rectification)
    m_fwd = None
    m_inv = None
    is_homog = False
    rw_c, rh_c = w, h

    if isinstance(quad_info, dict) and quad_info.get("homography_H") is not None and quad_info.get("canonical_wh") is not None:
        try:
            h_mat = np.asarray(quad_info["homography_H"], dtype=np.float64).reshape(3, 3)
            cw_q, ch_q = int(quad_info["canonical_wh"][0]), int(quad_info["canonical_wh"][1])
            if cw_q >= 40 and ch_q >= 40 and abs(float(np.linalg.det(h_mat))) > 1e-8:
                m_fwd = h_mat
                m_inv = np.linalg.inv(h_mat)
                rw_c, rh_c = cw_q, ch_q
                is_homog = True
        except Exception:
            is_homog = False

    if not is_homog:
        ys_s, xs_s = np.where(surface_mask)
        pts_s = np.stack([xs_s, ys_s], axis=1).astype(np.float32)
        (_, _), (mw, mh), ang = cv2.minAreaRect(pts_s)
        if mw < mh:
            ang += 90.0
        if ang > 45.0:
            ang -= 90.0
        elif ang < -45.0:
            ang += 90.0
        if abs(ang) >= 1.5:
            m_fwd = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(ang), 1.0)
            m_inv = cv2.invertAffineTransform(m_fwd)

    if is_homog and m_fwd is not None:
        w_rgb = cv2.warpPerspective(roi_rgb, m_fwd, (rw_c, rh_c), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w_sub = cv2.warpPerspective(surface_mask.astype(np.uint8) * 255, m_fwd, (rw_c, rh_c), flags=cv2.INTER_NEAREST, borderValue=0) > 127
    elif m_fwd is not None:
        w_rgb = cv2.warpAffine(roi_rgb, m_fwd, (rw_c, rh_c), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w_sub = cv2.warpAffine(surface_mask.astype(np.uint8) * 255, m_fwd, (rw_c, rh_c), flags=cv2.INTER_NEAREST, borderValue=0) > 127
    else:
        w_rgb = roi_rgb
        w_sub = surface_mask

    w_sub_er = _erode_bool(w_sub, 7)
    if int(w_sub_er.sum()) < 200:
        return empty

    w_lab = cv2.cvtColor(w_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    w_hsv = cv2.cvtColor(w_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    w_l = w_lab[:, :, 0]
    med_l_surf = float(np.median(w_l[w_sub_er]))
    k9 = _ellipse_kernel(9)
    if med_l_surf >= 95.0:
        dash_diff = cv2.morphologyEx(w_l, cv2.MORPH_CLOSE, k9) - w_l
    else:
        dash_diff = w_l - cv2.morphologyEx(w_l, cv2.MORPH_OPEN, k9)

    # 무채색(S <= 50) 저높이 대시 후보만 추출 (고채도 빨간 강조박스 S>65 자동 배제!)
    dash_cand = w_sub_er & (dash_diff > 14.0) & (w_hsv[:, :, 1] <= 50.0)
    if int(dash_cand.sum()) < 18:
        return empty

    num_d, _, st_d, cen_d = cv2.connectedComponentsWithStats(dash_cand.astype(np.uint8), connectivity=8)
    dashes: list[tuple[float, int, int, int, int]] = []  # (yc, x1, x2, h, area)
    for did in range(1, num_d):
        dx = int(st_d[did, cv2.CC_STAT_LEFT])
        dw = int(st_d[did, cv2.CC_STAT_WIDTH])
        dh = int(st_d[did, cv2.CC_STAT_HEIGHT])
        da = int(st_d[did, cv2.CC_STAT_AREA])
        if 1 <= dh <= 5 and 2 <= dw <= 24 and da >= 3 and (dw / float(max(1, dh))) >= 1.10:
            dashes.append((float(cen_d[did][1]), dx, dx + dw, dh, da))

    if len(dashes) < 6:
        return empty

    # y_center ±2.5px 행 클러스터링
    dashes.sort(key=lambda t: t[0])
    clusters: list[list[tuple[float, int, int, int, int]]] = []
    for d_item in dashes:
        if not clusters or abs(d_item[0] - float(np.mean([c[0] for c in clusters[-1]]))) > 2.8:
            clusters.append([d_item])
        else:
            clusters[-1].append(d_item)

    w_lock = np.zeros((rh_c, rw_c), dtype=np.uint8)
    for cl in clusters:
        if len(cl) < 6:
            continue
        cl_x = sorted(cl, key=lambda t: t[1])
        yc_i = int(round(float(np.median([t[0] for t in cl_x]))))
        if not (2 <= yc_i < rh_c - 2):
            continue
        row_xs = np.where(w_sub[yc_i])[0]
        if len(row_xs) < 40:
            continue
        surf_row_w = float(int(row_xs.max()) - int(row_xs.min()) + 1)
        u_min = cl_x[0][1]
        u_max = max(t[2] for t in cl_x)
        span_ratio = float(u_max - u_min) / max(1.0, surf_row_w)
        h_p85 = float(np.percentile([t[3] for t in cl_x], 85.0))
        gaps = [cl_x[k + 1][1] - cl_x[k][2] for k in range(len(cl_x) - 1) if cl_x[k + 1][1] >= cl_x[k][2]]
        med_gap = float(np.median(gaps)) if gaps else 0.0
        if span_ratio >= 0.45 and h_p85 <= 4.5 and 0.5 <= med_gap <= 15.0:
            w_lock[max(0, yc_i - 2) : min(rh_c, yc_i + 3), max(0, u_min - 2) : min(rw_c, u_max + 3)] = 255

    if int(w_lock.sum()) == 0:
        return empty

    if is_homog and m_inv is not None:
        roi_lock = cv2.warpPerspective(w_lock, m_inv, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 127
    elif m_inv is not None:
        roi_lock = cv2.warpAffine(w_lock, m_inv, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 127
    else:
        roi_lock = w_lock > 127

    # 고채도 유채색 잉크와 겹치는 픽셀은 잠금 제외
    roi_hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    return roi_lock & surface_mask & (roi_hsv[:, :, 1] <= 62.0)


def _erase_textured_3d(
    roi_rgb: np.ndarray,
    txt_b: np.ndarray,
    obj_b: np.ndarray,
    max_side: int = 768,
    max_passes: int = 2,
    photo_lock: Optional[np.ndarray] = None,
    quad_info: Optional[dict[str, Any]] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """콘크리트/매트/원목 타일 및 3D 소품 전용 3분기 텍스트 제거."""
    h, w = roi_rgb.shape[:2]
    photo_lock_b = _to_bool_mask(photo_lock, (h, w)) if photo_lock is not None else np.zeros((h, w), dtype=bool)

    # 3D 입체 타일의 하단 어두운 측면 베벨/그림자를 제외한 순수 상단면 마스크 추출 (quad_info 기울기 대응)
    top_face = _extract_top_face_mask(roi_rgb, obj_b, txt_b, quad_info=quad_info) & (~photo_lock_b)

    # [v7.1] 복합 재질 서브표면 자동 격리:
    # obj_b 기준으로 추출해 밝은 저채도 종이 영수증의 하단 음영과 빨간 L자(v_norm>=0.76)가 3D 베벨로 오절단되는 현상 차단!
    work_obj_sub = obj_b & (~photo_lock_b)
    sub_surface_full, is_composite_full = _extract_text_host_subsurface(roi_rgb, work_obj_sub, txt_b, photo_lock_b=photo_lock_b)
    sub_surface, is_composite = _extract_text_host_subsurface(roi_rgb, top_face, txt_b, photo_lock_b=photo_lock_b)
    if is_composite_full:
        hsv_chk_sub = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        lab_chk_sub = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        sub_clean_chk = sub_surface_full & (~_dilate_bool(txt_b, 3))
        if int(sub_clean_chk.sum()) >= 40:
            sub_med_l = float(np.median(lab_chk_sub[sub_clean_chk, 0]))
            sub_med_s = float(np.median(hsv_chk_sub[sub_clean_chk, 1]))
            if sub_med_l >= 175.0 and sub_med_s <= 45.0:
                top_face = sub_surface_full
                is_composite = True
            elif is_composite:
                clipped = top_face & sub_surface
                top_face = (
                    clipped
                    if (int(clipped.sum()) >= max(80, int(round(int(sub_surface.sum()) * 0.45))) and int((clipped & (~_dilate_bool(txt_b, 3))).sum()) >= 24)
                    else sub_surface
                )
    elif is_composite:
        clipped = top_face & sub_surface
        if (
            int(clipped.sum()) >= max(80, int(round(int(sub_surface.sum()) * 0.45)))
            and int((clipped & (~_dilate_bool(txt_b, 3))).sum()) >= 24
        ):
            top_face = clipped
        else:
            top_face = sub_surface

    # [v7.1] 수평/기울어진 무채색 점선 구분선 자동 검출 -> eff_photo_lock에 선제 잠금!
    div_lock = _detect_dashed_divider_lock(roi_rgb, top_face, quad_info=quad_info)
    eff_photo_lock = photo_lock_b | div_lock
    work_face = top_face & (~eff_photo_lock)
    if int(work_face.sum()) < 40:
        work_face = top_face

    m_inner = _erode_bool(work_face, 3)
    if int(m_inner.sum()) < 24:
        m_inner = work_face

    # [v8.1] 동일 수평 행 잘린 글자(`황금`, `체ㅌ`, `월1회` 등) 추적 흡수 (점선 구분선/외곽 베벨 장벽 엄수)
    _l_t3d = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)[:, :, 0]
    _bg_t3d = work_face & (~_dilate_bool(txt_b, 5))
    _med_l_t3d = float(np.median(_l_t3d[_bg_t3d])) if int(_bg_t3d.sum()) >= 24 else 140.0
    _txt_t3d_exp = _expand_clipped_line_chars(
        roi_rgb,
        txt_b & work_face,
        work_face,
        eff_photo_lock | (obj_b & (~top_face)),
        is_dark_ink=(_med_l_t3d >= 100.0),
    )

    # 이중 팽창 제거: Stroke-Aware 정밀 마스킹(dilate_ksize=5) + 3x3 단일 미세 패딩 (점선 구분선 100% 제외)
    m_stroke = _refine_text_mask_to_strokes(roi_rgb, _txt_t3d_exp & work_face, work_face, dilate_ksize=5)
    m_txt = _absorb_adjacent_dark_ink(
        roi_rgb,
        m_stroke,
        work_face,
        search_ksize=5,
        delta_l_thresh=20.0,
        lock_mask_bool=(eff_photo_lock | (obj_b & (~top_face))),
    )
    m_inpaint = _dilate_bool(m_txt, 3) & work_face
    if not m_inpaint.any():
        return roi_rgb.copy(), {
            "material": "textured_3d",
            "branch": "empty",
            "is_lama_forbidden": True,
            "is_composite_subsurface": bool(is_composite),
            "lama_calls": 0,
            "passes": 0,
            "text_px": int(txt_b.sum()),
            "inpaint_px": 0,
            "residual_before_pass2": 0,
            "residual_final": 0,
            "max_de_final": 0.0,
            "zero_residual_ok": True,
            "fidelity_ok": True,
            "gate2_rollback": False,
            "top_face_mask": top_face.copy(),
            "residual_mask": np.zeros((h, w), dtype=bool),
        }

    valid_ref = top_face & (~_dilate_bool(m_inpaint, 3))
    if int(valid_ref.sum()) < 24:
        valid_ref = top_face & (~m_inpaint)
    if int(valid_ref.sum()) < 16:
        valid_ref = top_face

    def _build_valid_core(ref_mask: np.ndarray, min_px: int = 40) -> np.ndarray:
        """외곽 10px 추가 침식 + 내부 코어 중앙 Lab 기준 인라이어 필터링으로 프레임/베벨 오염을 0% 봉인한다."""
        if int(ref_mask.sum()) < 16:
            return ref_mask
        eroded = _erode_bool(ref_mask, 10)
        if int(eroded.sum()) < min_px:
            eroded = _erode_bool(ref_mask, 5)
        if int(eroded.sum()) < min_px:
            eroded = ref_mask

        lab_f = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        # 가로로 긴 배너(w/h >= 3.5, 예: s04 하단 원목 배너)는 좌→우 조명 그라데이션이 크므로
        # 전역 중앙값 대신 1D 수평 L* 추세선 대비 잔차로 인라이어를 필터링해 좌측 음영 단차(2-tone)를 방지한다.
        if (w / float(max(1, h))) >= 3.5:
            ys_e, xs_e = np.where(eroded)
            l_e = lab_f[ys_e, xs_e, 0]
            x_norm_e = (xs_e.astype(np.float32) / float(max(1, w - 1))) * 2.0 - 1.0
            A_l = np.stack([np.ones_like(x_norm_e), x_norm_e], axis=1)
            coef_l, _, _, _ = np.linalg.lstsq(A_l, l_e, rcond=None)
            x_grid_n = (np.arange(w, dtype=np.float32) / float(max(1, w - 1))) * 2.0 - 1.0
            l_trend = (coef_l[0] + coef_l[1] * x_grid_n)[None, :]
            med_ab = np.median(lab_f[eroded][:, 1:3], axis=0)
            de_from_core = np.sqrt(
                (lab_f[:, :, 0] - l_trend) ** 2
                + (lab_f[:, :, 1] - med_ab[0]) ** 2
                + (lab_f[:, :, 2] - med_ab[1]) ** 2
            )
        else:
            med_core_lab = np.median(lab_f[eroded], axis=0)
            de_from_core = np.linalg.norm(lab_f - med_core_lab[None, None, :], axis=2)
        de_seed = de_from_core[eroded]
        mad_de = float(1.4826 * np.median(np.abs(de_seed - float(np.median(de_seed)))))
        de_tol = max(14.0, 2.8 * mad_de)

        core_inlier = eroded & (de_from_core <= de_tol)
        if int(core_inlier.sum()) >= min_px:
            return core_inlier
        # 점진 완화 폴백 1: 침식만 완화하고 Lab 인라이어 유지
        ref_inlier = ref_mask & (de_from_core <= de_tol)
        if int(ref_inlier.sum()) >= min_px:
            return ref_inlier
        # 점진 완화 폴백 2: 허용 오차 완화
        ref_inlier_wide = ref_mask & (de_from_core <= max(20.0, 4.0 * mad_de))
        if int(ref_inlier_wide.sum()) >= min_px:
            return ref_inlier_wide
        return eroded if int(eroded.sum()) >= min_px else ref_mask

    valid_core = _build_valid_core(valid_ref, min_px=40)

    detrended_std_l, hf_std = _measure_surface_metrics_on_face(roi_rgb, valid_core)

    # [v7.0] 방향성 원목 결 연속 그래프(s03_m01 등):
    # 매트 코어 단락으로 원목 결 계측을 생략하지 않고, hf_std >= 1.2이면 항상 Structure Tensor 이방성 계측!
    # 따뜻한 원목 색조(med_sat >= 42, a* >= 131, b* >= 138) + 방향성 결(A >= 0.24, lam1 >= 5.0)이면 분기 B 원목 결 전이!
    if hf_std < 1.2:
        anisotropy, theta_deg, lam1 = 0.0, 0.0, 0.0
    else:
        anisotropy, theta_deg, lam1 = _measure_structure_tensor_anisotropy(roi_rgb, valid_core)

    lab_vc = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)[valid_core]
    hsv_vc = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)[valid_core]
    vc_med_l = float(np.median(lab_vc[:, 0])) if lab_vc.size > 0 else 128.0
    vc_med_a = float(np.median(lab_vc[:, 1])) if lab_vc.size > 0 else 128.0
    vc_med_b = float(np.median(lab_vc[:, 2])) if lab_vc.size > 0 else 128.0
    vc_med_sat = float(np.median(hsv_vc[:, 1])) if hsv_vc.size > 0 else 0.0

    is_warm_wood_grain = bool(
        (not is_composite)
        and vc_med_sat >= 42.0
        and vc_med_a >= 131.0
        and vc_med_b >= 138.0
        and anisotropy >= 0.24
        and lam1 >= 5.0
    )
    is_clean_white_paper = bool(is_composite and vc_med_l >= 180.0 and vc_med_sat <= 45.0)
    is_matte_core = bool((not is_warm_wood_grain) and detrended_std_l <= 9.0 and hf_std <= 4.5)

    # [v7.1] 흰 종이 영수증(s10_m01) 내부: 고립 빨간 점선 코너(L자 잔해) 깔끔 정리 (기존 eff_photo_lock의 점선 잠금 유지!)
    if is_clean_white_paper:
        hsv_all = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        red_hi = top_face & (((hsv_all[:, :, 0] < 14) | (hsv_all[:, :, 0] > 166)) & (hsv_all[:, :, 1] > 65))
        red_in_txt = red_hi & _dilate_bool(m_inpaint, 5)
        if int(red_in_txt.sum()) >= 30:
            orphan_red = red_hi & _dilate_bool(m_inpaint, 65) & (~m_inpaint)
            if int(orphan_red.sum()) >= 10:
                m_inpaint = (m_inpaint | _dilate_bool(orphan_red, 7)) & work_face
                valid_ref = work_face & (~_dilate_bool(m_inpaint, 3))
                if int(valid_ref.sum()) < 24:
                    valid_ref = work_face & (~m_inpaint)
                valid_core = _build_valid_core(valid_ref, min_px=40)

    # 분기 B (방향성 원목 타일): Structure Tensor 이방성 A >= 0.35(일반) 또는 따뜻한 원목 결(A >= 0.24) -> LaMa 0회
    if is_warm_wood_grain or ((not is_matte_core) and anisotropy >= 0.35 and lam1 >= 12.0):
        res = _anisotropic_wood_inpaint(roi_rgb, m_inpaint, top_face, valid_ref, theta_deg, eff_photo_lock, seed=521)
        passes = 1
        honest_chk = (m_inpaint | (txt_b & top_face)) & (~eff_photo_lock)
        ver1 = verify_zero_residual(res, honest_chk, valid_ref, de_floor=12.0, min_blob_px=6, orig_rgb=roi_rgb)
        res_before_p2 = int(ver1["residual_px"])
        ver_final = ver1

        if (not ver1["passed"]) and max_passes >= 2 and ver1["residual_mask"].any():
            m_p2 = (m_inpaint | _dilate_bool(ver1["residual_mask"], 5)) & work_face
            valid_ref2 = work_face & (~_dilate_bool(m_p2, 3))
            if int(valid_ref2.sum()) < 24:
                valid_ref2 = valid_ref
            res = _anisotropic_wood_inpaint(roi_rgb, m_p2, top_face, valid_ref2, theta_deg, eff_photo_lock, seed=547)
            passes = 2
            ver_final = verify_zero_residual(res, (m_p2 | (txt_b & top_face)) & (~eff_photo_lock), valid_ref2, de_floor=12.0, min_blob_px=6, orig_rgb=roi_rgb)
            valid_ref = valid_ref2

        res[eff_photo_lock] = roi_rgb[eff_photo_lock]
        res[~obj_b] = roi_rgb[~obj_b]
        fid = verify_surface_fidelity(res, roi_rgb, m_inpaint, valid_ref)
        return res, {
            "material": "textured_3d",
            "branch": "B_anisotropic_wood",
            "is_lama_forbidden": True,
            "is_composite_subsurface": bool(is_composite),
            "anisotropy": round(anisotropy, 4),
            "grain_theta_deg": round(theta_deg, 1),
            "lama_calls": 0,
            "passes": passes,
            "text_px": int(txt_b.sum()),
            "inpaint_px": int(m_inpaint.sum()),
            "residual_before_pass2": res_before_p2,
            "residual_final": int(ver_final["residual_px"]),
            "max_de_final": round(float(ver_final["max_de"]), 2),
            "zero_residual_ok": bool(ver_final["passed"]),
            "fidelity_ok": bool(fid["passed"]),
            "gate2_rollback": False,
            "top_face_mask": top_face.copy(),
            "residual_mask": ver_final["residual_mask"].copy(),
        }

    # 분기 A (매트/단색/미세질감 타일·흰 종이 영수증): detrended_std_L <= 14.0 and hf_std <= 6.5 -> LaMa 0회
    if is_matte_core or is_clean_white_paper or (detrended_std_l <= 14.0 and hf_std <= 6.5):
        res = _optical_matte_inpaint(
            roi_rgb, m_inpaint, top_face, valid_core, eff_photo_lock, seed=509, clean_paper_mode=is_clean_white_paper
        )
        passes = 1
        honest_chk = (m_inpaint | (txt_b & top_face)) & (~eff_photo_lock)
        ver1 = verify_zero_residual(res, honest_chk, valid_ref, de_floor=12.0, min_blob_px=6, orig_rgb=roi_rgb)
        res_before_p2 = int(ver1["residual_px"])
        ver_final = ver1

        if (not ver1["passed"]) and max_passes >= 2 and ver1["residual_mask"].any():
            m_p2 = (m_inpaint | _dilate_bool(ver1["residual_mask"], 5)) & work_face
            valid_ref2 = work_face & (~_dilate_bool(m_p2, 3))
            if int(valid_ref2.sum()) < 24:
                valid_ref2 = valid_ref
            valid_core2 = _build_valid_core(valid_ref2, min_px=40)
            res = _optical_matte_inpaint(
                roi_rgb, m_p2, top_face, valid_core2, eff_photo_lock, seed=557, clean_paper_mode=is_clean_white_paper
            )
            passes = 2
            ver_final = verify_zero_residual(res, (m_p2 | (txt_b & top_face)) & (~eff_photo_lock), valid_ref2, de_floor=12.0, min_blob_px=6, orig_rgb=roi_rgb)
            valid_ref = valid_ref2
            valid_core = valid_core2

        res[eff_photo_lock] = roi_rgb[eff_photo_lock]
        res[~obj_b] = roi_rgb[~obj_b]
        fid = verify_surface_fidelity(res, roi_rgb, m_inpaint, valid_ref)
        return res, {
            "material": "textured_3d",
            "branch": "A_matte_optical",
            "is_lama_forbidden": True,
            "is_composite_subsurface": bool(is_composite),
            "detrended_std_L": round(detrended_std_l, 3),
            "hf_std": round(hf_std, 3),
            "lama_calls": 0,
            "passes": passes,
            "text_px": int(txt_b.sum()),
            "inpaint_px": int(m_inpaint.sum()),
            "residual_before_pass2": res_before_p2,
            "residual_final": int(ver_final["residual_px"]),
            "max_de_final": round(float(ver_final["max_de"]), 2),
            "zero_residual_ok": bool(ver_final["passed"]),
            "fidelity_ok": bool(fid["passed"]),
            "gate2_rollback": False,
            "top_face_mask": top_face.copy(),
            "residual_mask": ver_final["residual_mask"].copy(),
        }

    # 분기 C (비정형 고복잡도 3D): 단일 패딩 + 최대 1회 Boundary-Isolated LaMa -> Gate 2 FAIL 시 광학 롤백
    padded = _boundary_isolated_pad(roi_rgb, obj_b, seed_override=valid_core)
    res_lama_pad = _call_lama_inpaint(padded, m_inpaint.astype(np.uint8) * 255, max_side=max_side, feather_ksize=5)
    blend1 = cv2.GaussianBlur(m_inpaint.astype(np.float32), (5, 5), 0)
    blend1 = np.where(work_face, blend1, 0.0)[:, :, None]
    res_lama = np.clip(res_lama_pad.astype(np.float32) * blend1 + roi_rgb.astype(np.float32) * (1.0 - blend1), 0, 255).astype(np.uint8)
    res_lama[eff_photo_lock] = roi_rgb[eff_photo_lock]
    res_lama[~obj_b] = roi_rgb[~obj_b]

    fid_lama = verify_surface_fidelity(res_lama, roi_rgb, m_inpaint, valid_core)
    gate2_rollback = False
    if fid_lama["passed"]:
        res = res_lama
        fid_final = fid_lama
    else:
        # Gate 2 FAIL -> LaMa 결과 즉시 폐기하고 광학(이방성/멀티스케일 NC) 결과로 롤백!
        gate2_rollback = True
        if anisotropy >= 0.28 and lam1 >= 8.0:
            res = _anisotropic_wood_inpaint(roi_rgb, m_inpaint, top_face, valid_ref, theta_deg, eff_photo_lock, seed=577)
        else:
            res = _optical_matte_inpaint(roi_rgb, m_inpaint, top_face, valid_core, eff_photo_lock, seed=577)
        res[eff_photo_lock] = roi_rgb[eff_photo_lock]
        res[~obj_b] = roi_rgb[~obj_b]
        fid_final = verify_surface_fidelity(res, roi_rgb, m_inpaint, valid_core)

    ver_final = verify_zero_residual(res, m_inpaint, valid_ref, de_floor=12.0, min_blob_px=8, orig_rgb=roi_rgb)
    return res, {
        "material": "textured_3d",
        "branch": "C_complex_3d_rollback" if gate2_rollback else "C_complex_3d_lama",
        "is_lama_forbidden": False,
        "is_composite_subsurface": bool(is_composite),
        "anisotropy": round(anisotropy, 4),
        "detrended_std_L": round(detrended_std_l, 3),
        "hf_std": round(hf_std, 3),
        "lama_calls": 1,
        "passes": 1,
        "text_px": int(txt_b.sum()),
        "inpaint_px": int(m_inpaint.sum()),
        "residual_before_pass2": int(ver_final["residual_px"]),
        "residual_final": int(ver_final["residual_px"]),
        "max_de_final": round(float(ver_final["max_de"]), 2),
        "zero_residual_ok": bool(ver_final["passed"]),
        "fidelity_ok": bool(fid_final["passed"]),
        "gate2_rollback": gate2_rollback,
        "top_face_mask": top_face.copy(),
        "residual_mask": ver_final["residual_mask"].copy(),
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
            # [v8.1] 평탄/파스텔/무지개/어두운 배경 전용: 4스케일 광학 NC + 하모닉 경계 매칭으로 LaMa 회색 구름 0%!
            ref_ok = valid_ref & (~res_dil)
            if int(ref_ok.sum()) < 32:
                ref_ok = ~res_dil
            if int(ref_ok.sum()) >= 16:
                roi_f = roi.astype(np.float32)
                smooth_bg, _ = _multiscale_normalized_convolution(
                    roi_f,
                    ref_ok,
                    sigmas=(4.0, 10.0, 22.0, 48.0),
                    gamma_denom=0.18,
                    fallback_val=None,
                )
                smooth_bg = _harmonic_boundary_match(smooth_bg, roi_f, res_dil, ref_ok)
                sig_c = _measure_high_freq_std(roi, ref_ok, blur_sigma=2.5, min_std=0.25, max_std=3.2)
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
