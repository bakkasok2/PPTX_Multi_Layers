"""PPTX Magic Layer v6.0 — Stage 2 범용 레이어 추출기 + 4대 자가검증 품질게이트.

`docs/V6_UNIVERSAL_SLIDE_GRAPH_SPEC.md`의 개발 3(`universal_extractor.py`) 계약을 구현한다.

공개 API:
- `extract_universal_layers(img_rgb, understanding, texts, solid_text_mask, wm_mask, isnet_prob, fastsam_raw)`
  -> `(final_items, clean_bg_rgb, qa_report)`
- `is_fake_background_patch(img_rgb, region, global_ctx, solid_text_mask)`
  -> `(is_fake, diag_dict)`

순환 import 방지 규칙:
- `magic_layer`의 저수준 유틸(`_run_lama_inpaint`, `_run_birefnet_roi`, `_decontaminate_rgba_colors`)은
  반드시 함수 내부 지연(lazy) import로만 호출한다.
"""

from __future__ import annotations

import inspect
import logging
import math
from typing import Any, Optional

import cv2
import numpy as np
from scipy import ndimage

try:
    from src.text_eraser import (
        _build_border_lock_mask,
        _dilate_bool,
        _erode_bool,
        _generate_micro_grain,
        _measure_high_freq_std,
        _normalized_convolution,
        _to_bool_mask,
        erase_text_on_layer,
        erase_text_residual_on_bg,
        profile_surface_material,
        verify_zero_residual,
    )
except ImportError:
    from text_eraser import (
        _build_border_lock_mask,
        _dilate_bool,
        _erode_bool,
        _generate_micro_grain,
        _measure_high_freq_std,
        _normalized_convolution,
        _to_bool_mask,
        erase_text_on_layer,
        erase_text_residual_on_bg,
        profile_surface_material,
        verify_zero_residual,
    )

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lazy imports from magic_layer (순환 import 방지)
# ---------------------------------------------------------------------------

def _lazy_run_lama_inpaint(
    img_rgb: np.ndarray,
    mask_u8: np.ndarray,
    max_side: int = 1024,
    feather_ksize: int = 7,
) -> np.ndarray:
    try:
        from src.magic_layer import _run_lama_inpaint
    except ImportError:
        from magic_layer import _run_lama_inpaint
    return _run_lama_inpaint(img_rgb, mask_u8, max_side=max_side, feather_ksize=feather_ksize)


def _lazy_run_birefnet_roi(
    img_rgb: np.ndarray,
    roi_bbox: tuple[int, int, int, int],
) -> Optional[np.ndarray]:
    try:
        from src.magic_layer import _run_birefnet_roi
    except ImportError:
        from magic_layer import _run_birefnet_roi
    return _run_birefnet_roi(img_rgb, roi_bbox)


def _lazy_decontaminate_rgba_colors(
    roi_rgb: np.ndarray,
    alpha_f: np.ndarray,
    alpha_cut: float = 0.16,
) -> np.ndarray:
    try:
        from src.magic_layer import _decontaminate_rgba_colors
    except ImportError:
        from magic_layer import _decontaminate_rgba_colors
    return _decontaminate_rgba_colors(roi_rgb, alpha_f, alpha_cut=alpha_cut)


# ---------------------------------------------------------------------------
# 공통 기하/알파/디컨태미네이션 유틸리티
# ---------------------------------------------------------------------------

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


def _region_mask_to_u8(region: dict[str, Any], shape_hw: tuple[int, int]) -> np.ndarray:
    """region 딕셔너리에서 (H, W) uint8 (0/255) 마스크를 안전하게 추출한다."""
    h, w = shape_hw
    raw = region.get("mask")
    if isinstance(raw, np.ndarray) and raw.size > 0:
        m_b = _to_bool_mask(raw, (h, w))
        return m_b.astype(np.uint8) * 255

    bbox = region.get("bbox")
    out = np.zeros((h, w), dtype=np.uint8)
    if bbox and len(bbox) == 4:
        x, y, bw, bh = [int(round(v)) for v in bbox]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w, x + max(1, bw))
        y2 = min(h, y + max(1, bh))
        if x2 > x1 and y2 > y1:
            out[y1:y2, x1:x2] = 255
    return out


def _compute_padded_roi(
    mask_b: np.ndarray,
    shape_hw: tuple[int, int],
    pad: int = 24,
) -> Optional[tuple[int, int, int, int]]:
    h, w = shape_hw
    ys, xs = np.where(mask_b)
    if len(xs) == 0:
        return None
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w, int(xs.max()) + pad + 1)
    y2 = min(h, int(ys.max()) + pad + 1)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _median_decontaminate_rgba(
    roi_rgb: np.ndarray,
    alpha_f: np.ndarray,
    alpha_cut: float = 0.14,
) -> np.ndarray:
    """Median 기반 Foreground Color Decontamination (가죽 할로/어두운 외곽 찌꺼기 0%).

    1) `alpha_cut` 미만 저알파 배경 털을 깔끔히 컷오프하고 1~2px 소프트 AA 램프를 유지한다.
    2) 확정 전경(`alpha >= 0.90`)에서 최근접 순수 전경색 `F_nearest`를 EDT로 확산하되,
       확정 전경의 3x3 미디언 필터 색을 사용해 경계 오염 픽셀이 복사되는 것을 차단한다.
    3) 확정 배경(`alpha <= 0.06`)의 로컬 Median 배경색 `B_med`를 추정해 반투명 경계에서
       `F_unmix = (I - (1 - a) * B_med) / max(a, 0.25)` 후 `F_nearest`와 가중 블렌딩한다.
    """
    a = np.clip(alpha_f.astype(np.float32), 0.0, 1.0)
    a = np.where(
        a < alpha_cut,
        0.0,
        np.where(a > 0.96, 1.0, (a - alpha_cut) / max(1e-4, 0.96 - alpha_cut)),
    )
    a = np.clip(a, 0.0, 1.0)

    rgb_f = roi_rgb.astype(np.float32)
    sure_fg = a >= 0.90
    sure_bg = a <= 0.06
    semi = (a > 0.01) & (a < 0.96)

    if int(sure_fg.sum()) < 16 or int(sure_bg.sum()) < 16 or not semi.any():
        return _lazy_decontaminate_rgba_colors(roi_rgb, a, alpha_cut=0.05)

    # 확정 전경 내부에 살짝 침식된 코어가 충분하면 코어에서 색을 추출해 외곽 오염 0% 보장
    fg_core = _erode_bool(sure_fg, 3)
    if int(fg_core.sum()) < 16:
        fg_core = sure_fg

    # Median 필터로 전경/배경 노이즈·스파이크 제거
    med_rgb = cv2.medianBlur(roi_rgb, 3).astype(np.float32)

    _, fg_idx = ndimage.distance_transform_edt(~fg_core, return_indices=True)
    f_nearest = med_rgb[fg_idx[0], fg_idx[1]]

    # 배경색은 로컬 EDT + 5x5 Median으로 대표 배경색(가죽/어두운 배경)을 강건 추정
    _, bg_idx = ndimage.distance_transform_edt(~sure_bg, return_indices=True)
    bg_spread = roi_rgb[bg_idx[0], bg_idx[1]]
    b_local = cv2.medianBlur(bg_spread, 5).astype(np.float32)

    a3 = a[:, :, None]
    f_unmix = np.clip((rgb_f - (1.0 - a3) * b_local) / np.maximum(a3, 0.25), 0.0, 255.0)
    # 알파가 낮을수록 순수 전경색(f_nearest) 비중을 높여 할로 0px 달성
    w_unmix = np.clip((a3 - 0.15) / 0.85, 0.0, 1.0)
    f_clean = w_unmix * f_unmix + (1.0 - w_unmix) * f_nearest
    clean_rgb = np.where(semi[:, :, None], f_clean, rgb_f)

    # 투명 영역(a == 0) RGB도 최근접 전경색으로 채워 리사이즈/PPT 렌더링 시 검은/흰 프리멀티 테두리 방지
    clean_rgb = np.where((a <= 0.01)[:, :, None], f_nearest, clean_rgb)

    rgba = np.zeros((roi_rgb.shape[0], roi_rgb.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(clean_rgb, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip(a * 255.0, 0, 255).astype(np.uint8)
    return rgba


def _build_region_text_mask(
    shape_hw: tuple[int, int],
    region: dict[str, Any],
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    wm_mask: Optional[np.ndarray],
    only_bound_texts: bool = False,
) -> np.ndarray:
    """특정 region에 적용할 텍스트(+워터마크) 마스크를 생성한다.

    `only_bound_texts=True` (예: EMBEDDED_PANEL 내부 도표 보호)이고 `region["text_indices"]`가
    제공되면 해당 텍스트 bbox 내부의 `solid_text_mask`만 국소 선택한다.
    """
    h, w = shape_hw
    solid_b = _to_bool_mask(solid_text_mask, (h, w))
    wm_b = _to_bool_mask(wm_mask, (h, w))

    text_indices = region.get("text_indices") or []
    if only_bound_texts and text_indices and texts:
        bound_box_mask = np.zeros((h, w), dtype=bool)
        for idx in text_indices:
            if not isinstance(idx, int) or idx < 0 or idx >= len(texts):
                continue
            t = texts[idx]
            tb = t.get("bbox") or t.get("box")
            if tb and len(tb) == 4:
                tx, ty, tw, th = [int(round(v)) for v in tb]
                # [x, y, w, h] 형식 가정 (x2>x1, y2>y1 안전 클램핑)
                x1 = max(0, tx - 3)
                y1 = max(0, ty - 3)
                x2 = min(w, tx + max(1, tw) + 3)
                y2 = min(h, ty + max(1, th) + 3)
                if x2 > x1 and y2 > y1:
                    bound_box_mask[y1:y2, x1:x2] = True
        if bound_box_mask.any():
            local_txt = (solid_b & bound_box_mask) | (wm_b & bound_box_mask)
            if local_txt.any():
                return local_txt.astype(np.uint8) * 255
            return bound_box_mask.astype(np.uint8) * 255

    return (solid_b | wm_b).astype(np.uint8) * 255


def _get_ctx_attr(global_ctx: Any, attr: str, default: Any = None) -> Any:
    if global_ctx is None:
        return default
    if isinstance(global_ctx, dict):
        return global_ctx.get(attr, default)
    return getattr(global_ctx, attr, default)


def _estimate_local_bg_lab(
    img_rgb: np.ndarray,
    global_ctx: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """GlobalSceneContext에서 `(illum_lab, de_bg_map, bg_support_mask, noise_floor_de)`를 안전하게 꺼낸다.

    `global_ctx`가 누락된 경우에도 이미지 가장자리 기반 강건 폴백으로 동작한다.
    """
    h, w = img_rgb.shape[:2]
    illum_lab = _get_ctx_attr(global_ctx, "illum_lab")
    de_bg_map = _get_ctx_attr(global_ctx, "de_bg_map")
    bg_support = _get_ctx_attr(global_ctx, "bg_support_mask")
    noise_floor = _get_ctx_attr(global_ctx, "noise_floor_de")

    lab_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    if not isinstance(illum_lab, np.ndarray) or illum_lab.shape[:2] != (h, w):
        # 가장자리 8% 프레임의 중앙값으로 저주파 배경 LAB 폴백
        border = np.zeros((h, w), dtype=bool)
        bh = max(4, int(h * 0.08))
        bw = max(4, int(w * 0.08))
        border[:bh, :] = True
        border[-bh:, :] = True
        border[:, :bw] = True
        border[:, -bw:] = True
        med_lab = np.median(lab_img[border], axis=0).astype(np.float32)
        illum_lab = np.broadcast_to(med_lab[None, None, :], (h, w, 3)).copy()

    if not isinstance(de_bg_map, np.ndarray) or de_bg_map.shape[:2] != (h, w):
        de_bg_map = np.linalg.norm(lab_img - illum_lab, axis=2).astype(np.float32)

    if noise_floor is None:
        p30 = float(np.percentile(de_bg_map, 30))
        noise_floor = float(np.clip(max(3.5, p30 * 1.4), 3.5, 14.0))
    else:
        noise_floor = float(noise_floor)

    if not isinstance(bg_support, np.ndarray) or bg_support.shape[:2] != (h, w):
        bg_support = de_bg_map <= max(9.0, noise_floor * 1.6)
    else:
        bg_support = bg_support.astype(bool)

    return illum_lab, de_bg_map, bg_support, noise_floor


# ---------------------------------------------------------------------------
# Gate (d): 가짜 배경 패치 사전 검사
# ---------------------------------------------------------------------------

def is_fake_background_patch(
    img_rgb: np.ndarray,
    region: dict[str, Any],
    global_ctx: Any,
    solid_text_mask: Optional[np.ndarray] = None,
) -> tuple[bool, dict[str, Any]]:
    """Gate (d): 배경 텍스처 조각을 전경 카드로 오인한 가짜 패치 여부를 판정한다."""
    h, w = img_rgb.shape[:2]
    mask_u8 = _region_mask_to_u8(region, (h, w))
    mask_b = mask_u8 > 127
    area = int(mask_b.sum())
    if area < 64:
        return True, {"reason": "too_small", "area": area}

    kind = str(region.get("kind", ""))
    subtype = str(region.get("subtype", ""))
    strategy = str(region.get("extraction_strategy", ""))

    # 명시적 임베디드 패널이나 네트워크/파이프는 가짜 배경 패치 폐기 대상에서 보수적 예외 처리
    if kind == "EMBEDDED_PANEL" or strategy in ("rect_panel", "cc_network", "cc_pipe"):
        return False, {"reason": "structural_exempt", "area": area}

    _, de_bg_map, bg_support, noise_floor = _estimate_local_bg_lab(img_rgb, global_ctx)
    txt_b = _to_bool_mask(solid_text_mask, (h, w))

    bg_overlap = float((mask_b & bg_support).sum()) / float(area)
    mean_de = float(np.mean(de_bg_map[mask_b]))
    p90_de = float(np.percentile(de_bg_map[mask_b], 90))

    # 외곽 8px 테두리 링에 금테/프레임 등 고대비 경계가 있는지 확인
    rim = mask_b & (~_erode_bool(mask_b, 15))
    rim_p90_de = float(np.percentile(de_bg_map[rim], 90)) if int(rim.sum()) >= 16 else p90_de

    txt_indices = region.get("text_indices") or []
    txt_overlap_px = int((mask_b & txt_b).sum())
    has_meaningful_text = (len(txt_indices) > 0) or (txt_overlap_px >= max(40, int(area * 0.015)))

    # 가짜 배경 패치 판정 조건:
    # 1) 내부 픽셀 대부분(>=78%)이 배경 지지집합(bg_support)이고 평균 색차가 배경 노이즈 수준
    # 2) 외곽에 뚜렷한 프레임/금테 경계 신호(rim_p90_de >= 18)가 없음
    # 3) 텍스트도 호스팅하지 않음 (또는 is_dark_framed가 아님)
    has_frame_signal = bool(region.get("is_dark_framed", False)) or (rim_p90_de >= max(18.0, noise_floor * 2.6))
    de_limit = max(8.5, noise_floor * 1.45)

    is_fake = (
        (bg_overlap >= 0.78)
        and (mean_de <= de_limit)
        and (p90_de <= de_limit * 1.55)
        and (not has_frame_signal)
        and (not has_meaningful_text)
    )

    # 아주 작은 무의미 배경 조각 (텍스트 없고 88% 이상 배경)
    if (not has_meaningful_text) and (not has_frame_signal) and bg_overlap >= 0.88 and mean_de <= max(10.5, noise_floor * 1.75):
        is_fake = True

    return is_fake, {
        "area": area,
        "bg_overlap": round(bg_overlap, 3),
        "mean_de_bg": round(mean_de, 2),
        "p90_de_bg": round(p90_de, 2),
        "rim_p90_de": round(rim_p90_de, 2),
        "has_frame_signal": has_frame_signal,
        "has_meaningful_text": has_meaningful_text,
        "subtype": subtype,
    }


# ---------------------------------------------------------------------------
# Gate (a) & Gate (c): 개체별 잔상 & 테두리 손상 폐쇄 루프 자가검증
# ---------------------------------------------------------------------------

def _run_object_qa_closed_loop(
    orig_roi_rgb: np.ndarray,
    cleaned_roi_rgb: np.ndarray,
    roi_obj_b: np.ndarray,
    roi_txt_b: np.ndarray,
    material_hint: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """개체별 Gate (a) residual_ink_ratio & Gate (c) border_damage_ratio 자가검증 및 1회 재보정."""
    profile = profile_surface_material(orig_roi_rgb, roi_txt_b, roi_obj_b, material_hint=material_hint)
    border_lock = _build_border_lock_mask(orig_roi_rgb, roi_obj_b, profile, txt_b=roi_txt_b)

    out_rgb = cleaned_roi_rgb.copy()

    # --- Gate (c): 테두리/구분선 손상 계측 및 100% 원본 복원 ---
    border_px = int(border_lock.sum())
    border_damage_before = 0.0
    border_repaired = False
    if border_px > 0:
        lab_orig = cv2.cvtColor(orig_roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_cur = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        de_border = np.linalg.norm(lab_orig - lab_cur, axis=2)
        damaged = border_lock & (de_border > 8.0)
        border_damage_before = float(damaged.sum()) / float(border_px)
        if border_damage_before > 0.005:
            out_rgb[border_lock] = orig_roi_rgb[border_lock]
            border_repaired = True

    border_damage_after = 0.0 if border_repaired else border_damage_before

    # --- Gate (a): 잔존 텍스트 잉크 비율 계측 및 1회 광학 재보정 ---
    m_editable = roi_obj_b & (~border_lock)
    txt_zone = roi_txt_b & m_editable
    res_ratio_before = 0.0
    res_ratio_after = 0.0
    res_repaired = False

    if int(txt_zone.sum()) >= 12 and int(m_editable.sum()) >= 40:
        check_zone = _dilate_bool(txt_zone, 5) & m_editable
        valid_ref = m_editable & (~_dilate_bool(check_zone, 5))
        if int(valid_ref.sum()) < 24:
            valid_ref = roi_obj_b & (~border_lock) & (~check_zone)

        ver = verify_zero_residual(out_rgb, check_zone, valid_ref, de_floor=11.5, min_blob_px=6)
        res_ratio_before = float(ver["residual_ratio"])
        res_ratio_after = res_ratio_before

        if (res_ratio_before > 0.015 or int(ver["residual_px"]) > 25) and ver["residual_mask"].any():
            fix_zone = _dilate_bool(ver["residual_mask"], 7) & m_editable
            ref_ok = valid_ref & (~fix_zone)
            if int(ref_ok.sum()) < 20:
                ref_ok = m_editable & (~fix_zone)
            if int(ref_ok.sum()) >= 16 and fix_zone.any():
                smooth_bg, _ = _normalized_convolution(out_rgb.astype(np.float32), ref_ok, sigma=12.0)
                sig_c = _measure_high_freq_std(orig_roi_rgb, ref_ok, blur_sigma=2.5, min_std=0.35, max_std=3.8)
                grain = _generate_micro_grain(out_rgb.shape[:2], sig_c, seed=809, soften=True)
                patch = np.clip(smooth_bg + grain, 0.0, 255.0)

                fb = cv2.GaussianBlur(fix_zone.astype(np.float32), (5, 5), 0)
                fb = np.where(_erode_bool(fix_zone, 3), 1.0, fb)
                fb[border_lock] = 0.0
                fb[~roi_obj_b] = 0.0
                fb3 = fb[:, :, None]

                out_rgb = np.clip(patch * fb3 + out_rgb.astype(np.float32) * (1.0 - fb3), 0, 255).astype(np.uint8)
                out_rgb[border_lock] = orig_roi_rgb[border_lock]
                out_rgb[~roi_obj_b] = orig_roi_rgb[~roi_obj_b]
                res_repaired = True

                ver2 = verify_zero_residual(out_rgb, check_zone, valid_ref, de_floor=11.5, min_blob_px=6)
                res_ratio_after = float(ver2["residual_ratio"])

    out_rgb[border_lock] = orig_roi_rgb[border_lock]
    out_rgb[~roi_obj_b] = orig_roi_rgb[~roi_obj_b]

    return out_rgb, {
        "gate_a_residual_before": round(res_ratio_before, 4),
        "gate_a_residual_after": round(res_ratio_after, 4),
        "gate_a_repaired": res_repaired,
        "gate_c_border_damage_before": round(border_damage_before, 4),
        "gate_c_border_damage_after": round(border_damage_after, 4),
        "gate_c_repaired": border_repaired,
        "border_lock_px": border_px,
    }


# ---------------------------------------------------------------------------
# 6대 전략별 정밀 레이어 추출기
# ---------------------------------------------------------------------------

def _extract_rect_panel(
    img_rgb: np.ndarray,
    region: dict[str, Any],
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
) -> Optional[tuple[np.ndarray, tuple[int, int], np.ndarray, dict[str, Any]]]:
    """`rect_panel` (EMBEDDED_PANEL): 크림색/밝은 다이어그램 박스를 1px AA 직사각 RGBA로 추출.

    내부 도표/차트를 100% 무손상 보존하며, 텍스트 겹침이 있을 때만 해당 영역을 국소 광학 소거한다.
    """
    h, w = img_rgb.shape[:2]
    mask_u8 = _region_mask_to_u8(region, (h, w))
    mask_b = mask_u8 > 127
    ys, xs = np.where(mask_b)
    if len(xs) < 16:
        return None

    # 깔끔한 직사각형 영역 구성
    bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    pad = 6
    rx1, ry1 = max(0, bx1 - pad), max(0, by1 - pad)
    rx2, ry2 = min(w, bx2 + pad), min(h, by2 + pad)

    roi_rgb = img_rgb[ry1:ry2, rx1:rx2].copy()
    rh, rw = roi_rgb.shape[:2]

    rect_b = np.zeros((rh, rw), dtype=bool)
    rect_b[by1 - ry1 : by2 - ry1, bx1 - rx1 : bx2 - rx1] = True
    rect_u8 = rect_b.astype(np.uint8) * 255

    # 패널 내부에 겹친 텍스트만 국소 소거 (바인딩된 텍스트 우선)
    full_txt_u8 = _build_region_text_mask((h, w), region, texts, solid_text_mask, wm_mask, only_bound_texts=True)
    roi_txt_u8 = full_txt_u8[ry1:ry2, rx1:rx2]
    roi_txt_b = (roi_txt_u8 > 127) & rect_b

    mat_hint = str(region.get("material_hint") or "smooth_solid")
    cleaned_rgb = roi_rgb.copy()
    qa_info: dict[str, Any] = {
        "gate_a_residual_before": 0.0,
        "gate_a_residual_after": 0.0,
        "gate_a_repaired": False,
        "gate_c_border_damage_before": 0.0,
        "gate_c_border_damage_after": 0.0,
        "gate_c_repaired": False,
        "border_lock_px": 0,
    }
    if int(roi_txt_b.sum()) >= 12:
        cleaned_rgb, _ = erase_text_on_layer(
            roi_rgb,
            roi_txt_u8,
            rect_u8,
            material_type=mat_hint,
            max_side=768,
            max_passes=2,
        )
        cleaned_rgb, qa_info = _run_object_qa_closed_loop(roi_rgb, cleaned_rgb, rect_b, roi_txt_b, mat_hint)

    # 1px 안티앨리어싱 직사각 알파
    alpha_f = cv2.GaussianBlur(rect_b.astype(np.float32), (3, 3), 0.45)
    alpha_f[rect_b & _erode_bool(rect_b, 3)] = 1.0
    rgba = np.zeros((rh, rw, 4), dtype=np.uint8)
    rgba[:, :, :3] = cleaned_rgb
    rgba[:, :, 3] = np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8)

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[by1:by2, bx1:bx2] = 255
    return rgba, (rx1, ry1), full_mask, qa_info


def _extract_rect_frame(
    img_rgb: np.ndarray,
    region: dict[str, Any],
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
) -> Optional[tuple[np.ndarray, tuple[int, int], np.ndarray, dict[str, Any]]]:
    """`rect_frame` (framed): 닫힌 금테 프레임 카드 전체를 1개 RGBA로 추출 + 광학 소거.

    `smooth_dark_card` + `M_border_lock`으로 외곽 금테·모서리 장식·내부 구분선 100% 보호.
    """
    h, w = img_rgb.shape[:2]
    mask_u8 = _region_mask_to_u8(region, (h, w))
    mask_b = ndimage.binary_fill_holes(mask_u8 > 127)
    roi_box = _compute_padded_roi(mask_b, (h, w), pad=10)
    if roi_box is None:
        return None
    rx1, ry1, rx2, ry2 = roi_box

    roi_rgb = img_rgb[ry1:ry2, rx1:rx2].copy()
    roi_obj_b = mask_b[ry1:ry2, rx1:rx2].copy()
    roi_obj_u8 = roi_obj_b.astype(np.uint8) * 255

    full_txt_u8 = _build_region_text_mask((h, w), region, texts, solid_text_mask, wm_mask, only_bound_texts=False)
    roi_txt_u8 = full_txt_u8[ry1:ry2, rx1:rx2]
    roi_txt_b = (roi_txt_u8 > 127) & roi_obj_b

    mat_hint = str(region.get("material_hint") or "smooth_dark_card")
    cleaned_rgb = roi_rgb.copy()
    qa_info: dict[str, Any] = {
        "gate_a_residual_before": 0.0,
        "gate_a_residual_after": 0.0,
        "gate_a_repaired": False,
        "gate_c_border_damage_before": 0.0,
        "gate_c_border_damage_after": 0.0,
        "gate_c_repaired": False,
        "border_lock_px": 0,
    }
    if int(roi_txt_b.sum()) >= 8:
        cleaned_rgb, _ = erase_text_on_layer(
            roi_rgb,
            roi_txt_u8,
            roi_obj_u8,
            material_type=mat_hint,
            max_side=768,
            max_passes=2,
        )
        cleaned_rgb, qa_info = _run_object_qa_closed_loop(roi_rgb, cleaned_rgb, roi_obj_b, roi_txt_b, mat_hint)

    # 외곽 금테 100% 보존 + 1px 샤프 AA
    alpha_f = cv2.GaussianBlur(roi_obj_b.astype(np.float32), (3, 3), 0.45)
    alpha_f[_erode_bool(roi_obj_b, 3)] = 1.0
    rgba = _median_decontaminate_rgba(cleaned_rgb, alpha_f, alpha_cut=0.10)

    full_mask = mask_b.astype(np.uint8) * 255
    return rgba, (rx1, ry1), full_mask, qa_info


def _extract_smooth_plaque(
    img_rgb: np.ndarray,
    region: dict[str, Any],
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    global_ctx: Any,
) -> Optional[tuple[np.ndarray, tuple[int, int], np.ndarray, dict[str, Any]]]:
    """`smooth_plaque` (solid): 밝은 금색 명판/단색 배지를 어두운 배경 여백 없이 정밀 트리밍 후 광학 소거."""
    h, w = img_rgb.shape[:2]
    mask_u8 = _region_mask_to_u8(region, (h, w))
    mask_b = ndimage.binary_fill_holes(mask_u8 > 127)
    roi_box = _compute_padded_roi(mask_b, (h, w), pad=12)
    if roi_box is None:
        return None
    rx1, ry1, rx2, ry2 = roi_box

    roi_rgb = img_rgb[ry1:ry2, rx1:rx2].copy()
    roi_obj_b = mask_b[ry1:ry2, rx1:rx2].copy()

    # 어두운 배경 여백 정밀 트리밍: 최외곽 4px 띠 중 배경 지지집합/저색차 픽셀 제거
    _, de_bg_map, bg_support, noise_floor = _estimate_local_bg_lab(img_rgb, global_ctx)
    roi_de = de_bg_map[ry1:ry2, rx1:rx2]
    roi_bg_sup = bg_support[ry1:ry2, rx1:rx2]
    rim_outer = roi_obj_b & (~_erode_bool(roi_obj_b, 9))
    bg_leak = rim_outer & (roi_bg_sup | (roi_de < max(10.0, noise_floor * 1.5)))
    trimmed = roi_obj_b & (~bg_leak)
    if int(trimmed.sum()) >= int(roi_obj_b.sum()) * 0.65:
        # 최대 연결성분만 유지해 깔끔한 외곽선 확보
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(trimmed.astype(np.uint8), connectivity=8)
        if num_l > 1:
            best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            roi_obj_b = ndimage.binary_fill_holes(labels == best_lbl)

    roi_obj_u8 = roi_obj_b.astype(np.uint8) * 255
    full_txt_u8 = _build_region_text_mask((h, w), region, texts, solid_text_mask, wm_mask, only_bound_texts=False)
    roi_txt_u8 = full_txt_u8[ry1:ry2, rx1:rx2]
    roi_txt_b = (roi_txt_u8 > 127) & roi_obj_b

    mat_hint = str(region.get("material_hint") or "smooth_metallic")
    cleaned_rgb = roi_rgb.copy()
    qa_info: dict[str, Any] = {
        "gate_a_residual_before": 0.0,
        "gate_a_residual_after": 0.0,
        "gate_a_repaired": False,
        "gate_c_border_damage_before": 0.0,
        "gate_c_border_damage_after": 0.0,
        "gate_c_repaired": False,
        "border_lock_px": 0,
    }
    if int(roi_txt_b.sum()) >= 8:
        cleaned_rgb, _ = erase_text_on_layer(
            roi_rgb,
            roi_txt_u8,
            roi_obj_u8,
            material_type=mat_hint,
            max_side=768,
            max_passes=2,
        )
        cleaned_rgb, qa_info = _run_object_qa_closed_loop(roi_rgb, cleaned_rgb, roi_obj_b, roi_txt_b, mat_hint)

    alpha_f = cv2.GaussianBlur(roi_obj_b.astype(np.float32), (3, 3), 0.5)
    alpha_f[_erode_bool(roi_obj_b, 3)] = 1.0
    rgba = _median_decontaminate_rgba(cleaned_rgb, alpha_f, alpha_cut=0.14)

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[ry1:ry2, rx1:rx2] = roi_obj_u8
    return rgba, (rx1, ry1), full_mask, qa_info


def _extract_quad_shape(
    img_rgb: np.ndarray,
    region: dict[str, Any],
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    global_ctx: Any,
) -> Optional[tuple[np.ndarray, tuple[int, int], np.ndarray, dict[str, Any]]]:
    """`quad_shape`: 마름모·회전 사각형·원근 사변형 도형을 1px 등방성 AA 4변 폴리곤 알파로 정밀 추출한다."""
    h, w = img_rgb.shape[:2]
    quad_init_raw = region.get("quad_init")
    if quad_init_raw is None:
        return _extract_smooth_plaque(img_rgb, region, texts, solid_text_mask, wm_mask, global_ctx)

    try:
        quad_pts = np.asarray(quad_init_raw, dtype=np.float32).reshape(4, 2)
        if not np.all(np.isfinite(quad_pts)):
            return _extract_smooth_plaque(img_rgb, region, texts, solid_text_mask, wm_mask, global_ctx)
    except Exception:
        return _extract_smooth_plaque(img_rgb, region, texts, solid_text_mask, wm_mask, global_ctx)

    pad = 16
    rx1 = max(0, int(math.floor(float(quad_pts[:, 0].min()))) - pad)
    ry1 = max(0, int(math.floor(float(quad_pts[:, 1].min()))) - pad)
    rx2 = min(w, int(math.ceil(float(quad_pts[:, 0].max()))) + pad + 1)
    ry2 = min(h, int(math.ceil(float(quad_pts[:, 1].max()))) + pad + 1)
    if rx2 - rx1 < 8 or ry2 - ry1 < 8:
        return _extract_smooth_plaque(img_rgb, region, texts, solid_text_mask, wm_mask, global_ctx)

    roi_rgb = img_rgb[ry1:ry2, rx1:rx2].copy()
    roi_h, roi_w = roi_rgb.shape[:2]
    quad_local = quad_pts - np.array([[float(rx1), float(ry1)]], dtype=np.float32)

    full_txt_u8 = _build_region_text_mask(
        (h, w), region, texts, solid_text_mask, wm_mask, only_bound_texts=False
    )
    roi_txt_u8 = full_txt_u8[ry1:ry2, rx1:rx2]

    # ui_card_extractor 공개 함수 lazy import (순환 참조 방지)
    try:
        from src.ui_card_extractor import (
            _compute_edge_and_rim_maps,
            _draw_quad_rounded_rect_alpha,
            _trim_exterior_mat_fringe,
        )
    except ImportError:
        from ui_card_extractor import (
            _compute_edge_and_rim_maps,
            _draw_quad_rounded_rect_alpha,
            _trim_exterior_mat_fringe,
        )

    _snap_fn = None
    try:
        from src.ui_card_extractor import _snap_quad_edges_subpixel as _snap_fn
    except Exception:
        try:
            from ui_card_extractor import _snap_quad_edges_subpixel as _snap_fn
        except Exception:
            _snap_fn = None

    _est_r_fn = None
    try:
        from src.ui_card_extractor import _estimate_quad_corner_radius as _est_r_fn
    except Exception:
        try:
            from ui_card_extractor import _estimate_quad_corner_radius as _est_r_fn
        except Exception:
            _est_r_fn = None

    maps = _compute_edge_and_rim_maps(roi_rgb, roi_txt_u8)

    # 서브픽셀 4변 에지 스냅 (시그니처 유연 대응 + 안전 폴백)
    quad_snapped = quad_local.copy()
    if _snap_fn is not None:
        try:
            params = list(inspect.signature(_snap_fn).parameters.keys())
            if params and params[0] in ("img_rgb", "img", "rgb", "roi_rgb"):
                snap_res = _snap_fn(roi_rgb, maps, quad_local)
            else:
                snap_res = _snap_fn(maps, quad_local)
            cand_q = snap_res[0] if isinstance(snap_res, tuple) and len(snap_res) >= 1 else snap_res
            cand_arr = np.asarray(cand_q, dtype=np.float32).reshape(4, 2)
            if (
                np.all(np.isfinite(cand_arr))
                and float(cv2.contourArea(cand_arr)) >= 100.0
                and float(cand_arr[:, 0].min()) >= -4.0
                and float(cand_arr[:, 1].min()) >= -4.0
                and float(cand_arr[:, 0].max()) <= float(roi_w + 4)
                and float(cand_arr[:, 1].max()) <= float(roi_h + 4)
            ):
                quad_snapped = cand_arr
        except Exception:
            quad_snapped = quad_local.copy()

    # 정규 좌표계 크기 및 호모그래피 계산
    w_top = float(np.linalg.norm(quad_snapped[1] - quad_snapped[0]))
    w_bot = float(np.linalg.norm(quad_snapped[2] - quad_snapped[3]))
    h_left = float(np.linalg.norm(quad_snapped[3] - quad_snapped[0]))
    h_right = float(np.linalg.norm(quad_snapped[2] - quad_snapped[1]))
    wc = max(8, int(round(0.5 * (w_top + w_bot))))
    hc = max(8, int(round(0.5 * (h_left + h_right))))

    dst_rect = np.array(
        [[0.0, 0.0], [float(wc - 1), 0.0], [float(wc - 1), float(hc - 1)], [0.0, float(hc - 1)]],
        dtype=np.float32,
    )
    try:
        homography_H = cv2.getPerspectiveTransform(quad_snapped.astype(np.float32), dst_rect)
    except Exception:
        return _extract_smooth_plaque(img_rgb, region, texts, solid_text_mask, wm_mask, global_ctx)

    geom_type = str(region.get("geom_type") or "")
    if geom_type == "diamond":
        radius = 2.0
        if _est_r_fn is not None:
            try:
                radius = float(_est_r_fn(maps, homography_H, (wc, hc), min_r=0, max_r=12, default_r=2.0))
            except Exception:
                radius = 2.0
    else:
        radius = 6.0
        if _est_r_fn is not None:
            try:
                radius = float(_est_r_fn(maps, homography_H, (wc, hc), min_r=2, max_r=20, default_r=6.0))
            except Exception:
                radius = 6.0

    alpha_f, sdf_img = _draw_quad_rounded_rect_alpha(
        roi_h,
        roi_w,
        quad_snapped,
        homography_H,
        (wc, hc),
        radius,
        return_sdf=True,
    )
    alpha_f = _trim_exterior_mat_fringe(
        roi_rgb,
        maps,
        alpha_f,
        roi_txt_u8,
        sdf_img=sdf_img,
    )

    roi_obj_b = alpha_f >= 0.35
    if int(roi_obj_b.sum()) < 32:
        return _extract_smooth_plaque(img_rgb, region, texts, solid_text_mask, wm_mask, global_ctx)

    roi_obj_u8 = roi_obj_b.astype(np.uint8) * 255
    roi_txt_b = (roi_txt_u8 > 127) & roi_obj_b

    mat_hint = str(region.get("material_hint") or "smooth_solid")
    cleaned_rgb = roi_rgb.copy()
    qa_info: dict[str, Any] = {
        "gate_a_residual_before": 0.0,
        "gate_a_residual_after": 0.0,
        "gate_a_repaired": False,
        "gate_c_border_damage_before": 0.0,
        "gate_c_border_damage_after": 0.0,
        "gate_c_repaired": False,
        "border_lock_px": 0,
    }
    if int(roi_txt_b.sum()) >= 8:
        cleaned_rgb, _ = erase_text_on_layer(
            roi_rgb,
            roi_txt_u8,
            roi_obj_u8,
            material_type=mat_hint,
            max_side=768,
            max_passes=2,
        )
        cleaned_rgb, qa_info = _run_object_qa_closed_loop(
            roi_rgb, cleaned_rgb, roi_obj_b, roi_txt_b, mat_hint
        )

    rgba = _median_decontaminate_rgba(cleaned_rgb, alpha_f, alpha_cut=0.14)

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[ry1:ry2, rx1:rx2] = (rgba[:, :, 3] >= 60).astype(np.uint8) * 255
    return rgba, (rx1, ry1), full_mask, qa_info


def _extract_cc_network(
    img_rgb: np.ndarray,
    region: dict[str, Any],
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    global_ctx: Any,
) -> Optional[tuple[np.ndarray, tuple[int, int], np.ndarray, dict[str, Any]]]:
    """`cc_network` (hub_spoke_network): 원형 허브+스포크+연결선 전체를 1개 PNG로 추출.

    각 `sub_hubs` 내부만 순수 내부색 광학 보간(`connected_diagram`)으로 텍스트 제거하고,
    외곽은 Median 기반 Color Decontamination으로 가죽 할로/찌꺼기를 0%로 만든다.
    """
    h, w = img_rgb.shape[:2]
    mask_u8 = _region_mask_to_u8(region, (h, w))
    mask_b = mask_u8 > 127
    roi_box = _compute_padded_roi(mask_b, (h, w), pad=14)
    if roi_box is None:
        return None
    rx1, ry1, rx2, ry2 = roi_box

    roi_rgb = img_rgb[ry1:ry2, rx1:rx2].copy()
    roi_obj_b = mask_b[ry1:ry2, rx1:rx2].copy()

    # 얇은 연결선을 끊지 않으면서 외곽 배경 누수만 미세 정제
    _, de_bg_map, _, noise_floor = _estimate_local_bg_lab(img_rgb, global_ctx)
    roi_de = de_bg_map[ry1:ry2, rx1:rx2]

    full_txt_u8 = _build_region_text_mask((h, w), region, texts, solid_text_mask, wm_mask, only_bound_texts=False)
    roi_txt_u8 = full_txt_u8[ry1:ry2, rx1:rx2]

    cleaned_rgb = roi_rgb.copy()
    sub_hubs = region.get("sub_hubs") or []

    qa_acc: dict[str, Any] = {
        "gate_a_residual_before": 0.0,
        "gate_a_residual_after": 0.0,
        "gate_a_repaired": False,
        "gate_c_border_damage_before": 0.0,
        "gate_c_border_damage_after": 0.0,
        "gate_c_repaired": False,
        "border_lock_px": 0,
    }

    hub_processed = False
    if sub_hubs:
        for hub in sub_hubs:
            if not isinstance(hub, dict):
                continue
            hub_mask_full = np.zeros((h, w), dtype=bool)
            if isinstance(hub.get("mask"), np.ndarray) and hub["mask"].size > 0:
                hub_mask_full = _to_bool_mask(hub["mask"], (h, w))
            elif hub.get("bbox") and len(hub["bbox"]) == 4:
                hx, hy, hw, hh = [int(round(v)) for v in hub["bbox"]]
                cx, cy = hx + hw * 0.5, hy + hh * 0.5
                rx_h, ry_h = max(1.0, hw * 0.5), max(1.0, hh * 0.5)
                yy, xx = np.ogrid[:h, :w]
                hub_mask_full = (((xx - cx) / rx_h) ** 2 + ((yy - cy) / ry_h) ** 2) <= 1.0
            else:
                continue

            hub_roi_b = hub_mask_full[ry1:ry2, rx1:rx2] & roi_obj_b
            if int(hub_roi_b.sum()) < 48:
                continue

            # 허브 로컬 ROI만 잘라 순수 내부색 광학 보간 (외곽 테두리/스포크 100% 보호)
            hys, hxs = np.where(hub_roi_b)
            hx1, hy1 = max(0, int(hxs.min()) - 4), max(0, int(hys.min()) - 4)
            hx2, hy2 = min(roi_rgb.shape[1], int(hxs.max()) + 5), min(roi_rgb.shape[0], int(hys.max()) + 5)

            sub_rgb = cleaned_rgb[hy1:hy2, hx1:hx2].copy()
            sub_obj = hub_roi_b[hy1:hy2, hx1:hx2]
            sub_txt_u8 = roi_txt_u8[hy1:hy2, hx1:hx2]
            sub_txt_b = (sub_txt_u8 > 127) & sub_obj
            if int(sub_txt_b.sum()) < 6:
                continue

            sub_clean, _ = erase_text_on_layer(
                sub_rgb,
                sub_txt_u8,
                sub_obj.astype(np.uint8) * 255,
                material_type="connected_diagram",
                max_side=768,
                max_passes=2,
            )
            sub_clean, sub_qa = _run_object_qa_closed_loop(
                sub_rgb, sub_clean, sub_obj, sub_txt_b, "connected_diagram"
            )
            cleaned_rgb[hy1:hy2, hx1:hx2] = np.where(sub_obj[:, :, None], sub_clean, sub_rgb)
            hub_processed = True

            qa_acc["gate_a_residual_before"] = max(qa_acc["gate_a_residual_before"], sub_qa["gate_a_residual_before"])
            qa_acc["gate_a_residual_after"] = max(qa_acc["gate_a_residual_after"], sub_qa["gate_a_residual_after"])
            qa_acc["gate_a_repaired"] = qa_acc["gate_a_repaired"] or sub_qa["gate_a_repaired"]
            qa_acc["gate_c_border_damage_before"] = max(qa_acc["gate_c_border_damage_before"], sub_qa["gate_c_border_damage_before"])
            qa_acc["gate_c_border_damage_after"] = max(qa_acc["gate_c_border_damage_after"], sub_qa["gate_c_border_damage_after"])
            qa_acc["gate_c_repaired"] = qa_acc["gate_c_repaired"] or sub_qa["gate_c_repaired"]
            qa_acc["border_lock_px"] += int(sub_qa["border_lock_px"])

    if not hub_processed:
        roi_txt_b = (roi_txt_u8 > 127) & roi_obj_b
        if int(roi_txt_b.sum()) >= 8:
            cleaned_rgb, _ = erase_text_on_layer(
                roi_rgb,
                roi_txt_u8,
                roi_obj_b.astype(np.uint8) * 255,
                material_type="connected_diagram",
                max_side=768,
                max_passes=2,
            )
            cleaned_rgb, qa_acc = _run_object_qa_closed_loop(
                roi_rgb, cleaned_rgb, roi_obj_b, roi_txt_b, "connected_diagram"
            )

    # 알파 생성: 얇은 스포크 보존 + 외곽 저색차 배경 찌꺼기 제거 + Median Color Decontamination
    edge_bg_junk = roi_obj_b & (~_erode_bool(roi_obj_b, 3)) & (roi_de < max(6.5, noise_floor * 1.15))
    clean_mask_b = roi_obj_b & (~edge_bg_junk)
    if int(clean_mask_b.sum()) < int(roi_obj_b.sum()) * 0.7:
        clean_mask_b = roi_obj_b

    alpha_f = cv2.GaussianBlur(clean_mask_b.astype(np.float32), (3, 3), 0.55)
    alpha_f[clean_mask_b] = np.maximum(alpha_f[clean_mask_b], 0.92)
    rgba = _median_decontaminate_rgba(cleaned_rgb, alpha_f, alpha_cut=0.14)

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[ry1:ry2, rx1:rx2] = clean_mask_b.astype(np.uint8) * 255
    return rgba, (rx1, ry1), full_mask, qa_acc


def _extract_cc_pipe(
    img_rgb: np.ndarray,
    region: dict[str, Any],
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    global_ctx: Any,
) -> Optional[tuple[np.ndarray, tuple[int, int], np.ndarray, dict[str, Any]]]:
    """`cc_pipe` (continuous_pipe): 끊김 없는 단일 파이프 PNG 추출.

    BiRefNet ROI + 인스턴스 게이팅(실패 시 정밀 고대비 알파 폴백) + Median Color Decontamination.
    """
    h, w = img_rgb.shape[:2]
    mask_u8 = _region_mask_to_u8(region, (h, w))
    mask_b = mask_u8 > 127
    roi_box = _compute_padded_roi(mask_b, (h, w), pad=20)
    if roi_box is None:
        return None
    rx1, ry1, rx2, ry2 = roi_box

    roi_rgb = img_rgb[ry1:ry2, rx1:rx2].copy()
    roi_obj_b = mask_b[ry1:ry2, rx1:rx2].copy()

    # BiRefNet ROI + 인스턴스 게이팅
    biref = _lazy_run_birefnet_roi(img_rgb, (rx1, ry1, rx2, ry2))
    gate_allow = _dilate_bool(roi_obj_b, 11)
    core_guard = _erode_bool(roi_obj_b, 3)

    if biref is not None and biref.shape == roi_obj_b.shape:
        gated = np.where(gate_allow, biref, 0.0).astype(np.float32)
        # 파이프가 중간에 끊어지지 않도록 core_guard 내부는 최소 0.90 보장
        if int((gated > 0.4).sum()) >= int(roi_obj_b.sum()) * 0.45:
            alpha_f = np.where(core_guard, np.maximum(gated, 0.90), gated)
        else:
            alpha_f = cv2.GaussianBlur(roi_obj_b.astype(np.float32), (3, 3), 0.55)
    else:
        # 정밀 고대비 알파 폴백
        _, de_bg_map, _, noise_floor = _estimate_local_bg_lab(img_rgb, global_ctx)
        roi_de = de_bg_map[ry1:ry2, rx1:rx2]
        de_alpha = np.clip((roi_de - noise_floor * 0.9) / max(8.0, noise_floor * 1.6), 0.0, 1.0)
        soft_m = cv2.GaussianBlur(roi_obj_b.astype(np.float32), (3, 3), 0.55)
        alpha_f = np.where(core_guard, np.maximum(soft_m, 0.94), np.where(gate_allow, np.minimum(soft_m, de_alpha * 1.15), 0.0))

    final_obj_b = alpha_f >= 0.35
    if int(final_obj_b.sum()) < 24:
        final_obj_b = roi_obj_b
        alpha_f = cv2.GaussianBlur(roi_obj_b.astype(np.float32), (3, 3), 0.55)

    full_txt_u8 = _build_region_text_mask((h, w), region, texts, solid_text_mask, wm_mask, only_bound_texts=False)
    roi_txt_u8 = full_txt_u8[ry1:ry2, rx1:rx2]
    roi_txt_b = (roi_txt_u8 > 127) & final_obj_b

    mat_hint = str(region.get("material_hint") or "smooth_metallic")
    cleaned_rgb = roi_rgb.copy()
    qa_info: dict[str, Any] = {
        "gate_a_residual_before": 0.0,
        "gate_a_residual_after": 0.0,
        "gate_a_repaired": False,
        "gate_c_border_damage_before": 0.0,
        "gate_c_border_damage_after": 0.0,
        "gate_c_repaired": False,
        "border_lock_px": 0,
    }
    if int(roi_txt_b.sum()) >= 8:
        cleaned_rgb, _ = erase_text_on_layer(
            roi_rgb,
            roi_txt_u8,
            final_obj_b.astype(np.uint8) * 255,
            material_type=mat_hint,
            max_side=768,
            max_passes=2,
        )
        cleaned_rgb, qa_info = _run_object_qa_closed_loop(roi_rgb, cleaned_rgb, final_obj_b, roi_txt_b, mat_hint)

    rgba = _median_decontaminate_rgba(cleaned_rgb, alpha_f, alpha_cut=0.14)
    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[ry1:ry2, rx1:rx2] = (rgba[:, :, 3] >= 60).astype(np.uint8) * 255
    return rgba, (rx1, ry1), full_mask, qa_info


def _extract_birefnet_prop(
    img_rgb: np.ndarray,
    region: dict[str, Any],
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    isnet_prob: Optional[np.ndarray],
) -> Optional[tuple[np.ndarray, tuple[int, int], np.ndarray, dict[str, Any]]]:
    """`birefnet_prop` (single_prop): 원형 코인/소품을 BiRefNet ROI 매팅 + Median Color Decontamination 추출."""
    h, w = img_rgb.shape[:2]
    mask_u8 = _region_mask_to_u8(region, (h, w))
    mask_b = mask_u8 > 127
    ys, xs = np.where(mask_b)
    if len(xs) < 16:
        return None
    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)
    pad = max(18, min(64, int(round(max(bw, bh) * 0.22))))
    roi_box = _compute_padded_roi(mask_b, (h, w), pad=pad)
    if roi_box is None:
        return None
    rx1, ry1, rx2, ry2 = roi_box

    roi_rgb = img_rgb[ry1:ry2, rx1:rx2].copy()
    roi_obj_b = mask_b[ry1:ry2, rx1:rx2].copy()
    gate_allow = _dilate_bool(roi_obj_b, 13)

    biref = _lazy_run_birefnet_roi(img_rgb, (rx1, ry1, rx2, ry2))
    alpha_f: Optional[np.ndarray] = None
    if biref is not None and biref.shape == roi_obj_b.shape:
        gated = np.where(gate_allow, biref, 0.0).astype(np.float32)
        if int((gated > 0.45).sum()) >= int(roi_obj_b.sum()) * 0.35:
            alpha_f = gated

    if alpha_f is None and isinstance(isnet_prob, np.ndarray) and isnet_prob.shape[:2] == (h, w):
        sub_isnet = np.where(gate_allow, isnet_prob[ry1:ry2, rx1:rx2], 0.0).astype(np.float32)
        if int((sub_isnet > 0.45).sum()) >= int(roi_obj_b.sum()) * 0.35:
            alpha_f = sub_isnet

    if alpha_f is None:
        alpha_f = cv2.GaussianBlur(roi_obj_b.astype(np.float32), (3, 3), 0.6)

    final_obj_b = alpha_f >= 0.35
    if int(final_obj_b.sum()) < 20:
        final_obj_b = roi_obj_b
        alpha_f = cv2.GaussianBlur(roi_obj_b.astype(np.float32), (3, 3), 0.55)

    full_txt_u8 = _build_region_text_mask((h, w), region, texts, solid_text_mask, wm_mask, only_bound_texts=False)
    roi_txt_u8 = full_txt_u8[ry1:ry2, rx1:rx2]
    roi_txt_b = (roi_txt_u8 > 127) & final_obj_b

    mat_hint = str(region.get("material_hint") or "auto")
    cleaned_rgb = roi_rgb.copy()
    qa_info: dict[str, Any] = {
        "gate_a_residual_before": 0.0,
        "gate_a_residual_after": 0.0,
        "gate_a_repaired": False,
        "gate_c_border_damage_before": 0.0,
        "gate_c_border_damage_after": 0.0,
        "gate_c_repaired": False,
        "border_lock_px": 0,
    }
    if int(roi_txt_b.sum()) >= 8:
        cleaned_rgb, _ = erase_text_on_layer(
            roi_rgb,
            roi_txt_u8,
            final_obj_b.astype(np.uint8) * 255,
            material_type=mat_hint,
            max_side=768,
            max_passes=2,
        )
        cleaned_rgb, qa_info = _run_object_qa_closed_loop(roi_rgb, cleaned_rgb, final_obj_b, roi_txt_b, mat_hint)

    rgba = _median_decontaminate_rgba(cleaned_rgb, alpha_f, alpha_cut=0.14)
    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[ry1:ry2, rx1:rx2] = (rgba[:, :, 3] >= 60).astype(np.uint8) * 255
    return rgba, (rx1, ry1), full_mask, qa_info


# ---------------------------------------------------------------------------
# 배경 복원 + Pre-Isolated Bright-Neighbor Canvas + Gate (b) White-Bleed 0%
# ---------------------------------------------------------------------------

def _reconstruct_clean_background(
    img_rgb: np.ndarray,
    fg_union_mask: np.ndarray,
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    understanding: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pre-Isolated Bright-Neighbor Canvas + M_bg_decor 보호 + Gate (b) White-Bleed 0% 배경 복원."""
    h, w = img_rgb.shape[:2]
    global_ctx = understanding.get("global_ctx")
    policy = understanding.get("bg_inpaint_policy") or {}

    dilation_px = max(3, int(policy.get("dilation_px", 11)))
    text_dilation_px = max(3, int(policy.get("text_dilation_px", 9)))
    directional_shadow = bool(policy.get("directional_shadow", False))
    preserve_bg_decor = bool(policy.get("preserve_bg_decor", True))
    anti_white_bleed = bool(policy.get("anti_white_bleed", True))

    illum_lab, _, bg_support, _ = _estimate_local_bg_lab(img_rgb, global_ctx)
    local_bg_l = illum_lab[:, :, 0]
    illum_rgb = cv2.cvtColor(np.clip(illum_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

    # M_bg_decor: 외곽 장식 테두리 + 내부 구분선 보호 마스크
    page_frame_raw = _get_ctx_attr(global_ctx, "page_frame_mask")
    decor_line_raw = _get_ctx_attr(global_ctx, "decor_line_mask")
    m_bg_decor = (
        _to_bool_mask(page_frame_raw, (h, w)) | _to_bool_mask(decor_line_raw, (h, w))
        if preserve_bg_decor
        else np.zeros((h, w), dtype=bool)
    )

    fg_b = fg_union_mask > 127
    txt_b = _to_bool_mask(solid_text_mask, (h, w))
    wm_b = _to_bool_mask(wm_mask, (h, w))

    # 전경 제거 마스크 구성
    fg_dil = _dilate_bool(fg_b, dilation_px * 2 + 1) if fg_b.any() else np.zeros((h, w), dtype=bool)
    if directional_shadow and fg_b.any():
        # 우하단 방향 캐스트 섀도우 흡수
        sh = np.zeros_like(fg_b)
        shift_px = min(14, max(6, dilation_px))
        sh[shift_px:, shift_px:] = fg_b[:-shift_px, :-shift_px]
        fg_dil |= _dilate_bool(sh, 9)

    txt_dil = _dilate_bool(txt_b | wm_b, text_dilation_px * 2 + 1) if (txt_b.any() or wm_b.any()) else np.zeros((h, w), dtype=bool)
    bg_remove_b = fg_dil | txt_dil

    # M_bg_decor 보호: 장식선 위 픽셀은 텍스트/전경 코어 직접 겹침을 제외하고 제거 마스크에서 제외
    decor_safe = m_bg_decor & (~(txt_b | wm_b))
    bg_remove_b = bg_remove_b & (~decor_safe)

    if not bg_remove_b.any():
        return img_rgb.copy(), {
            "before_ratio": 0.0,
            "after_ratio": 0.0,
            "repaired": False,
            "passed": True,
            "bright_neighbors_isolated_px": 0,
        }

    # --- Pre-Isolated Bright-Neighbor Canvas ---
    # bg_remove_mask 주변 35px 이내의 비-마스크 밝은 박스(예: 크림색 패널 등)가
    # LaMa 인페인팅 시 흰색 번짐을 유발하지 않도록 임시 캔버스에서만 로컬 배경색으로 임시 마스킹
    work_canvas = img_rgb.copy()
    bright_isolated_px = 0

    if anti_white_bleed:
        lab_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        near_ring_35 = _dilate_bool(bg_remove_b, 71) & (~bg_remove_b)
        bright_neighbors = near_ring_35 & ((lab_img[:, :, 0] - local_bg_l) > 22.0) & (~m_bg_decor)
        if bright_neighbors.any():
            bright_isolated_px = int(bright_neighbors.sum())
            ref_bg_valid = bg_support & (~bg_remove_b) & (~bright_neighbors)
            sig_bg = _measure_high_freq_std(img_rgb, ref_bg_valid, blur_sigma=2.5, min_std=0.35, max_std=3.8)
            bg_grain = _generate_micro_grain((h, w), sig_bg, seed=907, soften=True)
            fill_bg = np.clip(illum_rgb + bg_grain, 0.0, 255.0).astype(np.uint8)
            work_canvas[bright_neighbors] = fill_bg[bright_neighbors]

    # LaMa 배경 복원 실행 (임시 캔버스 기준)
    inpainted = _lazy_run_lama_inpaint(
        work_canvas,
        bg_remove_b.astype(np.uint8) * 255,
        max_side=1024,
        feather_ksize=9,
    )

    # bg_remove_mask 외부(임시 마스킹했던 밝은 이웃 포함)는 원본 복원, 내부만 소프트 블렌딩 적용
    blend_rm = cv2.GaussianBlur(bg_remove_b.astype(np.float32), (9, 9), 0)
    blend_rm[_erode_bool(bg_remove_b, 5)] = 1.0
    blend_rm[decor_safe] = 0.0
    blend_rm3 = blend_rm[:, :, None]
    clean_bg = np.clip(
        inpainted.astype(np.float32) * blend_rm3 + img_rgb.astype(np.float32) * (1.0 - blend_rm3),
        0,
        255,
    ).astype(np.uint8)

    # --- Gate (b) White-Bleed 사후 계측 & 폐쇄 루프 즉시 치환 ---
    lab_clean = cv2.cvtColor(clean_bg, cv2.COLOR_RGB2LAB).astype(np.float32)
    white_bleed = bg_remove_b & ((lab_clean[:, :, 0] - local_bg_l) > 24.0)
    rm_area = max(1, int(bg_remove_b.sum()))
    bleed_before = float(white_bleed.sum()) / float(rm_area)
    bleed_after = bleed_before
    bleed_repaired = False

    if bleed_before > 0.003 or int(white_bleed.sum()) >= 24:
        fix_zone = _dilate_bool(white_bleed, 9) & bg_remove_b & (~decor_safe)
        ref_valid = bg_support & (~bg_remove_b) & (~m_bg_decor)
        if int(ref_valid.sum()) < 64:
            ref_valid = (~bg_remove_b) & (~m_bg_decor)
            if int(ref_valid.sum()) < 64:
                ref_valid = ~fix_zone

        if int(ref_valid.sum()) >= 32 and fix_zone.any():
            smooth_bg, _ = _normalized_convolution(clean_bg.astype(np.float32), ref_valid, sigma=18.0)
            # 광학 보간 결과도 지나치게 밝아지지 않도록 illum_rgb와 가중 혼합
            smooth_bg = 0.65 * smooth_bg + 0.35 * illum_rgb
            sig_bg = _measure_high_freq_std(img_rgb, ref_valid, blur_sigma=2.5, min_std=0.35, max_std=4.2)
            grain = _generate_micro_grain((h, w), sig_bg, seed=919, soften=True)
            patch = np.clip(smooth_bg + grain, 0.0, 255.0)

            fb = cv2.GaussianBlur(fix_zone.astype(np.float32), (9, 9), 0)
            fb[white_bleed] = 1.0
            fb[_erode_bool(fix_zone, 5)] = 1.0
            fb[decor_safe] = 0.0
            fb3 = fb[:, :, None]
            clean_bg = np.clip(patch * fb3 + clean_bg.astype(np.float32) * (1.0 - fb3), 0, 255).astype(np.uint8)
            bleed_repaired = True

            lab_after = cv2.cvtColor(clean_bg, cv2.COLOR_RGB2LAB).astype(np.float32)
            white_bleed_after = bg_remove_b & ((lab_after[:, :, 0] - local_bg_l) > 24.0)
            bleed_after = float(white_bleed_after.sum()) / float(rm_area)

    # M_bg_decor 원본 100% 최종 복원
    if decor_safe.any():
        clean_bg[decor_safe] = img_rgb[decor_safe]

    # 배경 텍스트/워터마크 잔상 마무리 정화 (평탄/어두운 배경이면 prefer_optical=True로 LaMa 재번짐 차단!)
    caps = _get_ctx_attr(global_ctx, "capabilities") or {}
    prefer_opt = bool(caps.get("is_smooth_bg", False) or caps.get("is_dark_bg", False))
    if not prefer_opt:
        med_bg_l = float(np.median(local_bg_l))
        if med_bg_l < 65.0:
            prefer_opt = True

    clean_bg = erase_text_residual_on_bg(clean_bg, solid_text_mask, wm_mask, prefer_optical=prefer_opt)
    if decor_safe.any():
        clean_bg[decor_safe] = img_rgb[decor_safe]

    gate_b_report = {
        "before_ratio": round(bleed_before, 4),
        "after_ratio": round(bleed_after, 4),
        "repaired": bleed_repaired,
        "passed": bleed_after <= 0.005,
        "bright_neighbors_isolated_px": bright_isolated_px,
        "prefer_optical_residual": prefer_opt,
    }
    return clean_bg, gate_b_report


# ---------------------------------------------------------------------------
# 메인 엔트리포인트: extract_universal_layers
# ---------------------------------------------------------------------------

def extract_universal_layers(
    img_rgb: np.ndarray,
    understanding: dict[str, Any],
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    isnet_prob: Optional[np.ndarray],
    fastsam_raw: list[tuple[np.ndarray, float]],
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    """v6.0 범용 레이어 추출 + 4대 자동 자가검증 품질게이트 실행.

    Args:
        img_rgb: 원본 슬라이드 RGB uint8 (H, W, 3).
        understanding: `slide_reader.analyze_slide(...)` 반환 딕셔너리.
        texts: OCR 텍스트 메타 리스트.
        solid_text_mask: (H, W) uint8 텍스트 마스크.
        wm_mask: (H, W) uint8 워터마크 마스크.
        isnet_prob: (H, W) float32 IS-Net 확률맵 (또는 None).
        fastsam_raw: FastSAM 원본 마스크 리스트.

    Returns:
        `(final_items, clean_bg_rgb, qa_report)`:
        - `final_items`: `magic_layer.py` Step 6(RGBA 저장 & Z-order 발번)과 100% 호환되는 딕셔너리 리스트.
        - `clean_bg_rgb`: Pre-Isolated Bright-Neighbor + M_bg_decor 보호 + Gate (b) White-Bleed 0% 배경 RGB.
        - `qa_report`: 4대 품질 게이트(a: 잔상, b: 번짐, c: 테두리/에지, d: 가짜패치 차단) 계측 리포트.
    """
    _ = fastsam_raw  # 향후 확장 예약 (인터페이스 고정)
    h, w = img_rgb.shape[:2]
    global_ctx = understanding.get("global_ctx")
    regions = list(understanding.get("regions") or [])

    final_items: list[dict[str, Any]] = []
    fg_union_mask = np.zeros((h, w), dtype=np.uint8)

    rejected_fake_bg: list[dict[str, Any]] = []
    per_region_reports: list[dict[str, Any]] = []

    gate_a_checked = 0
    gate_a_repaired = 0
    gate_a_max_ratio = 0.0

    gate_c_checked = 0
    gate_c_repaired = 0
    gate_c_max_ratio = 0.0

    for idx, region in enumerate(regions):
        reg_id = str(region.get("id") or f"reg_{idx:02d}")
        strategy = str(region.get("extraction_strategy") or "birefnet_prop")
        subtype = str(region.get("subtype") or "single_prop")
        layer_tier = str(region.get("layer_tier") or "content_card")
        material_hint = str(region.get("material_hint") or "auto")

        # --- Gate (d): 가짜 배경 패치 사전 검사 ---
        is_fake, fake_diag = is_fake_background_patch(img_rgb, region, global_ctx, solid_text_mask)
        if is_fake:
            rejected_fake_bg.append({"id": reg_id, "strategy": strategy, **fake_diag})
            logger.debug("[v6 Gate d] 가짜 배경 패치 폐기: %s (%s)", reg_id, fake_diag)
            continue

        # --- 전략별 정밀 추출 ---
        extracted: Optional[tuple[np.ndarray, tuple[int, int], np.ndarray, dict[str, Any]]] = None
        if strategy == "rect_panel":
            extracted = _extract_rect_panel(img_rgb, region, texts, solid_text_mask, wm_mask)
        elif strategy == "rect_frame":
            extracted = _extract_rect_frame(img_rgb, region, texts, solid_text_mask, wm_mask)
        elif strategy == "smooth_plaque":
            extracted = _extract_smooth_plaque(img_rgb, region, texts, solid_text_mask, wm_mask, global_ctx)
        elif strategy == "quad_shape":
            extracted = _extract_quad_shape(img_rgb, region, texts, solid_text_mask, wm_mask, global_ctx)
        elif strategy == "cc_network":
            extracted = _extract_cc_network(img_rgb, region, texts, solid_text_mask, wm_mask, global_ctx)
        elif strategy == "cc_pipe":
            extracted = _extract_cc_pipe(img_rgb, region, texts, solid_text_mask, wm_mask, global_ctx)
        else:
            # 기본: birefnet_prop
            extracted = _extract_birefnet_prop(img_rgb, region, texts, solid_text_mask, wm_mask, isnet_prob)

        if extracted is None:
            continue

        rgba, origin, full_mask_u8, qa_info = extracted
        if int((rgba[:, :, 3] >= 30).sum()) < 32:
            continue

        # QA 통계 집계
        gate_a_checked += 1
        if qa_info.get("gate_a_repaired"):
            gate_a_repaired += 1
        gate_a_max_ratio = max(gate_a_max_ratio, float(qa_info.get("gate_a_residual_after", 0.0)))

        gate_c_checked += 1
        if qa_info.get("gate_c_repaired"):
            gate_c_repaired += 1
        gate_c_max_ratio = max(gate_c_max_ratio, float(qa_info.get("gate_c_border_damage_after", 0.0)))

        per_region_reports.append({
            "id": reg_id,
            "strategy": strategy,
            "subtype": subtype,
            "layer_tier": layer_tier,
            **qa_info,
        })

        fg_union_mask = np.maximum(fg_union_mask, full_mask_u8)

        # magic_layer.py Step 6 100% 호환 아이템 딕셔너리
        final_items.append({
            "mask": full_mask_u8,
            "layer_tier": layer_tier,
            "precomputed_rgba": rgba,
            "precomputed_origin": origin,
            "has_text_removed": True,
            "material_type": material_hint,
            "keep_thin": bool(region.get("keep_thin", strategy in ("cc_network", "cc_pipe"))),
            "is_dark_card": bool(region.get("is_dark_framed", False)),
            "region_id": reg_id,
            "extraction_strategy": strategy,
            "z_level": float(region.get("z_level", 0.0)),
        })

    # --- 배경 복원 + Gate (b) White-Bleed 0% 폐쇄 루프 ---
    clean_bg_rgb, gate_b_report = _reconstruct_clean_background(
        img_rgb,
        fg_union_mask,
        solid_text_mask,
        wm_mask,
        understanding,
    )

    qa_report: dict[str, Any] = {
        "version": "6.0",
        "total_regions_in": len(regions),
        "extracted_count": len(final_items),
        "gate_d_rejected_fake_bg": rejected_fake_bg,
        "gate_a_residual": {
            "checked": gate_a_checked,
            "repaired": gate_a_repaired,
            "max_residual_ratio": round(gate_a_max_ratio, 4),
            "passed": gate_a_max_ratio <= 0.02,
        },
        "gate_b_white_bleed": gate_b_report,
        "gate_c_border_damage": {
            "checked": gate_c_checked,
            "repaired": gate_c_repaired,
            "max_damage_ratio": round(gate_c_max_ratio, 4),
            "passed": gate_c_max_ratio <= 0.005,
        },
        "per_region": per_region_reports,
    }

    return final_items, clean_bg_rgb, qa_report
