"""PPTX Magic Layer v6.0 — Stage 0 전역 조명·배경·프레임 모델 (Global Scene Model).

슬라이드 전체의 물리적·시각적 맥락을 선제적으로 파악하여 Stage 1(slide_reader) 및
Stage 2(universal_extractor)에 조명 불변 맵, 배경 지지집합, 외곽 프레임/장식선 마스크,
9차원 연속 특징량, 5대 씬 프로파일, 물리 역량(capabilities)을 제공한다.

핵심 구성:
1. 1/4 다운샘플 고속 IRLS 저주파 조명장(I_LF): 3회 반복, sigma = 0.06 * min(H, W),
   Huber 재가중(delta=14.0) + 대형 전경 패널 오염 방지 보간.
2. 고주파 텍스처(sigma_HF), 원목 이방성(C_aniso), 상단 보케(B_bokeh) 정량화.
3. PAGE_FRAME(외곽 장식 테두리) 및 DECORATIVE_LINE(내부 구분선/밑줄) 선제 분리(L0 귀속).
4. 9차원 [0, 1] 연속 특징량 -> 5대 scene_profile 소프트 스코어링 -> 물리 capabilities 산출.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# =============================================================================
# 1. 고정 인터페이스 데이터클래스 (V6 Interface Lock)
# =============================================================================


@dataclass
class GlobalSceneContext:
    """Stage 0 전역 장면 분석 결과 컨텍스트."""

    # 픽셀 맵 (메모리 공유, JSON 직렬화 제외)
    illum_lab: np.ndarray          # (H, W, 3) float32 IRLS 저주파 조명장 I_LF
    de_bg_map: np.ndarray          # (H, W) float32 조명 불변 색차 ΔE_bg
    dl_bg_map: np.ndarray          # (H, W) float32 조명 불변 명도차 ΔL_bg
    bg_support_mask: np.ndarray    # (H, W) bool 강건 배경 지지집합 M_bg
    page_frame_mask: np.ndarray    # (H, W) uint8 외곽 장식 테두리 (L0 귀속)
    decor_line_mask: np.ndarray    # (H, W) uint8 내부 구분선/밑줄 (L0 귀속)
    noise_floor_de: float          # 동적 배경 노이즈 플로어 τ_noise

    # 직렬화 메타
    scene_profile: str             # flat_editorial | dark_infographic | book_spread | diorama_3d | hybrid_panel
    profile_scores: dict[str, float]
    feature_vector: dict[str, float]   # 9차원 [0, 1] 연속 특징량
    capabilities: dict[str, Any]       # allow_ambient_desk_props, has_cast_shadow, bg_dilate_radius_px, is_smooth_bg, is_dark_bg, bg_synthesis_mode
    bg_median_lab: list[float]         # [L, a, b]
    page_frame_bbox: list[int] | None
    decorative_lines: list[dict[str, Any]]

    def to_meta_dict(self) -> dict[str, Any]:
        """JSON 직렬화 가능한 메타 딕셔너리를 반환한다(대용량 ndarray 제외)."""
        return {
            "scene_profile": str(self.scene_profile),
            "profile_scores": {k: round(float(v), 4) for k, v in self.profile_scores.items()},
            "feature_vector": {k: round(float(v), 4) for k, v in self.feature_vector.items()},
            "capabilities": dict(self.capabilities),
            "bg_median_lab": [round(float(v), 2) for v in self.bg_median_lab],
            "noise_floor_de": round(float(self.noise_floor_de), 3),
            "page_frame_bbox": [int(v) for v in self.page_frame_bbox] if self.page_frame_bbox is not None else None,
            "page_frame_detected": self.page_frame_bbox is not None,
            "decorative_lines": list(self.decorative_lines),
            "decor_line_count": len(self.decorative_lines),
            "bg_support_ratio": round(float(self.bg_support_mask.mean()), 4),
        }


# =============================================================================
# 2. 내부 유틸리티
# =============================================================================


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


def _normalize_bool_mask(mask: np.ndarray | None, h: int, w: int) -> np.ndarray:
    """선택적 마스크를 (H, W) bool 배열로 변환한다."""
    if mask is None:
        return np.zeros((h, w), dtype=bool)
    m = mask
    if m.shape[:2] != (h, w):
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    if m.dtype == bool:
        return m
    if float(m.max()) > 1.0:
        return m > 127
    return m > 0


def _normalize_prob_map(prob: np.ndarray | None, h: int, w: int) -> np.ndarray | None:
    """선택적 확률 맵(isnet_prob)을 (H, W) float32 [0, 1]로 정규화한다."""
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


def _weighted_gaussian_lab(
    lab: np.ndarray,
    weights: np.ndarray,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """정규화 가중 가우시안 컨볼루션으로 Lab 평활장 및 가중치 합을 계산한다."""
    w = np.ascontiguousarray(weights, dtype=np.float32)
    w_blur = cv2.GaussianBlur(w, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    weighted = lab * w[:, :, None]
    num = cv2.GaussianBlur(weighted, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    out = num / np.maximum(w_blur[:, :, None], 1e-6)
    return out, w_blur


# =============================================================================
# 3. IRLS 저주파 조명장 (I_LF) 추정 (1/4 다운샘플 고속화)
# =============================================================================


def _estimate_irls_illumination_field(
    lab_full: np.ndarray,
    excl_mask: np.ndarray,
    isnet_prob: np.ndarray | None,
    *,
    n_iters: int = 3,
    sigma_ratio: float = 0.06,
    huber_delta: float = 14.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, list[float]]:
    """IRLS 기반 저주파 조명장 I_LF와 조명 불변 색차/명도차 및 강건 배경 지지집합을 산출한다.

    - 1/4 다운샘플 해상도에서 3회 IRLS(sigma = 0.06 * min(H, W), Huber delta = 14.0) 수행 후
      원본 해상도로 양선형 보간하여 100ms 이내 고속 처리.
    - 대형 전경 패널(예: 콤팩트 & 네트워크 시티의 좌/우 대형 크림 패널)이 조명장을 오염시키지
      않도록 외곽 테두리 앵커 시드 + 극단 아웃라이어 감쇠 + 광역 폴백 보간을 적용.
    """
    h, w = lab_full.shape[:2]
    ds = 4
    hs = max(32, h // ds)
    ws = max(32, w // ds)

    lab_s = cv2.resize(lab_full, (ws, hs), interpolation=cv2.INTER_AREA).astype(np.float32)
    valid_s = cv2.resize((~excl_mask).astype(np.uint8), (ws, hs), interpolation=cv2.INTER_NEAREST) > 0
    if int(valid_s.sum()) < max(16, int(0.05 * hs * ws)):
        valid_s = np.ones((hs, ws), dtype=bool)

    if isnet_prob is not None:
        isnet_s = cv2.resize(isnet_prob, (ws, hs), interpolation=cv2.INTER_AREA).astype(np.float32)
        prior_w = np.clip(1.0 - 0.85 * isnet_s, 0.04, 1.0)
    else:
        prior_w = np.ones((hs, ws), dtype=np.float32)

    # 1) 외곽 4% 테두리 링에서 배경 대표색 시드 추출 (우하단 워터마크 코너 제외)
    bm_y = max(2, int(round(hs * 0.045)))
    bm_x = max(2, int(round(ws * 0.045)))
    border = np.zeros((hs, ws), dtype=bool)
    border[:bm_y, :] = True
    border[hs - bm_y :, :] = True
    border[:, :bm_x] = True
    border[:, ws - bm_x :] = True
    # 우하단 워터마크 영역 제외
    border[int(hs * 0.90) :, int(ws * 0.84) :] = False
    border_valid = border & valid_s
    if int(border_valid.sum()) < 12:
        border_valid = valid_s

    border_labs = lab_s[border_valid]
    seed_lab = np.median(border_labs, axis=0).astype(np.float32)
    de_border = np.linalg.norm(border_labs - seed_lab[None, :], axis=1)
    # 조명 그라데이션(스포트라이트 등)을 수용하면서도 대형 이질 패널은 배제하는 초기 스케일
    init_delta = float(np.clip(np.percentile(de_border, 85) * 1.45, 16.0, 52.0))

    de_seed = np.linalg.norm(lab_s - seed_lab[None, None, :], axis=2)
    w_init = np.where(
        de_seed <= init_delta,
        1.0,
        np.where(
            de_seed <= init_delta * 1.8,
            init_delta / np.maximum(de_seed, 1e-3),
            0.0,
        ),
    ).astype(np.float32)
    weights = w_init * prior_w * valid_s.astype(np.float32)

    sigma_s = max(2.0, sigma_ratio * float(min(hs, ws)))
    h8 = max(16, hs // 2)
    w8 = max(16, ws // 2)
    sigma_wide_8 = max(sigma_s * 1.75, 0.11 * float(max(hs, ws)))

    illum_s = np.empty_like(lab_s)
    for _ in range(n_iters):
        illum_narrow, w_blur = _weighted_gaussian_lab(lab_s, weights, sigma_s)
        # 대형 전경 패널 내부(w_blur가 낮은 영역)는 1/8 스케일 광역 배경 보간으로 고속 복원
        if float(w_blur.min()) < 0.25:
            lab_8 = cv2.resize(lab_s, (w8, h8), interpolation=cv2.INTER_AREA)
            w_8 = cv2.resize(weights, (w8, h8), interpolation=cv2.INTER_AREA)
            illum_w8, w_w8 = _weighted_gaussian_lab(lab_8, w_8, sigma_wide_8)
            illum_wide = cv2.resize(illum_w8, (ws, hs), interpolation=cv2.INTER_LINEAR)
            w_wide = cv2.resize(w_w8, (ws, hs), interpolation=cv2.INTER_LINEAR)
            wide_trust = np.clip(w_wide / 0.03, 0.0, 1.0)[:, :, None]
            illum_wide = wide_trust * illum_wide + (1.0 - wide_trust) * seed_lab[None, None, :]
            alpha = np.clip((w_blur - 0.05) / 0.20, 0.0, 1.0)[:, :, None]
            illum_s = alpha * illum_narrow + (1.0 - alpha) * illum_wide
        else:
            illum_s = illum_narrow

        # Huber 재가중 (delta = 14.0) + 극단 아웃라이어(> 2.5*delta) 절단으로 대형 카드 오염 차단
        resid = np.linalg.norm(lab_s - illum_s, axis=2)
        huber_w = np.where(
            resid <= huber_delta,
            1.0,
            np.where(
                resid <= huber_delta * 2.5,
                huber_delta / np.maximum(resid, 1e-3),
                0.0,
            ),
        ).astype(np.float32)
        weights = huber_w * prior_w * valid_s.astype(np.float32)

    # 원본 해상도로 양선형 보간
    illum_lab = cv2.resize(illum_s, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    # 조명 불변 색차(ΔE_bg) 및 명도차(ΔL_bg)
    diff = lab_full - illum_lab
    de_bg_map = np.sqrt(np.sum(diff * diff, axis=2)).astype(np.float32)
    dl_bg_map = diff[:, :, 0].astype(np.float32)

    # 동적 배경 노이즈 플로어(τ_noise) 및 강건 배경 지지집합(M_bg) — 서브샘플 고속 통계
    valid_full = ~excl_mask
    if int(valid_full.sum()) < max(64, int(0.05 * h * w)):
        valid_full = np.ones((h, w), dtype=bool)

    de_valid_sub = de_bg_map[::4, ::4][valid_full[::4, ::4]]
    if de_valid_sub.size < 32:
        de_valid_sub = de_bg_map[valid_full]
    p45 = float(np.percentile(de_valid_sub, 45))
    cand_thr = max(14.0, p45 * 1.65)
    bg_cand = valid_full & (de_bg_map <= cand_thr)
    if int(bg_cand.sum()) < max(64, int(0.08 * h * w)):
        thr_fallback = float(np.percentile(de_valid_sub, 35))
        bg_cand = valid_full & (de_bg_map <= max(thr_fallback, 8.0))

    de_cand_sub = de_bg_map[::4, ::4][bg_cand[::4, ::4]]
    if de_cand_sub.size < 32:
        de_cand_sub = de_bg_map[bg_cand]
    med_de = float(np.median(de_cand_sub))
    mad_de = float(np.median(np.abs(de_cand_sub - med_de)))
    noise_floor_de = float(np.clip(med_de + 2.5 * 1.4826 * mad_de, 3.0, 26.0))

    support_thr = max(noise_floor_de * 1.35, 9.5)
    bg_support_mask = valid_full & (de_bg_map <= support_thr)
    if int(bg_support_mask.sum()) < max(64, int(0.05 * h * w)):
        bg_support_mask = bg_cand

    bg_lab_sub = lab_full[::4, ::4][bg_support_mask[::4, ::4]]
    if bg_lab_sub.shape[0] < 32:
        bg_lab_sub = lab_full[bg_support_mask]
    bg_median_lab = [float(v) for v in np.median(bg_lab_sub, axis=0)]

    return illum_lab, de_bg_map, dl_bg_map, bg_support_mask, noise_floor_de, bg_median_lab


# =============================================================================
# 4. 고주파 텍스처(σ_HF), 원목 이방성(C_aniso), 상단 보케(B_bokeh)
# =============================================================================


def _measure_surface_physics(
    img_rgb: np.ndarray,
    lab_full: np.ndarray,
    bg_support_mask: np.ndarray,
    excl_mask: np.ndarray,
) -> dict[str, float]:
    """배경 지지집합 기반 σ_HF(고주파 텍스처), C_aniso(원목 이방성), B_bokeh(상단 보케)를 산출한다."""
    h, w = lab_full.shape[:2]
    # 1/2 스케일에서 연산하여 속도 확보
    h2 = max(64, h // 2)
    w2 = max(64, w // 2)
    L_half = cv2.resize(lab_full[:, :, 0], (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32)
    bg_half = cv2.resize(bg_support_mask.astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST) > 0
    # 경계 에지 유입 방지를 위해 배경 지지집합을 9x9 침식(원본 기준 ~9px 마진)
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bg_eroded = cv2.erode(bg_half.astype(np.uint8), k_erode) > 0
    if int(bg_eroded.sum()) < 100:
        bg_eroded = bg_half

    # 1) 고주파 텍스처 σ_HF
    L_blur = cv2.GaussianBlur(L_half, (0, 0), sigmaX=1.4, sigmaY=1.4)
    hp = L_half - L_blur
    hp_vals = hp[bg_eroded][::4]
    if hp_vals.size > 0:
        hp_med = float(np.median(hp_vals))
        sigma_hf_raw = float(1.4826 * np.median(np.abs(hp_vals - hp_med)))
    else:
        sigma_hf_raw = 0.0

    # 2) 원목 이방성 C_aniso (전역 + 국소 대역통과 구조 텐서: 등방성 가죽/노이즈 상쇄, 평행 나뭇결 포착)
    bp = cv2.GaussianBlur(L_half, (0, 0), sigmaX=0.8, sigmaY=0.8) - cv2.GaussianBlur(L_half, (0, 0), sigmaX=3.6, sigmaY=3.6)
    gx = cv2.Sobel(bp, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    gy = cv2.Sobel(bp, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    gxx = gx * gx
    gyy = gy * gy
    gxy = gx * gy

    if int(bg_eroded.sum()) > 50:
        m_xx = float(np.mean(gxx[bg_eroded]))
        m_yy = float(np.mean(gyy[bg_eroded]))
        m_xy = float(np.mean(gxy[bg_eroded]))
        trace_g = m_xx + m_yy
        # 전역 방향 일관성: 평행 나뭇결은 높고, 등방성 가죽/노이즈는 상쇄되어 ~0
        global_coh = float(np.hypot(m_xx - m_yy, 2.0 * m_xy) / (trace_g + 0.35))
        # 충분한 대역통과 에너지가 있을 때만 이방성 인정 (완전 평면 슬라이드 억제)
        energy_gate = float(np.clip(trace_g / 0.60, 0.0, 1.0))
        c_aniso = float(np.clip(global_coh * energy_gate, 0.0, 1.0))
    else:
        c_aniso = 0.0

    # 3) 상단 보케 B_bokeh (상단 30% 영역의 중주파 연초점 블롭 + 선예도 대비)
    top_h = max(16, int(round(h2 * 0.30)))
    bot_y1, bot_y2 = int(round(h2 * 0.45)), int(round(h2 * 0.90))
    excl_half = cv2.resize(excl_mask.astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST) > 0
    # 선/텍스트 경계 DoG 할로 오탐 방지를 위해 침식된 배경 지지집합 사용
    top_valid = (~excl_half[:top_h, :]) & bg_eroded[:top_h, :]
    if int(top_valid.sum()) < 50:
        top_valid = (~excl_half[:top_h, :]) & bg_half[:top_h, :]

    L_top = L_half[:top_h, :]
    # 중주파(반경 6~22px) 연초점 광점 에너지 vs 고주파 선예도
    dog_mid = cv2.GaussianBlur(L_top, (0, 0), sigmaX=3.0, sigmaY=3.0) - cv2.GaussianBlur(L_top, (0, 0), sigmaX=14.0, sigmaY=14.0)
    hp_top = np.abs(hp[:top_h, :])

    if int(top_valid.sum()) > 50:
        # 상단 배경 자체의 명도 동적 범위가 너무 좁으면(단색 평면 슬라이드) 보케 0 처리
        L_top_vals = L_top[top_valid][::4]
        top_dyn_range = float(np.percentile(L_top_vals, 90) - np.percentile(L_top_vals, 10)) if L_top_vals.size > 16 else 0.0
        dyn_gate = float(np.clip((top_dyn_range - 6.0) / 18.0, 0.0, 1.0))

        mid_std = float(np.std(dog_mid[top_valid]))
        # 연초점 밝은 광점(bokeh orb) 비율: 중주파 양(+) 피크이면서 고주파 선예도는 낮은 영역
        orb_mask = top_valid & (dog_mid > 6.5) & (hp_top < 3.5)
        orb_ratio = float(orb_mask.sum()) / float(top_valid.sum())

        # 상단 vs 하단 고주파 선예도 비율 (심도 얕은 3D 스튜디오는 상단이 훨씬 부드러움)
        bot_valid = ~excl_half[bot_y1:bot_y2, :]
        top_sharp = float(np.mean(hp_top[top_valid])) + 0.5
        bot_sharp = float(np.mean(np.abs(hp[bot_y1:bot_y2, :])[bot_valid])) + 0.5 if int(bot_valid.sum()) > 50 else top_sharp
        dof_ratio = float(np.clip((bot_sharp / top_sharp - 1.2) / 2.5, 0.0, 1.0))

        # 밝기 조건: 매우 어두운 인포그래픽 배경의 단순 노이즈 배제 (어두운 3D 스튜디오 허용)
        top_L_med = float(np.median(L_top_vals)) if L_top_vals.size > 0 else 0.0
        bright_gate = float(np.clip((top_L_med - 28.0) / 45.0, 0.0, 1.0))

        b_bokeh = float(
            np.clip(
                dyn_gate
                * bright_gate
                * (0.45 * np.clip(mid_std / 12.0, 0.0, 1.0) + 0.35 * np.clip(orb_ratio / 0.14, 0.0, 1.0) + 0.20 * dof_ratio),
                0.0,
                1.0,
            )
        )
    else:
        b_bokeh = 0.0

    return {
        "sigma_hf_raw": sigma_hf_raw,
        "c_aniso": c_aniso,
        "b_bokeh": b_bokeh,
    }


# =============================================================================
# 5. PAGE_FRAME 및 DECORATIVE_LINE 선제 감지기 (L0 귀속)
# =============================================================================


def _evaluate_frame_candidate(
    comp_mask: np.ndarray,
    x: int,
    y: int,
    bw: int,
    bh: int,
    h: int,
    w: int,
) -> tuple[bool, float, int]:
    """외곽 PAGE_FRAME 후보의 기하학적 조건을 검증한다.

    조건:
    - 면적 비율 >= 0.62
    - 외곽 8% 이내 위치
    - 중공(fill_ratio <= 0.22)
    - 4변 중 3변 이상 피복률 >= 0.65
    """
    area_ratio = float(bw * bh) / float(h * w)
    if area_ratio < 0.62:
        return False, 0.0, 0

    margin_x = 0.08 * w
    margin_y = 0.08 * h
    if x > margin_x or y > margin_y or (x + bw) < (w - margin_x) or (y + bh) < (h - margin_y):
        return False, 0.0, 0

    px_area = int(comp_mask[y : y + bh, x : x + bw].sum())
    fill_ratio = float(px_area) / float(max(1, bw * bh))
    if fill_ratio > 0.22:
        return False, fill_ratio, 0

    band = max(10, int(round(0.022 * min(h, w))))
    roi = comp_mask[y : y + bh, x : x + bw]
    top_cov = float(roi[: min(band, bh), :].any(axis=0).mean())
    bot_cov = float(roi[max(0, bh - band) :, :].any(axis=0).mean())
    left_cov = float(roi[:, : min(band, bw)].any(axis=1).mean())
    right_cov = float(roi[:, max(0, bw - band) :].any(axis=1).mean())

    sides_ok = sum(1 for c in (top_cov, bot_cov, left_cov, right_cov) if c >= 0.65)
    if sides_ok < 3:
        return False, fill_ratio, sides_ok

    return True, fill_ratio, sides_ok


def _detect_page_frame(
    de_bg_map: np.ndarray,
    noise_floor_de: float,
    excl_mask: np.ndarray,
) -> tuple[np.ndarray, list[int] | None]:
    """외곽 장식 테두리(PAGE_FRAME)를 감지하여 (H, W) uint8 마스크와 bbox를 반환한다."""
    h, w = de_bg_map.shape[:2]
    empty = np.zeros((h, w), dtype=np.uint8)

    thr = max(11.0, noise_floor_de * 1.30)
    fg = (de_bg_map >= thr) & (~excl_mask)
    if int(fg.sum()) < 200:
        return empty, None

    # 외곽 8% 링 마스크 (내부 카드/패널과의 우발적 연결 차단)
    mx = max(12, int(round(0.08 * w)))
    my = max(12, int(round(0.08 * h)))
    outer_ring = np.zeros((h, w), dtype=bool)
    outer_ring[:my, :] = True
    outer_ring[h - my :, :] = True
    outer_ring[:, :mx] = True
    outer_ring[:, w - mx :] = True

    # 1) 전체 전경에서 3x3 폐합 후 단일 연결성분(CC)으로 검사
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_close = cv2.morphologyEx(fg.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k3)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_close, connectivity=8)

    best_mask: np.ndarray | None = None
    best_bbox: list[int] | None = None
    best_area_ratio = 0.0

    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area_ratio = float(bw * bh) / float(h * w)
        if area_ratio < 0.62:
            continue
        comp = labels == lbl
        # 테두리 대부분이 외곽 8% 링 내에 위치해야 함 (책/대형 배경 블록 오탐 방지)
        in_ring_ratio = float((comp & outer_ring).sum()) / float(max(1, int(comp.sum())))
        if in_ring_ratio < 0.72:
            continue

        ok, _, _ = _evaluate_frame_candidate(comp, x, y, bw, bh, h, w)
        if ok and area_ratio > best_area_ratio:
            best_area_ratio = area_ratio
            best_mask = comp & fg
            best_bbox = [x, y, bw, bh]

    # 2) 단일 CC가 끊어져(예: 상단 제목/우하단 워터마크 절단) 실패한 경우 외곽 8% 링 내 얇은 획 통합 검사
    if best_mask is None:
        ring_fg = fg & outer_ring
        if int(ring_fg.sum()) >= 200:
            # 외곽 링에서 두꺼운 블록(> 16px) 제거하고 얇은 테두리 획만 유지
            dist_r = cv2.distanceTransform(ring_fg.astype(np.uint8), cv2.DIST_L2, 5)
            thin_ring = ring_fg & (dist_r <= 8.5)
            # 얇은 픽셀과 연결된 소규모 코너 장식 포함
            k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            thin_seed = cv2.dilate(thin_ring.astype(np.uint8), k5) > 0
            cand_ring = ring_fg & thin_seed
            ys, xs = np.where(cand_ring)
            if ys.size >= 200:
                x1, x2 = int(xs.min()), int(xs.max())
                y1, y2 = int(ys.min()), int(ys.max())
                bw, bh = x2 - x1 + 1, y2 - y1 + 1
                ok, _, _ = _evaluate_frame_candidate(cand_ring, x1, y1, bw, bh, h, w)
                if ok:
                    best_mask = cand_ring
                    best_bbox = [x1, y1, bw, bh]

    if best_mask is None or best_bbox is None:
        return empty, None

    # 1px 경미 팽창으로 안티앨리어싱 외곽까지 깔끔히 L0 귀속
    frame_u8 = cv2.dilate(best_mask.astype(np.uint8) * 255, k3, iterations=1)
    return frame_u8, best_bbox


def _detect_decorative_lines(
    de_bg_map: np.ndarray,
    noise_floor_de: float,
    excl_mask: np.ndarray,
    page_frame_mask: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """내부 구분선/제목 밑줄/꺾은선 구분선(DECORATIVE_LINE)을 감지한다.

    조건:
    - 두께 <= 10px
    - 길이 >= 10% 변 (min(H, W) 기준)
    - 세장비(길이 / 두께) >= 10
    - 비-폐합(닫힌 카드/프레임/배너 제외)
    """
    h, w = de_bg_map.shape[:2]
    empty = np.zeros((h, w), dtype=np.uint8)

    # 미세 헤어라인(제목 밑줄 등)까지 포착하기 위해 page_frame보다 약간 낮은 민감도 임계값 사용
    thr = max(8.5, noise_floor_de * 1.15)
    frame_excl = page_frame_mask > 0
    cand = (de_bg_map >= thr) & (~excl_mask) & (~frame_excl)
    if int(cand.sum()) < 30:
        return empty, []

    # 1px 미세 끊김 보강 (안티앨리어싱 헤어라인 연결)
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cand_close = cv2.morphologyEx(cand.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k3)
    dist_all = cv2.distanceTransform(cand_close, cv2.DIST_L2, 5)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cand_close, connectivity=8)
    min_len_px = 0.10 * float(min(h, w))

    decor_mask = np.zeros((h, w), dtype=np.uint8)
    decor_lines: list[dict[str, Any]] = []
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    for lbl in range(1, num_labels):
        px_area = int(stats[lbl, cv2.CC_STAT_AREA])
        if px_area < 25:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

        # 우하단 워터마크 영역 소형 텍스트/로고 오탐 방어
        if x >= int(w * 0.88) and y >= int(h * 0.93) and bw <= int(w * 0.14) and bh <= int(h * 0.05):
            continue

        # 빠른 길이 하한 필터: 실제 스팬(max(bw, bh))이 최소 10% 변 이상이어야 단일 글자 배제
        if max(bw, bh) < min_len_px:
            continue
        diag = float(np.hypot(bw, bh))

        # 꺾은선/대각선 후보의 조밀한 텍스트/노이즈 덩어리 배제 (중공 스파스 직선/꺾은선만 통과)
        if min(bw, bh) > 16 and (float(px_area) / float(max(1, bw * bh))) > 0.18:
            continue

        roi_comp = (labels[y : y + bh, x : x + bw] == lbl)
        roi_dist = dist_all[y : y + bh, x : x + bw][roi_comp]

        # 두께 검증: 90퍼센타일 직경 <= 10px, 최대 직경 <= 16px(작은 화살촉 허용)
        p90_rad = float(np.percentile(roi_dist, 90))
        max_rad = float(roi_dist.max())
        mean_rad = float(roi_dist.mean())
        thickness = max(1.0, 2.0 * p90_rad)
        if thickness > 10.0 or (2.0 * max_rad) > 16.0:
            continue

        # 컨투어 기반 획 길이 및 비-폐합 검증
        comp_u8 = roi_comp.astype(np.uint8) * 255
        contours, hierarchy = cv2.findContours(comp_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        # 1차 폐합 검사: 내부 홀(hole) 면적이 유의미하면 닫힌 프레임/도형으로 기각
        is_closed = False
        if hierarchy is not None:
            hier = hierarchy[0]
            for idx, cnt in enumerate(contours):
                if hier[idx][3] != -1:  # 부모가 있음 = 내부 홀
                    hole_area = float(cv2.contourArea(cnt))
                    if hole_area > 250.0 and hole_area > 0.15 * float(bw * bh):
                        is_closed = True
                        break
        if is_closed:
            continue

        # 2차 근접 폐합 검사: 5x5 폐합 시 큰 내부 홀이 생기면 미세 끊김 있는 닫힌 프레임으로 기각
        if min(bw, bh) >= 36:
            pad_u8 = cv2.copyMakeBorder(comp_u8, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
            closed_test = cv2.morphologyEx(pad_u8, cv2.MORPH_CLOSE, k5)
            c2, h2 = cv2.findContours(closed_test, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if h2 is not None:
                for idx, cnt in enumerate(c2):
                    if h2[0][idx][3] != -1:
                        hole_area = float(cv2.contourArea(cnt))
                        if hole_area > 400.0 and hole_area > 0.25 * float(bw * bh):
                            is_closed = True
                            break
        if is_closed:
            continue

        # 획 길이 추정 (외곽 둘레 / 2 와 바운딩 대각선 중 안정값)
        outer_perim = sum(float(cv2.arcLength(c, True)) for idx, c in enumerate(contours) if hierarchy[0][idx][3] == -1)
        stroke_len_perim = outer_perim * 0.5
        stroke_len_area = float(px_area) / max(1.0, 2.0 * mean_rad)
        stroke_len = max(diag, min(stroke_len_perim, stroke_len_area * 1.45))

        if stroke_len < min_len_px:
            continue

        # 꺾은선의 과도한 프랙탈/노이즈 둘레 배제 (직선/단순 꺾은선은 L <= 1.9*(bw+bh))
        if min(bw, bh) > 16 and stroke_len > 1.90 * float(bw + bh):
            continue

        slenderness = stroke_len / max(1.0, thickness)
        if slenderness < 10.0:
            continue

        # 방향/유형 분류
        if bh <= max(12, int(round(bw * 0.08))):
            orientation = "horizontal"
            kind = "underline" if bw < w * 0.85 else "horizontal_rule"
        elif bw <= max(12, int(round(bh * 0.08))):
            orientation = "vertical"
            kind = "vertical_divider"
        else:
            orientation = "polyline"
            kind = "polyline_divider"

        # 실제 원본 전경 마스크 교차(약간 팽창)로 깔끔한 라인 마스크 기록
        sub_mask = (labels[y : y + bh, x : x + bw] == lbl).astype(np.uint8) * 255
        decor_mask[y : y + bh, x : x + bw] = np.maximum(decor_mask[y : y + bh, x : x + bw], sub_mask)
        decor_lines.append(
            {
                "bbox": [x, y, bw, bh],
                "length_px": round(float(stroke_len), 1),
                "thickness_px": round(float(thickness), 2),
                "slenderness": round(float(slenderness), 1),
                "orientation": orientation,
                "kind": kind,
            }
        )

    decor_lines.sort(key=lambda d: (d["bbox"][1], d["bbox"][0]))
    return decor_mask, decor_lines


# =============================================================================
# 6. 9차원 연속 특징량, 5대 scene_profile, 물리 capabilities
# =============================================================================


def _compute_structural_cues(
    img_rgb: np.ndarray,
    lab_full: np.ndarray,
    de_bg_map: np.ndarray,
    dl_bg_map: np.ndarray,
    bg_support_mask: np.ndarray,
    excl_mask: np.ndarray,
    page_frame_mask: np.ndarray,
    decor_line_mask: np.ndarray,
    noise_floor_de: float,
) -> dict[str, float]:
    """전경 점유율, 직사각 패널 점수, 책 스프레드 단서, 3D/그림자 단서를 계산한다."""
    h, w = de_bg_map.shape[:2]
    total_px = float(h * w)

    l0_decor = (page_frame_mask > 0) | (decor_line_mask > 0)
    fg_thr = max(13.0, noise_floor_de * 1.45)
    fg_mask = (de_bg_map >= fg_thr) & (~excl_mask) & (~l0_decor)
    fg_occupancy = float(np.clip(float(fg_mask.sum()) / total_px, 0.0, 1.0))

    # 대형 직사각 패널 / 책 스프레드 탐색 (1/4 다운샘플 고속 분석)
    hs, ws = max(32, h // 4), max(32, w // 4)
    fg_s = cv2.resize(fg_mask.astype(np.uint8) * 255, (ws, hs), interpolation=cv2.INTER_NEAREST)
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    fg_s = cv2.morphologyEx(fg_s, cv2.MORPH_CLOSE, k5)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_s, connectivity=8)
    s_total = float(hs * ws)

    large_rect_area_sum = 0.0
    num_large_panels = 0
    max_single_rect_area = 0.0
    book_like_single = 0.0

    hsv_s = cv2.cvtColor(cv2.resize(img_rgb, (ws, hs), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV)

    for lbl in range(1, num_labels):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        area_ratio = area / s_total
        if area_ratio < 0.06:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        rect_fill = area / float(max(1, bw * bh))

        if rect_fill >= 0.72:
            large_rect_area_sum += area_ratio
            num_large_panels += 1
            if area_ratio > max_single_rect_area:
                max_single_rect_area = area_ratio

            # 책 스프레드 단서: 중앙부 대형 단일 직사각형(면적 38%~88%) + 저채도 종이 + 외곽 마진
            if 0.38 <= area_ratio <= 0.88 and bw >= ws * 0.55 and bh >= hs * 0.55:
                comp_s = labels == lbl
                low_sat_in = float((hsv_s[:, :, 1][comp_s] < 58).mean())
                # 사방 중 3변 이상이 슬라이드 끝에서 2% 이상 떨어져 있거나 표지 책(좌측 붙음)
                margins = [
                    x >= ws * 0.02,
                    y >= hs * 0.02,
                    (x + bw) <= ws * 0.98,
                    (y + bh) <= hs * 0.98,
                ]
                if sum(margins) >= 3 and low_sat_in >= 0.45:
                    book_like_single = max(book_like_single, min(1.0, rect_fill * low_sat_in * 1.35))

    # 복수 대형 패널(예: 좌/우 비교 패널)이면 panel_rectangularity 강화
    panel_rect_score = float(np.clip(large_rect_area_sum * (1.85 if num_large_panels >= 2 else 1.25), 0.0, 1.0))

    # 중앙 저채도 비율 (책 vs 유채색 3D 디오라마 구분 보조)
    center_sat = hsv_s[int(hs * 0.20) : int(hs * 0.80), int(ws * 0.20) : int(ws * 0.80), 1]
    center_low_sat = float((center_sat < 55).mean()) if center_sat.size > 0 else 0.5
    fg_colorful_ratio = float((hsv_s[:, :, 1][fg_s > 0] >= 75).mean()) if int((fg_s > 0).sum()) > 20 else 0.0

    # 투영 그림자(cast shadow) 단서: 배경 대비 뚜렷히 어둡고(-14 이하) 저채도인 전경 인접 픽셀 비율
    bg_L_med = float(np.median(lab_full[:, :, 0][bg_support_mask]))
    if bg_L_med >= 85.0:
        dark_halo = (dl_bg_map < -14.0) & (de_bg_map < 55.0) & (~excl_mask) & (~l0_decor)
        cast_shadow_ratio = float(np.clip(float(dark_halo.sum()) / total_px / 0.12, 0.0, 1.0))
    else:
        # 다크 배경에서는 투영 그림자 단서 0
        cast_shadow_ratio = 0.0

    return {
        "fg_occupancy": fg_occupancy,
        "panel_rectangularity": panel_rect_score,
        "num_large_panels": float(num_large_panels),
        "max_single_rect_area": max_single_rect_area,
        "book_like_single": book_like_single,
        "center_low_sat": center_low_sat,
        "fg_colorful_ratio": fg_colorful_ratio,
        "cast_shadow_ratio": cast_shadow_ratio,
    }


def _measure_photorealism_cues(
    rgb: np.ndarray,
    lab_full: np.ndarray,
    illum_lab: np.ndarray,
    page_frame_mask: np.ndarray | None,
    bg_median_lab: list[float] | None = None,
) -> dict[str, float]:
    """실사 3D 스튜디오/디오라마 판별용 5개 물리 지표를 계산한다."""
    h, w = rgb.shape[:2]

    if bg_median_lab is None:
        illum_sub = illum_lab[::4, ::4].reshape(-1, 3)
        med = np.median(illum_sub, axis=0) if illum_sub.size > 0 else np.array([128.0, 128.0, 128.0], dtype=np.float32)
        bg_a, bg_b = float(med[1]), float(med[2])
        bg_L_fallback = float(med[0])
    else:
        bg_L_fallback = float(bg_median_lab[0])
        bg_a = float(bg_median_lab[1])
        bg_b = float(bg_median_lab[2])

    bg_chroma = float(np.hypot(bg_a - 128.0, bg_b - 128.0))

    # 외곽 8% 링 (우하단 워터마크 구역 [0.90H:, 0.84W:] 및 page_frame_mask 제외)
    bx_l = max(1, int(round(w * 0.08)))
    bx_r = min(w - 1, int(round(w * 0.92)))
    by_t = max(1, int(round(h * 0.08)))
    by_b = min(h - 1, int(round(h * 0.92)))
    ring_mask = np.zeros((h, w), dtype=bool)
    ring_mask[:by_t, :] = True
    ring_mask[by_b:, :] = True
    ring_mask[:, :bx_l] = True
    ring_mask[:, bx_r:] = True

    wm_y = int(round(h * 0.90))
    wm_x = int(round(w * 0.84))
    ring_mask[wm_y:, wm_x:] = False

    if page_frame_mask is not None:
        pf_bool = page_frame_mask if page_frame_mask.dtype == bool else (page_frame_mask > 127)
        if pf_bool.shape[:2] == (h, w):
            ring_mask &= ~pf_bool

    ring_lab = lab_full[ring_mask]
    if ring_lab.shape[0] > 0:
        border_lab_std = float(np.mean(np.std(ring_lab, axis=0)))
        border_L_p90 = float(np.percentile(ring_lab[:, 0], 90))
    else:
        border_lab_std = 0.0
        border_L_p90 = bg_L_fallback

    illum_L_sub = illum_lab[::4, ::4, 0].ravel()
    illum_L_span = (
        float(np.percentile(illum_L_sub, 95) - np.percentile(illum_L_sub, 5))
        if illum_L_sub.size > 0
        else 0.0
    )

    w2 = max(1, w // 2)
    h2 = max(1, h // 2)
    rgb_half = cv2.resize(rgb, (w2, h2), interpolation=cv2.INTER_AREA)
    hsv_half = cv2.cvtColor(rgb_half, cv2.COLOR_RGB2HSV)
    colorful_px_ratio = float(np.mean((hsv_half[:, :, 1] >= 60) & (hsv_half[:, :, 2] >= 40)))

    return {
        "bg_chroma": bg_chroma,
        "border_lab_std": border_lab_std,
        "border_L_p90": border_L_p90,
        "illum_L_span": illum_L_span,
        "colorful_px_ratio": colorful_px_ratio,
    }


def _score_profiles_and_capabilities(
    bg_median_lab: list[float],
    illum_lab: np.ndarray,
    bg_support_mask: np.ndarray,
    physics: dict[str, float],
    cues: dict[str, float],
    photorealism_cues: dict[str, float] | None = None,
    has_page_frame: bool = False,
) -> tuple[str, dict[str, float], dict[str, float], dict[str, Any]]:
    """9차원 연속 특징량, 5대 씬 프로파일, 물리 역량(capabilities)을 계산한다."""
    bg_L, bg_a, bg_b = bg_median_lab
    sigma_hf_raw = physics["sigma_hf_raw"]
    c_aniso = physics["c_aniso"]
    b_bokeh = physics["b_bokeh"]

    # 실사 3D 스튜디오/디오라마 6대 정규화 특징량 및 photo_3d_score
    photo_cues = photorealism_cues or {}
    bg_chroma = float(photo_cues.get("bg_chroma", float(np.hypot(bg_a - 128.0, bg_b - 128.0))))
    border_lab_std = float(photo_cues.get("border_lab_std", 0.0))
    border_L_p90 = float(photo_cues.get("border_L_p90", bg_L))
    illum_L_span = float(photo_cues.get("illum_L_span", 0.0))
    colorful_px_ratio = float(photo_cues.get("colorful_px_ratio", 0.0))

    s_bgL_mid = float(np.clip((bg_L - 36.0) / 20.0, 0.0, 1.0) * np.clip((205.0 - bg_L) / 35.0, 0.0, 1.0))
    s_chroma = float(np.clip((bg_chroma - 9.5) / 8.0, 0.0, 1.0))
    s_bdr_var = float(np.clip((border_lab_std - 16.5) / 7.5, 0.0, 1.0))
    s_bdr_hi = float(np.clip((border_L_p90 - 88.0) / 55.0, 0.0, 1.0))
    s_illum = float(np.clip((illum_L_span - 52.0) / 26.0, 0.0, 1.0))
    s_sat = float(np.clip((colorful_px_ratio - 0.44) / 0.22, 0.0, 1.0))
    spatial_3d_gate = float(np.sqrt(np.clip(0.5 * s_illum + 0.5 * s_bdr_var, 0.0, 1.0)))
    raw_3d = (
        0.24 * s_illum
        + 0.22 * s_bdr_var
        + 0.20 * s_sat
        + 0.18 * (s_bdr_hi * s_bgL_mid)
        + 0.16 * s_chroma
    )
    photo_3d_score = float(raw_3d * spatial_3d_gate * (0.25 if has_page_frame else 1.0))
    is_photorealistic_3d = bool((photo_3d_score >= 0.48) and (s_illum >= 0.30) and (s_bdr_var >= 0.25))

    # 조명 그라데이션 폭 (배경 지지집합 내 I_LF 변동 범위)
    illum_bg = illum_lab[bg_support_mask]
    step = max(1, illum_bg.shape[0] // 10000)
    illum_sub = illum_bg[::step]
    illum_dist = np.linalg.norm(illum_sub - np.array(bg_median_lab, dtype=np.float32)[None, :], axis=1)
    illum_range_de = float(np.percentile(illum_dist, 95) - np.percentile(illum_dist, 5)) if illum_dist.size > 10 else 0.0

    # 9차원 [0, 1] 연속 특징량
    bg_darkness = float(np.clip((140.0 - bg_L) / 115.0, 0.0, 1.0))
    bg_smoothness = float(np.clip(1.0 - sigma_hf_raw / 8.0, 0.0, 1.0))
    illum_gradient = float(np.clip(illum_range_de / 55.0, 0.0, 1.0))
    hf_texture = float(np.clip(sigma_hf_raw / 10.0, 0.0, 1.0))
    wood_anisotropy = float(np.clip(c_aniso, 0.0, 1.0))
    upper_bokeh = float(np.clip(b_bokeh, 0.0, 1.0))
    fg_occupancy = cues["fg_occupancy"]
    panel_rectangularity = cues["panel_rectangularity"]

    # 원목/따뜻한 책상 톤 단서 (Lab: 중명도 + 따뜻한 황갈색 b > 132)
    warm_wood_tone = float(
        np.clip((bg_b - 130.0) / 22.0, 0.0, 1.0)
        * np.clip((bg_L - 65.0) / 50.0, 0.0, 1.0)
        * np.clip((235.0 - bg_L) / 40.0, 0.0, 1.0)
    )
    # 3D/실사 깊이 단서: 다크 인포그래픽/평면 편집형에서는 0에 가깝게 억제
    non_dark_gate = float(np.clip((bg_L - 36.0) / 24.0, 0.0, 1.0))
    depth_3d_cue = float(
        np.clip(
            non_dark_gate
            * (
                0.34 * upper_bokeh
                + 0.28 * (wood_anisotropy * (0.4 + 0.6 * warm_wood_tone))
                + 0.22 * cues["cast_shadow_ratio"]
                + 0.16 * cues["fg_colorful_ratio"] * (1.0 - bg_smoothness * 0.7)
            ),
            0.0,
            1.0,
        )
    )

    feature_vector: dict[str, float] = {
        "bg_darkness": round(bg_darkness, 4),
        "bg_smoothness": round(bg_smoothness, 4),
        "illum_gradient": round(illum_gradient, 4),
        "hf_texture": round(hf_texture, 4),
        "wood_anisotropy": round(wood_anisotropy, 4),
        "upper_bokeh": round(upper_bokeh, 4),
        "fg_occupancy": round(fg_occupancy, 4),
        "panel_rectangularity": round(panel_rectangularity, 4),
        "depth_3d_cue": round(depth_3d_cue, 4),
        "photo_3d_score": round(photo_3d_score, 4),
    }

    # 5대 scene_profile 점수 계산
    num_large_panels = cues["num_large_panels"]
    book_like_single = cues["book_like_single"]

    dark_gate = float(np.clip((48.0 - bg_L) / 18.0, 0.0, 1.0) * (1.0 - photo_3d_score))
    score_dark = float(
        np.clip(
            dark_gate
            * (
                0.72 * bg_darkness
                + 0.18 * (1.0 - depth_3d_cue)
                + 0.10 * (1.0 - book_like_single)
                - (0.28 if (num_large_panels >= 2 and panel_rectangularity >= 0.45) else 0.0)
            ),
            0.0,
            1.0,
        )
    )
    score_flat = float(
        np.clip(
            0.42 * (1.0 - bg_darkness)
            + 0.34 * bg_smoothness
            + 0.24 * (1.0 - depth_3d_cue)
            - 0.45 * upper_bokeh
            - 0.35 * book_like_single
            - 0.25 * wood_anisotropy
            - 0.45 * illum_gradient
            - 0.50 * photo_3d_score
            - (0.25 if bg_darkness >= 0.55 else 0.0),
            0.0,
            1.0,
        )
    )
    score_book = float(
        np.clip(
            0.65 * book_like_single
            + 0.20 * (1.0 - bg_darkness)
            + 0.15 * max(wood_anisotropy, hf_texture * 0.7, cues["center_low_sat"] * 0.6),
            0.0,
            1.0,
        )
    )
    score_diorama = float(
        np.clip(
            0.65 * depth_3d_cue
            + 0.35 * upper_bokeh
            + 0.25 * wood_anisotropy
            + 0.18 * (illum_gradient * non_dark_gate * (0.3 + 0.7 * max(upper_bokeh, wood_anisotropy)))
            + 0.12 * cues["fg_colorful_ratio"] * non_dark_gate
            - 0.45 * book_like_single
            - 0.40 * bg_darkness,
            0.0,
            1.0,
        )
    )
    if (not has_page_frame) and (s_illum >= 0.30) and (s_bdr_var >= 0.25):
        score_diorama = float(
            np.clip(
                max(score_diorama, photo_3d_score * (1.0 - 0.65 * book_like_single)),
                0.0,
                1.0,
            )
        )
    score_hybrid = float(
        np.clip(
            0.60 * panel_rectangularity
            + (0.28 if num_large_panels >= 2 else 0.05)
            + 0.12 * (1.0 - depth_3d_cue)
            - 0.45 * book_like_single,
            0.0,
            1.0,
        )
    )

    profile_scores = {
        "flat_editorial": round(score_flat, 4),
        "dark_infographic": round(score_dark, 4),
        "book_spread": round(score_book, 4),
        "diorama_3d": round(score_diorama, 4),
        "hybrid_panel": round(score_hybrid, 4),
    }
    scene_profile = max(profile_scores.items(), key=lambda kv: kv[1])[0]

    # 물리 capabilities 산출 (밝은 평면/다크 인포그래픽/하이브리드 패널에서는 desk props 원천 차단)
    is_dark_bg = bool((not is_photorealistic_3d) and (bg_L < 45.0))
    is_smooth_bg = bool(sigma_hf_raw < 3.6 and wood_anisotropy < 0.35)
    allow_ambient_desk_props = bool(is_photorealistic_3d or scene_profile in ("diorama_3d", "book_spread"))
    has_cast_shadow = bool(scene_profile in ("diorama_3d", "book_spread") or depth_3d_cue >= 0.48)

    if scene_profile in ("diorama_3d", "book_spread"):
        bg_dilate_radius_px = 7
    elif scene_profile in ("dark_infographic", "hybrid_panel"):
        bg_dilate_radius_px = 4
    else:
        bg_dilate_radius_px = 3

    if scene_profile in ("diorama_3d", "book_spread") or (not is_smooth_bg and not is_dark_bg):
        bg_synthesis_mode = "lama_textured"
    elif is_smooth_bg and illum_gradient < 0.22 and not is_dark_bg:
        bg_synthesis_mode = "optical_smooth"
    else:
        bg_synthesis_mode = "illum_field_blend"

    capabilities: dict[str, Any] = {
        "allow_ambient_desk_props": allow_ambient_desk_props,
        "has_cast_shadow": has_cast_shadow,
        "bg_dilate_radius_px": int(bg_dilate_radius_px),
        "is_smooth_bg": is_smooth_bg,
        "is_dark_bg": is_dark_bg,
        "is_photorealistic_3d": is_photorealistic_3d,
        "photo_3d_score": round(photo_3d_score, 4),
        "bg_synthesis_mode": bg_synthesis_mode,
    }

    return scene_profile, profile_scores, feature_vector, capabilities


# =============================================================================
# 7. 공개 진입점 (Public API)
# =============================================================================


def analyze_global_scene(
    img_rgb: np.ndarray,
    solid_text_mask: np.ndarray | None = None,
    wm_mask: np.ndarray | None = None,
    *,
    isnet_prob: np.ndarray | None = None,
) -> GlobalSceneContext:
    """슬라이드 이미지의 전역 조명장·배경·프레임·장식선·씬 프로파일을 분석한다.

    Args:
        img_rgb: (H, W, 3) RGB 슬라이드 이미지.
        solid_text_mask: (H, W) 선택적 텍스트 마스크 (bool 또는 uint8).
        wm_mask: (H, W) 선택적 워터마크 마스크 (bool 또는 uint8).
        isnet_prob: (H, W) 선택적 ISNet 전경 확률 맵 [0, 1].

    Returns:
        GlobalSceneContext: Stage 1/2에서 공유하는 전역 컨텍스트 객체.
    """
    rgb = _to_rgb_u8(img_rgb)
    h, w = rgb.shape[:2]

    text_mask = _normalize_bool_mask(solid_text_mask, h, w)
    wm_bool = _normalize_bool_mask(wm_mask, h, w)
    excl_mask = text_mask | wm_bool
    prob_map = _normalize_prob_map(isnet_prob, h, w)

    # OpenCV CIE Lab (float32, 0..255 스케일)
    lab_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # 1) IRLS 저주파 조명장(I_LF) 및 조명 불변 맵 산출
    (
        illum_lab,
        de_bg_map,
        dl_bg_map,
        bg_support_mask,
        noise_floor_de,
        bg_median_lab,
    ) = _estimate_irls_illumination_field(
        lab_full,
        excl_mask,
        prob_map,
        n_iters=3,
        sigma_ratio=0.06,
        huber_delta=14.0,
    )

    # 2) 표면 물리량(σ_HF, C_aniso, B_bokeh) 계측
    physics = _measure_surface_physics(rgb, lab_full, bg_support_mask, excl_mask)

    # 3) 외곽 PAGE_FRAME 및 내부 DECORATIVE_LINE 선제 감지
    page_frame_mask, page_frame_bbox = _detect_page_frame(de_bg_map, noise_floor_de, excl_mask)
    decor_line_mask, decorative_lines = _detect_decorative_lines(
        de_bg_map,
        noise_floor_de,
        excl_mask,
        page_frame_mask,
    )

    # 3-B) 실사 3D 스튜디오/디오라마 5개 물리 지표 계측
    photorealism_cues = _measure_photorealism_cues(
        rgb,
        lab_full,
        illum_lab,
        page_frame_mask,
        bg_median_lab=bg_median_lab,
    )
    has_page_frame = bool(
        page_frame_bbox is not None
        and int((page_frame_mask > 127).sum()) >= max(300, int(0.0008 * h * w))
    )

    # 4) 구조 단서 + 9차원 연속 특징량 + 5대 씬 프로파일 + 물리 capabilities
    cues = _compute_structural_cues(
        rgb,
        lab_full,
        de_bg_map,
        dl_bg_map,
        bg_support_mask,
        excl_mask,
        page_frame_mask,
        decor_line_mask,
        noise_floor_de,
    )
    scene_profile, profile_scores, feature_vector, capabilities = _score_profiles_and_capabilities(
        bg_median_lab,
        illum_lab,
        bg_support_mask,
        physics,
        cues,
        photorealism_cues=photorealism_cues,
        has_page_frame=has_page_frame,
    )

    return GlobalSceneContext(
        illum_lab=illum_lab,
        de_bg_map=de_bg_map,
        dl_bg_map=dl_bg_map,
        bg_support_mask=bg_support_mask,
        page_frame_mask=page_frame_mask,
        decor_line_mask=decor_line_mask,
        noise_floor_de=noise_floor_de,
        scene_profile=scene_profile,
        profile_scores=profile_scores,
        feature_vector=feature_vector,
        capabilities=capabilities,
        bg_median_lab=bg_median_lab,
        page_frame_bbox=page_frame_bbox,
        decorative_lines=decorative_lines,
    )
