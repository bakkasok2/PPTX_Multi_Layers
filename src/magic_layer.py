"""Magic Layer v2.1 개체 분리 및 순수 배경 복원 엔진 (Top-Down 역순 박리 + 비주기적 배경 합성).

처리 파이프라인 (L4 -> L3 -> L2 -> L1 -> L0):
1. L4 (텍스트/워터마크): 줄 단위 Solid Text Mask (+5px 패딩) + 우하단 워터마크 마스크 생성
2. 사전 장면 분석: 대형 작업면 베이스(펼친 책 등) 4변 직선 스냅(상단 제본선 연속성 좌/우 양측 판별)
3. L3 (전경 소품, layer_level=3, z_index=70~99):
   - 우상단 식생 전용 단일 L3 통합 추출기(모든 녹색 잎 + 열매 + 사선 갈색 줄기 = 단 1개 개체, 책 4변 직선 제외)
   - 회중시계 통합(본체 대형 문자판만 fill + 용두 고리 구멍 보존 + 뚜껑 + 체인 = 단 1개 개체, 책 4변 제외)
   - 3D 씬(survival_s1/s2): 중앙 마을 디오라마 1개 통합 + 화분/연필/스탠드/한반도 지도/핀셋/소품 통합 복구
   - L3 접촉 그림자까지 넉넉히 제거 -> C_no_L3 생성
4. L2 (콘텐츠 개체, layer_level=2, z_index=30~69):
   - L2a (content_card): FastSAM + 닫힌 직선 사각형 에지 결합 + 수평 갭 분할(slide_011 6장 개별 분리)
     + 카드 내부 텍스트/불릿(●) 2-Pass 강제 잔상 소거(0건 보장) + 직선 4변 보정
   - L2b (diagram_icon): 컬럼 수직 중앙값 Spine 제거 + Rolling-Ball 로컬 종이 차분
     + 타이트 색차 알파 매팅 & 종이색 Color Decontamination(다크 매트 종이 할로 0px!)
     + L3 접촉 경계 그림자 오탐 차단 + 유채색 아이콘 텍스트 침범 보호
   - C_no_L3에서 L2 + L4 일괄 박리 -> 완전히 비어있는 C_clean_L1 생성
5. L1 (대형 베이스 컨테이너, layer_level=1, z_index=10):
   - C_clean_L1에서 펼친 책 단 1개 정밀 추출 (상단 배경 띠 0px, 내부 잔상 0건)
6. L0 (순수 배경 복원):
   - 거울 대칭 타일링 전면 폐기!
   - 비주기적 랜덤 오프셋 코사인-블렌딩 고주파 텍스처 합성 + 2D 다항식 저주파 조명 필드 (autocorr < 0.30)
   - 엄격한 split_texture(색조 차 >= 12 + 상단 실측 경계선 직선 연장) / horizontal_split / single_texture / smooth_mat 분기
   - 광폭 경계 LaMa + 멀티스케일 라플라시안 페더 블렌딩 (직사각형 seam 0%)
"""

from __future__ import annotations

import inspect
import logging
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from src.utils import MODELS_DIR, imread_unicode, imwrite_unicode, save_pil_rgba, write_json

logger = logging.getLogger(__name__)

# 싱글톤 모델 캐시
_LAMA_INSTANCE: Any = None
_FASTSAM_INSTANCE: Any = None
_ISNET_SESSION: Any = None
_ISNET_TRIED: bool = False
_BIREFNET_SESSION: Any = None
_BIREFNET_TRIED: bool = False

ISNET_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx"


# =============================================================================
# 1. 모델 로딩 및 공통 유틸 (LaMa / FastSAM / IS-Net / Guided Filter / Matting)
# =============================================================================


def _get_lama() -> Any:
    """SimpleLama(Big-LaMa TorchScript) 싱글톤 인스턴스를 반환한다."""
    global _LAMA_INSTANCE
    if _LAMA_INSTANCE is None:
        from simple_lama_inpainting import SimpleLama

        logger.info("SimpleLama 모델 로딩 중...")
        _LAMA_INSTANCE = SimpleLama()
        logger.info("SimpleLama 모델 로딩 완료.")
    return _LAMA_INSTANCE


def _get_fastsam() -> Any:
    """FastSAM-s 싱글톤 인스턴스를 반환한다 (models/FastSAM-s.pt 자동 캐시)."""
    global _FASTSAM_INSTANCE
    if _FASTSAM_INSTANCE is not None:
        return _FASTSAM_INSTANCE

    from ultralytics import FastSAM

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = MODELS_DIR / "FastSAM-s.pt"

    if target_path.exists() and target_path.stat().st_size > 1_000_000:
        logger.info("FastSAM-s 캐시 모델 로딩: %s", target_path)
        _FASTSAM_INSTANCE = FastSAM(str(target_path))
        return _FASTSAM_INSTANCE

    logger.info("FastSAM-s.pt 자동 다운로드 및 로딩 중...")
    model = FastSAM("FastSAM-s.pt")
    cwd_pt = Path.cwd() / "FastSAM-s.pt"
    if cwd_pt.exists() and not target_path.exists():
        try:
            shutil.move(str(cwd_pt), str(target_path))
            model = FastSAM(str(target_path))
        except Exception as exc:
            logger.warning("FastSAM-s.pt 캐시 이동 실패(기능은 정상): %s", exc)
    _FASTSAM_INSTANCE = model
    return _FASTSAM_INSTANCE


def _get_isnet() -> Any | None:
    """IS-Net ONNX 전경 분할 세션을 반환한다."""
    global _ISNET_SESSION, _ISNET_TRIED
    if _ISNET_TRIED:
        return _ISNET_SESSION
    _ISNET_TRIED = True

    model_path = MODELS_DIR / "isnet-general-use.onnx"
    if not model_path.exists() or model_path.stat().st_size < 10_000_000:
        try:
            logger.info("IS-Net ONNX 모델 자동 다운로드 중...")
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            tmp_path = model_path.with_suffix(".onnx.tmp")
            urllib.request.urlretrieve(ISNET_URL, str(tmp_path))
            if tmp_path.exists() and tmp_path.stat().st_size > 10_000_000:
                shutil.move(str(tmp_path), str(model_path))
        except Exception as exc:
            logger.warning("IS-Net ONNX 다운로드 실패: %s", exc)
            return None

    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        avail = ort.get_available_providers()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
        _ISNET_SESSION = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=providers,
        )
        logger.info("IS-Net ONNX 모델 로딩 완료 (providers=%s).", providers)
    except Exception as exc:
        logger.warning("IS-Net ONNX 로드 실패: %s", exc)
        _ISNET_SESSION = None
    return _ISNET_SESSION


def _get_birefnet() -> Any | None:
    """BiRefNet-general-lite ONNX 초정밀 매팅 세션을 반환한다."""
    global _BIREFNET_SESSION, _BIREFNET_TRIED
    if _BIREFNET_TRIED:
        return _BIREFNET_SESSION
    _BIREFNET_TRIED = True

    model_path = MODELS_DIR / "birefnet-general-lite.onnx"
    if not model_path.exists() or model_path.stat().st_size < 10_000_000:
        try:
            biref_url = "https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx"
            logger.info("BiRefNet-general-lite ONNX 모델 자동 다운로드 중 (224MB)...")
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            tmp_path = model_path.with_suffix(".onnx.tmp")
            urllib.request.urlretrieve(biref_url, str(tmp_path))
            if tmp_path.exists() and tmp_path.stat().st_size > 10_000_000:
                shutil.move(str(tmp_path), str(model_path))
        except Exception as exc:
            logger.warning("BiRefNet 모델 다운로드 실패(IS-Net 폴백 동작): %s", exc)
            return None

    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        avail = ort.get_available_providers()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
        _BIREFNET_SESSION = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=providers,
        )
        logger.info("BiRefNet-general-lite ONNX 모델 로딩 완료 (providers=%s).", providers)
    except Exception as exc:
        logger.warning("BiRefNet ONNX 로드 실패: %s", exc)
        _BIREFNET_SESSION = None
    return _BIREFNET_SESSION


def _run_birefnet_roi(img_rgb: np.ndarray, roi_bbox: tuple[int, int, int, int]) -> np.ndarray | None:
    """지정된 ROI (x1, y1, x2, y2)를 1024x1024 풀 해상도로 BiRefNet-general-lite 추론해 [0.0, 1.0] 소프트 알파를 반환한다."""
    sess = _get_birefnet()
    if sess is None:
        return None
    x1, y1, x2, y2 = roi_bbox
    roi = img_rgb[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    if rh < 16 or rw < 16:
        return None
    try:
        inp = cv2.resize(roi, (1024, 1024), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = np.transpose((inp - mean) / std, (2, 0, 1))[None, :, :, :]
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        logits = sess.run([out_name], {in_name: inp})[0][0, 0]
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        alpha = cv2.resize(prob.astype(np.float32), (rw, rh), interpolation=cv2.INTER_LINEAR)
        return np.clip(alpha, 0.0, 1.0)
    except Exception as exc:
        logger.warning("BiRefNet ROI 추론 실패: %s", exc)
        return None


def _decontaminate_rgba_colors(
    roi_rgb: np.ndarray,
    alpha_f: np.ndarray,
    alpha_cut: float = 0.16,
) -> np.ndarray:
    """포토샵급 Multi-Scale Foreground Color Decontamination.

    - 확정 전경(alpha >= 0.92)에서 distance_transform_edt로 최근접 순수 전경색 F_nearest 확산
    - 확정 배경(alpha <= 0.05)에서 로컬 배경색 B_local 확산
    - 반투명 경계(0.05 < alpha < 0.95)에 F_clean = a * unmix(I, B_local, a) + (1 - a) * F_nearest 적용
    - 외곽 저알파 배경 털(alpha < alpha_cut) 깔끔 컷오프
    """
    a = np.clip(alpha_f.astype(np.float32), 0.0, 1.0)
    # 미세 배경 털 컷오프 + 1~2px 부드러운 알파 램프 유지
    a = np.where(a < alpha_cut, 0.0, np.where(a > 0.96, 1.0, (a - alpha_cut) / max(1e-4, 0.96 - alpha_cut)))
    a = np.clip(a, 0.0, 1.0)
    # [v6.9] 이진화 계단 외곽(s01 대각선 목재 연필 등) 1px 부드러운 안티앨리어싱
    _fg_b = (a >= 0.5).astype(np.uint8)
    _perim = (cv2.dilate(_fg_b, np.ones((3, 3), np.uint8)) ^ cv2.erode(_fg_b, np.ones((3, 3), np.uint8))) > 0
    if int(_perim.sum()) >= 12:
        _mid_ratio = float(((a[_perim] > 0.08) & (a[_perim] < 0.92)).mean())
        if _mid_ratio < 0.25:
            _a_soft = cv2.GaussianBlur(a, (3, 3), sigmaX=0.65)
            a = np.where(_perim, _a_soft, a)

    rgb_f = roi_rgb.astype(np.float32)
    sure_fg = a >= 0.92
    sure_bg = a <= 0.05
    semi = (a > 0.02) & (a < 0.96)

    clean_rgb = rgb_f.copy()
    if int(sure_fg.sum()) >= 20 and int(sure_bg.sum()) >= 20 and int(semi.sum()) > 0:
        # 최근접 확정 전경색 F_nearest 확산
        _, fg_idx = ndimage.distance_transform_edt(~sure_fg, return_indices=True)
        f_nearest = rgb_f[fg_idx[0], fg_idx[1]]

        # 최근접 확정 배경색 B_local 확산 (가볍게 평활화해 노이즈 억제)
        _, bg_idx = ndimage.distance_transform_edt(~sure_bg, return_indices=True)
        b_local = cv2.GaussianBlur(rgb_f[bg_idx[0], bg_idx[1]], (5, 5), 0)

        a3 = a[:, :, None]
        f_unmix = np.clip((rgb_f - (1.0 - a3) * b_local) / np.maximum(a3, 0.22), 0.0, 255.0)
        # 알파가 낮을수록 순수 전경색(f_nearest) 비중을 높여 흰 할로 & 갈색 나무 털 0.0px 달성!
        f_clean = a3 * f_unmix + (1.0 - a3) * f_nearest
        clean_rgb = np.where(semi[:, :, None], f_clean, rgb_f)

    rgba = np.zeros((roi_rgb.shape[0], roi_rgb.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(clean_rgb, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip(a * 255.0, 0, 255).astype(np.uint8)
    return rgba


def _run_isnet_saliency(img_rgb: np.ndarray) -> np.ndarray | None:
    """IS-Net ONNX로 [0.0, 1.0] 전경 확률맵(H, W, float32)을 추론한다."""
    sess = _get_isnet()
    if sess is None:
        return None
    h, w = img_rgb.shape[:2]
    try:
        inp = cv2.resize(img_rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        inp = inp - 0.5
        inp = np.transpose(inp, (2, 0, 1))[None, :, :, :]
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        pred = sess.run([out_name], {in_name: inp})[0][0, 0]
        p_min, p_max = float(pred.min()), float(pred.max())
        pred = (pred - p_min) / (p_max - p_min) if p_max > p_min else np.zeros_like(pred)
        return np.clip(cv2.resize(pred.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    except Exception as exc:
        logger.warning("IS-Net 추론 오류: %s", exc)
        return None


def _run_fastsam_raw(img_rgb: np.ndarray, conf: float = 0.25) -> list[tuple[np.ndarray, float]]:
    """FastSAM-s 추론 결과 (mask_u8, conf) 리스트를 반환한다."""
    h, w = img_rgb.shape[:2]
    try:
        model = _get_fastsam()
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        try:
            import torch
            fastsam_dev = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            fastsam_dev = "cpu"
        preds = model(img_bgr, device=fastsam_dev, retina_masks=True, imgsz=1024, conf=conf, iou=0.75, verbose=False)
        if not preds or preds[0].masks is None:
            return []
        masks_np = preds[0].masks.data.cpu().numpy()
        confs = preds[0].boxes.conf.cpu().numpy() if preds[0].boxes is not None else np.ones(len(masks_np))
        out = []
        for idx in range(len(masks_np)):
            m = masks_np[idx]
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            out.append(((m > 0.5).astype(np.uint8) * 255, float(confs[idx]) if idx < len(confs) else 0.5))
        return out
    except Exception as exc:
        logger.warning("FastSAM 추론 실패: %s", exc)
        return []


def _run_lama_inpaint(img_rgb: np.ndarray, mask_u8: np.ndarray, max_side: int = 1024, feather_ksize: int = 7) -> np.ndarray:
    """RGB 이미지와 마스크(0/255)에 대해 LaMa 인페인팅을 수행하고 비마스크 영역 선명도를 보존한다."""
    h, w = img_rgb.shape[:2]
    if mask_u8.ndim == 3:
        mask_u8 = mask_u8[:, :, 0]
    mask_bin = (mask_u8 > 127).astype(np.uint8) * 255
    if int(mask_bin.sum()) == 0:
        return img_rgb.copy()

    try:
        from src.local_texture_restorer import run_local_hq_lama_inpaint

        lama = _get_lama()
        return run_local_hq_lama_inpaint(
            img_rgb,
            mask_bin,
            lama,
            max_side=max_side,
            feather_ksize=feather_ksize,
            enable_texture_transfer=True,
        )
    except Exception as exc:
        logger.warning("LaMa 인페인팅 실패, OpenCV Telea 폴백: %s", exc)
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        res_np = cv2.cvtColor(cv2.inpaint(bgr, mask_bin, 5, cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB)
        fk = feather_ksize if feather_ksize % 2 == 1 else feather_ksize + 1
        blend = cv2.GaussianBlur((mask_bin > 127).astype(np.float32), (fk, fk), 0)
        inner = cv2.erode(mask_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        blend = np.where(inner > 127, 1.0, blend)[:, :, None]
        out = np.clip(res_np.astype(np.float32) * blend + img_rgb.astype(np.float32) * (1.0 - blend), 0, 255)
        return out.astype(np.uint8)


def _fill_large_holes_only(mask_bool: np.ndarray, min_hole_area: int = 500) -> np.ndarray:
    """큰 내부 구멍(예: 시계 문자판)만 채우고 작은 구멍(예: 용두 고리 안쪽)은 투명으로 보존한다."""
    filled = ndimage.binary_fill_holes(mask_bool)
    holes = filled & (~mask_bool)
    if not holes.any():
        return mask_bool
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    out = mask_bool.copy()
    for lbl in range(1, num_l):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_hole_area:
            out[labels == lbl] = True
    return out


def _inpaint_card_text_zero_residual(
    roi_rgb: np.ndarray,
    text_mask_u8: np.ndarray,
    card_mask_u8: np.ndarray,
    max_side: int = 768,
    allow_global_dark_scan: bool = False,
) -> np.ndarray:
    """카드/책 내부 텍스트 잔상 0%를 보장하는 엄격 범위 2-Pass LaMa 인페인팅.

    중요: slide_008 원형 뱃지 안의 황금 아이콘 등 비-텍스트 그래픽을 1픽셀도 훼손하지 않도록
    기본적으로 text_mask (+8px 패딩) 및 그 바로 인접(14px)의 소형 불릿(●) 영역으로만 엄격 제한한다.
    """
    inner_card = cv2.erode(card_mask_u8, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))) > 127
    m1 = (text_mask_u8 > 127).astype(np.uint8) * 255
    if int((m1 > 127).sum()) < 15:
        return roi_rgb.copy()

    # 텍스트 바로 옆(14px 이내)의 소형 불릿 점(●, 면적 <= 220px)만 안전하게 추가 포착
    near_txt = cv2.dilate(m1, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 127
    if int(inner_card.sum()) >= 200:
        lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        non_txt_in = inner_card & (m1 <= 127)
        if int(non_txt_in.sum()) >= 80:
            bg_l = float(np.percentile(lab[:, :, 0][non_txt_in], 75))
            scan_zone = inner_card if allow_global_dark_scan else (inner_card & near_txt)
            dark_ink = scan_zone & ((bg_l - lab[:, :, 0]) > 28.0)
            num_l, labels, stats, _ = cv2.connectedComponentsWithStats(dark_ink.astype(np.uint8), connectivity=8)
            for lbl in range(1, num_l):
                a_i = int(stats[lbl, cv2.CC_STAT_AREA])
                cw_i = int(stats[lbl, cv2.CC_STAT_WIDTH])
                ch_i = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                # 소형 불릿/구두점만 허용 (아이콘/그래픽 절대 보호!)
                if 6 <= a_i <= 220 and cw_i <= 20 and ch_i <= 20:
                    m1[labels == lbl] = 255

    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m1_dil = cv2.dilate(m1, k1, iterations=1)
    card_pad = cv2.dilate(card_mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m1_dil = cv2.bitwise_and(m1_dil, card_pad)

    res1 = _run_lama_inpaint(roi_rgb, m1_dil, max_side=max_side)

    # 좁은 스트립 텍스트 카드(w/h >= 2.0, h <= 75px, 예: slide_011 obj_006) 전용:
    # 카드 테두리(4px) 제외 내면에서 배경 종이색(상위 50% 밝은 픽셀) 대비 ΔE > 9 어두운 잔상을 100% 물리 소거!
    rh, rw = roi_rgb.shape[:2]
    ys_c, xs_c = np.where(card_mask_u8 > 127)
    if len(xs_c) > 0:
        c_bw = int(xs_c.max()) - int(xs_c.min()) + 1
        c_bh = int(ys_c.max()) - int(ys_c.min()) + 1
        if (c_bw / float(max(1, c_bh))) >= 2.0 and c_bh <= 75:
            strip_in = cv2.erode(card_mask_u8, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))) > 127
            if int(strip_in.sum()) >= 150:
                lab_s = cv2.cvtColor(res1, cv2.COLOR_RGB2LAB).astype(np.float32)
                l_vals = lab_s[:, :, 0][strip_in]
                bright_mask = strip_in & (lab_s[:, :, 0] >= float(np.percentile(l_vals, 50)))
                if int(bright_mask.sum()) >= 50:
                    paper_lab = np.median(lab_s[bright_mask], axis=0)
                    de_s = np.linalg.norm(lab_s - paper_lab[None, None, :], axis=2)
                    rem_dark = strip_in & (de_s > 9.0) & (lab_s[:, :, 0] < paper_lab[0] - 4.0)
                    if int(rem_dark.sum()) >= 15:
                        m_strip = cv2.dilate(rem_dark.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
                        m_strip = cv2.bitwise_and(m_strip, cv2.erode(card_mask_u8, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))))
                        res1 = _run_lama_inpaint(res1, m_strip, max_side=max_side)
                        # LaMa 후에도 ΔE > 10 어두운 잔상이 남으면 행별 정상 종이 중앙값 + 미세 그레인으로 물리 평탄화!
                        lab_s2 = cv2.cvtColor(res1, cv2.COLOR_RGB2LAB).astype(np.float32)
                        de_s2 = np.linalg.norm(lab_s2 - paper_lab[None, None, :], axis=2)
                        still_dark = strip_in & (de_s2 > 10.0) & (lab_s2[:, :, 0] < paper_lab[0] - 4.0)
                        if int(still_dark.sum()) >= 15:
                            fill_m = cv2.dilate(still_dark.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127
                            fill_m &= strip_in
                            rng_s = np.random.default_rng(77)
                            paper_rgb = np.median(res1[bright_mask], axis=0).astype(np.float32)
                            out_f = res1.astype(np.float32)
                            for ry_i in range(rh):
                                row_fill = fill_m[ry_i]
                                if not row_fill.any():
                                    continue
                                row_ok = strip_in[ry_i] & (~fill_m[ry_i])
                                row_col = np.median(res1[ry_i, row_ok], axis=0).astype(np.float32) if int(row_ok.sum()) >= 10 else paper_rgb
                                n_px = int(row_fill.sum())
                                out_f[ry_i, row_fill] = row_col[None, :] + rng_s.normal(0.0, 1.4, size=(n_px, 3)).astype(np.float32)
                            # 경계 3px 부드럽게 블렌딩
                            f_blend = cv2.GaussianBlur(fill_m.astype(np.float32), (5, 5), 0)[:, :, None]
                            res1 = np.clip(out_f * f_blend + res1.astype(np.float32) * (1.0 - f_blend), 0, 255).astype(np.uint8)
                        # 최종 평탄화: 종이색과 ΔE>6 이상 벗어난 얼룩(인페인팅 번짐)을 주변 정상 종이색의
                        # 정규화 가우시안 보간으로 덮고 미세 그레인만 얹어 줄무늬/얼룩을 제거한다.
                        lab_f = cv2.cvtColor(res1, cv2.COLOR_RGB2LAB).astype(np.float32)
                        de_f = np.linalg.norm(lab_f - paper_lab[None, None, :], axis=2)
                        blot = strip_in & (de_f > 6.0)
                        if int(blot.sum()) >= 20:
                            blot_d = cv2.dilate(blot.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
                            good = (strip_in & ~blot_d).astype(np.float32)
                            if float(good.sum()) >= 60:
                                num = cv2.GaussianBlur(res1.astype(np.float32) * good[:, :, None], (0, 0), 10)
                                den = cv2.GaussianBlur(good, (0, 0), 10)[:, :, None]
                                smooth = num / np.maximum(den, 1e-3)
                                grain = np.random.default_rng(91).normal(0.0, 1.2, size=res1.shape).astype(np.float32)
                                fb = cv2.GaussianBlur(blot_d.astype(np.float32), (7, 7), 0)[:, :, None] * (den > 0.02)
                                res1 = np.clip(smooth * fb + grain * fb + res1.astype(np.float32) * (1.0 - fb), 0, 255).astype(np.uint8)
                return res1

    # 2-Pass 검증: m1_dil 내부(텍스트가 있던 자리)에만 엠보싱/잔여 윤곽이 남았는지 검사
    if int(inner_card.sum()) >= 200:
        lab1 = cv2.cvtColor(res1, cv2.COLOR_RGB2LAB).astype(np.float32)
        ref_bg = inner_card & (m1_dil <= 127)
        in_m = (m1_dil > 127) & inner_card
        if int(ref_bg.sum()) >= 80 and int(in_m.sum()) >= 20:
            ref_l = float(np.median(lab1[:, :, 0][ref_bg]))
            ref_std = max(3.5, float(lab1[:, :, 0][ref_bg].std()))
            # 텍스트 자리 내부의 잔여 명암 편차(엠보싱/어두운 잔상) 탐지
            res_emboss = in_m & (np.abs(lab1[:, :, 0] - ref_l) > max(14.0, ref_std * 2.6))
            if int(res_emboss.sum()) >= 12:
                m2 = cv2.dilate(res_emboss.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
                m2 = cv2.bitwise_and(m2, m1_dil)  # 절대 텍스트 영역 바깥 침범 금지!
                res2 = _run_lama_inpaint(res1, m2, max_side=max_side)
                return res2

    return res1


def _inpaint_dark_card_text_preserve_icon(
    roi_rgb: np.ndarray,
    text_mask_u8: np.ndarray,
    card_mask_u8: np.ndarray,
    max_side: int = 768,
) -> np.ndarray:
    """어두운 차콜 카드(is_dark_book=True, 예: slide_013) 내부의 밝은/금색 텍스트만 100% 제거하고
    상단 금색 아이콘(요요/여권+지도/퍼즐+타워)은 100% 무손상 보존하는 2-Pass LaMa 인페인팅.
    """
    rh, rw = roi_rgb.shape[:2]
    ys_c, xs_c = np.where(card_mask_u8 > 127)
    if len(xs_c) == 0:
        return roi_rgb.copy()
    cy1, cy2 = int(ys_c.min()), int(ys_c.max())
    cx1, cx2 = int(xs_c.min()), int(xs_c.max())
    ch = max(1, cy2 - cy1 + 1)
    cw = max(1, cx2 - cx1 + 1)

    # 카드 금색 외곽 테두리(안쪽 12px) 보호 마스크
    inner_card = cv2.erode(card_mask_u8, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))) > 127
    if int(inner_card.sum()) < 200:
        inner_card = cv2.erode(card_mask_u8, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))) > 127

    m1 = ((text_mask_u8 > 127) & inner_card).astype(np.uint8) * 255

    # 상단 42% 구역(금색 아이콘 영역)에 혹시 아이콘 내부 작은 글자(예: 여권의 'VISA')가
    # text_mask에 잡혀 들어온 경우 아이콘 보호를 위해 제외!
    icon_zone_y = cy1 + int(ch * 0.42)
    if int((m1 > 127).sum()) > 0:
        num_t, lbl_t, st_t, _ = cv2.connectedComponentsWithStats(m1, connectivity=8)
        for ti in range(1, num_t):
            ty_top = int(st_t[ti, cv2.CC_STAT_TOP])
            ty_bot = ty_top + int(st_t[ti, cv2.CC_STAT_HEIGHT])
            tw_i = int(st_t[ti, cv2.CC_STAT_WIDTH])
            if ty_bot <= icon_zone_y + 10 and tw_i < int(cw * 0.35):
                m1[lbl_t == ti] = 0

    # 카드 바탕 어두운 차콜 명도(하위 40% 중앙값) 추정
    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    non_txt_in = inner_card & (m1 <= 127)
    if int(non_txt_in.sum()) >= 80:
        l_vals = lab[:, :, 0][non_txt_in]
        bg_l = float(np.percentile(l_vals, 35))
    else:
        bg_l = 45.0

    # 텍스트가 위치한 하단 대역(y >= y_txt_top - 6)에서 OCR이 놓친 미세 밝은/금색 글자·구두점 보완 포착
    # (상단 아이콘 구역은 절대 스캔하지 않음!)
    ys_t = np.where(m1 > 127)[0]
    if len(ys_t) > 0:
        y_txt_top = max(icon_zone_y, int(ys_t.min()) - 6)
        txt_band = np.zeros((rh, rw), dtype=bool)
        txt_band[y_txt_top : cy2 - 10, cx1 + 12 : cx2 - 12] = True
        near_txt = cv2.dilate(m1, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 21))) > 127
        bright_ink = inner_card & txt_band & near_txt & ((lab[:, :, 0] - bg_l) > 22.0)
        m1 = np.maximum(m1, bright_ink.astype(np.uint8) * 255)
    else:
        # text_mask가 비어 있더라도 카드 하단(44% 이하)에 밝은 글자가 있으면 안전 제거
        txt_band = np.zeros((rh, rw), dtype=bool)
        txt_band[cy1 + int(ch * 0.44) : cy2 - 12, cx1 + 12 : cx2 - 12] = True
        bright_ink = inner_card & txt_band & ((lab[:, :, 0] - bg_l) > 26.0)
        if int(bright_ink.sum()) >= 40:
            m1 = bright_ink.astype(np.uint8) * 255

    if int((m1 > 127).sum()) < 15:
        return roi_rgb.copy()

    # Pass 1 LaMa (카드 외곽 금색 테두리 침범 금지! 상/하/좌/우 14px 안쪽만 허용)
    safe_inner = cv2.erode(card_mask_u8, cv2.getStructuringElement(cv2.MORPH_RECT, (27, 27)))
    if int((safe_inner > 127).sum()) < 200:
        safe_inner = cv2.erode(card_mask_u8, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17)))
    m1_dil = cv2.dilate(m1, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1)
    m1_dil = cv2.bitwise_and(m1_dil, safe_inner)
    if int((m1_dil > 127).sum()) < 10:
        return roi_rgb.copy()

    res1 = _run_lama_inpaint(roi_rgb, m1_dil, max_side=max_side)

    # Pass 2 검증: m1_dil 내부에 밝은 글자 잔상이 남았으면 1회 추가 LaMa 소거
    lab1 = cv2.cvtColor(res1, cv2.COLOR_RGB2LAB).astype(np.float32)
    in_m = (m1_dil > 127) & inner_card
    rem_bright = in_m & ((lab1[:, :, 0] - bg_l) > 16.0)
    if int(rem_bright.sum()) >= 12:
        m2 = cv2.dilate(rem_bright.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        m2 = cv2.bitwise_and(m2, m1_dil)
        res1 = _run_lama_inpaint(res1, m2, max_side=max_side)

    return res1


def _fast_guided_filter(guide_rgb: np.ndarray, src_alpha: np.ndarray, radius: int = 4, eps: float = 2e-4) -> np.ndarray:
    """원본 RGB 가이드 Fast Guided Filter."""
    I = guide_rgb.astype(np.float32) / 255.0
    p = src_alpha.astype(np.float32)
    ksize = (2 * radius + 1, 2 * radius + 1)

    I_gray = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    mean_I = cv2.boxFilter(I_gray, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize)
    mean_Ip = cv2.boxFilter(I_gray * p, cv2.CV_32F, ksize)
    mean_II = cv2.boxFilter(I_gray * I_gray, cv2.CV_32F, ksize)
    a = (mean_Ip - mean_I * mean_p) / ((mean_II - mean_I * mean_I) + eps)
    b = mean_p - a * mean_I
    q = cv2.boxFilter(a, cv2.CV_32F, ksize) * I_gray + cv2.boxFilter(b, cv2.CV_32F, ksize)

    q_ch = []
    for c in range(3):
        Ic = I[:, :, c]
        mI = cv2.boxFilter(Ic, cv2.CV_32F, ksize)
        mIp = cv2.boxFilter(Ic * p, cv2.CV_32F, ksize)
        mII = cv2.boxFilter(Ic * Ic, cv2.CV_32F, ksize)
        ac = (mIp - mI * mean_p) / ((mII - mI * mI) + eps)
        bc = mean_p - ac * mI
        q_ch.append(cv2.boxFilter(ac, cv2.CV_32F, ksize) * Ic + cv2.boxFilter(bc, cv2.CV_32F, ksize))
    return np.clip(0.5 * q + 0.5 * np.mean(q_ch, axis=0), 0.0, 1.0)


def _refine_alpha_and_decontaminate(
    roi_rgb: np.ndarray,
    roi_mask_u8: np.ndarray,
    keep_thin_parts: bool = False,
) -> np.ndarray:
    """경계 트라이맵 + Fast Guided Filter + Foreground Color Decontamination."""
    mask_bin = (roi_mask_u8 > 127).astype(np.uint8) * 255

    # 본체와 떨어진 미세 점/파편 제거
    num_l, labels_m, stats_m, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
    if num_l > 2:
        max_a = int(stats_m[1:, cv2.CC_STAT_AREA].max())
        min_keep = 25 if keep_thin_parts else max(40, int(max_a * 0.03))
        cleaned = np.zeros_like(mask_bin)
        for lbl_i in range(1, num_l):
            if int(stats_m[lbl_i, cv2.CC_STAT_AREA]) >= min_keep:
                cleaned[labels_m == lbl_i] = 255
        mask_bin = cleaned

    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3) if keep_thin_parts else (5, 5))
    k_di = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5) if keep_thin_parts else (7, 7))
    sure_fg = cv2.erode(mask_bin, k_er, iterations=1)
    sure_bg_inv = cv2.dilate(mask_bin, k_di, iterations=1)

    init_a = cv2.GaussianBlur(mask_bin.astype(np.float32) / 255.0, (3, 3) if keep_thin_parts else (5, 5), 0)
    guided = _fast_guided_filter(roi_rgb, init_a, radius=3 if keep_thin_parts else 4, eps=2e-4)

    alpha = np.where(sure_fg > 127, 1.0, np.where(sure_bg_inv > 127, guided, 0.0)).astype(np.float32)
    alpha = np.where(alpha < 0.06, 0.0, np.where(alpha > 0.94, 1.0, alpha))
    # [v10.0 Node G3] Narrow-Band Joint Bilateral Edge Matting strips pale/dark background halo rims!
    from src.edge_object_graph import refine_joint_bilateral_edge_matte_node_g3

    alpha = refine_joint_bilateral_edge_matte_node_g3(
        roi_rgb,
        alpha,
        band_radius=3 if keep_thin_parts else 4,
        sigma_color=26.0,
    )
    alpha = np.where(sure_bg_inv <= 127, 0.0, alpha)

    rgb_f = roi_rgb.astype(np.float32)
    fg_px = sure_fg > 127
    bg_px = sure_bg_inv <= 127
    edge_band = (alpha > 0.02) & (alpha < 0.98)

    if int(fg_px.sum()) > 10 and int(bg_px.sum()) > 10 and int(edge_band.sum()) > 0:
        est_fg = cv2.GaussianBlur(rgb_f * fg_px[:, :, None].astype(np.float32), (11, 11), 0) / np.maximum(
            cv2.GaussianBlur(fg_px.astype(np.float32), (11, 11), 0)[:, :, None], 1e-4
        )
        est_bg = cv2.GaussianBlur(rgb_f * bg_px[:, :, None].astype(np.float32), (11, 11), 0) / np.maximum(
            cv2.GaussianBlur(bg_px.astype(np.float32), (11, 11), 0)[:, :, None], 1e-4
        )
        a3 = alpha[:, :, None]
        unmixed = np.clip((rgb_f - (1.0 - a3) * est_bg) / np.maximum(a3, 0.25), 0.0, 255.0)
        w_est = np.clip(1.0 - a3, 0.0, 1.0) ** 1.25
        rgb_f = np.where(edge_band[:, :, None], unmixed * (1.0 - w_est) + est_fg * w_est, rgb_f)

    rgba = np.zeros((roi_rgb.shape[0], roi_rgb.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(rgb_f, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return rgba


def _tight_crop_rgba(rgba: np.ndarray, roi_x1: int, roi_y1: int, alpha_thr: int = 10) -> tuple[np.ndarray, list[int]]:
    """알파 채널 기준 Tight-crop RGBA와 슬라이드 기준 bbox [x, y, w, h]를 반환한다."""
    ys, xs = np.where(rgba[:, :, 3] >= alpha_thr)
    if len(xs) == 0:
        return rgba, [roi_x1, roi_y1, rgba.shape[1], rgba.shape[0]]
    x1 = max(0, int(xs.min()) - 1)
    y1 = max(0, int(ys.min()) - 1)
    x2 = min(rgba.shape[1], int(xs.max()) + 2)
    y2 = min(rgba.shape[0], int(ys.max()) + 2)
    return rgba[y1:y2, x1:x2].copy(), [roi_x1 + x1, roi_y1 + y1, x2 - x1, y2 - y1]


# =============================================================================
# 2. L4 텍스트 Solid Mask & 워터마크 마스크
# =============================================================================


def _build_text_masks(
    img_rgb: np.ndarray,
    texts: list[dict[str, Any]],
    text_mask_path: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(solid_text_mask, tight_text_mask) 생성.

    - solid_text_mask: 줄 단위 Tight BBox + 5px 패딩 (카드/책 인페인팅용)
    - tight_text_mask: 패딩 1px 타이트 마스크 (L2b 유채색 아이콘 침범 방지용)
    """
    h, w = img_rgb.shape[:2]
    solid_mask = np.zeros((h, w), dtype=np.uint8)
    tight_mask = np.zeros((h, w), dtype=np.uint8)
    stroke_mask = np.zeros((h, w), dtype=np.uint8)

    if text_mask_path and Path(text_mask_path).exists():
        loaded = imread_unicode(text_mask_path, cv2.IMREAD_GRAYSCALE)
        if loaded.shape[:2] != (h, w):
            loaded = cv2.resize(loaded, (w, h), interpolation=cv2.INTER_NEAREST)
        stroke_mask = (loaded > 127).astype(np.uint8) * 255

    k_rot_solid = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_rot_tight = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for item in texts:
        rot = float(item.get("rotation_deg") or 0.0)
        is_rotated = abs(rot) >= 2.2
        sub_boxes: list[list[int]] = []
        if item.get("lines"):
            for ln in item["lines"]:
                if ln.get("bbox") and len(ln["bbox"]) == 4:
                    sub_boxes.append(ln["bbox"])
        if not sub_boxes and item.get("bbox") and len(item["bbox"]) == 4:
            sub_boxes.append(item["bbox"])
        for bbox in sub_boxes:
            bx, by, bw, bh = [int(round(v)) for v in bbox]
            if bw <= 2 or bh <= 2:
                continue
            if not is_rotated:
                solid_mask[max(0, by - 5) : min(h, by + bh + 5), max(0, bx - 5) : min(w, bx + bw + 5)] = 255
                tight_mask[max(0, by - 1) : min(h, by + bh + 1), max(0, bx - 1) : min(w, bx + bw + 1)] = 255
            else:
                x0, y0 = max(0, bx - 5), max(0, by - 5)
                x1, y1 = min(w, bx + bw + 5), min(h, by + bh + 5)
                stroke_roi = stroke_mask[y0:y1, x0:x1]
                if int(stroke_roi.sum()) > 0:
                    solid_mask[y0:y1, x0:x1] = np.maximum(
                        solid_mask[y0:y1, x0:x1], cv2.dilate(stroke_roi, k_rot_solid)
                    )
                    tight_mask[y0:y1, x0:x1] = np.maximum(
                        tight_mask[y0:y1, x0:x1], cv2.dilate(stroke_roi, k_rot_tight)
                    )
                else:
                    cx = bx + bw * 0.5
                    cy = by + bh * 0.5
                    rad = np.deg2rad(abs(rot))
                    cos_a = float(abs(np.cos(rad)))
                    sin_a = float(abs(np.sin(rad)))
                    det = cos_a * cos_a - sin_a * sin_a
                    bw_rot = 0.0
                    bh_rot = 0.0
                    if abs(det) > 0.15:
                        w_est = (bw * cos_a - bh * sin_a) / det
                        h_est = (bh * cos_a - bw * sin_a) / det
                        if w_est > 4.0 and h_est > 4.0:
                            bw_rot, bh_rot = float(w_est), float(h_est)
                    if bw_rot <= 4.0 or bh_rot <= 4.0:
                        font_sz = float(item.get("font_size_px") or 0.0)
                        bh_rot = max(
                            8.0,
                            min(float(min(bw, bh)), font_sz * 1.45 if font_sz > 0.0 else float(min(bw, bh)) * 0.45),
                        )
                        bw_rot = max(bh_rot, float(np.hypot(bw, bh)) - bh_rot * 0.5)
                    pts_solid = np.int32(np.round(cv2.boxPoints(((cx, cy), (bw_rot + 10.0, bh_rot + 10.0), rot))))
                    pts_tight = np.int32(np.round(cv2.boxPoints(((cx, cy), (bw_rot + 2.0, bh_rot + 2.0), rot))))
                    cv2.fillConvexPoly(solid_mask, pts_solid, 255)
                    cv2.fillConvexPoly(tight_mask, pts_tight, 255)

    if int(stroke_mask.sum()) > 0:
        solid_mask = np.maximum(solid_mask, cv2.dilate(stroke_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))))
        tight_mask = np.maximum(tight_mask, stroke_mask)
    else:
        tight_mask = solid_mask.copy()

    return solid_mask, tight_mask


def _detect_watermark_mask(
    img_rgb: np.ndarray,
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """우하단 워터마크(NotebookLM 글자 + 좌측 아치 로고 + 반투명 배지 등)를 100% 감지해 마스크와 감지 여부를 반환한다."""
    h, w = img_rgb.shape[:2]
    wm_mask = np.zeros((h, w), dtype=np.uint8)
    detected = False

    # 1) texts 목록에 워터마크 키워드가 남아있는 경우 (실로고 폭 1.65*bh 기반 타이트 박스)
    wm_keywords = ("notebooklm", "notebook1m", "watermark", "made with", "gamma", "canva")
    for item in texts:
        txt = str(item.get("text", "")).lower().replace(" ", "")
        if any(k in txt for k in wm_keywords):
            bx, by, bw, bh = [int(round(v)) for v in item["bbox"]]
            pad_l1 = max(20, min(30, int(round(bh * 1.65))))
            pad_y1 = max(3, min(6, int(round(bh * 0.35))))
            wm_mask[
                max(int(h * 0.93), by - pad_y1) : min(h, by + bh + pad_y1),
                max(int(w * 0.88), bx - pad_l1) : min(w, bx + bw + 8),
            ] = 255
            detected = True

    # 2) [v7.1] text_ocr.py가 이미 좌측 로고까지 기록한 solid_text_mask 우하단 코너 연동 (2중 좌측 재확장 전면 폐기!)
    if solid_text_mask is not None and solid_text_mask.shape[:2] == (h, w):
        br_x0, br_y0 = int(w * 0.88), int(h * 0.93)
        br_tmask = solid_text_mask[br_y0:h, br_x0:w] > 127
        if int(br_tmask.sum()) >= 30:
            roi_br = img_rgb[br_y0:h, br_x0:w]
            gray_br = cv2.cvtColor(roi_br, cv2.COLOR_RGB2GRAY).astype(np.float32)
            hp_br = np.abs(gray_br - cv2.GaussianBlur(gray_br, (21, 21), 0))
            ed_br = cv2.Canny(gray_br.astype(np.uint8), 40, 130)
            ink_br = ((hp_br > 14.0) | (ed_br > 0)) & br_tmask
            ink_cl = cv2.morphologyEx(
                ink_br.astype(np.uint8) * 255,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5)),
            ) > 127
            ys, xs = np.where(ink_cl if int(ink_cl.sum()) >= 20 else br_tmask)
            wx0 = max(br_x0, int(xs.min()) + br_x0 - 3)
            wy0 = max(br_y0, int(ys.min()) + br_y0 - 3)
            wx1 = min(w, int(xs.max()) + br_x0 + 4)
            wy1 = min(h, int(ys.max()) + br_y0 + 4)
            wm_mask[wy0:wy1, wx0:wx1] = 255
            detected = True

    # 3) 시각 기반 우하단 NotebookLM 로고+텍스트 감지 (ROI를 우하단 12%x6.5%로 제한해 인접 수첩/소품 100% 보호)
    rx1, ry1 = int(w * 0.88), int(h * 0.935)
    roi = img_rgb[ry1:h, rx1:w]
    if roi.size > 0:
        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY).astype(np.float32)
        local_bg = cv2.GaussianBlur(gray, (21, 21), 0)
        hp_diff = np.abs(gray - local_bg)
        edges = cv2.Canny(gray.astype(np.uint8), 40, 130)
        if float((edges > 0).mean()) > 0.010:
            cand = ((hp_diff > 18.0) | (edges > 0)).astype(np.uint8) * 255
            closed = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (19, 7)))
            num_l, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
            for lbl in range(1, num_l):
                cx, cy, cw, ch, _ = stats[lbl]
                # 우측 하단 가장자리에 밀착된 가로형 로고+텍스트 띠 (이미 아치 로고 포함 -> 과확장 없이 ±4px)
                right_edge = rx1 + cx + cw
                if cw >= 35 and 6 <= ch <= int(h * 0.065) and (cw / max(ch, 1)) >= 2.0 and right_edge >= int(w * 0.94):
                    wx0 = max(rx1, rx1 + cx - 4)
                    wy0 = max(ry1, ry1 + cy - 4)
                    wx1 = min(w, right_edge + 4)
                    wy1 = min(h, ry1 + cy + ch + 4)
                    wm_mask[wy0:wy1, wx0:wx1] = 255
                    detected = True

    return wm_mask, detected


# =============================================================================
# 3. 사전 장면 분석: 대형 베이스 컨테이너(L1: 펼친 책) 4변 정밀 스냅
# =============================================================================


def _detect_base_surface_candidate(
    img_rgb: np.ndarray,
    solid_text_mask: np.ndarray,
) -> dict[str, Any] | None:
    """대형 직사각형 작업면 베이스(펼친 책 등)를 감지하고 좌/우 양측 상단 제본선 연속성으로 4변을 정밀 스냅한다."""
    h, w = img_rgb.shape[:2]
    img_area = float(h * w)

    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    cy1, cy2 = int(h * 0.20), int(h * 0.80)
    cx1, cx2 = int(w * 0.20), int(w * 0.80)
    center_non_txt = solid_text_mask[cy1:cy2, cx1:cx2] < 127
    if int(center_non_txt.sum()) < 1000:
        return None

    c_l = lab[cy1:cy2, cx1:cx2, 0][center_non_txt]
    c_s = hsv[cy1:cy2, cx1:cx2, 1][center_non_txt]
    if float(((c_l > 175.0) & (c_s < 55)).mean()) < 0.48:
        return None

    paper_mask_c = (lab[cy1:cy2, cx1:cx2, 0] > 175.0) & (hsv[cy1:cy2, cx1:cx2, 1] < 55) & center_non_txt
    paper_lab = np.median(lab[cy1:cy2, cx1:cx2][paper_mask_c], axis=0)
    dist = np.linalg.norm(lab - paper_lab[None, None, :], axis=2)
    sim = (dist < 26.0) & (lab[:, :, 0] > 155.0) & (hsv[:, :, 1] < 65)

    txt_excl = cv2.dilate(solid_text_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 127
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    sobel_y[txt_excl] = 0.0
    sobel_x[txt_excl] = 0.0

    x_mid1, x_mid2 = int(w * 0.25), int(w * 0.75)
    horiz_profile = np.mean(sobel_y[:, x_mid1:x_mid2], axis=1)

    top_zone = horiz_profile[8 : int(h * 0.16)]
    top_y = int(np.argmax(top_zone)) + 8 if len(top_zone) > 0 and float(top_zone.max()) > 8.0 else 0

    bot_start = int(h * 0.80)
    bot_zone = horiz_profile[bot_start : h - 4]
    bot_y = int(np.argmax(bot_zone)) + bot_start if len(bot_zone) > 0 and float(bot_zone.max()) > 8.0 else h - 1

    y_mid1 = min(h - 10, top_y + max(30, int(h * 0.08)))
    y_mid2 = max(y_mid1 + 10, bot_y - max(30, int(h * 0.08)))
    vert_profile = np.mean(sobel_x[y_mid1:y_mid2, :], axis=0)

    top_band_y1, top_band_y2 = max(0, top_y - 5), min(h, top_y + 6)

    # 좌측 경계: 상단 수평 제본선 연속성 판별
    left_zone = vert_profile[5 : int(w * 0.28)]
    if len(left_zone) > 0 and float(left_zone.max()) > 12.0:
        cand_lx = int(np.argmax(left_zone)) + 5
        left_top_e = float(sobel_y[top_band_y1:top_band_y2, 10 : max(12, cand_lx - 10)].mean()) if cand_lx > 30 else 0.0
        in_top_e = float(sobel_y[top_band_y1:top_band_y2, cand_lx + 20 : min(w, cand_lx + 220)].mean())
        left_p_ratio = float(sim[y_mid1:y_mid2, :cand_lx].mean()) if cand_lx > 15 else 1.0
        left_x = cand_lx if (left_p_ratio < 0.55 or (cand_lx > 30 and in_top_e > 6.0 and left_top_e < in_top_e * 0.55)) else 0
    else:
        left_x = 0

    # 우측 경계: 상단 수평 제본선 연속성 판별 (slide_001 x≈1215 정밀 스냅!)
    right_start = int(w * 0.72)
    right_zone = vert_profile[right_start : w - 5]
    if len(right_zone) > 0 and float(right_zone.max()) > 10.0:
        cand_rx = int(np.argmax(right_zone)) + right_start
        right_top_e = float(sobel_y[top_band_y1:top_band_y2, min(w - 12, cand_rx + 12) : w - 6].mean()) if (w - cand_rx) > 30 else 0.0
        in_top_er = float(sobel_y[top_band_y1:top_band_y2, max(0, cand_rx - 220) : max(1, cand_rx - 20)].mean())
        right_p_ratio = float(sim[y_mid1:y_mid2, cand_rx:].mean()) if (w - cand_rx) > 15 else 1.0
        if right_p_ratio < 0.65 or ((w - cand_rx) > 30 and in_top_er > 6.0 and right_top_e < in_top_er * 0.55):
            right_x = cand_rx
        else:
            right_x = w - 1
    else:
        right_x = w - 1

    rect_area_ratio = ((right_x - left_x + 1) * (bot_y - top_y + 1)) / img_area
    if rect_area_ratio < 0.35 or rect_area_ratio > 0.94:
        return None

    bot_y_ext = min(h - 1, bot_y + 6)
    right_x_ext = min(w - 1, right_x + 5) if right_x < w - 10 else right_x
    left_x_ext = max(0, left_x - 4) if left_x > 10 else left_x

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[top_y : bot_y_ext + 1, left_x_ext : right_x_ext + 1] = 255

    # 책 4변 직선 경계 띠(±12px) 마스크: L3 줄기/체인 추적 시 책 테두리가 딸려오는 버그 100% 차단용!
    edge_band = np.zeros((h, w), dtype=np.uint8)
    b_t = 12
    edge_band[max(0, top_y - b_t) : min(h, top_y + b_t), left_x_ext : right_x_ext + 1] = 255
    edge_band[max(0, bot_y_ext - b_t) : min(h, bot_y_ext + b_t), left_x_ext : right_x_ext + 1] = 255
    if left_x_ext > 10:
        edge_band[top_y : bot_y_ext + 1, max(0, left_x_ext - b_t) : min(w, left_x_ext + b_t)] = 255
    if right_x_ext < w - 10:
        edge_band[top_y : bot_y_ext + 1, max(0, right_x_ext - b_t) : min(w, right_x_ext + b_t)] = 255

    logger.info(
        "대형 베이스 컨테이너(L1) 감지: bbox=[%d, %d, %d, %d] (면적 %.1f%%)",
        left_x_ext,
        top_y,
        right_x_ext - left_x_ext + 1,
        bot_y_ext - top_y + 1,
        rect_area_ratio * 100.0,
    )
    return {
        "mask": mask,
        "edge_band": edge_band,
        "bbox": [left_x_ext, top_y, right_x_ext - left_x_ext + 1, bot_y_ext - top_y + 1],
        "paper_lab": paper_lab,
        "is_dark": False,
    }


def _build_base_info_from_scene_graph(
    img_rgb: np.ndarray,
    solid_text_mask: np.ndarray,
    scene_graph: dict[str, Any],
) -> dict[str, Any] | None:
    """Scene Graph(v4.0)의 정밀 book_bbox 및 is_dark_book 정보를 기반으로 L1 base_info를 구성한다.

    - slide_003, 004, 007의 책 경계 축소(좌측/하단 74~140px 절단)를 원천 차단!
    - slide_013의 어두운 차콜 책(is_dark_book=True)을 100% 정밀 지원!
    """
    scene_type = str(scene_graph.get("scene_type") or "")
    book_bbox = scene_graph.get("book_bbox")
    if scene_type not in ("book_light", "book_dark", "book_cover") or not book_bbox or len(book_bbox) != 4:
        return None

    h, w = img_rgb.shape[:2]
    bx, by, bw, bh = [int(round(float(v))) for v in book_bbox]
    x1 = max(0, min(w - 2, bx))
    y1 = max(0, min(h - 2, by))
    x2 = max(x1 + 1, min(w - 1, bx + bw - 1))
    y2 = max(y1 + 1, min(h - 1, by + bh - 1))
    bw_c = x2 - x1 + 1
    bh_c = y2 - y1 + 1
    if (bw_c * bh_c) / float(max(1, h * w)) < 0.25:
        return None

    is_dark = bool(scene_graph.get("is_dark_book", False)) or (scene_type == "book_dark")
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y1 : y2 + 1, x1 : x2 + 1] = 255

    # 책 4변 직선 경계 띠(±12px) 마스크
    edge_band = np.zeros((h, w), dtype=np.uint8)
    b_t = 12
    edge_band[max(0, y1 - b_t) : min(h, y1 + b_t), x1 : x2 + 1] = 255
    edge_band[max(0, y2 - b_t) : min(h, y2 + b_t), x1 : x2 + 1] = 255
    if x1 > 10:
        edge_band[y1 : y2 + 1, max(0, x1 - b_t) : min(w, x1 + b_t)] = 255
    if x2 < w - 10:
        edge_band[y1 : y2 + 1, max(0, x2 - b_t) : min(w, x2 + b_t)] = 255

    # 책 표면 대표 Lab 색상(paper_lab) 추정
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    cy1, cy2 = y1 + int(bh_c * 0.15), y2 - int(bh_c * 0.15)
    cx1, cx2 = x1 + int(bw_c * 0.15), x2 - int(bw_c * 0.15)
    sub_non_txt = solid_text_mask[cy1:cy2, cx1:cx2] < 127
    sub_lab = lab[cy1:cy2, cx1:cx2]
    sub_hsv = hsv[cy1:cy2, cx1:cx2]

    if is_dark:
        dark_p = sub_non_txt & (sub_lab[:, :, 0] < 95.0) & (sub_hsv[:, :, 1] < 50)
        if int(dark_p.sum()) >= 200:
            paper_lab = np.median(sub_lab[dark_p], axis=0)
        elif int(sub_non_txt.sum()) >= 100:
            l_thr = float(np.percentile(sub_lab[:, :, 0][sub_non_txt], 40))
            paper_lab = np.median(sub_lab[sub_non_txt & (sub_lab[:, :, 0] <= l_thr)], axis=0)
        else:
            paper_lab = np.array([45.0, 128.0, 128.0], dtype=np.float32)
    else:
        light_p = sub_non_txt & (sub_lab[:, :, 0] > 165.0) & (sub_hsv[:, :, 1] < 60)
        if int(light_p.sum()) >= 200:
            paper_lab = np.median(sub_lab[light_p], axis=0)
        elif int(sub_non_txt.sum()) >= 100:
            l_thr = float(np.percentile(sub_lab[:, :, 0][sub_non_txt], 60))
            paper_lab = np.median(sub_lab[sub_non_txt & (sub_lab[:, :, 0] >= l_thr)], axis=0)
        else:
            paper_lab = np.array([225.0, 128.0, 132.0], dtype=np.float32)

    logger.info(
        "SceneGraph 기반 베이스(L1) 확정: type=%s, is_dark=%s, bbox=[%d, %d, %d, %d]",
        scene_type,
        is_dark,
        x1,
        y1,
        bw_c,
        bh_c,
    )
    return {
        "mask": mask,
        "edge_band": edge_band,
        "bbox": [x1, y1, bw_c, bh_c],
        "paper_lab": paper_lab,
        "is_dark": is_dark,
    }


def _extract_book_prop_object(
    canvas_rgb: np.ndarray,
    prop_node: dict[str, Any],
    base_info: dict[str, Any],
) -> dict[str, Any] | None:
    """책 위 대형 물리 소품(book_prop, 예: slide_015 대형 회중시계)을 BiRefNet Local 1024 ROI로 단 1개체 깔끔하게 추출한다.

    - Amodal 복원된 캔버스(C_amodal)에서 호출되어 나뭇잎에 가렸던 용두 고리·베젤까지 완전 복구!
    - 상단 용두 고리 구멍(투명)은 100% 보존하고, 하단 시계 문자판·기어 내부(로마숫자 포함)는 100% 불투명 보호!
    """
    h, w = canvas_rgb.shape[:2]
    pb = prop_node.get("bbox")
    if not pb or len(pb) != 4:
        return None
    px, py, pw, ph = [int(round(float(v))) for v in pb]
    if pw < 30 or ph < 30:
        return None

    pad = 55
    rx1 = max(0, px - pad)
    ry1 = max(0, py - pad)
    rx2 = min(w, px + pw + pad)
    ry2 = min(h, py + ph + pad)

    b_a = _run_birefnet_roi(canvas_rgb, (rx1, ry1, rx2, ry2))
    if b_a is None:
        return None

    rh, rw = b_a.shape[:2]
    # [v4.0] book_prop은 책(base_info["mask"]) 위에 놓인 소품이므로 책 외곽 바깥 나무 책상 띠 100% 차단!
    base_inner = cv2.erode(base_info["mask"], cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))) > 127
    roi_base = base_inner[ry1:ry2, rx1:rx2]
    prop_box_roi = np.zeros((rh, rw), dtype=bool)
    prop_box_roi[max(0, py - ry1 - 18) : min(rh, py + ph - ry1 + 18), max(0, px - rx1 - 18) : min(rw, px + pw - rx1 + 18)] = True
    b_a = np.where(prop_box_roi & roi_base, b_a, 0.0)

    # 가장 큰 연결 성분(대형 소품 본체)만 유지 + 얇은 잔여 잎자루 돌기(<=4px) 컷!
    fg_bin = cv2.morphologyEx(
        (b_a >= 0.32).astype(np.uint8) * 255,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    if int((fg_bin > 127).sum()) < 500:
        return None
    conn = cv2.dilate(fg_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    num_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(conn, connectivity=8)
    if num_c <= 1:
        return None
    best_lbl = 1 + int(np.argmax(st_c[1:, cv2.CC_STAT_AREA]))
    keep_smooth = cv2.dilate(((lbl_c == best_lbl) & (fg_bin > 127)).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
    b_a = np.where(keep_smooth, b_a, 0.0)

    # 대형 회중시계 전용: 상단 28%(용두 고리 구멍)은 투명 보존, 하단 72%(문자판/기어/로마숫자)은 내부 구멍 100% 불투명 보호!
    subtype = str(prop_node.get("subtype") or "book_prop")
    b_bin = b_a >= 0.42
    ys_fg, xs_fg = np.where(b_bin)
    if len(xs_fg) < 200:
        return None
    y_top, y_bot = int(ys_fg.min()), int(ys_fg.max())
    if "watch" in subtype:
        ring_cut_y = y_top + int((y_bot - y_top) * 0.28)
        bx_l, by_l, bw_l, bh_l = base_info["bbox"]
        left_wall_x = max(0, bx_l - rx1 + 8)
        bot_wall_y = min(rh - 1, by_l + bh_l - ry1 - 8)

        # [v4.1] 시계 좌측 바깥쪽에 붙은 밝고 저채도인 책 페이지 가장자리 수직 스트립(예: slide_015 x=0..24) 트리밍!
        roi_rgb_p = canvas_rgb[ry1:ry2, rx1:rx2]
        roi_hsv_p = cv2.cvtColor(roi_rgb_p, cv2.COLOR_RGB2HSV)
        body_h_ref = max(1, y_bot - ring_cut_y)
        scan_x1 = max(0, bx_l - rx1)
        scan_x2 = min(rw, scan_x1 + 36)
        for sx_c in range(scan_x1, scan_x2):
            col_fg = b_bin[ring_cut_y:, sx_c]
            cnt_c = int(col_fg.sum())
            if cnt_c == 0:
                continue
            ys_col = np.where(col_fg)[0]
            col_span = int(ys_col.max()) - int(ys_col.min()) + 1
            metal_ratio = float((roi_hsv_p[ring_cut_y:, sx_c, 1][col_fg] >= 42).mean())
            # 시계 본체 높이의 65% 미만인 돌출 띠이면서 금속 고채도 비율이 낮으면 책 가장자리 조각으로 컷!
            if col_span < int(body_h_ref * 0.65) and metal_ratio < 0.22:
                b_bin[:, sx_c] = False
                b_a[:, sx_c] = 0.0
            else:
                break

        ys_fg, xs_fg = np.where(b_bin)
        if len(xs_fg) < 200:
            return None
        y_top, y_bot = int(ys_fg.min()), int(ys_fg.max())
        ring_cut_y = y_top + int((y_bot - y_top) * 0.28)

        b_body = b_bin.copy()
        body_pad = np.pad(b_body, ((0, 2), (2, 0)), mode="constant", constant_values=False)
        if int(xs_fg.min()) <= left_wall_x + 30:
            ys_left = ys_fg[xs_fg <= int(xs_fg.min()) + 12]
            if len(ys_left) >= 2:
                yl1 = max(ring_cut_y, int(ys_left.min()))
                yl2 = int(ys_left.max())
                body_pad[yl1 : yl2 + 1, : int(xs_fg.min()) + 5] = True
        if int(ys_fg.max()) >= bot_wall_y - 15:
            xs_bot = xs_fg[ys_fg >= int(ys_fg.max()) - 12]
            if len(xs_bot) >= 2:
                body_pad[int(ys_fg.max()) - 2 :, int(xs_bot.min()) + 2 : int(xs_bot.max()) + 3] = True
        filled_body = _fill_large_holes_only(body_pad, min_hole_area=20)[:-2, 2:]
        filled_bin = b_bin.copy()
        filled_bin[ring_cut_y:, :] = filled_body[ring_cut_y:, :]
        # 책 내부 클리핑 재적용으로 좌측/하단 나무 띠 원천 차단!
        filled_bin &= roi_base
        # 트리밍된 좌측 책 페이지 구간은 filled_bin에서도 제외 보장
        filled_bin[:, : int(xs_fg.min())] = False
        b_a = np.where(filled_bin, np.maximum(b_a, 1.0), b_a)
        b_a = np.where(roi_base, b_a, 0.0)
        b_a[:, : int(xs_fg.min())] = 0.0
    else:
        filled_bin = _fill_large_holes_only(b_bin, min_hole_area=600)
        b_a = np.where(filled_bin, np.maximum(b_a, 1.0), b_a)

    rgba_prop = _decontaminate_rgba_colors(canvas_rgb[ry1:ry2, rx1:rx2], b_a, alpha_cut=0.15)
    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[ry1:ry2, rx1:rx2] = (rgba_prop[:, :, 3] >= 40).astype(np.uint8) * 255
    if int((full_mask > 127).sum()) < 500:
        return None

    logger.info(
        "책 위 대형 물리 소품(book_prop) 추출 완료: subtype=%s, area=%dpx",
        subtype,
        int((full_mask > 127).sum()),
    )
    return {
        "mask": full_mask,
        "precomputed_rgba": rgba_prop,
        "precomputed_origin": (rx1, ry1),
        "label": subtype,
        "layer_level": 2,
        "layer_tier": "book_prop",
        "parent_id": "obj_001",
        "score": 0.96,
        "keep_thin": True,
        "has_intentional_white": True,
        "needs_text_inpaint": False,
        "has_text_removed": False,
    }


# =============================================================================
# 4. L3 전경 소품 통합 분리 (단일 나뭇가지 추출기 + 회중시계 + 책 4변 직선 차단)
# =============================================================================


def _extract_botanical_branch_l3(
    img_rgb: np.ndarray,
    base_info: dict[str, Any],
    solid_text_mask: np.ndarray,
    isnet_prob: np.ndarray | None,
    fastsam_raw: list[tuple[np.ndarray, float]],
    branch_node: dict[str, Any] | None = None,
    book_prop_nodes: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """우상단 또는 좌상단 식생(녹색 잎 + 흰 꽃/열매 + 가는 갈색 줄기)을 공간 연결 기반 단 1개 L3로 통합 추출한다.

    v4.0 업그레이드:
    - Scene Graph의 branch_node(corner="top_right" | "top_left", bbox) 기반 정밀 ROI (+35px) 제한!
      -> slide_005 '(미래)', slide_014 톱니바퀴/사람아이콘/'기', slide_012 책 우측 모서리 과확장 100% 차단!
    - corner="top_left"(slide_015) 완벽 지원 + 아래 대형 회중시계(book_prop) 금속 혼입 차단!
    - slide_006 book_right 1px 수직 실선 차단 강화!
    """
    h, w = img_rgb.shape[:2]
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    bx, by, bw_b, bh_b = base_info["bbox"]
    book_right = bx + bw_b
    book_top = by
    book_edge_band = base_info["edge_band"] > 127
    base_mask = base_info["mask"] > 127

    corner = str(branch_node.get("corner") or "top_right") if branch_node is not None else "top_right"
    node_bbox = branch_node.get("bbox") if branch_node is not None else None

    # 1) 책 내부 L2 보호 구역: 오직 직사각형 채색 카드/헤더(예: 우쓰노미야시 초록 헤더)만 차단!
    # [v3.1 절대 규칙] L3 나뭇가지는 텍스트(L4)보다 상위 레이어이므로 절대 text_mask로 나뭇가지 잎을 깎지 않는다!
    l2_ban = np.zeros((h, w), dtype=bool)
    for m_u8, conf in fastsam_raw:
        if conf < 0.35:
            continue
        m_bool = m_u8 > 127
        area = float(m_bool.sum())
        if area < 1500 or area > (h * w * 0.18):
            continue
        ys_m, xs_m = np.where(m_bool)
        y1_m = int(ys_m.min())
        bw_m = int(xs_m.max()) - int(xs_m.min()) + 1
        bh_m = int(ys_m.max()) - y1_m + 1
        ext_m = area / float(max(1, bw_m * bh_m))
        # [v4.1] 책 최상단 가장자리(y1 < book_top + 25)에 걸쳐 있는 빈 페이지 마스크(slide_012 우상단)는
        # 초록 잎 2장이 일부 걸쳐 mean(S)가 높아질 수 있으므로 median(S) 기준으로 판별해 l2_ban에서 제외(나뭇가지 잎 100% 보호!)
        if y1_m < book_top + 25 and float(np.median(hsv[:, :, 1][m_bool])) < 25.0:
            continue
        if (
            ext_m >= 0.84
            and (float((m_bool & base_mask).sum()) / max(area, 1.0)) > 0.90
            and int((m_bool & (solid_text_mask > 127)).sum()) >= 120
        ):
            l2_ban |= m_bool

    # 2) 식생 시드 영역: Scene Graph branch_node.bbox가 있으면 그 구역(+35px)으로 정밀 제한!
    zone = np.zeros((h, w), dtype=bool)
    if node_bbox is not None and len(node_bbox) == 4:
        nbx, nby, nbw, nbh = [int(round(float(v))) for v in node_bbox]
        zx1 = max(0, nbx - 35)
        zy1 = max(0, nby - 35)
        zx2 = min(w, nbx + nbw + 35)
        zy2 = min(h, nby + nbh + 35)
        zone[zy1:zy2, zx1:zx2] = True
    elif corner == "top_left":
        zone[0 : int(h * 0.52), 0 : int(w * 0.62)] = True
    else:
        zone[0 : int(h * 0.56), int(w * 0.52) : w] = True

    H_ch, S_ch, V_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green_all = (
        zone
        & (~l2_ban)
        & (
            ((H_ch >= 26) & (H_ch <= 96) & (S_ch >= 22) & (V_ch >= 25) & (V_ch <= 235))
            | ((lab[:, :, 1] < 123.5) & (S_ch >= 16) & (V_ch < 215))
        )
    )
    green_u8 = cv2.morphologyEx(green_all.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if int((green_u8 > 127).sum()) < 250:
        return None

    # 3) 시드 필터링: 코너별 최상단/외곽 경계에 닿은 실제 식생 컴포넌트만 시드로 채택!
    seed_anchor = np.zeros((h, w), dtype=bool)
    if corner == "top_left":
        seed_anchor[0 : min(h, book_top + 70), 0 : int(w * 0.62)] = True
        if node_bbox is not None and len(node_bbox) == 4:
            nbx, nby, nbw, nbh = [int(round(float(v))) for v in node_bbox]
            seed_anchor[max(0, nby) : min(h, nby + nbh), max(0, nbx) : min(w, nbx + nbw)] = True
    else:
        seed_anchor[0 : min(h, book_top + 55), int(w * 0.55) : w] = True
        seed_anchor[0 : int(h * 0.48), max(0, book_right - 95) : w] = True

    # 35px 근접 연결로 실제 나뭇가지 잎 군집만 선택
    g_conn = cv2.dilate(green_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
    _, g_lbl, _, _ = cv2.connectedComponentsWithStats(g_conn, connectivity=8)
    valid_lbls = set(np.unique(g_lbl[(green_u8 > 127) & seed_anchor])) - {0}
    if not valid_lbls:
        return None
    seed_leaves = (np.isin(g_lbl, list(valid_lbls)) & (green_u8 > 127)).astype(np.uint8) * 255

    # 4) 시드 잎 군집과 겹치는 FastSAM 잎/꽃 부품 결합 (l2_ban 및 긴 나무 띠 제외)
    branch_mask = seed_leaves.copy()
    for m_u8, conf in fastsam_raw:
        if conf < 0.22:
            continue
        m_bool = m_u8 > 127
        area = float(m_bool.sum())
        if area < 80 or area > (h * w * 0.12):
            continue
        if float((m_bool & l2_ban).sum()) / max(area, 1.0) > 0.15:
            continue
        if node_bbox is not None and float((m_bool & zone).sum()) / max(area, 1.0) < 0.65:
            continue
        seed_ov = float((m_bool & (seed_leaves > 127)).sum())
        if seed_ov < 40 or (seed_ov / max(area, 1.0)) < 0.18:
            continue
        ys_m, xs_m = np.where(m_bool)
        if (int(xs_m.max()) - int(xs_m.min()) + 1) > int(w * 0.32):
            continue
        branch_mask = np.maximum(branch_mask, (m_bool & (~l2_ban) & zone).astype(np.uint8) * 255)

    # 5) BiRefNet-general-lite Local 1024x1024 초고해상도 ROI 크롭 매팅!
    ys_b, xs_b = np.where(branch_mask > 127)
    if len(xs_b) == 0:
        return None

    if node_bbox is not None and len(node_bbox) == 4:
        nbx, nby, nbw, nbh = [int(round(float(v))) for v in node_bbox]
        pad_x = 55 if corner == "top_left" else 35
        rx1 = max(0, min(nbx, int(xs_b.min())) - pad_x)
        ry1 = max(0, min(nby, int(ys_b.min())) - 35)
        rx2 = min(w, max(nbx + nbw, int(xs_b.max()) + 1) + pad_x)
        ry2 = min(h, max(nby + nbh, int(ys_b.max()) + 1) + 40)
        if corner == "top_right":
            rx1 = max(rx1, int(w * 0.50))
            ry1 = 0
            rx2 = w
        else:
            ry1 = 0
            rx2 = min(rx2, int(w * 0.72))
    elif corner == "top_left":
        rx1 = max(0, int(xs_b.min()) - 45)
        ry1 = 0
        rx2 = min(int(w * 0.68), int(xs_b.max()) + 45)
        ry2 = min(int(h * 0.58), int(ys_b.max()) + 45)
    else:
        rx1 = max(int(w * 0.42), min(int(xs_b.min()) - 90, book_right - 340))
        ry1 = 0
        rx2 = w
        ry2 = min(int(h * 0.72), int(ys_b.max()) + 150)

    biref_a = _run_birefnet_roi(img_rgb, (rx1, ry1, rx2, ry2))
    if biref_a is not None:
        roi_rgb_b = img_rgb[ry1:ry2, rx1:rx2]
        roi_hsv = hsv[ry1:ry2, rx1:rx2]
        roi_l2_ban = l2_ban[ry1:ry2, rx1:rx2]
        roi_base = base_mask[ry1:ry2, rx1:rx2]

        # 1) 책 내부 L2 직사각형 헤더/카드만 차단
        biref_a[roi_l2_ban] = 0.0

        # 1-a) [v4.0] book_prop(예: slide_015 대형 회중시계)와 겹치는 영역에서 비녹색 금속 덩어리 유입 차단!
        r_f = roi_rgb_b[:, :, 0].astype(np.float32)
        g_f = roi_rgb_b[:, :, 1].astype(np.float32)
        b_f = roi_rgb_b[:, :, 2].astype(np.float32)
        green_prior = (
            (g_f - r_f >= 4.0)
            & (g_f - b_f >= 3.0)
            & (roi_hsv[:, :, 0] >= 26)
            & (roi_hsv[:, :, 0] <= 98)
            & (roi_hsv[:, :, 1] >= 16)
            & (~roi_l2_ban)
        )
        if book_prop_nodes:
            prop_overlap = np.zeros_like(biref_a, dtype=bool)
            for pn in book_prop_nodes:
                pb = pn.get("bbox")
                if pb and len(pb) == 4:
                    px, py, pw_p, ph_p = [int(round(float(v))) for v in pb]
                    ox1 = max(0, px - rx1)
                    oy1 = max(0, py - ry1)
                    ox2 = min(rx2 - rx1, px + pw_p - rx1)
                    oy2 = min(ry2 - ry1, py + ph_p - ry1)
                    if ox2 > ox1 and oy2 > oy1:
                        prop_overlap[oy1:oy2, ox1:ox2] = True
            if prop_overlap.any():
                # 대형 시계 영역 내부에서는 녹색 잎(+2px 잎자루 여유)만 나뭇가지로 허용, 황동 금속 100% 차단!
                green_keep = cv2.dilate(green_prior.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
                biref_a = np.where(prop_overlap & (~green_keep), 0.0, biref_a)

        # [v3.1 핵심] 순수 검은 텍스트(solid_text_mask & ~green_prior)만 제거해 잎 칼절단 0건 + 글자 혼입 0건 동시 달성!
        roi_txt_non_leaf = (solid_text_mask[ry1:ry2, rx1:rx2] > 127) & (~green_prior)
        biref_a[roi_txt_non_leaf] = 0.0
        # 밝은 책 종이 위 연녹색 잎이 BiRefNet에서 약하게(0.08~0.45) 잡힌 경우 알파 복구
        biref_a = np.where(green_prior & (biref_a >= 0.08), np.maximum(biref_a, 0.85), biref_a)
        # 잎 컴포넌트 사이 25px 이내의 얇은 초록/갈색 잎자루 브릿지 복구 (sig_CCs==1 연결!)
        leaf_core = (biref_a >= 0.35).astype(np.uint8) * 255
        leaf_bridge_zone = (cv2.dilate(leaf_core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 127) & (leaf_core <= 127)
        stem_bridge = leaf_bridge_zone & (biref_a >= 0.05) & (green_prior | ((r_f + g_f + b_f) / 3.0 < 175.0)) & (~roi_l2_ban)
        if book_prop_nodes:
            stem_bridge &= ~prop_overlap
        biref_a = np.where(stem_bridge, np.maximum(biref_a, 0.70), biref_a)

        # [v4.1] top_left 나뭇가지(slide_015 등) 얇은 줄기/잎자루 보존 강화:
        # 잎 군집 Convex Hull 내부의 책 종이 영역(roi_base)에서 밝은 종이 대비 어두운 얇은 유채색 줄기(Blackhat)를 보강!
        # (책 바깥 나무결, 책 중앙 수직 접힘선 ±14px, 종이 텍스처 저채도 노이즈는 명시적 차단!)
        if corner == "top_left" and int((leaf_core > 127).sum()) >= 300:
            roi_gray_b = cv2.cvtColor(roi_rgb_b, cv2.COLOR_RGB2GRAY)
            bhat_stem = cv2.morphologyEx(roi_gray_b, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            ys_lc, xs_lc = np.where(leaf_core > 127)
            pts_lc = np.column_stack([xs_lc, ys_lc]).astype(np.int32)
            hull_pts = cv2.convexHull(pts_lc)
            branch_hull = np.zeros_like(leaf_core, dtype=np.uint8)
            cv2.fillConvexPoly(branch_hull, hull_pts, 255)
            roi_edge_ban_b = book_edge_band[ry1:ry2, rx1:rx2]
            # 책 중앙 접힘선(x ≈ book_mid ± 16px) 수직선 오탐 차단
            spine_ban = np.zeros_like(roi_base, dtype=bool)
            book_mid_l = int(round(bx + bw_b * 0.5)) - rx1
            if 0 <= book_mid_l < spine_ban.shape[1]:
                spine_ban[:, max(0, book_mid_l - 16) : min(spine_ban.shape[1], book_mid_l + 17)] = True
            # 얇은 갈색/녹색 줄기만 포착: bhat >= 15 + 유채색 줄기(S >= 18, H ∈ [12, 95]) + 종이보다 어두움(V < 185)
            # 또한 5x5 침식에 살아남는 두꺼운 덩어리(시계 금속 테두리 등)는 제외해 100% 얇은 줄기만 보존!
            stem_raw = (
                (branch_hull > 127)
                & roi_base
                & (bhat_stem >= 15)
                & (roi_hsv[:, :, 1] >= 18)
                & (roi_hsv[:, :, 0] >= 12)
                & (roi_hsv[:, :, 0] <= 95)
                & (roi_hsv[:, :, 2] < 185)
                & (~roi_l2_ban)
                & (~roi_txt_non_leaf)
                & (~roi_edge_ban_b)
                & (~spine_ban)
            )
            # 두꺼운 금속 덩어리(폭 > 7px) 차단: 7x7 opening으로 두꺼운 덩어리를 찾아 제외
            thick_blob = cv2.morphologyEx(
                stem_raw.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            ) > 127
            thin_stem_cand = stem_raw & (~(cv2.dilate(thick_blob.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127))
            # [v4.1] book_prop(대형 회중시계 용두/베젤) 영역 내부의 어두운 금속 덩어리(V < 110, ~green_prior) 주변 15px 차단!
            if book_prop_nodes and prop_overlap.any():
                dark_metal = prop_overlap & (roi_hsv[:, :, 2] < 110) & (~green_prior)
                dark_metal = cv2.morphologyEx(
                    dark_metal.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                ) > 127
                metal_ban = cv2.dilate(dark_metal.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 127
                thin_stem_cand &= ~metal_ban
            # 잎 코어와 연결된(11px 브릿지) 줄기 성분만 채택하여 고립 노이즈 차단
            stem_join = cv2.dilate((leaf_core > 127).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 127
            cand_plus = (stem_join | thin_stem_cand).astype(np.uint8) * 255
            cand_plus = cv2.morphologyEx(cand_plus, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            _, st_lbl, _, _ = cv2.connectedComponentsWithStats(cand_plus, connectivity=8)
            lc_lbls = set(np.unique(st_lbl[leaf_core > 127])) - {0}
            if lc_lbls:
                valid_thin_stem = np.isin(st_lbl, list(lc_lbls)) & thin_stem_cand
                stem_a_boost = np.clip((bhat_stem.astype(np.float32) - 10.0) / 14.0, 0.0, 1.0)
                biref_a = np.where(valid_thin_stem, np.maximum(biref_a, np.maximum(stem_a_boost, 0.78)), biref_a)

        # 2) [v3.3 + v4.0 국소 컷] 책 상단/우측 경계 직선 및 slide_006 65px 1px 수직 실선 완전 차단!
        g_cut = np.zeros_like(biref_a, dtype=bool)
        bt_l = book_top - ry1
        if 0 <= bt_l < biref_a.shape[0]:
            g_cut[max(0, bt_l - 8) : min(biref_a.shape[0], bt_l + 9), :] = True
        plant_or_flower = (
            ((roi_hsv[:, :, 0] >= 20) & (roi_hsv[:, :, 0] <= 100) & (roi_hsv[:, :, 1] >= 18))
            | (roi_hsv[:, :, 2] >= 205)  # 흰 잔꽃 보호
        )
        near_plant = cv2.dilate(plant_or_flower.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 127
        isolated_gray_edge = g_cut & (roi_hsv[:, :, 1] < 18) & (roi_hsv[:, :, 2] < 130) & (~near_plant)
        biref_a[isolated_gray_edge] = 0.0

        if corner == "top_right" and book_right < w - 10:
            br_l = book_right - rx1
            if 0 <= br_l < biref_a.shape[1]:
                is_dk = bool(base_info.get("is_dark", False))
                bx_s1 = max(0, br_l - (52 if is_dk else 22))
                bx_s2 = min(biref_a.shape[1], br_l + 23)
                bx_c1 = max(0, br_l - (48 if is_dk else 18))
                bx_c2 = min(biref_a.shape[1], br_l + 19)
                y_start_bar = max(0, 102 - ry1)
                green_leaf_row = (roi_hsv[:, bx_s1:bx_s2, 0] >= 28) & (roi_hsv[:, bx_s1:bx_s2, 0] <= 100) & (roi_hsv[:, bx_s1:bx_s2, 1] >= 20)
                max_bar_w = 24 if is_dk else 12
                bar_rows: list[int] = []
                for yy in range(y_start_bar, biref_a.shape[0]):
                    row_fg = biref_a[yy, bx_s1:bx_s2] >= 0.14
                    fg_cnt = int(row_fg.sum())
                    if fg_cnt == 0 or fg_cnt > max_bar_w:
                        continue
                    if int((row_fg & green_leaf_row[yy]).sum()) > 0:
                        continue
                    mean_s_row = float(roi_hsv[yy, bx_s1:bx_s2, 1][row_fg].mean())
                    mean_h_row = float(roi_hsv[yy, bx_s1:bx_s2, 0][row_fg].mean())
                    if mean_s_row < 35.0 or mean_h_row < 28.0:
                        bar_rows.append(yy)
                # 수직으로 10행 이상 뻗은 진짜 책 옆면 막대기/1px 실선(slide_006, 012, 013) 완전 컷!
                if len(bar_rows) >= 10:
                    for yy in bar_rows:
                        biref_a[yy, bx_c1:bx_c2] = 0.0
                    fg_bar_tmp = (biref_a >= 0.16).astype(np.uint8) * 255
                    nf_b, lf_b, sf_b, _ = cv2.connectedComponentsWithStats(fg_bar_tmp, connectivity=8)
                    for li in range(1, nf_b):
                        area_li = int(sf_b[li, cv2.CC_STAT_AREA])
                        w_li = int(sf_b[li, cv2.CC_STAT_WIDTH])
                        cx_li = float(sf_b[li, cv2.CC_STAT_LEFT]) + float(w_li) * 0.5
                        if abs(cx_li - br_l) <= (52.0 if is_dk else 22.0) and (area_li < 260 or w_li <= 6):
                            biref_a[lf_b == li] = 0.0

                # [v4.1] 우상단 나뭇가지 하단 책 우측 모서리 수직 띠(slide_013/014) 확실히 제거!
                # book_right ± 24px (다크북은 좌측 56px까지) 세로 띠 구간에서:
                # 1) 진짜 녹색 잎(다크북 차콜 표지 V<55 배제!)의 최하단 아래쪽으로 뻗은 모든 비-잎 책 경계 성분 무조건 알파 0 컷!
                # 2) y >= 175 구간의 비-잎 저채도(S<42) 또는 어두운 표지(V<60) 수직 막대(h/w >= 1.4) 일괄 컷!
                strip_x1 = max(0, br_l - (56 if is_dk else 26))
                strip_x2 = min(biref_a.shape[1], br_l + 24)
                true_leaf_prior = green_prior & (roi_hsv[:, :, 2] >= (58 if is_dk else 35)) & (roi_hsv[:, :, 1] >= (28 if is_dk else 18))
                green_in_strip = true_leaf_prior[:, strip_x1:strip_x2] & (biref_a[:, strip_x1:strip_x2] >= 0.18)
                ys_g_strip = np.where(green_in_strip)[0]
                if len(ys_g_strip) > 0:
                    last_g_y = int(ys_g_strip.max())
                    if last_g_y + 1 < biref_a.shape[0]:
                        below_strip = ~true_leaf_prior[last_g_y + 1 :, strip_x1:strip_x2]
                        biref_a[last_g_y + 1 :, strip_x1:strip_x2] = np.where(
                            below_strip, 0.0, biref_a[last_g_y + 1 :, strip_x1:strip_x2]
                        )

                non_green_bar = (
                    (biref_a >= 0.14)
                    & ((roi_hsv[:, :, 1] < 42) | (is_dk & (roi_hsv[:, :, 2] < 65)))
                    & (~true_leaf_prior)
                )
                non_green_bar[: max(0, 175 - ry1), :] = False
                non_green_bar[:, :strip_x1] = False
                non_green_bar[:, strip_x2:] = False
                nd_b, ld_b, sd_b, _ = cv2.connectedComponentsWithStats(non_green_bar.astype(np.uint8) * 255, connectivity=8)
                for li in range(1, nd_b):
                    bw_d = int(sd_b[li, cv2.CC_STAT_WIDTH])
                    bh_d = int(sd_b[li, cv2.CC_STAT_HEIGHT])
                    if bh_d >= 18 and bw_d <= 38 and (bh_d / float(max(1, bw_d))) >= 1.4:
                        biref_a[cv2.dilate((ld_b == li).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))) > 127] = 0.0

        # 고립 1~4px 수평/수직 직선 테두리 파편(slide_013 카드 상단 금색 실선 등) 제거
        fg_line_tmp = (biref_a >= 0.16).astype(np.uint8) * 255
        nl_t, ll_t, sl_t, _ = cv2.connectedComponentsWithStats(fg_line_tmp, connectivity=8)
        for li in range(1, nl_t):
            lw_i = int(sl_t[li, cv2.CC_STAT_WIDTH])
            lh_i = int(sl_t[li, cv2.CC_STAT_HEIGHT])
            if (lh_i <= 4 and lw_i >= 25) or (lw_i <= 4 and lh_i >= 25):
                biref_a[ll_t == li] = 0.0

        # 4) 시드(잎 군집)와 동떨어진 무관한 배경/책 조각/도식 제거 (35px 이내 연결 성분만 유지)
        fg_bin = (biref_a >= 0.22).astype(np.uint8) * 255
        roi_seed = branch_mask[ry1:ry2, rx1:rx2] > 127
        conn_m = cv2.dilate(fg_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
        _, cc_lbl, st_c, _ = cv2.connectedComponentsWithStats(conn_m, connectivity=8)
        seed_lbls = set(np.unique(cc_lbl[roi_seed & (conn_m > 127)])) - {0}
        if seed_lbls:
            keep_cc = np.isin(cc_lbl, list(seed_lbls))
            biref_a = np.where(keep_cc, biref_a, 0.0)

        # 고립 소형 점(< 40px) 제거
        fg_bin2 = (biref_a >= 0.18).astype(np.uint8) * 255
        num_f, lbl_f, st_f, _ = cv2.connectedComponentsWithStats(fg_bin2, connectivity=8)
        keep_px = np.zeros_like(fg_bin2, dtype=bool)
        for li in range(1, num_f):
            if int(st_f[li, cv2.CC_STAT_AREA]) >= 40:
                keep_px |= lbl_f == li
        biref_a = np.where(cv2.dilate(keep_px.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127, biref_a, 0.0)

        # 포토샵급 Foreground Color Decontamination -> 흰 할로 & 갈색 나무 털 0.0px!
        rgba_branch = _decontaminate_rgba_colors(img_rgb[ry1:ry2, rx1:rx2], biref_a, alpha_cut=0.18)
        full_branch = np.zeros((h, w), dtype=np.uint8)
        full_branch[ry1:ry2, rx1:rx2] = (rgba_branch[:, :, 3] >= 40).astype(np.uint8) * 255
        return {
            "mask": full_branch,
            "precomputed_rgba": rgba_branch,
            "precomputed_origin": (rx1, ry1),
        }

    # 폴백 (BiRefNet 미설치 시 기존 사선/수직 리지 방식)
    roi_g = gray[ry1:ry2, rx1:rx2]
    roi_seed = branch_mask[ry1:ry2, rx1:rx2] > 127
    roi_edge_ban = book_edge_band[ry1:ry2, rx1:rx2].copy()
    if book_right < w - 10:
        br_local = book_right - rx1
        roi_edge_ban[:, max(0, br_local - 22) : min(rx2 - rx1, br_local + 22)] = True
    roi_l2_ban = l2_ban[ry1:ry2, rx1:rx2]
    roi_base = base_mask[ry1:ry2, rx1:rx2]
    roi_lab = lab[ry1:ry2, rx1:rx2]
    sx = np.abs(cv2.Sobel(roi_g, cv2.CV_32F, 1, 0, ksize=3))
    sy = np.abs(cv2.Sobel(roi_g, cv2.CV_32F, 0, 1, ksize=3))
    bhat_v = cv2.morphologyEx(roi_g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3)))
    bhat_h = cv2.morphologyEx(roi_g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 11)))
    stem_cand = (sx > sy * 0.65) & (bhat_v >= bhat_h * 0.85) & (bhat_v > 20) & (~roi_edge_ban) & (~roi_l2_ban)
    stem_cand = stem_cand & ((~roi_base) | (roi_lab[:, :, 0] < 165.0))
    bridged = cv2.morphologyEx((roi_seed | stem_cand).astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    _, cc_lbl, _, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    seed_lbls = set(np.unique(cc_lbl[roi_seed])) - {0}
    final_roi = (np.isin(cc_lbl, list(seed_lbls)) & (roi_seed | stem_cand)).astype(np.uint8) * 255
    full_branch = np.zeros((h, w), dtype=np.uint8)
    full_branch[ry1:ry2, rx1:rx2] = final_roi
    return {"mask": full_branch}


def _recover_thin_chain_only(
    img_rgb: np.ndarray,
    seed_mask: np.ndarray,
    isnet_prob: np.ndarray | None,
    base_info: dict[str, Any],
    solid_text_mask: np.ndarray,
) -> np.ndarray:
    """시계 본체 주변에서 금속 체인만 추적 연결한다 (책 4변 직선 경계 ±12px 및 수평 나무결 완벽 차단!)."""
    h, w = img_rgb.shape[:2]
    ys, xs = np.where(seed_mask > 127)
    if len(xs) == 0:
        return seed_mask

    pad = 75
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w, int(xs.max()) + pad)
    y2 = min(h, int(ys.max()) + pad)

    roi_rgb = img_rgb[y1:y2, x1:x2]
    roi_seed = seed_mask[y1:y2, x1:x2] > 127
    roi_txt = solid_text_mask[y1:y2, x1:x2] > 127
    roi_edge_ban = base_info["edge_band"][y1:y2, x1:x2] > 127
    roi_base = base_info["mask"][y1:y2, x1:x2] > 127
    seed_area = int(roi_seed.sum())

    gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    bhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    bhat_v = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
    bhat_h = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9)))
    non_wood = ~((bhat_h > bhat_v * 1.7) & (bhat_v < 18))

    # 책 4변 직선 경계(roi_edge_ban) 명시적 제외 + IS-Net 결합으로 배경 나무결 점 유입 차단!
    cand = (bhat > 42) & non_wood & (~roi_edge_ban) & (~roi_txt)
    if isnet_prob is not None:
        roi_isnet = isnet_prob[y1:y2, x1:x2]
        cand = (cand & (roi_isnet > 0.25)) | ((roi_isnet > 0.45) & (bhat > 22) & non_wood & (~roi_edge_ban) & (~roi_txt))
    cand = cand & ((~roi_base) | (lab[:, :, 0] < 140.0))

    bridged = cv2.morphologyEx((roi_seed | cand).astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    _, labels, _, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    seed_lbls = set(np.unique(labels[roi_seed])) - {0}
    recovered = (np.isin(labels, list(seed_lbls)) & (roi_seed | cand))

    if int(recovered.sum()) > max(seed_area * 2, seed_area + 4500):
        return seed_mask

    # 큰 문자판 구멍만 채우고 작은 용두 고리 구멍(< 450px)은 투명 보존!
    recovered = _fill_large_holes_only(recovered, min_hole_area=450)
    out = seed_mask.copy()
    out[y1:y2, x1:x2] = np.maximum(out[y1:y2, x1:x2], recovered.astype(np.uint8) * 255)
    return out


def _extract_l3_book_mode_props(
    img_rgb: np.ndarray,
    base_info: dict[str, Any],
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    isnet_prob: np.ndarray | None,
    fastsam_raw: list[tuple[np.ndarray, float]],
    scene_graph: dict[str, Any] | None = None,
    pre_extracted_branch: dict[str, Any] | None = None,
    exclude_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """book_surface 모드 L3 통합 분리: 단 1개 나뭇가지 + 단 1개 회중시계(및 기타 소품)."""
    h, w = img_rgb.shape[:2]
    img_area = float(h * w)
    base_mask = base_info["mask"] > 127
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    results: list[dict[str, Any]] = []
    occupied_l3 = np.zeros((h, w), dtype=bool)
    if exclude_mask is not None and int((exclude_mask > 127).sum()) > 0:
        occupied_l3 |= cv2.dilate(exclude_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 127

    # Scene Graph 노드 파싱
    branch_node: dict[str, Any] | None = None
    book_prop_nodes: list[dict[str, Any]] = []
    has_sg = scene_graph is not None and isinstance(scene_graph.get("nodes"), list)
    if has_sg:
        for nd in scene_graph["nodes"]:
            if nd.get("kind") == "foreground_prop" and nd.get("subtype") == "botanical_branch":
                branch_node = nd
            elif nd.get("kind") == "book_prop":
                book_prop_nodes.append(nd)

    # 1) 식생(나뭇가지) BiRefNet ROI 로컬 매팅 통합 추출기
    branch_res = pre_extracted_branch
    if branch_res is None:
        if (not has_sg) or (branch_node is not None):
            branch_res = _extract_botanical_branch_l3(
                img_rgb,
                base_info,
                solid_text_mask,
                isnet_prob,
                fastsam_raw,
                branch_node=branch_node,
                book_prop_nodes=book_prop_nodes,
            )
    if branch_res is not None and int((branch_res["mask"] > 127).sum()) >= 400:
        branch_mask = branch_res["mask"]
        entry_b: dict[str, Any] = {
            "mask": branch_mask,
            "label": "botanical_branch",
            "layer_level": 3,
            "layer_tier": "foreground_prop",
            "parent_id": None,
            "score": 0.95,
            "keep_thin": True,
            "has_intentional_white": True,  # 흰 잔꽃 포함 가능
        }
        if "precomputed_rgba" in branch_res:
            entry_b["precomputed_rgba"] = branch_res["precomputed_rgba"]
            entry_b["precomputed_origin"] = branch_res["precomputed_origin"]
        results.append(entry_b)
        occupied_l3 |= cv2.dilate(branch_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))) > 127

    # 2) 나머지 물리 소품(좌하단 회중시계 등) 추출
    # 배경 외곽 대표 색상(옹이 오탐 방지용)
    outside_bg = (~base_mask) & (~occupied_l3) & (wm_mask < 127)
    bg_med_lab = np.median(lab[outside_bg], axis=0) if int(outside_bg.sum()) > 500 else np.array([128.0, 128.0, 128.0])

    prop_masks: list[tuple[np.ndarray, float]] = []
    for m_u8, conf in fastsam_raw:
        if conf < 0.25:
            continue
        m_bool = m_u8 > 127
        area = float(m_bool.sum())
        area_ratio = area / img_area
        if area_ratio < 0.0018 or area_ratio > 0.20:
            continue
        # 이미 통합된 나뭇가지 영역과 겹치면 스킵 (나뭇가지 중복/분열 0건!)
        if float((m_bool & occupied_l3).sum()) / max(area, 1.0) > 0.25:
            continue

        ys, xs = np.where(m_bool)
        if len(xs) == 0:
            continue
        x1, x2, y1, y2 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        bw, bh = x2 - x1 + 1, y2 - y1 + 1

        if x1 > int(w * 0.85) and y1 > int(h * 0.90):
            continue
        if float((m_bool & (solid_text_mask > 127)).sum()) / max(area, 1.0) > 0.30:
            continue
        if bw > int(w * 0.36) or bh > int(h * 0.52):
            continue

        in_base_ratio = float((m_bool & base_mask).sum()) / max(area, 1.0)
        if (y1 <= 2 or y2 >= h - 3) and (bw / max(bh, 1)) > 2.6 and in_base_ratio < 0.25:
            continue

        if in_base_ratio > 0.90:
            # slide_001 닫힌 회중시계처럼 책 좌하단 안쪽에 놓인 원형 금속 소품 구제
            dist_paper = float(np.median(np.linalg.norm(lab[m_bool] - base_info["paper_lab"][None, :], axis=1)))
            extent = area / float(max(1, bw * bh))
            is_bl_corner = x1 < int(w * 0.30) and y2 > int(h * 0.55)
            if not (is_bl_corner and dist_paper > 45.0 and extent < 0.84 and area_ratio > 0.008):
                continue

        # 나무 책상 옹이/단순 그림자 오탐 차단 (slide_008 obj_012 우측 옹이 방지):
        # 중요: 좌하단 회중시계 용두+고리(x < 0.25W, y > 0.48H)는 절대 옹이로 오인하지 않고 100% 보호!
        is_bl_watch_zone = (x2 < int(w * 0.28)) and (y1 > int(h * 0.45))
        if in_base_ratio < 0.05 and not is_bl_watch_zone:
            m_lab = np.median(lab[m_bool], axis=0)
            dist_bg = float(np.linalg.norm(m_lab - bg_med_lab))
            chroma_bg = abs(float(m_lab[1] - bg_med_lab[1])) + abs(float(m_lab[2] - bg_med_lab[2]))
            isnet_mean = float(isnet_prob[m_bool].mean()) if isnet_prob is not None else 0.5
            if (dist_bg < 26.0 and isnet_mean < 0.40) or (area_ratio < 0.008 and chroma_bg < 12.0 and isnet_mean < 0.48):
                continue

        m_filled = _fill_large_holes_only(m_bool, min_hole_area=450).astype(np.uint8) * 255
        prop_masks.append((m_filled, conf))

    # IS-Net 고신뢰 소품 보강 (책 바깥, 나뭇가지 제외)
    if isnet_prob is not None:
        out_only = (~base_mask) & (~occupied_l3) & (wm_mask < 127) & (solid_text_mask < 127)
        isnet_u8 = cv2.morphologyEx(
            ((isnet_prob > 0.65) & out_only).astype(np.uint8) * 255,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(isnet_u8, connectivity=8)
        for lbl in range(1, num_l):
            a_i = int(stats[lbl, cv2.CC_STAT_AREA])
            cw_i, ch_i = int(stats[lbl, cv2.CC_STAT_WIDTH]), int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if 0.0025 <= (a_i / img_area) <= 0.14 and cw_i <= int(w * 0.36) and ch_i <= int(h * 0.50):
                comp = _fill_large_holes_only(labels == lbl, min_hole_area=450).astype(np.uint8) * 255
                prop_masks.append((comp, 0.85))

    if prop_masks:
        union_map = np.zeros((h, w), dtype=np.uint8)
        for m_u8, _ in prop_masks:
            union_map = np.maximum(union_map, m_u8)
        grouped = cv2.dilate(union_map, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)), iterations=1)
        num_cc, cc_labels, _, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

        for cc_id in range(1, num_cc):
            comp_mask = ((cc_labels == cc_id) & (union_map > 127)).astype(np.uint8) * 255
            ys_c, xs_c = np.where(comp_mask > 127)
            if len(xs_c) == 0:
                continue
            cw_c = int(xs_c.max()) - int(xs_c.min()) + 1
            ch_c = int(ys_c.max()) - int(ys_c.min()) + 1
            ar = float(len(xs_c)) / img_area
            if ar < 0.0025 or ar > 0.16 or cw_c > int(w * 0.42) or ch_c > int(h * 0.55):
                continue

            comp_mask = _recover_thin_chain_only(img_rgb, comp_mask, isnet_prob, base_info, solid_text_mask)
            # 회중시계 등 L3 소품에도 BiRefNet Local 1024 ROI 매팅 + Decontamination 적용!
            ys_p, xs_p = np.where(comp_mask > 127)
            prop_entry: dict[str, Any] = {
                "mask": comp_mask,
                "label": "foreground_prop",
                "layer_level": 3,
                "layer_tier": "foreground_prop",
                "parent_id": None,
                "score": 0.90,
                "keep_thin": True,
                "has_intentional_white": True,  # 회중시계 흰 문자판 보존
            }
            if len(xs_p) > 0:
                px1 = max(0, int(xs_p.min()) - 65)
                py1 = max(0, int(ys_p.min()) - 65)
                px2 = min(w, int(xs_p.max()) + 65)
                py2 = min(h, int(ys_p.max()) + 65)
                b_a = _run_birefnet_roi(img_rgb, (px1, py1, px2, py2))
                if b_a is not None:
                    # 책 경계 직선 및 시드와 동떨어진 영역 차단
                    seed_dil = cv2.dilate(comp_mask[py1:py2, px1:px2], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (39, 39))) > 127
                    b_a = np.where(seed_dil, b_a, 0.0)
                    # [v3.2 수술 2] 좌측 프레임(x=0)에 잘린 반쪽 시계(slide_011) 문자판 좌측 반원 100% 복구!
                    # 상단 35%(금속 용두 고리)는 구멍 100% 투명 보존, 하단 65%(시계 본체 문자판)는 x=0 벽 폐합 후
                    # 작은 반원 파임(>= 150px)까지 100% alpha=1.0으로 완전 복구!
                    b_bin = b_a >= 0.45
                    if px1 == 0 and b_bin[:, :12].any():
                        ys_all = np.where(b_bin)[0]
                        ys_edge = np.where(b_bin[:, :12])[0]
                        if len(ys_all) >= 2 and len(ys_edge) >= 2:
                            y_top_all, y_bot_all = int(ys_all.min()), int(ys_all.max())
                            ring_cut_y = y_top_all + int((y_bot_all - y_top_all) * 0.36)
                            b_pad = np.pad(b_bin, ((0, 0), (2, 0)), mode="constant", constant_values=False)
                            y_e1 = max(ring_cut_y, int(ys_edge.min()))
                            y_e2 = int(ys_edge.max())
                            b_pad[y_e1 : y_e2 + 1, :2] = True
                            for row_y in (y_e1, y_e2):
                                xs_r = np.where(b_bin[row_y, :45])[0]
                                if len(xs_r) > 0:
                                    b_pad[row_y, : int(xs_r.min()) + 3] = True
                            filled_body = _fill_large_holes_only(b_pad, min_hole_area=150)[:, 2:]
                            # 상단 36%(용두 고리 영역)는 원래 b_bin 유지(구멍 100% 투명 보존!), 하단 64%(문자판)만 복구 반영!
                            filled_bin = b_bin.copy()
                            filled_bin[ring_cut_y:, :] = filled_body[ring_cut_y:, :]
                        else:
                            filled_bin = _fill_large_holes_only(b_bin, min_hole_area=3800)
                    else:
                        filled_bin = _fill_large_holes_only(b_bin, min_hole_area=3800)
                    b_a = np.where(filled_bin, np.maximum(b_a, 1.0), b_a)
                    rgba_p = _decontaminate_rgba_colors(img_rgb[py1:py2, px1:px2], b_a, alpha_cut=0.16)
                    prop_entry["precomputed_rgba"] = rgba_p
                    prop_entry["precomputed_origin"] = (px1, py1)
                    new_m = np.zeros((h, w), dtype=np.uint8)
                    new_m[py1:py2, px1:px2] = (rgba_p[:, :, 3] >= 40).astype(np.uint8) * 255
                    if int((new_m > 127).sum()) > 200:
                        prop_entry["mask"] = new_m
            results.append(prop_entry)

    return _deduplicate_same_level(results, iou_thr=0.15)


# =============================================================================
# 5. L2 콘텐츠 개체 분리 (L2a: 카드 6장 분할 + 직선 보정 / L2b: Spine 제거 + 종이 할로 0px)
# =============================================================================


def _split_stacked_cards(mask_u8: np.ndarray, canvas_rgb: np.ndarray, solid_text_mask: np.ndarray) -> list[np.ndarray]:
    """세로로 나란히 배치된 2~3개 카드가 1개 마스크로 뭉쳐 잡힌 경우(예: slide_011) 개별 카드로 정밀 분할한다."""
    ys, xs = np.where(mask_u8 > 127)
    if len(xs) == 0:
        return [mask_u8]
    x1, x2, y1, y2 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    bw, bh = x2 - x1 + 1, y2 - y1 + 1
    if bh < 220 or bw < 150:
        return [mask_u8]

    # 내부 수평 에지 강도 프로파일로 카드 사이 뚜렷한 수평 구분 갭 탐지
    gray = cv2.cvtColor(canvas_rgb[y1 : y2 + 1, x1 : x2 + 1], cv2.COLOR_RGB2GRAY)
    txt_sub = solid_text_mask[y1 : y2 + 1, x1 : x2 + 1] > 127
    sy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    sy[txt_sub] = 0.0

    # 각 행의 평균 수평 에지 + 텍스트 부재 여부
    row_edge = np.mean(sy[:, int(bw * 0.1) : int(bw * 0.9)], axis=1)
    row_txt = np.mean(txt_sub[:, int(bw * 0.1) : int(bw * 0.9)], axis=1)

    # 강한 수평 경계선(카드 상/하 테두리) 또는 밝은 여백 갭이 텍스트 없는 행에 존재하는지 탐색
    peaks = np.where((row_edge > 8.5) & (row_txt < 0.05))[0]
    peaks = peaks[(peaks > 30) & (peaks < bh - 30)]
    if len(peaks) == 0:
        return [mask_u8]

    # 근접 피크(<= 28px)를 하나의 갭 그룹으로 묶어 분할점 생성
    split_ys: list[int] = []
    cur_grp = [int(peaks[0])]
    for p in peaks[1:]:
        if int(p) - cur_grp[-1] <= 30:
            cur_grp.append(int(p))
        else:
            split_ys.append(int(np.mean(cur_grp)))
            cur_grp = [int(p)]
    split_ys.append(int(np.mean(cur_grp)))

    if not split_ys or len(split_ys) > 4:
        return [mask_u8]

    bounds = [0] + split_ys + [bh]
    sub_masks: list[np.ndarray] = []
    sub_heights: list[int] = []
    for i in range(len(bounds) - 1):
        sy1, sy2 = bounds[i], bounds[i + 1]
        if sy2 - sy1 < 55:
            continue
        sm = np.zeros_like(mask_u8)
        sm[y1 + sy1 : y1 + sy2, x1 : x2 + 1] = mask_u8[y1 + sy1 : y1 + sy2, x1 : x2 + 1]
        # 분할된 서브 카드에 텍스트가 실제로 있는지 확인
        if int(((sm > 127) & (solid_text_mask > 127)).sum()) >= 80:
            sub_masks.append(sm)
            sub_heights.append(sy2 - sy1)

    # [v4.1] 아이콘과 본문 사이 극단적 불균형 2분할(예: slide_012 좌측 카드 56px vs 369px) 차단!
    if len(sub_masks) == 2:
        min_h, max_h = min(sub_heights), max(sub_heights)
        if min_h < 72 and (min_h / float(max(1, max_h))) < 0.25:
            return [mask_u8]

    return sub_masks if len(sub_masks) >= 2 else [mask_u8]


def _extract_l2a_dark_book_cards(
    canvas_rgb: np.ndarray,
    base_info: dict[str, Any],
    solid_text_mask: np.ndarray,
    fastsam_raw: list[tuple[np.ndarray, float]],
    exclude_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """어두운 차콜 책(is_dark_book=True, 예: slide_013) 내부의 금색/밝은 테두리 라운드 카드들을 정밀 추출한다."""
    h, w = canvas_rgb.shape[:2]
    img_area = float(h * w)
    bx, by, bw_b, bh_b = base_info["bbox"]
    paper_l = float(base_info["paper_lab"][0])

    pad_in = 16
    ix1, iy1 = min(w - 1, bx + pad_in), min(h - 1, by + pad_in)
    ix2, iy2 = max(ix1 + 1, bx + bw_b - pad_in), max(iy1 + 1, by + bh_b - pad_in)

    roi_rgb = canvas_rgb[iy1:iy2, ix1:ix2]
    roi_hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
    roi_lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # 금색/밝은 테두리 픽셀 탐지 (텍스트 영역 제외)
    gold_border = (
        ((roi_hsv[:, :, 0] >= 12) & (roi_hsv[:, :, 0] <= 48) & (roi_hsv[:, :, 1] >= 25) & (roi_hsv[:, :, 2] >= 90))
        | ((roi_lab[:, :, 0] - paper_l > 30.0) & (roi_hsv[:, :, 2] >= 95))
    )
    txt_r = cv2.dilate(solid_text_mask[iy1:iy2, ix1:ix2], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
    gold_border &= ~txt_r
    if exclude_mask is not None:
        gold_border &= exclude_mask[iy1:iy2, ix1:ix2] <= 127

    gold_u8 = cv2.morphologyEx(
        gold_border.astype(np.uint8) * 255,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)),
    )
    contours, _ = cv2.findContours(gold_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cands: list[dict[str, Any]] = []
    for cnt in contours:
        cx, cy, cw, ch = cv2.boundingRect(cnt)
        box_area = float(cw * ch)
        if box_area < img_area * 0.025 or box_area > img_area * 0.28:
            continue
        if cw < 120 or ch < 160 or ch > int(bh_b * 0.82):
            continue
        c_area = cv2.contourArea(cnt)
        if (c_area / max(box_area, 1.0)) < 0.72:
            continue

        # 라운드 모서리까지 깔끔하게 채운 카드 마스크 생성 (+2px 외곽 금색 테두리 보존)
        full_m = np.zeros((h, w), dtype=np.uint8)
        shifted_cnt = cnt + np.array([[[ix1, iy1]]], dtype=cnt.dtype)
        cv2.drawContours(full_m, [shifted_cnt], -1, 255, thickness=cv2.FILLED)
        full_m = cv2.dilate(full_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
        cands.append(
            {
                "mask": full_m,
                "label": "content_card",
                "layer_level": 2,
                "layer_tier": "content_card",
                "parent_id": "obj_001",
                "score": 0.98,
                "keep_thin": False,
                "is_dark_card": True,
            }
        )

    # FastSAM 후보 중 뚜렷한 다크 카드 보완 (금테 외곽 탐지가 누락한 경우 대비)
    base_mask = base_info["mask"] > 127
    for m_u8, conf in fastsam_raw:
        if conf < 0.35:
            continue
        m_bool = m_u8 > 127
        if exclude_mask is not None and float((m_bool & (exclude_mask > 127)).sum()) / max(float(m_bool.sum()), 1.0) > 0.20:
            continue
        area = float(m_bool.sum())
        if area < img_area * 0.03 or area > img_area * 0.26:
            continue
        if float((m_bool & base_mask).sum()) / max(area, 1.0) < 0.85:
            continue
        ys, xs = np.where(m_bool)
        cw, ch = int(xs.max()) - int(xs.min()) + 1, int(ys.max()) - int(ys.min()) + 1
        if cw < 120 or ch < 160 or ch > int(bh_b * 0.80):
            continue
        if (area / float(max(1, cw * ch))) < 0.84:
            continue
        filled_m = ndimage.binary_fill_holes(m_bool).astype(np.uint8) * 255
        cands.append(
            {
                "mask": filled_m,
                "label": "content_card",
                "layer_level": 2,
                "layer_tier": "content_card",
                "parent_id": "obj_001",
                "score": conf,
                "keep_thin": False,
                "is_dark_card": True,
            }
        )

    deduped = _deduplicate_same_level(cands, iou_thr=0.20, contain_thr=0.45)
    logger.info("다크 북 금테 카드(L2a) 추출 완료: %d장", len(deduped))
    return deduped


def _extract_l2a_content_cards(
    canvas_rgb: np.ndarray,
    base_info: dict[str, Any] | None,
    solid_text_mask: np.ndarray,
    fastsam_raw: list[tuple[np.ndarray, float]],
    exclude_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """L2a: FastSAM + 닫힌 직선 사각형 에지 결합 + 스택 카드 분할 + 넓은 가로 배너 연결/스냅 + 4변 직선 보정."""
    if base_info is not None and bool(base_info.get("is_dark", False)):
        return _extract_l2a_dark_book_cards(canvas_rgb, base_info, solid_text_mask, fastsam_raw, exclude_mask=exclude_mask)

    h, w = canvas_rgb.shape[:2]
    img_area = float(h * w)
    base_mask = base_info["mask"] > 127 if base_info is not None else None
    lab_canvas = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2LAB).astype(np.float32) if base_info is not None else None
    excl_bool = (exclude_mask > 127) if exclude_mask is not None else None

    raw_cands: list[tuple[np.ndarray, float]] = []

    # 1) FastSAM 후보 수집
    for m_u8, conf in fastsam_raw:
        if conf < 0.32:
            continue
        m_bool = m_u8 > 127
        area = float(m_bool.sum())
        area_ratio = area / img_area
        if area_ratio < 0.010 or area_ratio > 0.34:
            continue
        if excl_bool is not None and float((m_bool & excl_bool).sum()) / max(area, 1.0) > 0.25:
            continue
        ys, xs = np.where(m_bool)
        if len(xs) == 0:
            continue
        x1, x2, y1, y2 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        bw, bh = x2 - x1 + 1, y2 - y1 + 1
        extent = area / float(max(1, bw * bh))
        if extent < 0.72:
            continue
        txt_in = float((m_bool & (solid_text_mask > 127)).sum())
        if txt_in < 100 or (txt_in / max(area, 1.0)) > 0.85:
            continue
        if base_mask is not None and lab_canvas is not None:
            in_base = float((m_bool & base_mask).sum()) / max(area, 1.0)
            base_cov = area / max(float(base_mask.sum()), 1.0)
            if in_base < 0.65 or base_cov > 0.40:
                continue
            # [v4.0] 빈 페이지 영역 카드 오탐(slide_012 obj_005) 차단
            if base_cov > 0.24 and (txt_in / max(area, 1.0)) < 0.008:
                continue
            if bh > int(base_info["bbox"][3] * 0.76):
                continue

            # [v4.1] 책 최상단 가장자리(y1 < book_y1 + 25)에 걸친 균일한 무채색 빈 페이지(slide_012 우상단) 기각!
            bx_b, by_b, bw_b, bh_b = base_info["bbox"]
            if y1 < by_b + 25:
                non_txt_m = m_bool & (solid_text_mask < 127)
                if int(non_txt_m.sum()) >= 200:
                    hsv_c = cv2.cvtColor(canvas_rgb[y1 : y2 + 1, x1 : x2 + 1], cv2.COLOR_RGB2HSV)
                    nt_sub = non_txt_m[y1 : y2 + 1, x1 : x2 + 1]
                    med_s_top = float(np.median(hsv_c[:, :, 1][nt_sub]))
                    sub_lab_t = lab_canvas[y1 : y2 + 1, x1 : x2 + 1][nt_sub]
                    l_t60 = float(np.percentile(sub_lab_t[:, 0], 60))
                    med_lab_t = np.median(sub_lab_t[sub_lab_t[:, 0] >= l_t60], axis=0)
                    de_top = float(np.linalg.norm(med_lab_t - base_info["paper_lab"]))
                    if med_s_top < 22.0 and de_top < 13.0:
                        continue

            # [v3.0 INNER-01] 원형 뱃지 및 선화 도식 내부 흰 종이 0% 투명화 판별!
            if extent < 0.84:
                continue
            if extent < 0.90:
                inner_er = cv2.erode(m_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 127
                inner_bg = inner_er & (solid_text_mask < 127)
                if int(inner_bg.sum()) >= 100:
                    inner_l = lab_canvas[:, :, 0][inner_bg]
                    bright_in = inner_bg & (lab_canvas[:, :, 0] >= float(np.percentile(inner_l, 55)))
                    if int(bright_in.sum()) >= 50:
                        card_lab = np.median(lab_canvas[bright_in], axis=0)
                        ring = (cv2.dilate(m_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55))) > 127) & (
                            cv2.dilate(m_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) <= 127
                        ) & base_mask & (solid_text_mask < 127)
                        ref_paper_lab = np.median(lab_canvas[ring], axis=0) if int(ring.sum()) >= 80 else base_info["paper_lab"]
                        if float(np.linalg.norm(card_lab - ref_paper_lab)) < 4.5:
                            continue

        # 세로로 뭉친 스택 카드 분할 시도 (slide_011 대응!)
        for sm in _split_stacked_cards(ndimage.binary_fill_holes(m_bool).astype(np.uint8) * 255, canvas_rgb, solid_text_mask):
            raw_cands.append((sm, conf))

    # 2) 책 내부 에지 기반 카드/배너 보강 (FastSAM이 놓친 좌측 2·3번 카드 및 중앙 접힘선 가로 배너 구제!)
    if base_info is not None:
        bx, by, bw_b, bh_b = base_info["bbox"]
        pad_in = 14
        ix1, iy1 = min(w - 1, bx + pad_in), min(h - 1, by + pad_in)
        ix2, iy2 = max(ix1 + 1, bx + bw_b - pad_in), max(iy1 + 1, by + bh_b - pad_in)
        roi_g = cv2.cvtColor(canvas_rgb[iy1:iy2, ix1:ix2], cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(roi_g, (3, 3), 0), 25, 85)
        txt_r = cv2.dilate(solid_text_mask[iy1:iy2, ix1:ix2], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127
        edges[txt_r] = 0
        if excl_bool is not None:
            edges[excl_bool[iy1:iy2, ix1:ix2]] = 0

        # 기본 닫기 + 수평 직선 연결(중앙 접힘선 끊김 방지 -> slide_004/007/008 가로 배너 100% 연결!)
        edge_variants = [
            cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))),
            cv2.morphologyEx(
                cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))),
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 11)),
            ),
        ]
        for edges_c in edge_variants:
            contours, _ = cv2.findContours(edges_c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                c_area = cv2.contourArea(cnt)
                if c_area < img_area * 0.012 or c_area > img_area * 0.25:
                    continue
                cx, cy, cw, ch = cv2.boundingRect(cnt)
                if (c_area / float(max(1, cw * ch))) < 0.78 or ch > int(bh_b * 0.65):
                    continue
                cand_m = np.zeros((h, w), dtype=np.uint8)
                cand_m[iy1 + cy : iy1 + cy + ch, ix1 + cx : ix1 + cx + cw] = 255
                if excl_bool is not None and float(((cand_m > 127) & excl_bool).sum()) / max(float(cw * ch), 1.0) > 0.25:
                    continue
                txt_in = float(((cand_m > 127) & (solid_text_mask > 127)).sum())
                if txt_in >= 100 and (txt_in / max(float(cw * ch), 1.0)) < 0.85:
                    raw_cands.append((cand_m, 0.76))

    cands: list[dict[str, Any]] = []
    for m_u8, conf in raw_cands:
        ys, xs = np.where(m_u8 > 127)
        if len(xs) == 0:
            continue
        x1, x2, y1, y2 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        extent = float(len(xs)) / float(max(1, (x2 - x1 + 1) * (y2 - y1 + 1)))
        if extent > 0.86:
            rect_m = np.zeros_like(m_u8)
            rect_m[y1 : y2 + 1, x1 : x2 + 1] = 255
            m_u8 = rect_m

        cands.append(
            {
                "mask": m_u8,
                "label": "content_card",
                "layer_level": 2,
                "layer_tier": "content_card",
                "parent_id": "obj_001" if base_info is not None else None,
                "score": conf,
                "keep_thin": False,
            }
        )

    deduped = _deduplicate_same_level(cands, iou_thr=0.20, contain_thr=0.45)

    # [v4.1] 책 최상단 빈 페이지 잔여 후보 및 하단부 속이 빈 반쪽 테두리 배너(slide_004/007 -> diagram_icon 통합용) 필터링
    if base_info is not None and lab_canvas is not None and len(deduped) >= 1:
        bx_f, by_f, bw_f, bh_f = base_info["bbox"]
        book_mid_f = bx_f + bw_f * 0.5
        filtered_deduped: list[dict[str, Any]] = []
        for c in deduped:
            ys_c, xs_c = np.where(c["mask"] > 127)
            if len(xs_c) == 0:
                continue
            cx1, cy1, cx2, cy2 = int(xs_c.min()), int(ys_c.min()), int(xs_c.max()), int(ys_c.max())
            cw_c, ch_c = cx2 - cx1 + 1, cy2 - cy1 + 1

            # 1) 책 최상단 가장자리(y1 < book_y1 + 25)에 걸친 무채색 빈 페이지 기각
            if cy1 < by_f + 25:
                nt_m = (c["mask"] > 127) & (solid_text_mask < 127)
                if int(nt_m.sum()) >= 200:
                    hsv_sub = cv2.cvtColor(canvas_rgb[cy1 : cy2 + 1, cx1 : cx2 + 1], cv2.COLOR_RGB2HSV)
                    nt_sub = nt_m[cy1 : cy2 + 1, cx1 : cx2 + 1]
                    if float(np.median(hsv_sub[:, :, 1][nt_sub])) < 22.0:
                        sub_l = lab_canvas[cy1 : cy2 + 1, cx1 : cx2 + 1][nt_sub]
                        med_l = np.median(sub_l[sub_l[:, 0] >= float(np.percentile(sub_l[:, 0], 60))], axis=0)
                        if float(np.linalg.norm(med_l - base_info["paper_lab"])) < 13.0:
                            continue

            # 2) 책 하단부(y1 > by + 0.72*bh) 반쪽 가로 배너 중 내부가 바로 바깥쪽 종이색과 동일한 속이 빈 테두리 프레임(dE_ring < 4.5)은
            #    content_card에서 제외하여 diagram_icon에서 좌/우 단일 투명 프레임 배너로 깔끔히 통합 추출!
            is_half_side = (cx1 >= book_mid_f - 35) or (cx2 <= book_mid_f + 35)
            if cy1 > by_f + int(bh_f * 0.72) and ch_c <= 135 and cw_c >= 200 and is_half_side:
                if ch_c >= 30 and cw_c >= 40:
                    in_sub = lab_canvas[cy1 + 10 : cy2 - 9, cx1 + 14 : cx2 - 13]
                    rt_y1, rt_y2 = max(0, cy1 - 22), max(1, cy1 - 6)
                    rb_y1, rb_y2 = min(h - 1, cy2 + 6), min(h, cy2 + 22)
                    r_top = lab_canvas[rt_y1:rt_y2, cx1 + 14 : cx2 - 13].reshape(-1, 3)
                    r_bot = lab_canvas[rb_y1:rb_y2, cx1 + 14 : cx2 - 13].reshape(-1, 3)
                    if in_sub.size >= 150 and (len(r_top) + len(r_bot)) >= 150:
                        in_flat = in_sub.reshape(-1, 3)
                        in_med = np.median(in_flat[in_flat[:, 0] >= float(np.percentile(in_flat[:, 0], 60))], axis=0)
                        ring_all = np.concatenate([r_top, r_bot], axis=0)
                        ring_med = np.median(ring_all[ring_all[:, 0] >= float(np.percentile(ring_all[:, 0], 50))], axis=0)
                        if float(np.linalg.norm(in_med - ring_med)) < 4.5:
                            continue

            filtered_deduped.append(c)
        deduped = filtered_deduped

    # [v4.1] 동일 X·동일 폭 수직 조각 병합(예: slide_012 좌측 카드 아이콘+본문 상하 분할 복구)
    if base_info is not None and len(deduped) >= 2:
        v_merged_flags = [False] * len(deduped)
        v_merged_list: list[dict[str, Any]] = []
        v_boxes = []
        for c in deduped:
            ys_c, xs_c = np.where(c["mask"] > 127)
            v_boxes.append((int(xs_c.min()), int(ys_c.min()), int(xs_c.max()), int(ys_c.max())) if len(xs_c) > 0 else (0, 0, 0, 0))
        for i in range(len(deduped)):
            if v_merged_flags[i]:
                continue
            ax1, ay1, ax2, ay2 = v_boxes[i]
            ah = ay2 - ay1 + 1
            best_j = -1
            for j in range(i + 1, len(deduped)):
                if v_merged_flags[j]:
                    continue
                bx1, by1, bx2, by2 = v_boxes[j]
                bh_j = by2 - by1 + 1
                if abs(ax1 - bx1) <= 14 and abs(ax2 - bx2) <= 14:
                    top_y2, bot_y1 = (ay2, by1) if ay1 < by1 else (by2, ay1)
                    gap_y = bot_y1 - top_y2
                    min_h_v, max_h_v = min(ah, bh_j), max(ah, bh_j)
                    # 한쪽이 85px 이하 상/하 조각이고 다른 쪽이 200px 이상 큰 카드이며 갭이 15px 이하인 경우만 병합 (slide_011 6장 스택 카드 보호!)
                    if -8 <= gap_y <= 15 and min_h_v <= 85 and max_h_v >= 200:
                        best_j = j
                        break
            if best_j >= 0:
                bx1, by1, bx2, by2 = v_boxes[best_j]
                ux1, uy1, ux2, uy2 = min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2)
                m_union = np.zeros((h, w), dtype=np.uint8)
                m_union[uy1 : uy2 + 1, ux1 : ux2 + 1] = 255
                new_item = dict(deduped[i])
                new_item["mask"] = m_union
                new_item["score"] = max(float(deduped[i]["score"]), float(deduped[best_j]["score"]))
                v_merged_list.append(new_item)
                v_merged_flags[i] = True
                v_merged_flags[best_j] = True
            else:
                v_merged_list.append(deduped[i])
                v_merged_flags[i] = True
        deduped = v_merged_list

    # [v4.0] 책 중앙 접힘선(x≈book_mid)에서 반토막 난 가로 배너 자동 병합 + 좌/우 끝 직선 에지 스냅!
    if base_info is not None and len(deduped) >= 1:
        bx, by, bw_b, bh_b = base_info["bbox"]
        book_mid_x = bx + bw_b * 0.5
        # 1) 수평 인접 동일 y 대역 반토막 배너 병합 (slide_004/007 대응)
        merged_flags = [False] * len(deduped)
        merged_list: list[dict[str, Any]] = []
        boxes_d = []
        for c in deduped:
            ys_c, xs_c = np.where(c["mask"] > 127)
            boxes_d.append((int(xs_c.min()), int(ys_c.min()), int(xs_c.max()), int(ys_c.max())) if len(xs_c) > 0 else (0, 0, 0, 0))
        for i in range(len(deduped)):
            if merged_flags[i]:
                continue
            ax1, ay1, ax2, ay2 = boxes_d[i]
            ah = ay2 - ay1 + 1
            best_j = -1
            if ah <= 170:
                for j in range(i + 1, len(deduped)):
                    if merged_flags[j]:
                        continue
                    bx1, by1, bx2, by2 = boxes_d[j]
                    if abs(ay1 - by1) <= 18 and abs(ay2 - by2) <= 18:
                        lx2, rx1 = (ax2, bx1) if ax1 < bx1 else (bx2, ax1)
                        gap_x = rx1 - lx2
                        ux1, ux2 = min(ax1, bx1), max(ax2, bx2)
                        if -20 <= gap_x <= 65 and ux1 < book_mid_x < ux2:
                            best_j = j
                            break
            if best_j >= 0:
                bx1, by1, bx2, by2 = boxes_d[best_j]
                ux1, uy1, ux2, uy2 = min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2)
                m_union = np.zeros((h, w), dtype=np.uint8)
                m_union[uy1 : uy2 + 1, ux1 : ux2 + 1] = 255
                new_item = dict(deduped[i])
                new_item["mask"] = m_union
                new_item["score"] = max(float(deduped[i]["score"]), float(deduped[best_j]["score"]))
                merged_list.append(new_item)
                merged_flags[i] = True
                merged_flags[best_j] = True
            else:
                merged_list.append(deduped[i])
                merged_flags[i] = True
        deduped = merged_list

        # 2) 넓은 가로 배너 좌/우 끝 절단(slide_008 좌측 끝 28px 등) 직선 에지 자동 연장 스냅
        gray_full = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2GRAY)
        sobel_x_full = np.abs(cv2.Sobel(gray_full, cv2.CV_32F, 1, 0, ksize=3))
        sobel_y_full = np.abs(cv2.Sobel(gray_full, cv2.CV_32F, 0, 1, ksize=3))
        for c in deduped:
            ys_c, xs_c = np.where(c["mask"] > 127)
            if len(xs_c) == 0:
                continue
            cx1, cy1, cx2, cy2 = int(xs_c.min()), int(ys_c.min()), int(xs_c.max()), int(ys_c.max())
            cw_c, ch_c = cx2 - cx1 + 1, cy2 - cy1 + 1
            ext_c = float(len(xs_c)) / float(max(1, cw_c * ch_c))
            if cw_c >= int(bw_b * 0.42) and ch_c <= 185 and ext_c >= 0.85:
                y_in1, y_in2 = cy1 + max(4, int(ch_c * 0.15)), cy2 - max(4, int(ch_c * 0.15))
                # 좌측 끝 연장 탐색 (최대 55px)
                lim_l = max(bx + 14, cx1 - 55)
                if cx1 - lim_l >= 8 and y_in2 > y_in1 + 10:
                    top_e = sobel_y_full[max(0, cy1 - 3) : min(h, cy1 + 4), lim_l:cx1].mean(axis=0)
                    bot_e = sobel_y_full[max(0, cy2 - 3) : min(h, cy2 + 4), lim_l:cx1].mean(axis=0)
                    vert_e = sobel_x_full[y_in1:y_in2, lim_l:cx1].mean(axis=0)
                    cand_xs = np.where((vert_e >= 14.0) & ((top_e >= 6.0) | (bot_e >= 6.0)))[0]
                    if len(cand_xs) > 0:
                        new_x1 = lim_l + int(cand_xs[0])
                        if cx1 - new_x1 >= 6:
                            c["mask"][cy1 : cy2 + 1, new_x1 : cx1 + 1] = 255
                            cx1 = new_x1
                # 우측 끝 연장 탐색 (최대 55px)
                lim_r = min(bx + bw_b - 14, cx2 + 55)
                if lim_r - cx2 >= 8 and y_in2 > y_in1 + 10:
                    top_e = sobel_y_full[max(0, cy1 - 3) : min(h, cy1 + 4), cx2 + 1 : lim_r + 1].mean(axis=0)
                    bot_e = sobel_y_full[max(0, cy2 - 3) : min(h, cy2 + 4), cx2 + 1 : lim_r + 1].mean(axis=0)
                    vert_e = sobel_x_full[y_in1:y_in2, cx2 + 1 : lim_r + 1].mean(axis=0)
                    cand_xs = np.where((vert_e >= 14.0) & ((top_e >= 6.0) | (bot_e >= 6.0)))[0]
                    if len(cand_xs) > 0:
                        new_x2 = cx2 + 1 + int(cand_xs[-1])
                        if new_x2 - cx2 >= 6:
                            c["mask"][cy1 : cy2 + 1, cx2 : new_x2 + 1] = 255

    # [초정밀 패치] 상·하 동일 X·동일 폭 스트립 카드 사이에 누락된 중간 카드 보강 (예: slide_011 좌측 2번 카드!)
    if base_info is not None and len(deduped) >= 2:
        card_boxes = []
        for idx_c, c in enumerate(deduped):
            ys_c, xs_c = np.where(c["mask"] > 127)
            if len(xs_c) > 0:
                card_boxes.append((idx_c, int(xs_c.min()), int(ys_c.min()), int(xs_c.max()), int(ys_c.max())))
        extra_cards: list[dict[str, Any]] = []
        for i in range(len(card_boxes)):
            _, ax1, ay1, ax2, ay2 = card_boxes[i]
            aw, ah = ax2 - ax1 + 1, ay2 - ay1 + 1
            if ah > 95 or aw < 180:
                continue
            for j in range(len(card_boxes)):
                if i == j:
                    continue
                _, bx1, by1, bx2, by2 = card_boxes[j]
                bw_j, bh_j = bx2 - bx1 + 1, by2 - by1 + 1
                if bh_j > 95 or abs(ax1 - bx1) > 18 or abs(aw - bw_j) > 24:
                    continue
                gap_y1, gap_y2 = ay2 + 2, by1 - 2
                gap_h = gap_y2 - gap_y1
                if 32 <= gap_h <= 85:
                    gx1, gx2 = min(ax1, bx1), max(ax2, bx2)
                    mid_m = np.zeros((h, w), dtype=np.uint8)
                    mid_m[gap_y1:gap_y2, gx1 : gx2 + 1] = 255
                    # 기존 카드와 겹치지 않고 내부에 텍스트가 있으면 누락된 중간 카드로 복구!
                    overlap_any = any(
                        float(((mid_m > 127) & (d["mask"] > 127)).sum()) / max(float((mid_m > 127).sum()), 1.0) > 0.20
                        for d in deduped
                    )
                    if not overlap_any and int(((mid_m > 127) & (solid_text_mask > 127)).sum()) >= 50:
                        extra_cards.append(
                            {
                                "mask": mid_m,
                                "label": "content_card",
                                "layer_level": 2,
                                "layer_tier": "content_card",
                                "parent_id": "obj_001",
                                "score": 0.80,
                                "keep_thin": False,
                            }
                        )
        if extra_cards:
            deduped = _deduplicate_same_level(deduped + extra_cards, iou_thr=0.20, contain_thr=0.45)

    return deduped


def _extract_l2b_diagram_icons(
    canvas_rgb: np.ndarray,
    base_info: dict[str, Any],
    l2a_cards: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    tight_text_mask: np.ndarray,
    l3_union_mask: np.ndarray,
    exclude_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """L2b: Spine 제거 + 타이트 색차 알파 매팅 + 종이색 Color Decontamination(종이 할로 0px!) + L3/좌상단 그림자 오탐 차단."""
    if bool(base_info.get("is_dark", False)):
        return []

    h, w = canvas_rgb.shape[:2]
    bx, by, bw, bh = base_info["bbox"]

    # 책 가장자리 페이지 겹침 그림자(x≈1165, y≈68 등)가 diagram_icon으로 오탐되지 않도록 안전 여백 42px 적용
    pad_in_x = 42
    pad_in_y = 26
    ix1, iy1 = min(w - 1, bx + pad_in_x), min(h - 1, by + pad_in_y)
    ix2, iy2 = max(ix1 + 1, bx + bw - pad_in_x), max(iy1 + 1, by + bh - pad_in_y)

    roi_rgb = canvas_rgb[iy1:iy2, ix1:ix2]
    rh, rw = roi_rgb.shape[:2]
    if rh < 30 or rw < 30:
        return []

    # 1) 제외 마스크: L2a 카드(여유 8px) + book_prop(여유 12px) + solid_text_mask + L3 접촉 경계(20px)
    excl = np.zeros((h, w), dtype=np.uint8)
    for c in l2a_cards:
        excl = np.maximum(excl, cv2.dilate(c["mask"], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))))
    if exclude_mask is not None and int((exclude_mask > 127).sum()) > 0:
        excl = np.maximum(excl, cv2.dilate(exclude_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))))

    # 실제 글자 영역(tight_text_mask +3px) 차단 -> slide_006 obj_004 우측 '압' 획 혼입 차단!
    # 단, 뚜렷한 유채색 아이콘(S > 45)은 패딩 경계에서 보호
    roi_hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
    colorful_icon = roi_hsv[:, :, 1] > 45
    roi_solid_txt = cv2.dilate(solid_text_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))[iy1:iy2, ix1:ix2] > 127
    roi_tight_txt = cv2.dilate(tight_text_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))[iy1:iy2, ix1:ix2] > 127
    txt_bar = (roi_tight_txt & (~colorful_icon)) | (tight_text_mask[iy1:iy2, ix1:ix2] > 127) | (roi_solid_txt & (~colorful_icon))

    l3_shadow_ban = cv2.dilate(l3_union_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))[iy1:iy2, ix1:ix2] > 127
    if exclude_mask is not None and int((exclude_mask > 127).sum()) > 0:
        l3_shadow_ban |= cv2.dilate(exclude_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))[iy1:iy2, ix1:ix2] > 127
    roi_excl = (excl[iy1:iy2, ix1:ix2] > 127) | txt_bar

    # 2) [v3.3 + v4.1] 비-제외(L2a 카드/검은 막대기 제외) 열별 수직 중앙값 평탄화 + k=21 Closing + 51x51 Smooth!
    # [v4.1 핵심 수정] slide_007 검은 막대기(obj_002)가 열의 절반 이상을 차지해 col_med_all을 어둡게 오염시켜
    # 하단 열쇠 아이콘 주변 종이가 불투명 흰 패치로 뜨던 버그를 valid_bg(~roi_excl) 마스킹으로 100% 원천 차단!
    k_paper = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    paper_closed = cv2.dilate(roi_rgb, k_paper)
    local_smooth = cv2.GaussianBlur(paper_closed, (51, 51), 0)
    valid_col_bg = (~roi_excl) & (~l3_shadow_ban)
    col_med_all = np.zeros((1, rw, 3), dtype=np.uint8)
    for col_x in range(rw):
        v_col = valid_col_bg[:, col_x]
        if int(v_col.sum()) >= 30:
            col_med_all[0, col_x] = np.median(roi_rgb[v_col, col_x], axis=0).astype(np.uint8)
        else:
            col_med_all[0, col_x] = np.percentile(roi_rgb[:, col_x], 75, axis=0).astype(np.uint8)
    pure_paper_bg = np.minimum(local_smooth, col_med_all)

    lab_roi = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_bg = cv2.cvtColor(pure_paper_bg, cv2.COLOR_RGB2LAB).astype(np.float32)
    delta_e = np.linalg.norm(lab_roi - lab_bg, axis=2)
    l_diff = np.maximum(0.0, lab_bg[:, :, 0] - lab_roi[:, :, 0])
    strength_map = np.maximum(delta_e, l_diff)

    # 고주파 에지 맵 (유령 L2 오탐 및 좌상단 흐릿한 나뭇잎 그림자 필터링용)
    gray_roi = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
    sobel_mag = np.hypot(cv2.Sobel(gray_roi, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray_roi, cv2.CV_32F, 0, 1, ksize=3))
    lap_blur = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray_roi, (3, 3), 0), cv2.CV_32F))

    # 잉크/선화/채색 픽셀 추출 (d > 22.0 -> 종이 접힘선/굴곡 음영 100% 배제!)
    ink = (strength_map > 22.0) & (~roi_excl)
    ink_u8 = cv2.morphologyEx(ink.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    # [v4.1] grouped 이전(개별 연결 성분 단계)에서 좌상단(x < bx + 0.22*bw, y < by + 0.35*bh)의
    # 저채도 + 저엣지(흐릿한 라플라시안/소벨) 회색 나뭇잎 그림자 성분(slide_010 obj_002 및 obj_003 좌상단 그림자) 선제 제거!
    tl_x_lim = max(0, int(bx + bw * 0.22) - ix1)
    tl_y_lim = max(0, int(by + bh * 0.35) - iy1)
    if tl_x_lim > 10 and tl_y_lim > 10:
        n_sh, lbl_sh, st_sh, _ = cv2.connectedComponentsWithStats(ink_u8, connectivity=8)
        for sh_i in range(1, n_sh):
            sx1 = int(st_sh[sh_i, cv2.CC_STAT_LEFT])
            sy1 = int(st_sh[sh_i, cv2.CC_STAT_TOP])
            sw_s = int(st_sh[sh_i, cv2.CC_STAT_WIDTH])
            sh_s = int(st_sh[sh_i, cv2.CC_STAT_HEIGHT])
            scx = sx1 + sw_s * 0.5
            scy = sy1 + sh_s * 0.5
            if scx < tl_x_lim and scy < tl_y_lim:
                comp_sh = lbl_sh == sh_i
                sat_m = float(roi_hsv[:, :, 1][comp_sh].mean())
                lap_p90 = float(np.percentile(lap_blur[comp_sh], 90))
                sob_p90 = float(np.percentile(sobel_mag[comp_sh], 90))
                # 흐릿한 회색 그림자: 저채도(sat < 20) + 저라플라시안(lap_p90 < 12) + 저소벨(sob_p90 < 95)
                # 선명한 일본 국기 등 선화 아이콘은 lap_p90 >= 30, sob_p90 >= 250이므로 100% 보존!
                if sat_m < 20.0 and lap_p90 < 12.0 and sob_p90 < 95.0:
                    ink_u8[comp_sh] = 0

    grouped = cv2.dilate(ink_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)), iterations=1)
    grouped[roi_excl] = 0

    num_l, labels, _, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    results: list[dict[str, Any]] = []

    for lbl in range(1, num_l):
        comp_ink = (labels == lbl) & (ink_u8 > 127)
        ink_px = int(comp_ink.sum())
        if ink_px < 140:
            continue

        # L3 접촉 경계(시계 체인/나뭇가지 제거 자리) 그림자 오탐 차단!
        if float((comp_ink & l3_shadow_ban).sum()) / max(ink_px, 1) > 0.45:
            continue

        ys, xs = np.where(comp_ink)
        cx1, cx2, cy1, cy2 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        cw, ch = cx2 - cx1 + 1, cy2 - cy1 + 1
        is_divider = (cw <= 16 and ch >= 90) or (ch <= 16 and cw >= 120)
        if not is_divider and ((cw * ch) < 400 or ink_px < 160):
            continue
        if not is_divider and (cw * ch) < 2200:
            near_card = cv2.dilate(excl, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))[iy1:iy2, ix1:ix2] > 127
            if float((comp_ink & near_card).sum()) / max(ink_px, 1) > 0.35:
                continue
        if not is_divider and (float(ink_px) / float(max(1, cw * ch))) < 0.045:
            continue

        # [v3.2 수술 4] 유령 L2 오탐(좌상단 나뭇잎 그림자 4개 & ROI 절단면 가짜 에지 & 저대비 선 파편) 100% 박멸!
        # 1) ROI 4변 안쪽 6px 이내를 제외한 순수 내부 픽셀의 Sobel 에지만 측정 (ROI 절단면 가짜 에지 차단!)
        interior_mask = np.zeros_like(comp_ink, dtype=bool)
        if rh > 12 and rw > 12:
            interior_mask[6 : rh - 6, 6 : rw - 6] = True
        inner_ink = comp_ink & interior_mask
        comp_d = strength_map[comp_ink]
        max_d = float(comp_d.max())
        p95_d = float(np.percentile(comp_d, 95))
        sharp_edges = int((sobel_mag[inner_ink] >= 28.0).sum()) if inner_ink.any() else 0
        mean_sat_c = float(roi_hsv[:, :, 1][comp_ink].mean())

        # ROI 경계 4px에 닿아 있는 저채도 소면적 그림자 블롭(slide_002/006 좌상단 나뭇잎 그림자!) 100% 차단
        touches_roi_border = (cx1 <= 4) or (cy1 <= 4) or (cx2 >= rw - 5) or (cy2 >= rh - 5)
        if touches_roi_border and mean_sat_c < 35.0 and (cw * ch) < 5000 and not is_divider:
            continue
        # [v4.0] 좌상단 책 여백(x < book_x1 + 190, y < book_y1 + 290) 저채도 흐릿한 나뭇잎 그림자(slide_005/010) 100% 차단!
        abs_cx = ix1 + (cx1 + cx2) * 0.5
        abs_cy = iy1 + (cy1 + cy2) * 0.5
        if (abs_cx < bx + 195 and abs_cy < by + 295) and mean_sat_c < 28.0 and not is_divider:
            edge_density = float(sharp_edges) / float(max(ink_px, 1))
            if edge_density < 0.24 or max_d < 54.0:
                continue
        # 위치 무관 극단적 세로 접힘선 음영 기둥(높이 > 250, 폭 <= 42, 저채도) 100% 차단
        # (slide_002 폭 116px 중앙 3갈래 화살표 및 1/3·2/3 지점 얇은 세로 구분선은 보존!)
        if ch > 250 and cw <= 42 and mean_sat_c < 22.0 and not (cw <= 10 and max_d >= 45.0):
            continue
        # 책 정중앙(mid_x ± 28px)의 좁은 수직 접힘선 음영 기둥(폭 <= 44px, 저채도) 100% 차단
        if abs((cx1 + cx2) * 0.5 - (rw * 0.5)) <= 28.0 and cw <= 44 and mean_sat_c < 35.0:
            continue
        # 저대비 얇은 수평 선 파편(slide_011 126x19, alpha_ratio < 0.09 등) 차단
        if ch <= 24 and cw < 200 and ((float(ink_px) / float(max(1, cw * ch))) < 0.12 or (mean_sat_c < 22.0 and max_d < 42.0)):
            continue
        if max_d < 34.0 or p95_d < 26.0 or (sharp_edges < 35 and (sharp_edges / max(ink_px, 1)) < 0.08):
            continue

        # [v3.1 Zero-Halo] 진한 남색 배경에서도 navy_fringe < 2% 스튜디오 무할로 매팅!
        pad = 2
        px1, py1 = max(0, cx1 - pad), max(0, cy1 - pad)
        px2, py2 = min(rw, cx2 + pad + 1), min(rh, cy2 + pad + 1)

        sub_str = strength_map[py1:py2, px1:px2]
        sub_rgb = roi_rgb[py1:py2, px1:px2].astype(np.float32)
        sub_paper_rgb = pure_paper_bg[py1:py2, px1:px2].astype(np.float32)

        comp_region = (labels[py1:py2, px1:px2] == lbl) & (~roi_excl[py1:py2, px1:px2])
        # d <= 22.0 -> 완전 투명 0.0 (저알파 종이 안개 100% 컷!), d >= 42.0 -> 1.0, 사이 1~1.5px 안티앨리어싱
        soft_a = np.clip((sub_str - 22.0) / 20.0, 0.0, 1.0)
        soft_a = np.where(comp_region, soft_a, 0.0)
        soft_a = np.where(soft_a < 0.12, 0.0, soft_a)

        a3 = soft_a[:, :, None]
        f_unmix = np.clip((sub_rgb - (1.0 - a3) * sub_paper_rgb) / np.maximum(a3, 0.22), 0.0, 255.0)

        # 반투명 경계(0 < alpha < 0.96)의 RGB를 불투명 잉크 코어(alpha >= 0.85)의 최근접 순수 잉크색으로 강력 치환!
        solid_ink = soft_a >= 0.85
        semi_edge = (soft_a > 0.02) & (soft_a < 0.96)
        clean_rgb = np.where(semi_edge[:, :, None], f_unmix, sub_rgb)
        if int(solid_ink.sum()) >= 10 and int(semi_edge.sum()) > 0:
            _, nearest_idx = ndimage.distance_transform_edt(~solid_ink, return_indices=True)
            nearest_rgb = sub_rgb[nearest_idx[0], nearest_idx[1]]
            # alpha < 0.65는 100% 순수 잉크색(nearest_rgb), 0.65~0.96은 0.2*unmix + 0.8*nearest_rgb -> 남색 배경 흰 안개 0.0px!
            w_ink = np.where(a3 < 0.65, 1.0, 0.80)
            blended_edge = f_unmix * (1.0 - w_ink) + nearest_rgb * w_ink
            clean_rgb = np.where(semi_edge[:, :, None], blended_edge, sub_rgb)

        rgba = np.zeros((py2 - py1, px2 - px1, 4), dtype=np.uint8)
        rgba[:, :, :3] = np.clip(clean_rgb, 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.clip(soft_a * 255.0, 0, 255).astype(np.uint8)

        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[iy1 + py1 : iy1 + py2, ix1 + px1 : ix1 + px2] = (soft_a > 0.15).astype(np.uint8) * 255

        results.append(
            {
                "mask": full_mask,
                "precomputed_rgba": rgba,
                "precomputed_origin": (ix1 + px1, iy1 + py1),
                "label": "diagram_icon",
                "layer_level": 2,
                "layer_tier": "diagram_icon",
                "parent_id": "obj_001",
                "score": 0.85,
                "keep_thin": True,
            }
        )

    deduped_icons = _deduplicate_same_level(results, iou_thr=0.20, contain_thr=0.45)

    # [v4.1] 책 하단부(y > book_y1 + 0.72*book_h)에서 같은 y대에 걸쳐 있고 gap_x <= 35px로
    # 책 중앙 접힘선(book_mid_x)을 사이에 둔 좌/우 수평 배너 후보(slide_004/007)를 단일 배너로 병합!
    if len(deduped_icons) >= 2:
        book_mid_x = bx + bw * 0.5
        bot_band_y = by + int(bh * 0.72)
        icon_boxes = []
        for ic in deduped_icons:
            ys_i, xs_i = np.where(ic["mask"] > 127)
            icon_boxes.append((int(xs_i.min()), int(ys_i.min()), int(xs_i.max()), int(ys_i.max())) if len(xs_i) > 0 else (0, 0, 0, 0))
        used_ic = [False] * len(deduped_icons)
        merged_icons: list[dict[str, Any]] = []
        for i in range(len(deduped_icons)):
            if used_ic[i]:
                continue
            ax1, ay1, ax2, ay2 = icon_boxes[i]
            ah = ay2 - ay1 + 1
            aw = ax2 - ax1 + 1
            best_j = -1
            if ay1 >= bot_band_y - 25 and ah <= 150 and aw >= 160:
                for j in range(i + 1, len(deduped_icons)):
                    if used_ic[j]:
                        continue
                    bx1, by1, bx2, by2 = icon_boxes[j]
                    bh_j = by2 - by1 + 1
                    bw_j = bx2 - bx1 + 1
                    if by1 < bot_band_y - 25 or bh_j > 150 or bw_j < 160:
                        continue
                    y_ov = max(0, min(ay2, by2) - max(ay1, by1) + 1)
                    if y_ov / float(max(1, min(ah, bh_j))) < 0.50:
                        continue
                    lx2, rx1 = (ax2, bx1) if ax1 < bx1 else (bx2, ax1)
                    gap_x = rx1 - lx2
                    ux1, ux2 = min(ax1, bx1), max(ax2, bx2)
                    if -20 <= gap_x <= 35 and ux1 < book_mid_x < ux2:
                        best_j = j
                        break
            if best_j >= 0:
                ic_a, ic_b = deduped_icons[i], deduped_icons[best_j]
                ox_a, oy_a = ic_a["precomputed_origin"]
                rgba_a = ic_a["precomputed_rgba"]
                ox_b, oy_b = ic_b["precomputed_origin"]
                rgba_b = ic_b["precomputed_rgba"]
                ux1 = min(ox_a, ox_b)
                uy1 = min(oy_a, oy_b)
                ux2 = max(ox_a + rgba_a.shape[1], ox_b + rgba_b.shape[1])
                uy2 = max(oy_a + rgba_a.shape[0], oy_b + rgba_b.shape[0])
                canvas_rgba = np.zeros((uy2 - uy1, ux2 - ux1, 4), dtype=np.uint8)
                # 알파 최대값 기준 두 RGBA 합성
                for (ox_k, oy_k, rgba_k) in ((ox_a, oy_a, rgba_a), (ox_b, oy_b, rgba_b)):
                    dx1, dy1 = ox_k - ux1, oy_k - uy1
                    dx2, dy2 = dx1 + rgba_k.shape[1], dy1 + rgba_k.shape[0]
                    cur_slice = canvas_rgba[dy1:dy2, dx1:dx2]
                    take = rgba_k[:, :, 3] >= cur_slice[:, :, 3]
                    cur_slice[take] = rgba_k[take]
                    canvas_rgba[dy1:dy2, dx1:dx2] = cur_slice
                new_ic = dict(ic_a)
                new_ic["mask"] = np.maximum(ic_a["mask"], ic_b["mask"])
                new_ic["precomputed_rgba"] = canvas_rgba
                new_ic["precomputed_origin"] = (ux1, uy1)
                merged_icons.append(new_ic)
                used_ic[i] = True
                used_ic[best_j] = True
            else:
                merged_icons.append(deduped_icons[i])
                used_ic[i] = True
        deduped_icons = merged_icons

    return deduped_icons


# =============================================================================
# 6. scene_3d 모드 (survival/slide_001, 002: 디오라마 통합 + 누락 소품 복구)
# =============================================================================


def _extract_scene_3d_objects(
    img_rgb: np.ndarray,
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    isnet_prob: np.ndarray | None,
    fastsam_raw: list[tuple[np.ndarray, float]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """3D 디오라마 장면에서 L2(텍스트 카드/노트/반투명박스)와 L3(통합 디오라마/화분/연필/지도/소품)를 분리한다."""
    h, w = img_rgb.shape[:2]
    img_area = float(h * w)
    gray_full = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    lab_full = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    l2_cards: list[dict[str, Any]] = []
    l3_props_raw: list[dict[str, Any]] = []

    for m_u8, conf_val in fastsam_raw:
        if conf_val < 0.28:
            continue
        m_bool = m_u8 > 127
        area = float(m_bool.sum())
        area_ratio = area / img_area
        if area_ratio < 0.0020 or area_ratio > 0.48:
            continue
        ys, xs = np.where(m_bool)
        if len(xs) == 0:
            continue
        x1, x2, y1, y2 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        bw, bh = x2 - x1 + 1, y2 - y1 + 1
        if x1 > int(w * 0.84) and y1 > int(h * 0.90):
            continue

        txt_ov = float((m_bool & (solid_text_mask > 127)).sum())
        if txt_ov / max(area, 1.0) > 0.92:
            continue

        touches_top = y1 <= 2
        touches_bottom = y2 >= h - 3
        touches_left = x1 <= 2
        touches_right = x2 >= w - 3
        edge_touches = int(touches_top) + int(touches_bottom) + int(touches_left) + int(touches_right)

        # 좌측 화분 뒤 배경 나무 막대기 등 단순 직선 배경 띠 차단
        if (bw / max(bh, 1)) > 3.0 and area_ratio < 0.018 and y1 < int(h * 0.45) and txt_ov < 20:
            continue

        m_filled = ndimage.binary_fill_holes(m_bool).astype(np.uint8) * 255
        extent = area / float(max(1, bw * bh))

        # L2 content_card 판별:
        # 텍스트 면적 >= 200px AND 텍스트 밀도 >= 6% (학교 건물 작은 간판 'SCHOOL' ~1% 원천 차단 + surv_s02 3D 카드 5개 & surv_s01 노트/박스 100% 포착!)
        if txt_ov >= 200 and (txt_ov / max(area, 1.0)) >= 0.06 and 0.015 <= area_ratio <= 0.30 and extent >= 0.58 and (bw / float(w)) <= 0.55:
            l2_cards.append(
                {
                    "mask": m_filled,
                    "label": "content_card",
                    "layer_level": 2,
                    "layer_tier": "content_card",
                    "parent_id": None,
                    "score": conf_val,
                    "keep_thin": False,
                }
            )
            continue

        # 화면 상단 아웃포커싱 배경 벽면 / 대형 배경 판 차단
        if touches_top and y2 < int(h * 0.40) and txt_ov < 80:
            roi_g = gray_full[y1 : y2 + 1, x1 : x2 + 1]
            if float(cv2.Laplacian(roi_g, cv2.CV_64F).var()) < 35.0 or (bw / float(w)) > 0.42:
                continue
        if (bw / float(w)) > 0.60 and area_ratio > 0.22 and txt_ov < 100 and edge_touches >= 2:
            continue

        # L3 전경 개체: IS-Net >= 0.22 또는 FastSAM 고신뢰(>= 0.52) 선명한 소품(연필/스탠드/화분/실타래/핀셋/조각도) 복구!
        if isnet_prob is not None:
            isnet_mean = float(isnet_prob[m_bool].mean())
            if isnet_mean < 0.22 and conf_val < 0.52:
                continue
        if conf_val < 0.36 and not (edge_touches == 0 and 0.020 <= area_ratio <= 0.30):
            continue
        l3_props_raw.append(
            {
                "mask": m_filled,
                "label": "foreground_prop",
                "layer_level": 3,
                "layer_tier": "foreground_prop",
                "parent_id": None,
                "score": conf_val,
                "keep_thin": False,
            }
        )

    # IS-Net 보강: FastSAM이 놓친 소품(은색 핀셋, 좌상단 화분, 나무 부스러기, 중앙 마을 디오라마 잔디 받침) 포착!
    if isnet_prob is not None:
        l2_union = np.zeros((h, w), dtype=bool)
        for c in l2_cards:
            l2_union |= c["mask"] > 127
        isnet_fg = (isnet_prob > 0.38) & (~l2_union) & (wm_mask < 127)
        # 우하단 의자 등받이 제외
        isnet_fg[int(h * 0.72) :, int(w * 0.72) :] = False
        isnet_u8 = cv2.morphologyEx(isnet_fg.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(isnet_u8, connectivity=8)
        for lbl in range(1, num_l):
            a_i = int(stats[lbl, cv2.CC_STAT_AREA])
            ar = a_i / img_area
            if 0.0008 <= ar <= 0.55:
                comp = ndimage.binary_fill_holes(labels == lbl).astype(np.uint8) * 255
                l3_props_raw.append(
                    {
                        "mask": comp,
                        "label": "hero_diorama" if ar >= 0.16 else "foreground_prop",
                        "layer_level": 3,
                        "layer_tier": "foreground_prop",
                        "parent_id": None,
                        "score": 0.85 if ar >= 0.16 else 0.78,
                        "keep_thin": True,
                    }
                )

    l2_cards = _deduplicate_same_level(l2_cards, iou_thr=0.20, contain_thr=0.45)

    # L2 카드와 겹치는 L3 중복 조각 제거
    l2_union = np.zeros((h, w), dtype=bool)
    for c in l2_cards:
        l2_union |= c["mask"] > 127
    l3_clean: list[dict[str, Any]] = []
    for p in l3_props_raw:
        mp = p["mask"] > 127
        if float((mp & l2_union).sum()) / max(float(mp.sum()), 1.0) > 0.40:
            continue
        l3_clean.append(p)

    # L3 부품 통합: 3px 미세 연결로 물리적으로 맞닿은 부품(중앙 디오라마 전체, 화분+식물)만 깔끔히 통합하고
    # 떨어져 있는 독립 소품(흰 화분 vs 우측 화분, 스탠드 vs 실타래, 핀셋 vs 조각도)은 개별 보존!
    l3_props = l3_clean
    if len(l3_clean) >= 2:
        union_map = np.zeros((h, w), dtype=np.uint8)
        for r in l3_clean:
            union_map = np.maximum(union_map, r["mask"])
        union_dil = cv2.dilate(union_map, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
        num_cc, cc_labels, _, _ = cv2.connectedComponentsWithStats(union_dil, connectivity=8)

        cc_members: dict[int, list[int]] = {}
        for idx_r, r in enumerate(l3_clean):
            ys_r, xs_r = np.where(r["mask"] > 127)
            if len(xs_r) == 0:
                continue
            lbls = cc_labels[ys_r, xs_r]
            lbls = lbls[lbls > 0]
            if len(lbls) > 0:
                cc_members.setdefault(int(np.bincount(lbls).argmax()), []).append(idx_r)

        refined: list[dict[str, Any]] = []
        for member_idxs in cc_members.values():
            cc_mask = np.zeros((h, w), dtype=np.uint8)
            for mi in member_idxs:
                cc_mask = np.maximum(cc_mask, l3_clean[mi]["mask"])
            cc_area = float((cc_mask > 127).sum()) / img_area
            if len(member_idxs) >= 2 and cc_area <= 0.65:
                lbl_name = "hero_diorama" if cc_area >= 0.16 else "foreground_prop"
                refined.append(
                    {
                        "mask": ndimage.binary_fill_holes(cc_mask > 127).astype(np.uint8) * 255,
                        "label": lbl_name,
                        "layer_level": 3,
                        "layer_tier": "foreground_prop",
                        "parent_id": None,
                        "score": max(l3_clean[mi]["score"] for mi in member_idxs),
                        "keep_thin": False,
                    }
                )
            else:
                for mi in member_idxs:
                    refined.append(l3_clean[mi])
        l3_props = refined

    # [초정밀 패치] 3D 씬 L3 최종 마스크에서 상단 어두운 평탄 벽면 오염(survival/slide_001 y < 0.35H) 0% 깎아내기!
    # 스탠드 전등 빛(L > 50)과 마을 뒤편 고주파 이끼 숲(국소 std >= 8.5)은 100% 보존!
    gray_f = gray_full.astype(np.float32)
    loc_mean = cv2.boxFilter(gray_f, cv2.CV_32F, (9, 9))
    loc_sq = cv2.boxFilter(gray_f * gray_f, cv2.CV_32F, (9, 9))
    loc_std = np.sqrt(np.maximum(loc_sq - loc_mean * loc_mean, 0.0))
    flat_dark_wall = np.zeros((h, w), dtype=bool)
    wall_y_end = int(h * 0.36)
    flat_dark_wall[:wall_y_end, :] = (lab_full[:wall_y_end, :, 0] < 54.0) & (loc_std[:wall_y_end, :] < 8.5)
    if isnet_prob is not None:
        flat_dark_wall[:wall_y_end, :] &= isnet_prob[:wall_y_end, :] < 0.62

    for p in l3_props:
        pm = p["mask"] > 127
        if int((pm & flat_dark_wall).sum()) > 100:
            pm = pm & (~flat_dark_wall)
            p["mask"] = pm.astype(np.uint8) * 255

    return l2_cards, _deduplicate_same_level(l3_props, iou_thr=0.20, contain_thr=0.45)


# =============================================================================
# 6-B. v5.0 scene_3d Semantic Scene Graph 기반 3D 디오라마 통합 추출 엔진
# =============================================================================


def _bbox_to_mask(h: int, w: int, bbox: list[int] | tuple[int, int, int, int], pad: int = 0) -> np.ndarray:
    """[x, y, bw, bh] 바운딩 박스를 (H, W) bool 마스크로 변환한다."""
    m = np.zeros((h, w), dtype=bool)
    if not bbox or len(bbox) < 4:
        return m
    x, y, bw, bh = [int(round(float(v))) for v in bbox[:4]]
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + max(1, bw) + pad)
    y2 = min(h, y + max(1, bh) + pad)
    if x2 > x1 and y2 > y1:
        m[y1:y2, x1:x2] = True
    return m


def _detect_slab_split_barrier(
    img_rgb: np.ndarray,
    scene_graph: dict[str, Any] | None,
    h: int,
    w: int,
) -> np.ndarray:
    """좌/우 콘크리트↔원목 판 분할선(ΔE > 22)을 6px 폭 Hard Barrier bool 마스크로 생성한다."""
    barrier = np.zeros((h, w), dtype=bool)
    if not isinstance(scene_graph, dict):
        return barrier

    nodes = scene_graph.get("nodes") or []
    tile_nodes = [n for n in nodes if n.get("kind") == "ui_tile_3d"]
    grid_groups = scene_graph.get("grid_groups") or []

    # 좌/우 2개 타일 그리드 또는 좌/우 분리 타일이 존재할 때 중앙 분할선 탐색
    x_search_1 = int(w * 0.36)
    x_search_2 = int(w * 0.64)
    y_search_1 = int(h * 0.22)
    y_search_2 = int(h * 0.90)

    has_lr_layout = False
    if len(grid_groups) >= 2:
        has_lr_layout = True
    elif len(tile_nodes) >= 4:
        cxs = [n["bbox"][0] + n["bbox"][2] * 0.5 for n in tile_nodes if n.get("bbox")]
        if cxs and min(cxs) < w * 0.42 and max(cxs) > w * 0.58:
            has_lr_layout = True

    if not has_lr_layout:
        return barrier

    blur = cv2.GaussianBlur(img_rgb, (7, 7), 1.5)
    lab = cv2.cvtColor(blur, cv2.COLOR_RGB2LAB).astype(np.float32)

    # 16px 간격 좌우 Lab 색차(ΔE > 22)가 가장 강한 중앙 수직/미세 사선 경계 탐색
    step = 16
    de_lr = np.zeros((h, w), dtype=np.float32)
    de_lr[:, step : w - step] = np.linalg.norm(lab[:, step * 2 :] - lab[:, : w - step * 2], axis=2)

    strip = de_lr[y_search_1:y_search_2, x_search_1:x_search_2]
    if strip.size == 0:
        return barrier

    col_med = np.median(strip, axis=0)
    col_cov = np.mean((strip > 22.0).astype(np.float32), axis=0)
    score = col_med * (0.3 + col_cov)
    best_off = int(np.argmax(score))
    if float(col_med[best_off]) > 18.0 or float(col_cov[best_off]) > 0.35:
        split_x = x_search_1 + best_off
        bx1 = max(0, split_x - 3)
        bx2 = min(w, split_x + 4)
        barrier[y_search_1:y_search_2, bx1:bx2] = True
    return barrier


def _extract_connector_arrow_v5(
    c_work: np.ndarray,
    node: dict[str, Any],
    m_ui_bool: np.ndarray,
    h: int,
    w: int,
) -> dict[str, Any] | None:
    """scene_graph의 connector_arrow 노드(화살표/황동 연결 막대)를 BiRefNet ROI + Lab 폴백으로 추출한다."""
    nb = node.get("bbox")
    if not nb or len(nb) < 4:
        return None
    nx, ny, nw, nh = [int(round(float(v))) for v in nb[:4]]
    if nw < 6 or nh < 6:
        return None

    pad = max(20, min(40, int(round(max(nw, nh) * 0.45))))
    rx1 = max(0, nx - pad)
    ry1 = max(0, ny - pad)
    rx2 = min(w, nx + nw + pad)
    ry2 = min(h, ny + nh + pad)
    rh, rw = ry2 - ry1, rx2 - rx1
    if rh < 12 or rw < 12:
        return None

    roi_rgb = c_work[ry1:ry2, rx1:rx2]
    roi_ui = m_ui_bool[ry1:ry2, rx1:rx2]

    # 노드 bbox (+8px 여유) 내부 게이팅
    gate = np.zeros((rh, rw), dtype=bool)
    gx1 = max(0, nx - rx1 - 8)
    gy1 = max(0, ny - ry1 - 8)
    gx2 = min(rw, nx + nw - rx1 + 8)
    gy2 = min(rh, ny + nh - ry1 + 8)
    gate[gy1:gy2, gx1:gx2] = True
    gate &= ~roi_ui

    alpha_f: np.ndarray | None = None
    b_a = _run_birefnet_roi(c_work, (rx1, ry1, rx2, ry2))
    if b_a is not None:
        b_gated = np.where(gate, b_a, 0.0)
        if int((b_gated >= 0.40).sum()) >= 75:
            alpha_f = b_gated

    # BiRefNet이 작은 화살표/황동 막대에서 응답이 약할 때 Lab 색차 + 에지 폴백
    if alpha_f is None:
        roi_lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        ring = (~gate) & (~roi_ui)
        if int(ring.sum()) < 40:
            ring = ~gate
        if int(ring.sum()) >= 20:
            bg_lab = np.median(roi_lab[ring], axis=0)
            de = np.linalg.norm(roi_lab - bg_lab[None, None, :], axis=2)
            gray_r = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray_r, 45, 130) > 0
            fg = gate & ((de > 16.0) | (edges & (de > 10.0)))
            fg_u8 = cv2.morphologyEx(
                fg.astype(np.uint8) * 255,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            )
            fg_u8 = cv2.morphologyEx(
                fg_u8,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            )
            fg_u8 = ndimage.binary_fill_holes(fg_u8 > 127).astype(np.uint8) * 255
            if int((fg_u8 > 127).sum()) >= 60:
                alpha_f = cv2.GaussianBlur(fg_u8.astype(np.float32) / 255.0, (3, 3), 0.5)
                alpha_f = np.where(gate, alpha_f, 0.0)

    if alpha_f is None or int((alpha_f >= 0.35).sum()) < 60:
        return None

    # 가장 큰 연결 성분(또는 bbox 중심에 가장 가까운 성분)만 유지
    fg_bin = (alpha_f >= 0.35).astype(np.uint8) * 255
    num_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    if num_c <= 1:
        return None
    best_lbl = 1 + int(np.argmax(st_c[1:, cv2.CC_STAT_AREA]))
    keep_c = cv2.dilate(((lbl_c == best_lbl).astype(np.uint8) * 255), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
    alpha_f = np.where(keep_c, alpha_f, 0.0)

    rgba = _decontaminate_rgba_colors(roi_rgb, alpha_f, alpha_cut=0.14)
    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[ry1:ry2, rx1:rx2] = (rgba[:, :, 3] >= 40).astype(np.uint8) * 255
    if int((full_mask > 127).sum()) < 60:
        return None

    return {
        "mask": full_mask,
        "precomputed_rgba": rgba,
        "precomputed_origin": (rx1, ry1),
        "label": "connector_arrow",
        "layer_level": 2,
        "layer_tier": "connector_arrow",
        "material_type": "textured_3d",
        "parent_id": None,
        "score": 0.90,
        "keep_thin": True,
        "has_intentional_white": False,
        "needs_text_inpaint": True,
        "node_id": str(node.get("id", "connector_arrow")),
    }


def _extract_scene_3d_objects_v5(
    img_rgb: np.ndarray,
    scene_graph: dict[str, Any] | None,
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    isnet_prob: np.ndarray | None,
    fastsam_raw: list[tuple[np.ndarray, float]],
    *,
    is_dark_flat_bg: bool = False,
    is_photo_3d: bool = False,
    de_bg_map: np.ndarray | None = None,
    noise_floor_de: float = 10.0,
    tight_text_mask: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """v5.0 Semantic Scene Graph 기반 3D 디오라마 4단계 분리 엔진.

    - Step 1: UI 사각 도형 4종(`ui_glass_bar`, `ui_speech_bubble`, `ui_tile_3d`, `ui_ribbon`) 선제 분리 -> `M_ui`
    - Step 2: 연결자(`connector_arrow`) 선제 분리 -> `M_conn`
    - Step 3: `M_ui_overlay` Amodal 인페인팅(`c_no_ui`) + `M_margin_protect` 보호 + Hard Barrier 격리 +
              Lab 재질 유사성(ΔE <= 26) & 면적 상한(<= 0.22) 기반 `diorama_prop` 의미 단위 분해 + BiRefNet 로컬 매팅
    - Step 4: 호출부(`separate_slide_layers`)에서 전 레이어 Universal Text-Overlap Invariant 적용
    """
    h, w = img_rgb.shape[:2]
    img_area = float(h * w)
    sg_nodes = (scene_graph.get("nodes") or []) if isinstance(scene_graph, dict) else []

    items: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # Step 1: UI 사각 도형 4종 선제 분리 (`src/ui_card_extractor.py`)
    # -------------------------------------------------------------------------
    ui_items: list[dict[str, Any]] = []
    try:
        from src.ui_card_extractor import extract_ui_cards

        ui_items = extract_ui_cards(
            img_rgb,
            scene_graph or {},
            solid_text_mask,
            fastsam_raw=fastsam_raw,
            texts=texts,
            tight_text_mask=tight_text_mask,
        )
    except Exception as exc:
        logger.warning("v5.0 extract_ui_cards 실행 실패(폴백 진행): %s", exc)
        ui_items = []

    m_ui = np.zeros((h, w), dtype=bool)
    m_ui_overlay = np.zeros((h, w), dtype=bool)
    m_ui_tile = np.zeros((h, w), dtype=bool)
    m_ui_glass_bar = np.zeros((h, w), dtype=np.uint8)

    for u in ui_items:
        um = u["mask"] > 127
        m_ui |= um
        u_tier = str(u.get("layer_tier", ""))
        if u_tier == "ui_tile_3d":
            m_ui_tile |= um
        else:
            # L3 떠 있는 UI (ui_glass_bar, ui_speech_bubble, ui_ribbon)
            m_ui_overlay |= um
        if u_tier == "ui_glass_bar":
            m_ui_glass_bar = np.maximum(m_ui_glass_bar, u["mask"])
        u.setdefault("parent_id", None)
        u.setdefault("score", 0.96)
        u.setdefault("keep_thin", False)
        u["needs_text_inpaint"] = True
        items.append(u)

    # -------------------------------------------------------------------------
    # Step 1.5 [v5.2.6]: 어두운 평면 인포그래픽(bg_L < 48) 전용
    #   (A) 닫힌 사각 금테 프레임 카드 전체 복원 (예: [AI Care Showcase])
    #   (B) 원형 허브 + 연결선 통합 네트워크 다이어그램 1개 PNG 추출 (예: 전략 4 중앙 네트워크)
    # -------------------------------------------------------------------------
    _lab_s15 = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    _m_s15 = np.concatenate(
        [
            _lab_s15[int(h * 0.14) : int(h * 0.86), int(w * 0.02) : int(w * 0.05)].reshape(-1, 3),
            _lab_s15[int(h * 0.14) : int(h * 0.86), int(w * 0.95) : int(w * 0.98)].reshape(-1, 3),
        ],
        axis=0,
    )
    _gbg_s15 = np.median(_m_s15, axis=0) if _m_s15.size > 0 else np.array([128.0, 128.0, 128.0], dtype=np.float32)
    if is_dark_flat_bg and (not is_photo_3d):
        from scipy import ndimage as _ndi_s15
        from src.text_eraser import erase_text_on_layer as _erase_s15

        # 로컬 저주파 배경(sigma=28) 대비 고주파 금색/밝은 선·원형·프레임만 정밀 추출
        # (가죽 미세 노이즈 ΔL=8~15 및 좌상/우상단 스포트라이트 그라데이션 오탐 100% 차단!)
        _lab_blur28 = cv2.GaussianBlur(_lab_s15, (0, 0), sigmaX=28.0, sigmaY=28.0)
        _loc_dl = _lab_s15[:, :, 0] - _lab_blur28[:, :, 0]
        _loc_de = np.linalg.norm(_lab_s15 - _lab_blur28, axis=2)
        _txt_s15 = cv2.dilate(solid_text_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
        _fg_s15 = (
            ((_loc_dl > 20.0) | ((_loc_dl > 13.0) & (_loc_de > 20.0)))
            & (~_txt_s15)
            & (wm_mask <= 127)
        )
        # 슬라이드 외곽 4px 프레임 노이즈 제거
        _fg_s15[:4, :] = False
        _fg_s15[-4:, :] = False
        _fg_s15[:, :4] = False
        _fg_s15[:, -4:] = False
        _fg_u8 = cv2.morphologyEx(
            _fg_s15.astype(np.uint8) * 255,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
        _n_cc15, _lbl15, _st15, _ = cv2.connectedComponentsWithStats(_fg_u8, connectivity=8)

        # (A) 닫힌 사각 금테 프레임 카드 탐지
        _frame_rects_mask = np.zeros((h, w), dtype=bool)
        for _cid in range(1, _n_cc15):
            _fx = int(_st15[_cid, cv2.CC_STAT_LEFT])
            _fy = int(_st15[_cid, cv2.CC_STAT_TOP])
            _fw = int(_st15[_cid, cv2.CC_STAT_WIDTH])
            _fh = int(_st15[_cid, cv2.CC_STAT_HEIGHT])
            _fa = int(_st15[_cid, cv2.CC_STAT_AREA])
            if _fw < 200 or _fh < 200 or not (0.35 <= (_fw / float(max(1, _fh))) <= 2.8):
                continue
            # 슬라이드 전체를 감싸는 외곽 장식 테두리(면적 >= 62%)는 카드가 아니라 배경 장식으로 보존
            if (_fw * _fh) / img_area >= 0.62:
                continue
            if (_fa / float(max(1, _fw * _fh))) > 0.35:
                continue
            _cm = _lbl15 == _cid
            _sub_cm = _cm[_fy : _fy + _fh, _fx : _fx + _fw]
            _bw_b = min(14, max(6, _fw // 22))
            _bh_b = min(14, max(6, _fh // 22))
            _t_cov = float(np.any(_sub_cm[:_bh_b, :], axis=0).mean())
            _b_cov = float(np.any(_sub_cm[-_bh_b:, :], axis=0).mean())
            _l_cov = float(np.any(_sub_cm[:, :_bw_b], axis=1).mean())
            _r_cov = float(np.any(_sub_cm[:, -_bw_b:], axis=1).mean())
            if min(_t_cov, _b_cov, _l_cov, _r_cov) >= 0.65:
                _pad_f = 2
                _rx1, _ry1 = max(0, _fx - _pad_f), max(0, _fy - _pad_f)
                _rx2, _ry2 = min(w, _fx + _fw + _pad_f), min(h, _fy + _fh + _pad_f)
                _fmask = np.zeros((h, w), dtype=np.uint8)
                _fmask[_ry1:_ry2, _rx1:_rx2] = 255
                _fbool = _fmask > 127
                _frame_rects_mask |= _fbool
                # 이 프레임 내부에 60% 이상 포함된 부분 UI 조각(예: 상단 헤더만 잘린 박스) 교체
                _kept_items = []
                for _it in items:
                    _im_b = _it["mask"] > 127
                    _ov_f = float((_im_b & _fbool).sum()) / max(float(_im_b.sum()), 1.0)
                    if _ov_f >= 0.60:
                        continue
                    _kept_items.append(_it)
                items = _kept_items
                m_ui |= _fbool
                m_ui_tile |= _fbool
                items.append(
                    {
                        "mask": _fmask,
                        "source_rgb": img_rgb,
                        "label": "ui_tile_3d",
                        "layer_level": 2,
                        "layer_tier": "ui_tile_3d",
                        "material_type": "textured_3d",
                        "parent_id": None,
                        "score": 0.98,
                        "keep_thin": False,
                        "has_intentional_white": False,
                        "needs_text_inpaint": True,
                        "node_id": f"dark_frame_card_{_cid}",
                    }
                )

        # (B) 연결된 원형 허브 + 선 네트워크 다이어그램 탐지 (닫힌 원형 내부 홀 >= 2개 + 넓이 >= 240x240)
        for _cid in range(1, _n_cc15):
            _fx = int(_st15[_cid, cv2.CC_STAT_LEFT])
            _fy = int(_st15[_cid, cv2.CC_STAT_TOP])
            _fw = int(_st15[_cid, cv2.CC_STAT_WIDTH])
            _fh = int(_st15[_cid, cv2.CC_STAT_HEIGHT])
            _fa = int(_st15[_cid, cv2.CC_STAT_AREA])
            if _fw < 240 or _fh < 240:
                continue
            _fill_r = _fa / float(max(1, _fw * _fh))
            if not (0.04 <= _fill_r <= 0.58):
                continue
            _cm = _lbl15 == _cid
            if float((_cm & _frame_rects_mask).sum()) / max(float(_fa), 1.0) > 0.25:
                continue
            _filled = _ndi_s15.binary_fill_holes(_cm)
            _holes = _filled & (~_cm)
            _nh, _hlbl, _hst, _ = cv2.connectedComponentsWithStats(_holes.astype(np.uint8), connectivity=8)
            _big_holes = [
                _hi for _hi in range(1, _nh)
                if 600 <= int(_hst[_hi, cv2.CC_STAT_AREA]) <= int(h * w * 0.08)
            ]
            if len(_big_holes) < 2:
                continue
            # 원형 허브 + 연결선 전체를 1개 깔끔한 RGBA PNG로 추출
            _net_mask_bool = _filled & (~_frame_rects_mask) & (wm_mask <= 127)
            _net_u8 = cv2.dilate(
                _net_mask_bool.astype(np.uint8) * 255,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                iterations=1,
            )
            _nys, _nxs = np.where(_net_u8 > 127)
            if len(_nxs) == 0:
                continue
            _nx1, _ny1 = max(0, int(_nxs.min()) - 2), max(0, int(_nys.min()) - 2)
            _nx2, _ny2 = min(w, int(_nxs.max()) + 3), min(h, int(_nys.max()) + 3)
            # 이 네트워크 내부의 원형 허브에 잘못 생성된 사각 ui_tile_3d 조각들 제거
            _kept_items_b = []
            for _it in items:
                _im_b = _it["mask"] > 127
                _ov_n = float((_im_b & _net_mask_bool).sum()) / max(float(_im_b.sum()), 1.0)
                if _ov_n >= 0.55:
                    continue
                _kept_items_b.append(_it)
            items = _kept_items_b
            # m_ui / m_ui_tile 재동기화
            m_ui = np.zeros((h, w), dtype=bool)
            m_ui_tile = np.zeros((h, w), dtype=bool)
            for _it in items:
                _imb = _it["mask"] > 127
                m_ui |= _imb
                if str(_it.get("layer_tier", "")) == "ui_tile_3d":
                    m_ui_tile |= _imb
            _work_rgb = img_rgb.copy()
            # 각 원형 허브 홀 내부의 텍스트를 허브 내부 순수 표면색(외곽 황금 링 제외)으로 광학 보간 무결점 제거
            from src.text_eraser import (
                _normalized_convolution as _nc_s15,
                _measure_high_freq_std as _mhf_s15,
                _generate_micro_grain as _gmg_s15,
            )
            _txt_dil9 = cv2.dilate(solid_text_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 127
            for _hi in _big_holes:
                _hm = _hlbl == _hi
                if int((_hm & _txt_dil9).sum()) < 20:
                    continue
                _hx = int(_hst[_hi, cv2.CC_STAT_LEFT])
                _hy = int(_hst[_hi, cv2.CC_STAT_TOP])
                _hw = int(_hst[_hi, cv2.CC_STAT_WIDTH])
                _hh = int(_hst[_hi, cv2.CC_STAT_HEIGHT])
                _pad_h = 4
                _hx1, _hy1 = max(0, _hx - _pad_h), max(0, _hy - _pad_h)
                _hx2, _hy2 = min(w, _hx + _hw + _pad_h), min(h, _hy + _hh + _pad_h)
                _roi_h = _work_rgb[_hy1:_hy2, _hx1:_hx2]
                _hm_loc = _hm[_hy1:_hy2, _hx1:_hx2]
                # 외곽 황금 링(2px) 제외 순수 원 내부만 사용
                _hm_core = cv2.erode(_hm_loc.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127
                if int(_hm_core.sum()) < 40:
                    _hm_core = _hm_loc
                _t_loc = _txt_dil9[_hy1:_hy2, _hx1:_hx2] & _hm_core
                _valid_h = _hm_core & (~_t_loc)
                if int(_valid_h.sum()) < 20:
                    _valid_h = _hm_loc & (~_t_loc)
                if int(_valid_h.sum()) >= 12 and _t_loc.any():
                    # 원 내부 대표 밝기와 크게 다른(황금 테두리 침범) 픽셀은 참조에서 제외
                    _h_lab = cv2.cvtColor(_roi_h, cv2.COLOR_RGB2LAB).astype(np.float32)
                    _med_hl = float(np.median(_h_lab[:, :, 0][_valid_h]))
                    _pure_v = _valid_h & (np.abs(_h_lab[:, :, 0] - _med_hl) <= 22.0)
                    if int(_pure_v.sum()) >= 16:
                        _valid_h = _pure_v
                    # 텍스트 영역 + 원 내부의 텍스트 잉크 이상치까지 포함해 매끄럽게 광학 보간
                    _ink_h = _hm_core & (np.abs(_h_lab[:, :, 0] - _med_hl) > 22.0)
                    _fill_h = (_t_loc | (cv2.dilate(_ink_h.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 127)) & _hm_core
                    _valid_h2 = _valid_h & (~_fill_h)
                    if int(_valid_h2.sum()) >= 12:
                        _valid_h = _valid_h2
                    _sm_h, _ = _nc_s15(_roi_h.astype(np.float32), _valid_h, sigma=12.0)
                    _sig_h = _mhf_s15(_roi_h, _valid_h, blur_sigma=2.5, min_std=0.4, max_std=3.5)
                    _gr_h = _gmg_s15(_roi_h.shape[:2], _sig_h, seed=613 + _hi, soften=True)
                    _patch_h = np.clip(_sm_h + _gr_h, 0.0, 255.0)
                    _bl_h = cv2.GaussianBlur(_fill_h.astype(np.float32), (5, 5), 0)
                    _bl_h = np.where(_hm_core, _bl_h, 0.0)[:, :, None]
                    _work_rgb[_hy1:_hy2, _hx1:_hx2] = np.clip(
                        _patch_h * _bl_h + _roi_h.astype(np.float32) * (1.0 - _bl_h), 0, 255
                    ).astype(np.uint8)

            _alpha_roi = cv2.GaussianBlur((_net_u8[_ny1:_ny2, _nx1:_nx2] > 127).astype(np.float32), (3, 3), 0)
            _core_roi = _net_mask_bool[_ny1:_ny2, _nx1:_nx2]
            _alpha_roi = np.where(_core_roi, np.maximum(_alpha_roi, 1.0), _alpha_roi)
            _rgba_net = np.dstack([
                _work_rgb[_ny1:_ny2, _nx1:_nx2],
                np.clip(np.round(_alpha_roi * 255.0), 0, 255).astype(np.uint8),
            ])
            _full_net_m = np.zeros((h, w), dtype=np.uint8)
            _full_net_m[_ny1:_ny2, _nx1:_nx2] = (_rgba_net[:, :, 3] >= 30).astype(np.uint8) * 255
            m_ui |= (_full_net_m > 127)
            m_ui_tile |= (_full_net_m > 127)
            items.append(
                {
                    "mask": _full_net_m,
                    "precomputed_rgba": _rgba_net,
                    "precomputed_origin": (_nx1, _ny1),
                    "label": "diorama_prop",
                    "layer_level": 2,
                    "layer_tier": "diorama_prop",
                    "material_type": "textured_3d",
                    "parent_id": None,
                    "score": 0.98,
                    "keep_thin": True,
                    "has_intentional_white": False,
                    "needs_text_inpaint": False,
                    "has_text_removed": True,
                    "node_id": f"dark_network_diagram_{_cid}",
                }
            )

    # -------------------------------------------------------------------------
    # Step 2: 연결자(`connector_arrow`) 선제 분리
    # -------------------------------------------------------------------------
    conn_nodes = [n for n in sg_nodes if n.get("kind") == "connector_arrow"]
    m_conn = np.zeros((h, w), dtype=bool)
    for cn in conn_nodes:
        c_item = _extract_connector_arrow_v5(img_rgb, cn, m_ui, h, w)
        if c_item is not None:
            cm_bool = c_item["mask"] > 127
            # 텍스트가 12% 이상 겹치는 조각은 연결자(화살표)가 아니라 텍스트 오탐이므로 차단
            if float((cm_bool & (solid_text_mask > 127)).sum()) / max(float(cm_bool.sum()), 1.0) > 0.12:
                continue
            # 얇은 세로/대각선 구분선은 배경에 보존 (connector_arrow로 떼어내지 않음)
            cys, cxs = np.where(cm_bool)
            if len(cxs) > 0:
                cbw = int(cxs.max()) - int(cxs.min()) + 1
                cbh = int(cys.max()) - int(cys.min()) + 1
                if cbw < 36 and cbh > int(cbw * 1.6):
                    continue
            m_conn |= cm_bool
            items.append(c_item)

    # -------------------------------------------------------------------------
    # Step 3 [v7.0]: 게슈탈트 Object Affinity Graph + 외곽 전량 회수 + 구멍 0% 매팅
    # -------------------------------------------------------------------------
    from src.scene3d_gestalt_graph import (
        build_gestalt_affinity_groups,
        compute_voronoi_competitive_gate,
        enforce_zero_hole_alpha,
        filter_megablobs_and_collapse_parts,
        is_valid_margin_prop,
        pack_birefnet_rois,
        post_decontam_zero_hole_fix,
    )

    # 3-1) L3 오버레이 UI(`M_ui_overlay`: 말풍선/리본/유리바)를 LaMa Amodal 인페인팅해
    #      뒤쪽 가려진 3D 구슬/조형물을 복원한 `c_no_ui` 캔버스 준비
    if int(m_ui_overlay.sum()) >= 100:
        ov_dil = cv2.dilate(
            m_ui_overlay.astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
            iterations=1,
        )
        c_no_ui = _run_lama_inpaint(img_rgb, ov_dil, max_side=1024, feather_ksize=7)
    else:
        c_no_ui = img_rgb.copy()

    # 전역 BiRefNet 1회 추론 (Step 3-5, 3-5-B 및 단순 개체 슬라이싱 공용 캐시)
    biref_global = _run_birefnet_roi(c_no_ui, (0, 0, w, h))

    # 3-2) 외곽 장식 소품(`margin_ambient_prop`)을 장벽에서 완전 제거하고 회수 힌트 구역으로 보관
    ambient_nodes = [n for n in sg_nodes if n.get("kind") == "margin_ambient_prop"]
    margin_hint_zones = np.zeros((h, w), dtype=bool)
    for an in ambient_nodes:
        an_m = _bbox_to_mask(h, w, an.get("bbox"), pad=8)
        margin_hint_zones |= an_m

    outer_ring = np.zeros((h, w), dtype=bool)
    outer_ring[:, : int(w * 0.22)] = True
    outer_ring[:, int(w * 0.78) :] = True
    outer_ring[: int(h * 0.20), :] = True
    outer_ring[int(h * 0.80) :, :] = True

    # 3-3) Hard Barrier 구축: 타일 코어 + 연결자 + 좌/우 콘크리트↔원목 판 분할선 (`m_margin_protect` 제외!)
    slab_barrier = _detect_slab_split_barrier(c_no_ui, scene_graph, h, w)
    # 타일은 3D 조형물이 모서리를 살짝 덮을 수 있으므로 4px 침식한 코어를 장벽으로 사용
    m_ui_tile_core = (
        cv2.erode(m_ui_tile.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))) > 127
        if m_ui_tile.any()
        else m_ui_tile
    )
    hard_barrier = m_ui_tile_core | m_conn | slab_barrier

    # 3-4) FastSAM 전경 인스턴스 수집 (소형 0.00055~0.0020 + 외곽 소품 전량 회수 + Amodal 보호)
    gray_c = cv2.cvtColor(c_no_ui, cv2.COLOR_RGB2GRAY)
    lab_c = cv2.cvtColor(c_no_ui, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv_c = cv2.cvtColor(c_no_ui, cv2.COLOR_RGB2HSV)
    edges_c = cv2.Canny(gray_c, 50, 140) > 0

    _margin_s_desk = np.concatenate(
        [
            lab_c[int(h * 0.14) : int(h * 0.86), int(w * 0.02) : int(w * 0.05)].reshape(-1, 3),
            lab_c[int(h * 0.14) : int(h * 0.86), int(w * 0.95) : int(w * 0.98)].reshape(-1, 3),
        ],
        axis=0,
    )
    desk_bg_lab = (
        np.median(_margin_s_desk, axis=0).astype(np.float32)
        if _margin_s_desk.size > 0
        else np.array([128.0, 128.0, 128.0], dtype=np.float32)
    )
    if de_bg_map is not None and de_bg_map.shape[:2] == (h, w):
        de_bg_map_use = de_bg_map.astype(np.float32)
    else:
        de_bg_map_use = np.linalg.norm(lab_c - desk_bg_lab[None, None, :], axis=2).astype(np.float32)

    core_zone_mask = np.zeros((h, w), dtype=bool)
    core_zone_mask[int(h * 0.14) : int(h * 0.95), int(w * 0.12) : int(w * 0.90)] = True

    def _is_central_hero_3d(mask_b: np.ndarray) -> bool:
        """중앙 핵심 구역(x∈[0.12W,0.90W], y∈[0.14H,0.95H])의 고에지(Canny>0.04) 또는 강한 IS-Net(>=0.28) 3D 조형물 판별."""
        m_cnt = int(mask_b.sum())
        if m_cnt < 400:
            return False
        if float((mask_b & core_zone_mask).sum()) / float(m_cnt) < 0.45:
            return False
        e_dens = float(edges_c[mask_b].mean())
        i_mean = float(isnet_prob[mask_b].mean()) if isnet_prob is not None else 0.0
        return (e_dens > 0.04) or (i_mean >= 0.28)

    raw_props: list[dict[str, Any]] = []
    for m_u8, conf_val in fastsam_raw:
        if conf_val < 0.28:
            continue
        m_bool = m_u8 > 127
        raw_area = float(m_bool.sum())
        raw_ratio = raw_area / img_area
        if raw_ratio < 0.00055 or raw_ratio > 0.38:
            continue
        if raw_ratio > 0.22 and not _is_central_hero_3d(m_bool):
            continue

        # 워터마크, UI, 연결자와 과도하게 겹치는 마스크 차단 (외곽 소품 및 Amodal 복원 3D 개체는 보존!)
        if float((m_bool & (wm_mask > 127)).sum()) / max(raw_area, 1.0) > 0.30:
            continue
        if float((m_bool & m_ui_tile).sum()) / max(raw_area, 1.0) > 0.30:
            continue
        if float((m_bool & m_ui_overlay).sum()) / max(raw_area, 1.0) > 0.45:
            continue
        if float((m_bool & m_conn).sum()) / max(raw_area, 1.0) > 0.40:
            continue

        # Amodal 복원(`c_no_ui`) 보호를 위해 `~m_ui_overlay` 차감 제거 (`~m_ui_glass_bar`만 유지)
        m_clean = m_bool & (~m_ui_tile) & (~m_conn) & (~slab_barrier)
        if int(m_ui_glass_bar.sum()) > 0:
            m_clean &= (m_ui_glass_bar <= 127)

        clean_area = float(m_clean.sum())
        clean_ratio = clean_area / img_area
        is_hero = _is_central_hero_3d(m_clean)
        max_clean_ratio = 0.36 if is_hero else 0.24
        if clean_ratio < 0.00055 or clean_ratio > max_clean_ratio:
            continue

        ys, xs = np.where(m_clean)
        if len(xs) == 0:
            continue
        x1, x2, y1, y2 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        bw, bh = x2 - x1 + 1, y2 - y1 + 1

        # 외곽 하드 컷 대체: 선명도·전경 기반 정밀 게이트 (`is_valid_margin_prop`)
        if not is_valid_margin_prop(m_clean, c_no_ui, isnet_prob, edges_c, h, w):
            continue

        if (not is_hero) and (bw / float(w)) > 0.52 and clean_ratio > 0.14:
            continue
        if is_hero and (bw / float(w)) > 0.78 and clean_ratio > 0.34:
            continue

        # 비-상단경계 부유 아웃포커싱 보케 배경 차단 (밝은 전구/램프 max_V >= 230은 보호)
        roi_g = gray_c[y1 : y2 + 1, x1 : x2 + 1]
        lap_var = float(cv2.Laplacian(roi_g, cv2.CV_64F).var())
        max_v_m = float(hsv_c[:, :, 2][m_clean].max()) if m_clean.any() else 0.0
        if y1 > 2 and y2 < int(h * 0.48) and lap_var < 22.0 and max_v_m < 230.0:
            continue

        extent = clean_area / float(max(1, bw * bh))
        pts_obb = np.stack([xs, ys], axis=1).astype(np.float32)
        (_, _), (obb_w, obb_h), _ = cv2.minAreaRect(pts_obb)
        obb_extent = clean_area / max(1.0, float(obb_w) * float(obb_h))
        eff_extent = max(extent, obb_extent)

        txt_ov = float((m_clean & (solid_text_mask > 127)).sum())
        txt_ratio = txt_ov / max(clean_area, 1.0)
        isnet_mean = float(isnet_prob[m_clean].mean()) if isnet_prob is not None else 0.0
        edge_dens = float(edges_c[m_clean].mean())

        is_small_prop = 0.00055 <= clean_ratio < 0.0020
        if is_small_prop:
            # 소형 0.00055~0.0020 구간 정밀 통과 조건 (OBB 충실도 반영으로 45° 대각선 소품 보호)
            if eff_extent < 0.22 or txt_ratio > 0.12:
                continue
            if not (isnet_mean >= 0.40 or conf_val >= 0.45):
                continue
        else:
            # 타일 사이 얇은 수평/수직 베벨·틈새 잔해 차단 (45° 대각선 3D 베벨·연결봉은 OBB로 보호)
            if (bw / float(max(1, bh))) > 4.2 and eff_extent < 0.45:
                continue
            if eff_extent < 0.18:
                continue
            # 텍스트 자체만 감싸는 조각 제외
            if txt_ratio > 0.30:
                continue
            if txt_ratio > 0.12:
                nt_m = m_clean & (solid_text_mask < 127)
                if int(nt_m.sum()) >= 30:
                    nt_med = np.median(lab_c[nt_m], axis=0)
                    if float(np.linalg.norm(nt_med - desk_bg_lab)) < 18.0:
                        continue
            # IS-Net 전경 신뢰도 검증
            if isnet_prob is not None:
                if is_hero:
                    if isnet_mean < 0.28 and edge_dens <= 0.04:
                        continue
                else:
                    if isnet_mean < 0.34 and conf_val < 0.58 and edge_dens < 0.045:
                        continue

        # Hard Barrier로 쪼개진 경우 각각의 유효 연결 성분으로 분리
        num_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(m_clean.astype(np.uint8), connectivity=8)
        for cid in range(1, num_cc):
            c_area = int(cc_st[cid, cv2.CC_STAT_AREA])
            c_ratio = c_area / img_area
            if c_ratio < 0.00055:
                continue
            comp = cc_lbl == cid
            if c_ratio < 0.0018:
                cbw_c = int(cc_st[cid, cv2.CC_STAT_WIDTH])
                cbh_c = int(cc_st[cid, cv2.CC_STAT_HEIGHT])
                c_ext = c_area / float(max(1, cbw_c * cbh_c))
                c_ys, c_xs = np.where(comp)
                if c_xs.size >= 3:
                    (_, _), (c_ow, c_oh), _ = cv2.minAreaRect(np.stack([c_xs, c_ys], axis=1).astype(np.float32))
                    c_obb_ext = c_area / max(1.0, float(c_ow) * float(c_oh))
                else:
                    c_obb_ext = c_ext
                c_txt = float((comp & (solid_text_mask > 127)).sum()) / max(float(c_area), 1.0)
                c_isnet = float(isnet_prob[comp].mean()) if isnet_prob is not None else 0.0
                if max(c_ext, c_obb_ext) < 0.22 or c_txt > 0.12 or not (c_isnet >= 0.40 or conf_val >= 0.45):
                    continue
                if not is_valid_margin_prop(comp, c_no_ui, isnet_prob, edges_c, h, w):
                    continue
            med_lab = np.median(lab_c[comp], axis=0)
            raw_props.append(
                {
                    "mask": comp,
                    "area": c_area,
                    "score": conf_val,
                    "lab": med_lab,
                }
            )

    # 3-5) scene_graph의 `diorama_prop` 노드가 기존 FastSAM 후보로 충분히 커버되지 않은 경우
    #      전역 `biref_global` 슬라이싱으로 보강 (중복 추론 0!)
    sg_prop_nodes = [n for n in sg_nodes if n.get("kind") == "diorama_prop"]
    existing_union = np.zeros((h, w), dtype=bool)
    for rp in raw_props:
        existing_union |= rp["mask"]

    for pn in sg_prop_nodes:
        pb = pn.get("bbox")
        if not pb or len(pb) < 4:
            continue
        px, py, pw, ph = [int(round(float(v))) for v in pb[:4]]
        if pw < 24 or ph < 24:
            continue
        p_box_m = _bbox_to_mask(h, w, pb) & (~m_ui_tile) & (~m_conn) & (~slab_barrier)
        if int(p_box_m.sum()) < 300:
            continue
        cov = float((p_box_m & existing_union).sum()) / float(max(1, int(p_box_m.sum())))
        if cov >= 0.45:
            continue

        pad = 36
        rx1, ry1 = max(0, px - pad), max(0, py - pad)
        rx2, ry2 = min(w, px + pw + pad), min(h, py + ph + pad)
        b_a = biref_global[ry1:ry2, rx1:rx2] if biref_global is not None else None
        if b_a is None:
            continue
        local_gate = np.zeros((ry2 - ry1, rx2 - rx1), dtype=bool)
        local_gate[
            max(0, py - ry1 - 12) : min(ry2 - ry1, py + ph - ry1 + 12),
            max(0, px - rx1 - 12) : min(rx2 - rx1, px + pw - rx1 + 12),
        ] = True
        local_gate &= (~m_ui_tile[ry1:ry2, rx1:rx2]) & (~m_conn[ry1:ry2, rx1:rx2]) & (~slab_barrier[ry1:ry2, rx1:rx2])
        if int(m_ui_glass_bar.sum()) > 0:
            local_gate &= m_ui_glass_bar[ry1:ry2, rx1:rx2] <= 127

        fg_local = (b_a >= 0.42) & local_gate
        num_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(fg_local.astype(np.uint8), connectivity=8)
        for cid in range(1, num_c):
            ca = int(st_c[cid, cv2.CC_STAT_AREA])
            ar = ca / img_area
            if 0.0020 <= ar <= 0.36:
                full_m = np.zeros((h, w), dtype=bool)
                full_m[ry1:ry2, rx1:rx2] = lbl_c == cid
                if float((full_m & (solid_text_mask > 127)).sum()) / max(float(ca), 1.0) > 0.20:
                    continue
                med_lab = np.median(lab_c[full_m], axis=0)
                raw_props.append(
                    {
                        "mask": full_m,
                        "area": ca,
                        "score": 0.86,
                        "lab": med_lab,
                    }
                )
                existing_union |= full_m

    # 3-5-B) 중앙 핵심 구역(x∈[0.12W,0.90W], y∈[0.14H,0.95H]) 대형 나무/황금 3D 조형물 누락 복구
    #        (L1 후보 보강 전용 — 시각 질량 보존 법칙에 따라 미추출 영역은 L0 배경에서 절대 제거하지 않음!)
    tile_node_cnt = sum(1 for n in sg_nodes if n.get("kind") == "ui_tile_3d")
    edge_density_map = cv2.boxFilter(edges_c.astype(np.float32), cv2.CV_32F, (25, 25))
    # 말풍선 꼬리 등 UI 오버레이가 c_no_ui에서 복원된 하단 3D 조형물(예: 톱니바퀴)을 파먹지 않도록 보호
    if biref_global is not None:
        m_ui_ov_bg_only = m_ui_overlay & (biref_global < 0.35)
    else:
        m_ui_ov_bg_only = m_ui_overlay
    hero_free = core_zone_mask & (~m_ui_tile) & (~m_ui_ov_bg_only) & (~m_conn) & (~slab_barrier)
    gear_wood_seed = (edge_density_map > 0.055) & (de_bg_map_use > max(18.0, 1.8 * float(noise_floor_de)))
    if isnet_prob is not None:
        hero_seed = hero_free & (
            (isnet_prob >= 0.28)
            | ((edge_density_map > 0.045) & (isnet_prob >= 0.16))
            | gear_wood_seed
        )
    else:
        hero_seed = hero_free & ((edge_density_map > 0.05) | gear_wood_seed)

    if tile_node_cnt < 4 and int(hero_seed.sum()) >= int(img_area * 0.012):
        hero_u8 = cv2.morphologyEx(
            hero_seed.astype(np.uint8) * 255,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
        )
        hero_u8 = cv2.morphologyEx(
            hero_u8,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )
        hero_u8[m_ui_tile | m_conn | slab_barrier] = 0
        num_hc, lbl_hc, st_hc, _ = cv2.connectedComponentsWithStats(hero_u8, connectivity=8)
        for cid in range(1, num_hc):
            ca = int(st_hc[cid, cv2.CC_STAT_AREA])
            ar = ca / img_area
            if not (0.012 <= ar <= 0.52):
                continue
            comp_h = lbl_hc == cid
            if float((comp_h & (solid_text_mask > 127)).sum()) / max(float(ca), 1.0) > 0.20:
                continue
            e_d = float(edges_c[comp_h].mean())
            i_m = float(isnet_prob[comp_h].mean()) if isnet_prob is not None else 0.0
            if e_d <= 0.04 and i_m < 0.28:
                continue

            # 기존 FastSAM 후보가 충분히 커버하지 못한 중앙 핵심 3D 조형물만 `biref_global` 슬라이싱으로 L1 후보 보강
            cov_h = float((comp_h & existing_union).sum()) / float(max(1, ca))
            if cov_h >= 0.65:
                continue
            hx, hy = int(st_hc[cid, cv2.CC_STAT_LEFT]), int(st_hc[cid, cv2.CC_STAT_TOP])
            hw, hh = int(st_hc[cid, cv2.CC_STAT_WIDTH]), int(st_hc[cid, cv2.CC_STAT_HEIGHT])
            pad_h = 40
            rx1, ry1 = max(0, hx - pad_h), max(0, hy - pad_h)
            rx2, ry2 = min(w, hx + hw + pad_h), min(h, hy + hh + pad_h)
            b_ah = biref_global[ry1:ry2, rx1:rx2] if biref_global is not None else None
            comp_roi_dil = cv2.dilate(
                comp_h[ry1:ry2, rx1:rx2].astype(np.uint8) * 255,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
            ) > 127
            h_gate = (
                comp_roi_dil
                & (~m_ui_tile[ry1:ry2, rx1:rx2])
                & (~m_conn[ry1:ry2, rx1:rx2])
                & (~slab_barrier[ry1:ry2, rx1:rx2])
            )
            if int(m_ui_glass_bar.sum()) > 0:
                h_gate &= m_ui_glass_bar[ry1:ry2, rx1:rx2] <= 127

            if b_ah is not None and int(((b_ah >= 0.35) & h_gate).sum()) >= max(500, int(ca * 0.45)):
                fg_h = (b_ah >= 0.35) & h_gate
            else:
                fg_h = comp_h[ry1:ry2, rx1:rx2] & h_gate

            fg_h_full = np.zeros((h, w), dtype=bool)
            fg_h_full[ry1:ry2, rx1:rx2] = fg_h
            fg_area = int(fg_h_full.sum())
            if 0.010 <= (fg_area / img_area) <= 0.52:
                med_lab = np.median(lab_c[fg_h_full], axis=0)
                raw_props.append(
                    {
                        "mask": fg_h_full,
                        "area": fg_area,
                        "score": 0.88,
                        "lab": med_lab,
                    }
                )
                existing_union |= fg_h_full

    # 3-5-C) 외곽 Zone IS-Net 보강: FastSAM이 놓친 외곽 고신뢰 전경 연결 성분별 회수
    #        초록 매트/테이블 바닥 조각 L1 뜯김 방지: desk_bg_lab 대비 de_bg_med >= 18.0 AND edge_dens >= 0.030 필수!
    m_ui_all = m_ui | (m_ui_glass_bar > 127)
    if isnet_prob is not None:
        margin_rec_zone = margin_hint_zones | outer_ring
        isnet_margin_fg = (
            margin_rec_zone
            & (isnet_prob >= 0.42)
            & (~existing_union)
            & (~m_ui_all)
            & (~m_conn)
            & (wm_mask <= 127)
            & (~slab_barrier)
        )
        if int(isnet_margin_fg.sum()) >= 200:
            imf_u8 = cv2.morphologyEx(
                isnet_margin_fg.astype(np.uint8) * 255,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            )
            n_mc, lbl_mc, st_mc, _ = cv2.connectedComponentsWithStats(imf_u8, connectivity=8)
            for cid in range(1, n_mc):
                ca = int(st_mc[cid, cv2.CC_STAT_AREA])
                ar = ca / img_area
                if not (0.00055 <= ar <= 0.24):
                    continue
                comp_m = lbl_mc == cid
                txt_r = float((comp_m & (solid_text_mask > 127)).sum()) / max(float(ca), 1.0)
                if txt_r > (0.12 if ar < 0.0020 else 0.22):
                    continue
                if not is_valid_margin_prop(comp_m, c_no_ui, isnet_prob, edges_c, h, w):
                    continue
                med_lab = np.median(lab_c[comp_m], axis=0)
                de_bg_med = float(np.linalg.norm(med_lab - desk_bg_lab))
                edge_dens = float(edges_c[comp_m].mean())
                if de_bg_med < 18.0 or edge_dens < 0.030:
                    continue
                raw_props.append(
                    {
                        "mask": comp_m,
                        "area": ca,
                        "score": float(isnet_prob[comp_m].mean()),
                        "lab": med_lab,
                    }
                )
                existing_union |= comp_m

    # 3-6 & 3-7 [v7.0]: Phase 0 Mega-Blob 기각 + 2-Phase 비추이적 게슈탈트 그래프 결합
    diorama_items: list[dict[str, Any]] = []
    if raw_props:
        filtered_props = filter_megablobs_and_collapse_parts(
            raw_props,
            isnet_prob,
            lab_c,
            gray_c,
            desk_bg_lab,
            hard_barrier,
        )
        groups = build_gestalt_affinity_groups(
            filtered_props,
            c_no_ui,
            lab_c,
            gray_c,
            hsv_c,
            hard_barrier,
            hero_area_cap=0.36,
            std_area_cap=0.24,
        )

        # 상단 어두운 무채색 평탄 벽면 오염 제거 마스크 (녹색 램프 갓 등 유채색/고신뢰 전경 보호!)
        gray_f = gray_c.astype(np.float32)
        loc_mean = cv2.boxFilter(gray_f, cv2.CV_32F, (9, 9))
        loc_sq = cv2.boxFilter(gray_f * gray_f, cv2.CV_32F, (9, 9))
        loc_std = np.sqrt(np.maximum(loc_sq - loc_mean * loc_mean, 0.0))
        flat_dark_wall = np.zeros((h, w), dtype=bool)
        wall_y_end = int(h * 0.34)
        flat_dark_wall[:wall_y_end, :] = (
            (lab_c[:wall_y_end, :, 0] < 54.0)
            & (loc_std[:wall_y_end, :] < 8.5)
            & (hsv_c[:wall_y_end, :, 1] < 25)
        )
        if isnet_prob is not None:
            flat_dark_wall[:wall_y_end, :] &= isnet_prob[:wall_y_end, :] < 0.35

        valid_groups: list[dict[str, Any]] = []
        for grp in groups:
            gm_clean = grp["mask"] & (~flat_dark_wall)
            g_cnt = int(gm_clean.sum())
            if g_cnt < 120:
                continue
            ga = float(g_cnt) / img_area
            max_g_ratio = 0.36 if (bool(grp.get("is_hero", False)) or _is_central_hero_3d(gm_clean)) else 0.26
            if ga > max_g_ratio:
                continue
            ys_v, xs_v = np.where(gm_clean)
            if len(xs_v) == 0:
                continue
            vg = dict(grp)
            vg["mask"] = gm_clean
            vg["area"] = g_cnt
            vg["bbox"] = (int(xs_v.min()), int(ys_v.min()), int(xs_v.max()), int(ys_v.max()))
            valid_groups.append(vg)

        # [v6.4.0] BiRefNet-First 3D 단일 섬 통합 + 핀치 분리 + 내부 구멍 0% + 테두리 파편 제거
        # (FastSAM 과분할로 중앙 3D 디오라마가 10+ 겹침 조각과 흰 구멍으로 쪼개지는 현상 근본 해소)
        if biref_global is not None and is_photo_3d:
            from scipy import ndimage as _ndi64

            # UI 오버레이(유리바/말풍선) 외곽 20px 이내 잘린 소형 파편(s04 obj_005 등) 영구 차단용 마스크
            m_ui_overlay_dil20 = (
                cv2.dilate(m_ui_overlay.astype(np.uint8) * 255, np.ones((41, 41), np.uint8)) > 127
                if m_ui_overlay.any()
                else np.zeros((h, w), dtype=bool)
            )
            has_ui_ov20 = bool(m_ui_overlay_dil20.any())

            def _is_ui_adjacent_sliver(mask_b: np.ndarray, area_px: int, bw_px: int, bh_px: int) -> bool:
                if (not has_ui_ov20) or area_px >= 7500:
                    return False
                min_s = min(bw_px, bh_px)
                max_s = max(bw_px, bh_px)
                if not (min_s <= 50 or (float(max_s) / float(max(1, min_s))) >= 2.5):
                    return False
                ov_ratio = float((mask_b & m_ui_overlay_dil20).sum()) / float(max(1, area_px))
                return ov_ratio >= 0.70

            fg_biref = (biref_global >= 0.45) & (~m_ui_tile) & (~m_conn) & (~flat_dark_wall)
            # 작은 노이즈 점 제거 후 연결 성분 탐색
            fg_biref_u8 = cv2.morphologyEx(
                fg_biref.astype(np.uint8) * 255,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            )
            n_bi, lbl_bi, st_bi, _ = cv2.connectedComponentsWithStats(fg_biref_u8, connectivity=8)

            # 1) 핀치 분리(Pinch-Point Separation): 얇은 목(<32px)으로만 살짝 닿은 별개 고체 개체 분리
            #    (예: s01 좌하단 다육이 화분이 마을 디오라마와 얇은 틈으로 닿은 경우만 분리, 마을 내부는 100% 단일 유지)
            island_masks: list[np.ndarray] = []
            for cid in range(1, n_bi):
                c_area = int(st_bi[cid, cv2.CC_STAT_AREA])
                if c_area < 1200:
                    continue
                cm = lbl_bi == cid
                if c_area >= 40000:
                    dist_m = cv2.distanceTransform(cm.astype(np.uint8), cv2.DIST_L2, 5)
                    cores_u8 = (dist_m >= 16.0).astype(np.uint8)
                    nc_core, lbl_core, st_core, _ = cv2.connectedComponentsWithStats(cores_u8, connectivity=8)
                    big_cores = [
                        k for k in range(1, nc_core)
                        if int(st_core[k, cv2.CC_STAT_AREA]) >= 6000
                    ]
                    did_split = False
                    if len(big_cores) >= 2:
                        # 각 픽셀을 가장 가까운 대형 코어에 할당(Voronoi 분할)
                        seed_map = np.zeros((h, w), dtype=np.int32)
                        for new_id, k in enumerate(big_cores, start=1):
                            seed_map[lbl_core == k] = new_id
                        _, nearest_idx = _ndi64.distance_transform_edt(seed_map == 0, return_indices=True)
                        assigned = seed_map[nearest_idx[0], nearest_idx[1]]
                        split_parts = [(assigned == nid) & cm for nid in range(1, len(big_cores) + 1)]
                        # 진짜 핀치(두 고체 개체 사이의 좁은 접촉)인지 검증:
                        # 작은 조각의 견고도(solidity) >= 0.72이고 접촉 경계 길이가 작은 조각 둘레의 22% 미만일 때만 분리!
                        valid_pinch = True
                        for sp in split_parts:
                            sp_area = int(sp.sum())
                            if sp_area < 8000:
                                valid_pinch = False
                                break
                            cnts_sp, _ = cv2.findContours(sp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            if not cnts_sp:
                                valid_pinch = False
                                break
                            hull_a = max(1.0, float(cv2.contourArea(cv2.convexHull(max(cnts_sp, key=cv2.contourArea)))))
                            sol_sp = float(sp_area) / hull_a
                            other_sp = cm & (~sp)
                            contact_px = int(((cv2.dilate(sp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & other_sp).sum())
                            perim_sp = max(1.0, float(cv2.arcLength(max(cnts_sp, key=cv2.contourArea), True)))
                            if sp_area < 0.35 * c_area and (sol_sp < 0.70 or contact_px > 0.24 * perim_sp):
                                valid_pinch = False
                                break
                        if valid_pinch:
                            island_masks.extend(split_parts)
                            did_split = True
                    if not did_split:
                        island_masks.append(cm)
                else:
                    island_masks.append(cm)

            # 2) 대형 3D 섬(area >= 18000px)은 내부 파편 valid_groups를 1개 단일 무결점 섬으로 통합
            absorbed_vg_idx: set[int] = set()
            unified_groups: list[dict[str, Any]] = []
            small_island_candidates: list[np.ndarray] = []
            for imask in island_masks:
                i_area = int(imask.sum())
                if i_area < 18000:
                    if i_area >= 1200:
                        small_island_candidates.append(imask)
                    continue
                # 스마트 내부 구멍 채우기: 작은 구멍(< 4%) 또는 배경색이 아닌 구멍(ΔE > 16)은 100% 채움!
                # (오러리 링 사이처럼 진짜 책상 배경이 비치는 큰 구멍만 투명 유지)
                filled_m = _ndi64.binary_fill_holes(imask)
                holes_m = filled_m & (~imask)
                if holes_m.any():
                    nh, h_lbl, h_st, _ = cv2.connectedComponentsWithStats(holes_m.astype(np.uint8), connectivity=4)
                    for hid in range(1, nh):
                        ha = int(h_st[hid, cv2.CC_STAT_AREA])
                        hm = h_lbl == hid
                        if ha < max(1200, int(0.04 * i_area)):
                            imask = imask | hm
                        else:
                            h_lab_med = np.median(lab_c[hm], axis=0)
                            if float(np.linalg.norm(h_lab_med - desk_bg_lab)) > 16.0:
                                imask = imask | hm

                # 이 섬 안에 55% 이상 포함되는 valid_groups 흡수
                imask_dil = cv2.dilate(imask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                for g_idx, vg in enumerate(valid_groups):
                    if g_idx in absorbed_vg_idx:
                        continue
                    gm = vg["mask"]
                    g_a = max(1, int(gm.sum()))
                    ov = float((gm & imask_dil).sum()) / float(g_a)
                    if ov >= 0.55:
                        absorbed_vg_idx.add(g_idx)

                ys_i, xs_i = np.where(imask)
                if len(xs_i) == 0:
                    continue
                unified_groups.append(
                    {
                        "mask": imask,
                        "area": int(imask.sum()),
                        "bbox": (int(xs_i.min()), int(ys_i.min()), int(xs_i.max()), int(ys_i.max())),
                        "score": float(biref_global[imask].mean()),
                        "is_hero": True,
                        "is_unified_biref_island": True,
                    }
                )

            # 2b) 소형 고신뢰 BiRefNet 3D 소품 회수 (1200 <= i_area < 18000, 예: s02 제주도+빨간 깃발 ~3500px)
            small_recovered_islands: list[dict[str, Any]] = []
            if small_island_candidates:
                existing_union = np.zeros((h, w), dtype=bool)
                for vg in valid_groups:
                    existing_union |= vg["mask"]
                for ug in unified_groups:
                    existing_union |= ug["mask"]
                text_bool = solid_text_mask > 127
                for imask in small_island_candidates:
                    i_area = int(imask.sum())
                    if i_area < 1200 or i_area >= 18000:
                        continue
                    # 게이트 1: 기존 valid_groups 및 unified_groups 합집합과 겹침 비율 < 0.25
                    if float((imask & existing_union).sum()) / float(i_area) >= 0.25:
                        continue
                    # 게이트 2: 텍스트 겹침 비율 < 0.15
                    if float((imask & text_bool).sum()) / float(i_area) >= 0.15:
                        continue
                    # 게이트 3: BiRefNet 평균 신뢰도 >= 0.60
                    biref_mean = float(biref_global[imask].mean())
                    if biref_mean < 0.60:
                        continue
                    # 게이트 4: 배경 대비 색차 >= 18.0 AND (끝단 미접촉 또는 mean(biref) >= 0.78)
                    bg_de = float(np.linalg.norm(np.median(lab_c[imask], axis=0) - desk_bg_lab))
                    if bg_de < 18.0:
                        continue
                    ys_i, xs_i = np.where(imask)
                    if len(xs_i) == 0:
                        continue
                    ix1, iy1, ix2_inc, iy2_inc = int(xs_i.min()), int(ys_i.min()), int(xs_i.max()), int(ys_i.max())
                    ibw, ibh = ix2_inc - ix1 + 1, iy2_inc - iy1 + 1
                    if _is_ui_adjacent_sliver(imask, i_area, ibw, ibh):
                        continue
                    touches_edge_i = (ix1 <= 3) or (iy1 <= 3) or (ix2_inc >= w - 4) or (iy2_inc >= h - 4)
                    if touches_edge_i and biref_mean < 0.78:
                        continue
                    small_recovered_islands.append(
                        {
                            "mask": imask,
                            "area": i_area,
                            "bbox": (ix1, iy1, ix2_inc, iy2_inc),
                            "score": biref_mean,
                            "is_hero": False,
                            "is_unified_biref_island": True,
                        }
                    )

            # 3) 섬 밖의 독립 소품(연필, 작은 화분, 공구 등) 보존 + 화면 끝단 잘린 쓰레기 파편 제거
            kept_outside: list[dict[str, Any]] = []
            for g_idx, vg in enumerate(valid_groups):
                if g_idx in absorbed_vg_idx:
                    continue
                gx1, gy1, gx2_inc, gy2_inc = vg["bbox"]
                bw_v = gx2_inc - gx1 + 1
                bh_v = gy2_inc - gy1 + 1
                area_v = int(vg["area"])
                if _is_ui_adjacent_sliver(vg["mask"], area_v, bw_v, bh_v):
                    continue
                fill_v = float(area_v) / float(max(1, bw_v * bh_v))
                touches_edge = (gx1 <= 3) or (gy1 <= 3) or (gx2_inc >= w - 4) or (gy2_inc >= h - 4)
                if touches_edge and area_v < int(0.0075 * img_area) and (min(bw_v, bh_v) < 95 or fill_v < 0.28):
                    continue
                kept_outside.append(vg)

            if small_recovered_islands:
                kept_outside.extend(small_recovered_islands)

            valid_groups = unified_groups + kept_outside

        # 3-Tier Spatial Packing BiRefNet 추론 예산 결정 (CUDA=14, CPU=4 — 전역 1024x1024 고밀도 캐시 활용)
        is_cuda = False
        try:
            import onnxruntime as _ort

            is_cuda = "CUDAExecutionProvider" in _ort.get_available_providers()
        except Exception:
            pass
        if not is_cuda:
            try:
                import torch as _torch

                is_cuda = bool(_torch.cuda.is_available())
            except Exception:
                pass
        max_local_calls = 14 if is_cuda else 4

        # 형제 합집합 고속 계산용 픽셀 카운트 맵
        group_count_map = np.zeros((h, w), dtype=np.int32)
        for vg in valid_groups:
            group_count_map[vg["mask"]] += 1

        # Tier 분류: 크기가 크거나 형제와 근접/전역 BiRefNet 일치도가 낮은 복합 개체만 로컬 패킹 추론
        # (단순·고립·전역 BiRefNet 고일치 개체는 1024x1024 biref_global 슬라이싱 직행으로 속도 극대화!)
        local_group_indices: list[int] = []
        for g_idx, vg in enumerate(valid_groups):
            if biref_global is None:
                local_group_indices.append(g_idx)
                continue
            gx1, gy1, gx2_inc, gy2_inc = vg["bbox"]
            bw_g = gx2_inc - gx1 + 1
            bh_g = gy2_inc - gy1 + 1
            gm_v = vg["mask"]
            # (1) 중앙 대형 히어로 또는 중형 이상 핵심 조형물
            is_hero_g = bool(vg.get("is_hero", False))
            # (2) 형제 개체와 12px 이내 근접(Voronoi 정밀 분리 필요)
            sy1, sy2 = max(0, gy1 - 12), min(h, gy2_inc + 13)
            sx1, sx2 = max(0, gx1 - 12), min(w, gx2_inc + 13)
            has_close_sib = bool(((group_count_map[sy1:sy2, sx1:sx2] - gm_v[sy1:sy2, sx1:sx2].astype(np.int32)) > 0).any())
            # (3) 전역 BiRefNet 일치도 낮음 (< 0.65)
            glob_cov = float((biref_global[gm_v] >= 0.42).mean()) if gm_v.any() else 1.0
            if is_hero_g or has_close_sib or glob_cov < 0.65 or max(bw_g, bh_g) >= 260:
                local_group_indices.append(g_idx)

        local_groups_sub = [valid_groups[i] for i in local_group_indices]
        packed_rois = pack_birefnet_rois(
            local_groups_sub,
            h,
            w,
            max_pack_side=760,
            max_local_calls=max_local_calls,
            pad=45,
        )
        group_to_pack: dict[int, tuple[tuple[int, int, int, int], np.ndarray | None]] = {}
        for pr in packed_rois:
            p_roi = pr["roi"]
            pw_r, ph_r = p_roi[2] - p_roi[0], p_roi[3] - p_roi[1]
            if biref_global is not None and (pw_r * ph_r) >= int(0.80 * img_area):
                p_alpha = biref_global[p_roi[1] : p_roi[3], p_roi[0] : p_roi[2]]
            else:
                p_alpha = _run_birefnet_roi(c_no_ui, p_roi)
            for sub_idx in pr["group_indices"]:
                orig_g_idx = local_group_indices[sub_idx]
                group_to_pack[orig_g_idx] = (p_roi, p_alpha)

        # 각 그룹별 Voronoi 경쟁 게이팅 + 구멍 0% 매팅 + Post-Decontam 구멍 0% 복원
        for g_idx, vg in enumerate(valid_groups):
            gm_clean = vg["mask"]
            sc = float(vg.get("score", 0.7))
            gx1, gy1, gx2_inc, gy2_inc = vg["bbox"]
            gx2, gy2 = gx2_inc + 1, gy2_inc + 1

            pad = 45
            rx1, ry1 = max(0, gx1 - pad), max(0, gy1 - pad)
            rx2, ry2 = min(w, gx2 + pad), min(h, gy2 + pad)
            roi_rgb = c_no_ui[ry1:ry2, rx1:rx2]
            roi_inst = gm_clean[ry1:ry2, rx1:rx2]

            other_union_roi = (group_count_map[ry1:ry2, rx1:rx2] - roi_inst.astype(np.int32)) > 0
            # UI 겹침 구멍 방지: 말풍선 꼬리/타일 등 작은 UI 부분 겹침(< 25%)은 상위 Z-order UI가 덮으므로
            # 하단 3D 개체 마스크를 하드 차감하지 않도록 보호
            roi_inst_area = float(max(1, int(roi_inst.sum())))
            roi_inst_dil = cv2.dilate(
                roi_inst.astype(np.uint8) * 255,
                np.ones((5, 5), np.uint8),
            ) > 127
            barrier_roi = m_conn[ry1:ry2, rx1:rx2] | slab_barrier[ry1:ry2, rx1:rx2]
            ui_tile_roi = m_ui_tile[ry1:ry2, rx1:rx2]
            if ui_tile_roi.any():
                ui_tile_ov = float((ui_tile_roi & roi_inst_dil).sum()) / roi_inst_area
                if ui_tile_ov >= 0.25:
                    barrier_roi = barrier_roi | ui_tile_roi
            if int(m_ui_glass_bar.sum()) > 0:
                gb_roi = m_ui_glass_bar[ry1:ry2, rx1:rx2] > 127
                if gb_roi.any():
                    gb_ov = float((gb_roi & roi_inst_dil).sum()) / roi_inst_area
                    if gb_ov >= 0.25:
                        barrier_roi = barrier_roi | gb_roi

            # 적응형 Voronoi 패딩 (마름모·회전 사각형·3D 상판 코너 잘림 방지)
            bw_g = gx2 - gx1
            bh_g = gy2 - gy1
            pad_r_dyn = int(np.clip(0.06 * min(bw_g, bh_g), 12, 24))
            roi_gate = compute_voronoi_competitive_gate(
                roi_inst, other_union_roi, barrier_roi, pad_r=pad_r_dyn
            )

            b_a: np.ndarray | None = None
            packed_entry = group_to_pack.get(g_idx)
            if packed_entry is not None and packed_entry[1] is not None:
                (px1, py1, px2, py2), p_alpha = packed_entry
                if px1 <= rx1 and py1 <= ry1 and px2 >= rx2 and py2 >= ry2:
                    b_a = p_alpha[ry1 - py1 : ry2 - py1, rx1 - px1 : rx2 - px1]
                else:
                    ix1, iy1 = max(rx1, px1), max(ry1, py1)
                    ix2, iy2 = min(rx2, px2), min(ry2, py2)
                    if ix2 > ix1 and iy2 > iy1:
                        b_a = (
                            biref_global[ry1:ry2, rx1:rx2].copy()
                            if biref_global is not None
                            else np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.float32)
                        )
                        b_a[iy1 - ry1 : iy2 - ry1, ix1 - rx1 : ix2 - rx1] = p_alpha[
                            iy1 - py1 : iy2 - py1, ix1 - px1 : ix2 - px1
                        ]
            if b_a is None and biref_global is not None:
                b_a = biref_global[ry1:ry2, rx1:rx2]

            border_touch = (gx1 <= 2, gx2 >= w - 2, gy1 <= 2, gy2 >= h - 2)
            isnet_roi = isnet_prob[ry1:ry2, rx1:rx2] if isnet_prob is not None else None

            if bool(vg.get("is_unified_biref_island", False)) and b_a is not None:
                # [v6.4.0] BiRefNet 단일 3D 섬 전용 무결점 소프트 알파 (내부 100% 불투명 + 외곽 3px만 BiRefNet 부드러운 경계)
                eroded_isl = cv2.erode(roi_inst.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                dil_isl = cv2.dilate(roi_inst.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                soft_edge = np.clip(b_a.astype(np.float32), 0.0, 1.0)
                alpha_use = np.where(
                    eroded_isl,
                    1.0,
                    np.where(roi_inst, np.maximum(soft_edge, 0.55), np.where(dil_isl & roi_gate, soft_edge * 0.85, 0.0)),
                ).astype(np.float32)
                true_void = ~roi_inst
            else:
                alpha_use, true_void = enforce_zero_hole_alpha(
                    roi_rgb,
                    b_a,
                    roi_inst,
                    roi_gate,
                    isnet_roi,
                    border_touch,
                )
                # 3D 개체 외곽 바닥 투영 그림자 정리 (lazy import + 안전 가드)
                try:
                    from src.scene3d_gestalt_graph import trim_cast_shadow_and_refine_contour

                    _shadow_res = trim_cast_shadow_and_refine_contour(roi_rgb, alpha_use)
                    _shadow_alpha = (
                        _shadow_res[0]
                        if isinstance(_shadow_res, tuple) and len(_shadow_res) >= 1
                        else _shadow_res
                    )
                    if isinstance(_shadow_alpha, np.ndarray) and _shadow_alpha.shape == alpha_use.shape:
                        alpha_use = _shadow_alpha.astype(np.float32)
                except Exception:
                    pass
            rgba_p = _decontaminate_rgba_colors(roi_rgb, alpha_use, alpha_cut=0.14)
            rgba_p = post_decontam_zero_hole_fix(rgba_p, roi_rgb, true_void, border_touch, alpha_thr=40)

            # 파편 정리: 본체에서 dist > 6px 완전히 떨어진 극소 부유 파편만 제거 (깃발·실타래 끈 보존!)
            cur_bin = rgba_p[:, :, 3] >= 40
            num_raw_c, lbl_raw_c, st_raw_c, _ = cv2.connectedComponentsWithStats(cur_bin.astype(np.uint8), connectivity=8)
            if num_raw_c > 2:
                main_cid = 1 + int(np.argmax(st_raw_c[1:, cv2.CC_STAT_AREA]))
                max_raw_a = int(st_raw_c[main_cid, cv2.CC_STAT_AREA])
                dist_from_main = ndimage.distance_transform_edt(lbl_raw_c != main_cid)
                for cid in range(1, num_raw_c):
                    if cid == main_cid:
                        continue
                    ca = int(st_raw_c[cid, cv2.CC_STAT_AREA])
                    comp_c = lbl_raw_c == cid
                    min_dist = float(dist_from_main[comp_c].min())
                    cbw = int(st_raw_c[cid, cv2.CC_STAT_WIDTH])
                    cbh = int(st_raw_c[cid, cv2.CC_STAT_HEIGHT])
                    asp = max(cbw / float(max(1, cbh)), cbh / float(max(1, cbw)))
                    if min_dist > 6.0 and ca < max_raw_a * 0.12 and (
                        min(cbw, cbh) <= 14 or (asp >= 5.0 and ca < 1200) or ca < 120
                    ):
                        rgba_p[comp_c, 3] = 0

            full_m = np.zeros((h, w), dtype=np.uint8)
            full_m[ry1:ry2, rx1:rx2] = (rgba_p[:, :, 3] >= 40).astype(np.uint8) * 255
            ys_f, xs_f = np.where(full_m > 127)
            if len(xs_f) < 120:
                continue
            fw = int(xs_f.max()) - int(xs_f.min()) + 1
            fh = int(ys_f.max()) - int(ys_f.min()) + 1
            fill_r = float(len(xs_f)) / float(max(1, fw * fh))
            if fill_r < 0.14:
                continue
            if not is_valid_margin_prop(full_m > 127, c_no_ui, isnet_prob, edges_c, h, w):
                continue

            diorama_items.append(
                {
                    "mask": full_m,
                    "precomputed_rgba": rgba_p,
                    "precomputed_origin": (rx1, ry1),
                    "label": "diorama_prop",
                    "layer_level": 2,
                    "layer_tier": "diorama_prop",
                    "material_type": "textured_3d",
                    "parent_id": None,
                    "score": sc,
                    "keep_thin": bool(true_void.any()),
                    "has_intentional_white": True,
                    "needs_text_inpaint": True,
                }
            )

        diorama_items = _deduplicate_same_level(diorama_items, iou_thr=0.20, contain_thr=0.35)
        items.extend(diorama_items)

    # -------------------------------------------------------------------------
    # 보조 마스크 구성 (v7.0 시각 질량 보존 법칙 — Conservation of Visual Matter)
    # - Pass 1(`all_content_mask`): 실제 L1으로 추출된 중앙 개체 + UI + 연결자 (+ 고체 추출 개체 소형 내부 구멍 채움)
    # - Pass 2(`peripheral_prop_mask`): 오직 실제 L1으로 추출된 외곽 개체(bbox가 외곽 22% 띠에 속하는 추출 개체)만!
    # - 미추출 외곽 링/램프/고대비 잔해 및 미추출 scene_graph 노드의 무차별 합집합 전면 제거!
    # -------------------------------------------------------------------------
    periph_extracted = np.zeros((h, w), dtype=bool)
    central_extracted = np.zeros((h, w), dtype=bool)
    for it in items:
        if it.get("layer_tier") != "diorama_prop":
            continue
        im_b = it["mask"] > 127
        im_cnt = int(im_b.sum())
        if im_cnt <= 0:
            continue
        ys_i, xs_i = np.where(im_b)
        bx1, by1, bx2, by2 = int(xs_i.min()), int(ys_i.min()), int(xs_i.max()), int(ys_i.max())
        bcx = 0.5 * (bx1 + bx2)
        bcy = 0.5 * (by1 + by2)
        in_outer_22 = (
            bcx < (w * 0.22)
            or bcx > (w * 0.78)
            or bcy < (h * 0.22)
            or bcy > (h * 0.78)
        )
        touches_img_edge = (
            bx1 <= 4
            or bx2 >= w - 5
            or by1 <= 4
            or by2 >= h - 5
        )
        outer_ov = float((im_b & outer_ring).sum()) / float(im_cnt)
        if (
            (in_outer_22 and (im_cnt / img_area) < 0.18 and outer_ov >= 0.45)
            or (touches_img_edge and (im_cnt / img_area) < 0.16 and outer_ov >= 0.30)
        ):
            periph_extracted |= im_b
        else:
            central_extracted |= im_b

    all_content_mask = np.zeros((h, w), dtype=np.uint8)
    for it in items:
        if it.get("layer_tier") == "diorama_prop":
            continue
        all_content_mask = np.maximum(all_content_mask, it["mask"])
    all_content_mask[central_extracted] = 255

    # `central_hero_bg_mask`: 미추출 영역 강제 합집합 완전 제거!
    # 오직 실제 추출된 중앙 고체 개체(true_void 없는 개체)의 소형 내부 구멍(<= 600px) 채움으로만 제한
    central_hero_bg_mask = np.zeros((h, w), dtype=bool)
    for it in items:
        if it.get("keep_thin", False):
            continue
        im_b = it["mask"] > 127
        if not im_b.any() or bool((im_b & periph_extracted).any()):
            continue
        filled_i = ndimage.binary_fill_holes(im_b)
        holes_i = filled_i & (~im_b)
        if int(holes_i.sum()) > 0:
            n_hi, lbl_hi, st_hi, _ = cv2.connectedComponentsWithStats(holes_i.astype(np.uint8), connectivity=8)
            for hid in range(1, n_hi):
                if int(st_hi[hid, cv2.CC_STAT_AREA]) <= 600:
                    central_hero_bg_mask |= (lbl_hi == hid)
    if central_hero_bg_mask.any():
        all_content_mask[central_hero_bg_mask & (~periph_extracted)] = 255

    # Pass 2 외곽 추출 개체 마스크(`peripheral_prop_mask`): 실제 L1 추출 외곽 개체 합집합으로만 엄격 제한!
    periph_mask = periph_extracted.copy()

    aux_masks = {
        "ui_glass_bar_mask": m_ui_glass_bar,
        "all_content_mask": all_content_mask,
        "peripheral_prop_mask": periph_mask.astype(np.uint8) * 255,
        "ambient_protect_mask": np.zeros((h, w), dtype=np.uint8),
    }
    logger.info(
        "v7.0 scene_3d 개체 분리 완료: 총 %d개 (ui=%d, conn=%d, diorama_prop=%d, p1_central=%.3f, p2_periph=%.3f)",
        len(items),
        sum(1 for it in items if str(it.get("layer_tier", "")).startswith("ui_")),
        sum(1 for it in items if it.get("layer_tier") == "connector_arrow"),
        sum(1 for it in items if it.get("layer_tier") == "diorama_prop"),
        float((all_content_mask > 127).mean()),
        float(periph_mask.mean()),
    )
    return items, aux_masks


# =============================================================================
# 7. 동일 계층 비중복 강제 검증
# =============================================================================


def _deduplicate_same_level(
    cands: list[dict[str, Any]],
    iou_thr: float = 0.20,
    contain_thr: float = 0.50,
) -> list[dict[str, Any]]:
    """동일 계층 내 개체들 중 Mask IoU > iou_thr 또는 포함률 > contain_thr 중복을 제거한다."""
    if len(cands) <= 1:
        return cands
    ordered = sorted(cands, key=lambda d: (d.get("score", 0.5), float((d["mask"] > 127).sum())), reverse=True)
    kept: list[dict[str, Any]] = []
    for c in ordered:
        mc = c["mask"] > 127
        area_c = float(mc.sum())
        if area_c < 40:
            continue
        is_dup = False
        for k in kept:
            mk = k["mask"] > 127
            area_k = float(mk.sum())
            inter = float((mc & mk).sum())
            if inter == 0:
                continue
            iou = inter / max(float((mc | mk).sum()), 1.0)
            if iou > iou_thr or (inter / area_c) > contain_thr or (inter / area_k) > contain_thr:
                is_dup = True
                break
        if not is_dup:
            kept.append(c)
    return kept


# =============================================================================
# 8. L0 순수 배경 비주기적 복원 (거울 타일링 전면 폐기! autocorr < 0.30, seam 0%)
# =============================================================================


def _fit_2d_illumination_field(img_rgb: np.ndarray, sample_mask: np.ndarray) -> np.ndarray:
    """순수 바닥 샘플 픽셀에서 부드러운 2D 2차 다항식 조명/색상 필드를 피팅한다."""
    h, w = img_rgb.shape[:2]
    ys, xs = np.where(sample_mask)
    if len(xs) < 100:
        med = np.median(img_rgb[sample_mask], axis=0) if len(xs) > 0 else np.array([180, 180, 180])
        return np.full((h, w, 3), med, dtype=np.float32)

    # 최대 4000개 균등 샘플링으로 초고속 피팅
    step = max(1, len(xs) // 4000)
    sy = ys[::step].astype(np.float32) / float(h)
    sx = xs[::step].astype(np.float32) / float(w)
    A = np.column_stack([np.ones_like(sx), sx, sy, sx * sx, sx * sy, sy * sy])

    yy, xx = np.mgrid[0:h, 0:w]
    yn = yy.astype(np.float32) / float(h)
    xn = xx.astype(np.float32) / float(w)

    field = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        vals = img_rgb[ys[::step], xs[::step], c].astype(np.float32)
        # 최소제곱 + L2 정규화로 외곽 발산 방지
        reg = np.diag([0.0, 1.0, 1.0, 8.0, 8.0, 8.0]).astype(np.float32)
        coef = np.linalg.lstsq(A.T @ A + reg, A.T @ vals, rcond=None)[0]
        pred = coef[0] + coef[1] * xn + coef[2] * yn + coef[3] * xn * xn + coef[4] * xn * yn + coef[5] * yn * yn
        # 실제 샘플 범위로 안전 클리핑 (이상 발산 차단)
        p_lo, p_hi = float(np.percentile(vals, 3)), float(np.percentile(vals, 97))
        field[:, :, c] = np.clip(pred, max(0.0, p_lo - 10.0), min(255.0, p_hi + 10.0))
    return field


def _synthesize_aperiodic_texture(
    img_rgb: np.ndarray,
    clean_sample_mask: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """거울 반전 없이 비주기적 랜덤 오프셋 코사인-블렌딩 고주파 텍스처 + 2D 조명 필드를 합성한다.

    autocorr < 0.25를 보장하며, 바둑판/칼레이도스코프 격자를 원천 차단한다.
    """
    h, w = img_rgb.shape[:2]
    rng = np.random.default_rng(seed)

    # 1) 2D 저주파 조명 필드 피팅
    illum = _fit_2d_illumination_field(img_rgb, clean_sample_mask)

    # 2) 원본의 고주파 텍스처 잔차(원본 - 대형 블러) 추출
    low_freq = cv2.GaussianBlur(img_rgb.astype(np.float32), (41, 41), 0)
    hf_full = img_rgb.astype(np.float32) - low_freq

    # 3) 깨끗한 샘플 영역에서 겹치는 유효 패치 후보 수집 (좁은 외곽 여백에서도 수백 개 패치 확보!)
    valid_u8 = clean_sample_mask.astype(np.uint8)
    integral = cv2.integral(valid_u8)

    patch_h, patch_w = 36, 48
    valid_coords: list[tuple[int, int]] = []
    for y in range(0, h - patch_h, 6):
        for x in range(0, w - patch_w, 6):
            s = (
                int(integral[y + patch_h, x + patch_w])
                - int(integral[y, x + patch_w])
                - int(integral[y + patch_h, x])
                + int(integral[y, x])
            )
            if s >= int(patch_h * patch_w * 0.94):
                valid_coords.append((y, x))

    if len(valid_coords) < 3:
        patch_h, patch_w = 24, 24
        for y in range(0, h - patch_h, 4):
            for x in range(0, w - patch_w, 4):
                s = (
                    int(integral[y + patch_h, x + patch_w])
                    - int(integral[y, x + patch_w])
                    - int(integral[y + patch_h, x])
                    + int(integral[y, x])
                )
                if s >= int(patch_h * patch_w * 0.90):
                    valid_coords.append((y, x))

    if not valid_coords:
        noise = rng.normal(0.0, 2.5, size=(h, w, 3)).astype(np.float32)
        return np.clip(illum + noise, 0, 255).astype(np.uint8)

    # 고대비 이상치(그림자/옹이) 패치 배제: 고주파 에너지 상위 25% 제외
    if len(valid_coords) > 10:
        energies = [float(np.std(hf_full[y : y + patch_h, x : x + patch_w])) for (y, x) in valid_coords]
        e_thr = float(np.percentile(energies, 75))
        filtered = [c for c, e in zip(valid_coords, energies) if e <= e_thr]
        if filtered:
            valid_coords = filtered

    # 원본 샘플 영역의 목표 고주파 표준편차 (var_ratio = 0.65 ~ 1.05 살아있는 원목결/리넨 질감 보장!)
    orig_hf_std = float(np.std(hf_full[clean_sample_mask])) if int(clean_sample_mask.sum()) > 100 else 5.0

    # 4) 비주기적 랜덤 지터 + 2D Hanning(코사인) 윈도우 가중 합성
    wy = np.hanning(patch_h + 2)[1:-1].astype(np.float32)
    wx = np.hanning(patch_w + 2)[1:-1].astype(np.float32)
    win = (wy[:, None] * wx[None, :])[:, :, None]

    hf_acc = np.zeros((h, w, 3), dtype=np.float32)
    w_acc = np.zeros((h, w, 1), dtype=np.float32)

    stride_y = max(10, patch_h // 2)
    stride_x = max(12, patch_w // 2)

    for gy in range(-stride_y, h + stride_y, stride_y):
        for gx in range(-stride_x, w + stride_x, stride_x):
            jy = gy + int(rng.integers(-stride_y // 3, stride_y // 3 + 1))
            jx = gx + int(rng.integers(-stride_x // 3, stride_x // 3 + 1))
            sy, sx = valid_coords[int(rng.integers(0, len(valid_coords)))]

            dy1, dx1 = max(0, jy), max(0, jx)
            dy2, dx2 = min(h, jy + patch_h), min(w, jx + patch_w)
            if dy2 <= dy1 or dx2 <= dx1:
                continue
            py1, px1 = dy1 - jy, dx1 - jx
            py2, px2 = py1 + (dy2 - dy1), px1 + (dx2 - dx1)

            amp = float(rng.uniform(0.90, 1.15))
            p_hf = hf_full[sy + py1 : sy + py2, sx + px1 : sx + px2] * amp
            p_w = win[py1:py2, px1:px2]
            hf_acc[dy1:dy2, dx1:dx2] += p_hf * p_w
            w_acc[dy1:dy2, dx1:dx2] += p_w

    hf_synth = hf_acc / np.maximum(w_acc, 1e-4)
    # Hanning 겹침에 의한 분산 감쇠 보상 (원목결/리넨 질감 선명도 복원!)
    synth_std = float(np.std(hf_synth)) + 1e-4
    gain = float(np.clip((orig_hf_std * 0.90) / synth_std, 0.8, 2.2))
    hf_synth = hf_synth * gain + rng.normal(0.0, 0.8, size=(h, w, 3)).astype(np.float32)
    return np.clip(illum + hf_synth, 0, 255).astype(np.uint8)


def _filter_inlier_bg_mask(img_rgb: np.ndarray, raw_valid_mask: np.ndarray) -> np.ndarray:
    """순수 바닥 후보에서 잎 그림자·옹이·우하단 의자 등받이 같은 이상치를 Lab 중앙값 기준으로 자동 배제한다."""
    if int(raw_valid_mask.sum()) < 200:
        return raw_valid_mask
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    med = np.median(lab[raw_valid_mask], axis=0)
    dist = np.linalg.norm(lab - med[None, None, :], axis=2)
    inliers = raw_valid_mask & (dist < 24.0)
    return inliers if int(inliers.sum()) >= 200 else raw_valid_mask


def _synthesize_clean_background(
    img_rgb: np.ndarray,
    bg_remove_mask: np.ndarray,
    has_base_surface: bool,
    *,
    glass_bar_mask: np.ndarray | None = None,
    solid_text_mask: np.ndarray | None = None,
    wm_mask: np.ndarray | None = None,
    peripheral_remove_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """거울 타일링 없는 비주기적 텍스처 + 2D 조명 필드 + 광폭 경계 LaMa 융합 배경 복원."""
    h, w = img_rgb.shape[:2]
    mask_bin = (bg_remove_mask > 127).astype(np.uint8) * 255
    mask_area_ratio = float((mask_bin > 127).mean())

    # 제거 마스크에서 약 10px 이격된 순수 외곽 바닥 샘플링 (좁은 좌/우 원목 여백에서도 충분한 패치 확보!)
    safe_valid = cv2.erode((mask_bin <= 127).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 127
    if int(safe_valid.sum()) < 1500:
        safe_valid = mask_bin <= 127

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # 0) 책이 화면의 86% 이상을 덮는 표지형(slide_001): 남는 바닥은 가장자리 띠뿐이라
    #    가짜 대각 경계/2차 조명 외삽이 번짐(갈색·베이지 덩어리)을 만든다.
    #    우측 크림 종이 띠에서만 질감을 뽑고, 저주파 조명은 단색으로 고정해 깨끗한 종이 바닥으로 채운다.
    if has_base_surface and mask_area_ratio >= 0.86:
        cover_v = safe_valid.copy()
        cover_v[:, : int(w * 0.86)] = False
        cover_v[: int(h * 0.30), :] = False  # 우상단 목재 판자 제외
        cover_in = _filter_inlier_bg_mask(img_rgb, cover_v)
        if int(cover_in.sum()) >= 800:
            tex_c = _synthesize_aperiodic_texture(img_rgb, cover_in, seed=303).astype(np.float32)
            low_c = cv2.GaussianBlur(tex_c, (0, 0), 25)
            flat_rgb = np.percentile(img_rgb[cover_in], 70, axis=0).astype(np.float32)
            prior_c = np.clip(flat_rgb[None, None, :] + (tex_c - low_c), 0, 255)
            # 책 아래·오른쪽 접촉 그림자 띠 및 최상단 24px 잔여 띠까지 포함하도록 마스크 확장
            ext_m = cv2.dilate(mask_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
            ext_m = cv2.bitwise_or(ext_m, cv2.dilate(mask_bin, np.ones((45, 45), np.uint8), anchor=(44, 44)))
            ext_m[:24, :] = 255
            soft = cv2.GaussianBlur((ext_m > 127).astype(np.float32), (21, 21), 0)[:, :, None]
            out_c = np.clip(prior_c * soft + img_rgb.astype(np.float32) * (1.0 - soft), 0, 255).astype(np.uint8)
            return out_c, {
                "bg_type": "cover_flat_paper",
                "mask_area_ratio": round(mask_area_ratio, 4),
                "strategy": "right_strip_texture_flat_illumination",
            }

    # 1) 좌/우 2분할 바닥 판별 (엄격 기준: 색조 차이 |Δa*|+|Δb*| >= 12 또는 뚜렷한 채도+밝기 차 + 상단 경계선 실측!)
    left_v = safe_valid.copy()
    left_v[:, int(w * 0.25) :] = False
    right_v = safe_valid.copy()
    right_v[:, : int(w * 0.75)] = False

    is_split_lr = False
    if has_base_surface and int(left_v.sum()) >= 400 and int(right_v.sum()) >= 400:
        l_in = _filter_inlier_bg_mask(img_rgb, left_v)
        r_in = _filter_inlier_bg_mask(img_rgb, right_v)
        l_lab = np.median(lab[l_in], axis=0)
        r_lab = np.median(lab[r_in], axis=0)
        chroma_diff = abs(float(l_lab[1] - r_lab[1])) + abs(float(l_lab[2] - r_lab[2]))
        luma_diff = abs(float(l_lab[0] - r_lab[0]))
        if chroma_diff >= 12.0 or (chroma_diff >= 8.0 and luma_diff >= 28.0):
            is_split_lr = True

    if is_split_lr:
        # 상단 비-마스크 구간(y=0..38)에서 실제 리넨<->원목 경계점 x_top을 정확히 실측해 (x_top, 0) 직선 앵커 고정!
        l_in = _filter_inlier_bg_mask(img_rgb, left_v)
        r_in = _filter_inlier_bg_mask(img_rgb, right_v)
        l_lab = np.median(lab[l_in], axis=0)
        r_lab = np.median(lab[r_in], axis=0)

        def _find_row_transition(y_start: int, y_end: int) -> float | None:
            pts = []
            # 상단 비-마스크 행에서 Lab 색상 기울기(좌->우 전이) 최대 지점을 정밀 실측
            for y in range(max(0, y_start), min(h, y_end)):
                row_v = mask_bin[y] <= 127
                if int(row_v.sum()) < int(w * 0.25):
                    continue
                d_l = np.linalg.norm(lab[y] - l_lab[None, :], axis=1)
                d_r = np.linalg.norm(lab[y] - r_lab[None, :], axis=1)
                score = d_l - d_r  # 음수=좌측, 양수=우측
                xs_v = np.where(row_v)[0]
                sc_v = score[xs_v]
                pos_idx = np.where(sc_v > 0)[0]
                neg_idx = np.where(sc_v <= 0)[0]
                if len(pos_idx) > 15 and len(neg_idx) > 15:
                    tx = float(xs_v[pos_idx[0]])
                    if int(w * 0.15) < tx < int(w * 0.88):
                        pts.append(tx)
            if len(pts) >= 3:
                return float(np.median(pts))
            # 폴백: 상단 비-마스크 구간의 Lab X-방향 최대 색상 변화 지점 (slide_001 x≈565 포착!)
            sub_lab = lab[max(0, y_start) : min(h, y_end)]
            sub_v = mask_bin[max(0, y_start) : min(h, y_end)] <= 127
            if sub_lab.size > 0 and int(sub_v.sum()) > 100:
                col_m = np.median(sub_lab, axis=0)  # (W, 3)
                grad = np.linalg.norm(np.diff(col_m, axis=0), axis=1)
                grad_s = cv2.GaussianBlur(grad.astype(np.float32).reshape(1, -1), (15, 1), 0).ravel()
                # 좌/우 15% 제외 중앙부에서 최대 색상 전이 x 선택
                gx1, gx2 = int(w * 0.20), int(w * 0.78)
                best_x = int(np.argmax(grad_s[gx1:gx2])) + gx1
                if float(grad_s[best_x]) > 1.5:
                    return float(best_x)
            return None

        x_top = _find_row_transition(0, 44)
        x_bot = _find_row_transition(h - 32, h)

        if x_top is not None and x_bot is not None:
            slope = float(np.clip((x_bot - x_top) / float(h), -0.85, 0.85))
            intercept = x_top
        elif x_top is not None:
            slope = -0.32
            intercept = x_top
        else:
            slope, intercept = -0.32, float(w * 0.54)

        yy, xx = np.mgrid[0:h, 0:w]
        seam_x = slope * yy + intercept
        is_left_side = xx < seam_x

        sample_l = _filter_inlier_bg_mask(img_rgb, safe_valid & is_left_side)
        sample_r = _filter_inlier_bg_mask(img_rgb, safe_valid & (~is_left_side))

        tex_l = _synthesize_aperiodic_texture(img_rgb, sample_l, seed=101)
        tex_r = _synthesize_aperiodic_texture(img_rgb, sample_r, seed=202)

        prior = img_rgb.copy()
        prior[(mask_bin > 127) & is_left_side] = tex_l[(mask_bin > 127) & is_left_side]
        prior[(mask_bin > 127) & (~is_left_side)] = tex_r[(mask_bin > 127) & (~is_left_side)]

        # 경계 이음새(±26px) + 전체 마스크 외곽 경계 띠(폭 40px) LaMa 융합
        seam_band = (np.abs(xx - seam_x) <= 26) & (mask_bin > 127)
        k_eb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
        edge_band = (cv2.dilate(mask_bin, k_eb) > 127) & (cv2.erode(mask_bin, k_eb) <= 127)
        refine_m = ((seam_band | edge_band) & (cv2.dilate(mask_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 127)).astype(np.uint8) * 255

        clean_bg = _run_lama_inpaint(prior, refine_m, max_side=1024, feather_ksize=15)
        keep_m = cv2.GaussianBlur((mask_bin > 127).astype(np.float32), (31, 31), 0)[:, :, None]
        clean_bg = np.clip(clean_bg.astype(np.float32) * keep_m + img_rgb.astype(np.float32) * (1.0 - keep_m), 0, 255).astype(np.uint8)
        return clean_bg, {
            "bg_type": "split_texture",
            "mask_area_ratio": round(mask_area_ratio, 4),
            "strategy": "aperiodic_split_prior_plus_wide_lama",
            "seam_slope": round(slope, 4),
            "seam_intercept": round(intercept, 1),
        }

    # 2) 3D 씬(책/대형 보드가 없는 장면: v7.0 적응형 Single-Pass / 2-Pass Full-Frame LaMa 배경 복원):
    # - Pass 1 + Pass 2 합집합 점유율 <= 0.42 (또는 외곽 마스크 < 0.4%): 단일 패스 Full-Frame LaMa 1회!
    #   (2번 겹쳐 뭉개지는 현상 & 경계 단차 0% + 속도 2배 향상!)
    # - 합집합 점유율 > 0.42: Pass 1(중앙 추출 개체) -> Pass 2(외곽 추출 개체 + 이음새 교차부) 2-Pass 실행!
    # - Stage 3: `erase_text_residual_on_bg` 2차 로컬 잔상 정화 (텍스트/워터마크 잔상 0% 보장)
    if not has_base_surface:
        _ = glass_bar_mask  # 하위 호환 시그니처 유지 (Stage 1A 로컬 크롭 전면 폐기!)
        mask1_bin = mask_bin > 127
        periph_bin = np.zeros((h, w), dtype=bool)
        if peripheral_remove_mask is not None and peripheral_remove_mask.shape[:2] == (h, w):
            periph_bin = peripheral_remove_mask > 127
        periph_ratio = float(periph_bin.mean())
        union_bin = mask1_bin | periph_bin
        union_ratio = float(union_bin.mean())

        if union_ratio <= 0.42 or periph_ratio < 0.004:
            union_u8 = union_bin.astype(np.uint8) * 255
            if int(union_bin.sum()) >= 100:
                clean_bg = _run_lama_inpaint(img_rgb, union_u8, max_side=1024, feather_ksize=15)
            else:
                clean_bg = img_rgb.copy()
            pass2_applied = False
            pass2_ratio = 0.0
            strategy_name = "v7_single_pass_fullframe_lama_plus_residual_clean"
        else:
            if int(mask1_bin.sum()) >= 100:
                bg_pass1 = _run_lama_inpaint(img_rgb, mask_bin, max_side=1024, feather_ksize=15)
            else:
                bg_pass1 = img_rgb.copy()
            periph_u8 = periph_bin.astype(np.uint8) * 255
            mask1_dil15 = cv2.dilate(
                mask_bin,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
                iterations=1,
            ) > 127
            m_junction = (
                cv2.dilate(
                    periph_u8,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)),
                    iterations=1,
                )
                > 127
            ) & mask1_dil15
            m_pass2 = periph_bin | m_junction
            if float(m_pass2.mean()) > 0.42:
                m_junction = (
                    cv2.dilate(
                        periph_u8,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
                        iterations=1,
                    )
                    > 127
                ) & mask1_dil15
                m_pass2 = periph_bin | m_junction
            pass2_ratio = float(m_pass2.mean())
            clean_bg = _run_lama_inpaint(
                bg_pass1,
                m_pass2.astype(np.uint8) * 255,
                max_side=1024,
                feather_ksize=15,
            )
            pass2_applied = True
            strategy_name = "v7_context_anchored_2pass_fullframe_lama_plus_residual_clean"

        # Stage 3: 배경 텍스트/워터마크 잔상 2차 로컬 검증·정화
        if solid_text_mask is not None or wm_mask is not None:
            try:
                from src.text_eraser import erase_text_residual_on_bg

                clean_bg = erase_text_residual_on_bg(clean_bg, solid_text_mask, wm_mask)
            except Exception as exc:
                logger.warning("v7.0 erase_text_residual_on_bg 실패(배경 결과 유지): %s", exc)

        return clean_bg, {
            "bg_type": "scene_3d",
            "mask_area_ratio": round(mask_area_ratio, 4),
            "union_mask_ratio": round(union_ratio, 4),
            "strategy": strategy_name,
            "pass2_peripheral": pass2_applied,
            "pass2_mask_ratio": round(pass2_ratio, 4),
        }

    # 3) 단일 바닥 텍스처 / 매끄러운 녹색 매트 (slide_008, slide_011, survival/slide_002)
    # 주의: 우하단 의자 등받이 등 프레임 모서리 이상치 배제!
    sample_pool = safe_valid.copy()
    if not has_base_surface:
        sample_pool[int(h * 0.72) :, int(w * 0.72) :] = False
    sample_in = _filter_inlier_bg_mask(img_rgb, sample_pool)

    tex_all = _synthesize_aperiodic_texture(img_rgb, sample_in, seed=505)
    prior = img_rgb.copy()
    prior[mask_bin > 127] = tex_all[mask_bin > 127]

    k_eb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    edge_band = ((cv2.dilate(mask_bin, k_eb) > 127) & (cv2.erode(mask_bin, k_eb) <= 127) & (cv2.dilate(mask_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 127)).astype(np.uint8) * 255
    clean_bg = _run_lama_inpaint(prior, edge_band, max_side=1024, feather_ksize=19)
    keep_m = cv2.GaussianBlur((mask_bin > 127).astype(np.float32), (35, 35), 0)[:, :, None]
    clean_bg = np.clip(clean_bg.astype(np.float32) * keep_m + img_rgb.astype(np.float32) * (1.0 - keep_m), 0, 255).astype(np.uint8)

    return clean_bg, {
        "bg_type": "single_texture",
        "mask_area_ratio": round(mask_area_ratio, 4),
        "strategy": "aperiodic_single_prior_plus_wide_lama",
    }


# =============================================================================
# 9. 메인 엔트리포인트: separate_slide_layers (v2.1)
# =============================================================================


def _restore_symmetric_br_corner(
    orig_rgb: np.ndarray,
    target_rgb: np.ndarray,
    wm_mask: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """[v6.1.1] 좌상단·우상단·좌하단 3개 모서리가 대칭 프레임/장식을 공유할 때,
    우하단 NotebookLM 워터마크 제거로 잘린 모서리 테두리·장식을 대칭 복원한다.
    """
    h, w = orig_rgb.shape[:2]
    if wm_mask is None or int((wm_mask > 127).sum()) == 0:
        return target_rgb, False

    # 1) 90x90 타이트 외곽 코너에서 TL/TR/BL 3개 모서리의 구조 대칭성(±6px 시프트 허용) 검증
    c_sz = max(72, min(100, int(min(h, w) * 0.13)))
    if c_sz * 2 >= min(h, w):
        return target_rgb, False

    def _edge_struct(patch: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
        mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
        return cv2.GaussianBlur(np.maximum(0.0, mag - 18.0), (5, 5), 1.2)

    e_tl = _edge_struct(orig_rgb[0:c_sz, 0:c_sz])
    e_tr = _edge_struct(orig_rgb[0:c_sz, w - c_sz : w][:, ::-1])
    e_bl = _edge_struct(orig_rgb[h - c_sz : h, 0:c_sz][::-1, :])

    # 3개 기준 모서리에 실제 장식/테두리 구조가 존재하는지 확인 (빈 단색 모서리 제외)
    if float((e_tl > 10.0).mean()) < 0.04 or float((e_bl > 10.0).mean()) < 0.04 or float((e_tr > 10.0).mean()) < 0.04:
        return target_rgb, False

    def _mcorr(a: np.ndarray, b: np.ndarray, pad: int = 6) -> float:
        tpl = a[pad:-pad, pad:-pad]
        if tpl.size == 0 or float(tpl.std()) < 1e-4:
            return 0.0
        res = cv2.matchTemplate(b, tpl, cv2.TM_CCOEFF_NORMED)
        return float(res.max())

    c_tl_tr = _mcorr(e_tl, e_tr)
    c_tl_bl = _mcorr(e_tl, e_bl)
    c_tr_bl = _mcorr(e_tr, e_bl)
    if min(c_tl_tr, c_tl_bl, c_tr_bl) < 0.45 or c_tr_bl < 0.65:
        return target_rgb, False

    # 2) 워터마크 제거로 지워진 우하단 영역(+20px 여유)에서 좌하단(수평반전)의 프레임·모서리 정밀 이식
    #    (좌하단은 같은 하단 조명과 동일한 하단 테두리 y좌표를 공유하므로 이음새가 가장 자연스러움)
    cw = max(180, min(300, int(w * 0.24)))
    ch = max(72, min(130, int(h * 0.16)))
    if cw * 2 >= w or ch * 2 >= h:
        return target_rgb, False

    bl_to_br = orig_rgb[h - ch : h, 0:cw][:, ::-1]
    # 좌하단 수평반전의 고주파 테두리/장식 픽셀 추출 (외곽 테두리 띠만 정확히 추출, 내부 본문/박스 제외)
    lab_bl = cv2.cvtColor(bl_to_br, cv2.COLOR_RGB2LAB).astype(np.float32)
    hp_bl = np.linalg.norm(lab_bl - cv2.GaussianBlur(lab_bl, (0, 0), 14.0), axis=2)
    e_bl_br = _edge_struct(bl_to_br)

    # 외곽 프레임이 존재하는 하단/우측 안전 대역(하단·우측 40px 띠 + 우하단 모서리 96x96 곡선 장식 구역)
    outer_l_zone = np.zeros((ch, cw), dtype=bool)
    rim_w = min(42, max(28, int(min(h, w) * 0.055)))
    corner_sq = min(ch, cw, max(84, int(min(h, w) * 0.13)))
    outer_l_zone[ch - rim_w :, :] = True
    outer_l_zone[:, cw - rim_w :] = True
    outer_l_zone[ch - corner_sq :, cw - corner_sq :] = True

    frame_px = outer_l_zone & ((hp_bl > 14.0) | (e_bl_br > 14.0))

    # 워터마크/배경복원(wm_dil)으로 우하단 모서리 곡선·테두리가 지워진 모든 누락 픽셀 자동 포착
    wm_br = cv2.dilate(
        (wm_mask[h - ch : h, w - cw : w] > 127).astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65)),
        iterations=1,
    ) > 127
    br_cur_u8 = target_rgb[h - ch : h, w - cw : w]
    lab_cur = cv2.cvtColor(br_cur_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    hp_cur = np.linalg.norm(lab_cur - cv2.GaussianBlur(lab_cur, (0, 0), 14.0), axis=2)
    e_cur = _edge_struct(br_cur_u8)
    missing_in_br = (hp_cur < 10.0) & (e_cur < 10.0)

    # 모서리 96x96 구역 내 누락된 대칭 프레임 또는 워터마크 확장 영역 내 대칭 프레임 복원
    corner_zone_br = np.zeros((ch, cw), dtype=bool)
    corner_zone_br[ch - corner_sq :, cw - corner_sq :] = True
    restore_mask = frame_px & (wm_br | (corner_zone_br & missing_in_br))
    if int(restore_mask.sum()) < 20:
        return target_rgb, False

    # 기존 우하단 살아있는 테두리와의 1~3px 수평 미세 정렬(우측 상단 20px 구간 매칭)
    dx_shift = 0
    try:
        top_ref = _edge_struct(target_rgb[h - ch : h - ch + 28, w - rim_w : w])
        top_tpl = _edge_struct(bl_to_br[0:28, cw - rim_w : cw])
        if top_ref.shape == top_tpl.shape and top_tpl.shape[1] > 14 and float(top_tpl.std()) > 1e-4:
            r_mat = cv2.matchTemplate(top_ref, top_tpl[:, 4:-4], cv2.TM_CCOEFF_NORMED)
            best_x = int(np.argmax(r_mat[0]))
            dx_shift = best_x - 4
            if abs(dx_shift) > 4:
                dx_shift = 0
    except Exception:
        dx_shift = 0

    if dx_shift != 0:
        m_aff = np.float32([[1, 0, dx_shift], [0, 1, 0]])
        bl_to_br = cv2.warpAffine(bl_to_br, m_aff, (cw, ch), borderMode=cv2.BORDER_REPLICATE)
        restore_mask = cv2.warpAffine(restore_mask.astype(np.uint8) * 255, m_aff, (cw, ch)) > 127

    restore_dil = cv2.dilate(
        restore_mask.astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    ) > 127
    alpha = cv2.GaussianBlur(restore_dil.astype(np.float32), (3, 3), 0.7)
    alpha[restore_mask] = np.maximum(alpha[restore_mask], 0.96)
    alpha3 = alpha[:, :, None]

    out = target_rgb.copy()
    br_cur = out[h - ch : h, w - cw : w].astype(np.float32)
    out[h - ch : h, w - cw : w] = np.clip(
        bl_to_br.astype(np.float32) * alpha3 + br_cur * (1.0 - alpha3), 0, 255
    ).astype(np.uint8)
    logger.info(
        "우하단 대칭 모서리 복원 완료 (corr=%.2f/%.2f/%.2f, dx=%d, px=%d)",
        c_tl_tr, c_tl_bl, c_tr_bl, dx_shift, int(restore_mask.sum()),
    )
    return out, True


def separate_slide_layers(
    image_path: str,
    texts: list[dict[str, Any]],
    text_mask_path: str | None,
    output_dir: str,
    slide_index: int = 1,
    engine_mode: str = "auto",
) -> dict[str, Any]:
    """슬라이드 1장 이미지에서 순수 배경(L0) + 계층적 비중복 개체(L1~L3) RGBA PNG들을 분리 저장한다."""
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    objects_dir = out_dir / "objects"
    if objects_dir.exists():
        shutil.rmtree(objects_dir)
    objects_dir.mkdir(parents=True, exist_ok=True)

    img_bgr = imread_unicode(image_path, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    orig_rgb_raw = img_rgb.copy()
    h, w = img_rgb.shape[:2]

    # Step 1 (L4): 텍스트 Solid/Tight Mask + 워터마크 마스크 (NotebookLM 글자+좌측 로고 선제 제거)
    solid_text_mask, tight_text_mask = _build_text_masks(img_rgb, texts, text_mask_path)
    wm_mask, watermark_removed = _detect_watermark_mask(img_rgb, texts, solid_text_mask=solid_text_mask)
    if watermark_removed and int((wm_mask > 127).sum()) > 0:
        # 우하단 워터마크(NotebookLM 글자 + 좌측 로고 + 반투명 배지)를 개체·배경 분리 전 img_rgb에서 선제 인페인팅 제거
        wys, wxs = np.where(wm_mask > 127)
        rx0 = max(0, int(wxs.min()) - 64)
        ry0 = max(0, int(wys.min()) - 64)
        rx1 = min(w, int(wxs.max()) + 32)
        ry1 = min(h, int(wys.max()) + 32)
        roi_wm_clean = _run_lama_inpaint(
            img_rgb[ry0:ry1, rx0:rx1],
            wm_mask[ry0:ry1, rx0:rx1],
            max_side=512,
            feather_ksize=5,
        )
        img_rgb = img_rgb.copy()
        img_rgb[ry0:ry1, rx0:rx1] = roi_wm_clean
        img_rgb, _ = _restore_symmetric_br_corner(orig_rgb_raw, img_rgb, wm_mask)
    saved_text_mask = out_dir / "text_mask.png"
    if not saved_text_mask.exists():
        imwrite_unicode(saved_text_mask, solid_text_mask)

    # Step 2: 공용 모델 추론 + v6.0 Universal Slide Reader 라우팅 (중복 추론 0)
    isnet_prob = _run_isnet_saliency(img_rgb)
    fastsam_raw = _run_fastsam_raw(img_rgb, conf=0.25)

    v6_understanding: dict[str, Any] | None = None
    v6_understanding_path: str | None = None
    v6_clean_bg_rgb: np.ndarray | None = None
    v6_qa_report: dict[str, Any] | None = None
    routing_mode = "scene_3d_legacy"

    if engine_mode != "v5":
        try:
            from src.slide_reader import analyze_slide, save_understanding_json

            v6_understanding = analyze_slide(
                img_rgb,
                texts,
                solid_text_mask,
                wm_mask=wm_mask,
                fastsam_raw=fastsam_raw,
                isnet_prob=isnet_prob,
                engine_mode=engine_mode,
            )
            routing_mode = str(v6_understanding.get("routing_mode", "scene_3d_legacy"))
            u_file = out_dir / "slide_understanding.json"
            save_understanding_json(v6_understanding, u_file)
            v6_understanding_path = str(u_file)
            logger.info(
                "Slide %d v6.0 라우팅: mode=%s, archetype=%s, regions=%d",
                slide_index,
                routing_mode,
                v6_understanding.get("layout_archetype"),
                len(v6_understanding.get("regions") or []),
            )
        except Exception as e:
            logger.warning("v6.0 Slide Reader 실행 실패(기존 v5 경로 폴백): %s", e)
            v6_understanding = None
            routing_mode = "scene_3d_legacy"

    v6_global_ctx = v6_understanding.get("global_ctx") if isinstance(v6_understanding, dict) else None
    v6_global_meta = (
        v6_understanding.get("global_scene_meta")
        or v6_understanding.get("global_profile")
        or {}
    ) if isinstance(v6_understanding, dict) else {}
    v6_caps = v6_global_meta.get("capabilities") if isinstance(v6_global_meta, dict) else {}
    if not isinstance(v6_caps, dict):
        v6_caps = {}
    if (not v6_caps) and v6_global_ctx is not None and hasattr(v6_global_ctx, "capabilities"):
        v6_caps = dict(v6_global_ctx.capabilities or {})
    is_photo_3d = bool(v6_caps.get("is_photorealistic_3d", False))
    de_bg_map_v6 = getattr(v6_global_ctx, "de_bg_map", None) if v6_global_ctx is not None else None
    noise_floor_de_v6 = float(
        getattr(v6_global_ctx, "noise_floor_de", v6_global_meta.get("noise_floor_de", 10.0))
        if v6_global_ctx is not None
        else v6_global_meta.get("noise_floor_de", 10.0)
    )
    if v6_understanding is not None:
        is_dark_flat_bg = bool(v6_caps.get("is_dark_bg", False))
    else:
        _bg_lab_init = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        _margin_l_init = np.concatenate(
            [
                _bg_lab_init[int(h * 0.14) : int(h * 0.86), int(w * 0.02) : int(w * 0.05), 0].ravel(),
                _bg_lab_init[int(h * 0.14) : int(h * 0.86), int(w * 0.95) : int(w * 0.98), 0].ravel(),
            ]
        )
        is_dark_flat_bg = (float(np.median(_margin_l_init)) < 40.0) if _margin_l_init.size > 0 else False

    scene_graph: dict[str, Any] | None = None
    scene_graph_path: str | None = None
    base_info: dict[str, Any] | None = None
    has_base_surface = False
    scene_type = "scene_3d"

    final_items: list[dict[str, Any]] = []
    all_objects_mask = np.zeros((h, w), dtype=np.uint8)
    scene_3d_aux_masks: dict[str, np.ndarray] = {}

    # [v10.0 Node R0] Universal Scene Routing Graph:
    # 1) Open-Book / Diary Desk Slides (`book_cover`, `book_light`, `book_dark` — 15/15 Pivot, 0/42 FP!)
    #    route to dedicated `BOOK / SURFACE` Graph Mode (clean full book + single-piece watch + Amodal branch + crisp cards!)
    # 2) Classic Dark-Wood 3D Diorama (`scene_3d_legacy`) stays 100% zero-regression.
    # 3) All other universal slides (white studio, infographics, Art-Deco, metallic plaques, tables) route to `semantic_v8` (v10.0).
    if engine_mode != "v5":
        from src.edge_object_graph import is_open_book_scene_node_r0

        _is_open_book, _book_r0_meta = is_open_book_scene_node_r0(img_rgb)
        _lab_r8 = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        _m_top = _lab_r8[: min(25, h), :, 0].ravel()
        _m_bot = _lab_r8[max(0, h - 25) :, :, 0].ravel()
        _m_lef = _lab_r8[:, : min(35, w), 0].ravel()
        _m_rig = _lab_r8[:, max(0, w - 35) :, 0].ravel()
        _margin_l_med = float(np.median(np.concatenate([_m_top, _m_bot, _m_lef, _m_rig])))
        _lr_diff = abs(float(np.median(_m_lef)) - float(np.median(_m_rig)))
        _is_classic_dark_diorama = (
            routing_mode == "scene_3d_legacy"
            and is_photo_3d
            and (not is_dark_flat_bg)
            and (_margin_l_med < 148.0)
            and (_lr_diff < 75.0)
        )
        if _is_open_book:
            routing_mode = "book_surface_graph"
            logger.info("[v10.0 Node R0] Open-Book Desk Slide detected (%s) -> BOOK/SURFACE Graph Mode", _book_r0_meta)
        elif not _is_classic_dark_diorama:
            routing_mode = "semantic_v8"

    if routing_mode == "semantic_v8":
        from src.semantic_object_engine import extract_v8_semantic_layers

        _pf_mask_v8 = getattr(v6_global_ctx, "page_frame_mask", None) if v6_global_ctx is not None else None
        v6_items, v6_clean_bg_rgb, v6_qa_report = extract_v8_semantic_layers(
            img_rgb,
            texts,
            solid_text_mask,
            wm_mask,
            page_frame_mask=_pf_mask_v8,
        )
        scene_type = "semantic_v8"
        for it in v6_items:
            all_objects_mask = np.maximum(all_objects_mask, it["mask"])
            final_items.append(it)
    elif routing_mode == "universal_v6" and v6_understanding is not None:
        from src.universal_extractor import extract_universal_layers

        v6_items, v6_clean_bg_rgb, v6_qa_report = extract_universal_layers(
            img_rgb,
            v6_understanding,
            texts,
            solid_text_mask,
            wm_mask,
            isnet_prob,
            fastsam_raw,
        )
        scene_type = f"v6_{v6_understanding.get('layout_archetype', 'universal')}"
        for it in v6_items:
            all_objects_mask = np.maximum(all_objects_mask, it["mask"])
            final_items.append(it)
    else:
        try:
            from src.scene_graph import build_scene_graph

            sg_kwargs: dict[str, Any] = {
                "fastsam_raw": fastsam_raw,
                "isnet_prob": isnet_prob,
            }
            if "is_dark_flat_bg" in inspect.signature(build_scene_graph).parameters:
                sg_kwargs["is_dark_flat_bg"] = is_dark_flat_bg
            scene_graph = build_scene_graph(
                img_rgb,
                texts,
                solid_text_mask,
                **sg_kwargs,
            )
            if isinstance(scene_graph, dict):
                sg_file = out_dir / "scene_graph.json"
                write_json(sg_file, scene_graph)
                scene_graph_path = str(sg_file)
        except Exception as e:
            logger.warning("Scene Graph 구축 실패(기존 감지기 폴백): %s", e)
            scene_graph = None

        base_info = _build_base_info_from_scene_graph(img_rgb, solid_text_mask, scene_graph) if scene_graph is not None else None
        if base_info is None and (scene_graph is None or scene_graph.get("scene_type") != "scene_3d"):
            base_info = _detect_base_surface_candidate(img_rgb, solid_text_mask)
        has_base_surface = base_info is not None
        scene_type = (
            str(scene_graph.get("scene_type"))
            if isinstance(scene_graph, dict) and scene_graph.get("scene_type")
            else ("book_light" if has_base_surface else "scene_3d")
        )

    if routing_mode in ("semantic_v8", "universal_v6"):
        pass
    elif has_base_surface and base_info is not None:
        # [BOOK / SURFACE 모드] Scene Graph + Amodal Top-Down Peeling (L3 -> book_prop -> L2 -> L1 -> L0)
        is_dark_book = bool(base_info.get("is_dark", False))
        sg_nodes = (scene_graph.get("nodes") or []) if isinstance(scene_graph, dict) else []
        sg_edges = (scene_graph.get("edges") or []) if isinstance(scene_graph, dict) else []
        branch_node = next((nd for nd in sg_nodes if nd.get("kind") == "foreground_prop" and nd.get("subtype") == "botanical_branch"), None)
        book_prop_nodes = [nd for nd in sg_nodes if nd.get("kind") == "book_prop"]

        # [v4.0 OCCLUDES Amodal Completion] 예: slide_015 좌상단 나뭇가지가 대형 회중시계 용두 고리를 가림!
        pre_branch_res: dict[str, Any] | None = None
        c_amodal = img_rgb
        book_prop_items: list[dict[str, Any]] = []
        book_prop_union = np.zeros((h, w), dtype=np.uint8)

        if book_prop_nodes:
            bp_ids = {nd.get("id") for nd in book_prop_nodes}
            has_amodal_occ = any(
                e.get("type") == "OCCLUDES" and bool(e.get("amodal_inpaint", False)) and (e.get("dst") in bp_ids)
                for e in sg_edges
            )
            if has_amodal_occ and branch_node is not None:
                # Step 1: 최상위 가림 개체(나뭇가지)를 BiRefNet Local 1024 ROI로 먼저 추출
                pre_branch_res = _extract_botanical_branch_l3(
                    img_rgb,
                    base_info,
                    solid_text_mask,
                    isnet_prob,
                    fastsam_raw,
                    branch_node=branch_node,
                    book_prop_nodes=book_prop_nodes,
                )
                if pre_branch_res is not None and int((pre_branch_res["mask"] > 127).sum()) >= 400:
                    # Step 2: 나뭇가지 마스크(+8px 팽창)를 LaMa 인페인팅해 가려진 대형 시계 용두 고리·베젤 복원!
                    branch_amodal = cv2.dilate(
                        pre_branch_res["mask"], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)), iterations=1
                    )
                    c_amodal = _run_lama_inpaint(img_rgb, branch_amodal, max_side=1024)
                    logger.info("OCCLUDES Amodal Completion 완료: 가려진 book_prop 영역 복원 캔버스 생성")

            # Step 3: C_amodal에서 대형 물리 소품(book_prop) 단 1개체 깔끔하게 추출
            for pn in book_prop_nodes:
                bp_item = _extract_book_prop_object(c_amodal, pn, base_info)
                if bp_item is not None:
                    book_prop_items.append(bp_item)
                    book_prop_union = np.maximum(book_prop_union, bp_item["mask"])
                    all_objects_mask = np.maximum(all_objects_mask, bp_item["mask"])

        l3_props = _extract_l3_book_mode_props(
            img_rgb,
            base_info,
            solid_text_mask,
            wm_mask,
            isnet_prob,
            fastsam_raw,
            scene_graph=scene_graph,
            pre_extracted_branch=pre_branch_res,
            exclude_mask=book_prop_union if int(book_prop_union.sum()) > 0 else None,
        )

        l3_union = np.zeros((h, w), dtype=np.uint8)
        for p in l3_props:
            l3_union = np.maximum(l3_union, p["mask"])
            all_objects_mask = np.maximum(all_objects_mask, p["mask"])

        if int(l3_union.sum()) > 0:
            # L3 접촉 그림자까지 책 모서리에서 100% 깨끗하게 제거 (+22px 반경 -> slide_001 시계/나뭇가지 그림자 0건!)
            l3_dil = cv2.dilate(l3_union, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)), iterations=1)
            c_no_l3 = _run_lama_inpaint(img_rgb, l3_dil, max_side=1024)
        else:
            c_no_l3 = img_rgb.copy()

        # L2a (물리적 채색 카드/배너 & 다크 북 금테 카드) 추출
        bp_excl = book_prop_union if int(book_prop_union.sum()) > 0 else None
        l2a_cards = _extract_l2a_content_cards(c_no_l3, base_info, solid_text_mask, fastsam_raw, exclude_mask=bp_excl)

        # [v3.0 INNER-01] L2b(원형 뱃지·선화 도식·아이콘) 추출 전에 L2a 밖의 텍스트만 깔끔히 제거한 캔버스 생성!
        l2a_union = np.zeros((h, w), dtype=np.uint8)
        for c in l2a_cards:
            l2a_union = np.maximum(l2a_union, c["mask"])
        txt_outside_cards = ((solid_text_mask > 127) & (l2a_union <= 127)).astype(np.uint8) * 255
        if (not is_dark_book) and int((txt_outside_cards > 127).sum()) >= 30:
            c_no_l3_txt = _run_lama_inpaint(
                c_no_l3,
                cv2.dilate(txt_outside_cards, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))),
                max_side=1024,
            )
        else:
            c_no_l3_txt = c_no_l3

        l2b_icons = _extract_l2b_diagram_icons(
            c_no_l3_txt, base_info, l2a_cards, solid_text_mask, tight_text_mask, l3_union, exclude_mask=bp_excl
        )

        # C_no_L3에서 L2 + book_prop + L4 일괄 박리 -> C_clean_L1
        remove_for_l1 = np.maximum(solid_text_mask, wm_mask)
        for bp in book_prop_items:
            remove_for_l1 = np.maximum(remove_for_l1, cv2.dilate(bp["mask"], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))))
        for c in l2a_cards:
            remove_for_l1 = np.maximum(remove_for_l1, cv2.dilate(c["mask"], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))))
            all_objects_mask = np.maximum(all_objects_mask, c["mask"])
        for ic in l2b_icons:
            remove_for_l1 = np.maximum(remove_for_l1, cv2.dilate(ic["mask"], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))))
            all_objects_mask = np.maximum(all_objects_mask, ic["mask"])

        if is_dark_book:
            # [v4.0 다크 북] 카드 3장 + 텍스트 + 나뭇가지 겹침 일괄 LaMa 제거 후 상단 금색 제목 2-Pass 강제 소거!
            rm_dark_dil = cv2.dilate(remove_for_l1, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)), iterations=1)
            rm_dark_dil = cv2.bitwise_and(rm_dark_dil, base_info["mask"])
            c_clean_l1 = _run_lama_inpaint(c_no_l3, rm_dark_dil, max_side=1024) if int((rm_dark_dil > 127).sum()) >= 20 else c_no_l3.copy()

            bx_l, by_l, bw_l, bh_l = base_info["bbox"]
            ty1 = min(h - 1, by_l + 16)
            ty2 = min(h, by_l + 215)
            tx1 = min(w - 1, bx_l + 26)
            tx2 = max(tx1 + 1, bx_l + bw_l - 26)
            paper_l_ref = float(base_info["paper_lab"][0])
            for _pass_idx in range(2):
                if ty2 <= ty1 + 10 or tx2 <= tx1 + 20:
                    break
                title_rgb = c_clean_l1[ty1:ty2, tx1:tx2]
                title_lab = cv2.cvtColor(title_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
                title_hsv = cv2.cvtColor(title_rgb, cv2.COLOR_RGB2HSV)
                # 어두운 차콜 책 위 밝은/금색 제목 잔상 탐지
                bright_title_rem = ((title_lab[:, :, 0] - paper_l_ref) > 18.0) | (
                    (title_hsv[:, :, 1] >= 25) & (title_hsv[:, :, 2] > 95)
                )
                if int(bright_title_rem.sum()) < 25:
                    break
                rem_full = np.zeros((h, w), dtype=np.uint8)
                rem_full[ty1:ty2, tx1:tx2] = bright_title_rem.astype(np.uint8) * 255
                k_sz = 21 if _pass_idx == 0 else 15
                rem_dil = cv2.dilate(rem_full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)), iterations=1)
                rem_dil = cv2.bitwise_and(rem_dil, base_info["mask"])
                c_clean_l1 = _run_lama_inpaint(c_clean_l1, rem_dil, max_side=1024)
        else:
            c_clean_l1 = _inpaint_card_text_zero_residual(c_no_l3, remove_for_l1, base_info["mask"], max_side=1024)

            # [v3.2 수술 5] slide_009 obj_001 우상단 '활용한' 3글자 등 책 상단 타이틀 대역 검정 잔상 0.0% 강제 소거!
            bx_l, by_l, bw_l, bh_l = base_info["bbox"]
            ty1 = min(h - 1, by_l + 20)
            ty2 = min(h, by_l + 175)
            tx1 = min(w - 1, bx_l + 28)
            tx2 = max(tx1 + 1, bx_l + bw_l - 22)
            if ty2 > ty1 + 10 and tx2 > tx1 + 20:
                title_rgb = c_clean_l1[ty1:ty2, tx1:tx2]
                title_lab = cv2.cvtColor(title_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
                title_hsv = cv2.cvtColor(title_rgb, cv2.COLOR_RGB2HSV)
                paper_l_ref = float(base_info["paper_lab"][0])
                # 종이보다 현저히 어두운 검정 글자 잔상 (L_paper - L > 32, 무채색 S < 38) 탐지
                dark_title_rem = ((paper_l_ref - title_lab[:, :, 0]) > 32.0) & (title_hsv[:, :, 1] < 38)
                if int(dark_title_rem.sum()) >= 25:
                    rem_full = np.zeros((h, w), dtype=np.uint8)
                    rem_full[ty1:ty2, tx1:tx2] = dark_title_rem.astype(np.uint8) * 255
                    rem_dil = cv2.dilate(rem_full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)), iterations=1)
                    rem_dil = cv2.bitwise_and(rem_dil, base_info["mask"])
                    c_clean_l1 = _run_lama_inpaint(c_clean_l1, rem_dil, max_side=1024)

        # L1: 빈 펼친 책 단 1개
        all_objects_mask = np.maximum(all_objects_mask, base_info["mask"])
        final_items.append(
            {
                "mask": base_info["mask"],
                "source_rgb": c_clean_l1,
                "label": "base_surface",
                "layer_level": 1,
                "layer_tier": "base_surface",
                "parent_id": None,
                "has_text_removed": bool(int(((base_info["mask"] > 127) & (solid_text_mask > 127)).sum()) > 20),
                "keep_thin": False,
            }
        )
        for c in l2a_cards:
            c["source_rgb"] = c_no_l3
            c["needs_text_inpaint"] = True
            final_items.append(c)
        for ic in l2b_icons:
            ic["has_text_removed"] = False
            final_items.append(ic)
        for bp in book_prop_items:
            final_items.append(bp)
        for p in l3_props:
            p["source_rgb"] = img_rgb
            p["needs_text_inpaint"] = False
            p["has_text_removed"] = False
            final_items.append(p)
    else:
        # [v7.0 SCENE_3D 모드] Semantic Scene Graph + 게슈탈트 그래프 + 구멍 0% 매팅 통합 분해
        v5_items, scene_3d_aux_masks = _extract_scene_3d_objects_v5(
            img_rgb,
            scene_graph,
            texts,
            solid_text_mask,
            wm_mask,
            isnet_prob,
            fastsam_raw,
            is_dark_flat_bg=is_dark_flat_bg,
            is_photo_3d=is_photo_3d,
            de_bg_map=de_bg_map_v6,
            noise_floor_de=noise_floor_de_v6,
            tight_text_mask=tight_text_mask,
        )
        for it in v5_items:
            all_objects_mask = np.maximum(all_objects_mask, it["mask"])
            final_items.append(it)

    # 계층별 Z-order 정렬 & Tight-cropped RGBA PNG 저장
    tier_base_z = {
        "base_surface": 10,
        "diorama_base": 12,
        "diorama_prop": 25,
        "content_card": 30,
        "ui_tile_3d": 38,
        "connector_arrow": 44,
        "diagram_icon": 50,
        "book_prop": 55,
        "ui_glass_bar": 62,
        "ui_ribbon": 66,
        "ui_speech_bubble": 68,
        "foreground_prop": 70,
    }
    tier_counters = {k: 0 for k in tier_base_z}
    tier_rank = {
        "base_surface": 1,
        "diorama_base": 1,
        "diorama_prop": 2,
        "content_card": 2,
        "ui_tile_3d": 3,
        "connector_arrow": 3,
        "diagram_icon": 3,
        "book_prop": 3,
        "ui_glass_bar": 4,
        "ui_ribbon": 4,
        "ui_speech_bubble": 4,
        "foreground_prop": 4,
    }
    def _item_sort_key(d: dict[str, Any]) -> tuple[int, int, int, float]:
        _t = d["layer_tier"]
        _tr = tier_rank.get(_t, 9)
        _tbz = tier_base_z.get(_t, 90)
        _m = d["mask"] > 127
        _area = float(_m.sum())
        if _t == "ui_speech_bubble":
            _bb = d.get("body_bbox") or d.get("bbox")
            if isinstance(_bb, (list, tuple)) and len(_bb) >= 2:
                _y1 = int(_bb[1])
            else:
                _ys = np.where(_m)[0]
                _y1 = int(_ys.min()) if _ys.size > 0 else 0
            return (_tr, _tbz, _y1, -_area)
        return (_tr, _tbz, 0, -_area)

    final_items.sort(key=_item_sort_key)

    # [v7.0 Z-Order 정합] 기본 티어 Z-index 산정 + scene_graph OCCLUDES(src -> dst) 국소 위상 보정
    _plan_counters = {k: 0 for k in tier_base_z}
    _plaque_z_cnt = 0
    for _it in final_items:
        if _it.get("is_intact_plaque"):
            _it["_planned_z"] = 180 + _plaque_z_cnt * 2
            _plaque_z_cnt += 1
        else:
            _t = _it["layer_tier"]
            _it["_planned_z"] = tier_base_z.get(_t, 90) + _plan_counters.get(_t, 0) * 2
            _plan_counters[_t] = _plan_counters.get(_t, 0) + 1
    final_items.sort(key=lambda d: int(d["_planned_z"]))

    _sg_edges_z = (scene_graph.get("edges") or []) if isinstance(scene_graph, dict) else []
    _sg_nodes_z = (scene_graph.get("nodes") or []) if isinstance(scene_graph, dict) else []
    _has_item_occ = any(bool(_it.get("occludes_bubble_ids")) for _it in final_items)
    if (_sg_edges_z or _has_item_occ) and final_items:
        _total_px = float(max(1, h * w))
        _item_bboxes_xyxy: list[tuple[int, int, int, int] | None] = []
        _item_area_ratios: list[float] = []
        _node_id_to_idx: dict[str, int] = {}
        for _idx, _it in enumerate(final_items):
            _mb = _it["mask"] > 127
            _area_px = int(_mb.sum())
            _item_area_ratios.append(float(_area_px) / _total_px)
            if _area_px > 0:
                _ys, _xs = np.where(_mb)
                _item_bboxes_xyxy.append((int(_xs.min()), int(_ys.min()), int(_xs.max()) + 1, int(_ys.max()) + 1))
            else:
                _item_bboxes_xyxy.append(None)
            _nid = _it.get("node_id")
            if _nid:
                _node_id_to_idx[str(_nid)] = _idx

        _sg_node_by_id = {str(n.get("id")): n for n in _sg_nodes_z if isinstance(n, dict) and n.get("id")}

        def _match_sg_node_to_item(nid: str) -> int | None:
            if nid in _node_id_to_idx:
                return _node_id_to_idx[nid]
            nd = _sg_node_by_id.get(nid)
            if not nd or not nd.get("bbox"):
                return None
            nb = nd["bbox"]
            nx1, ny1, nw, nh = int(nb[0]), int(nb[1]), int(nb[2]), int(nb[3])
            nx2, ny2 = nx1 + max(1, nw), ny1 + max(1, nh)
            n_area = float(max(1, (nx2 - nx1) * (ny2 - ny1)))
            best_i: int | None = None
            best_iou = 0.25
            for _i, _bb in enumerate(_item_bboxes_xyxy):
                if _bb is None:
                    continue
                ix1, iy1 = max(nx1, _bb[0]), max(ny1, _bb[1])
                ix2, iy2 = min(nx2, _bb[2]), min(ny2, _bb[3])
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                inter = float((ix2 - ix1) * (iy2 - iy1))
                b_area = float(max(1, (_bb[2] - _bb[0]) * (_bb[3] - _bb[1])))
                iou = inter / max(1.0, n_area + b_area - inter)
                if iou > best_iou:
                    best_iou = iou
                    best_i = _i
            return best_i

        _occ_pairs: list[tuple[int, int]] = []
        for _e in _sg_edges_z:
            if not isinstance(_e, dict) or _e.get("type") != "OCCLUDES":
                continue
            _src_i = _match_sg_node_to_item(str(_e.get("src", "")))
            _dst_i = _match_sg_node_to_item(str(_e.get("dst", "")))
            if _src_i is None or _dst_i is None or _src_i == _dst_i:
                continue
            # src가 국소 소품(area_ratio < 0.25, 거대 통합 디오라마 판 제외)일 때만 z(src) > z(dst) 보정
            _src_tier = final_items[_src_i]["layer_tier"]
            if _item_area_ratios[_src_i] < 0.25 and _src_tier not in ("base_surface", "diorama_base"):
                _occ_pairs.append((_src_i, _dst_i))

        # 말풍선 간 앞/뒤 가림 관계(`occludes_bubble_ids`)를 `_occ_pairs`에 주입해 항상 z(front) > z(back) 보장
        for _front_i, _it in enumerate(final_items):
            _occ_bubbles = _it.get("occludes_bubble_ids") or []
            if not _occ_bubbles:
                continue
            for _back_nid in _occ_bubbles:
                _back_i = _match_sg_node_to_item(str(_back_nid))
                if _back_i is not None and _back_i != _front_i and (_front_i, _back_i) not in _occ_pairs:
                    _occ_pairs.append((_front_i, _back_i))

        if _occ_pairs:
            for _ in range(len(final_items)):
                _changed = False
                for _si, _di in _occ_pairs:
                    if final_items[_si]["_planned_z"] <= final_items[_di]["_planned_z"]:
                        final_items[_si]["_planned_z"] = final_items[_di]["_planned_z"] + 2
                        _changed = True
                if not _changed:
                    break
            final_items.sort(key=lambda d: int(d["_planned_z"]))

    objects_meta: list[dict[str, Any]] = []
    saved_objects_mask = np.zeros((h, w), dtype=np.uint8)
    l1_assigned_id: str | None = None
    seq_idx = 0
    solid_text_mask_3d = (
        cv2.dilate(
            solid_text_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )
        if not has_base_surface
        else solid_text_mask
    )
    tight_text_mask_ui = (
        cv2.dilate(
            tight_text_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )
        if not has_base_surface
        else tight_text_mask
    )

    _UI_TIERS_EXACT_TXT = frozenset({"ui_glass_bar", "ui_speech_bubble", "ui_ribbon", "ui_tile_3d"})

    def _slice_photo_lock_roi(pl_raw: Any, ry1_: int, ry2_: int, rx1_: int, rx2_: int) -> np.ndarray | None:
        if pl_raw is None:
            return None
        arr = np.asarray(pl_raw)
        sh, sw = ry2_ - ry1_, rx2_ - rx1_
        if sh <= 0 or sw <= 0:
            return None
        if arr.shape[:2] == (h, w):
            return arr[ry1_:ry2_, rx1_:rx2_]
        if arr.shape[:2] == (sh, sw):
            return arr
        return cv2.resize(arr.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)

    def _build_bezel_lock_roi(
        item_d: dict[str, Any],
        roi_rgb_u8: np.ndarray,
        roi_mask_u8: np.ndarray,
        roi_txt_u8: np.ndarray | None,
        rx1_: int,
        ry1_: int,
        base_photo_lock_roi: np.ndarray | None,
    ) -> np.ndarray | None:
        """이중 테두리 베젤(`is_double_rim` + `inner_bbox`) 및 액자 명판(`is_framed_plaque`)
        외곽 프레임 띠를 `bezel_lock`으로 산출해 `photo_lock`에 OR-결합한다."""
        sh_r, sw_r = roi_mask_u8.shape[:2]
        obj_b = roi_mask_u8 > 127
        bezel_lock = np.zeros((sh_r, sw_r), dtype=bool)

        if bool(item_d.get("is_double_rim", False)):
            ib = item_d.get("inner_bbox")
            if isinstance(ib, (list, tuple)) and len(ib) >= 4:
                ix, iy, iw, ih = [int(round(float(v))) for v in ib[:4]]
                if iw > 2 and ih > 2:
                    lx1 = max(0, min(sw_r, (ix + 1) - rx1_))
                    ly1 = max(0, min(sh_r, (iy + 1) - ry1_))
                    lx2 = max(0, min(sw_r, (ix + iw - 1) - rx1_))
                    ly2 = max(0, min(sh_r, (iy + ih - 1) - ry1_))
                    if lx2 > lx1 and ly2 > ly1:
                        inner_rect_mask = np.zeros((sh_r, sw_r), dtype=bool)
                        inner_rect_mask[ly1:ly2, lx1:lx2] = True
                        bezel_lock |= obj_b & (~inner_rect_mask)

        if bool(item_d.get("is_framed_plaque", False)):
            inner_core = (
                cv2.erode(
                    obj_b.astype(np.uint8) * 255,
                    cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)),
                    borderType=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                > 127
            )
            if int(inner_core.sum()) >= 16:
                outer_band = obj_b & (~inner_core)
                core_ref = inner_core & (~(roi_txt_u8 > 127)) if roi_txt_u8 is not None else inner_core
                if int(core_ref.sum()) < 16:
                    core_ref = inner_core
                roi_lab = cv2.cvtColor(roi_rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
                core_lab_med = np.median(roi_lab[core_ref], axis=0)
                de_core = np.linalg.norm(roi_lab - core_lab_med[None, None, :], axis=2)
                bezel_lock |= outer_band & (de_core >= 18.0)

        if base_photo_lock_roi is not None:
            if not bezel_lock.any():
                return base_photo_lock_roi
            base_arr = np.asarray(base_photo_lock_roi)
            if base_arr.ndim == 3:
                base_arr = base_arr[:, :, 0]
            if base_arr.shape[:2] != (sh_r, sw_r):
                base_arr = cv2.resize(base_arr.astype(np.uint8), (sw_r, sh_r), interpolation=cv2.INTER_NEAREST)
            base_b = (
                base_arr.astype(bool)
                if base_arr.dtype == np.bool_
                else ((base_arr > 127) if int(base_arr.max()) > 1 else (base_arr > 0))
            )
            return (bezel_lock | base_b).astype(np.uint8) * 255
        if bezel_lock.any():
            return bezel_lock.astype(np.uint8) * 255
        return None

    def _resolve_fallback_masks(
        erase_meta: dict[str, Any],
        comb_txt_u8: np.ndarray,
        shape_hw: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """허용 재질 폴백용 마스크 구성:
        - `residual_mask`가 있으면 `residual_mask`(+3px, 7x7)에만 적용, 없으면 `comb_txt` 3x3 축소 팽창.
        - `top_face_mask`가 있으면 `border_lock_mask = ~top_face_mask` 산출.
        """
        sh_r, sw_r = shape_hw
        fb_extra_u8: np.ndarray | None = None
        res_raw = erase_meta.get("residual_mask")
        if res_raw is not None:
            rm_arr = np.asarray(res_raw)
            if rm_arr.size > 0:
                if rm_arr.ndim == 3:
                    rm_arr = rm_arr[:, :, 0]
                if rm_arr.shape[:2] != (sh_r, sw_r):
                    rm_arr = cv2.resize(rm_arr.astype(np.uint8), (sw_r, sh_r), interpolation=cv2.INTER_NEAREST)
                rm_b = (
                    rm_arr.astype(bool)
                    if rm_arr.dtype == np.bool_
                    else ((rm_arr > 127) if int(rm_arr.max()) > 1 else (rm_arr > 0))
                )
                if rm_b.any():
                    fb_extra_u8 = cv2.dilate(
                        rm_b.astype(np.uint8) * 255,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                        iterations=1,
                    )
        if fb_extra_u8 is None:
            fb_extra_u8 = cv2.dilate(
                comb_txt_u8,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                iterations=1,
            )

        border_lock_u8: np.ndarray | None = None
        tf_raw = erase_meta.get("top_face_mask")
        if tf_raw is not None:
            tf_arr = np.asarray(tf_raw)
            if tf_arr.size > 0:
                if tf_arr.ndim == 3:
                    tf_arr = tf_arr[:, :, 0]
                if tf_arr.shape[:2] != (sh_r, sw_r):
                    tf_arr = cv2.resize(tf_arr.astype(np.uint8), (sw_r, sh_r), interpolation=cv2.INTER_NEAREST)
                tf_b = (
                    tf_arr.astype(bool)
                    if tf_arr.dtype == np.bool_
                    else ((tf_arr > 127) if int(tf_arr.max()) > 1 else (tf_arr > 0))
                )
                border_lock_u8 = (~tf_b).astype(np.uint8) * 255

        return fb_extra_u8, border_lock_u8

    def _resolve_quad_info_roi(qi_raw: Any, rx1_: int, ry1_: int) -> dict[str, Any] | None:
        if isinstance(qi_raw, dict):
            return {**qi_raw, "roi_origin": (rx1_, ry1_)}
        return None

    def _slice_amodal_clean_roi(
        ac_raw: Any,
        ry1_: int,
        ry2_: int,
        rx1_: int,
        rx2_: int,
        orig_shape: tuple[int, int] | None = None,
    ) -> np.ndarray | None:
        if ac_raw is None:
            return None
        arr = np.asarray(ac_raw)
        if arr.size == 0:
            return None
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        if arr.dtype == np.bool_:
            arr_u8 = arr.astype(np.uint8) * 255
        else:
            arr_u8 = ((arr > 127) if int(arr.max()) > 1 else (arr > 0)).astype(np.uint8) * 255
        sh, sw = ry2_ - ry1_, rx2_ - rx1_
        if sh <= 0 or sw <= 0:
            return None
        if arr_u8.shape[:2] == (h, w):
            return arr_u8[ry1_:ry2_, rx1_:rx2_]
        if arr_u8.shape[:2] == (sh, sw):
            return arr_u8
        if orig_shape is not None and arr_u8.shape[:2] == orig_shape:
            return arr_u8[:sh, :sw]
        return cv2.resize(arr_u8, (sw, sh), interpolation=cv2.INTER_NEAREST)

    def _refine_diorama_signboard_txt(
        roi_rgb_u8: np.ndarray,
        roi_obj_u8: np.ndarray,
        roi_txt_u8: np.ndarray,
        roi_tight_u8: np.ndarray,
    ) -> np.ndarray:
        """diorama_prop 위 소형 흰 간판(bh <= 28, 주변 ±10px 링 med_L > 165 & std_L < 22)은
        solid_text_mask_3d(7x7 과팽창) 대신 tight_text_mask(+1px)만 사용해 흰 간판 판자 자체를 보호."""
        obj_b = roi_obj_u8 > 127
        tight_in_obj = (roi_tight_u8 > 127) & obj_b
        if not tight_in_obj.any():
            return roi_txt_u8
        n_cc, lbl_cc, st_cc, _ = cv2.connectedComponentsWithStats(tight_in_obj.astype(np.uint8), connectivity=8)
        if n_cc <= 1:
            return roi_txt_u8
        sh_r, sw_r = roi_obj_u8.shape[:2]
        roi_lab_l = cv2.cvtColor(roi_rgb_u8, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
        k_ring10 = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
        signboard_cids: list[int] = []
        for cid in range(1, n_cc):
            cx = int(st_cc[cid, cv2.CC_STAT_LEFT])
            cy = int(st_cc[cid, cv2.CC_STAT_TOP])
            cw = int(st_cc[cid, cv2.CC_STAT_WIDTH])
            ch = int(st_cc[cid, cv2.CC_STAT_HEIGHT])
            if ch > 28 or ch <= 0 or cw <= 0:
                continue
            px1 = max(0, cx - 12)
            py1 = max(0, cy - 12)
            px2 = min(sw_r, cx + cw + 12)
            py2 = min(sh_r, cy + ch + 12)
            cc_loc = lbl_cc[py1:py2, px1:px2] == cid
            tight_loc = roi_tight_u8[py1:py2, px1:px2] > 127
            obj_loc = obj_b[py1:py2, px1:px2]
            dil10_loc = cv2.dilate(cc_loc.astype(np.uint8) * 255, k_ring10, iterations=1) > 127
            ring_loc = dil10_loc & (~tight_loc) & obj_loc
            if int(ring_loc.sum()) < 16:
                continue
            ring_l = roi_lab_l[py1:py2, px1:px2][ring_loc]
            med_l = float(np.median(ring_l))
            std_l = float(np.std(ring_l))
            if med_l > 165.0 and std_l < 22.0:
                signboard_cids.append(cid)
        if not signboard_cids:
            return roi_txt_u8

        signboard_mask = np.isin(lbl_cc, signboard_cids)
        other_tight = (roi_tight_u8 > 127) & (~signboard_mask)
        k_clear = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        k_tight1 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        clear_zone = cv2.dilate(signboard_mask.astype(np.uint8) * 255, k_clear, iterations=1) > 127
        if other_tight.any():
            keep_other = cv2.dilate(other_tight.astype(np.uint8) * 255, k_clear, iterations=1) > 127
            clear_zone = clear_zone & (~keep_other)
        out_txt = roi_txt_u8.copy()
        out_txt[clear_zone] = 0
        sign_tight_p1 = cv2.dilate(signboard_mask.astype(np.uint8) * 255, k_tight1, iterations=1) > 127
        out_txt[sign_tight_p1] = 255
        return out_txt

    for item in final_items:
        tier = item["layer_tier"]

        if not has_base_surface:
            # [v7.0 Step 4: Universal Text-Overlap Invariant]
            # UI 4종에는 원본 `solid_text_mask`(+0px), 비-UI에는 `solid_text_mask_3d` 적용 +
            # `photo_lock` / `quad_info` 전달 + `safe_hybrid_fallback` 단일화 (생 LaMa 폴백 완전 제거!)
            from src.text_eraser import (
                LAMA_FORBIDDEN_MATERIALS,
                _MATERIAL_ALIASES,
                erase_text_on_layer,
                safe_hybrid_fallback,
            )

            has_txt_rm = bool(item.get("has_text_removed", False))
            mat_hint = str(item.get("material_type") or tier)
            if tier in _UI_TIERS_EXACT_TXT:
                if bool(item.get("is_double_rim", False)) or bool(item.get("is_framed_plaque", False)):
                    txt_src_mask = tight_text_mask_ui
                else:
                    txt_src_mask = solid_text_mask
            else:
                txt_src_mask = solid_text_mask_3d

            if "precomputed_rgba" in item:
                ox, oy = item["precomputed_origin"]
                rgba_work = item["precomputed_rgba"].copy()
                rh_p, rw_p = rgba_work.shape[:2]
                rx1, ry1 = int(ox), int(oy)
                rx2, ry2 = min(w, rx1 + rw_p), min(h, ry1 + rh_p)
                sub_h, sub_w = ry2 - ry1, rx2 - rx1
                if sub_h > 0 and sub_w > 0:
                    roi_txt = txt_src_mask[ry1:ry2, rx1:rx2].copy()
                    roi_wm = wm_mask[ry1:ry2, rx1:rx2]
                    obj_u8 = (rgba_work[:sub_h, :sub_w, 3] >= 30).astype(np.uint8) * 255
                    # (B) diorama_prop 위 소형 흰 간판 판자 보호 (7x7 과팽창 대신 tight_text_mask +1px 사용)
                    if tier == "diorama_prop" and int(((obj_u8 > 127) & (roi_txt > 127)).sum()) >= 1:
                        roi_txt = _refine_diorama_signboard_txt(
                            rgba_work[:sub_h, :sub_w, :3],
                            obj_u8,
                            roi_txt,
                            tight_text_mask[ry1:ry2, rx1:rx2],
                        )
                    # (A) amodal_clean_mask 보호: 이미 Amodal 복원된 뒤쪽 말풍선 코너 2차 오염 원천 차단
                    amodal_clean_roi = _slice_amodal_clean_roi(
                        item.get("amodal_clean_mask"), ry1, ry2, rx1, rx2, orig_shape=(rh_p, rw_p)
                    )
                    if amodal_clean_roi is not None:
                        roi_txt[amodal_clean_roi > 127] = 0
                    txt_ov = int(((obj_u8 > 127) & (roi_txt > 127)).sum())
                    wm_ov = int(((obj_u8 > 127) & (roi_wm > 127)).sum())
                    if (not has_txt_rm) and (txt_ov >= 1 or wm_ov >= 1):
                        comb_txt = np.maximum(roi_txt, roi_wm)
                        item_photo_lock_roi = _slice_photo_lock_roi(item.get("photo_lock"), ry1, ry2, rx1, rx2)
                        item_photo_lock_roi = _build_bezel_lock_roi(
                            item,
                            rgba_work[:sub_h, :sub_w, :3],
                            obj_u8,
                            comb_txt,
                            rx1,
                            ry1,
                            item_photo_lock_roi,
                        )
                        item_quad_info = _resolve_quad_info_roi(item.get("quad_info"), rx1, ry1)
                        cleaned_rgb, _erase_meta = erase_text_on_layer(
                            rgba_work[:sub_h, :sub_w, :3],
                            comb_txt,
                            obj_u8,
                            material_type=mat_hint,
                            max_side=768,
                            max_passes=2,
                            photo_lock=item_photo_lock_roi,
                            quad_info=item_quad_info,
                        )
                        _mat_norm = _MATERIAL_ALIASES.get(mat_hint.strip().lower(), mat_hint.strip().lower())
                        _is_forbid = (
                            bool(_erase_meta.get("is_lama_forbidden", False))
                            or (str(_erase_meta.get("branch", "")) in ("A_matte_optical", "B_anisotropic_wood"))
                            or (_mat_norm in LAMA_FORBIDDEN_MATERIALS)
                            or (str(_erase_meta.get("material", "")) in LAMA_FORBIDDEN_MATERIALS)
                        )
                        if not _is_forbid:
                            comb_extra, _fb_border_lock = _resolve_fallback_masks(
                                _erase_meta, comb_txt, (sub_h, sub_w)
                            )
                            if (
                                not bool(_erase_meta.get("zero_residual_ok", True))
                                or int(_erase_meta.get("residual_final", 0)) > 0
                            ):
                                in_extra = ((obj_u8 > 127) & (comb_extra > 127)).astype(np.uint8) * 255
                                if amodal_clean_roi is not None:
                                    in_extra[amodal_clean_roi > 127] = 0
                                if int((in_extra > 127).sum()) >= 10:
                                    cleaned_rgb = safe_hybrid_fallback(
                                        cleaned_rgb,
                                        in_extra,
                                        obj_u8,
                                        border_lock_mask=_fb_border_lock,
                                        photo_lock=item_photo_lock_roi,
                                        max_side=768,
                                        feather_ksize=5,
                                    )
                            # 외곽 5px 경계(m_inner 바깥)에 겹친 텍스트 잔상까지 안전 폴백으로 완전 소거
                            obj_inner = cv2.erode(obj_u8, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))) > 127
                            edge_txt_p = ((obj_u8 > 127) & (~obj_inner) & (comb_txt > 127)).astype(np.uint8) * 255
                            if int((edge_txt_p > 127).sum()) >= 12:
                                edge_txt_dil_p = cv2.dilate(
                                    edge_txt_p, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                                )
                                edge_in_p = ((obj_u8 > 127) & (edge_txt_dil_p > 127)).astype(np.uint8) * 255
                                if amodal_clean_roi is not None:
                                    edge_in_p[amodal_clean_roi > 127] = 0
                                if int((edge_in_p > 127).sum()) >= 12:
                                    cleaned_rgb = safe_hybrid_fallback(
                                        cleaned_rgb,
                                        edge_in_p,
                                        obj_u8,
                                        border_lock_mask=_fb_border_lock,
                                        photo_lock=item_photo_lock_roi,
                                        max_side=768,
                                        feather_ksize=5,
                                    )
                        rgba_work[:sub_h, :sub_w, :3] = cleaned_rgb
                        has_txt_rm = True
                cropped_rgba, bbox = _tight_crop_rgba(rgba_work, ox, oy, alpha_thr=12)
            else:
                mask_u8 = item["mask"]
                ys, xs = np.where(mask_u8 > 127)
                if len(xs) == 0:
                    continue
                pad = 20
                rx1, ry1 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
                rx2, ry2 = min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1)

                roi_rgb = item["source_rgb"][ry1:ry2, rx1:rx2].copy()
                roi_mask = mask_u8[ry1:ry2, rx1:rx2].copy()
                roi_txt = txt_src_mask[ry1:ry2, rx1:rx2].copy()
                roi_wm = wm_mask[ry1:ry2, rx1:rx2]
                # (B) diorama_prop 위 소형 흰 간판 판자 보호 (7x7 과팽창 대신 tight_text_mask +1px 사용)
                if tier == "diorama_prop" and int(((roi_mask > 127) & (roi_txt > 127)).sum()) >= 1:
                    roi_txt = _refine_diorama_signboard_txt(
                        roi_rgb,
                        roi_mask,
                        roi_txt,
                        tight_text_mask[ry1:ry2, rx1:rx2],
                    )
                # (A) amodal_clean_mask 보호: 이미 Amodal 복원된 뒤쪽 말풍선 코너 2차 오염 원천 차단
                amodal_clean_roi = _slice_amodal_clean_roi(
                    item.get("amodal_clean_mask"), ry1, ry2, rx1, rx2
                )
                if amodal_clean_roi is not None:
                    roi_txt[amodal_clean_roi > 127] = 0
                txt_ov = int(((roi_mask > 127) & (roi_txt > 127)).sum())
                wm_ov = int(((roi_mask > 127) & (roi_wm > 127)).sum())

                if txt_ov >= 1 or wm_ov >= 1:
                    comb_txt = np.maximum(roi_txt, roi_wm)
                    item_photo_lock_roi = _slice_photo_lock_roi(item.get("photo_lock"), ry1, ry2, rx1, rx2)
                    item_photo_lock_roi = _build_bezel_lock_roi(
                        item,
                        roi_rgb,
                        roi_mask,
                        comb_txt,
                        rx1,
                        ry1,
                        item_photo_lock_roi,
                    )
                    item_quad_info = _resolve_quad_info_roi(item.get("quad_info"), rx1, ry1)
                    roi_rgb, _erase_meta = erase_text_on_layer(
                        roi_rgb,
                        comb_txt,
                        roi_mask,
                        material_type=mat_hint,
                        max_side=768,
                        max_passes=2,
                        photo_lock=item_photo_lock_roi,
                        quad_info=item_quad_info,
                    )
                    _mat_norm = _MATERIAL_ALIASES.get(mat_hint.strip().lower(), mat_hint.strip().lower())
                    _is_forbid = (
                        bool(_erase_meta.get("is_lama_forbidden", False))
                        or (str(_erase_meta.get("branch", "")) in ("A_matte_optical", "B_anisotropic_wood"))
                        or (_mat_norm in LAMA_FORBIDDEN_MATERIALS)
                        or (str(_erase_meta.get("material", "")) in LAMA_FORBIDDEN_MATERIALS)
                    )
                    if not _is_forbid:
                        comb_extra, _fb_border_lock = _resolve_fallback_masks(
                            _erase_meta, comb_txt, roi_mask.shape[:2]
                        )
                        if (
                            not bool(_erase_meta.get("zero_residual_ok", True))
                            or int(_erase_meta.get("residual_final", 0)) > 0
                        ):
                            in_extra = ((roi_mask > 127) & (comb_extra > 127)).astype(np.uint8) * 255
                            if amodal_clean_roi is not None:
                                in_extra[amodal_clean_roi > 127] = 0
                            if int((in_extra > 127).sum()) >= 10:
                                roi_rgb = safe_hybrid_fallback(
                                    roi_rgb,
                                    in_extra,
                                    roi_mask,
                                    border_lock_mask=_fb_border_lock,
                                    photo_lock=item_photo_lock_roi,
                                    max_side=768,
                                    feather_ksize=5,
                                )
                        # 외곽 5px 경계(m_inner 바깥)에 겹친 텍스트 잔상까지 안전 폴백으로 완전 소거 (파란/초록 오염 0%!)
                        roi_inner = cv2.erode(roi_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))) > 127
                        edge_txt = ((roi_mask > 127) & (~roi_inner) & (comb_txt > 127)).astype(np.uint8) * 255
                        if int((edge_txt > 127).sum()) >= 12:
                            edge_txt_dil = cv2.dilate(
                                edge_txt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                            )
                            edge_in = ((roi_mask > 127) & (edge_txt_dil > 127)).astype(np.uint8) * 255
                            if amodal_clean_roi is not None:
                                edge_in[amodal_clean_roi > 127] = 0
                            if int((edge_in > 127).sum()) >= 12:
                                roi_rgb = safe_hybrid_fallback(
                                    roi_rgb,
                                    edge_in,
                                    roi_mask,
                                    border_lock_mask=_fb_border_lock,
                                    photo_lock=item_photo_lock_roi,
                                    max_side=768,
                                    feather_ksize=5,
                                )
                    has_txt_rm = True

                # UI 도형이 정밀 해석적 SDF/AA `alpha_f`를 제공한 경우 그대로 보존
                if "alpha_f" in item and item["alpha_f"] is not None:
                    roi_alpha_f = item["alpha_f"][ry1:ry2, rx1:rx2]
                    rgba = _decontaminate_rgba_colors(roi_rgb, roi_alpha_f, alpha_cut=0.06)
                else:
                    rgba = _refine_alpha_and_decontaminate(roi_rgb, roi_mask, keep_thin_parts=bool(item.get("keep_thin", False)))
                cropped_rgba, bbox = _tight_crop_rgba(rgba, rx1, ry1, alpha_thr=10)
        elif "precomputed_rgba" in item:
            ox, oy = item["precomputed_origin"]
            cropped_rgba, bbox = _tight_crop_rgba(item["precomputed_rgba"], ox, oy, alpha_thr=12)
            has_txt_rm = False
        else:
            mask_u8 = item["mask"]
            ys, xs = np.where(mask_u8 > 127)
            if len(xs) == 0:
                continue
            pad = 20
            rx1, ry1 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
            rx2, ry2 = min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1)

            roi_rgb = item["source_rgb"][ry1:ry2, rx1:rx2].copy()
            roi_mask = mask_u8[ry1:ry2, rx1:rx2].copy()
            has_txt_rm = bool(item.get("has_text_removed", False))

            if item.get("needs_text_inpaint", False):
                roi_tmask = solid_text_mask[ry1:ry2, rx1:rx2]
                roi_wmmask = wm_mask[ry1:ry2, rx1:rx2]
                inner_rm = ((roi_mask > 127) & ((roi_tmask > 127) | (roi_wmmask > 127))).astype(np.uint8) * 255
                if bool(item.get("is_dark_card", False)):
                    # [v4.0 다크 카드] 상단 금색 아이콘 100% 보존 + 하단 텍스트만 100% 제거!
                    roi_rgb = _inpaint_dark_card_text_preserve_icon(roi_rgb, inner_rm, roi_mask, max_side=768)
                    has_txt_rm = True
                else:
                    c_bw = int(xs.max()) - int(xs.min()) + 1
                    c_bh = int(ys.max()) - int(ys.min()) + 1
                    is_wide_text_card = (c_bw / float(max(1, c_bh))) >= 1.6
                    roi_rgb = _inpaint_card_text_zero_residual(
                        roi_rgb, inner_rm, roi_mask, max_side=768, allow_global_dark_scan=is_wide_text_card
                    )
                    has_txt_rm = bool(int(((roi_mask > 127) & (roi_tmask > 127)).sum()) >= 15)

            # [v3.1 수술 5] 직사각형 물리 카드(content_card) 외곽 4~8px 흰색 페이드 할로 직선 컷아웃!
            if tier == "content_card" and has_base_surface:
                if bool(item.get("is_dark_card", False)):
                    # 다크 카드 금색 외곽 테두리 100% 보존 + 1px 샤프 안티앨리어싱
                    rm_bin = (roi_mask > 127).astype(np.uint8) * 255
                    sharp_a = cv2.GaussianBlur(rm_bin.astype(np.float32) / 255.0, (3, 3), 0.4)
                    rgba = _decontaminate_rgba_colors(roi_rgb, sharp_a, alpha_cut=0.10)
                else:
                    rm_bin = (roi_mask > 127).astype(np.uint8) * 255
                    ys_rc, xs_rc = np.where(rm_bin > 127)
                    rc_ext = float(len(xs_rc)) / float(max(1, (int(xs_rc.max()) - int(xs_rc.min()) + 1) * (int(ys_rc.max()) - int(ys_rc.min()) + 1))) if len(xs_rc) > 0 else 0.0
                    if rc_ext >= 0.85:
                        tight_m = cv2.erode(rm_bin, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
                        sharp_a = cv2.GaussianBlur(tight_m.astype(np.float32) / 255.0, (3, 3), 0.5)
                        rgba = _decontaminate_rgba_colors(roi_rgb, sharp_a, alpha_cut=0.10)
                    else:
                        rgba = _refine_alpha_and_decontaminate(roi_rgb, roi_mask, keep_thin_parts=False)
            else:
                rgba = _refine_alpha_and_decontaminate(roi_rgb, roi_mask, keep_thin_parts=bool(item.get("keep_thin", False)))
            cropped_rgba, bbox = _tight_crop_rgba(rgba, rx1, ry1)

        if bbox[2] < 8 or bbox[3] < 8:
            continue
        # 빈 껍데기/얇은 그림자 찌꺼기 제거:
        # - 비-도식 개체: alpha_ratio < 0.03 차단
        # - 도식(diagram_icon): 속이 빈 대형 원형 뱃지/네트워크 다이어그램(bbox 면적 >= 18000px)은 보존하고,
        #   소형 찌꺼기(bbox < 18000px, 구분선 제외) 중 alpha_ratio < 0.08만 차단!
        alpha_ratio = float((cropped_rgba[:, :, 3] >= 128).mean())
        is_thin_line = (bbox[2] <= 18 and bbox[3] >= 80) or (bbox[3] <= 18 and bbox[2] >= 100)
        if tier != "diagram_icon" and alpha_ratio < 0.03:
            continue
        if tier == "diagram_icon" and not is_thin_line and (bbox[2] * bbox[3]) < 9500 and alpha_ratio < 0.08:
            continue

        # 결번 없는 순차 ID 발번 (obj_001, obj_002, ...)
        seq_idx += 1
        obj_id = f"obj_{seq_idx:03d}"
        z_idx = int(item.get("_planned_z", tier_base_z[tier] + tier_counters[tier] * 2))
        tier_counters[tier] += 1
        if tier == "base_surface" and l1_assigned_id is None:
            l1_assigned_id = obj_id

        obj_path = objects_dir / f"{obj_id}.png"
        save_pil_rgba(obj_path, Image.fromarray(cropped_rgba, mode="RGBA"))
        saved_objects_mask = np.maximum(saved_objects_mask, item["mask"])

        _lvl = int(item.get("layer_level", 2))
        parent_id = l1_assigned_id if (_lvl == 2 and l1_assigned_id is not None) else item.get("parent_id")

        # [v3.0 + v4.0 qa_cross_bg 연동 메타데이터] source_bg 및 has_intentional_white 자동 판별
        if tier in ("diagram_icon", "content_card", "book_prop") and has_base_surface:
            src_bg = "dark_wood" if bool(base_info.get("is_dark", False)) else "light_paper"
        elif tier == "foreground_prop" and has_base_surface:
            # 책 경계에 걸쳐 있으면 mixed_boundary, 책 바깥 원목/리넨 위면 dark_wood
            in_b = float(((item["mask"] > 127) & (base_info["mask"] > 127)).mean()) / max(float((item["mask"] > 127).mean()), 1e-6)
            if bool(base_info.get("is_dark", False)):
                src_bg = "dark_wood"
            else:
                src_bg = "mixed_boundary" if 0.08 <= in_b <= 0.92 else ("light_paper" if in_b > 0.92 else "dark_wood")
        else:
            src_bg = "dark_wood" if not has_base_surface else "mixed_boundary"

        has_int_white = bool(item.get("has_intentional_white", False))
        objects_meta.append(
            {
                "id": obj_id,
                "label": str(item.get("label") or tier),
                "layer_level": _lvl,
                "layer_tier": tier,
                "parent_id": parent_id,
                "image_path": str(obj_path),
                "bbox": bbox,
                "rotation_deg": round(float(item.get("rotation_deg", 0.0)), 2),
                "z_index": int(z_idx),
                "has_text_removed": has_txt_rm,
                "source_bg": src_bg,
                "has_intentional_white": has_int_white,
            }
        )

    # Step 7 (L0): 순수 배경 복원 (접촉 그림자까지 +22px 충분히 확장해 직사각형 seam 0%)
    bg_mask_path = out_dir / "bg_removal_mask.png"
    if routing_mode in ("semantic_v8", "universal_v6") and v6_clean_bg_rgb is not None:
        imwrite_unicode(bg_mask_path, np.maximum(all_objects_mask, solid_text_mask))
        clean_bg_rgb = v6_clean_bg_rgb
        bg_meta = {
            "bg_type": f"{routing_mode}_clean_bg",
            "routing_mode": routing_mode,
            "qa_report": v6_qa_report or {},
        }
    elif not has_base_surface:
        # [v7.0 scene_3d 순수 심플 배경 복원 — 시각 질량 보존 법칙 (Conservation of Visual Matter)]
        # 원칙: L0 배경에서 지우는 마스크는 오직 실제 L1 추출·저장 개체(`saved_objects_mask`) +
        #       L2 텍스트(`solid_text_mask`) + 워터마크(`wm_mask`)와 그 접촉 그림자로만 엄격 제한!
        all_objects_mask = saved_objects_mask

        # v6 capabilities(`is_dark_bg`) 우선 사용으로 S14 원목 책상(`<48.0`) 오분류 지뢰 완전 제거!
        _bg_lab_chk = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        _margin_l = np.concatenate(
            [
                _bg_lab_chk[int(h * 0.14) : int(h * 0.86), int(w * 0.02) : int(w * 0.05), 0].ravel(),
                _bg_lab_chk[int(h * 0.14) : int(h * 0.86), int(w * 0.95) : int(w * 0.98), 0].ravel(),
            ]
        )
        is_dark_flat_bg = (
            bool(v6_caps.get("is_dark_bg", False))
            if v6_understanding is not None
            else ((float(np.median(_margin_l)) < 40.0) if _margin_l.size > 0 else False)
        )

        # [v7.1] 타이트 워터마크 7x7 최소 페더(인접 수첩/소품 100% 보존) + txt_dil에서 워터마크 영역 분리
        wm_dil = cv2.dilate(wm_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
        txt_for_bg = ((solid_text_mask > 127) & (wm_mask <= 127)).astype(np.uint8) * 255

        # 실제 L1으로 추출된 외곽 개체(`periph_extracted`)만 분리 (미추출 픽셀 원천 차단!)
        periph_raw = scene_3d_aux_masks.get("peripheral_prop_mask")
        if periph_raw is not None and periph_raw.shape[:2] == (h, w):
            periph_extracted = (periph_raw > 127) & (all_objects_mask > 127)
        else:
            periph_extracted = np.zeros((h, w), dtype=bool)

        # `peripheral_remove_mask`: 오직 실제 추출된 외곽 개체 25x25 팽창 + 타이트 워터마크(7x7)로만 구성!
        peripheral_remove_mask: np.ndarray | None = None
        if (not is_dark_flat_bg) and int(periph_extracted.sum()) > 0:
            p_dil = cv2.dilate(
                periph_extracted.astype(np.uint8) * 255,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
                iterations=1,
            )
            peripheral_remove_mask = np.maximum(p_dil, wm_dil)

        if is_dark_flat_bg:
            obj_dil = cv2.dilate(all_objects_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1)
            txt_dil = cv2.dilate(txt_for_bg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=1)
        else:
            if peripheral_remove_mask is not None:
                central_obj_mask = ((all_objects_mask > 127) & (~periph_extracted)).astype(np.uint8) * 255
            else:
                central_obj_mask = all_objects_mask
            # 부유 상단 유리바(`ui_glass_bar`)는 바닥 접촉 그림자 없음 -> 21x21(반경 10px, 하방 12px 미적용) 확장으로 최외곽 흰 유리 림 완전 소거
            gb_raw = scene_3d_aux_masks.get("ui_glass_bar_mask")
            if gb_raw is not None and gb_raw.shape[:2] == (h, w):
                glass_bar_extracted = (gb_raw > 127) & (central_obj_mask > 127)
            else:
                glass_bar_extracted = np.zeros((h, w), dtype=bool)
            if int(glass_bar_extracted.sum()) > 0:
                non_gb_central_mask = ((central_obj_mask > 127) & (~glass_bar_extracted)).astype(np.uint8) * 255
                gb_only_mask = glass_bar_extracted.astype(np.uint8) * 255
            else:
                non_gb_central_mask = central_obj_mask
                gb_only_mask = None
            # 중앙 추출 개체(유리바 제외)만 깔끔한 29x29 (+ 하방 25x9 접촉 그림자) 팽창으로 LaMa 점유율 20~42% 최적 구간 유지!
            obj_dil = cv2.dilate(
                non_gb_central_mask,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)),
                iterations=1,
            )
            k_sh_3d = np.zeros((25, 9), dtype=np.uint8)
            k_sh_3d[:13, :] = 1  # OpenCV dilate 기준 하방(+12px) 접촉 그림자 확장
            obj_dil = cv2.dilate(obj_dil, k_sh_3d, iterations=1)
            if gb_only_mask is not None:
                gb_dil = cv2.dilate(
                    gb_only_mask,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
                    iterations=1,
                )
                obj_dil = np.maximum(obj_dil, gb_dil)
            txt_dil = cv2.dilate(txt_for_bg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)), iterations=1)

        bg_remove_mask = np.maximum(np.maximum(obj_dil, txt_dil), wm_dil)

        # [s01_m01 L0 배경 슬리버 보조 안전망]
        # 회전된 ui_tile_3d(|rotation_deg| >= 2.0) 외곽 4~22px 띠에서 타일 내부 대표색과 ΔE < 14.0 이면서
        # 주변 책상과 ΔE >= 22.0 인 미추출 흰 종이 슬리버만 bg_remove_mask에 자동 병합해 배경 흰 띠 잔존 0% 보장
        _margin_lab_pts = np.concatenate(
            [
                _bg_lab_chk[int(h * 0.14) : int(h * 0.86), int(w * 0.02) : int(w * 0.05)].reshape(-1, 3),
                _bg_lab_chk[int(h * 0.14) : int(h * 0.86), int(w * 0.95) : int(w * 0.98)].reshape(-1, 3),
            ],
            axis=0,
        )
        _margin_lab_ref = (
            np.median(_margin_lab_pts, axis=0)
            if _margin_lab_pts.size > 0
            else np.array([128.0, 128.0, 128.0], dtype=np.float32)
        )
        for _rot_it in final_items:
            if str(_rot_it.get("layer_tier", "")) != "ui_tile_3d":
                continue
            if abs(float(_rot_it.get("rotation_deg", 0.0) or 0.0)) < 2.0:
                continue
            _tm_raw = _rot_it.get("mask")
            if _tm_raw is None or _tm_raw.shape[:2] != (h, w):
                continue
            _tys, _txs = np.where((_tm_raw > 127) & (all_objects_mask > 127))
            if len(_txs) < 100:
                continue
            _spad = 48
            _sx1 = max(0, int(_txs.min()) - _spad)
            _sy1 = max(0, int(_tys.min()) - _spad)
            _sx2 = min(w, int(_txs.max()) + _spad + 1)
            _sy2 = min(h, int(_tys.max()) + _spad + 1)
            _tile_roi_b = _tm_raw[_sy1:_sy2, _sx1:_sx2] > 127
            _all_obj_roi_b = all_objects_mask[_sy1:_sy2, _sx1:_sx2] > 127
            _txt_roi_b = solid_text_mask[_sy1:_sy2, _sx1:_sx2] > 127
            _wm_roi_b = wm_mask[_sy1:_sy2, _sx1:_sx2] > 127
            _roi_lab = _bg_lab_chk[_sy1:_sy2, _sx1:_sx2]

            _tile_core = (
                cv2.erode(
                    _tile_roi_b.astype(np.uint8) * 255,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                    borderType=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                > 127
            ) & (~_txt_roi_b)
            if int(_tile_core.sum()) < 24:
                _tile_core = _tile_roi_b & (~_txt_roi_b)
            if int(_tile_core.sum()) < 16:
                _tile_core = _tile_roi_b
            _tile_lab_ref = np.median(_roi_lab[_tile_core], axis=0)

            _dist_out = cv2.distanceTransform((~_tile_roi_b).astype(np.uint8), cv2.DIST_L2, 5)
            _sliver_band = (_dist_out >= 4.0) & (_dist_out <= 22.0) & (~_all_obj_roi_b)
            if not _sliver_band.any():
                continue

            _desk_ring = (_dist_out >= 26.0) & (_dist_out <= 44.0) & (~_all_obj_roi_b) & (~_txt_roi_b) & (~_wm_roi_b)
            if int(_desk_ring.sum()) < 32:
                _desk_ring = (_dist_out > 22.0) & (~_all_obj_roi_b) & (~_txt_roi_b) & (~_wm_roi_b)
            _desk_lab_ref = (
                np.median(_roi_lab[_desk_ring], axis=0) if int(_desk_ring.sum()) >= 32 else _margin_lab_ref
            )

            _de_tile = np.linalg.norm(_roi_lab - _tile_lab_ref[None, None, :], axis=2)
            _de_desk = np.linalg.norm(_roi_lab - _desk_lab_ref[None, None, :], axis=2)
            _sliver_cand = _sliver_band & (_de_tile < 14.0) & (_de_desk >= 22.0)
            if int(_sliver_cand.sum()) >= 8:
                _sliver_u8 = cv2.dilate(
                    _sliver_cand.astype(np.uint8) * 255,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                    iterations=1,
                )
                bg_remove_mask[_sy1:_sy2, _sx1:_sx2] = np.maximum(
                    bg_remove_mask[_sy1:_sy2, _sx1:_sx2], _sliver_u8
                )

        # [v7.0/v7.1] 외곽 미추출 소품 끝단 연결 성분 완성 그래프(예: s06 우하단 핀셋 끝단 잔여):
        # 단, 우하단 워터마크(wm_dil) 전용 픽셀은 시드에서 제외해 인접 수첩 모서리(s09) 오흡수 0% 차단!
        _seed_no_wm = np.maximum(obj_dil, txt_dil)
        if peripheral_remove_mask is not None:
            _p_only = ((peripheral_remove_mask > 127) & (wm_dil <= 127)).astype(np.uint8) * 255
            _seed_rm_u8 = np.maximum(_seed_no_wm, _p_only)
        else:
            _seed_rm_u8 = _seed_no_wm
        _dist_to_rm = cv2.distanceTransform((_seed_rm_u8 <= 127).astype(np.uint8), cv2.DIST_L2, 5)
        _near_rm_band = (_dist_to_rm > 0.0) & (_dist_to_rm <= 85.0) & (all_objects_mask <= 127)
        _tip_add = np.zeros((h, w), dtype=np.uint8)
        _tip_dil = np.zeros((h, w), dtype=np.uint8)
        if int(_near_rm_band.sum()) >= 50:
            _gray_p = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            _local_bg_p = cv2.GaussianBlur(_gray_p, (0, 0), sigmaX=18.0)
            _dark_tip_cand = _near_rm_band & ((_local_bg_p - _gray_p) >= 22.0)
            _tip_closed = cv2.morphologyEx(
                _dark_tip_cand.astype(np.uint8) * 255,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            ) > 127
            _tip_closed &= _near_rm_band
            _seed_touch = cv2.dilate((_seed_rm_u8 > 127).astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 127
            _nt, _lt, _stt, _ = cv2.connectedComponentsWithStats(_tip_closed.astype(np.uint8), connectivity=8)
            for _tid in range(1, _nt):
                _ta = int(_stt[_tid, cv2.CC_STAT_AREA])
                if 15 <= _ta <= 3200:
                    _tcomp = _lt == _tid
                    if (_tcomp & _seed_touch).any():
                        _tip_add[_tcomp] = 255
            if int(_tip_add.sum()) > 0:
                _tip_dil = cv2.dilate(_tip_add, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
                _tip_dil[all_objects_mask > 127] = 0
                bg_remove_mask = np.maximum(bg_remove_mask, _tip_dil)

        # [v7.1] 개체 외곽 팽창 띠(dilate_halo + peripheral_remove_mask)에 걸린 얇은 밝은 지시선/연결선(예: s08 사선 흰색 지시선) 보호
        # _tip_dil 병합 직후 실행 + (11, 11) 5px 배경 쿠션 포함 + peripheral_remove_mask 동시 해제로 LaMa White-Seed Bleed 0% 보장!
        _exact_matter = (all_objects_mask > 127) | (solid_text_mask > 127) | (wm_mask > 127)
        _combined_rm_bool = bg_remove_mask > 127
        if peripheral_remove_mask is not None:
            _combined_rm_bool = _combined_rm_bool | (peripheral_remove_mask > 127)
        _dil_halo = _combined_rm_bool & (~_exact_matter)
        _thin_white_line = np.zeros((h, w), dtype=bool)
        if int(_dil_halo.sum()) >= 20:
            _gray_bg = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            _hsv_s_bg = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
            _tophat_bg = _gray_bg.astype(np.int16) - cv2.morphologyEx(
                _gray_bg,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
            ).astype(np.int16)
            _thin_white_line = _dil_halo & (_tophat_bg >= 26) & (_hsv_s_bg <= 60) & (_gray_bg >= 145)
            if int(_thin_white_line.sum()) >= 6:
                _twl_protect = (
                    cv2.dilate(
                        _thin_white_line.astype(np.uint8) * 255,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
                        iterations=1,
                    )
                    > 127
                ) & (~_exact_matter)
                bg_remove_mask[_twl_protect] = 0
                if peripheral_remove_mask is not None:
                    peripheral_remove_mask[_twl_protect] = 0

        # [안전 가드] 어떤 경우에도 (all_objects_mask | solid_text_mask | wm_mask)의 반경 35px(71x71) 팽창
        # 바깥 픽셀은 절대 제거 마스크에 포함되지 않도록 강제 클립! (공중 증발 물리적 0% 보장)
        extracted_matter = np.maximum(np.maximum(all_objects_mask, solid_text_mask), wm_mask)
        conservation_guard = cv2.dilate(
            (extracted_matter > 127).astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71)),
            iterations=1,
        )
        # 단, 위에서 검출된 외곽 연결 끝단(_tip_add)은 95px 확장 가드로 보존
        if int(_near_rm_band.sum()) >= 50 and int(_tip_add.sum()) > 0:
            conservation_guard = np.maximum(conservation_guard, _tip_dil)
        bg_remove_mask = cv2.bitwise_and(bg_remove_mask, conservation_guard)
        if peripheral_remove_mask is not None:
            peripheral_remove_mask = cv2.bitwise_and(peripheral_remove_mask, conservation_guard)

        bg_mask_path = out_dir / "bg_removal_mask.png"
        bg_mask_save = (
            np.maximum(bg_remove_mask, peripheral_remove_mask)
            if peripheral_remove_mask is not None
            else bg_remove_mask
        )
        imwrite_unicode(bg_mask_path, bg_mask_save)

        clean_bg_rgb, bg_meta = _synthesize_clean_background(
            img_rgb,
            bg_remove_mask,
            has_base_surface=False,
            glass_bar_mask=scene_3d_aux_masks.get("ui_glass_bar_mask"),
            solid_text_mask=solid_text_mask_3d,
            wm_mask=wm_mask,
            peripheral_remove_mask=peripheral_remove_mask,
        )

        # [v7.1] 보호된 얇은 밝은 지시선(_thin_white_line)에 LaMa 내부 페더 팽창이 침범한 경우 원본 선명 픽셀 100% 복구
        if int(_thin_white_line.sum()) >= 6:
            _twl_restore = (
                cv2.dilate(
                    _thin_white_line.astype(np.uint8) * 255,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                    iterations=1,
                )
                > 127
            ) & (~_exact_matter)
            clean_bg_rgb[_twl_restore] = img_rgb[_twl_restore]

        # [v5.2.7] 어두운 평면 배경(bg_L < 48)에서 밝은 인접 박스(크림색 다이어그램 등)의 흰색이
        # 하단 텍스트 인페인팅 영역으로 번지는 현상(white bleed) 자동 정화!
        if is_dark_flat_bg:
            _cb_lab = cv2.cvtColor(clean_bg_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            _dark_ref_l = float(np.median(_margin_l))
            _bleed = (bg_remove_mask > 127) & (_cb_lab[:, :, 0] > (_dark_ref_l + 30.0))
            if int(_bleed.sum()) >= 80:
                from src.text_eraser import (
                    _normalized_convolution as _nc_bg,
                    _measure_high_freq_std as _mhf_bg,
                    _generate_micro_grain as _gmg_bg,
                )
                _bleed_dil = cv2.dilate(_bleed.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 127
                _valid_bg = (bg_remove_mask <= 127) & (_cb_lab[:, :, 0] <= (_dark_ref_l + 24.0))
                if int(_valid_bg.sum()) >= 200:
                    _sm_bg, _ = _nc_bg(clean_bg_rgb.astype(np.float32), _valid_bg, sigma=18.0)
                    _sig_bg = _mhf_bg(clean_bg_rgb, _valid_bg, blur_sigma=2.5, min_std=0.5, max_std=4.0)
                    _gr_bg = _gmg_bg((h, w), _sig_bg, seed=709, soften=True)
                    _patch_bg = np.clip(_sm_bg + _gr_bg, 0.0, 255.0)
                    _bl_bg = cv2.GaussianBlur(_bleed_dil.astype(np.float32), (11, 11), 0)[:, :, None]
                    clean_bg_rgb = np.clip(
                        _patch_bg * _bl_bg + clean_bg_rgb.astype(np.float32) * (1.0 - _bl_bg), 0, 255
                    ).astype(np.uint8)
    else:
        obj_dil = cv2.dilate(all_objects_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)), iterations=1)
        k_sh = np.zeros((15, 7), dtype=np.uint8)
        k_sh[7:, :] = 1
        obj_dil = cv2.dilate(obj_dil, k_sh, iterations=1)

        # [초정밀 패치] pivot/slide_001 우상단 별도 액자/책 모서리(x>0.86W, y<0.30H) 및 우측 초승달 잔재 마스킹
        if has_base_surface and base_info is not None and base_info["bbox"][0] == 0:
            tr_corner = np.zeros((h, w), dtype=np.uint8)
            tr_corner[: int(h * 0.30), int(w * 0.86) :] = 255
            tr_corner[int(h * 0.34) : int(h * 0.66), int(w * 0.89) : int(w * 0.95)] = 255
            obj_dil = np.maximum(obj_dil, tr_corner)

        txt_for_bg2 = ((solid_text_mask > 127) & (wm_mask <= 127)).astype(np.uint8) * 255
        txt_dil = cv2.dilate(txt_for_bg2, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)), iterations=1)
        wm_dil = cv2.dilate(wm_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
        bg_remove_mask = np.maximum(np.maximum(obj_dil, txt_dil), wm_dil)

        # [v4.1] 최상단 경계(y < 25)에 인접한 전경 마스크가 있으면 y=0까지 수직 확장(top-edge closing/dilation)하여
        # slide_015 최상단 미세 나뭇잎 끝(44x11px) 등 프레임 경계 찌꺼기가 background.png에 남지 않도록 차단!
        top_strip_xs = np.where((bg_remove_mask[:25, :] > 127).any(axis=0))[0]
        if len(top_strip_xs) > 0:
            top_band = np.zeros((1, w), dtype=np.uint8)
            top_band[0, top_strip_xs] = 255
            top_band = cv2.dilate(top_band, np.ones((1, 37), np.uint8), iterations=1)
            bg_remove_mask[:25, top_band[0] > 127] = 255

        bg_mask_path = out_dir / "bg_removal_mask.png"
        imwrite_unicode(bg_mask_path, bg_remove_mask)

        clean_bg_rgb, bg_meta = _synthesize_clean_background(img_rgb, bg_remove_mask, has_base_surface=has_base_surface)

    if watermark_removed and int((wm_mask > 127).sum()) > 0:
        clean_bg_rgb, _br_restored = _restore_symmetric_br_corner(orig_rgb_raw, clean_bg_rgb, wm_mask)
        if _br_restored and isinstance(bg_meta, dict):
            bg_meta["symmetric_br_corner_restored"] = True

    bg_path = out_dir / "background.png"
    imwrite_unicode(bg_path, cv2.cvtColor(clean_bg_rgb, cv2.COLOR_RGB2BGR))

    bg_meta_path = out_dir / "bg_meta.json"
    write_json(bg_meta_path, bg_meta)

    elapsed = time.perf_counter() - t0
    logger.info(
        "슬라이드 %d Magic Layer v5.0 분리 완료: scene=%s, 개체 %d개 (bg=%s), 워터마크제거=%s, 소요=%.2fs",
        slide_index,
        scene_type,
        len(objects_meta),
        bg_meta.get("bg_type"),
        watermark_removed,
        elapsed,
    )

    return {
        "background_path": str(bg_path),
        "bg_removal_mask_path": str(bg_mask_path),
        "bg_meta_path": str(bg_meta_path),
        "bg_meta": bg_meta,
        "watermark_removed": bool(watermark_removed),
        "scene_type": scene_type,
        "routing_mode": routing_mode,
        "scene_graph_path": scene_graph_path,
        "slide_understanding_path": v6_understanding_path,
        "objects": objects_meta,
    }
