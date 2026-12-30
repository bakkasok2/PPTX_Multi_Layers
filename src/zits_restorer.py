# -*- coding: utf-8 -*-
"""PPTX_MagicLayer v9.6.0 — Local Zero-API ZITS Structural-Prior Sharp Inpainter.

IOPaint의 ZITS (Incremental Transformer on Structural Priors: Wireframe + Edge + Inpaint)
TorchScript 모델을 100% 로컬 CPU에서 무API·무충돌(diffusers 미의존)로 구동한다.

특화 영역:
- 아르데코 방사선·금색 테두리·원형/육각 프레임·당초문양·기하 직선·곡선 메탈릭 표면
- 기존 LaMa/평활 복원이 흐리게 뭉개거나 황금 안개를 번지게 하던 구조적 배경을
  선(Wireframe) + 윤곽(Edge) 선행 복원 후 텍스처를 채워 넣어 블러 없이 선명하게 복원한다.
"""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)

_ZITS_SINGLETON = None
_ZITS_LOAD_FAILED = False


def get_zits_model():
    """IOPaint ZITS TorchScript 싱글톤을 lazy-load한다 (diffusers 미설치 환경 완벽 호환)."""
    global _ZITS_SINGLETON, _ZITS_LOAD_FAILED
    if _ZITS_SINGLETON is not None:
        return _ZITS_SINGLETON
    if _ZITS_LOAD_FAILED:
        return None
    try:
        import iopaint
        import torch

        # Prevent iopaint.model.__init__ from eagerly importing diffusers-dependent SD/AnyText models
        if "iopaint.model" not in sys.modules:
            iopaint_model_dir = Path(iopaint.__file__).parent / "model"
            pkg = types.ModuleType("iopaint.model")
            pkg.__path__ = [str(iopaint_model_dir)]
            sys.modules["iopaint.model"] = pkg
        if "iopaint.model.utils" not in sys.modules:
            utils_stub = types.ModuleType("iopaint.model.utils")
            utils_stub.get_scheduler = lambda *a, **kw: None
            sys.modules["iopaint.model.utils"] = utils_stub

        from iopaint.model.zits import ZITS

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _ZITS_SINGLETON = ZITS(device=dev)
        logger.info("[v9.6 ZITS] Loaded ZITS Structural-Prior Transformer on %s", dev)
        return _ZITS_SINGLETON
    except Exception as exc:
        _ZITS_LOAD_FAILED = True
        logger.warning("[v9.6 ZITS] Unavailable (fallback to LaMa): %s", exc)
        return None


def run_zits_structural_inpaint(
    roi_rgb: np.ndarray,
    mask_u8: np.ndarray,
    *,
    editable_b: Optional[np.ndarray] = None,
    graphic_lock_b: Optional[np.ndarray] = None,
    max_side: int = 768,
    seed: int = 961,
) -> tuple[np.ndarray, bool]:
    """ZITS 구조 선행 복원 실행 + 경계 격리 + 비-마스크 원본 픽셀 100% 보존 + 선명도 보정.

    Returns:
        (restored_rgb, used_zits_bool)
    """
    h, w = roi_rgb.shape[:2]
    edit_b = editable_b if (editable_b is not None and editable_b.shape == (h, w)) else np.ones((h, w), dtype=bool)
    g_lock = graphic_lock_b if (graphic_lock_b is not None and graphic_lock_b.shape == (h, w)) else np.zeros((h, w), dtype=bool)

    fill_b = (mask_u8 > 127) & edit_b & (~g_lock)
    if int(fill_b.sum()) < 4:
        return roi_rgb.copy(), False

    model = get_zits_model()
    if model is None:
        from src.text_eraser import _call_lama_inpaint

        out = _call_lama_inpaint(roi_rgb, fill_b.astype(np.uint8) * 255, max_side=max_side, feather_ksize=5)
        return out, False

    from iopaint.schema import HDStrategy, InpaintRequest

    # 1) Boundary-Isolated EDT padding outside `editable_b` so outside alien pixels never leak into the object
    in_rgb = roi_rgb
    outside_m = ~edit_b
    clean_in = edit_b & (~fill_b) & (~g_lock)
    if outside_m.any() and int(clean_in.sum()) >= 24:
        in_rgb = roi_rgb.copy()
        _, idx_edt = ndimage.distance_transform_edt(~clean_in, return_indices=True)
        near_rgb = cv2.GaussianBlur(roi_rgb[idx_edt[0], idx_edt[1]], (5, 5), 1.5)
        in_rgb[outside_m] = near_rgb[outside_m]

    # 2) Ensure minimum size >= 256 for ZITS wireframe/edge transformer while keeping 1:1 native detail
    orig_h, orig_w = h, w
    scale = 1.0
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
    if scale < 0.999:
        nw = max(64, int(round(w * scale)))
        nh = max(64, int(round(h * scale)))
        work_rgb = cv2.resize(in_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        work_m = cv2.resize(fill_b.astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_NEAREST)
    else:
        work_rgb = in_rgb
        work_m = fill_b.astype(np.uint8) * 255

    # Pad small crops symmetrically up to at least 256x256 so ZITS wireframe network runs cleanly
    wh, ww = work_rgb.shape[:2]
    pad_b = max(0, 256 - wh)
    pad_r = max(0, 256 - ww)
    if pad_b > 0 or pad_r > 0:
        work_rgb = cv2.copyMakeBorder(work_rgb, 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101)
        work_m = cv2.copyMakeBorder(work_m, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=0)

    cfg = InpaintRequest(hd_strategy=HDStrategy.ORIGINAL)
    try:
        zits_bgr = model(work_rgb, work_m, cfg)
        zits_rgb = cv2.cvtColor(np.clip(zits_bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
        if pad_b > 0 or pad_r > 0:
            zits_rgb = zits_rgb[:wh, :ww]
        if scale < 0.999:
            zits_rgb = cv2.resize(zits_rgb, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
    except Exception as exc:
        logger.warning("[v9.6 ZITS] Forward error (fallback to LaMa): %s", exc)
        from src.text_eraser import _call_lama_inpaint

        out = _call_lama_inpaint(in_rgb, fill_b.astype(np.uint8) * 255, max_side=max_side, feather_ksize=5)
        return out, False

    # 3) Node 6 Local Sharpness / Micro-Grain Calibration + Mask-Only Neural Sharpness Gate (zero outside diff!)
    try:
        from src.local_texture_restorer import refine_inpainted_crispness_nonblock

        zits_rgb = refine_inpainted_crispness_nonblock(
            roi_rgb,
            zits_rgb,
            fill_b.astype(np.uint8) * 255,
            editable_b=edit_b,
            graphic_lock_b=g_lock,
            seed=seed,
        )
    except Exception:
        pass
    try:
        from src.mask_sharp_restorer import sharpen_mask_only_if_blurry

        zits_rgb, _ = sharpen_mask_only_if_blurry(
            roi_rgb,
            zits_rgb,
            fill_b,
            editable_b=edit_b,
            graphic_lock_b=g_lock,
            sharp_ratio_thr=0.72,
            blend=0.75,
        )
    except Exception:
        pass

    # 4) Strict Original-Pixel Conservation (only modify fill_b + 1px AA feather)
    blend = cv2.GaussianBlur(fill_b.astype(np.float32), (3, 3), 0.65)
    blend = np.where(fill_b, np.maximum(blend, 0.95), blend * 0.25)
    blend[~edit_b] = 0.0
    blend[g_lock] = 0.0
    b3 = blend[:, :, None]
    out_rgb = np.clip(zits_rgb.astype(np.float32) * b3 + roi_rgb.astype(np.float32) * (1.0 - b3), 0, 255).astype(np.uint8)
    return out_rgb, True
