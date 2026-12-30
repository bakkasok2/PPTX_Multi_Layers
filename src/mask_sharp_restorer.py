# -*- coding: utf-8 -*-
"""PPTX_MagicLayer v9.6.1 — Node 6: Mask-Only Zero-Outside-Diff Neural Sharpness Restoration Gate.

`mask-only-sharp-restore` 커스텀 스킬과 동일한 불변식을 파이프라인 내부에 직결한다:
- `LaMa` / `ZITS` 복원 직후, 마스크 안쪽의 국소 선명도(Laplacian Variance)가 주변 청정 링 대비
  현저히 낮을 때(`sharp_ratio < 0.72` & 구조/질감 영역)만 100% 로컬 `RealESRGAN_x2plus` (`spandrel`)로
  마스크 안쪽만 선명 복원한다.
- 마스크 바깥 픽셀은 단 1개도 변경되지 않음(`outside_max_diff == 0`)을 보장한다.
- `spandrel` 또는 로컬 가중치가 없는 환경에서는 조용히 no-op 폴백해 호환성을 100% 유지한다.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
_ESRGAN_MODEL = None
_ESRGAN_FAILED = False


def _get_local_esrgan():
    global _ESRGAN_MODEL, _ESRGAN_FAILED
    if _ESRGAN_MODEL is not None:
        return _ESRGAN_MODEL
    if _ESRGAN_FAILED:
        return None
    try:
        import torch
        from spandrel import ModelLoader

        w_path = _MODELS_DIR / "RealESRGAN_x2plus.pth"
        if not w_path.exists() or w_path.stat().st_size < 1_000_000:
            _ESRGAN_FAILED = True
            return None
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _ESRGAN_MODEL = ModelLoader().load_from_file(w_path).to(dev).eval()
        logger.info("[v9.6.1 Node 6] Loaded local RealESRGAN_x2plus on %s", dev)
        return _ESRGAN_MODEL
    except Exception as exc:
        _ESRGAN_FAILED = True
        logger.debug("[v9.6.1 Node 6] Local RealESRGAN unavailable: %s", exc)
        return None


def sharpen_mask_only_if_blurry(
    orig_rgb: np.ndarray,
    restored_rgb: np.ndarray,
    fill_b: np.ndarray,
    *,
    editable_b: Optional[np.ndarray] = None,
    graphic_lock_b: Optional[np.ndarray] = None,
    sharp_ratio_thr: float = 0.72,
    blend: float = 0.75,
) -> tuple[np.ndarray, bool]:
    """Node 6: 마스크 안쪽만 선명도 감시 → 흐림 탐지 시 로컬 RealESRGAN_x2plus로 바깥 차이 0 복원."""
    h, w = restored_rgb.shape[:2]
    edit_b = editable_b if (editable_b is not None and editable_b.shape == (h, w)) else np.ones((h, w), dtype=bool)
    g_lock = graphic_lock_b if (graphic_lock_b is not None and graphic_lock_b.shape == (h, w)) else np.zeros((h, w), dtype=bool)
    active = fill_b.astype(bool) & edit_b & (~g_lock)
    if int(active.sum()) < 64:
        return restored_rgb, False

    ring = (
        cv2.dilate(active.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 127
    ) & (~active) & edit_b & (~g_lock)
    if int(ring.sum()) < 64:
        return restored_rgb, False

    # Measure Laplacian sharpness strictly inside `active` vs clean exterior `ring`
    g_res = cv2.cvtColor(restored_rgb, cv2.COLOR_RGB2GRAY)
    lap_map = cv2.Laplacian(g_res, cv2.CV_64F)
    lap_in = float(np.var(lap_map[active]))
    lap_ref = float(np.var(lap_map[ring]))

    # Skip uniform smooth surfaces (lap_ref < 60) or already razor-sharp restorations
    if lap_ref < 60.0 or lap_in >= lap_ref * sharp_ratio_thr:
        return restored_rgb, False

    model = _get_local_esrgan()
    if model is None:
        return restored_rgb, False

    import torch

    ys, xs = np.where(active)
    pad = 24
    x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x1, y1 = min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1)
    crop = restored_rgb[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    ph, pw = (8 - ch % 8) % 8, (8 - cw % 8) % 8
    pad_rgb = cv2.copyMakeBorder(crop, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)

    with torch.inference_mode():
        dev = getattr(model, "device", torch.device("cpu"))
        t = torch.from_numpy(pad_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
        y = model(t).squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    y_u8 = np.clip(y * 255.0, 0, 255).astype(np.uint8)
    sc = int(getattr(model, "scale", 2))
    y_crop = y_u8[: ch * sc, : cw * sc]
    if sc != 1:
        y_crop = cv2.resize(y_crop, (cw, ch), interpolation=cv2.INTER_LANCZOS4)

    sub_m = active[y0:y1, x0:x1]
    dt_in = cv2.distanceTransform(sub_m.astype(np.uint8), cv2.DIST_L2, 3)
    w_in = np.clip(dt_in / 2.0, 0.35, 1.0) * float(np.clip(blend, 0.0, 1.0))
    w_in[~sub_m] = 0.0

    out = restored_rgb.copy()
    blended = np.clip(
        y_crop.astype(np.float32) * w_in[:, :, None] + crop.astype(np.float32) * (1.0 - w_in[:, :, None]),
        0,
        255,
    ).astype(np.uint8)
    out[y0:y1, x0:x1][sub_m] = blended[sub_m]
    # Hard Zero-Outside-Diff Guarantee
    out[~active] = restored_rgb[~active]
    return out, True
