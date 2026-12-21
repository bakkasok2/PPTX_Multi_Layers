"""공통 유틸리티: Windows 한글/특수문자 경로 안전 이미지 I/O 및 경로 관리."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
FONTS_DIR = PROJECT_ROOT / "fonts"
WORKSPACE_DIR = PROJECT_ROOT / "workspace" / "jobs"

for _d in (MODELS_DIR, FONTS_DIR, WORKSPACE_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def imread_unicode(path: str | os.PathLike, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Windows 한글 및 특수문자(▶ 등) 경로에서도 깨지지 않는 cv2 이미지 로드."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"이미지 파일을 찾을 수 없습니다: {p}")
    buf = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(buf, flags)
    if img is None:
        raise ValueError(f"이미지 디코딩 실패: {p}")
    return img


def imwrite_unicode(path: str | os.PathLike, img: np.ndarray, ext: str | None = None) -> str:
    """Windows 한글 및 특수문자 경로에서도 안전하게 cv2 이미지를 저장."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    suffix = ext or p.suffix or ".png"
    if not suffix.startswith("."):
        suffix = "." + suffix
    ok, encoded = cv2.imencode(suffix, img)
    if not ok:
        raise ValueError(f"이미지 인코딩 실패: {p}")
    encoded.tofile(str(p))
    return str(p)


def save_pil_rgba(path: str | os.PathLike, pil_img: Image.Image) -> str:
    """PIL 이미지를 RGBA PNG로 안전 저장."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pil_img.convert("RGBA").save(str(p), format="PNG")
    return str(p)


def read_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | os.PathLike, data: Any) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return str(p)
