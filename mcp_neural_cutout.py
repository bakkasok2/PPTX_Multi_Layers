# -*- coding: utf-8 -*-
"""PPTX Multi Layers v11.0 — 100% Local Zero-API Neural Object Cutout MCP Server.

FastMCP 기반 로컬 무API 개체 분리 MCP 서버:
- `segment_foreground_rmbg14`: BRIA RMBG-1.4 Quantized ONNX(44MB)로 투영 그림자·나무결 없는 정밀 투명 PNG 추출
- `detect_slide_layout_doclayout`: DocLayout-YOLO ONNX(75MB)로 슬라이드 내 그림(figure)·표(table)·제목·본문 영역 검출
- `extract_objects_neural_graph`: RMBG-1.4 + MobileSAM 합의 그래프(Node N0~N2)로 다중 개체 투명 PNG + 좌표 JSON 추출

실행: python mcp_neural_cutout.py
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("neural-object-cutout")

MODEL_DIR = Path(__file__).resolve().parent / "models" / "neural_cutout"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_URLS = {
    "rmbg14_q8.onnx": "https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx",
    "doclayout.onnx": "https://huggingface.co/wybxc/DocLayout-YOLO-DocStructBench-onnx/resolve/main/doclayout_yolo_docstructbench_imgsz1024.onnx",
}
DOC_NAMES = {
    0: "title", 1: "plain_text", 2: "abandon", 3: "figure", 4: "figure_caption",
    5: "table", 6: "table_caption", 7: "table_footnote", 8: "formula", 9: "formula_caption",
}

_SESSIONS: dict[str, ort.InferenceSession] = {}


def _ensure_model(filename: str) -> Path:
    path = MODEL_DIR / filename
    if not path.exists() or path.stat().st_size < 1_000_000:
        url = MODEL_URLS[filename]
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as r, open(path, "wb") as f:
            while True:
                buf = r.read(1 << 20)
                if not buf:
                    break
                f.write(buf)
    return path


def _get_session(filename: str) -> ort.InferenceSession:
    if filename not in _SESSIONS:
        path = _ensure_model(filename)
        _SESSIONS[filename] = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return _SESSIONS[filename]


def run_rmbg14_prob(bgr: np.ndarray) -> np.ndarray:
    """Returns float32 foreground probability map in [0, 1] at source resolution."""
    h, w = bgr.shape[:2]
    sess = _get_session("rmbg14_q8.onnx")
    rgb = cv2.cvtColor(cv2.resize(bgr, (1024, 1024), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = np.transpose(rgb - 0.5, (2, 0, 1))[None]
    out = sess.run(None, {sess.get_inputs()[0].name: inp})[0][0, 0]
    mn, mx = float(out.min()), float(out.max())
    if mx > mn:
        out = (out - mn) / (mx - mn)
    return cv2.resize(out.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


@mcp.tool()
def segment_foreground_rmbg14(input_path: str, output_png_path: str, threshold: float = 0.0) -> str:
    """BRIA RMBG-1.4 Q8(44MB) 로컬 신경망으로 배경·그림자를 제거해 투명 RGBA PNG로 저장합니다.

    Args:
        input_path: 입력 이미지 절대 경로
        output_png_path: 출력 투명 PNG 절대 경로
        threshold: 0이면 부드러운 알파 매팅, >0(예: 0.45)이면 이진 마스크 컷아웃
    """
    bgr = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if bgr is None:
        return json.dumps({"error": f"이미지를 읽을 수 없습니다: {input_path}"}, ensure_ascii=False)
    prob = run_rmbg14_prob(bgr)
    alpha = ((prob >= threshold).astype(np.uint8) * 255) if threshold > 0 else np.clip(np.round(prob * 255.0), 0, 255).astype(np.uint8)
    rgba = np.dstack([bgr, alpha])
    os.makedirs(os.path.dirname(os.path.abspath(output_png_path)), exist_ok=True)
    cv2.imwrite(output_png_path, rgba)
    return json.dumps({
        "status": "ok",
        "output": output_png_path,
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
        "fg_ratio": round(float((prob >= 0.45).mean()), 4),
    }, ensure_ascii=False)


@mcp.tool()
def detect_slide_layout_doclayout(input_path: str, conf: float = 0.22) -> str:
    """DocLayout-YOLO ONNX(75MB)로 슬라이드 내 figure/table/title/text/abandon(워터마크) 박스를 검출합니다."""
    bgr = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if bgr is None:
        return json.dumps({"error": f"이미지를 읽을 수 없습니다: {input_path}"}, ensure_ascii=False)
    h, w = bgr.shape[:2]
    imgsz = 1024
    r = min(imgsz / h, imgsz / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    px, py = (imgsz - nw) // 2, (imgsz - nh) // 2
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(bgr, (nw, nh))
    inp = np.transpose(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, (2, 0, 1))[None]
    sess = _get_session("doclayout.onnx")
    out = sess.run(None, {sess.get_inputs()[0].name: inp})[0][0]
    items: list[dict[str, Any]] = []
    for x1, y1, x2, y2, sc, cls in out:
        if float(sc) < conf:
            continue
        bx1, by1 = max(0, int((x1 - px) / r)), max(0, int((y1 - py) / r))
        bx2, by2 = min(w, int((x2 - px) / r)), min(h, int((y2 - py) / r))
        items.append({
            "label": DOC_NAMES.get(int(cls), str(int(cls))),
            "score": round(float(sc), 3),
            "bbox": [bx1, by1, bx2, by2],
        })
    return json.dumps({"status": "ok", "width": w, "height": h, "detections": items}, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run()
