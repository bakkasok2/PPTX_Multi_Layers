"""Windows 내장 WinRT 한국어 OCR(Windows.Media.Ocr) 고속 배치 인식 헬퍼 모듈."""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_PS1_SCRIPT = r"""
param([string]$InputDir, [string]$OutputJson)
$ErrorActionPreference = 'SilentlyContinue'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

$lang = [Windows.Globalization.Language]::new("ko")
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
if ($null -eq $engine) {
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}

$results = @{}
if ($null -ne $engine) {
    $files = Get-ChildItem -Path $InputDir -Filter "*.png" | Sort-Object Name
    foreach ($f in $files) {
        try {
            $sfile = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($f.FullName)) ([Windows.Storage.StorageFile])
            $stream = Await ($sfile.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
            $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            $ocrRes = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            $lines = @()
            foreach ($ln in $ocrRes.Lines) {
                $lines += $ln.Text
            }
            $results[$f.BaseName] = ($lines -join " ").Trim()
            $stream.Dispose()
        } catch {
            $results[$f.BaseName] = ""
        }
    }
}

$json = $results | ConvertTo-Json -Compress
[System.IO.File]::WriteAllText($OutputJson, $json, [System.Text.UTF8Encoding]::new($false))
"""


def _prepare_crop_for_winrt(crop_bgr: np.ndarray) -> np.ndarray:
    """WinRT OCR 인식률을 극대화하기 위한 소형 글씨 2.5~3.0x 업스케일 + 언샤프 마스크 + 여백 패딩 전처리."""
    h, w = crop_bgr.shape[:2]
    if h < 36:
        # 소형 한글(h < 36px): 2.5x~3.0x INTER_CUBIC 업스케일 + 가벼운 언샤프 마스크로 얇은 획 선명화
        scale = float(np.clip(84.0 / max(1.0, float(h)), 2.5, 3.0))
        up = cv2.resize(
            crop_bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )
        blur = cv2.GaussianBlur(up, (0, 0), sigmaX=1.0)
        clean = cv2.addWeighted(up, 1.25, blur, -0.25, 0)
        pad = max(28, int(round(clean.shape[0] * 0.40)))
    else:
        scale = float(np.clip(84.0 / max(1.0, float(h)), 1.5, 2.5))
        up = cv2.resize(
            crop_bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )
        # 배경 질감(종이/카드 무늬) 노이즈를 억제하는 부드러운 양방향 필터 (글자 경계는 보존)
        clean = cv2.bilateralFilter(up, d=5, sigmaColor=25, sigmaSpace=25)
        pad = max(24, int(round(clean.shape[0] * 0.35)))

    # 외곽 테두리 중앙값(배경색)으로 넉넉한 여백 패딩 추가
    border = np.concatenate([clean[0, :], clean[-1, :], clean[:, 0], clean[:, -1]], axis=0)
    bg_color = [int(v) for v in np.median(border, axis=0)]
    padded = cv2.copyMakeBorder(
        clean, pad, pad, pad, pad, borderType=cv2.BORDER_CONSTANT, value=bg_color
    )
    return padded


def recognize_crops_batch_winrt(crops_bgr: list[np.ndarray]) -> list[str]:
    """여러 개의 Deskewed 줄 크롭 이미지를 단일 PowerShell WinRT OCR 세션으로 일괄 인식.

    Args:
        crops_bgr: 수평 보정된 BGR 크롭 이미지 리스트.
    Returns:
        각 크롭에 대응하는 UTF-8 한글/영문 인식 문자열 리스트 (실패 시 빈 문자열).
    """
    if not crops_bgr:
        return []

    try:
        with tempfile.TemporaryDirectory(prefix="winrt_ocr_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            ps1_path = tmp_path / "batch_ocr.ps1"
            out_json = tmp_path / "results.json"
            ps1_path.write_text(_PS1_SCRIPT, encoding="utf-8")

            for idx, crop in enumerate(crops_bgr):
                if crop is None or crop.size == 0:
                    continue
                prepped = _prepare_crop_for_winrt(crop)
                out_png = tmp_path / f"{idx:04d}.png"
                ok, buf = cv2.imencode(".png", prepped)
                if ok:
                    buf.tofile(str(out_png))

            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(ps1_path),
                    str(tmp_path),
                    str(out_json),
                ],
                capture_output=True,
                timeout=35,
            )
            if proc.returncode != 0 or not out_json.exists():
                logger.warning("WinRT OCR 배치 실행 실패 (rc=%s)", proc.returncode)
                return [""] * len(crops_bgr)

            raw_text = out_json.read_text(encoding="utf-8").strip()
            if not raw_text:
                return [""] * len(crops_bgr)
            data = json.loads(raw_text)
            if not isinstance(data, dict):
                return [""] * len(crops_bgr)

            return [str(data.get(f"{idx:04d}", "") or "").strip() for idx in range(len(crops_bgr))]
    except Exception as e:
        logger.warning("WinRT OCR 배치 처리 예외: %s", e)
        return [""] * len(crops_bgr)
