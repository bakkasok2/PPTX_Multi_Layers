"""PPTX 슬라이드를 고해상도 1장짜리 PNG 이미지로 변환하는 모듈.

2-Track 하이브리드 전략:
- Track A: 슬라이드가 통이미지 1장으로 구성된 경우 원본 해상도 무손실 직접 추출
- Track B: 일반 도형/텍스트 혼합 슬라이드는 PowerPoint COM(단일 락 + CoInitialize)으로 렌더링,
           실패 시 LibreOffice + PyMuPDF 렌더링으로 폴백
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

_COM_LOCK = threading.Lock()
EMU_PER_INCH = 914400


def _is_full_image_slide(slide, slide_w_emu: int, slide_h_emu: int) -> Any | None:
    """슬라이드가 통이미지 1장으로 이루어졌는지 판별하고 해당 Picture shape를 반환."""
    slide_area = max(1, slide_w_emu * slide_h_emu)
    pictures = []
    other_visible_shapes = 0

    for shape in slide.shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
            pictures.append(shape)
        else:
            # 비어 있지 않은 텍스트나 가시 도형이 있으면 일반 슬라이드로 취급
            has_text = bool(getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip())
            if has_text or shape.shape_type not in (MSO_SHAPE_TYPE.PLACEHOLDER,):
                other_visible_shapes += 1

    if len(pictures) == 1 and other_visible_shapes == 0:
        pic = pictures[0]
        pic_area = max(0, int(pic.width) * int(pic.height))
        coverage = pic_area / slide_area
        if coverage >= 0.94:
            return pic
    return None


def _extract_picture_shape_to_png(pic_shape, out_path: Path) -> tuple[int, int]:
    """Picture shape의 원본 바이너리를 무손실 PNG로 저장하고 (width, height)를 반환."""
    blob = pic_shape.image.blob
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(blob)) as img:
        # 원본이 PNG이고 RGB/RGBA라면 그대로 PNG 저장, CMYK 등은 RGB 변환
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        img.save(str(out_path), format="PNG")
        return img.size


def _render_slides_with_powerpoint_com(
    pptx_path: Path,
    slide_indices: list[int],
    output_dir: Path,
    slide_w_emu: int,
    slide_h_emu: int,
    target_long_edge: int = 1920,
) -> dict[int, tuple[str, int, int]]:
    """PowerPoint COM을 사용하여 지정 슬라이드들을 고해상도 PNG로 렌더링."""
    import pythoncom
    import win32com.client

    aspect = slide_w_emu / max(1, slide_h_emu)
    if aspect >= 1.0:
        export_w = target_long_edge
        export_h = max(1, int(round(target_long_edge / aspect)))
    else:
        export_h = target_long_edge
        export_w = max(1, int(round(target_long_edge * aspect)))

    results: dict[int, tuple[str, int, int]] = {}
    abs_pptx = str(pptx_path.resolve())

    with _COM_LOCK:
        pythoncom.CoInitialize()
        ppt_app = None
        presentation = None
        created_new_app = False
        try:
            try:
                ppt_app = win32com.client.DispatchEx("PowerPoint.Application")
                created_new_app = True
            except Exception:
                ppt_app = win32com.client.Dispatch("PowerPoint.Application")

            # ReadOnly=True, Untitled=False, WithWindow=False
            presentation = ppt_app.Presentations.Open(abs_pptx, True, False, False)
            for idx in slide_indices:
                out_file = (output_dir / f"slide_{idx:03d}.png").resolve()
                out_file.parent.mkdir(parents=True, exist_ok=True)
                slide_com = presentation.Slides(idx)
                slide_com.Export(str(out_file), "PNG", export_w, export_h)
                with Image.open(str(out_file)) as img:
                    w, h = img.size
                results[idx] = (str(out_file), w, h)
        finally:
            if presentation is not None:
                try:
                    presentation.Close()
                except Exception:
                    pass
            if ppt_app is not None and created_new_app:
                try:
                    if ppt_app.Presentations.Count == 0:
                        ppt_app.Quit()
                except Exception:
                    pass
            pythoncom.CoUninitialize()

    return results


def _find_soffice_executable() -> str | None:
    """시스템에 설치된 LibreOffice 실행 파일 경로 탐색."""
    candidates = [
        shutil.which("soffice"),
        shutil.which("libreoffice"),
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


def _render_slides_with_libreoffice(
    pptx_path: Path,
    slide_indices: list[int],
    output_dir: Path,
    target_long_edge: int = 1920,
) -> dict[int, tuple[str, int, int]]:
    """LibreOffice(PDF 변환) + PyMuPDF 렌더링 폴백."""
    import pymupdf

    soffice = _find_soffice_executable()
    if not soffice:
        raise RuntimeError("PowerPoint COM과 LibreOffice(soffice)를 모두 사용할 수 없습니다.")

    results: dict[int, tuple[str, int, int]] = {}
    with tempfile.TemporaryDirectory(prefix="pptx_lo_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        # 한글 경로 이슈 방지를 위해 임시 영문 파일명으로 복사 후 변환
        safe_pptx = tmp_path / "input.pptx"
        shutil.copy2(str(pptx_path), str(safe_pptx))

        cmd = [
            soffice,
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(tmp_path),
            str(safe_pptx),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"LibreOffice PDF 변환 실패: {proc.stderr or proc.stdout}")

        pdf_path = tmp_path / "input.pdf"
        if not pdf_path.exists():
            raise FileNotFoundError("LibreOffice가 PDF를 생성하지 못했습니다.")

        doc = pymupdf.open(str(pdf_path))
        try:
            for idx in slide_indices:
                page = doc[idx - 1]
                rect = page.rect
                long_edge = max(rect.width, rect.height, 1.0)
                zoom = target_long_edge / long_edge
                mat = pymupdf.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                out_file = (output_dir / f"slide_{idx:03d}.png").resolve()
                out_file.parent.mkdir(parents=True, exist_ok=True)
                pix.save(str(out_file))
                results[idx] = (str(out_file), pix.width, pix.height)
        finally:
            doc.close()

    return results


def extract_slides_to_png(
    pptx_path: str | os.PathLike,
    output_dir: str | os.PathLike,
    slide_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """PPTX 파일의 각 슬라이드를 고해상도 PNG 이미지로 변환한다.

    Args:
        pptx_path: 입력 PPTX 파일 경로
        output_dir: 슬라이드 PNG 저장 디렉토리
        slide_range: (start_idx, end_idx) 1-based inclusive 범위. None이면 전체 슬라이드.

    Returns:
        슬라이드 크기 메타데이터와 변환된 PNG 목록 딕셔너리
    """
    pptx_file = Path(pptx_path)
    if not pptx_file.exists():
        raise FileNotFoundError(f"PPTX 파일을 찾을 수 없습니다: {pptx_file}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prs = Presentation(str(pptx_file))
    slide_w_emu = int(prs.slide_width)
    slide_h_emu = int(prs.slide_height)
    slide_w_in = round(slide_w_emu / EMU_PER_INCH, 4)
    slide_h_in = round(slide_h_emu / EMU_PER_INCH, 4)
    total_slides = len(prs.slides)

    if total_slides == 0:
        raise ValueError("슬라이드가 비어 있는 PPTX 파일입니다.")

    if slide_range is not None:
        start_idx = max(1, int(slide_range[0]))
        end_idx = min(total_slides, int(slide_range[1]))
        if start_idx > end_idx:
            raise ValueError(f"유효하지 않은 슬라이드 범위입니다: {slide_range} (총 {total_slides}장)")
        target_indices = list(range(start_idx, end_idx + 1))
    else:
        target_indices = list(range(1, total_slides + 1))

    slide_map: dict[int, dict[str, Any]] = {}
    com_needed: list[int] = []

    # 1단계: Track A (통이미지 슬라이드 직접 무손실 추출) 시도
    for idx in target_indices:
        slide = prs.slides[idx - 1]
        pic_shape = _is_full_image_slide(slide, slide_w_emu, slide_h_emu)
        if pic_shape is not None:
            out_file = (out_dir / f"slide_{idx:03d}.png").resolve()
            w, h = _extract_picture_shape_to_png(pic_shape, out_file)
            slide_map[idx] = {
                "slide_index": idx,
                "image_path": str(out_file),
                "width": w,
                "height": h,
                "method": "direct_extract",
            }
        else:
            com_needed.append(idx)

    # 2단계: Track B (일반 도형/텍스트 슬라이드 렌더링)
    if com_needed:
        rendered: dict[int, tuple[str, int, int]]
        used_method = "powerpoint_com"
        try:
            rendered = _render_slides_with_powerpoint_com(
                pptx_file, com_needed, out_dir, slide_w_emu, slide_h_emu
            )
        except Exception as com_err:
            used_method = "libreoffice_pymupdf"
            try:
                rendered = _render_slides_with_libreoffice(pptx_file, com_needed, out_dir)
            except Exception as lo_err:
                raise RuntimeError(
                    f"슬라이드 렌더링 실패 - COM 오류: {com_err} / LibreOffice 폴백 오류: {lo_err}"
                ) from lo_err

        for idx, (img_path, w, h) in rendered.items():
            slide_map[idx] = {
                "slide_index": idx,
                "image_path": img_path,
                "width": w,
                "height": h,
                "method": used_method,
            }

    slides_list = [slide_map[idx] for idx in target_indices]
    return {
        "slide_width_emu": slide_w_emu,
        "slide_height_emu": slide_h_emu,
        "slide_width_in": slide_w_in,
        "slide_height_in": slide_h_in,
        "total_slides": total_slides,
        "slides": slides_list,
    }
