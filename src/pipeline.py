"""PPTX Magic Layer v2.0 전체 오케스트레이션 파이프라인 및 CLI 진입점.

실행 흐름 (Top-Down 역순 박리 L4 -> L3 -> L2 -> L1 -> L0):
1. 서체 정책 준비 (font_mode="auto": 스마트 서체 자동 매칭 / font_mode="override": 특정 눈누 서체 강제 통일)
2. PPTX -> 고해상도 슬라이드 PNG 추출 (개발자 1: pptx_to_images)
3. 슬라이드별 한글 OCR + 스타일 분류 + 텍스트별 서체 매칭·정밀 크기 보정 + 2-Tier text_mask 생성 (개발자 3: text_ocr)
4. 슬라이드별 계층적 비중복 개체 분리(L1~L3) + 복합 소품 통합 + 개체 내부 텍스트 제거 + 순수 배경(L0) 복원 (개발자 2: magic_layer)
5. 슬라이드별 layer_data.json 저장 및 job_meta.json / pipeline_summary.json 동기화
6. 계층형 Z-Order 및 텍스트별 독립 서체 XML을 적용해 PPTX 재조립 (개발자 1: pptx_builder)
"""

from __future__ import annotations

import argparse
import inspect
import os
import time
from pathlib import Path
from typing import Any, Callable

from src.pptx_builder import build_pptx_from_layers
from src.pptx_to_images import extract_slides_to_png
from src.utils import write_json

ProgressCallback = Callable[[str, int, str, dict[str, Any] | None], None]


def _emit_progress(
    progress_cb: ProgressCallback | None,
    stage: str,
    percent: int,
    message: str,
    detail: dict[str, Any] | None = None,
) -> None:
    if progress_cb is not None:
        try:
            progress_cb(stage, max(0, min(100, int(percent))), message, detail)
        except Exception:
            pass


def process_single_slide(
    slide_index: int,
    image_path: str | os.PathLike,
    slide_width_emu: int,
    slide_height_emu: int,
    slide_width_in: float,
    slide_height_in: float,
    layers_root_dir: str | os.PathLike,
    font_ttf_path: str | None = None,
    font_family_name: str | None = None,
    font_mode: str = "auto",
    force_font_id: str | None = None,
    engine_mode: str = "v7",
) -> dict[str, Any]:
    """단일 슬라이드 PNG에 대해 OCR/스마트 서체 보정(개발자3) + v2 계층형 Magic Layer 분리(개발자2)를
    수행하고 layer_data.json을 저장한 뒤 통합 메타데이터를 반환한다.
    """
    from src.magic_layer import separate_slide_layers
    from src.text_ocr import extract_text_layers

    slide_layer_dir = Path(layers_root_dir) / f"slide_{slide_index:03d}"
    slide_layer_dir.mkdir(parents=True, exist_ok=True)
    text_mask_out = slide_layer_dir / "text_mask.png"

    # 1) 개발자 3: 한글 OCR + 스타일 분류 + 텍스트별 서체 매칭·크기 보정 + text_mask 생성
    ocr_kwargs: dict[str, Any] = {
        "image_path": str(image_path),
        "slide_width_in": slide_width_in,
        "slide_height_in": slide_height_in,
        "font_ttf_path": font_ttf_path,
        "font_family_name": font_family_name,
        "output_mask_path": str(text_mask_out),
    }
    sig = inspect.signature(extract_text_layers)
    if "font_mode" in sig.parameters:
        ocr_kwargs["font_mode"] = font_mode
    if "force_font_id" in sig.parameters:
        ocr_kwargs["force_font_id"] = force_font_id

    ocr_res = extract_text_layers(**ocr_kwargs)

    texts = ocr_res.get("texts") or []
    img_w = int(ocr_res.get("image_width") or 1376)
    img_h = int(ocr_res.get("image_height") or 768)
    mask_path = ocr_res.get("text_mask_path") or (str(text_mask_out) if text_mask_out.exists() else None)

    # 2) 개발자 2/5: v7.0 3-Layer / v6 / v5 계층형 비중복 개체 분리 + 부품 통합 + 순수 배경 복원
    normalized_engine = str(engine_mode or "v7").strip().lower()
    if normalized_engine not in ("v7", "v6", "v5", "auto"):
        normalized_engine = "v7"

    layer_res = separate_slide_layers(
        image_path=str(image_path),
        texts=texts,
        text_mask_path=mask_path,
        output_dir=str(slide_layer_dir),
        slide_index=slide_index,
        engine_mode=normalized_engine,
    )
    final_texts = layer_res.get("texts") or texts

    slide_data: dict[str, Any] = {
        "slide_index": slide_index,
        "original_image_path": str(Path(image_path).resolve()),
        "image_width": img_w,
        "image_height": img_h,
        "slide_width_emu": int(slide_width_emu),
        "slide_height_emu": int(slide_height_emu),
        "font_mode": font_mode,
        "engine_mode": normalized_engine,
        "routing_mode": layer_res.get("routing_mode"),
        "text_mask_path": mask_path,
        "background_path": layer_res.get("background_path"),
        "bg_removal_mask_path": layer_res.get("bg_removal_mask_path"),
        "bg_meta": layer_res.get("bg_meta"),
        "scene_type": layer_res.get("scene_type"),
        "scene_graph_path": layer_res.get("scene_graph_path"),
        "v7_graph_path": layer_res.get("v7_graph_path"),
        "watermark_removed": bool(layer_res.get("watermark_removed", False)),
        "objects": layer_res.get("objects") or [],
        "texts": final_texts,
    }

    write_json(slide_layer_dir / "layer_data.json", slide_data)
    return slide_data


def run_pipeline(
    pptx_path: str | os.PathLike,
    output_pptx_path: str | os.PathLike,
    work_dir: str | os.PathLike,
    font_mode: str = "auto",
    font_id: str | None = None,
    slide_range: tuple[int, int] | None = None,
    slide_indices: list[int] | None = None,
    progress_cb: ProgressCallback | None = None,
    engine_mode: str = "v7",
) -> dict[str, Any]:
    """업로드된 PPTX를 v7.0 Magic Layer로 분리하고 편집 가능한 새 PPTX로 저장하는 E2E 파이프라인."""
    from src.font_manager import ensure_font_installed

    t0 = time.time()
    work_path = Path(work_dir).resolve()
    slides_dir = work_path / "slides"
    layers_dir = work_path / "layers"
    slides_dir.mkdir(parents=True, exist_ok=True)
    layers_dir.mkdir(parents=True, exist_ok=True)

    normalized_mode = (font_mode or "auto").strip().lower()
    if normalized_mode not in ("auto", "override"):
        normalized_mode = "auto"

    normalized_engine = str(engine_mode or "v7").strip().lower()
    if normalized_engine not in ("v7", "v6", "v5", "auto"):
        normalized_engine = "v7"

    # 1단계: 서체 정책 준비
    font_info: dict[str, Any]
    font_ttf_path: str | None = None
    font_family_name: str | None = None
    force_font_id: str | None = None
    builder_font_override: str | None = None

    if normalized_mode == "override" and font_id and font_id.lower() != "auto":
        _emit_progress(progress_cb, "font", 5, f"강제 통일 서체 준비 중 ({font_id})...", None)
        font_info = ensure_font_installed(font_id)
        font_ttf_path = font_info["ttf_path"]
        font_family_name = font_info["family_name"]
        force_font_id = font_info.get("font_id") or font_id
        builder_font_override = font_family_name
    else:
        normalized_mode = "auto"
        _emit_progress(
            progress_cb,
            "font",
            5,
            "스마트 서체 자동 매칭 모드 준비 (제목: 맑은 고딕 Bold / 고딕: 맑은 고딕 / 비고딕: 눈누 유사서체)...",
            None,
        )
        font_info = {
            "font_id": "auto",
            "display_name": "스마트 자동 매칭",
            "family_name": "AUTO",
            "ttf_path": None,
            "installed": True,
            "font_mode": "auto",
        }

    # 2단계: PPTX -> 슬라이드 고해상도 PNG 변환
    _emit_progress(progress_cb, "extract", 12, "PPTX 슬라이드를 고해상도 PNG로 추출 중...", None)
    extract_range = slide_range
    if slide_indices:
        cleaned_indices = sorted(set(int(i) for i in slide_indices if int(i) >= 1))
        if not cleaned_indices:
            raise ValueError("유효한 슬라이드 번호가 없습니다.")
        extract_range = (cleaned_indices[0], cleaned_indices[-1])
    else:
        cleaned_indices = None

    extract_info = extract_slides_to_png(
        pptx_path=pptx_path,
        output_dir=slides_dir,
        slide_range=extract_range,
    )
    slide_w_emu = extract_info["slide_width_emu"]
    slide_h_emu = extract_info["slide_height_emu"]
    slide_w_in = extract_info["slide_width_in"]
    slide_h_in = extract_info["slide_height_in"]
    slides_meta = extract_info["slides"]

    if cleaned_indices is not None:
        target_set = set(cleaned_indices)
        slides_meta = [s for s in slides_meta if int(s["slide_index"]) in target_set]
        if not slides_meta:
            raise ValueError(f"지정한 슬라이드 번호를 찾을 수 없습니다: {cleaned_indices}")

    total_target = max(1, len(slides_meta))

    # 3단계: 슬라이드별 OCR + v2 Magic Layer 분리
    processed_slides_data: list[dict[str, Any]] = []
    for i, sm in enumerate(slides_meta):
        s_idx = int(sm["slide_index"])
        base_pct = 15 + int((i / total_target) * 75)
        _emit_progress(
            progress_cb,
            "separate",
            base_pct,
            f"슬라이드 {s_idx}/{extract_info['total_slides']} 매직레이어 분리 중 ({i + 1}/{total_target})...",
            {"slide_index": s_idx, "current": i + 1, "total": total_target},
        )
        s_data = process_single_slide(
            slide_index=s_idx,
            image_path=sm["image_path"],
            slide_width_emu=slide_w_emu,
            slide_height_emu=slide_h_emu,
            slide_width_in=slide_w_in,
            slide_height_in=slide_h_in,
            layers_root_dir=layers_dir,
            font_ttf_path=font_ttf_path,
            font_family_name=font_family_name,
            font_mode=normalized_mode,
            force_font_id=force_font_id,
            engine_mode=normalized_engine,
        )
        processed_slides_data.append(s_data)

    # 3.5단계 [v4.2 Stage B]: 덱 전체 슬라이드 고신뢰 어휘 기반 자가일관성 교정 및 layer_data.json 동기화
    if len(processed_slides_data) >= 2:
        from src.korean_postcorrect import apply_deck_vocabulary_correction

        _emit_progress(progress_cb, "separate", 90, "덱 전체 어휘 자가일관성 정밀 교정 중...", None)
        apply_deck_vocabulary_correction([s.get("texts") or [] for s in processed_slides_data])
        for s_data in processed_slides_data:
            s_idx = int(s_data["slide_index"])
            slide_layer_dir = layers_dir / f"slide_{s_idx:03d}"
            if slide_layer_dir.exists():
                write_json(slide_layer_dir / "layer_data.json", s_data)

    # 4단계: 계층형 PPTX 재조립 (auto 모드에서는 font_override=None으로 텍스트별 독립 서체 적용)
    _emit_progress(progress_cb, "build", 92, "분리된 레이어를 계층형 PPTX 파일로 조립 중...", None)
    final_pptx = build_pptx_from_layers(
        slides_data=processed_slides_data,
        slide_width_emu=slide_w_emu,
        slide_height_emu=slide_h_emu,
        output_pptx_path=output_pptx_path,
        font_override=builder_font_override,
    )

    elapsed = round(time.time() - t0, 2)
    result = {
        "output_pptx_path": final_pptx,
        "slide_width_emu": slide_w_emu,
        "slide_height_emu": slide_h_emu,
        "slide_width_in": slide_w_in,
        "slide_height_in": slide_h_in,
        "total_slides": extract_info["total_slides"],
        "processed_slides": len(processed_slides_data),
        "font_mode": normalized_mode,
        "engine_mode": normalized_engine,
        "font": font_info,
        "elapsed_sec": elapsed,
        "slides": processed_slides_data,
    }
    write_json(work_path / "pipeline_summary.json", result)

    # 웹 API(app.py)와의 완전한 호환을 위해 job_meta.json도 함께 저장
    job_id = work_path.name
    slides_public = []
    for sm in slides_meta:
        img_abs = Path(sm["image_path"]).resolve()
        try:
            rel_posix = img_abs.relative_to(work_path).as_posix()
            img_url = f"/api/jobs/{job_id}/asset?path={rel_posix}"
        except ValueError:
            img_url = None
        slides_public.append(
            {
                "slide_index": int(sm["slide_index"]),
                "width": int(sm["width"]),
                "height": int(sm["height"]),
                "method": sm.get("method", "direct_extract"),
                "image_path": str(img_abs),
                "image_url": img_url,
            }
        )

    job_meta = {
        "job_id": job_id,
        "original_filename": Path(pptx_path).name,
        "created_at": t0,
        "status": "completed",
        "progress": 100,
        "message": f"총 {len(processed_slides_data)}장 매직레이어 분리 및 PPTX 조립 완료! ({elapsed}초)",
        "error": None,
        "slide_width_emu": slide_w_emu,
        "slide_height_emu": slide_h_emu,
        "slide_width_in": slide_w_in,
        "slide_height_in": slide_h_in,
        "total_slides": extract_info["total_slides"],
        "slides": slides_public,
        "processed_slides": sorted(int(s["slide_index"]) for s in processed_slides_data),
        "font_mode": normalized_mode,
        "engine_mode": normalized_engine,
        "selected_font": font_info,
        "output_pptx_path": final_pptx,
    }
    write_json(work_path / "job_meta.json", job_meta)

    _emit_progress(progress_cb, "done", 100, f"완료! ({elapsed}초 소요)", {"output_pptx_path": final_pptx})
    return result


def parse_slide_spec(spec: str | None) -> tuple[tuple[int, int] | None, list[int] | None]:
    """CLI --slides 인자 파싱: '1-3', '6', '1,2,6,8,11', '1-2,6,8-9' 모두 지원."""
    if not spec or not spec.strip():
        return None, None
    raw = spec.strip()
    if "," not in raw and "-" in raw:
        a, b = raw.split("-", 1)
        return (int(a.strip()), int(b.strip())), None

    indices: list[int] = []
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            start_i, end_i = int(a.strip()), int(b.strip())
            if start_i > end_i:
                start_i, end_i = end_i, start_i
            indices.extend(range(start_i, end_i + 1))
        else:
            indices.append(int(tok))
    unique_sorted = sorted(set(i for i in indices if i >= 1))
    return None, (unique_sorted or None)


def main() -> None:
    parser = argparse.ArgumentParser(description="PPTX Magic Layer v2.0 CLI 파이프라인")
    parser.add_argument("-i", "--input", required=True, help="입력 PPTX 파일 경로")
    parser.add_argument("-o", "--output", required=True, help="출력 PPTX 파일 경로")
    parser.add_argument("-w", "--work-dir", required=True, help="작업 중간 산출물 저장 폴더")
    parser.add_argument(
        "--font-mode",
        choices=["auto", "override"],
        default=None,
        help="서체 적용 모드: auto(스마트 자동 매칭, 기본) | override(특정 눈누 서체로 강제 통일)",
    )
    parser.add_argument(
        "-f",
        "--font",
        default=None,
        help="강제 통일할 눈누 폰트 ID (예: pretendard). 생략 또는 'auto'면 자동 매칭",
    )
    parser.add_argument(
        "-s",
        "--slides",
        default=None,
        help="처리할 슬라이드 지정 예: '1-3', '6', '1,2,6,8,11'",
    )
    parser.add_argument(
        "--engine-mode",
        choices=["v7", "v6", "v5"],
        default="v7",
        help="분리 엔진 모드: v7(3-Layer 정밀 분리, 기본) | v6(다크 인포그래픽) | v5(클래식)",
    )
    args = parser.parse_args()

    # 하위 호환: --font-mode 미지정 시 --font가 'auto'가 아닌 구체 폰트면 override, 아니면 auto
    if args.font_mode is not None:
        resolved_mode = args.font_mode
    elif args.font and args.font.strip().lower() != "auto":
        resolved_mode = "override"
    else:
        resolved_mode = "auto"

    slide_range, slide_indices = parse_slide_spec(args.slides)

    def _cli_progress(stage: str, pct: int, msg: str, _detail: dict[str, Any] | None) -> None:
        print(f"[{pct:3d}%][{stage}] {msg}", flush=True)

    res = run_pipeline(
        pptx_path=args.input,
        output_pptx_path=args.output,
        work_dir=args.work_dir,
        font_mode=resolved_mode,
        font_id=args.font,
        slide_range=slide_range,
        slide_indices=slide_indices,
        progress_cb=_cli_progress,
        engine_mode=args.engine_mode,
    )
    print(
        f"\n[성공] 저장 경로: {res['output_pptx_path']} "
        f"(총 {res['processed_slides']}장, 엔진: {res['engine_mode']}, 모드: {res['font_mode']}, {res['elapsed_sec']}초)"
    )


if __name__ == "__main__":
    main()
