"""PPTX Magic Layer FastAPI 웹 서버.

기능:
- PPTX 업로드 및 슬라이드 고해상도 PNG 자동 추출
- 눈누(noonnu.cc) 무료 한글 서체 검색 및 Windows 원클릭 설치
- 비동기 백그라운드 Magic Layer 분리 실행 + 실시간 진행률 조회
- 슬라이드별 배경 / 개체 / 텍스트 레이어 조회 및 토글·편집 반영
- 레퍼런스 동일 규격 PPTX 재조립 및 한글 파일명 UTF-8 다운로드
"""

from __future__ import annotations

import copy
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.pipeline import process_single_slide
from src.pptx_builder import build_pptx_from_layers
from src.pptx_to_images import extract_slides_to_png
from src.utils import PROJECT_ROOT, WORKSPACE_DIR, read_json, write_json

STATIC_DIR = PROJECT_ROOT / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="PPTX Magic Layer Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# 메모리 내 Job 상태 관리 (job_meta.json에도 영속화)
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
_CANCEL_EVENTS: dict[str, threading.Event] = {}


def _build_mixed_slides_data(
    job: dict[str, Any],
    layers_dir: Path,
    overrides: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """분리 완료된 슬라이드는 매직레이어로, 미분리 슬라이드는 원본 이미지 상태로 전체 슬라이드 목록을 구성."""
    processed_set = set(int(i) for i in job.get("processed_slides") or [])
    ov_map = overrides or {}
    slides_data: list[dict[str, Any]] = []

    for s_meta in sorted(job.get("slides") or [], key=lambda x: int(x["slide_index"])):
        s_idx = int(s_meta["slide_index"])
        layer_json = layers_dir / f"slide_{s_idx:03d}" / "layer_data.json"
        if s_idx in processed_set and layer_json.exists():
            s_data = read_json(layer_json)
            ov = ov_map.get(str(s_idx)) or ov_map.get(s_idx)
            if isinstance(ov, dict):
                if "include_background" in ov:
                    s_data["include_background"] = bool(ov["include_background"])
                if "include_objects" in ov:
                    s_data["include_objects"] = bool(ov["include_objects"])
                if "include_texts" in ov:
                    s_data["include_texts"] = bool(ov["include_texts"])
                if "hidden_object_ids" in ov:
                    hidden_objs = set(ov["hidden_object_ids"] or [])
                    for obj in s_data.get("objects") or []:
                        obj["visible"] = obj.get("id") not in hidden_objs
                if "text_edits" in ov and isinstance(ov["text_edits"], dict):
                    for txt in s_data.get("texts") or []:
                        tid = txt.get("id")
                        if tid in ov["text_edits"]:
                            edit = ov["text_edits"][tid]
                            if "text" in edit:
                                txt["text"] = str(edit["text"])
                            if "font_size_pt" in edit:
                                txt["font_size_pt"] = float(edit["font_size_pt"])
                            if "visible" in edit:
                                txt["visible"] = bool(edit["visible"])
                            if "bold" in edit:
                                txt["bold"] = bool(edit["bold"])
                            if "font_name" in edit and edit["font_name"]:
                                txt["font_name"] = str(edit["font_name"])
                                txt["font_override"] = str(edit["font_name"])
            slides_data.append(s_data)
        else:
            # 미분리 슬라이드는 원본 고해상도 슬라이드 이미지 1장으로 그대로 유지
            slides_data.append(
                {
                    "slide_index": s_idx,
                    "image_width": int(s_meta.get("width") or 1376),
                    "image_height": int(s_meta.get("height") or 768),
                    "background_path": s_meta.get("image_path"),
                    "include_background": True,
                    "include_objects": False,
                    "include_texts": False,
                    "objects": [],
                    "texts": [],
                }
            )
    return slides_data


class FontInstallRequest(BaseModel):
    font_id: str


class ProcessJobRequest(BaseModel):
    font_mode: str = "auto"
    font_id: str | None = None
    slide_indices: list[int] | None = None
    engine_mode: str = "v7"


class ExportJobRequest(BaseModel):
    font_mode: str = "auto"
    font_id: str | None = None
    font_family_name: str | None = None
    slide_overrides: dict[str, Any] | None = None


def _get_job_dir(job_id: str) -> Path:
    if not job_id or not job_id.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail="유효하지 않은 작업 ID입니다.")
    job_dir = (WORKSPACE_DIR / job_id).resolve()
    if WORKSPACE_DIR.resolve() not in job_dir.parents:
        raise HTTPException(status_code=400, detail="잘못된 작업 경로입니다.")
    return job_dir


def _load_job(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        if job_id in _JOBS:
            return _JOBS[job_id]
    job_dir = _get_job_dir(job_id)
    meta_path = job_dir / "job_meta.json"
    if meta_path.exists():
        data = read_json(meta_path)
    else:
        # CLI 파이프라인으로 생성된 pipeline_summary.json 폴백 호환
        summary_path = job_dir / "pipeline_summary.json"
        if not summary_path.exists():
            raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
        summary = read_json(summary_path)
        slides_raw = summary.get("slides") or []
        slides_public = []
        processed_indices = []
        for s in slides_raw:
            s_idx = int(s.get("slide_index", 1))
            processed_indices.append(s_idx)
            orig_img = s.get("original_image_path") or str((job_dir / "slides" / f"slide_{s_idx:03d}.png").resolve())
            slides_public.append(
                {
                    "slide_index": s_idx,
                    "width": int(s.get("image_width") or 1376),
                    "height": int(s.get("image_height") or 768),
                    "method": "pipeline_cli",
                    "image_path": orig_img,
                    "image_url": _to_asset_url(job_id, orig_img),
                }
            )
        out_pptx = summary.get("output_pptx_path")
        data = {
            "job_id": job_id,
            "original_filename": Path(out_pptx).name if out_pptx else f"{job_id}.pptx",
            "created_at": summary_path.stat().st_mtime,
            "status": "completed",
            "progress": 100,
            "message": "CLI 파이프라인 결과 로드 완료",
            "error": None,
            "slide_width_emu": int(summary.get("slide_width_emu") or 16256000),
            "slide_height_emu": int(summary.get("slide_height_emu") or 9144000),
            "slide_width_in": float(summary.get("slide_width_in") or 17.7778),
            "slide_height_in": float(summary.get("slide_height_in") or 10.0),
            "total_slides": int(summary.get("total_slides") or len(slides_public)),
            "slides": slides_public,
            "processed_slides": sorted(processed_indices),
            "selected_font": summary.get("font"),
            "output_pptx_path": out_pptx,
        }
    with _JOBS_LOCK:
        _JOBS[job_id] = data
    return data


def _save_job(job_id: str, data: dict[str, Any]) -> None:
    job_dir = _get_job_dir(job_id)
    with _JOBS_LOCK:
        _JOBS[job_id] = data
    write_json(job_dir / "job_meta.json", data)


def _to_asset_url(job_id: str, abs_path: str | None) -> str | None:
    if not abs_path:
        return None
    job_dir = _get_job_dir(job_id)
    p = Path(abs_path).resolve()
    try:
        rel = p.relative_to(job_dir).as_posix()
    except ValueError:
        return None
    return f"/api/jobs/{job_id}/asset?path={urllib.parse.quote(rel)}"


def _decorate_layer_urls(job_id: str, layer_data: dict[str, Any]) -> dict[str, Any]:
    """layer_data.json의 로컬 파일 경로를 웹 UI가 로드할 수 있는 asset URL로 보강."""
    out = copy.deepcopy(layer_data)
    out["original_image_url"] = _to_asset_url(job_id, out.get("original_image_path"))
    out["background_url"] = _to_asset_url(job_id, out.get("background_path"))
    out["bg_removal_mask_url"] = _to_asset_url(job_id, out.get("bg_removal_mask_path"))
    out["text_mask_url"] = _to_asset_url(job_id, out.get("text_mask_path"))
    for obj in out.get("objects") or []:
        obj["image_url"] = _to_asset_url(job_id, obj.get("image_path"))
    return out


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>PPTX Magic Layer Studio</h1><p>static/index.html이 없습니다.</p>")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    return {"status": "ok", "service": "pptx-magic-layer"}


@app.get("/api/fonts")
async def api_list_fonts(
    query: str = Query(default="", description="폰트 검색어"),
    limit: int = Query(default=30, ge=1, le=100),
) -> dict[str, Any]:
    from src.font_manager import list_noonnu_fonts

    try:
        fonts = list_noonnu_fonts(query=query, limit=limit)
        return {"fonts": fonts, "count": len(fonts)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"눈누 폰트 목록 조회 실패: {exc}") from exc


@app.post("/api/fonts/install")
async def api_install_font(req: FontInstallRequest) -> dict[str, Any]:
    from src.font_manager import ensure_font_installed

    if not req.font_id.strip():
        raise HTTPException(status_code=400, detail="font_id가 비어 있습니다.")
    try:
        info = ensure_font_installed(req.font_id.strip(), allow_fallback=False)
        return {"status": "installed", "font": info}
    except (ValueError, KeyError, LookupError) as exc:
        raise HTTPException(status_code=404, detail=f"요청한 폰트를 찾을 수 없습니다: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"폰트 설치 실패: {exc}") from exc


@app.post("/api/upload")
async def api_upload_pptx(file: UploadFile = File(...)) -> dict[str, Any]:
    orig_name = file.filename or "presentation.pptx"
    if not orig_name.lower().endswith(".pptx"):
        raise HTTPException(status_code=400, detail=".pptx 파일만 업로드할 수 있습니다.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="빈 파일입니다.")

    job_id = uuid.uuid4().hex[:12]
    job_dir = _get_job_dir(job_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    input_pptx = job_dir / "input.pptx"
    input_pptx.write_bytes(content)

    try:
        extract_info = extract_slides_to_png(
            pptx_path=input_pptx,
            output_dir=job_dir / "slides",
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"PPTX 분석/이미지화 실패: {exc}") from exc

    slides_public = []
    for s in extract_info["slides"]:
        slides_public.append(
            {
                "slide_index": s["slide_index"],
                "width": s["width"],
                "height": s["height"],
                "method": s["method"],
                "image_path": s["image_path"],
                "image_url": _to_asset_url(job_id, s["image_path"]),
            }
        )

    job_meta: dict[str, Any] = {
        "job_id": job_id,
        "original_filename": orig_name,
        "created_at": time.time(),
        "status": "uploaded",
        "progress": 0,
        "message": "슬라이드 이미지 추출 완료. 매직레이어 분리를 시작할 수 있습니다.",
        "error": None,
        "slide_width_emu": extract_info["slide_width_emu"],
        "slide_height_emu": extract_info["slide_height_emu"],
        "slide_width_in": extract_info["slide_width_in"],
        "slide_height_in": extract_info["slide_height_in"],
        "total_slides": extract_info["total_slides"],
        "slides": slides_public,
        "processed_slides": [],
        "font_mode": "auto",
        "engine_mode": "v7",
        "selected_font": None,
        "output_pptx_path": None,
    }
    _save_job(job_id, job_meta)
    return job_meta


def _run_job_background(
    job_id: str,
    font_mode: str,
    font_id: str | None,
    slide_indices: list[int] | None,
    engine_mode: str = "v7",
) -> None:
    from src.font_manager import ensure_font_installed

    job = _load_job(job_id)
    job_dir = _get_job_dir(job_id)
    layers_dir = job_dir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)

    normalized_mode = (font_mode or "auto").strip().lower()
    if normalized_mode not in ("auto", "override"):
        normalized_mode = "auto"

    normalized_engine = str(engine_mode or "v7").strip().lower()
    if normalized_engine not in ("v7", "v6", "v5", "auto"):
        normalized_engine = "v7"

    try:
        cancel_evt = _CANCEL_EVENTS.setdefault(job_id, threading.Event())
        cancel_evt.clear()
        job["status"] = "processing"
        job["cancel_requested"] = False
        job["started_at"] = time.time()
        job["finished_at"] = None
        job["progress"] = 5
        job["error"] = None
        job["font_mode"] = normalized_mode
        job["engine_mode"] = normalized_engine

        font_ttf_path: str | None = None
        font_family_name: str | None = None
        force_font_id: str | None = None
        builder_font_override: str | None = None

        if normalized_mode == "override" and font_id and font_id.lower() != "auto":
            job["message"] = f"강제 통일 서체 준비 중 ({font_id})..."
            _save_job(job_id, job)
            font_info = ensure_font_installed(font_id)
            font_ttf_path = font_info["ttf_path"]
            font_family_name = font_info["family_name"]
            force_font_id = font_info.get("font_id") or font_id
            builder_font_override = font_family_name
            job["selected_font"] = font_info
        else:
            normalized_mode = "auto"
            job["font_mode"] = "auto"
            job["message"] = "스마트 서체 자동 매칭 모드 준비 중 (제목: 맑은 고딕 Bold / 고딕·눈누 자동 분류)..."
            job["selected_font"] = {
                "font_id": "auto",
                "display_name": "스마트 자동 매칭",
                "family_name": "AUTO",
                "installed": True,
                "font_mode": "auto",
            }
        _save_job(job_id, job)

        all_slides = job["slides"]
        if slide_indices:
            target_set = set(int(i) for i in slide_indices)
            targets = [s for s in all_slides if int(s["slide_index"]) in target_set]
        else:
            targets = list(all_slides)

        if not targets:
            raise ValueError("처리할 대상 슬라이드가 없습니다.")

        processed_set = set(int(i) for i in job.get("processed_slides") or [])
        total_n = len(targets)
        cancelled = False

        for idx_pos, s_meta in enumerate(targets):
            if cancel_evt.is_set():
                cancelled = True
                break
            s_idx = int(s_meta["slide_index"])
            pct = 10 + int((idx_pos / max(1, total_n)) * 80)
            job["progress"] = pct
            job["message"] = f"슬라이드 {s_idx}/{job['total_slides']} 매직레이어 분리 중 ({idx_pos + 1}/{total_n})..."
            _save_job(job_id, job)

            process_single_slide(
                slide_index=s_idx,
                image_path=s_meta["image_path"],
                slide_width_emu=job["slide_width_emu"],
                slide_height_emu=job["slide_height_emu"],
                slide_width_in=job["slide_width_in"],
                slide_height_in=job["slide_height_in"],
                layers_root_dir=layers_dir,
                font_ttf_path=font_ttf_path,
                font_family_name=font_family_name,
                font_mode=normalized_mode,
                force_font_id=force_font_id,
                engine_mode=normalized_engine,
            )
            processed_set.add(s_idx)
            job["processed_slides"] = sorted(processed_set)
            _save_job(job_id, job)
            if cancel_evt.is_set():
                cancelled = True
                break

        # 완료/중단 시: 분리된 슬라이드는 매직레이어로, 미분리 슬라이드는 원본 이미지 상태로 전체 PPTX 조립
        job["progress"] = 95 if not cancelled else max(int(job.get("progress") or 10), 10)
        job["message"] = (
            f"작업 중단 — 분리 완료 {len(processed_set)}장 + 원본 유지 {max(0, job['total_slides'] - len(processed_set))}장으로 PPTX 저장 중..."
            if cancelled
            else "분리된 레이어를 계층형 PPTX 파일로 조립 중..."
        )
        _save_job(job_id, job)

        slides_data = _build_mixed_slides_data(job, layers_dir)
        out_pptx = job_dir / "output.pptx"
        build_pptx_from_layers(
            slides_data=slides_data,
            slide_width_emu=job["slide_width_emu"],
            slide_height_emu=job["slide_height_emu"],
            output_pptx_path=out_pptx,
            font_override=builder_font_override,
        )

        job["output_pptx_path"] = str(out_pptx.resolve())
        job["finished_at"] = time.time()
        if cancelled:
            unproc_cnt = max(0, int(job["total_slides"]) - len(processed_set))
            job["status"] = "cancelled"
            job["message"] = (
                f"작업 중단됨 — {len(processed_set)}/{job['total_slides']}장 분리 저장 완료 "
                f"(나머지 {unproc_cnt}장 원본 유지, 다운로드 가능)"
            )
        else:
            job["status"] = "completed"
            job["progress"] = 100
            job["message"] = f"총 {len(processed_set)}/{job['total_slides']}장 매직레이어 분리 및 PPTX 조립 완료!"
        _save_job(job_id, job)
    except Exception as exc:
        job["status"] = "error"
        job["finished_at"] = time.time()
        job["error"] = str(exc)
        job["message"] = f"처리 중 오류 발생: {exc}"
        _save_job(job_id, job)


@app.post("/api/jobs/{job_id}/process")
async def api_process_job(job_id: str, req: ProcessJobRequest) -> dict[str, Any]:
    job = _load_job(job_id)
    if job.get("status") == "processing":
        raise HTTPException(status_code=409, detail="이미 매직레이어 분리가 진행 중입니다.")

    worker = threading.Thread(
        target=_run_job_background,
        args=(job_id, req.font_mode, req.font_id, req.slide_indices, req.engine_mode),
        daemon=True,
    )
    worker.start()
    return {
        "job_id": job_id,
        "status": "processing",
        "font_mode": req.font_mode,
        "engine_mode": req.engine_mode,
        "message": "매직레이어 분리를 시작했습니다.",
    }


@app.post("/api/jobs/{job_id}/cancel")
async def api_cancel_job(job_id: str) -> dict[str, Any]:
    job = _load_job(job_id)
    if job.get("status") != "processing":
        return {
            "job_id": job_id,
            "status": job.get("status"),
            "message": "현재 진행 중인 작업이 없습니다.",
        }
    cancel_evt = _CANCEL_EVENTS.setdefault(job_id, threading.Event())
    cancel_evt.set()
    job["cancel_requested"] = True
    job["message"] = "중단 요청됨 — 현재 슬라이드 처리 후 지금까지 분리된 상태로 저장합니다..."
    _save_job(job_id, job)
    return {
        "job_id": job_id,
        "status": "cancelling",
        "message": job["message"],
    }


@app.get("/api/jobs/{job_id}/status")
async def api_job_status(job_id: str) -> dict[str, Any]:
    job = _load_job(job_id)
    started_at = job.get("started_at")
    finished_at = job.get("finished_at")
    if started_at:
        elapsed_sec = max(0.0, float((finished_at or time.time()) - float(started_at)))
    else:
        elapsed_sec = 0.0
    return {
        "job_id": job["job_id"],
        "original_filename": job["original_filename"],
        "status": job["status"],
        "cancel_requested": bool(job.get("cancel_requested", False)),
        "progress": job["progress"],
        "message": job["message"],
        "error": job.get("error"),
        "elapsed_sec": round(elapsed_sec, 1),
        "total_slides": job["total_slides"],
        "processed_slides": job.get("processed_slides") or [],
        "font_mode": job.get("font_mode", "auto"),
        "engine_mode": job.get("engine_mode", "v7"),
        "selected_font": job.get("selected_font"),
        "has_output": bool(job.get("output_pptx_path") and Path(job["output_pptx_path"]).exists()),
    }


@app.get("/api/jobs/{job_id}/slides/{slide_index}/layers")
async def api_get_slide_layers(job_id: str, slide_index: int) -> dict[str, Any]:
    _load_job(job_id)
    job_dir = _get_job_dir(job_id)
    layer_json = job_dir / "layers" / f"slide_{slide_index:03d}" / "layer_data.json"
    if not layer_json.exists():
        raise HTTPException(status_code=404, detail=f"슬라이드 {slide_index}의 분리 데이터가 아직 없습니다.")
    data = read_json(layer_json)
    return _decorate_layer_urls(job_id, data)


@app.post("/api/jobs/{job_id}/export")
async def api_export_pptx(job_id: str, req: ExportJobRequest) -> dict[str, Any]:
    from src.font_manager import ensure_font_installed

    job = _load_job(job_id)
    job_dir = _get_job_dir(job_id)
    layers_dir = job_dir / "layers"

    processed = job.get("processed_slides") or []
    if not processed:
        raise HTTPException(status_code=400, detail="먼저 매직레이어 분리를 실행해주세요.")

    normalized_mode = (req.font_mode or "auto").strip().lower()
    font_override: str | None = None
    if normalized_mode == "override":
        if req.font_id and req.font_id.lower() != "auto":
            font_info = ensure_font_installed(req.font_id)
            font_override = font_info["family_name"]
            job["selected_font"] = font_info
        elif req.font_family_name:
            font_override = req.font_family_name
    job["font_mode"] = normalized_mode

    overrides = req.slide_overrides or {}
    slides_data = _build_mixed_slides_data(job, layers_dir, overrides=overrides)

    if not slides_data:
        raise HTTPException(status_code=400, detail="빌드할 슬라이드 레이어 데이터가 없습니다.")

    out_pptx = job_dir / "output.pptx"
    build_pptx_from_layers(
        slides_data=slides_data,
        slide_width_emu=job["slide_width_emu"],
        slide_height_emu=job["slide_height_emu"],
        output_pptx_path=out_pptx,
        font_override=font_override,
    )
    job["output_pptx_path"] = str(out_pptx.resolve())
    _save_job(job_id, job)

    return {
        "status": "ready",
        "download_url": f"/api/jobs/{job_id}/download",
        "font_mode": normalized_mode,
        "font_family": font_override or "스마트 자동 매칭 (개별 적용)",
        "slide_count": len(slides_data),
    }


@app.get("/api/jobs/{job_id}/download")
async def api_download_pptx(job_id: str) -> FileResponse:
    job = _load_job(job_id)
    out_path = job.get("output_pptx_path")
    if not out_path or not Path(out_path).exists():
        raise HTTPException(status_code=404, detail="생성된 PPTX 파일이 없습니다. 먼저 분리/내보내기를 실행하세요.")

    orig_stem = Path(job.get("original_filename") or "presentation.pptx").stem
    download_name = f"{orig_stem}_MagicLayer.pptx"
    encoded_name = urllib.parse.quote(download_name)

    return FileResponse(
        path=out_path,
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        headers={
            "Content-Disposition": f"attachment; filename=\"magic_layer.pptx\"; filename*=UTF-8''{encoded_name}"
        },
    )


@app.get("/api/jobs/{job_id}/asset")
async def api_get_asset(job_id: str, path: str = Query(..., description="작업 폴더 내 상대 경로")) -> FileResponse:
    job_dir = _get_job_dir(job_id)
    target = (job_dir / path).resolve()
    try:
        target.relative_to(job_dir)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="허용되지 않은 파일 경로입니다.") from exc
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="에셋 파일을 찾을 수 없습니다.")
    return FileResponse(str(target))
