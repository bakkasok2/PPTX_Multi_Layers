"""PPTX Magic Layer 2차 기능·E2E·XML 무결성·눈누 폰트·웹 API 자동 검수 스크립트.

검수자 2 (qa_functional) 전용.
실행:
    python tests/test_functional_qa.py
"""

from __future__ import annotations

import io
import json
import shutil
import sys
import traceback
import urllib.parse
import winreg
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image
from fontTools.ttLib import TTFont
from pptx import Presentation
from pptx.util import Inches

JOB_NAME = "e2e_test_v2"
E2E_JOB_DIR = PROJECT_ROOT / "workspace" / "jobs" / JOB_NAME
E2E_PPTX_PATH = E2E_JOB_DIR / "output.pptx"
CATALOG_PATH = PROJECT_ROOT / "fonts" / "catalog.json"

NS = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


class CheckResult:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def record(self, category: str, name: str, passed: bool, detail: str = "") -> None:
        self.items.append(
            {
                "category": category,
                "name": name,
                "passed": passed,
                "detail": detail,
            }
        )
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] ({category}) {name}" + (f" -> {detail}" if detail else ""))


def check_pptx_xml_integrity(res: CheckResult) -> None:
    cat = "1.PPTX_XML"
    if not E2E_PPTX_PATH.exists():
        res.record(cat, "산출물 파일 존재", False, f"파일 없음: {E2E_PPTX_PATH}")
        return
    file_size = E2E_PPTX_PATH.stat().st_size
    res.record(cat, "산출물 파일 존재 및 크기", file_size > 0, f"{file_size:,} bytes ({JOB_NAME})")

    prs = Presentation(str(E2E_PPTX_PATH))

    # 1-1. 슬라이드 크기 (17.78 x 10.00 in)
    w_in = prs.slide_width / 914400.0
    h_in = prs.slide_height / 914400.0
    size_ok = abs(w_in - 17.7778) < 0.02 and abs(h_in - 10.0) < 0.02
    res.record(
        cat,
        "슬라이드 크기 (17.78x10.00 in)",
        size_ok,
        f"{w_in:.4f} x {h_in:.4f} in ({prs.slide_width} x {prs.slide_height} EMU)",
    )

    # 1-2. 슬라이드 수 (3장)
    slide_count = len(prs.slides)
    res.record(cat, "슬라이드 수 (3장)", slide_count == 3, f"실제 {slide_count}장")

    # 1-3. Z-order, 개체 RGBA, TextBox XML, rotation 검증
    zorder_errors: list[str] = []
    rgba_errors: list[str] = []
    textbox_margin_errors: list[str] = []
    autofit_errors: list[str] = []
    font_script_errors: list[str] = []
    rotation_errors: list[str] = []

    total_bg = 0
    total_objs = 0
    total_tbs = 0
    rotated_tbs_xml = 0
    rotated_tbs_expected = 0
    observed_fonts: set[str] = set()

    with zipfile.ZipFile(str(E2E_PPTX_PATH), "r") as zf:
        for s_idx, _slide in enumerate(prs.slides, start=1):
            slide_xml_path = f"ppt/slides/slide{s_idx}.xml"
            rels_xml_path = f"ppt/slides/_rels/slide{s_idx}.xml.rels"
            root = ET.fromstring(zf.read(slide_xml_path))
            rels_root = ET.fromstring(zf.read(rels_xml_path))
            rid_to_target: dict[str, str] = {
                rel.attrib.get("Id", ""): rel.attrib.get("Target", "") for rel in rels_root
            }

            # layer_data.json에서 기대 회전각 수 확인
            layer_json_path = E2E_JOB_DIR / "layers" / f"slide_{s_idx:03d}" / "layer_data.json"
            expected_rots: list[float] = []
            if layer_json_path.exists():
                ldata = json.loads(layer_json_path.read_text(encoding="utf-8"))
                texts_sorted = sorted(
                    [t for t in (ldata.get("texts") or []) if t.get("visible", True) is not False and str(t.get("text", "")).strip()],
                    key=lambda t: (int(t.get("z_index", 100)), str(t.get("id", ""))),
                )
                for t in texts_sorted:
                    rot_deg = float(t.get("rotation_deg") if t.get("rotation_deg") is not None else (t.get("rotation") or 0.0))
                    expected_rots.append(rot_deg)
                    if abs(rot_deg) > 0.5:
                        rotated_tbs_expected += 1

            spTree = root.find("p:cSld/p:spTree", NS)
            assert spTree is not None

            phase = 0
            pic_count_in_slide = 0
            tb_count_in_slide = 0

            for child in list(spTree):
                tag = child.tag.split("}")[-1]
                if tag in ("nvGrpSpPr", "grpSpPr"):
                    continue

                if tag == "pic":
                    xfrm = child.find("p:spPr/a:xfrm", NS)
                    off = xfrm.find("a:off", NS) if xfrm is not None else None
                    ext = xfrm.find("a:ext", NS) if xfrm is not None else None
                    x = int(off.attrib.get("x", "0")) if off is not None else -1
                    y = int(off.attrib.get("y", "0")) if off is not None else -1
                    cx = int(ext.attrib.get("cx", "0")) if ext is not None else 0
                    cy = int(ext.attrib.get("cy", "0")) if ext is not None else 0

                    blip = child.find("p:blipFill/a:blip", NS)
                    rid = blip.attrib.get(f"{{{NS['r']}}}embed", "") if blip is not None else ""
                    target = rid_to_target.get(rid, "")
                    media_zip_path = (
                        "ppt/" + target.lstrip("../") if target.startswith("../") else f"ppt/slides/{target}"
                    )

                    is_bg = (
                        pic_count_in_slide == 0
                        and x == 0
                        and y == 0
                        and abs(cx - prs.slide_width) <= 2
                        and abs(cy - prs.slide_height) <= 2
                    )

                    if phase == 2:
                        zorder_errors.append(f"슬라이드 {s_idx}: TextBox 이후에 Picture({target}) 등장")

                    if is_bg:
                        total_bg += 1
                        phase = 1
                    else:
                        if phase == 0:
                            zorder_errors.append(f"슬라이드 {s_idx}: 첫 Picture가 전체 크기 배경이 아님")
                            phase = 1
                        total_objs += 1
                        if media_zip_path in zf.namelist():
                            img_bytes = zf.read(media_zip_path)
                            with Image.open(io.BytesIO(img_bytes)) as im:
                                if im.mode != "RGBA":
                                    rgba_errors.append(
                                        f"슬라이드 {s_idx} {media_zip_path}: mode={im.mode} (RGBA 아님)"
                                    )
                                else:
                                    alpha_min, _ = im.getchannel("A").getextrema()
                                    if alpha_min >= 255:
                                        rgba_errors.append(
                                            f"슬라이드 {s_idx} {media_zip_path}: 투명 픽셀 없음 (min_alpha={alpha_min})"
                                        )
                        else:
                            rgba_errors.append(f"슬라이드 {s_idx}: 미디어 누락 {media_zip_path}")

                    pic_count_in_slide += 1

                elif tag == "sp":
                    txBody = child.find("p:txBody", NS)
                    if txBody is not None:
                        phase = 2
                        tb_idx = tb_count_in_slide
                        tb_count_in_slide += 1
                        total_tbs += 1

                        # rotation XML 체크
                        xfrm = child.find("p:spPr/a:xfrm", NS)
                        rot_attr = xfrm.attrib.get("rot") if xfrm is not None else None
                        if rot_attr is not None and int(rot_attr) != 0:
                            rotated_tbs_xml += 1
                        if tb_idx < len(expected_rots):
                            exp_deg = expected_rots[tb_idx]
                            if abs(exp_deg) > 0.5:
                                if rot_attr is None:
                                    rotation_errors.append(
                                        f"슬라이드 {s_idx} TB#{tb_count_in_slide}: 기대 rotation={exp_deg:.1f}deg 이나 XML rot 없음"
                                    )
                                else:
                                    xml_deg = (int(rot_attr) / 60000.0) % 360.0
                                    exp_mod = exp_deg % 360.0
                                    diff = min(abs(xml_deg - exp_mod), 360.0 - abs(xml_deg - exp_mod))
                                    if diff > 0.5:
                                        rotation_errors.append(
                                            f"슬라이드 {s_idx} TB#{tb_count_in_slide}: 기대 {exp_mod:.1f}deg vs XML {xml_deg:.1f}deg"
                                        )

                        bodyPr = txBody.find("a:bodyPr", NS)
                        if bodyPr is None:
                            textbox_margin_errors.append(f"슬라이드 {s_idx} TB#{tb_count_in_slide}: bodyPr 없음")
                            autofit_errors.append(f"슬라이드 {s_idx} TB#{tb_count_in_slide}: bodyPr 없음")
                        else:
                            for attr in ("lIns", "tIns", "rIns", "bIns"):
                                val = bodyPr.attrib.get(attr)
                                if val != "0":
                                    textbox_margin_errors.append(
                                        f"슬라이드 {s_idx} TB#{tb_count_in_slide}: {attr}={val} (기대값 '0')"
                                    )
                            sp_af = bodyPr.find("a:spAutoFit", NS)
                            if sp_af is None:
                                autofit_errors.append(
                                    f"슬라이드 {s_idx} TB#{tb_count_in_slide}: <a:spAutoFit/> 없음"
                                )

                        runs = txBody.findall(".//a:r", NS)
                        if not runs:
                            font_script_errors.append(f"슬라이드 {s_idx} TB#{tb_count_in_slide}: run 없음")
                        for r_idx, r_el in enumerate(runs, start=1):
                            rPr = r_el.find("a:rPr", NS)
                            if rPr is None:
                                font_script_errors.append(
                                    f"슬라이드 {s_idx} TB#{tb_count_in_slide} R#{r_idx}: rPr 없음"
                                )
                                continue
                            tfaces: dict[str, str | None] = {}
                            for script_tag in ("latin", "ea", "cs", "sym"):
                                s_el = rPr.find(f"a:{script_tag}", NS)
                                tfaces[script_tag] = s_el.attrib.get("typeface") if s_el is not None else None
                            vals = [v for v in tfaces.values() if v]
                            if len(vals) != 4 or len(set(vals)) != 1:
                                font_script_errors.append(
                                    f"슬라이드 {s_idx} TB#{tb_count_in_slide} R#{r_idx}: {tfaces}"
                                )
                            else:
                                observed_fonts.add(vals[0])

    res.record(
        cat,
        "Z-order (배경 -> 개체 RGBA -> TextBox)",
        len(zorder_errors) == 0 and total_bg == slide_count and total_objs > 0 and total_tbs > 0,
        f"배경 {total_bg}, 개체 {total_objs}, 텍스트박스 {total_tbs}"
        + (f" | 오류: {zorder_errors[:3]}" if zorder_errors else ""),
    )
    res.record(
        cat,
        "개체 이미지 RGBA 모드 및 투명 픽셀 존재",
        len(rgba_errors) == 0 and total_objs > 0,
        f"검사 개체 {total_objs}개" + (f" | 오류({len(rgba_errors)}건): {rgba_errors[:3]}" if rgba_errors else ""),
    )
    res.record(
        cat,
        "TextBox 여백 0 (lIns=tIns=rIns=bIns=0)",
        len(textbox_margin_errors) == 0 and total_tbs > 0,
        f"검사 TB {total_tbs}개"
        + (f" | 오류({len(textbox_margin_errors)}건): {textbox_margin_errors[:3]}" if textbox_margin_errors else ""),
    )
    res.record(
        cat,
        "TextBox <a:spAutoFit/> 존재",
        len(autofit_errors) == 0 and total_tbs > 0,
        f"검사 TB {total_tbs}개"
        + (f" | 오류({len(autofit_errors)}건): {autofit_errors[:3]}" if autofit_errors else ""),
    )
    res.record(
        cat,
        "TextBox rotation XML 반영 (layer_data.json vs a:xfrm/@rot)",
        len(rotation_errors) == 0,
        f"기대 회전 TB={rotated_tbs_expected}개, XML 반영 TB={rotated_tbs_xml}개"
        + (f" | 오류({len(rotation_errors)}건): {rotation_errors[:3]}" if rotation_errors else ""),
    )
    res.record(
        cat,
        "TextBox a:latin/ea/cs/sym 4종 typeface 일관 주입",
        len(font_script_errors) == 0 and len(observed_fonts) > 0,
        f"적용 typeface={sorted(observed_fonts)}"
        + (f" | 오류({len(font_script_errors)}건): {font_script_errors[:3]}" if font_script_errors else ""),
    )

    # 1-4. PowerPoint COM 열기 검증
    com_ok = False
    com_detail = ""
    try:
        import pythoncom
        import win32com.client

        pythoncom.CoInitialize()
        ppt_app = None
        pres = None
        try:
            ppt_app = win32com.client.DispatchEx("PowerPoint.Application")
            pres = ppt_app.Presentations.Open(
                str(E2E_PPTX_PATH.resolve()),
                ReadOnly=True,
                Untitled=False,
                WithWindow=False,
            )
            com_slide_count = pres.Slides.Count
            com_w = pres.PageSetup.SlideWidth
            com_h = pres.PageSetup.SlideHeight
            com_ok = com_slide_count == slide_count and com_w > 0 and com_h > 0
            com_detail = f"COM 열기 성공: Slides={com_slide_count}, PageSetup={com_w:.1f}x{com_h:.1f}pt"
        finally:
            if pres is not None:
                try:
                    pres.Close()
                except Exception:
                    pass
            if ppt_app is not None:
                try:
                    ppt_app.Quit()
                except Exception:
                    pass
            pythoncom.CoUninitialize()
    except Exception as exc:
        com_detail = f"COM 열기 실패: {exc}"

    res.record(cat, "PowerPoint COM 복구 경고 없이 정상 열기", com_ok, com_detail)


def check_noonnu_fonts(res: CheckResult) -> None:
    cat = "2.NOONNU_FONT"
    from src.font_manager import (
        _get_windows_user_fonts_dir,
        ensure_font_installed,
        list_noonnu_fonts,
    )

    # 2-1. list_noonnu_fonts()
    try:
        all_fonts = list_noonnu_fonts(query="", limit=30)
        q_fonts = list_noonnu_fonts(query="프리텐다드", limit=10)
        list_ok = len(all_fonts) >= 10 and len(q_fonts) >= 1
        res.record(
            cat,
            "list_noonnu_fonts() 전체 및 검색 동작",
            list_ok,
            f"전체 {len(all_fonts)}종, '프리텐다드' 검색 {len(q_fonts)}종",
        )
    except Exception as exc:
        res.record(cat, "list_noonnu_fonts() 전체 및 검색 동작", False, str(exc))
        return

    # 2-2. [F-03 해결 확인] catalog.json 및 list_noonnu_fonts()의 크롤링 항목 display_name이 제작사명이 아닌 실제 서체명인지 확인
    crawled_items = [f for f in all_fonts if str(f.get("font_id", "")).startswith("noonnu_")]
    bad_maker_names = ["고창문화관광재단", "Keris(한국교육학술정보원)", "Design 세창", "윤디자인"]
    bad_hits: list[str] = []
    sample_names: list[str] = []
    for item in crawled_items:
        dn = str(item.get("display_name", ""))
        if len(sample_names) < 5:
            sample_names.append(f"{item['font_id']}={dn}")
        if any(b in dn for b in bad_maker_names) or dn == "백록당" or dn == "진윤":
            bad_hits.append(f"{item['font_id']}='{dn}'")

    catalog_ok = True
    if CATALOG_PATH.exists():
        raw_cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        for item in raw_cat:
            if str(item.get("font_id", "")).startswith("noonnu_"):
                dn = str(item.get("display_name", ""))
                if any(b in dn for b in bad_maker_names) or dn == "백록당" or dn == "진윤":
                    catalog_ok = False
                    if f"{item['font_id']}='{dn}'" not in bad_hits:
                        bad_hits.append(f"catalog:{item['font_id']}='{dn}'")

    res.record(
        cat,
        "[F-03] 크롤링 항목 display_name 실제 서체명 추출 확인",
        len(crawled_items) > 0 and len(bad_hits) == 0 and catalog_ok,
        f"크롤링 {len(crawled_items)}종, 샘플={sample_names}"
        + (f" | 제작사명 잔존: {bad_hits}" if bad_hits else ""),
    )

    # 2-3. 폰트 다운로드·변환·Windows설치·HKCU등록 검증
    test_font_id = "suite"
    try:
        info1 = ensure_font_installed(test_font_id)
        ttf_path = Path(info1["ttf_path"])
        win_path = Path(info1["windows_font_path"])
        fam_name = info1["family_name"]
        full_name = info1["full_name"]

        tt = TTFont(str(ttf_path))
        cmap = tt.getBestCmap() or {}
        has_hangul = 0xAC00 in cmap and 0xD55C in cmap
        tt.close()

        win_dir = _get_windows_user_fonts_dir()
        in_win_dir = win_path.exists() and win_path.parent.resolve() == win_dir.resolve()

        reg_key_path = r"Software\Microsoft\Windows NT\CurrentVersion\Fonts"
        reg_found = False
        reg_matched_entry = ""
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, reg_key_path) as key:
            idx = 0
            while True:
                try:
                    name, val, _ = winreg.EnumValue(key, idx)
                    if str(win_path).lower() == str(val).lower() or full_name.lower() in name.lower():
                        reg_found = True
                        reg_matched_entry = f"{name}={val}"
                        break
                    idx += 1
                except OSError:
                    break

        install_ok = (
            ttf_path.exists()
            and ttf_path.suffix.lower() in (".ttf", ".otf")
            and has_hangul
            and in_win_dir
            and reg_found
            and bool(fam_name)
        )
        res.record(
            cat,
            f"ensure_font_installed('{test_font_id}') 다운로드·변환·Windows설치·HKCU등록",
            install_ok,
            f"family='{fam_name}', full='{full_name}', hangul={has_hangul}, win_file={in_win_dir}, hkcu={reg_found}",
        )

        # 2-4. 중복 설치 멱등성 검증
        mtime_before = win_path.stat().st_mtime
        size_before = win_path.stat().st_size
        info2 = ensure_font_installed(test_font_id)
        mtime_after = win_path.stat().st_mtime
        size_after = win_path.stat().st_size
        idem_ok = (
            info2["family_name"] == info1["family_name"]
            and info2["windows_font_path"] == info1["windows_font_path"]
            and mtime_before == mtime_after
            and size_before == size_after
        )
        res.record(
            cat,
            f"ensure_font_installed('{test_font_id}') 중복 설치 멱등성",
            idem_ok,
            f"재복사 생략(mtime 유지={mtime_before == mtime_after}), family='{info2['family_name']}'",
        )
    except Exception as exc:
        res.record(cat, f"ensure_font_installed('{test_font_id}') 검증", False, f"{exc}\n{traceback.format_exc()}")


def _make_tiny_pptx_bytes() -> bytes:
    prs = Presentation()
    prs.slide_width = Inches(17.7778)
    prs.slide_height = Inches(10.0)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    img = Image.new("RGB", (640, 360), color=(240, 235, 220))
    buf_img = io.BytesIO()
    img.save(buf_img, format="PNG")
    buf_img.seek(0)
    slide.shapes.add_picture(buf_img, 0, 0, width=prs.slide_width, height=prs.slide_height)

    buf_pptx = io.BytesIO()
    prs.save(buf_pptx)
    return buf_pptx.getvalue()


def check_fastapi_endpoints(res: CheckResult) -> None:
    cat = "3.FASTAPI"
    from fastapi.testclient import TestClient
    import app as app_module
    from src.utils import WORKSPACE_DIR, read_json, write_json

    client = TestClient(app_module.app)
    created_job_ids: list[str] = []

    try:
        # 3-1. GET /
        r = client.get("/")
        res.record(
            cat,
            "GET / (웹 UI HTML 반환)",
            r.status_code == 200 and "<html" in r.text.lower(),
            f"status={r.status_code}, len={len(r.text)}",
        )

        # 3-2. GET /api/fonts
        r = client.get("/api/fonts?query=프리텐다드&limit=5")
        data = r.json() if r.status_code == 200 else {}
        res.record(
            cat,
            "GET /api/fonts",
            r.status_code == 200 and data.get("count", 0) >= 1 and isinstance(data.get("fonts"), list),
            f"status={r.status_code}, count={data.get('count')}",
        )

        # 3-3. [F-01 해결 확인] CLI 생성 작업 e2e_test_v2 웹 API 3종 (status, layers, download) 모두 200 OK
        r_v2_st = client.get(f"/api/jobs/{JOB_NAME}/status")
        r_v2_lay = client.get(f"/api/jobs/{JOB_NAME}/slides/1/layers")
        r_v2_dl = client.get(f"/api/jobs/{JOB_NAME}/download")

        v2_st_data = r_v2_st.json() if r_v2_st.status_code == 200 else {}
        v2_lay_data = r_v2_lay.json() if r_v2_lay.status_code == 200 else {}
        f01_ok = (
            r_v2_st.status_code == 200
            and v2_st_data.get("status") == "completed"
            and v2_st_data.get("has_output") is True
            and r_v2_lay.status_code == 200
            and bool(v2_lay_data.get("background_url"))
            and r_v2_dl.status_code == 200
            and len(r_v2_dl.content) > 1000
            and r_v2_dl.content[:2] == b"PK"
        )
        res.record(
            cat,
            f"[F-01] CLI 작업({JOB_NAME}) status/layers/download 모두 200 OK",
            f01_ok,
            f"status={r_v2_st.status_code}({v2_st_data.get('status')}), "
            f"layers={r_v2_lay.status_code}(objs={len(v2_lay_data.get('objects') or [])}, texts={len(v2_lay_data.get('texts') or [])}), "
            f"download={r_v2_dl.status_code}({len(r_v2_dl.content):,} bytes)",
        )

        # 3-4. [F-02 해결 확인] POST /api/fonts/install 미존재 font_id -> 404 반환
        r_nf_font = client.post("/api/fonts/install", json={"font_id": "nonexistent_font_xyz_999"})
        res.record(
            cat,
            "[F-02] POST /api/fonts/install 미존재 font_id 404 반환",
            r_nf_font.status_code == 404,
            f"status={r_nf_font.status_code}, detail={r_nf_font.text[:100]}",
        )

        # 3-5. 4xx 예외 처리 검증
        r_bad_ext = client.post(
            "/api/upload",
            files={"file": ("not_a_pptx.txt", b"hello world", "text/plain")},
        )
        r_empty = client.post(
            "/api/upload",
            files={"file": ("empty.pptx", b"", "application/octet-stream")},
        )
        r_no_job = client.get("/api/jobs/nonexistent999/status")
        r_bad_job_id = client.get("/api/jobs/bad..id/status")
        r_no_layers = client.get("/api/jobs/nonexistent999/slides/1/layers")
        r_no_download = client.get("/api/jobs/nonexistent999/download")
        r_empty_font = client.post("/api/fonts/install", json={"font_id": ""})

        exc_ok = (
            400 <= r_bad_ext.status_code < 500
            and 400 <= r_empty.status_code < 500
            and r_no_job.status_code == 404
            and r_bad_job_id.status_code in (400, 404)
            and r_no_layers.status_code == 404
            and r_no_download.status_code == 404
            and r_empty_font.status_code == 400
        )
        res.record(
            cat,
            "4xx 예외 처리 (비-PPTX, 빈파일, 미존재/잘못된 job_id, 빈 font_id)",
            exc_ok,
            f"bad_ext={r_bad_ext.status_code}, empty={r_empty.status_code}, no_job={r_no_job.status_code}, "
            f"bad_id={r_bad_job_id.status_code}, no_layers={r_no_layers.status_code}, no_dl={r_no_download.status_code}, "
            f"empty_font={r_empty_font.status_code}",
        )

        # 3-6. POST /api/upload (한글·특수문자 파일명) -> status -> export -> download 전체 회귀
        korean_filename = "▶테스트_한글_슬라이드.pptx"
        tiny_bytes = _make_tiny_pptx_bytes()
        r_up = client.post(
            "/api/upload",
            files={
                "file": (
                    korean_filename,
                    tiny_bytes,
                    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                )
            },
        )
        up_data = r_up.json() if r_up.status_code == 200 else {}
        job_id = up_data.get("job_id")
        if job_id:
            created_job_ids.append(job_id)

        up_ok = (
            r_up.status_code == 200
            and bool(job_id)
            and up_data.get("total_slides") == 1
            and up_data.get("original_filename") == korean_filename
        )
        res.record(
            cat,
            "POST /api/upload (한글·특수문자 파일명 업로드 및 이미지화)",
            up_ok,
            f"status={r_up.status_code}, job_id={job_id}, total_slides={up_data.get('total_slides')}",
        )
        if not job_id:
            return

        r_st = client.get(f"/api/jobs/{job_id}/status")
        st_data = r_st.json() if r_st.status_code == 200 else {}
        res.record(
            cat,
            "GET /api/jobs/{id}/status",
            r_st.status_code == 200 and st_data.get("job_id") == job_id and st_data.get("status") == "uploaded",
            f"status={r_st.status_code}, job_status={st_data.get('status')}",
        )

        r_exp_early = client.post(f"/api/jobs/{job_id}/export", json={"font_id": "pretendard"})
        res.record(
            cat,
            "POST /api/jobs/{id}/export (분리 전 호출 시 400 차단)",
            r_exp_early.status_code == 400,
            f"status={r_exp_early.status_code}",
        )

        src_layer_dir = E2E_JOB_DIR / "layers" / "slide_001"
        dst_job_dir = WORKSPACE_DIR / job_id
        dst_layer_dir = dst_job_dir / "layers" / "slide_001"
        shutil.copytree(src_layer_dir, dst_layer_dir, dirs_exist_ok=True)

        ldata = read_json(dst_layer_dir / "layer_data.json")
        ldata["original_image_path"] = str((dst_job_dir / "slides" / "slide_001.png").resolve())
        ldata["background_path"] = str((dst_layer_dir / "background.png").resolve())
        if ldata.get("text_mask_path"):
            ldata["text_mask_path"] = str((dst_layer_dir / "text_mask.png").resolve())
        for obj in ldata.get("objects") or []:
            obj_name = Path(obj["image_path"]).name
            obj["image_path"] = str((dst_layer_dir / "objects" / obj_name).resolve())
        write_json(dst_layer_dir / "layer_data.json", ldata)

        job_meta = app_module._load_job(job_id)
        job_meta["processed_slides"] = [1]
        app_module._save_job(job_id, job_meta)

        r_lay = client.get(f"/api/jobs/{job_id}/slides/1/layers")
        lay_data = r_lay.json() if r_lay.status_code == 200 else {}
        res.record(
            cat,
            "GET /api/jobs/{id}/slides/1/layers",
            r_lay.status_code == 200 and bool(lay_data.get("background_url")),
            f"status={r_lay.status_code}, objs={len(lay_data.get('objects') or [])}, texts={len(lay_data.get('texts') or [])}",
        )

        r_exp = client.post(f"/api/jobs/{job_id}/export", json={"font_id": "pretendard"})
        exp_data = r_exp.json() if r_exp.status_code == 200 else {}
        res.record(
            cat,
            "POST /api/jobs/{id}/export",
            r_exp.status_code == 200 and exp_data.get("status") == "ready" and exp_data.get("slide_count") == 1,
            f"status={r_exp.status_code}, data={exp_data}",
        )

        r_dl = client.get(f"/api/jobs/{job_id}/download")
        cd_header = r_dl.headers.get("content-disposition", "")
        expected_encoded = urllib.parse.quote("▶테스트_한글_슬라이드_MagicLayer.pptx")
        res.record(
            cat,
            "GET /api/jobs/{id}/download (한글 파일명 UTF-8 Content-Disposition 및 PPTX 시그니처)",
            r_dl.status_code == 200
            and len(r_dl.content) > 1000
            and r_dl.content[:2] == b"PK"
            and f"filename*=UTF-8''{expected_encoded}" in cd_header,
            f"status={r_dl.status_code}, bytes={len(r_dl.content):,}, CD={cd_header}",
        )

    finally:
        for jid in created_job_ids:
            jdir = WORKSPACE_DIR / jid
            if jdir.exists():
                shutil.rmtree(jdir, ignore_errors=True)
            with app_module._JOBS_LOCK:
                app_module._JOBS.pop(jid, None)


def main() -> int:
    print("=" * 72)
    print(f"PPTX Magic Layer 2차 기능·E2E·XML 무결성 전수 검수 ({JOB_NAME})")
    print("=" * 72)
    res = CheckResult()

    check_pptx_xml_integrity(res)
    print("-" * 72)
    check_noonnu_fonts(res)
    print("-" * 72)
    check_fastapi_endpoints(res)
    print("=" * 72)

    passed = sum(1 for x in res.items if x["passed"])
    failed = sum(1 for x in res.items if not x["passed"])
    print(f"총 {len(res.items)}개 항목 중 PASS={passed}, FAIL={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
