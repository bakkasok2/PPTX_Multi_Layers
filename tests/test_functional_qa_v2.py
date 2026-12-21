"""PPTX Magic Layer v2.0 1차 기능·통합·XML 무결성·웹 API/UI 전수 검수 스크립트.

검수자 4 (qa_functional) 전용.
실행:
    python tests/test_functional_qa_v2.py
"""

from __future__ import annotations

import io
import json
import re
import shutil
import sys
import time
import traceback
import urllib.parse
import winreg
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
from fontTools.ttLib import TTFont
from pptx import Presentation
from pptx.util import Inches

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

NS = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}

TARGETS = [
    {"job_id": "pivot_v3_r4", "expected_slides": 6, "slide_indices": [1, 2, 6, 8, 9, 11]},
]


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


def _get_hkcu_fonts_map() -> dict[str, str]:
    reg_map: dict[str, str] = {}
    reg_key_path = r"Software\Microsoft\Windows NT\CurrentVersion\Fonts"
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, reg_key_path) as key:
            idx = 0
            while True:
                try:
                    name, val, _ = winreg.EnumValue(key, idx)
                    reg_map[name.lower()] = str(val)
                    idx += 1
                except OSError:
                    break
    except OSError:
        pass
    return reg_map


def _open_pptx_with_com_retry(pptx_path: Path, expected_slides: int, max_retries: int = 3) -> tuple[bool, str]:
    """PowerPoint COM 경합 시 3초 대기 재시도하며 복구 경고 없이 정상 열기 검증."""
    import pythoncom
    import win32com.client

    last_err = ""
    for attempt in range(1, max_retries + 1):
        pythoncom.CoInitialize()
        ppt_app = None
        pres = None
        try:
            ppt_app = win32com.client.DispatchEx("PowerPoint.Application")
            pres = ppt_app.Presentations.Open(
                str(pptx_path.resolve()),
                ReadOnly=True,
                Untitled=False,
                WithWindow=False,
            )
            cnt = pres.Slides.Count
            w_pt = pres.PageSetup.SlideWidth
            h_pt = pres.PageSetup.SlideHeight
            ok = cnt == expected_slides and w_pt > 0 and h_pt > 0
            return ok, f"COM 열기 성공(시도 {attempt}): Slides={cnt}, PageSetup={w_pt:.1f}x{h_pt:.1f}pt"
        except Exception as exc:
            last_err = str(exc)
            if attempt < max_retries:
                time.sleep(3.0)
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
    return False, f"COM 열기 실패({max_retries}회 시도): {last_err}"


def _compute_same_level_mask_iou_violations(layer_data: dict[str, Any], threshold: float = 0.25) -> tuple[int, list[str], float]:
    """동일 layer_level 내 개체 쌍들의 실제 알파 마스크 IoU를 계산해 threshold 이상 위반 건수 반환."""
    img_w = int(layer_data.get("image_width") or 1376)
    img_h = int(layer_data.get("image_height") or 768)
    objs = [o for o in (layer_data.get("objects") or []) if o.get("visible", True) is not False]

    # 계층별로 그룹핑
    by_level: dict[int, list[dict[str, Any]]] = {}
    for o in objs:
        lvl = int(o.get("layer_level", 1))
        by_level.setdefault(lvl, []).append(o)

    violations: list[str] = []
    max_iou = 0.0
    pair_count = 0

    for lvl, group in by_level.items():
        if len(group) < 2:
            continue
        # 각 개체의 전체 캔버스 boolean 마스크 생성
        masks: list[tuple[str, tuple[int, int, int, int], np.ndarray]] = []
        for o in group:
            p = Path(str(o.get("image_path", "")))
            bbox = o.get("bbox")
            if not p.exists() or not bbox or len(bbox) != 4:
                continue
            bx, by, bw, bh = [int(round(float(v))) for v in bbox]
            if bw <= 0 or bh <= 0:
                continue
            with Image.open(p) as im:
                rgba = im.convert("RGBA")
                if rgba.size != (bw, bh):
                    rgba = rgba.resize((bw, bh), Image.Resampling.NEAREST)
                alpha = np.array(rgba.getchannel("A")) > 127
            canvas = np.zeros((img_h, img_w), dtype=bool)
            x0, y0 = max(0, bx), max(0, by)
            x1, y1 = min(img_w, bx + bw), min(img_h, by + bh)
            if x1 > x0 and y1 > y0:
                canvas[y0:y1, x0:x1] = alpha[y0 - by : y1 - by, x0 - bx : x1 - bx]
                masks.append((str(o.get("id")), (x0, y0, x1, y1), canvas))

        for i in range(len(masks)):
            id_a, bb_a, m_a = masks[i]
            for j in range(i + 1, len(masks)):
                id_b, bb_b, m_b = masks[j]
                pair_count += 1
                # 빠른 bbox 교차 사전 필터
                if bb_a[2] <= bb_b[0] or bb_b[2] <= bb_a[0] or bb_a[3] <= bb_b[1] or bb_b[3] <= bb_a[1]:
                    continue
                inter = int(np.logical_and(m_a, m_b).sum())
                if inter == 0:
                    continue
                union = int(np.logical_or(m_a, m_b).sum())
                iou = inter / float(union) if union > 0 else 0.0
                if iou > max_iou:
                    max_iou = iou
                if iou >= threshold:
                    violations.append(f"L{lvl} {id_a}&{id_b}: IoU={iou:.3f}")

    return pair_count, violations, max_iou


def check_target_pptx(res: CheckResult, job_id: str, expected_slides: int, slide_indices: list[int]) -> None:
    cat = f"1.PPTX[{job_id}]"
    job_dir = PROJECT_ROOT / "workspace" / "jobs" / job_id
    pptx_path = job_dir / "output.pptx"

    if not pptx_path.exists():
        res.record(cat, "산출물 파일 존재", False, f"파일 없음: {pptx_path}")
        return
    res.record(cat, "산출물 파일 존재 및 크기", pptx_path.stat().st_size > 0, f"{pptx_path.stat().st_size:,} bytes")

    prs = Presentation(str(pptx_path))
    w_in = prs.slide_width / 914400.0
    h_in = prs.slide_height / 914400.0
    res.record(
        cat,
        "슬라이드 규격(17.78x10.00 in) 및 슬라이드 수",
        abs(w_in - 17.7778) < 0.02 and abs(h_in - 10.0) < 0.02 and len(prs.slides) == expected_slides,
        f"{w_in:.4f}x{h_in:.4f} in, slides={len(prs.slides)} (기대 {expected_slides})",
    )

    from src.font_manager import _get_windows_user_fonts_dir

    win_fonts_dir = _get_windows_user_fonts_dir()
    hkcu_fonts = _get_hkcu_fonts_map()

    zorder_errors: list[str] = []
    rgba_errors: list[str] = []
    margin_errors: list[str] = []
    autofit_errors: list[str] = []
    rotation_errors: list[str] = []
    font_policy_errors: list[str] = []
    noonnu_install_errors: list[str] = []
    iou_violations_all: list[str] = []

    total_bg = 0
    total_objs = 0
    total_tbs = 0
    rotated_expected = 0
    rotated_xml = 0
    max_iou_overall = 0.0
    total_pairs = 0

    observed_fonts: set[str] = set()
    title_count = 0
    gothic_count = 0
    noonnu_count = 0
    noonnu_checked_fonts: set[str] = set()

    with zipfile.ZipFile(str(pptx_path), "r") as zf:
        for xml_slide_num, orig_slide_idx in enumerate(slide_indices, start=1):
            slide_xml_path = f"ppt/slides/slide{xml_slide_num}.xml"
            rels_xml_path = f"ppt/slides/_rels/slide{xml_slide_num}.xml.rels"
            root = ET.fromstring(zf.read(slide_xml_path))
            rels_root = ET.fromstring(zf.read(rels_xml_path))
            rid_to_target = {rel.attrib.get("Id", ""): rel.attrib.get("Target", "") for rel in rels_root}

            layer_json_path = job_dir / "layers" / f"slide_{orig_slide_idx:03d}" / "layer_data.json"
            ldata = json.loads(layer_json_path.read_text(encoding="utf-8"))

            # 동일 계층 Mask IoU 안전망 검사
            p_cnt, v_list, m_iou = _compute_same_level_mask_iou_violations(ldata, threshold=0.25)
            total_pairs += p_cnt
            if m_iou > max_iou_overall:
                max_iou_overall = m_iou
            for v in v_list:
                iou_violations_all.append(f"slide_{orig_slide_idx:03d} {v}")

            # 기대 개체 순서 (layer_level, z_index, id)
            expected_objs = sorted(
                [o for o in (ldata.get("objects") or []) if o.get("visible", True) is not False and o.get("image_path") and Path(o["image_path"]).exists()],
                key=lambda o: (int(o.get("layer_level", 1)), int(o.get("z_index", 10)), str(o.get("id", ""))),
            )
            # 기대 텍스트 순서 (z_index, id)
            expected_texts = sorted(
                [t for t in (ldata.get("texts") or []) if t.get("visible", True) is not False and str(t.get("text", "")).strip()],
                key=lambda t: (int(t.get("z_index", 100)), str(t.get("id", ""))),
            )

            spTree = root.find("p:cSld/p:spTree", NS)
            assert spTree is not None

            phase = 0
            pic_idx = 0
            tb_idx = 0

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
                        pic_idx == 0
                        and x == 0
                        and y == 0
                        and abs(cx - prs.slide_width) <= 2
                        and abs(cy - prs.slide_height) <= 2
                    )
                    if phase == 2:
                        zorder_errors.append(f"s{orig_slide_idx}: TextBox 이후 Picture({target}) 등장")

                    if is_bg:
                        total_bg += 1
                        phase = 1
                    else:
                        if phase == 0:
                            zorder_errors.append(f"s{orig_slide_idx}: 첫 Picture가 배경이 아님")
                            phase = 1
                        total_objs += 1
                        if media_zip_path in zf.namelist():
                            with Image.open(io.BytesIO(zf.read(media_zip_path))) as im:
                                if im.mode != "RGBA":
                                    rgba_errors.append(f"s{orig_slide_idx} {media_zip_path}: mode={im.mode}")
                                else:
                                    a_min, _ = im.getchannel("A").getextrema()
                                    if a_min >= 255:
                                        rgba_errors.append(f"s{orig_slide_idx} {media_zip_path}: 투명픽셀 없음")
                        else:
                            rgba_errors.append(f"s{orig_slide_idx}: 미디어 누락 {media_zip_path}")
                    pic_idx += 1

                elif tag == "sp":
                    txBody = child.find("p:txBody", NS)
                    if txBody is None:
                        continue
                    phase = 2
                    exp_txt = expected_texts[tb_idx] if tb_idx < len(expected_texts) else None
                    tb_idx += 1
                    total_tbs += 1

                    # rotation 검사
                    xfrm = child.find("p:spPr/a:xfrm", NS)
                    rot_attr = xfrm.attrib.get("rot") if xfrm is not None else None
                    if rot_attr is not None and int(rot_attr) != 0:
                        rotated_xml += 1
                    if exp_txt is not None:
                        exp_deg = float(exp_txt.get("rotation_deg") or 0.0)
                        if abs(exp_deg) > 0.5:
                            rotated_expected += 1
                            if rot_attr is None:
                                rotation_errors.append(f"s{orig_slide_idx} {exp_txt['id']}: rot 없음 (기대 {exp_deg})")
                            else:
                                xml_deg = (int(rot_attr) / 60000.0) % 360.0
                                exp_mod = exp_deg % 360.0
                                diff = min(abs(xml_deg - exp_mod), 360.0 - abs(xml_deg - exp_mod))
                                if diff > 0.5:
                                    rotation_errors.append(f"s{orig_slide_idx} {exp_txt['id']}: {xml_deg:.1f} vs {exp_mod:.1f}")

                    # 여백 0 & spAutoFit
                    bodyPr = txBody.find("a:bodyPr", NS)
                    if bodyPr is None:
                        margin_errors.append(f"s{orig_slide_idx} TB#{tb_idx}: bodyPr 없음")
                        autofit_errors.append(f"s{orig_slide_idx} TB#{tb_idx}: bodyPr 없음")
                    else:
                        for attr in ("lIns", "tIns", "rIns", "bIns"):
                            if bodyPr.attrib.get(attr) != "0":
                                margin_errors.append(f"s{orig_slide_idx} TB#{tb_idx}: {attr}={bodyPr.attrib.get(attr)}")
                        if bodyPr.find("a:spAutoFit", NS) is None:
                            autofit_errors.append(f"s{orig_slide_idx} TB#{tb_idx}: spAutoFit 없음")

                    # 혼합 서체 정책 및 4종 typeface 검증
                    runs = txBody.findall(".//a:r", NS)
                    if not runs:
                        font_policy_errors.append(f"s{orig_slide_idx} TB#{tb_idx}: run 없음")
                        continue

                    for r_idx, r_el in enumerate(runs, start=1):
                        rPr = r_el.find("a:rPr", NS)
                        if rPr is None:
                            font_policy_errors.append(f"s{orig_slide_idx} TB#{tb_idx} R#{r_idx}: rPr 없음")
                            continue
                        tfaces = {}
                        for st in ("latin", "ea", "cs", "sym"):
                            s_el = rPr.find(f"a:{st}", NS)
                            tfaces[st] = s_el.attrib.get("typeface") if s_el is not None else None
                        vals = [v for v in tfaces.values() if v]
                        if len(vals) != 4 or len(set(vals)) != 1:
                            font_policy_errors.append(f"s{orig_slide_idx} TB#{tb_idx} R#{r_idx}: 4종 불일치 {tfaces}")
                            continue
                        tf_name = vals[0]
                        observed_fonts.add(tf_name)

                        if exp_txt is not None and r_idx == 1:
                            role = str(exp_txt.get("role") or "")
                            is_title = bool(exp_txt.get("is_title")) or role == "title"
                            d_style = str(exp_txt.get("detected_style") or "")
                            f_src = str(exp_txt.get("font_source") or "")
                            exp_fname = str(exp_txt.get("font_name") or "")
                            b_attr = rPr.attrib.get("b")

                            if tf_name != exp_fname:
                                font_policy_errors.append(
                                    f"s{orig_slide_idx} {exp_txt['id']}: XML typeface='{tf_name}' != JSON '{exp_fname}'"
                                )

                            if is_title:
                                title_count += 1
                                if tf_name != "Malgun Gothic" or b_attr != "1":
                                    font_policy_errors.append(
                                        f"s{orig_slide_idx} {exp_txt['id']}(title): typeface='{tf_name}', b='{b_attr}' (기대 Malgun Gothic + b=1)"
                                    )
                            elif d_style == "gothic" and f_src == "system":
                                gothic_count += 1
                                if tf_name != "Malgun Gothic":
                                    font_policy_errors.append(
                                        f"s{orig_slide_idx} {exp_txt['id']}(gothic): typeface='{tf_name}' (기대 Malgun Gothic)"
                                    )
                            elif f_src == "noonnu":
                                noonnu_count += 1
                                fid = str(exp_txt.get("font_id") or "")
                                if fid and fid not in noonnu_checked_fonts:
                                    noonnu_checked_fonts.add(fid)
                                    # 실제 OS 설치 및 한글 cmap 확인
                                    local_ttf = None
                                    for ext in (".ttf", ".otf"):
                                        cand = PROJECT_ROOT / "fonts" / f"{fid}{ext}"
                                        if cand.exists():
                                            local_ttf = cand
                                            break
                                    if local_ttf is None:
                                        noonnu_install_errors.append(f"{fid}: 로컬 폰트 파일 없음")
                                    else:
                                        tt = TTFont(str(local_ttf))
                                        cmap = tt.getBestCmap() or {}
                                        has_kr = 0xAC00 in cmap and 0xD55C in cmap
                                        has_valid_name_id = any(
                                            r.nameID in (1, 16) and r.toUnicode().strip()
                                            for r in tt["name"].names
                                        )
                                        tt.close()
                                        win_exists = (win_fonts_dir / local_ttf.name).exists()
                                        reg_exists = any(
                                            local_ttf.name.lower() in v.lower() or tf_name.lower() in k
                                            for k, v in hkcu_fonts.items()
                                        )
                                        if not (has_kr and has_valid_name_id and win_exists and reg_exists):
                                            noonnu_install_errors.append(
                                                f"{fid}({tf_name}): kr={has_kr}, nameID1/16={has_valid_name_id}, win={win_exists}, hkcu={reg_exists}"
                                            )

            # 개체 수 일치 확인
            actual_obj_pics = pic_idx - (1 if total_bg > 0 else 0)
            if actual_obj_pics != len(expected_objs):
                zorder_errors.append(
                    f"s{orig_slide_idx}: XML 개체 수({actual_obj_pics}) != JSON 개체 수({len(expected_objs)})"
                )

    res.record(
        cat,
        "계층형 Z-order (배경 -> 개체 RGBA -> TextBox)",
        len(zorder_errors) == 0 and total_bg == expected_slides and total_objs > 0 and total_tbs > 0,
        f"배경 {total_bg}, 개체 {total_objs}, TB {total_tbs}"
        + (f" | 오류: {zorder_errors[:3]}" if zorder_errors else ""),
    )
    res.record(
        cat,
        "개체 RGBA 모드 및 투명 픽셀 존재",
        len(rgba_errors) == 0 and total_objs > 0,
        f"검사 개체 {total_objs}개" + (f" | 오류: {rgba_errors[:3]}" if rgba_errors else ""),
    )
    res.record(
        cat,
        "동일 계층 개체 간 Mask IoU < 0.25 안전망",
        len(iou_violations_all) == 0,
        f"검사 쌍 {total_pairs}개, max_IoU={max_iou_overall:.3f}"
        + (f" | 위반({len(iou_violations_all)}건): {iou_violations_all[:5]}" if iou_violations_all else ""),
    )
    res.record(
        cat,
        "TextBox 여백 0 / spAutoFit / rotation XML 일치",
        len(margin_errors) == 0 and len(autofit_errors) == 0 and len(rotation_errors) == 0,
        f"TB {total_tbs}개, 회전 기대={rotated_expected}/XML={rotated_xml}"
        + (f" | 오류: {(margin_errors + autofit_errors + rotation_errors)[:3]}" if (margin_errors or autofit_errors or rotation_errors) else ""),
    )
    res.record(
        cat,
        "혼합 서체 정책 & 4종 typeface XML 무결성 (제목=맑은고딕Bold, 고딕=맑은고딕, 눈누=유사서체)",
        len(font_policy_errors) == 0 and len(noonnu_install_errors) == 0 and len(observed_fonts) > 0,
        f"적용 서체={sorted(observed_fonts)} (title={title_count}, gothic={gothic_count}, noonnu={noonnu_count})"
        + (f" | 정책오류: {font_policy_errors[:3]}" if font_policy_errors else "")
        + (f" | 눈누설치오류: {noonnu_install_errors[:3]}" if noonnu_install_errors else ""),
    )

    com_ok, com_detail = _open_pptx_with_com_retry(pptx_path, expected_slides=expected_slides, max_retries=3)
    res.record(cat, "PowerPoint COM 열기 (재시도 포함)", com_ok, com_detail)


def _extract_slide_fonts_and_bold(pptx_bytes: bytes) -> list[dict[str, Any]]:
    """PPTX 바이트에서 첫 슬라이드 각 TextBox의 (text, typeface, bold) 목록 추출."""
    out = []
    with zipfile.ZipFile(io.BytesIO(pptx_bytes), "r") as zf:
        root = ET.fromstring(zf.read("ppt/slides/slide1.xml"))
        for sp in root.findall(".//p:spTree/p:sp", NS):
            txBody = sp.find("p:txBody", NS)
            if txBody is None:
                continue
            r = txBody.find(".//a:r", NS)
            if r is None:
                continue
            rPr = r.find("a:rPr", NS)
            t_el = r.find("a:t", NS)
            latin = rPr.find("a:latin", NS) if rPr is not None else None
            ea = rPr.find("a:ea", NS) if rPr is not None else None
            out.append(
                {
                    "text": t_el.text if t_el is not None else "",
                    "latin": latin.attrib.get("typeface") if latin is not None else None,
                    "ea": ea.attrib.get("typeface") if ea is not None else None,
                    "bold": rPr.attrib.get("b") if rPr is not None else None,
                }
            )
    return out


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


def check_fastapi_v2(res: CheckResult) -> None:
    cat = "2.FASTAPI_V2"
    from fastapi.testclient import TestClient
    import app as app_module
    from src.utils import WORKSPACE_DIR, read_json, write_json

    client = TestClient(app_module.app)
    created_job_ids: list[str] = []

    try:
        # 2-1. 두 v2 CLI 작업 웹 조회 (status, layers 확장 메타데이터, download)
        for t in TARGETS:
            jid = t["job_id"]
            first_s = t["slide_indices"][0]
            r_st = client.get(f"/api/jobs/{jid}/status")
            r_lay = client.get(f"/api/jobs/{jid}/slides/{first_s}/layers")
            r_dl = client.get(f"/api/jobs/{jid}/download")

            lay_data = r_lay.json() if r_lay.status_code == 200 else {}
            objs = lay_data.get("objects") or []
            txts = lay_data.get("texts") or []
            has_obj_meta = all("layer_tier" in o and "layer_level" in o for o in objs) if objs else False
            has_txt_meta = all("font_reason" in x and "role" in x and "font_source" in x for x in txts) if txts else False

            ok = (
                r_st.status_code == 200
                and r_lay.status_code == 200
                and r_dl.status_code == 200
                and r_dl.content[:2] == b"PK"
                and has_obj_meta
                and has_txt_meta
            )
            res.record(
                cat,
                f"CLI 작업({jid}) status/layers(확장메타)/download 200 OK",
                ok,
                f"status={r_st.status_code}, layers={r_lay.status_code}(obj_meta={has_obj_meta}, txt_meta={has_txt_meta}), "
                f"dl={r_dl.status_code}({len(r_dl.content):,}B)",
            )

        # 2-2. 임시 업로드 Job으로 font_mode=auto vs override & text_edits 개별 서체/Bold XML 반영 검증
        korean_filename = "▶v2_회귀테스트_슬라이드.pptx"
        r_up = client.post(
            "/api/upload",
            files={
                "file": (
                    korean_filename,
                    _make_tiny_pptx_bytes(),
                    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                )
            },
        )
        up_data = r_up.json() if r_up.status_code == 200 else {}
        job_id = up_data.get("job_id")
        if job_id:
            created_job_ids.append(job_id)

        res.record(
            cat,
            "POST /api/upload (한글 파일명) 및 /status",
            r_up.status_code == 200 and bool(job_id) and client.get(f"/api/jobs/{job_id}/status").status_code == 200,
            f"status={r_up.status_code}, job_id={job_id}",
        )
        if not job_id:
            return

        # pivot_v3_r4의 slide_006 레이어를 임시 Job의 slide_001로 복사
        src_layer_dir = PROJECT_ROOT / "workspace" / "jobs" / "pivot_v3_r4" / "layers" / "slide_006"
        dst_job_dir = WORKSPACE_DIR / job_id
        dst_layer_dir = dst_job_dir / "layers" / "slide_001"
        shutil.copytree(src_layer_dir, dst_layer_dir, dirs_exist_ok=True)
        ldata = read_json(dst_layer_dir / "layer_data.json")
        ldata["slide_index"] = 1
        ldata["original_image_path"] = str((dst_job_dir / "slides" / "slide_001.png").resolve())
        ldata["background_path"] = str((dst_layer_dir / "background.png").resolve())
        if ldata.get("text_mask_path"):
            ldata["text_mask_path"] = str((dst_layer_dir / "text_mask.png").resolve())
        for obj in ldata.get("objects") or []:
            obj["image_path"] = str((dst_layer_dir / "objects" / Path(obj["image_path"]).name).resolve())
        write_json(dst_layer_dir / "layer_data.json", ldata)

        jm = app_module._load_job(job_id)
        jm["processed_slides"] = [1]
        app_module._save_job(job_id, jm)

        # (A) font_mode="auto" + text_edits(txt_001 개별 서체/Bold/텍스트 수정)
        first_tid = ldata["texts"][0]["id"]
        second_tid = ldata["texts"][1]["id"]
        r_exp_auto = client.post(
            f"/api/jobs/{job_id}/export",
            json={
                "font_mode": "auto",
                "slide_overrides": {
                    "1": {
                        "text_edits": {
                            first_tid: {
                                "text": "개별수정제목",
                                "font_name": "SUITE",
                                "bold": False,
                            },
                            second_tid: {
                                "bold": True,
                            },
                        }
                    }
                },
            },
        )
        r_dl_auto = client.get(f"/api/jobs/{job_id}/download")
        tbs_auto = _extract_slide_fonts_and_bold(r_dl_auto.content) if r_dl_auto.status_code == 200 else []
        tb0 = tbs_auto[0] if len(tbs_auto) > 0 else {}
        tb1 = tbs_auto[1] if len(tbs_auto) > 1 else {}
        auto_ok = (
            r_exp_auto.status_code == 200
            and tb0.get("text") == "개별수정제목"
            and tb0.get("latin") == "SUITE"
            and tb0.get("ea") == "SUITE"
            and tb0.get("bold") == "0"
            and tb1.get("latin") != "SUITE"
            and tb1.get("bold") == "1"
        )
        res.record(
            cat,
            "POST /export font_mode='auto' + text_edits 개별 서체/Bold/텍스트 XML 반영",
            auto_ok,
            f"TB0={tb0}, TB1={tb1}",
        )

        # (B) font_mode="override" (font_id="suite") -> 전체 텍스트 SUITE 강제 통일 확인
        r_exp_ov = client.post(
            f"/api/jobs/{job_id}/export",
            json={"font_mode": "override", "font_id": "suite"},
        )
        r_dl_ov = client.get(f"/api/jobs/{job_id}/download")
        tbs_ov = _extract_slide_fonts_and_bold(r_dl_ov.content) if r_dl_ov.status_code == 200 else []
        ov_fonts = {t["latin"] for t in tbs_ov} | {t["ea"] for t in tbs_ov}
        ov_ok = r_exp_ov.status_code == 200 and len(tbs_ov) > 0 and ov_fonts == {"SUITE"}
        res.record(
            cat,
            "POST /export font_mode='override' (suite) 전체 서체 일괄 반영",
            ov_ok,
            f"status={r_exp_ov.status_code}, XML 서체집합={sorted(ov_fonts)} (TB {len(tbs_ov)}개)",
        )

        # (C) 한글 파일명 UTF-8 Content-Disposition 및 기존 4xx 예외 회귀
        cd = r_dl_ov.headers.get("content-disposition", "")
        exp_enc = urllib.parse.quote("▶v2_회귀테스트_슬라이드_MagicLayer.pptx")
        r_bad_ext = client.post("/api/upload", files={"file": ("a.txt", b"abc", "text/plain")})
        r_empty = client.post("/api/upload", files={"file": ("a.pptx", b"", "application/octet-stream")})
        r_no_job = client.get("/api/jobs/nonexistent999/status")
        r_nf_font = client.post("/api/fonts/install", json={"font_id": "nonexistent_font_xyz_999"})
        r_empty_font = client.post("/api/fonts/install", json={"font_id": ""})

        reg_ok = (
            f"filename*=UTF-8''{exp_enc}" in cd
            and r_bad_ext.status_code == 400
            and r_empty.status_code == 400
            and r_no_job.status_code == 404
            and r_nf_font.status_code == 404
            and r_empty_font.status_code == 400
        )
        res.record(
            cat,
            "한글 UTF-8 다운로드 헤더 및 4xx 예외 처리(F-02 포함) 회귀",
            reg_ok,
            f"bad_ext={r_bad_ext.status_code}, empty={r_empty.status_code}, no_job={r_no_job.status_code}, "
            f"nf_font={r_nf_font.status_code}, empty_font={r_empty_font.status_code}",
        )
    finally:
        for jid in created_job_ids:
            jdir = WORKSPACE_DIR / jid
            if jdir.exists():
                shutil.rmtree(jdir, ignore_errors=True)
            with app_module._JOBS_LOCK:
                app_module._JOBS.pop(jid, None)


def check_ui_static_html(res: CheckResult) -> None:
    cat = "3.WEB_UI"
    import app as app_module

    html_path = PROJECT_ROOT / "static" / "index.html"
    if not html_path.exists():
        res.record(cat, "static/index.html 존재", False, "파일 없음")
        return
    html = html_path.read_text(encoding="utf-8")

    # 3-1. 단독 검수 프리셋 바 및 서체 근거 표시 요소 존재 확인
    preset_keywords = ["배경", "개체", "텍스트"]
    has_presets = all(k in html for k in preset_keywords) and (
        "solo" in html.lower() or "preset" in html.lower() or "단독" in html
    )
    has_font_reason = "font_reason" in html
    has_font_mode = "font_mode" in html
    res.record(
        cat,
        "단독 검수 프리셋 바 + font_reason + font_mode UI 연동 요소 존재",
        has_presets and has_font_reason and has_font_mode,
        f"presets={has_presets}, font_reason={has_font_reason}, font_mode={has_font_mode}",
    )

    # 3-2. index.html 내 fetch('/api/...') 경로와 app.py 실제 라우트 대조
    registered_routes = [getattr(r, "path", "") for r in app_module.app.routes]
    fetch_urls = re.findall(r"fetch\(\s*[`'\"](/api/[^`'\"\?]+)", html)
    unmatched: list[str] = []
    for raw_url in fetch_urls:
        # JS 템플릿 리터럴 ${...} 를 경로 파라미터 패턴으로 변환
        norm = re.sub(r"\$\{[^}]+\}", "{param}", raw_url)
        matched = False
        for route in registered_routes:
            route_norm = re.sub(r"\{[^}]+\}", "{param}", route)
            if norm == route_norm:
                matched = True
                break
        if not matched:
            unmatched.append(raw_url)

    res.record(
        cat,
        "static/index.html API 호출 경로 <-> app.py 라우트 100% 일치",
        len(fetch_urls) > 0 and len(unmatched) == 0,
        f"검사 경로 {len(fetch_urls)}건" + (f" | 불일치: {unmatched}" if unmatched else ""),
    )


def main() -> int:
    print("=" * 76)
    print("PPTX Magic Layer v2.0 1차 기능·통합·XML 무결성·웹 API/UI 전수 검수")
    print("=" * 76)
    res = CheckResult()

    for t in TARGETS:
        check_target_pptx(res, t["job_id"], t["expected_slides"], t["slide_indices"])
        print("-" * 76)

    check_fastapi_v2(res)
    print("-" * 76)
    check_ui_static_html(res)
    print("=" * 76)

    passed = sum(1 for x in res.items if x["passed"])
    failed = sum(1 for x in res.items if not x["passed"])
    print(f"총 {len(res.items)}개 항목 중 PASS={passed}, FAIL={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
