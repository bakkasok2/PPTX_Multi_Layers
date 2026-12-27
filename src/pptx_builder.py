"""Magic Layer 분리 결과(배경 PNG + 개체 RGBA PNG + TextBox 메타데이터)를
레퍼런스 PPTX와 동일한 계층 구조(Z-order) 및 XML 규격으로 재조립하는 모듈.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Emu, Pt


_ALIGN_MAP = {
    "left": PP_ALIGN.LEFT,
    "center": PP_ALIGN.CENTER,
    "right": PP_ALIGN.RIGHT,
    "justify": PP_ALIGN.JUSTIFY,
}

# PowerPoint 미세 줄바꿈 방지용 텍스트박스 폭 여유 비율 (9%, 원본 1:1 폰트 크기 지원)
TEXTBOX_WIDTH_PAD_RATIO = 0.09
TEXTBOX_WIDTH_PAD_MIN_PX = 6.0
# v7.0 회전 텍스트 적용 임계 각도 (text_ocr.py 스냅 임계 2.2°와 통일)
ROTATION_THRESHOLD_DEG = 2.2

# v2.0~v5.0 계층형 개체 Z-Order 티어 우선순위 (L1 -> L2 -> L3)
_TIER_RANK = {
    "base_surface": 1,
    "diorama_base": 1,
    "diorama_prop": 2,
    "content_card": 2,
    "ui_tile_3d": 3,
    "connector_arrow": 3,
    "diagram_icon": 3,
    "book_prop": 3,
    "ui_glass_bar": 4,
    "ui_ribbon": 4,
    "ui_speech_bubble": 4,
    "foreground_prop": 4,
}


def _resolve_object_sort_key(obj: dict[str, Any]) -> tuple[int, int, float, str]:
    """개체 정렬 2중 안전 키: (tier_rank, z_index, -bbox_area, id)."""
    tier = str(obj.get("layer_tier") or "").strip().lower()
    z_idx = int(obj.get("z_index", 50))
    if tier in _TIER_RANK:
        tier_rank = _TIER_RANK[tier]
    else:
        level = obj.get("layer_level")
        if level == 1 or (level is None and z_idx < 30):
            tier_rank = 1
        elif level == 3 or (level is None and z_idx >= 70):
            tier_rank = 4
        else:
            tier_rank = 2

    bbox = obj.get("bbox") or [0, 0, 0, 0]
    area = float(bbox[2]) * float(bbox[3]) if len(bbox) == 4 else 0.0
    return (tier_rank, z_idx, -area, str(obj.get("id", "")))


def _px_to_emu(px: float, img_dim: int, slide_emu: int) -> int:
    """픽셀 좌표를 EMU 정수로 정밀 변환."""
    if img_dim <= 0:
        return 0
    return int(round((float(px) / float(img_dim)) * float(slide_emu)))


def _parse_hex_color(color_hex: str | None, default: tuple[int, int, int] = (26, 26, 26)) -> RGBColor:
    """#RRGGBB 문자열을 RGBColor로 변환."""
    if not color_hex:
        return RGBColor(*default)
    cleaned = str(color_hex).strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    if len(cleaned) != 6:
        return RGBColor(*default)
    try:
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
        return RGBColor(r, g, b)
    except ValueError:
        return RGBColor(*default)


def _apply_font_xml_all_scripts(
    run,
    family_name: str,
    letter_spacing_spc: int | None = None,
) -> None:
    """PowerPoint 한글 폴백 방지를 위해 a:latin, a:ea, a:cs, a:sym 모두에 폰트명 주입.
    letter_spacing_spc 지정 시 <a:rPr spc="..."/> (1/100 pt 단위) 미세 자간 설정.
    """
    if not family_name:
        return
    run.font.name = family_name
    rPr = run._r.get_or_add_rPr()
    if letter_spacing_spc is not None:
        rPr.set("spc", str(int(letter_spacing_spc)))
    # OOXML 스키마 순서(latin -> ea -> cs -> sym)를 유지하며 업데이트/삽입
    for tag in ("a:latin", "a:ea", "a:cs", "a:sym"):
        el = rPr.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            rPr.append(el)
        el.set("typeface", family_name)


def _ensure_sp_autofit(text_frame) -> None:
    """텍스트 프레임에 <a:spAutoFit/> XML이 확실히 기록되도록 보장."""
    text_frame.auto_size = MSO_AUTO_SIZE.SHAPE_TO_FIT_TEXT
    bodyPr = text_frame._txBody.bodyPr
    # 기존 normAutofit / noAutofit 제거 후 spAutoFit 보장
    for old_tag in ("a:noAutofit", "a:normAutofit"):
        old_el = bodyPr.find(qn(old_tag))
        if old_el is not None:
            bodyPr.remove(old_el)
    if bodyPr.find(qn("a:spAutoFit")) is None:
        bodyPr.append(OxmlElement("a:spAutoFit"))


def _compute_padded_text_bbox(
    bbox: list[float] | tuple[float, float, float, float],
    align: str,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float]:
    """정렬 기준을 유지하면서 텍스트박스 폭에 +3.5% 미세 여유를 부여한다."""
    x, y, w, h = [float(v) for v in bbox]
    w = max(1.0, w)
    h = max(1.0, h)
    pad = max(w * TEXTBOX_WIDTH_PAD_RATIO, TEXTBOX_WIDTH_PAD_MIN_PX)

    if align == "center":
        new_x = x - pad * 0.5
        new_w = w + pad
    elif align == "right":
        new_x = x - pad
        new_w = w + pad
    else:
        new_x = x
        new_w = w + pad

    # 슬라이드 경계 내로 안전 클램핑
    if new_x < 0.0:
        new_w = max(1.0, new_w + new_x)
        new_x = 0.0
    if new_x + new_w > img_w:
        new_w = max(1.0, float(img_w) - new_x)
    if y < 0.0:
        h = max(1.0, h + y)
        y = 0.0
    if y + h > img_h:
        h = max(1.0, float(img_h) - y)

    return new_x, y, new_w, h


def _add_textbox(
    slide,
    txt_item: dict[str, Any],
    img_w: int,
    img_h: int,
    slide_w_emu: int,
    slide_h_emu: int,
    font_override: str | None = None,
) -> None:
    """단일 텍스트 항목을 레퍼런스 동일 XML 규격의 TextBox로 슬라이드에 추가."""
    text_str = str(txt_item.get("text", ""))
    if not text_str.strip():
        return

    bbox = txt_item.get("bbox")
    if not bbox or len(bbox) != 4:
        return

    align_key = str(txt_item.get("align", "left")).lower()
    pp_align = _ALIGN_MAP.get(align_key, PP_ALIGN.LEFT)

    try:
        rotation_deg = float(txt_item.get("rotation_deg") or 0.0)
    except (TypeError, ValueError):
        rotation_deg = 0.0
    is_rotated = abs(rotation_deg) >= ROTATION_THRESHOLD_DEG

    # 개별 텍스트박스 명시 오버라이드 -> 전체 font_override -> 텍스트별 자동 매칭 font_name 순
    item_font_override = txt_item.get("font_override")
    family_name = (
        str(item_font_override).strip()
        if item_font_override
        else (
            str(font_override).strip()
            if font_override
            else str(txt_item.get("font_name") or "Malgun Gothic").strip()
        )
    )
    is_malgun = family_name.strip().lower() in ("malgun gothic", "맑은 고딕")
    base_pt = float(txt_item.get("font_size_pt") or 12.0)
    base_pt = max(4.0, round(base_pt, 1))
    is_bold = bool(txt_item.get("bold", False))
    color_rgb = _parse_hex_color(txt_item.get("color_hex"))
    line_spacing = txt_item.get("line_spacing")
    try:
        line_spacing_val = float(line_spacing) if line_spacing is not None else 1.15
        if line_spacing_val <= 0.5 or line_spacing_val > 4.0:
            line_spacing_val = 1.15
    except (TypeError, ValueError):
        line_spacing_val = 1.15

    # 줄별 텍스트 및 개별 폰트 크기(존재 시) 매핑
    raw_lines = text_str.splitlines()
    if not raw_lines:
        raw_lines = [text_str]

    line_meta = txt_item.get("lines")
    line_pts: list[float] = []
    line_bolds: list[bool] = []
    if isinstance(line_meta, list) and len(line_meta) > 0:
        for idx_l in range(len(raw_lines)):
            if idx_l < len(line_meta) and isinstance(line_meta[idx_l], dict):
                lm = line_meta[idx_l]
                lpt = lm.get("font_size_pt")
                line_pts.append(max(4.0, round(float(lpt), 1)) if lpt else base_pt)
                lbold = lm.get("bold")
                line_bolds.append(bool(lbold) if lbold is not None else is_bold)
            else:
                line_pts.append(base_pt)
                line_bolds.append(is_bold)
    else:
        line_pts = [base_pt] * len(raw_lines)
        line_bolds = [is_bold] * len(raw_lines)

    # 다중 크기 줄 블록에서 컨테이너 오버플로 방지용 줄간격 상한 가드
    if len(line_pts) >= 2 and (max(line_pts) / max(1.0, min(line_pts)) >= 1.25):
        line_spacing_val = min(line_spacing_val, 1.12)

    # 수직 앵커 결정 (명시적 middle 지정 단일 줄이 아니면 MSO_ANCHOR.TOP)
    v_anchor_key = str(txt_item.get("vertical_anchor") or "top").strip().lower()
    if v_anchor_key == "middle" and len(raw_lines) == 1:
        tf_vertical_anchor = MSO_ANCHOR.MIDDLE
    else:
        tf_vertical_anchor = MSO_ANCHOR.TOP

    if is_rotated:
        # v7.0: 정렬(left/center/right) 기준점을 고정한 채 회전 축 u=(cos φ, sin φ) 방향으로
        # 폭 여유 패딩(pad) 중심 보정하여 회전 시 텍스트 시작/끝 위치 틀어짐 방지
        x, y, w, h = [float(v) for v in bbox]
        w = max(1.0, w)
        h = max(1.0, h)
        pad = max(w * TEXTBOX_WIDTH_PAD_RATIO, TEXTBOX_WIDTH_PAD_MIN_PX)
        cx = x + w * 0.5
        cy = y + h * 0.5
        phi = math.radians(rotation_deg)
        ux, uy = math.cos(phi), math.sin(phi)
        if align_key == "left":
            shift_u = pad * 0.5
        elif align_key == "right":
            shift_u = -pad * 0.5
        else:
            shift_u = 0.0
        new_cx = cx + shift_u * ux
        new_cy = cy + shift_u * uy
        px_w = w + pad
        px_h = h
        px_x = new_cx - px_w * 0.5
        px_y = new_cy - px_h * 0.5
    else:
        px_x, px_y, px_w, px_h = _compute_padded_text_bbox(bbox, align_key, img_w, img_h)
        # PowerPoint Malgun Gothic 상단 내부 리딩(Ascent) Y-오프셋 보정:
        # MSO_ANCHOR.TOP 비회전 블록에서 첫 줄 폰트 픽셀 높이의 11%만큼 상향 보정
        if tf_vertical_anchor == MSO_ANCHOR.TOP and slide_h_emu > 0 and img_h > 0:
            slide_h_pt = float(slide_h_emu) / 12700.0
            first_line_font_px = float(line_pts[0]) * (float(img_h) / max(1e-6, slide_h_pt))
            px_y = max(0.0, px_y - float(int(round(0.11 * first_line_font_px))))

    left = Emu(_px_to_emu(px_x, img_w, slide_w_emu))
    top = Emu(_px_to_emu(px_y, img_h, slide_h_emu))
    width = Emu(max(1, _px_to_emu(px_w, img_w, slide_w_emu)))
    height = Emu(max(1, _px_to_emu(px_h, img_h, slide_h_emu)))

    tx_box = slide.shapes.add_textbox(left, top, width, height)
    if is_rotated:
        tx_box.rotation = float(rotation_deg)
    # 기본 테두리/채우기 없음 명시
    tx_box.fill.background()
    tx_box.line.fill.background()

    tf = tx_box.text_frame
    tf.word_wrap = True
    tf.margin_left = Emu(0)
    tf.margin_right = Emu(0)
    tf.margin_top = Emu(0)
    tf.margin_bottom = Emu(0)
    tf.vertical_anchor = tf_vertical_anchor
    _ensure_sp_autofit(tf)

    # Malgun Gothic 폴백 본문(<24pt) 미세 자간 압축(-20 = -0.2pt)으로 줄바꿈 증가 차단, 24pt+ 대형 제목은 자간 압축 해제
    letter_spacing_spc = -20 if (is_malgun and base_pt < 24.0) else None

    for idx, line_text in enumerate(raw_lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = pp_align
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        p.line_spacing = line_spacing_val
        p.font.size = Pt(line_pts[idx])

        run = p.add_run()
        run.text = line_text
        run.font.size = Pt(line_pts[idx])
        run.font.bold = line_bolds[idx]
        run.font.color.rgb = color_rgb
        _apply_font_xml_all_scripts(run, family_name, letter_spacing_spc=letter_spacing_spc)


def build_pptx_from_layers(
    slides_data: list[dict[str, Any]],
    slide_width_emu: int,
    slide_height_emu: int,
    output_pptx_path: str | os.PathLike,
    font_override: str | None = None,
) -> str:
    """분리된 슬라이드 레이어 데이터 목록을 편집 가능한 PPTX 파일로 조립한다.

    엄격한 Z-Order:
      1. 배경 PNG (0, 0, slide_width, slide_height)
      2. 개체 투명 RGBA PNG (z_index 오름차순)
      3. TextBox (z_index 오름차순)

    Args:
        slides_data: 슬라이드별 레이어 딕셔너리 리스트 (`layer_data.json` 포맷)
        slide_width_emu: 원본 슬라이드 너비 (EMU)
        slide_height_emu: 원본 슬라이드 높이 (EMU)
        output_pptx_path: 저장할 PPTX 파일 경로
        font_override: 지정 시 모든 텍스트박스에 이 Windows Family Name을 강제 적용

    Returns:
        저장된 최종 PPTX 파일 절대 경로
    """
    if not slides_data:
        raise ValueError("PPTX로 빌드할 슬라이드 데이터가 비어 있습니다.")

    prs = Presentation()
    prs.slide_width = Emu(int(slide_width_emu))
    prs.slide_height = Emu(int(slide_height_emu))

    # Blank 슬라이드 레이아웃 선택 (보통 index 6)
    blank_layout = prs.slide_layouts[6] if len(prs.slide_layouts) > 6 else prs.slide_layouts[-1]

    # 슬라이드 인덱스 오름차순 정렬
    ordered_slides = sorted(slides_data, key=lambda s: int(s.get("slide_index", 0)))

    for sdata in ordered_slides:
        slide = prs.slides.add_slide(blank_layout)
        img_w = int(sdata.get("image_width") or 1376)
        img_h = int(sdata.get("image_height") or 768)

        # 1단계: 클린 배경 PNG (최하단)
        if sdata.get("include_background", True):
            bg_path = sdata.get("background_path")
            if bg_path and Path(bg_path).exists():
                slide.shapes.add_picture(
                    str(bg_path),
                    Emu(0),
                    Emu(0),
                    width=Emu(int(slide_width_emu)),
                    height=Emu(int(slide_height_emu)),
                )

        # 2단계: 개별 개체 투명 RGBA PNG (v2 계층형 2중 안전 정렬: L1 -> L2 -> L3)
        if sdata.get("include_objects", True):
            objects = list(sdata.get("objects") or [])
            objects.sort(key=_resolve_object_sort_key)
            for obj in objects:
                if obj.get("visible", True) is False:
                    continue
                obj_path = obj.get("image_path")
                bbox = obj.get("bbox")
                if not obj_path or not Path(obj_path).exists() or not bbox or len(bbox) != 4:
                    continue
                ox, oy, ow, oh = [float(v) for v in bbox]
                if ow <= 0 or oh <= 0:
                    continue
                left = Emu(_px_to_emu(ox, img_w, slide_width_emu))
                top = Emu(_px_to_emu(oy, img_h, slide_height_emu))
                width = Emu(max(1, _px_to_emu(ow, img_w, slide_width_emu)))
                height = Emu(max(1, _px_to_emu(oh, img_h, slide_height_emu)))
                slide.shapes.add_picture(str(obj_path), left, top, width=width, height=height)

        # 3단계: 편집 가능 TextBox (최상단, z_index 오름차순)
        if sdata.get("include_texts", True):
            texts = list(sdata.get("texts") or [])
            texts.sort(key=lambda t: (int(t.get("z_index", 100)), str(t.get("id", ""))))
            for txt in texts:
                if txt.get("visible", True) is False:
                    continue
                _add_textbox(
                    slide=slide,
                    txt_item=txt,
                    img_w=img_w,
                    img_h=img_h,
                    slide_w_emu=int(slide_width_emu),
                    slide_h_emu=int(slide_height_emu),
                    font_override=font_override,
                )

    out_path = Path(output_pptx_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return str(out_path)
