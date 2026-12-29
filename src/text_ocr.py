"""한글 고정밀 OCR(RapidOCR 한국어 ONNX + use_cls=False + 2-Pass), 스마트 서체 자동 매칭, 과잉 병합 차단 및 2-Tier 텍스트 마스크 생성 모듈."""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from rapidocr_onnxruntime import RapidOCR

from src.font_calibrator import calibrate_font_size_pt, extract_ink_mask_and_attributes
from src.font_classifier import classify_text_style
from src.font_manager import ensure_font_installed, get_system_malgun_font
from src.korean_postcorrect import (
    apply_korean_ocr_rules,
    postcorrect_slide_textboxes,
    recover_hanja_in_parentheses,
)
from src.utils import MODELS_DIR, imread_unicode, imwrite_unicode
from src.win_ocr import recognize_crops_batch_winrt

logger = logging.getLogger(__name__)

KOREAN_REC_URL = "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/korean/rec.onnx"
KOREAN_DICT_URL = "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/korean/dict.txt"
KOREAN_REC_PATH = MODELS_DIR / "korean_rec.onnx"
KOREAN_DICT_PATH = MODELS_DIR / "korean_dict.txt"

_OCR_ENGINE: RapidOCR | None = None


def _ensure_korean_ocr_models() -> tuple[Path | None, Path | None]:
    """한국어 전용 PaddleOCR ONNX 인식 모델 및 사전을 models/ 폴더에 캐시."""
    for url, dst in ((KOREAN_REC_URL, KOREAN_REC_PATH), (KOREAN_DICT_URL, KOREAN_DICT_PATH)):
        if dst.exists() and dst.stat().st_size > 1024:
            continue
        try:
            logger.info("한국어 OCR 모델 다운로드 중: %s -> %s", url, dst.name)
            resp = requests.get(url, timeout=60, stream=True)
            resp.raise_for_status()
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
            tmp.replace(dst)
        except Exception as e:
            logger.warning("한국어 OCR 모델 다운로드 실패 (%s): %s", url, e)
            return None, None
    return KOREAN_REC_PATH, KOREAN_DICT_PATH


def get_ocr_engine() -> RapidOCR:
    """한국어 모델이 적용된 RapidOCR 싱글톤 엔진 반환 (실패 시 기본 엔진 폴백)."""
    global _OCR_ENGINE
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE

    rec_path, dict_path = _ensure_korean_ocr_models()
    if rec_path and dict_path and rec_path.exists() and dict_path.exists():
        try:
            _OCR_ENGINE = RapidOCR(
                rec_model_path=str(rec_path),
                rec_keys_path=str(dict_path),
                use_cls=False,
                det_box_thresh=0.35,
                det_thresh=0.20,
                det_unclip_ratio=1.65,
            )
            logger.info("RapidOCR 한국어 ONNX 모델 로드 완료 (use_cls=False).")
            return _OCR_ENGINE
        except Exception as e:
            logger.warning("한국어 RapidOCR 초기화 실패, 기본 엔진 폴백: %s", e)

    _OCR_ENGINE = RapidOCR(use_cls=False)
    return _OCR_ENGINE


def _hex_to_rgb(hex_str: str) -> np.ndarray:
    s = hex_str.lstrip("#")
    if len(s) != 6:
        return np.array([34, 34, 34], dtype=np.float32)
    return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float32)


def _color_distance(hex1: str, hex2: str) -> float:
    return float(np.linalg.norm(_hex_to_rgb(hex1) - _hex_to_rgb(hex2)))


# v7.0 회전 텍스트·문단 군집 상수
ROTATION_SNAP_THRESHOLD_DEG = 2.2
ROTATION_MAX_DEG = 45.0
LAB_DELTA_E_THRESHOLD = 25.0
_LATIN_EXT_ACCENT_RE = re.compile(r"[\u00C0-\u024F]")
_COLON_HEADING_PREFIX_RE = re.compile(
    r"^\s*(?:(?:Core|Node\s*[A-Z]|Tier\s*\d+|Step\s*\d+)\b|\d+\.).*:"
)


def _to_rgb_float01(color: str | tuple[int, int, int] | list[float] | np.ndarray) -> np.ndarray:
    """#RRGGBB 문자열 또는 RGB(0~255) 시퀀스를 [0.0, 1.0] float32 (1, 1, 3) 배열로 변환."""
    if isinstance(color, str):
        rgb = _hex_to_rgb(color)
    else:
        rgb = np.asarray(color, dtype=np.float32).reshape(-1)[:3]
    rgb = np.clip(rgb, 0.0, 255.0) / 255.0
    return rgb.reshape(1, 1, 3).astype(np.float32)


def _color_delta_e_lab(
    c1_rgb: str | tuple[int, int, int] | list[float] | np.ndarray,
    c2_rgb: str | tuple[int, int, int] | list[float] | np.ndarray,
) -> float:
    """두 RGB 색상(또는 #RRGGBB 문자열) 간의 CIE Lab ΔE76 색차 계산."""
    lab1 = cv2.cvtColor(_to_rgb_float01(c1_rgb), cv2.COLOR_RGB2Lab)[0, 0]
    lab2 = cv2.cvtColor(_to_rgb_float01(c2_rgb), cv2.COLOR_RGB2Lab)[0, 0]
    return float(np.linalg.norm(lab1 - lab2))


def _has_korean(text: str) -> bool:
    return any("\uac00" <= ch <= "\ud7a3" for ch in text)


_KOREAN_PARTICLES_AFTER_QUOTE = (
    "의", "를", "을", "은", "는", "이", "가", "에", "에서", "와", "과", "로", "으로", "도", "만", "까지", "부터"
)


def _postprocess_korean_spacing(text: str) -> str:
    """OCR 결과에서 구두점/따옴표 쌍/구분자 뒤 띄어쓰기를 정밀 복원 (숫자 소수점/천단위/조사 예외 보호)."""
    if not text:
        return text
    s = text.strip()

    # 1. 구분자 '|' 앞뒤 공백 1칸
    s = re.sub(r"\s*\|\s*", " | ", s)
    # 2. '%' 뒤 한글/영문 (예: 60.2%소멸 -> 60.2% 소멸)
    s = re.sub(r"%(?=[가-힣A-Za-z])", "% ", s)
    # 3. 쉼표/콜론 뒤 공백 (숫자,숫자 천단위 예: 2,500 보호, 한글 뒤 쉼표+숫자 예: '인구,2,500' -> '인구, 2,500')
    s = re.sub(r",(?=[가-힣A-Za-z])", ", ", s)
    s = re.sub(r"(?<=[가-힣A-Za-z]),(?=[0-9])", ", ", s)
    s = re.sub(r":(?=[가-힣A-Za-z0-9])", ": ", s)
    # 4. 마침표 뒤 한글·영문 (숫자.숫자 소수점 0.490 보호)
    s = re.sub(r"\.(?=[가-힣A-Za-z])", ". ", s)

    # 5. 닫는 괄호 뒤 한글·영문 (한국어 조사 제외)
    def _paren_space(m: re.Match) -> str:
        tail = s[m.end():]
        for p in _KOREAN_PARTICLES_AFTER_QUOTE:
            if tail.startswith(p):
                return ")"
        return ") "
    s = re.sub(r"\)(?=[가-힣A-Za-z])", _paren_space, s)

    # 6. 유니코드 여는/닫는 따옴표 방향 보정
    s = re.sub(r"([‘“])\s+", r"\1", s)
    s = re.sub(r"(?<=[가-힣A-Za-z0-9])([‘“])", r" \1", s)
    s = re.sub(r"\s+([’”])", r"\1", s)

    def _close_uquote(m: re.Match) -> str:
        q = m.group(1)
        tail = s[m.end():]
        for p in _KOREAN_PARTICLES_AFTER_QUOTE:
            if tail.startswith(p):
                return q
        return q + " "
    s = re.sub(r"([’”])(?=[가-힣A-Za-z])", _close_uquote, s)

    # 7. ASCII 작은따옴표(') 쌍(Pair) 기반 열기/닫기 정확 구분 (역공백 버그 원천 차단)
    for qch in ("'", '"'):
        if qch not in s:
            continue
        positions = [i for i, ch in enumerate(s) if ch == qch]
        if len(positions) >= 2 and len(positions) % 2 == 0:
            out_parts: list[str] = []
            prev = 0
            for pair_idx, pos in enumerate(positions):
                chunk = s[prev:pos]
                is_open = (pair_idx % 2 == 0)
                if is_open:
                    # 여는 따옴표: 앞 글자와 붙어있으면 공백 추가
                    if chunk and not chunk[-1].isspace() and chunk[-1] not in "([{\n":
                        chunk = chunk + " "
                    out_parts.append(chunk + qch)
                else:
                    # 닫는 따옴표: 내부 끝 공백 제거
                    out_parts.append(chunk.rstrip() + qch)
                prev = pos + 1
            out_parts.append(s[prev:])
            s = "".join(out_parts)
            # 여는 따옴표 직후 불필요 공백 제거 & 닫는 따옴표 직후 조사 외 한글 공백 보장
            # (짝수 쌍을 유니코드 임시 토큰으로 안전 처리)
            tokens = s.split(qch)
            rebuilt = [tokens[0]]
            for ti in range(1, len(tokens)):
                seg = tokens[ti]
                if ti % 2 == 1:
                    # 따옴표 내부 텍스트
                    rebuilt.append(qch + seg.strip())
                else:
                    # 닫는 따옴표 이후 텍스트
                    seg_l = seg.lstrip()
                    need_sp = False
                    if seg_l and (("\uac00" <= seg_l[0] <= "\ud7a3") or seg_l[0].isalpha()):
                        if not any(seg_l.startswith(p) for p in _KOREAN_PARTICLES_AFTER_QUOTE):
                            need_sp = True
                    rebuilt.append(qch + (" " + seg_l if need_sp else seg_l))
            s = "".join(rebuilt)

    # 8. 한영 경계 공백 복원 (예: '간Zero-sum경쟁' -> '간 Zero-sum 경쟁')
    s = re.sub(r"(?<=[가-힣])(?=[A-Z][a-z]{2,})", " ", s)
    s = re.sub(r"(?<=[a-z]{2})(?=[가-힣])", " ", s)

    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def _make_deskewed_crop(img_bgr: np.ndarray, pts: np.ndarray, poly_w: float, poly_h: float) -> np.ndarray:
    """4점 폴리곤을 여백 포함 수평 직사각형 BGR 이미지로 퍼스펙티브 워핑."""
    norm_pts = _normalize_poly_cw(pts)
    pad_x = max(5, int(round(poly_h * 0.25)))
    pad_y = max(1, int(round(poly_h * 0.05))) if poly_h <= 28.0 else max(4, int(round(poly_h * 0.22)))
    uw = max(12, int(round(poly_w)) + pad_x * 2)
    uh = max(10, int(round(poly_h)) + pad_y * 2)
    dst_pts = np.array(
        [
            [pad_x, pad_y],
            [pad_x + poly_w, pad_y],
            [pad_x + poly_w, pad_y + poly_h],
            [pad_x, pad_y + poly_h],
        ],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(norm_pts, dst_pts)
    return cv2.warpPerspective(
        img_bgr, M, (uw, uh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def _is_subsequence(short_s: str, long_s: str) -> bool:
    """short_s의 모든 문자가 순서대로 long_s에 포함되는지 판별."""
    it = iter(long_s)
    return all(ch in it for ch in short_s)


def _choose_best_ocr_text(
    rapid_text: str,
    rapid_score: float,
    winrt_text: str,
    poly_h: float = 999.0,
) -> str:
    """RapidOCR 결과와 Windows WinRT 한국어 OCR 결과를 엄격한 품질 게이트로 교차 평가.

    원칙:
    - RapidOCR 고신뢰도(>= 0.90) 줄은 이미 정확하므로 절대 WinRT로 파괴하지 않음
      (단, 공백만 더 자연스럽거나 소형 한글(h < 28px)에서 빠진 1글자를 WinRT가 정확히 복원한 경우 예외 허용).
    - RapidOCR 저신뢰도(< 0.90) 한글 줄에서만 WinRT가 잡음/숫자파괴/영문파괴/길이잘림 없이 깨끗할 때 교정 채택.
    """
    rt = (rapid_text or "").strip()
    wt = (winrt_text or "").strip()
    if not wt:
        return rt

    rt_compact = re.sub(r"\s+", "", rt)
    wt_compact = re.sub(r"\s+", "", wt)
    if not rt_compact or not wt_compact:
        return rt

    # 1. 길이 잘림 또는 과도한 환각 방지
    len_ratio = len(wt_compact) / max(1, len(rt_compact))
    if not (0.82 <= len_ratio <= 1.25):
        return rt

    # 2. 영문/숫자 전용 줄은 RapidOCR이 압도적으로 정확
    rt_has_kr = _has_korean(rt)
    wt_has_kr = _has_korean(wt)
    if not rt_has_kr:
        return rt

    # 3. 공백만 다른 동일 문자열이면 띄어쓰기가 더 자연스러운 WinRT 채택 (예: 세컨드홈 -> 세컨드 홈)
    if wt_compact == rt_compact:
        return wt if len(wt) >= len(rt) else rt

    # 4. RapidOCR 고신뢰도(>= 0.90)는 WinRT 오인식 역효과 원천 차단
    #    단, 소형 한글(h < 28px)에서 RapidOCR이 1글자를 통째로 누락(예: vs조사망14.4 -> vs 조사망률 14.4)하거나
    #    숫자 포함 소형 본문(sc < 0.955)에서 1글자만 오타(예: 형균 임금 -> 평균 임금)를 낸 경우 예외적으로 교차 검증 통과
    small_kr_missing_char = (
        poly_h < 28.0
        and rapid_score < 0.975
        and len(wt_compact) == len(rt_compact) + 1
        and _is_subsequence(rt_compact, wt_compact)
    )
    small_kr_single_typo = (
        poly_h < 26.0
        and rapid_score < 0.955
        and len(wt_compact) == len(rt_compact) >= 8
        and any(c.isdigit() for c in rt_compact)
        and sum(a != b for a, b in zip(rt_compact, wt_compact)) == 1
    )
    if rapid_score >= 0.90 and not (small_kr_missing_char or small_kr_single_typo):
        return rt

    # 5. WinRT 잡음(특수문자/비정상 한자) 검사
    def _noise_count(s: str) -> int:
        return sum(
            1
            for c in s
            if not (
                ("\uac00" <= c <= "\ud7a3")
                or c.isalnum()
                or c in ".,:%()[]'\"‘’“”·•-/+=~|?!& "
            )
        )

    if _noise_count(wt) > _noise_count(rt):
        return rt

    # 6. 숫자/영문 대문자 보존 검사 (예: 3,200 -> 갱,200 / AI -> 시 / 1.85 -> 7.8581 차단)
    rt_nums = re.findall(r"\d+(?:[.,]\d+)?", rt)
    wt_nums = re.findall(r"\d+(?:[.,]\d+)?", wt)
    if rt_nums and rt_nums != wt_nums:
        return rt

    rt_eng = re.findall(r"[A-Za-z]{2,}", rt)
    wt_eng = re.findall(r"[A-Za-z]{2,}", wt)
    if rt_eng and len(wt_eng) < len(rt_eng):
        return rt

    # 7. 한글 음절 비율이 RapidOCR 이상이고 잡음이 없을 때만 WinRT 교정 채택
    rt_kr_ratio = sum("\uac00" <= c <= "\ud7a3" for c in rt_compact) / max(1, len(rt_compact))
    wt_kr_ratio = sum("\uac00" <= c <= "\ud7a3" for c in wt_compact) / max(1, len(wt_compact))
    if wt_has_kr and wt_kr_ratio >= rt_kr_ratio - 0.05:
        return wt

    return rt


def _poly_to_bbox(poly: np.ndarray, img_w: int, img_h: int) -> list[int]:
    xs = poly[:, 0]
    ys = poly[:, 1]
    x0 = int(max(0, math.floor(float(xs.min()))))
    y0 = int(max(0, math.floor(float(ys.min()))))
    x1 = int(min(img_w, math.ceil(float(xs.max()))))
    y1 = int(min(img_h, math.ceil(float(ys.max()))))
    return [x0, y0, max(1, x1 - x0), max(1, y1 - y0)]


def _poly_iou_and_contain(poly1: np.ndarray, poly2: np.ndarray) -> tuple[float, float]:
    """기울어진 텍스트도 오삭제 없이 정확히 중복 판별하기 위한 볼록 다각형 기반 IoU/포함률 계산."""
    p1 = poly1.astype(np.float32)
    p2 = poly2.astype(np.float32)
    a1 = float(cv2.contourArea(p1))
    a2 = float(cv2.contourArea(p2))
    if a1 <= 1.0 or a2 <= 1.0:
        return 0.0, 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(p1, p2)
    except Exception:
        inter = 0.0
    if inter <= 0.0:
        return 0.0, 0.0
    union = a1 + a2 - float(inter)
    iou = float(inter) / union if union > 0 else 0.0
    contain = float(inter) / min(a1, a2) if min(a1, a2) > 0 else 0.0
    return iou, contain


def _is_watermark(text: str, bbox: list[int], img_w: int, img_h: int) -> bool:
    """우하단 NotebookLM 등 워터마크 여부 판별."""
    t_low = text.lower().replace(" ", "")
    x, y, w, h = bbox
    if "notebooklm" in t_low or "notebook1m" in t_low:
        return True
    if x >= int(img_w * 0.86) and y >= int(img_h * 0.91) and h <= int(img_h * 0.06):
        return True
    return False


_CLOCK_ROMAN_TOKENS = {
    "I", "II", "III", "IIII", "IV", "V", "VI", "VII", "VIII", "IX",
    "X", "XI", "XII", "XIII", "XL", "XLII", "IIA", "IIIA", "VIIA", "XIIA",
}


def _is_clock_roman_token(text: str) -> bool:
    """시계 문자판 로마숫자(XII, XI, I~X, OCR 오인식 XlII/XLII 등) 토큰 여부 판별."""
    if not text or _has_korean(text):
        return False
    cleaned = re.sub(r"[^0-9A-Za-z|¡]", "", text.strip())
    if not cleaned or len(cleaned) > 6:
        return False
    # OCR 혼동 문자 정규화 (l, 1, |, ¡ -> I)
    norm = (
        cleaned.replace("l", "I")
        .replace("1", "I")
        .replace("|", "I")
        .replace("¡", "I")
        .upper()
    )
    if norm in _CLOCK_ROMAN_TOKENS:
        return True
    if re.fullmatch(r"[IVX]{1,4}", norm):
        return True
    return False


def _is_inside_clock_dial(
    img_bgr: np.ndarray | None,
    feat: dict[str, Any],
    img_w: int,
    img_h: int,
) -> bool:
    """로마숫자 토큰이 회중시계 문자판(황동/금속 베젤 및 기어 고밀도 에지) 내부에 있는지 판별."""
    cx = float(feat["cx"])
    cy = float(feat["cy"])
    poly_h = float(feat["poly_h"])

    # 좌하단/코너 시계 영역 폴백
    if cx < img_w * 0.25 and cy > img_h * 0.65:
        return True
    if img_bgr is None:
        return False

    r = max(int(round(poly_h * 3.5)), 95)
    x0 = max(0, int(round(cx)) - r)
    y0 = max(0, int(round(cy)) - r)
    x1 = min(img_w, int(round(cx)) + r)
    y1 = min(img_h, int(round(cy)) + r)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return False

    patch = img_bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    brass = (
        (hsv[:, :, 0] >= 10)
        & (hsv[:, :, 0] <= 36)
        & (hsv[:, :, 1] >= 38)
        & (hsv[:, :, 2] >= 35)
        & (hsv[:, :, 2] <= 225)
    )
    brass_ratio = float(np.mean(brass))
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    edge_density = float(np.mean(edges > 0))

    # 황동/금속 베젤+기어 특징이 뚜렷하면 시계 문자판 내부로 확정
    if brass_ratio >= 0.08 and edge_density >= 0.07:
        return True
    if cx < img_w * 0.45 and (brass_ratio >= 0.06 or edge_density >= 0.11):
        return True
    return False


def _is_non_text_noise(
    feat: dict[str, Any],
    img_w: int,
    img_h: int,
    img_bgr: np.ndarray | None = None,
) -> bool:
    """회중시계 다이얼 로마숫자/숫자, 모서리 소형 잡음, 아이콘/미니어처 소품 글자 등 비텍스트 제외 판별."""
    text = feat["text"].strip()
    cx = float(feat["cx"])
    cy = float(feat["cy"])
    poly_h = float(feat["poly_h"])
    has_kr = _has_korean(text)

    # 1. 좌하단 회중시계/장식 소품 영역 내 한글 없는 숫자/로마숫자/짧은 기호
    if not has_kr and cx < img_w * 0.24 and cy > img_h * 0.70 and len(text) <= 5:
        return True

    # 2. 4개 코너 외곽(12% 이내)의 소형 비한글 잡음 (시계 다이얼, 나뭇잎 오검출 등)
    in_corner_x = cx < img_w * 0.14 or cx > img_w * 0.86
    in_corner_y = cy < img_h * 0.14 or cy > img_h * 0.86
    if not has_kr and in_corner_x and in_corner_y and poly_h <= 22.0 and len(text) <= 4:
        return True

    # 3. 순수 기호/1글자 비한글 잡음 (단, 숫자/퍼센트 대형 지표는 보존)
    alnum = re.sub(r"[^0-9A-Za-z가-힣]", "", text)
    if not alnum:
        return True
    if not has_kr and len(alnum) <= 1 and poly_h <= 24.0:
        return True

    # 4. 미니어처 건물/아이콘/소품 위 고립 초소형 영문 장식 (예: SCHOOL, 여권 VISA)
    if not has_kr and text.isupper() and len(text) <= 8 and poly_h <= 26.0 and text in {
        "SCHOOL", "CAFE", "SHOP", "STORE", "BANK", "HOME", "PARK",
        "VISA", "PASSPORT", "VIP", "EXIT", "OPEN", "TICKET", "HOTEL",
    }:
        return True

    # 4b. 원형 금속 메달/배지 내부의 대형 장식 단일 숫자 (예: 동전/원형 엠블럼 안의 '1', '2', '3')
    #     원형 외곽 링이 감싸고 있으면 독립 그래픽 개체(메달)의 일부로 보존해 원형 훼손 및 사각 절단 방지
    if not has_kr and len(text) == 1 and text.isdigit() and poly_h >= 36.0 and img_bgr is not None:
        r_est = int(round(poly_h * 1.15))
        x0 = max(0, int(round(cx)) - r_est)
        y0 = max(0, int(round(cy)) - r_est)
        x1 = min(img_w, int(round(cx)) + r_est)
        y1 = min(img_h, int(round(cy)) + r_est)
        patch = img_bgr[y0:y1, x0:x1]
        if patch.shape[0] >= 40 and patch.shape[1] >= 40:
            gray_p = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            edges_p = cv2.Canny(gray_p, 45, 130)
            ph, pw = edges_p.shape[:2]
            yy, xx = np.ogrid[:ph, :pw]
            dist_c = np.sqrt((xx - pw * 0.5) ** 2 + (yy - ph * 0.5) ** 2)
            ring = (dist_c >= poly_h * 0.55) & (dist_c <= poly_h * 1.05)
            # 8방위(45도 간격) 섹터 중 최소 6개 이상에 원형 테두리 에지가 존재하면 원형 엠블럼 확정
            if int(ring.sum()) > 50:
                ang = np.arctan2(yy - ph * 0.5, xx - pw * 0.5)
                sectors_hit = 0
                for s_i in range(8):
                    a0 = -np.pi + s_i * (np.pi / 4.0)
                    a1 = a0 + (np.pi / 4.0)
                    sec = ring & (ang >= a0) & (ang < a1)
                    if int((edges_p[sec] > 0).sum()) >= 6:
                        sectors_hit += 1
                if sectors_hit >= 6:
                    return True

    # 5. 대형/소형 회중시계 문자판 로마숫자 오탐 차단 (XII, XI, XLII, XlII, I~X 등)
    if not has_kr and _is_clock_roman_token(text):
        if _is_inside_clock_dial(img_bgr, feat, img_w, img_h):
            return True

    return False


# 3D 디오라마 텍스처 유령 텍스트 필터링 시 보호할 일반 영문 약어/등급 화이트리스트
_SHORT_ACRONYM_WHITELIST = frozenset(
    {
        "AI", "IT", "EU", "DRT", "LRT", "CAS", "R&D", "MOD", "S", "A", "B", "VISA",
        "KR", "US", "UK", "JP", "CN", "TV", "KPI", "CEO", "GDP", "ROI", "ESG",
        "ICT", "IOT", "B2B", "B2C", "M&A", "VS", "OK", "GRW", "LAG",
    }
)


def _has_same_row_neighbor(
    feat: dict[str, Any],
    all_feats: list[dict[str, Any]],
    ignore_tiny_digits: bool = False,
) -> bool:
    """같은 수평 행 주변에 유효한 이웃 텍스트가 존재하는지 판별."""
    cx = float(feat["cx"])
    cy = float(feat["cy"])
    pw = float(feat["poly_w"])
    ph = float(feat["poly_h"])
    for other in all_feats:
        if other is feat or float(other["score"]) < 0.45:
            continue
        if ignore_tiny_digits:
            oc = re.sub(r"\s+", "", str(other["text"]).strip())
            if float(other["poly_h"]) <= 14.0 and re.fullmatch(r"\d{1,2}", oc):
                continue
        oh = float(other["poly_h"])
        h_ref = max(ph, oh, 8.0)
        if abs(float(other["cy"]) - cy) > h_ref * 0.75:
            continue
        gap_x = abs(float(other["cx"]) - cx) - (pw + float(other["poly_w"])) * 0.5
        if gap_x <= h_ref * 5.0:
            return True
    return False


def _is_3d_prop_ghost_text(
    feat: dict[str, Any],
    all_feats: list[dict[str, Any]],
) -> bool:
    """3D 디오라마 소품(나무 자 눈금, 건물/배지 텍스처) 위 고립 유령 텍스트 오탐 차단.

    - 규칙 1: poly_h <= 14px인 순수 2자리 이하 고립 숫자 (예: 바닥 나무 자 눈금 27, 28)
    - 규칙 2: len <= 3, 한글 없음, 같은 행 이웃 없음, (score < 0.85 또는 poly_h < 22px)인
              3D 텍스처 위 고립 영문/영숫자 오탐 (예: K41, HR). 단 일반 약어 화이트리스트 제외.
    """
    text = str(feat.get("text") or "").strip()
    if not text or _has_korean(text):
        return False

    compact = re.sub(r"\s+", "", text)
    if not compact:
        return False

    poly_h = float(feat["poly_h"])
    score = float(feat["score"])

    # 1. 초소형(<=14px) 순수 2자리 이하 고립 숫자 (자 눈금 등 — 같은 행의 초소형 눈금끼리는 이웃 제외)
    if poly_h <= 14.0 and re.fullmatch(r"\d{1,2}", compact):
        if not _has_same_row_neighbor(feat, all_feats, ignore_tiny_digits=True):
            return True

    # 2. 3D 텍스처 위 2~3글자 영문(+숫자) 고립 저신뢰/소형 오탐 (화이트리스트 제외)
    if 2 <= len(compact) <= 3 and re.fullmatch(r"[A-Za-z0-9&]+", compact):
        if any(ch.isalpha() for ch in compact):
            if compact.upper() not in _SHORT_ACRONYM_WHITELIST:
                if (score < 0.85 or poly_h < 22.0) and not _has_same_row_neighbor(
                    feat, all_feats, ignore_tiny_digits=True
                ):
                    return True

    return False


def _is_icon_false_positive(
    feat: dict[str, Any],
    all_feats: list[dict[str, Any]],
    img_bgr: np.ndarray,
    img_w: int,
    img_h: int,
    edges_cache: np.ndarray | None = None,
) -> bool:
    """고채도 컬러 아이콘 또는 일러스트 선화 아이콘 내부의 고립 1~2글자 텍스트 오탐 차단.

    정상 제목/단어/숫자·단위(%·원 등)/영문 대문자 로고(AI, IT, VISA 등)에는 영향이 없도록
    (a) 길이 1~2자(숫자·단위·영문 대문자 약어 제외), (b) 소형(poly_h <= 30px),
    (c) 같은 행에 동일 스타일(유사 색상·크기)의 이웃 텍스트가 없는 고립 박스,
    (d) 배경이 고채도 컬러 아이콘이거나 주변 링 에지 밀도가 높은 선화 아이콘 내부일 때만 차단.
    """
    text = feat["text"].strip()
    compact = re.sub(r"\s+", "", text)
    if not (1 <= len(compact) <= 2):
        return False

    # 숫자/단위/%/통화/기호 포함 텍스트(예: 1위, 6%, +1 등)는 100% 보호
    if any(ch.isdigit() or ch in "%원명개배년월일시분초$₩€+-=·•" for ch in compact):
        return False

    # 영문 대문자 약어/라벨(AI, IT, KR, US, VS 등) 보호
    if compact.isupper() and compact.isalpha():
        return False

    poly_h = float(feat["poly_h"])
    if poly_h > 30.0:
        return False

    # (b) 같은 행에 동일 스타일(유사 색상·유사 크기)의 다른 텍스트가 있으면 정상 본문의 일부로 보호
    cx = float(feat["cx"])
    cy = float(feat["cy"])
    pw = float(feat["poly_w"])
    col = feat["color_hex"]
    for other in all_feats:
        if other is feat or float(other["score"]) < 0.45:
            continue
        oh = float(other["poly_h"])
        h_ref = max(poly_h, oh, 8.0)
        if abs(float(other["cy"]) - cy) > h_ref * 0.75:
            continue
        gap_x = abs(float(other["cx"]) - cx) - (pw + float(other["poly_w"])) * 0.5
        if gap_x > h_ref * 5.0:
            continue
        size_ratio = oh / max(1.0, poly_h)
        if not (0.65 <= size_ratio <= 1.55):
            continue
        if _color_distance(other["color_hex"], col) < 70.0:
            return False

    bx, by, bw, bh = feat["bbox"]
    pad = max(6, int(round(poly_h * 0.5)))
    x0 = max(0, bx - pad)
    y0 = max(0, by - pad)
    x1 = min(img_w, bx + bw + pad)
    y1 = min(img_h, by + bh + pad)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return False

    patch = img_bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    sat_mean = float(np.mean(sat))
    sat_p75 = float(np.percentile(sat, 75))
    high_sat_ratio = float(np.mean(sat >= 70))
    val_mean = float(np.mean(val))
    score = float(feat["score"])

    # (c-1) 고채도 컬러 아이콘 배지 내부 오탐 (예: 녹색/청색 원형·리본 아이콘 내부 '팁', 'nu')
    if sat_mean >= 45.0 and sat_p75 >= 65.0 and high_sat_ratio >= 0.25:
        if score < 0.85 or val_mean < 175.0:
            return True

    # (c-2) 일러스트 선화 아이콘 프레임 내부에 갇힌 소형 1~2자 오탐 (예: 영수증 아이콘 내부 '효게')
    if poly_h <= 24.0:
        if edges_cache is None:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            edges_cache = cv2.Canny(gray, 50, 140)
        m = max(14, int(round(bh * 1.6)))
        rx0 = max(0, bx - m)
        ry0 = max(0, by - m)
        rx1 = min(img_w, bx + bw + m)
        ry1 = min(img_h, by + bh + m)
        ring_mask = np.ones((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
        ring_mask[
            max(0, by - ry0):min(ry1 - ry0, by + bh - ry0),
            max(0, bx - rx0):min(rx1 - rx0, bx + bw - rx0),
        ] = 0
        ring_edges = edges_cache[ry0:ry1, rx0:rx1][ring_mask > 0]
        ring_edge_density = float(np.mean(ring_edges > 0)) if ring_edges.size > 0 else 0.0
        if ring_edge_density >= 0.12:
            return True

    # (c-3) 극저신뢰도 고립 소형 1~2자 잡음
    if score < 0.65 and poly_h <= 24.0:
        return True

    return False


def _run_multipass_ocr(img_bgr: np.ndarray) -> list[dict[str, Any]]:
    """1x 원본 + 2x 업스케일 2-Pass OCR(use_cls=False) 수행 후 볼록 다각형 NMS 병합 (score >= 0.25 유지)."""
    engine = get_ocr_engine()
    img_h, img_w = img_bgr.shape[:2]

    raw_items: list[dict[str, Any]] = []

    res1, _ = engine(img_bgr, use_cls=False)
    if res1:
        for poly, text, score in res1:
            t = str(text or "").strip()
            if not t:
                continue
            pts = np.array(poly, dtype=np.float32)
            bbox = _poly_to_bbox(pts, img_w, img_h)
            raw_items.append(
                {
                    "poly": pts,
                    "bbox": bbox,
                    "text": t,
                    "score": float(score),
                    "pass_scale": 1.0,
                }
            )

    img_2x = cv2.resize(img_bgr, (img_w * 2, img_h * 2), interpolation=cv2.INTER_CUBIC)
    res2, _ = engine(img_2x, use_cls=False)
    if res2:
        for poly, text, score in res2:
            t = str(text or "").strip()
            if not t:
                continue
            pts = np.array(poly, dtype=np.float32) / 2.0
            bbox = _poly_to_bbox(pts, img_w, img_h)
            raw_items.append(
                {
                    "poly": pts,
                    "bbox": bbox,
                    "text": t,
                    "score": float(score),
                    "pass_scale": 2.0,
                }
            )

    # [v10.0 돌파구 4] Pass 3: 0.5x 다운스케일 패스 (~120ms CPU)
    # 70~140px 초대형 외곽선/금속 베벨 표지 제목(`황금` 등)은 1x/2x DBNet 수용장을 초과해 누락됨!
    # 0.5x로 축소하면 DBNet 골든 존(35~70px)으로 들어와 초대형 장식 제목까지 99%+ 포착한다!
    if min(img_w, img_h) >= 480:
        img_half = cv2.resize(img_bgr, (max(64, img_w // 2), max(64, img_h // 2)), interpolation=cv2.INTER_AREA)
        # Light Gaussian smooth suppresses double-outline bevel interference on giant stylized fonts!
        img_half_sm = cv2.GaussianBlur(img_half, (3, 3), 0.7)
        res3, _ = engine(img_half_sm, use_cls=False)
        if res3:
            sx = float(img_w) / float(img_half.shape[1])
            sy = float(img_h) / float(img_half.shape[0])
            for poly, text, score in res3:
                t = str(text or "").strip()
                if not t:
                    continue
                pts = np.array(poly, dtype=np.float32)
                pts[:, 0] *= sx
                pts[:, 1] *= sy
                bbox = _poly_to_bbox(pts, img_w, img_h)
                # Keep Pass-3 detections specifically for medium/large titles (h >= 34px) or high-confidence text
                if bbox[3] >= 34 or float(score) >= 0.65:
                    raw_items.append(
                        {
                            "poly": pts,
                            "bbox": bbox,
                            "text": t,
                            "score": float(score),
                            "pass_scale": 0.5,
                        }
                    )

    def _rank_key(item: dict[str, Any]) -> float:
        pts = item["poly"]
        poly_h = float(np.linalg.norm(pts[3] - pts[0]))
        bonus = 0.08 if (item["pass_scale"] > 1.5 and poly_h <= 26.0) else 0.0
        korean_bonus = 0.06 if _has_korean(item["text"]) else 0.0
        len_bonus = min(0.06, len(item["text"]) * 0.004)
        return item["score"] + bonus + korean_bonus + len_bonus

    raw_items.sort(key=_rank_key, reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in raw_items:
        # 2-Tier 마스크 커버리지를 위해 0.25 이상 모두 보존 (편집용 텍스트는 이후 0.45 필터)
        if cand["score"] < 0.25:
            continue
        is_dup = False
        for k in kept:
            iou, contain = _poly_iou_and_contain(cand["poly"], k["poly"])
            if iou >= 0.35 or contain >= 0.58:
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)

    return kept


def _normalize_poly_cw(pts: np.ndarray) -> np.ndarray:
    """4꼭짓점을 화면 y-down 기준 시계방향(좌상→우상→우하→좌하)으로 정규화."""
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = np.mean(p, axis=0)
    # 화면 y-down 좌표계에서 atan2(y - cy, x - cx) 오름차순은 시계방향(CW)
    angles = np.arctan2(p[:, 1] - center[1], p[:, 0] - center[0])
    cw = p[np.argsort(angles)]

    # CW 4개 변 중 dx > 0이면서 수평에 가장 가까운 상단 변(TL->TR)을 인덱스 0->1로 회전 정렬
    best_i = 0
    best_key = (999.0, 1e9)
    for i in range(4):
        v = cw[(i + 1) % 4] - cw[i]
        dx, dy = float(v[0]), float(v[1])
        if dx <= 1e-4:
            continue
        ang_abs = abs(math.degrees(math.atan2(dy, dx)))
        y_sum = float(cw[i, 1] + cw[(i + 1) % 4, 1])
        key = (round(ang_abs, 2), y_sum)
        if key < best_key:
            best_key = key
            best_i = i

    if best_key[0] >= 999.0:
        # 예외적 퇴화 폴리곤: x+y 최소점을 TL로 선택
        best_i = int(np.argmin(cw[:, 0] + cw[:, 1]))

    return np.roll(cw, -best_i, axis=0).astype(np.float32)


def _compute_poly_geometry(pts: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """4점 폴리곤을 시계방향(TL→TR→BR→BL) 정규화 후 (cx, cy, poly_w, poly_h, angle_deg, edge_skew) 산출.

    angle_deg 규약: 화면 y-down 좌표계 기준 시계방향(+), 반시계방향(-).
    edge_skew: 상변·하변 각도 차이 |top_ang - bot_ang| (원근 사다리꼴 왜곡 탐지용).
    """
    norm_pts = _normalize_poly_cw(pts)
    top_vec = norm_pts[1] - norm_pts[0]
    bot_vec = norm_pts[2] - norm_pts[3]
    avg_vec = (top_vec + bot_vec) * 0.5
    top_ang = math.degrees(math.atan2(float(top_vec[1]), float(top_vec[0])))
    bot_ang = math.degrees(math.atan2(float(bot_vec[1]), float(bot_vec[0])))
    edge_skew = abs(((top_ang - bot_ang + 180.0) % 360.0) - 180.0)
    angle_deg = math.degrees(math.atan2(float(avg_vec[1]), float(avg_vec[0])))
    poly_w = max(4.0, float((np.linalg.norm(top_vec) + np.linalg.norm(bot_vec)) * 0.5))
    poly_h = max(4.0, float((np.linalg.norm(norm_pts[3] - norm_pts[0]) + np.linalg.norm(norm_pts[2] - norm_pts[1])) * 0.5))
    cx = float(np.mean(norm_pts[:, 0]))
    cy = float(np.mean(norm_pts[:, 1]))
    return cx, cy, poly_w, poly_h, angle_deg, edge_skew


def _warp_poly_for_rec_48px(
    img_bgr: np.ndarray,
    pts: np.ndarray,
    apply_clahe: bool = False,
) -> np.ndarray | None:
    """폴리곤을 로컬 축(u, v)으로 패딩/트리밍해 48px 타겟 Bicubic 역회전 워핑 + 선택적 CLAHE + 경량 Unsharp Mask 적용."""
    norm_pts = _normalize_poly_cw(pts)
    _, _, poly_w, poly_h, _, _ = _compute_poly_geometry(norm_pts)
    if poly_w < 4.0 or poly_h < 4.0:
        return None

    u_vec = (norm_pts[1] - norm_pts[0]) + (norm_pts[2] - norm_pts[3])
    v_vec = (norm_pts[3] - norm_pts[0]) + (norm_pts[2] - norm_pts[1])
    u_norm = float(np.linalg.norm(u_vec))
    v_norm = float(np.linalg.norm(v_vec))
    if u_norm < 1e-4 or v_norm < 1e-4:
        return None
    u_hat = u_vec / u_norm
    v_hat = v_vec / v_norm

    pad_u = max(4.0, poly_h * 0.22)
    pad_v = (-poly_h * 0.06) if poly_h <= 28.0 else 0.0
    src_pts = np.array(
        [
            norm_pts[0] - pad_u * u_hat - pad_v * v_hat,
            norm_pts[1] + pad_u * u_hat - pad_v * v_hat,
            norm_pts[2] + pad_u * u_hat + pad_v * v_hat,
            norm_pts[3] - pad_u * u_hat + pad_v * v_hat,
        ],
        dtype=np.float32,
    )

    ext_w = poly_w + 2.0 * pad_u
    ext_h = max(4.0, poly_h + 2.0 * pad_v)
    target_h = 48
    scale = float(target_h) / max(1.0, ext_h)
    target_w = max(16, int(round(ext_w * scale)))
    dst_pts = np.array(
        [
            [0.0, 0.0],
            [float(target_w - 1), 0.0],
            [float(target_w - 1), float(target_h - 1)],
            [0.0, float(target_h - 1)],
        ],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(
        img_bgr, M, (target_w, target_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    if apply_clahe:
        lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 4))
        l_eq = clahe.apply(l_ch)
        warped = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    # 완화 Unsharp Mask (기울기 보간 블러 복원, 과샤프닝 자모 깨짐 방지)
    blur = cv2.GaussianBlur(warped, (0, 0), sigmaX=0.9)
    sharpened = cv2.addWeighted(warped, 1.25, blur, -0.25, 0)
    return sharpened


def _re_recognize_tilted_segments(
    img_bgr: np.ndarray,
    segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """v7.0: 기울어진(|angle|>=2.2°)/저신뢰(<0.92 한글·소형)/라틴악센트 오타 세그먼트를
    기본 + CLAHE 2후보 48px Bicubic 역회전 워핑 배치 인식 → 공백 우선 선택 및 공백 붕괴 방지 게이트 적용.
    """
    if not segments:
        return segments

    engine = get_ocr_engine()
    rec_fn = getattr(engine, "text_recognizer", None) or getattr(engine, "text_rec", None)
    if rec_fn is None:
        return segments

    cand_jobs: list[tuple[int, bool, bool]] = []  # (seg_idx, is_tilted, has_latin_accent)
    batch_imgs: list[np.ndarray] = []

    for si, seg in enumerate(segments):
        old_text = str(seg.get("text") or "").strip()
        old_score = float(seg.get("score") or 0.0)
        angle_deg = float(seg.get("angle_deg") or 0.0)
        edge_skew = float(seg.get("edge_skew") or 0.0)
        poly_h = float(seg.get("poly_h") or 0.0)

        has_latin_accent = bool(_LATIN_EXT_ACCENT_RE.search(old_text))
        is_trapezoid_flat = (edge_skew >= 3.0) and (abs(angle_deg) < 4.5)
        is_tilted = (abs(angle_deg) >= ROTATION_SNAP_THRESHOLD_DEG) and not is_trapezoid_flat
        is_low_conf_kr_or_small = (old_score < 0.92) and (_has_korean(old_text) or poly_h < 32.0)

        if not (is_tilted or is_low_conf_kr_or_small or has_latin_accent):
            continue

        w_base = _warp_poly_for_rec_48px(img_bgr, seg["poly"], apply_clahe=False)
        w_clahe = _warp_poly_for_rec_48px(img_bgr, seg["poly"], apply_clahe=True)
        if w_base is None or w_clahe is None:
            continue
        cand_jobs.append((si, is_tilted, has_latin_accent))
        batch_imgs.append(w_base)
        batch_imgs.append(w_clahe)

    if not batch_imgs:
        return segments

    try:
        rec_out = rec_fn(batch_imgs)
        rec_list = rec_out[0] if isinstance(rec_out, tuple) else rec_out
    except Exception as e:
        logger.debug("v7 역회전 배치 재인식 예외: %s", e)
        return segments

    if not rec_list or len(rec_list) < len(batch_imgs):
        return segments

    for job_i, (si, is_tilted, has_latin_accent) in enumerate(cand_jobs):
        seg = segments[si]
        old_text = str(seg.get("text") or "").strip()
        old_score = float(seg.get("score") or 0.0)

        raw_b, sc_b_raw = rec_list[job_i * 2][0], rec_list[job_i * 2][1]
        raw_c, sc_c_raw = rec_list[job_i * 2 + 1][0], rec_list[job_i * 2 + 1][1]
        txt_b = _postprocess_korean_spacing(str(raw_b or "").strip())
        txt_c = _postprocess_korean_spacing(str(raw_c or "").strip())
        sc_b = float(sc_b_raw or 0.0)
        sc_c = float(sc_c_raw or 0.0)

        # 2후보(기본 vs CLAHE) 중 최적 후보 선택
        comp_b = re.sub(r"\s+", "", txt_b)
        comp_c = re.sub(r"\s+", "", txt_c)
        if not comp_b and not comp_c:
            continue
        if not comp_b:
            new_text, new_score = txt_c, sc_c
        elif not comp_c:
            new_text, new_score = txt_b, sc_b
        elif comp_b == comp_c:
            # 무공백 문자열 동일 시 공백 많은 후보 우선
            if (txt_c.count(" "), sc_c) > (txt_b.count(" "), sc_b):
                new_text, new_score = txt_c, sc_c
            else:
                new_text, new_score = txt_b, sc_b
        else:
            acc_b = bool(_LATIN_EXT_ACCENT_RE.search(txt_b))
            acc_c = bool(_LATIN_EXT_ACCENT_RE.search(txt_c))
            if acc_b and not acc_c and sc_c >= 0.55:
                new_text, new_score = txt_c, sc_c
            elif acc_c and not acc_b and sc_b >= 0.55:
                new_text, new_score = txt_b, sc_b
            elif sc_c > sc_b:
                new_text, new_score = txt_c, sc_c
            else:
                new_text, new_score = txt_b, sc_b

        if not new_text:
            continue

        old_compact = re.sub(r"\s+", "", old_text)
        new_compact = re.sub(r"\s+", "", new_text)
        if not new_compact:
            continue

        new_has_accent = bool(_LATIN_EXT_ACCENT_RE.search(new_text))
        len_ratio = len(new_compact) / max(1, len(old_compact))
        if not (0.55 <= len_ratio <= 1.75):
            continue

        old_spaces = old_text.count(" ")
        new_spaces = new_text.count(" ")

        # 공백 붕괴 방지 게이트
        if new_compact == old_compact:
            if new_spaces < old_spaces:
                continue
            if new_spaces > old_spaces and not new_has_accent and new_score >= old_score - 0.05:
                seg["text"] = new_text
                seg["score"] = max(old_score, new_score)
            continue

        if not has_latin_accent:
            if old_spaces >= 2 and new_spaces == 0 and new_score < old_score + 0.12:
                continue
            if old_spaces >= 3 and new_spaces <= old_spaces - 2 and new_score < old_score + 0.08:
                continue

        old_kr_cnt = sum(1 for c in old_compact if "\uac00" <= c <= "\ud7a3")
        new_kr_cnt = sum(1 for c in new_compact if "\uac00" <= c <= "\ud7a3")

        adopt = False
        if has_latin_accent and not new_has_accent and new_score >= 0.55:
            adopt = True
        elif new_score > old_score + 0.015 and not new_has_accent:
            adopt = True
        elif is_tilted and not new_has_accent and new_score >= max(0.78, old_score - 0.025) and new_kr_cnt > old_kr_cnt:
            adopt = True

        if adopt:
            seg["text"] = new_text
            seg["score"] = new_score

    return segments


def _extract_line_features(
    img_bgr: np.ndarray,
    item: dict[str, Any],
    slide_height_in: float,
    base_ttf_path: str,
) -> dict[str, Any]:
    """개별 OCR 검출 항목에서 기울기 보정 잉크 치수, 색상, Bold, 스트로크 마스크(2-Tier) 및 1차 폰트 크기 추출."""
    img_h, img_w = img_bgr.shape[:2]
    pts = _normalize_poly_cw(item["poly"])
    x, y, w, h = item["bbox"]
    cx, cy, poly_w, poly_h, angle_deg, edge_skew = _compute_poly_geometry(pts)

    pad_x = max(4, int(round(poly_h * 0.25)))
    pad_y = max(4, int(round(poly_h * 0.25)))

    if abs(angle_deg) >= ROTATION_SNAP_THRESHOLD_DEG and not (edge_skew >= 3.0 and abs(angle_deg) < 4.5):
        uw = int(round(poly_w)) + pad_x * 2
        uh = int(round(poly_h)) + pad_y * 2
        dst_pts = np.array(
            [
                [pad_x, pad_y],
                [pad_x + poly_w, pad_y],
                [pad_x + poly_w, pad_y + poly_h],
                [pad_x, pad_y + poly_h],
            ],
            dtype=np.float32,
        )
        M = cv2.getPerspectiveTransform(pts, dst_pts)
        warped = cv2.warpPerspective(
            img_bgr, M, (uw, uh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        attrs = extract_ink_mask_and_attributes(warped, inner_margin=(pad_y, pad_y, pad_x, pad_x))
        ink_w = min(attrs["ink_w"], poly_w * 0.98)
        ink_h = min(attrs["ink_h"], poly_h * 0.90)
        ink_bbox = [
            int(round(cx - ink_w * 0.5)),
            int(round(cy - ink_h * 0.5)),
            int(round(ink_w)),
            int(round(ink_h)),
        ]
    else:
        cx0 = max(0, x - pad_x)
        cy0 = max(0, y - pad_y)
        cx1 = min(img_w, x + w + pad_x)
        cy1 = min(img_h, y + h + pad_y)
        crop = img_bgr[cy0:cy1, cx0:cx1]
        mt = y - cy0
        mb = cy1 - (y + h)
        ml = x - cx0
        mr = cx1 - (x + w)
        attrs = extract_ink_mask_and_attributes(crop, inner_margin=(mt, mb, ml, mr))
        ink_w = min(attrs["ink_w"], poly_w * 0.98)
        ink_h = min(attrs["ink_h"], poly_h * 0.90)
        ix, iy, iw, ih = attrs["ink_bbox"]
        ink_bbox = [cx0 + ix, cy0 + iy, iw, ih]

        # [v6.8.0] 선두 단색 그래픽 아이콘 자동 분리 (_strip_leading_icon_from_line)
        # RapidOCR이 카드 소제목 앞의 단색 픽토그램(빌딩·학사모·신전 등)을 텍스트 박스에 합쳐 검출할 때
        # 아이콘이 text_mask.png에 의해 지워지고 텍스트가 좌편향되는 현상을 범용 기하·위상 증거로 차단한다.
        leading_icon_cut_x: int | None = None
        raw_txt_chk = str(item.get("text") or "").strip()
        non_space_chars = [ch for ch in raw_txt_chk if not ch.isspace()]
        if (
            abs(angle_deg) < 2.5
            and poly_h >= 20.0
            and len(non_space_chars) >= 2
            and not raw_txt_chk.startswith(("•", "·", "▪", "-", "*", "※", "○", "●", "■", "□"))
        ):
            ink_m_icon = (attrs.get("ink_mask") > 127).astype(np.uint8)
            n_ic, lbl_ic, st_ic, _ = cv2.connectedComponentsWithStats(ink_m_icon, connectivity=8)
            # 유효 CC 수집 후 x 구간 겹침/2px 이내 병합하여 문자/아이콘 클러스터 구성
            cc_boxes = []
            for cid in range(1, n_ic):
                ca = int(st_ic[cid, cv2.CC_STAT_AREA])
                if ca < 6:
                    continue
                ccx = int(st_ic[cid, cv2.CC_STAT_LEFT])
                ccy = int(st_ic[cid, cv2.CC_STAT_TOP])
                ccw = int(st_ic[cid, cv2.CC_STAT_WIDTH])
                cch = int(st_ic[cid, cv2.CC_STAT_HEIGHT])
                cc_boxes.append((ccx, ccx + ccw, ccy, ccy + cch, ca, [cid]))
            cc_boxes.sort(key=lambda b: b[0])
            clusters_x: list[list] = []
            for b in cc_boxes:
                if not clusters_x or b[0] > clusters_x[-1][1] + 2:
                    clusters_x.append([b[0], b[1], b[2], b[3], b[4], list(b[5])])
                else:
                    prev = clusters_x[-1]
                    prev[1] = max(prev[1], b[1])
                    prev[2] = min(prev[2], b[2])
                    prev[3] = max(prev[3], b[3])
                    prev[4] += b[4]
                    prev[5].extend(b[5])
            if len(clusters_x) >= 2:
                c0 = clusters_x[0]
                c1 = clusters_x[1]
                c0_w = c0[1] - c0[0]
                c0_h = c0[3] - c0[2]
                gap_01 = c1[0] - c0[1]
                fill_0 = float(c0[4]) / float(max(1, c0_w * c0_h))
                if (
                    gap_01 >= max(4, int(round(0.16 * poly_h)))
                    and 0.58 <= (c0_w / float(max(1, c0_h))) <= 1.55
                    and c0_h >= 0.58 * poly_h
                    and c0[4] >= 0.20 * c0_h * c0_h
                ):
                    # 위상 증거: 선두 클러스터 내부 닫힌 구멍(hole) 개수 >= 3 (빌딩 창문/복합 픽토그램 vs 한글 <= 2)
                    c0_mask = np.isin(lbl_ic[c0[2] : c0[3], c0[0] : c0[1]], c0[5])
                    c0_pad = np.pad(c0_mask, 1, mode="constant", constant_values=False)
                    from scipy import ndimage as _ndi_ic
                    c0_holes = _ndi_ic.binary_fill_holes(c0_pad) & (~c0_pad)
                    n_h_ic, _, st_h_ic, _ = cv2.connectedComponentsWithStats(c0_holes.astype(np.uint8), connectivity=4)
                    valid_holes = sum(1 for hid in range(1, n_h_ic) if int(st_h_ic[hid, cv2.CC_STAT_AREA]) >= 2)

                    # 밀도+폭 보조 증거: 우측 클러스터 폭이 문자수 대비 정상 글자폭 + 선두 클러스터가 꽉 찬 대형 아이콘
                    right_x1 = c1[0]
                    right_x2 = clusters_x[-1][1]
                    right_w = max(1, right_x2 - right_x1)
                    char_h_est = max(12.0, float(np.median([cl[3] - cl[2] for cl in clusters_x[1:]])))
                    expected_w = max(1.0, len(non_space_chars) * char_h_est * 0.85)
                    width_ratio_ok = 0.55 <= (right_w / expected_w) <= 1.65
                    dense_icon_ok = (
                        fill_0 >= 0.48
                        and c0_h >= 0.72 * poly_h
                        and c0_w >= 0.80 * c0_h
                        and width_ratio_ok
                        and gap_01 >= max(6, int(round(0.22 * poly_h)))
                    )
                    if valid_holes >= 3 or dense_icon_ok:
                        new_abs_x = cx0 + right_x1 - 1
                        if new_abs_x > x + 6 and (x + w - new_abs_x) >= 14:
                            leading_icon_cut_x = cx0 + right_x1 - 2
                            x_shift = new_abs_x - x
                            x = new_abs_x
                            w = max(12, w - x_shift)
                            poly_w = float(w)
                            pts[:, 0] = np.maximum(pts[:, 0], float(new_abs_x))
                            ink_bbox = [cx0 + right_x1, ink_bbox[1], max(8, right_x2 - right_x1), ink_bbox[3]]
                            ink_w = min(float(ink_bbox[2]), poly_w * 0.98)

    # 2-Tier 인페인팅용 스트로크 마스크 추출 (저임계 inpaint_mask + 줄 크기별 적응형 팽창)
    mx0 = max(0, x - pad_x)
    my0 = max(0, y - pad_y)
    mx1 = min(img_w, x + w + pad_x)
    my1 = min(img_h, y + h + pad_y)
    mask_crop = img_bgr[my0:my1, mx0:mx1]
    mask_attrs = extract_ink_mask_and_attributes(
        mask_crop, inner_margin=(y - my0, my1 - (y + h), x - mx0, mx1 - (x + w))
    )
    local_mask = mask_attrs.get("inpaint_mask", mask_attrs["ink_mask"])
    is_dark_bg = bool(mask_attrs.get("is_dark_bg", False))
    poly_mask = np.zeros_like(local_mask)
    shifted_poly = np.round(pts - np.array([mx0, my0], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(poly_mask, [shifted_poly], 255)
    poly_dil_sz = 9 if (is_dark_bg and poly_h > 28.0) else 7
    poly_mask = cv2.dilate(
        poly_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (poly_dil_sz, poly_dil_sz))
    )
    local_mask = cv2.bitwise_and(local_mask, poly_mask)

    # 소형 텍스트(<=28px) 및 다크 배경 위 밝은/금색 텍스트는 7x7 팽창 + 클로징으로 잔상/엠보싱 그림자까지 100% 차단
    if poly_h <= 28.0 or is_dark_bg:
        k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        local_mask = cv2.dilate(local_mask, k7, iterations=1)
        local_mask = cv2.morphologyEx(local_mask, cv2.MORPH_CLOSE, k7)
    else:
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        local_mask = cv2.dilate(local_mask, k5, iterations=1)

    if abs(angle_deg) < 2.5 and "leading_icon_cut_x" in locals() and leading_icon_cut_x is not None:
        cut_col = max(0, min(local_mask.shape[1], int(leading_icon_cut_x - mx0)))
        if cut_col > 0:
            local_mask[:, :cut_col] = 0

    text_str = _postprocess_korean_spacing(item["text"])
    score_val = float(item["score"])

    font_size_pt = calibrate_font_size_pt(
        text=text_str,
        ink_h_px=ink_h,
        ink_w_px=ink_w,
        slide_height_in=slide_height_in,
        img_height_px=img_h,
        font_ttf_path=base_ttf_path,
        safety_factor=0.995,
        is_bold=bool(attrs["bold"]),
    )

    return {
        "text": text_str,
        "poly": pts,
        "bbox": [x, y, w, h],
        "ink_bbox": ink_bbox,
        "cx": cx,
        "cy": cy,
        "poly_w": poly_w,
        "poly_h": poly_h,
        "ink_w": ink_w,
        "ink_h": ink_h,
        "font_size_pt": font_size_pt,
        "color_hex": attrs["color_hex"],
        "bold": bool(attrs["bold"]),
        "stroke_ratio": float(attrs.get("stroke_ratio", 0.0)),
        "contrast_l": float(attrs.get("contrast_l", 180.0)),
        "sub_mask": attrs.get("sub_mask"),
        "angle_deg": round(angle_deg, 2),
        "edge_skew": round(edge_skew, 2),
        "score": score_val,
        "has_leading_bullet": False,
        "mask_roi": (mx0, my0, mx1, my1),
        "local_mask": local_mask,
    }


def _merge_same_line_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """동일 선상(회전 좌표계 포함)에서 분절 검출된 단어들을 하나의 줄(Line)로 병합."""
    if not segments:
        return []
    segs = sorted(segments, key=lambda s: (s["cy"], s["cx"]))
    used = [False] * len(segs)
    lines: list[dict[str, Any]] = []

    for i, base in enumerate(segs):
        if used[i]:
            continue
        used[i] = True
        group = [base]
        changed = True
        while changed:
            changed = False
            for j, cand in enumerate(segs):
                if used[j]:
                    continue
                last = max(group, key=lambda g: g["cx"])
                if abs(cand["angle_deg"] - last["angle_deg"]) > 6.0:
                    continue
                theta = math.radians((last["angle_deg"] + cand["angle_deg"]) * 0.5)
                cos_t, sin_t = math.cos(theta), math.sin(theta)
                dx = cand["cx"] - last["cx"]
                dy = cand["cy"] - last["cy"]
                local_dx = dx * cos_t + dy * sin_t
                local_dy = -dx * sin_t + dy * cos_t
                gap_x = local_dx - (last["poly_w"] + cand["poly_w"]) * 0.5
                min_h = min(last["poly_h"], cand["poly_h"])
                max_h = max(last["poly_h"], cand["poly_h"])
                size_ratio = cand["font_size_pt"] / max(1.0, last["font_size_pt"])

                if (
                    abs(local_dy) <= min_h * 0.45
                    and -min_h * 0.3 <= gap_x <= max_h * 1.4
                    and 0.80 <= size_ratio <= 1.25
                    and _color_distance(cand["color_hex"], last["color_hex"]) < 65.0
                ):
                    used[j] = True
                    group.append(cand)
                    changed = True

        group.sort(key=lambda g: g["cx"])
        if len(group) == 1:
            lines.append(group[0])
        else:
            all_pts = np.vstack([g["poly"] for g in group])
            avg_angle = float(np.mean([g["angle_deg"] for g in group]))
            theta = math.radians(avg_angle)
            cos_t, sin_t = math.cos(-theta), math.sin(-theta)
            center = np.mean(all_pts, axis=0)
            rel = all_pts - center
            rx = rel[:, 0] * cos_t - rel[:, 1] * sin_t
            ry = rel[:, 0] * sin_t + rel[:, 1] * cos_t
            min_x, max_x = float(rx.min()), float(rx.max())
            min_y, max_y = float(ry.min()), float(ry.max())
            corners_local = np.array(
                [[min_x, min_y], [max_x, min_y], [max_x, max_y], [min_x, max_y]], dtype=np.float32
            )
            cos_f, sin_f = math.cos(theta), math.sin(theta)
            merged_poly = np.empty_like(corners_local)
            merged_poly[:, 0] = corners_local[:, 0] * cos_f - corners_local[:, 1] * sin_f + center[0]
            merged_poly[:, 1] = corners_local[:, 0] * sin_f + corners_local[:, 1] * cos_f + center[1]

            x0 = int(min(g["bbox"][0] for g in group))
            y0 = int(min(g["bbox"][1] for g in group))
            x1 = int(max(g["bbox"][0] + g["bbox"][2] for g in group))
            y1 = int(max(g["bbox"][1] + g["bbox"][3] for g in group))
            cx, cy, pw, ph, ang, skew = _compute_poly_geometry(merged_poly)
            merged_skew = float(
                sum(float(g.get("edge_skew", 0.0)) * float(g["poly_w"]) for g in group)
                / max(1.0, sum(float(g["poly_w"]) for g in group))
            )
            longest = max(group, key=lambda g: len(g["text"]))

            lines.append(
                {
                    "text": " ".join(g["text"] for g in group),
                    "poly": merged_poly,
                    "bbox": [x0, y0, x1 - x0, y1 - y0],
                    "ink_bbox": [
                        int(round(cx - pw * 0.5)),
                        int(round(cy - ph * 0.5)),
                        int(round(pw)),
                        int(round(ph)),
                    ],
                    "cx": cx,
                    "cy": cy,
                    "poly_w": pw,
                    "poly_h": ph,
                    "ink_w": float(pw),
                    "ink_h": float(np.median([g["ink_h"] for g in group])),
                    "font_size_pt": round(float(np.median([g["font_size_pt"] for g in group])), 1),
                    "color_hex": longest["color_hex"],
                    "bold": any(g["bold"] for g in group),
                    "stroke_ratio": float(np.median([g["stroke_ratio"] for g in group])),
                    "contrast_l": float(np.median([float(g.get("contrast_l", 180.0)) for g in group])),
                    "sub_mask": longest.get("sub_mask"),
                    "angle_deg": round(ang, 2),
                    "edge_skew": round(max(skew, merged_skew), 2),
                    "score": float(np.mean([g["score"] for g in group])),
                }
            )

    return lines


def _has_strong_separator_between(img_bgr: np.ndarray, b_top: list[int], b_bot: list[int]) -> bool:
    """두 줄 사이에 카드 테두리 같은 강한 수평 경계선이 존재하는지 검사."""
    x0 = max(b_top[0], b_bot[0])
    x1 = min(b_top[0] + b_top[2], b_bot[0] + b_bot[2])
    y0 = b_top[1] + b_top[3]
    y1 = b_bot[1]
    if x1 - x0 < 10 or y1 - y0 < 6:
        return False
    strip = img_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    row_mean = np.mean(sobel_y, axis=1)
    return bool(row_mean.size > 0 and float(row_mean.max()) > 55.0)


def _weighted_median_angle(angles: list[float], weights: list[float]) -> float:
    """각 줄의 폭(poly_w)을 가중치로 사용한 폭 가중 중앙값 각도 계산."""
    if not angles:
        return 0.0
    if len(angles) == 1:
        return float(angles[0])
    pairs = sorted(
        ((float(a), max(1e-3, float(w))) for a, w in zip(angles, weights)),
        key=lambda x: x[0],
    )
    total_w = sum(w for _, w in pairs)
    half_w = total_w * 0.5
    acc = 0.0
    for a, w in pairs:
        acc += w
        if acc >= half_w:
            return a
    return pairs[-1][0]


def _snap_rotation_angle(
    raw_ang: float,
    edge_skew: float = 0.0,
    poly_w: float | None = None,
    is_single_line: bool = True,
) -> float:
    """v7.0 각도 스냅:
    - |θ| < 2.2° 또는 |θ| > 45.0° → 0.0° 스냅
    - 원근 사다리꼴 왜곡(edge_skew >= 3.0 and |θ| < 4.5°) → 0.0° 스냅
    - 짧은 단일 박스(poly_w < 110.0 and |θ| < 3.0°) → 0.0° 스냅
    """
    if abs(raw_ang) < ROTATION_SNAP_THRESHOLD_DEG or abs(raw_ang) > ROTATION_MAX_DEG:
        return 0.0
    if edge_skew >= 3.0 and abs(raw_ang) < 4.5:
        return 0.0
    if is_single_line and poly_w is not None and poly_w < 110.0 and abs(raw_ang) < 3.0:
        return 0.0
    return round(float(raw_ang), 1)


def _compute_unrotated_block_bbox(cl: list[dict[str, Any]], rot_deg: float) -> tuple[list[int], list[int]]:
    """회전된 문단의 중심점 기준 역회전 수평 bbox([x, y, w, h])와 ink_bbox를 계산."""
    if abs(rot_deg) < ROTATION_SNAP_THRESHOLD_DEG:
        x0 = min(c["bbox"][0] for c in cl)
        y0 = min(c["bbox"][1] for c in cl)
        x1 = max(c["bbox"][0] + c["bbox"][2] for c in cl)
        y1 = max(c["bbox"][1] + c["bbox"][3] for c in cl)
        ix0 = min(c["ink_bbox"][0] for c in cl)
        iy0 = min(c["ink_bbox"][1] for c in cl)
        ix1 = max(c["ink_bbox"][0] + c["ink_bbox"][2] for c in cl)
        iy1 = max(c["ink_bbox"][1] + c["ink_bbox"][3] for c in cl)
        return [int(x0), int(y0), int(x1 - x0), int(y1 - y0)], [int(ix0), int(iy0), int(ix1 - ix0), int(iy1 - iy0)]

    all_pts = np.vstack([c["poly"] for c in cl])
    pivot = np.mean(all_pts, axis=0)
    theta = math.radians(rot_deg)
    cos_b, sin_b = math.cos(-theta), math.sin(-theta)
    rel = all_pts - pivot
    rx = rel[:, 0] * cos_b - rel[:, 1] * sin_b
    ry = rel[:, 0] * sin_b + rel[:, 1] * cos_b

    min_x, max_x = float(rx.min()), float(rx.max())
    min_y, max_y = float(ry.min()), float(ry.max())
    local_cx = (min_x + max_x) * 0.5
    local_cy = (min_y + max_y) * 0.5
    unrot_w = max(8.0, max_x - min_x)
    unrot_h = max(8.0, max_y - min_y)

    cos_f, sin_f = math.cos(theta), math.sin(theta)
    world_cx = local_cx * cos_f - local_cy * sin_f + float(pivot[0])
    world_cy = local_cx * sin_f + local_cy * cos_f + float(pivot[1])

    bbox = [
        int(round(world_cx - unrot_w * 0.5)),
        int(round(world_cy - unrot_h * 0.5)),
        int(round(unrot_w)),
        int(round(unrot_h)),
    ]
    return bbox, list(bbox)


def _group_lines_to_clusters(
    img_bgr: np.ndarray,
    lines: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """v7.0 문단 군집화: 각도 유사 버킷(±7.5°) 내 로컬 회전 좌표계 (u, v) 정렬 +
    하드 분리(크기>=1.6x, Lab ΔE>25, KPI 전환) + 짧은 후속 줄 contain_u>=0.85 병합 보장.
    """
    if not lines:
        return []

    # 1) 각도 유사 버킷(±7.5°) 분할 (폭이 큰 라인부터 기준각 설정해 안정성 확보)
    angle_buckets: list[dict[str, Any]] = []
    for ln in sorted(lines, key=lambda x: -float(x["poly_w"])):
        ang = float(ln["angle_deg"])
        placed = False
        for bkt in angle_buckets:
            if abs(ang - bkt["rep_ang"]) <= 7.5:
                bkt["lines"].append(ln)
                bkt["rep_ang"] = _weighted_median_angle(
                    [c["angle_deg"] for c in bkt["lines"]],
                    [c["poly_w"] for c in bkt["lines"]],
                )
                placed = True
                break
        if not placed:
            angle_buckets.append({"rep_ang": ang, "lines": [ln]})

    clusters: list[list[dict[str, Any]]] = []

    # 2) 각 버킷 내 로컬 회전 좌표계 (u, v) 기준 v 오름차순 정렬 후 클러스터링
    for bkt in angle_buckets:
        b_th = math.radians(float(bkt["rep_ang"]))
        b_cos, b_sin = math.cos(b_th), math.sin(b_th)
        b_lines = sorted(
            bkt["lines"],
            key=lambda ln: (
                -ln["cx"] * b_sin + ln["cy"] * b_cos,  # v (줄 진행 방향)
                ln["cx"] * b_cos + ln["cy"] * b_sin,   # u (글자 진행 방향)
            ),
        )

        b_clusters: list[list[dict[str, Any]]] = []
        for ln in b_lines:
            best_cluster_idx = -1
            best_gap = 1e9
            best_is_hetero_cell_stack = False
            ln_is_kpi = _is_numeric_kpi_text(ln["text"])

            for idx, cl in enumerate(b_clusters):
                last = cl[-1]
                if abs(ln["angle_deg"] - last["angle_deg"]) > 7.5:
                    continue

                # [하드 분리 1] KPI 수치 <-> 일반 문장 전환 (60.2%, 0.490, -27.3% 등 본문과 정확 분리)
                if ln_is_kpi != _is_numeric_kpi_text(last["text"]):
                    continue

                # [하드 분리 3] CIE Lab ΔE76 > 25.0
                delta_e = _color_delta_e_lab(ln["color_hex"], last["color_hex"])
                if delta_e > LAB_DELTA_E_THRESHOLD:
                    continue

                pt_ln = max(1.0, float(ln["font_size_pt"]))
                pt_last = max(1.0, float(last["font_size_pt"]))
                max_pt = max(pt_ln, pt_last)
                min_pt = min(pt_ln, pt_last)
                size_ratio = pt_ln / pt_last

                avg_ang = (ln["angle_deg"] + last["angle_deg"]) * 0.5
                theta = math.radians(avg_ang)
                cos_t, sin_t = math.cos(theta), math.sin(theta)
                dx = ln["cx"] - last["cx"]
                dy = ln["cy"] - last["cy"]
                local_dx = dx * cos_t + dy * sin_t
                local_dy = -dx * sin_t + dy * cos_t

                h_ref = max(float(ln["poly_h"]), float(last["poly_h"]), 8.0)
                ink_h_ref = max(float(ln["ink_h"]), float(last["ink_h"]), 6.0)
                gap_y = local_dy - (ln["poly_h"] + last["poly_h"]) * 0.5
                ink_gap_y = local_dy - (float(ln["ink_h"]) + float(last["ink_h"])) * 0.5
                center_diff = abs(local_dx)

                # 신규 카드 셀 스택 판정 (중앙 정렬 밀착 소형 카드 셀: 예 S03 6셀)
                is_card_cell_stack = (
                    local_dy > max(h_ref * 0.55, ink_h_ref * 0.85)
                    and -h_ref * 0.22 <= gap_y <= h_ref * 0.18
                    and center_diff <= max(6.0, h_ref * 0.30)
                    and delta_e <= 10.0
                    and 0.55 <= size_ratio <= 1.75
                    and max(float(ln["poly_h"]), float(last["poly_h"])) <= 30.0
                )

                # [하드 분리 2] 크기 비율 >= 1.60x (카드 셀 스택은 1.80x 미만 허용)
                if (not is_card_cell_stack and max_pt / min_pt >= 1.60) or (max_pt / min_pt >= 1.80):
                    continue

                # [병합 1] 순수 줄 간격 및 잉크 간격 조건
                if (
                    local_dy <= max(h_ref * 0.52, ink_h_ref * 0.85)
                    or gap_y < -h_ref * 0.28
                    or ink_gap_y < -ink_h_ref * 0.12
                    or gap_y > h_ref * 0.72
                ):
                    continue

                # [병합 2] 크기 연속성: 상/하단 폰트 크기 비 >= 1.18이면 소제목-본문 과병합 차단 (카드 셀 스택 면제)
                if not is_card_cell_stack and max_pt / min_pt >= 1.18:
                    continue

                # 로컬 u축 기준 짧은 후속 줄 포함률(contain_u) 계산
                min_w = min(ln["poly_w"], last["poly_w"])
                max_w = max(ln["poly_w"], last["poly_w"])
                left_diff = abs((local_dx - ln["poly_w"] * 0.5) - (-last["poly_w"] * 0.5))

                last_u0, last_u1 = -last["poly_w"] * 0.5, last["poly_w"] * 0.5
                ln_u0, ln_u1 = local_dx - ln["poly_w"] * 0.5, local_dx + ln["poly_w"] * 0.5
                overlap_u = max(0.0, min(last_u1, ln_u1) - max(last_u0, ln_u0))
                contain_u = overlap_u / max(1.0, min_w)
                # 짧은 후속 줄이 앞 줄 u-범위에 85% 이상 포함되면 폭 급변·정렬 가드 면제
                # (예: '진입', '(광역시 최초)', '1.85배 초과' 등 이어지는 문장 1개 텍스트 상자로 병합)
                is_short_contained = (contain_u >= 0.85) and (ln["poly_w"] <= last["poly_w"] * 1.05)

                # [가드 2] Align-Lock (짧은 포함 후속 줄은 면제)
                if not is_short_contained and min(left_diff, center_diff) > max(h_ref * 1.1, min_w * 0.35):
                    continue

                # 이미 2줄 이상 좌측 정렬이 확립된 클러스터에 좌측이 크게 어긋나는 줄 진입 차단
                if len(cl) >= 2 and not is_short_contained:
                    cl_lefts = [
                        (c["cx"] * cos_t + c["cy"] * sin_t) - c["poly_w"] * 0.5 for c in cl
                    ]
                    cl_centers = [c["cx"] * cos_t + c["cy"] * sin_t for c in cl]
                    if float(np.std(cl_lefts)) < 6.0 and float(np.std(cl_centers)) > 12.0:
                        if left_diff > h_ref * 0.9 and center_diff > h_ref * 0.6:
                            continue

                # 수평 겹침 최소 조건
                if overlap_u <= 0.0 and min(center_diff, left_diff) > h_ref * 1.0:
                    continue

                # [가드 3] 폭 급변 가드 (contain_u >= 0.85 짧은 후속 줄은 면제)
                if (
                    not is_short_contained
                    and (max_w / max(1.0, min_w)) > 2.4
                    and left_diff > h_ref * 0.7
                    and center_diff > h_ref * 0.7
                ):
                    continue

                # [가드 4] 굵기(Bold <-> Regular) 및 정렬(center <-> left) 전환 차단 (소제목-본문 과병합 방지, 카드 셀 스택 면제)
                if not is_card_cell_stack:
                    if bool(last["bold"]) != bool(ln["bold"]):
                        continue
                    # 상단 center 소제목(폭이 더 좁고 중앙 정렬) + 하단 left 본문 전환 차단
                    if (
                        not is_short_contained
                        and last["poly_w"] < ln["poly_w"] * 0.88
                        and center_diff < left_diff * 0.6
                        and left_diff > max(10.0, h_ref * 0.45)
                    ):
                        continue
                    # 이미 2줄 이상 정렬 축(center vs left)이 확립된 클러스터에 반대 정렬 줄 진입 차단
                    if len(cl) >= 2 and not is_short_contained:
                        cl_cxs = [c["cx"] * cos_t + c["cy"] * sin_t for c in cl]
                        cl_lxs = [cx_i - c["poly_w"] * 0.5 for cx_i, c in zip(cl_cxs, cl)]
                        is_cl_center = float(np.std(cl_cxs)) < 6.0 and float(np.std(cl_lxs)) > 10.0
                        is_cl_left = float(np.std(cl_lxs)) < 6.0 and float(np.std(cl_cxs)) > 10.0
                        if is_cl_center and center_diff > max(8.0, h_ref * 0.45) and left_diff <= max(6.0, h_ref * 0.30):
                            continue
                        if is_cl_left and left_diff > max(8.0, h_ref * 0.45) and center_diff <= max(6.0, h_ref * 0.30):
                            continue

                # [가드 4b] 콜론(:) 구분 헤딩 패턴(Core/Node A/Tier 1/Step 1/1.)과 본문 과병합 방지
                if (
                    _COLON_HEADING_PREFIX_RE.match(last["text"])
                    and (pt_last > pt_ln * 1.05 or len(cl) == 1)
                ):
                    continue

                # 카드 경계선 여부
                if abs(avg_ang) < 2.5 and _has_strong_separator_between(img_bgr, last["bbox"], ln["bbox"]):
                    continue

                if local_dy < best_gap:
                    best_gap = local_dy
                    best_cluster_idx = idx
                    best_is_hetero_cell_stack = bool(
                        is_card_cell_stack and not (0.78 <= size_ratio <= 1.28)
                    )

            if best_cluster_idx >= 0:
                if best_is_hetero_cell_stack:
                    ln["_from_card_cell_stack"] = True
                    b_clusters[best_cluster_idx][-1]["_from_card_cell_stack"] = True
                b_clusters[best_cluster_idx].append(ln)
            else:
                b_clusters.append([ln])

        clusters.extend(b_clusters)

    # 3) 후처리 분리: 3줄 이상 클러스터에서 첫 줄-둘째 줄 간격이 이후 줄간격 평균보다 1.28배 이상 크거나
    #    첫 줄 크기가 둘째 줄보다 1.18배 이상 크면 첫 줄(카드 소제목)을 독립 분리 (카드 셀 스택 및 본문 오분리 방지)
    refined_clusters: list[list[dict[str, Any]]] = []
    for cl in clusters:
        if len(cl) >= 3 and not any(c.get("_from_card_cell_stack") for c in cl):
            ang = _weighted_median_angle(
                [c["angle_deg"] for c in cl],
                [c["poly_w"] for c in cl],
            )
            th = math.radians(ang)
            s_t, c_t = math.sin(th), math.cos(th)
            cl_sorted = sorted(cl, key=lambda c: -c["cx"] * s_t + c["cy"] * c_t)
            ys = [-c["cx"] * s_t + c["cy"] * c_t for c in cl_sorted]
            steps = [b - a for a, b in zip(ys[:-1], ys[1:])]
            first_step = steps[0]
            rest_mean = float(np.mean(steps[1:])) if len(steps) > 1 else first_step
            first_pt_ratio = cl_sorted[0]["font_size_pt"] / max(1.0, cl_sorted[1]["font_size_pt"])
            if (rest_mean > 4.0 and first_step >= rest_mean * 1.28) or first_pt_ratio >= 1.18:
                refined_clusters.append([cl_sorted[0]])
                refined_clusters.append(cl_sorted[1:])
                continue
        refined_clusters.append(cl)

    return refined_clusters


def _sync_adjacent_cluster_angles(
    clusters_meta: list[dict[str, Any]],
    img_w: int,
    img_h: int,
    max_angle_diff: float = 4.5,
) -> None:
    """v7.0: 같은 타일 내 인접 텍스트 박스(거리 근접 + |Δθ| <= 4.5°)의 회전 각도를
    폭 가중 중앙값으로 동기화하고 역회전 bbox 및 줄 정렬을 갱신.
    회전 임계 이상(|angle| >= 2.2°) 라인 폭 합이 그룹 전체 폭 합의 60% 미만이면 0.0° 강제 스냅.
    """
    n = len(clusters_meta)
    if n < 2:
        return

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    max_dist = max(90.0, max(img_w, img_h) * 0.10)
    for i in range(n):
        ai = float(clusters_meta[i]["raw_angle"])
        ax0, ay0, aw, ah = clusters_meta[i]["bbox"]
        ax1, ay1 = ax0 + aw, ay0 + ah
        for j in range(i + 1, n):
            aj = float(clusters_meta[j]["raw_angle"])
            # 둘 중 적어도 하나는 회전 임계 이상일 때만 동기화 대상 (수평 박스 간 불필요 동기화 방지)
            if abs(ai) < ROTATION_SNAP_THRESHOLD_DEG and abs(aj) < ROTATION_SNAP_THRESHOLD_DEG:
                continue
            if abs(ai - aj) > max_angle_diff:
                continue
            bx0, by0, bw, bh = clusters_meta[j]["bbox"]
            bx1, by1 = bx0 + bw, by0 + bh
            gap_x = max(0.0, max(ax0, bx0) - min(ax1, bx1))
            gap_y = max(0.0, max(ay0, by0) - min(ay1, by1))
            dist = math.hypot(gap_x, gap_y)
            if dist <= max_dist:
                _union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)

    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        all_angs: list[float] = []
        all_ws: list[float] = []
        all_skews: list[float] = []
        tilted_w_sum = 0.0
        total_w_sum = 0.0
        for idx in idxs:
            for c in clusters_meta[idx]["cl"]:
                c_ang = float(c["angle_deg"])
                c_w = float(c["poly_w"])
                c_skew = float(c.get("edge_skew", 0.0))
                all_angs.append(c_ang)
                all_ws.append(c_w)
                all_skews.append(c_skew)
                total_w_sum += c_w
                if abs(c_ang) >= ROTATION_SNAP_THRESHOLD_DEG and not (c_skew >= 3.0 and abs(c_ang) < 4.5):
                    tilted_w_sum += c_w
        synced_raw = _weighted_median_angle(all_angs, all_ws)
        synced_skew = _weighted_median_angle(all_skews, all_ws)
        if total_w_sum <= 0.0 or (tilted_w_sum / total_w_sum) < 0.60:
            synced_rot = 0.0
        else:
            synced_rot = _snap_rotation_angle(
                synced_raw,
                edge_skew=synced_skew,
                poly_w=max(all_ws) if all_ws else None,
                is_single_line=(len(all_angs) == 1),
            )
        for idx in idxs:
            meta = clusters_meta[idx]
            if meta["rotation_deg"] != synced_rot:
                meta["raw_angle"] = synced_raw
                meta["rotation_deg"] = synced_rot
                cl = meta["cl"]
                th = math.radians(synced_rot)
                c_t, s_t = math.cos(th), math.sin(th)
                cl.sort(key=lambda c: -c["cx"] * s_t + c["cy"] * c_t)
                bbox, ink_bbox = _compute_unrotated_block_bbox(cl, synced_rot)
                meta["bbox"] = bbox
                meta["ink_bbox"] = ink_bbox
                meta["text"] = "\n".join(c["text"] for c in cl)


def _is_numeric_kpi_text(text: str) -> bool:
    """60.2%, 0.490, -27.3% 등 카드 대형 숫자 지표 여부 판별 (슬라이드 제목 오분류 방지)."""
    clean = re.sub(r"\s+", "", text)
    if not clean:
        return False
    num_chars = sum(1 for ch in clean if ch.isdigit() or ch in ".%+-~,/()")
    return (num_chars / len(clean)) >= 0.70


def _role_peer_family(role: str) -> str:
    """Typographic Peer Group 비교용 역할군 정규화 (body/caption 동일군)."""
    if role in ("body", "caption"):
        return "body"
    return role


def _harmonize_slide_bold_consistency(styled_blocks: list[dict[str, Any]]) -> None:
    """v7.0 슬라이드 내 Typographic Peer Group Bold 일관성 통일 및 시각 위계 역전 방지.

    1) Peer Group 통일 조건: not is_title, detected_style == 'gothic', not KPI, not card_cell_stack,
       크기비 <= 1.22, Lab ΔE <= 20.0, 동일 역할군.
       그룹 중앙값(g_sr >= g_thresh or g_ih <= 17.0 or g_cl < 118.0)으로 Bold를 통일하고,
       Malgun Gothic의 ttf_path(malgun.ttf / malgunbd.ttf)까지 동기화한다.
    2) Hierarchy Monotonicity Guard: 본문(body) 중 Bold가 존재할 때 제목/소제목이 Regular로
       역전되어 있으면 무조건 Bold=True 및 system(Malgun Gothic) TTF 경로로 동기화한다.
    """
    n = len(styled_blocks)
    if n < 2:
        return

    eligible = [
        i
        for i, b in enumerate(styled_blocks)
        if (not b["is_title"])
        and (b["style_info"].get("detected_style") == "gothic")
        and (not b["is_kpi"])
        and (not b["is_cell_stack"])
    ]
    if len(eligible) >= 2:
        parent = {i: i for i in eligible}

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        for idx_a in range(len(eligible)):
            i = eligible[idx_a]
            ba = styled_blocks[i]
            fam_a = _role_peer_family(str(ba["style_info"].get("role") or "body"))
            ih_a = max(1.0, float(ba["avg_ink_h"]))
            col_a = ba["rep_color"]
            for idx_b in range(idx_a + 1, len(eligible)):
                j = eligible[idx_b]
                bb = styled_blocks[j]
                fam_b = _role_peer_family(str(bb["style_info"].get("role") or "body"))
                if fam_a != fam_b:
                    continue
                ih_b = max(1.0, float(bb["avg_ink_h"]))
                if (max(ih_a, ih_b) / min(ih_a, ih_b)) > 1.22:
                    continue
                if _color_delta_e_lab(col_a, bb["rep_color"]) > 20.0:
                    continue
                _union(i, j)

        groups: dict[int, list[int]] = {}
        for i in eligible:
            groups.setdefault(_find(i), []).append(i)

        for idxs in groups.values():
            if len(idxs) < 2:
                continue
            g_ih = float(np.median([styled_blocks[i]["avg_ink_h"] for i in idxs]))
            g_sr = float(np.median([styled_blocks[i]["avg_stroke_ratio"] for i in idxs]))
            g_cl = float(np.median([styled_blocks[i]["avg_contrast_l"] for i in idxs]))
            g_thresh = float(np.interp(g_ih, [14.0, 20.0, 28.0], [0.138, 0.130, 0.112]))
            group_bold = bool((g_sr >= g_thresh) or (g_ih <= 17.0) or (g_cl < 118.0))
            malgun_sync = get_system_malgun_font(bold=group_bold)

            for i in idxs:
                si = styled_blocks[i]["style_info"]
                si["bold"] = group_bold
                if str(si.get("font_name") or "").strip().lower() == "malgun gothic":
                    si["ttf_path"] = malgun_sync["ttf_path"]
                    si["font_id"] = malgun_sync["font_id"]

    # 시각 위계 역전 방지 규칙 (Hierarchy Monotonicity Guard)
    body_blocks = [
        b
        for b in styled_blocks
        if (not b["is_title"])
        and (not b["is_kpi"])
        and str(b["style_info"].get("role") or "") == "body"
    ]
    if body_blocks:
        body_med_pt = float(np.median([float(b["meta"]["init_pt"]) for b in body_blocks]))
        body_any_bold = any(bool(b["style_info"].get("bold")) for b in body_blocks)
        if body_any_bold and body_med_pt > 0.0:
            malgun_bold_sync = get_system_malgun_font(bold=True)
            pt_threshold = body_med_pt * 1.12
            for b in styled_blocks:
                if b["is_kpi"]:
                    continue
                si = b["style_info"]
                role = str(si.get("role") or "")
                cl = b["meta"]["cl"]
                init_pt = float(b["meta"]["init_pt"])
                first_line_pt = float(cl[0]["font_size_pt"]) if cl else init_pt
                is_heading_or_title = b["is_title"] or role in ("heading", "title")
                is_subhead_by_size = (len(cl) <= 2) and (
                    init_pt >= pt_threshold
                    or (b["is_cell_stack"] and first_line_pt >= pt_threshold)
                )
                if (is_heading_or_title or is_subhead_by_size) and not bool(si.get("bold")):
                    si["bold"] = True
                    if (
                        str(si.get("font_source") or "").strip().lower() == "system"
                        or str(si.get("font_name") or "").strip().lower() == "malgun gothic"
                    ):
                        si["ttf_path"] = malgun_bold_sync["ttf_path"]
                        si["font_id"] = malgun_bold_sync["font_id"]
                    if b["is_cell_stack"]:
                        for c in cl:
                            if float(c["font_size_pt"]) >= pt_threshold:
                                c["bold"] = True


def _detect_title_flags(
    clusters_meta: list[dict[str, Any]],
    img_w: int,
    img_h: int,
) -> list[bool]:
    """슬라이드 내 모든 텍스트 블록 중 실제 슬라이드 제목(title) 판별."""
    if not clusters_meta:
        return []

    candidate_pts = [
        m["init_pt"] for m in clusters_meta if not _is_numeric_kpi_text(m["text"])
    ]
    if not candidate_pts:
        return [False] * len(clusters_meta)

    max_pt = max(candidate_pts)
    is_cover_slide = len(clusters_meta) <= 5
    flags: list[bool] = []

    for m in clusters_meta:
        text = m["text"]
        pt = m["init_pt"]
        bw = m["bbox"][2]
        cy = m["bbox"][1] + m["bbox"][3] * 0.5
        if _is_numeric_kpi_text(text):
            flags.append(False)
            continue

        is_largest = pt >= max_pt * 0.85 and pt >= 17.5
        # 표지형 슬라이드(<=5블록)에서는 위치가 하단부라도 최대 폰트 대제목을 제목으로 인정
        is_cover_main_title = is_cover_slide and (pt >= max_pt * 0.90) and (pt >= 18.0)
        in_title_zone = (cy <= img_h * 0.42) or is_cover_main_title
        # 최상단(26% 이내) 대형 헤드라인은 카드 내부 큰 제목보다 작더라도 슬라이드 제목으로 인정
        is_top_banner_title = (cy <= img_h * 0.26) and (pt >= 15.0) and (bw >= img_w * 0.18)
        flags.append(bool((is_largest and in_title_zone) or is_cover_main_title or is_top_banner_title))

    return flags


def extract_text_layers(
    image_path: str,
    slide_width_in: float,
    slide_height_in: float,
    font_ttf_path: str | None = None,
    font_family_name: str | None = None,
    output_mask_path: str | None = None,
    font_mode: str = "auto",
    force_font_id: str | None = None,
) -> dict[str, Any]:
    """슬라이드 이미지에서 한글/영문/숫자 텍스트 레이어(스마트 서체 자동 매칭 포함)와 2-Tier 텍스트 마스크 추출."""
    img_bgr = imread_unicode(image_path)
    img_h, img_w = img_bgr.shape[:2]
    pt_per_px = (float(slide_height_in) * 72.0) / float(img_h)

    # 1차 보정용 기준 TTF 결정
    malgun_default = get_system_malgun_font(bold=False)
    forced_font_info: dict[str, Any] | None = None
    if force_font_id:
        forced_font_info = ensure_font_installed(force_font_id, allow_fallback=True)
        base_ttf = forced_font_info["ttf_path"]
    elif font_mode != "auto" and font_ttf_path and Path(font_ttf_path).exists():
        base_ttf = font_ttf_path
    else:
        base_ttf = malgun_default["ttf_path"]

    raw_items = _run_multipass_ocr(img_bgr)
    full_text_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    valid_segments: list[dict[str, Any]] = []

    all_feats = [_extract_line_features(img_bgr, item, slide_height_in, base_ttf) for item in raw_items]
    edges_cache = cv2.Canny(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), 50, 140)

    for feat in all_feats:
        # 비텍스트 소품/회중시계 로마숫자/고채도·선화 아이콘 오탐(예: VISA, XII, 팁, nu, 효게)은 삭제 마스크(text_mask)에서도 100% 보호
        is_wm = _is_watermark(feat["text"], feat["bbox"], img_w, img_h)
        is_noise = (
            _is_non_text_noise(feat, img_w, img_h, img_bgr=img_bgr)
            or _is_icon_false_positive(feat, all_feats, img_bgr, img_w, img_h, edges_cache=edges_cache)
            or _is_3d_prop_ghost_text(feat, all_feats)
        )
        mx0, my0, mx1, my1 = feat.pop("mask_roi")
        local_mask = feat.pop("local_mask")
        if is_noise and not is_wm:
            continue

        # [Tier 1] 인페인팅용 스트로크 마스크에는 저신뢰도(>=0.25) 작은 글자·영문·워터마크·선두 불릿(•) 포함
        if local_mask.shape == (my1 - my0, mx1 - mx0):
            full_text_mask[my0:my1, mx0:mx1] = cv2.bitwise_or(
                full_text_mask[my0:my1, mx0:mx1], local_mask
            )

        # [v7.1] 우하단 NotebookLM 등 워터마크: 과도한 좌측(-54px)/상단(-15px) 확장 제거 ->
        # 실로고 폭(1.65*wbh) 기반 타이트 박스로 인접 소품(s09 수첩 모서리 등) 100% 보존!
        if is_wm:
            wbx, wby, wbw, wbh = feat["bbox"]
            pad_l_wm = max(20, min(30, int(round(wbh * 1.65))))
            pad_y_wm = max(3, min(6, int(round(wbh * 0.30))))
            pad_r_wm = max(6, min(12, int(round(wbh * 0.50))))
            wm_x0 = max(int(img_w * 0.88), wbx - pad_l_wm)
            wm_y0 = max(int(img_h * 0.93), wby - pad_y_wm)
            wm_x1 = min(img_w, wbx + wbw + pad_r_wm)
            wm_y1 = min(img_h, wby + wbh + pad_y_wm)
            full_text_mask[wm_y0:wm_y1, wm_x0:wm_x1] = 255

        # 선두 불릿(•/·) 잔상 방지 및 텍스트 보존: 수평 텍스트 줄 좌측 바깥에 텍스트와 유사한 색상의 소형 고립 점이 있으면 마스크 포함 + 플래그 기록
        bx, by, bw_box, bh_box = feat["bbox"]
        if abs(feat["angle_deg"]) < 2.5 and bh_box <= 40 and bx > 8:
            bl_x0 = max(0, bx - max(10, int(bh_box * 1.15)))
            bl_x1 = min(img_w, bx + 2)
            bl_y0 = max(0, by)
            bl_y1 = min(img_h, by + bh_box)
            if bl_x1 - bl_x0 >= 6 and bl_y1 - bl_y0 >= 6:
                bl_crop = img_bgr[bl_y0:bl_y1, bl_x0:bl_x1]
                bl_attrs = extract_ink_mask_and_attributes(bl_crop, (1, 1, 1, 1))
                bl_m = bl_attrs.get("sub_mask")
                if bl_m is not None and _color_distance(bl_attrs["color_hex"], feat["color_hex"]) < 85.0:
                    nl_b, _, st_b, _ = cv2.connectedComponentsWithStats((bl_m > 0).astype(np.uint8) * 255, 8)
                    # [v7.0] 선두 단색 아이콘(신전 🏛️, 빌딩 🏢 등) 오탐 방지 가드:
                    # 실제 불릿(•/·)은 소형 고립 점 1~2개(총 잉크 <= 0.18*h², 대형 컴포넌트 0개)여야 함!
                    total_bl_ink = int((bl_m > 0).sum())
                    has_large_icon_part = any(
                        max(int(st_b[k, cv2.CC_STAT_WIDTH]), int(st_b[k, cv2.CC_STAT_HEIGHT])) > int(bh_box * 0.48)
                        for k in range(1, nl_b)
                    )
                    if total_bl_ink <= max(65, int(0.18 * bh_box * bh_box)) and (nl_b - 1) <= 2 and (not has_large_icon_part):
                        for bi in range(1, nl_b):
                            bcw = int(st_b[bi, cv2.CC_STAT_WIDTH])
                            bch = int(st_b[bi, cv2.CC_STAT_HEIGHT])
                            barea = int(st_b[bi, cv2.CC_STAT_AREA])
                            if 3 <= bcw <= int(bh_box * 0.45) and 3 <= bch <= int(bh_box * 0.45) and barea >= 6:
                                bcx0 = bl_x0 + int(st_b[bi, cv2.CC_STAT_LEFT])
                                bcy0 = bl_y0 + int(st_b[bi, cv2.CC_STAT_TOP])
                                rel_cy = (int(st_b[bi, cv2.CC_STAT_TOP]) + bch * 0.5) / max(1.0, float(bl_y1 - bl_y0))
                                if 0.28 <= rel_cy <= 0.72:
                                    feat["has_leading_bullet"] = True
                                    cv2.circle(
                                        full_text_mask,
                                        (bcx0 + bcw // 2, bcy0 + bch // 2),
                                        max(4, max(bcw, bch) // 2 + 3),
                                        255,
                                        -1,
                                    )

        # [Tier 2] 편집 가능 TextBox 레이어 필터링
        if feat["score"] < 0.45:
            continue
        if is_wm:
            continue

        valid_segments.append(feat)

    # [v7.0] 기울어진/저신뢰/라틴악센트 오타 세그먼트 48px Bicubic 역회전 워핑 + Unsharp Mask 직접 재인식
    valid_segments = _re_recognize_tilted_segments(img_bgr, valid_segments)

    # [OCR-01] 슬라이드당 1회 Windows 내장 WinRT 한국어 OCR 배치 교차 재인식 (저신뢰도/소형 한글/공백 보정 대상)
    winrt_indices: list[int] = []
    winrt_crops: list[np.ndarray] = []
    for si, seg in enumerate(valid_segments):
        if _has_korean(seg["text"]) and (seg["score"] < 0.95 or seg["poly_h"] < 36.0):
            winrt_indices.append(si)
            winrt_crops.append(_make_deskewed_crop(img_bgr, seg["poly"], seg["poly_w"], seg["poly_h"]))

    if winrt_crops:
        winrt_texts = recognize_crops_batch_winrt(winrt_crops)
        for si, wt in zip(winrt_indices, winrt_texts):
            seg = valid_segments[si]
            best_txt = _choose_best_ocr_text(seg["text"], seg["score"], wt, poly_h=float(seg["poly_h"]))
            best_txt = _postprocess_korean_spacing(best_txt)
            # 선두 불릿이 감지되었는데 텍스트에 누락된 경우 '• ' 보존
            if seg.get("has_leading_bullet") and best_txt and best_txt[0] not in "•·▪-–—(":
                best_txt = "• " + best_txt
            seg["text"] = best_txt
            seg["font_size_pt"] = calibrate_font_size_pt(
                text=best_txt,
                ink_h_px=seg["ink_h"],
                ink_w_px=seg["ink_w"],
                slide_height_in=slide_height_in,
                img_height_px=img_h,
                font_ttf_path=base_ttf,
                safety_factor=0.995,
                is_bold=seg["bold"],
            )
    else:
        for seg in valid_segments:
            if seg.get("has_leading_bullet") and seg["text"] and seg["text"][0] not in "•·▪-–—(":
                seg["text"] = "• " + seg["text"]

    # [v4.2 Stage A] 괄호 내 누락/깨진 한자(CJK/Hanja) 자동 복구
    valid_segments = recover_hanja_in_parentheses(img_bgr, valid_segments)
    for seg in valid_segments:
        seg["text"] = apply_korean_ocr_rules(seg["text"], is_multiline=False)

    saved_mask_path = ""
    if output_mask_path:
        saved_mask_path = imwrite_unicode(output_mask_path, full_text_mask)

    lines = _merge_same_line_segments(valid_segments)
    clusters = _group_lines_to_clusters(img_bgr, lines)

    # 1차 클러스터 메타 구성 (폭 가중 중앙값 각도 + 2.2°/원근/짧은박스 스냅 + 타일 인접 각도 동기화)
    clusters_meta: list[dict[str, Any]] = []
    for cl in clusters:
        raw_ang = _weighted_median_angle(
            [c["angle_deg"] for c in cl],
            [c["poly_w"] for c in cl],
        )
        cl_edge_skew = _weighted_median_angle(
            [float(c.get("edge_skew", 0.0)) for c in cl],
            [c["poly_w"] for c in cl],
        )
        cl_max_w = max(float(c["poly_w"]) for c in cl)
        rot_deg = _snap_rotation_angle(
            raw_ang,
            edge_skew=cl_edge_skew,
            poly_w=cl_max_w,
            is_single_line=(len(cl) == 1),
        )
        theta = math.radians(rot_deg)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        cl.sort(key=lambda c: -c["cx"] * sin_t + c["cy"] * cos_t)
        bbox, ink_bbox = _compute_unrotated_block_bbox(cl, rot_deg)
        init_pt = round(float(np.median([c["font_size_pt"] for c in cl])), 1)
        clusters_meta.append(
            {
                "cl": cl,
                "raw_angle": raw_ang,
                "rotation_deg": rot_deg,
                "bbox": bbox,
                "ink_bbox": ink_bbox,
                "text": "\n".join(c["text"] for c in cl),
                "init_pt": init_pt,
            }
        )

    # 같은 타일 내 인접 박스 각도 동기화 (거리 근접 + |Δθ| <= 4.5°)
    _sync_adjacent_cluster_angles(clusters_meta, img_w, img_h, max_angle_diff=4.5)

    title_flags = _detect_title_flags(clusters_meta, img_w, img_h)

    # Phase 1: 스마트 서체 매칭 및 블록별 시각 특징 수집
    styled_blocks: list[dict[str, Any]] = []
    for meta, is_title in zip(clusters_meta, title_flags):
        cl = meta["cl"]
        bold_votes = sum(1 for c in cl if c["bold"])
        est_bold = bold_votes >= math.ceil(len(cl) * 0.5)
        rep_line = max(cl, key=lambda c: len(c["text"]))
        rep_color = rep_line["color_hex"]
        avg_ink_h = float(np.median([c["ink_h"] for c in cl]))
        avg_stroke_ratio = float(np.median([c["stroke_ratio"] for c in cl]))
        avg_contrast_l = float(np.median([float(c.get("contrast_l", 180.0)) for c in cl]))
        total_chars = sum(len(c["text"].strip()) for c in cl)
        first_txt = cl[0]["text"].lstrip() if cl else ""
        starts_bullet = bool(first_txt and first_txt[0] in "•·▪-–—") or bool(cl[0].get("has_leading_bullet"))
        is_cell_stack = any(bool(c.get("_from_card_cell_stack")) for c in cl)

        # 역할(role) 추정 (22px 절벽 해소)
        if is_title:
            role_hint = "title"
        elif (avg_ink_h >= 24.5 and len(cl) <= 2) or (
            avg_ink_h >= 22.0 and len(cl) <= 2 and total_chars <= 26 and not starts_bullet
        ):
            role_hint = "heading"
        elif len(cl) == 1 and len(rep_line["text"]) <= 12:
            role_hint = "label"
        elif len(cl) <= 2 and any("(" in c["text"] for c in cl):
            role_hint = "caption"
        else:
            role_hint = "body"

        # 서체 결정 (auto vs 강제 지정)
        if font_mode == "auto" and forced_font_info is None:
            style_info = classify_text_style(
                ink_mask=rep_line.get("sub_mask"),
                ink_h=avg_ink_h,
                is_title=is_title,
                stroke_ratio=avg_stroke_ratio,
                role_hint=role_hint,
                is_bold_hint=est_bold,
                contrast_l=avg_contrast_l,
            )
        else:
            if forced_font_info is not None:
                f_name = forced_font_info["family_name"]
                f_ttf = forced_font_info["ttf_path"]
                f_id = forced_font_info["font_id"]
                f_src = "noonnu"
                f_reason = f"사용자 지정 서체({f_name})"
            else:
                f_name = font_family_name or malgun_default["family_name"]
                f_ttf = font_ttf_path or malgun_default["ttf_path"]
                f_id = "custom"
                f_src = "noonnu" if "malgun" not in f_name.lower() else "system"
                f_reason = f"지정 서체({f_name})"
            style_info = {
                "role": role_hint,
                "detected_style": "gothic",
                "font_source": f_src,
                "font_id": f_id,
                "font_name": f_name,
                "ttf_path": f_ttf,
                "bold": True if is_title else est_bold,
                "font_reason": f_reason,
            }

        styled_blocks.append(
            {
                "meta": meta,
                "is_title": bool(is_title),
                "is_kpi": _is_numeric_kpi_text(meta["text"]),
                "is_cell_stack": is_cell_stack,
                "rep_color": rep_color,
                "avg_ink_h": avg_ink_h,
                "avg_stroke_ratio": avg_stroke_ratio,
                "avg_contrast_l": avg_contrast_l,
                "style_info": style_info,
            }
        )

    # Phase 2: 최종 calibrate_font_size_pt 직전 슬라이드 내 Typographic Peer Group Bold 일관성 통일
    _harmonize_slide_bold_consistency(styled_blocks)

    # Phase 3: 최종 TextBox 생성 (실제 결정 TTF 기준 폰트 크기 정밀 재보정)
    malgun_reg_ttf = get_system_malgun_font(bold=False)["ttf_path"]
    malgun_bld_ttf = get_system_malgun_font(bold=True)["ttf_path"]
    textboxes: list[dict[str, Any]] = []
    for idx, sb in enumerate(styled_blocks, start=1):
        meta = sb["meta"]
        is_title = sb["is_title"]
        is_cell_stack = sb["is_cell_stack"]
        rep_color = sb["rep_color"]
        style_info = sb["style_info"]
        cl = meta["cl"]
        rot_deg = meta["rotation_deg"]
        bbox = meta["bbox"]
        ink_bbox = meta["ink_bbox"]
        theta = math.radians(rot_deg)
        cos_t, sin_t = math.cos(theta), math.sin(theta)

        final_ttf = style_info["ttf_path"]
        final_font_name = style_info["font_name"]
        final_bold = bool(style_info["bold"])
        is_malgun = str(final_font_name).strip().lower() == "malgun gothic"

        # 최종 결정된 실제 TTF 파일로 각 줄의 폰트 크기 정밀 재보정 (원본 1:1 근접 safety_factor=0.995)
        recalibrated_lines: list[dict[str, Any]] = []
        for c in cl:
            line_bold = bool(c["bold"]) if is_cell_stack else final_bold
            line_ttf = (
                (malgun_bld_ttf if line_bold else malgun_reg_ttf)
                if (is_cell_stack and is_malgun)
                else final_ttf
            )
            re_pt = calibrate_font_size_pt(
                text=c["text"],
                ink_h_px=c["ink_h"],
                ink_w_px=c["ink_w"],
                slide_height_in=slide_height_in,
                img_height_px=img_h,
                font_ttf_path=line_ttf,
                safety_factor=0.995,
                is_bold=line_bold,
            )
            recalibrated_lines.append(
                {
                    "text": c["text"],
                    "bbox": [int(v) for v in c["bbox"]],
                    "font_size_pt": float(re_pt),
                    "bold": line_bold,
                }
            )

        line_pts = [ln["font_size_pt"] for ln in recalibrated_lines]
        if len(line_pts) == 1:
            block_pt = line_pts[0]
        else:
            med_pt = float(np.median(line_pts))
            longest_idx = max(range(len(recalibrated_lines)), key=lambda k: len(recalibrated_lines[k]["text"]))
            block_pt = round(min(med_pt, recalibrated_lines[longest_idx]["font_size_pt"] * 1.02), 1)

        # 정렬(left / center / right) 정밀 판정 ([ALIGN-01] 4종 규칙 적용)
        cx_block = bbox[0] + bbox[2] * 0.5
        if is_title and abs(cx_block - img_w * 0.5) < img_w * 0.08:
            align = "center"
        elif len(cl) >= 2:
            local_cxs = [c["cx"] * cos_t + c["cy"] * sin_t for c in cl]
            lefts = [lcx - c["poly_w"] * 0.5 for lcx, c in zip(local_cxs, cl)]
            rights = [lcx + c["poly_w"] * 0.5 for lcx, c in zip(local_cxs, cl)]
            std_l = float(np.std(lefts))
            std_c = float(np.std(local_cxs))
            std_r = float(np.std(rights))
            # right 정렬은 명백한 우측 정렬일 때만 엄격 허용 (오판 차단)
            if std_r < 4.0 and std_r < min(std_l, std_c) * 0.4:
                align = "right"
            elif std_l <= std_c:
                align = "left"
            else:
                align = "center"
        else:
            # 단일 줄: 수직 인접 라벨과 좌측 X 일치 시 무조건 left, 카드 소제목/KPI/중앙 대칭 시 center
            has_left_aligned_sibling = False
            if style_info["role"] == "label":
                for other_m in clusters_meta:
                    if other_m is meta or len(other_m["cl"]) != 1:
                        continue
                    ox, oy, ow, oh = other_m["bbox"]
                    if abs(ox - bbox[0]) < 10 and 15 <= abs(oy - bbox[1]) <= 160:
                        has_left_aligned_sibling = True
                        break
            if has_left_aligned_sibling:
                align = "left"
            elif style_info["role"] in ("heading", "title") or _is_numeric_kpi_text(meta["text"]):
                align = "center"
            elif abs(cx_block - img_w * 0.5) < img_w * 0.08:
                align = "center"
            else:
                align = "left"

        # 줄간격 계산
        if len(cl) >= 2:
            local_cys = [-c["cx"] * sin_t + c["cy"] * cos_t for c in cl]
            steps = [b - a for a, b in zip(local_cys[:-1], local_cys[1:]) if b > a]
            pt_max = max(line_pts) if line_pts else block_pt
            pt_min = max(1.0, min(line_pts)) if line_pts else max(1.0, block_pt)
            is_multi_size_block = is_cell_stack or (pt_max / pt_min >= 1.25)
            if is_multi_size_block:
                # 다중 크기 셀 스택(예: s03 [Pre-2025])은 작은 줄 기준 과대 계산 방지 -> [1.04, 1.12] 클램핑
                ref_pt = float(np.mean(line_pts)) if line_pts else block_pt
                font_px_equiv = max(4.0, ref_pt / max(1e-6, pt_per_px))
                raw_ls = ((float(np.mean(steps)) / font_px_equiv) * 0.80) if steps else 1.08
                line_spacing = round(float(np.clip(raw_ls, 1.04, 1.12)), 2)
            else:
                font_px_equiv = max(4.0, block_pt / max(1e-6, pt_per_px))
                raw_ls = ((float(np.mean(steps)) / font_px_equiv) * 0.80) if steps else 1.15
                line_spacing = round(float(np.clip(raw_ls, 1.0, 1.38)), 2)
        else:
            line_spacing = 1.15

        textboxes.append(
            {
                "id": f"txt_{idx:03d}",
                "text": meta["text"],
                "bbox": bbox,
                "ink_bbox": ink_bbox,
                "rotation_deg": rot_deg,
                "ocr_raw_angle_deg": round(float(meta["raw_angle"]), 2),
                "is_title": bool(is_title),
                "role": style_info["role"],
                "detected_style": style_info["detected_style"],
                "font_source": style_info["font_source"],
                "font_id": style_info["font_id"],
                "font_name": final_font_name,
                "font_reason": style_info["font_reason"],
                "font_size_pt": float(block_pt),
                "bold": final_bold,
                "color_hex": rep_color,
                "align": align,
                "line_spacing": line_spacing,
                "lines": recalibrated_lines,
                "z_index": 100 + idx,
            }
        )

    # 단일 줄 heading 좌측 정렬 상속:
    # 바로 아래(수직 거리 <= 2.0 * h)에 좌측 X가 거의 일치(|x_head - x_body| <= 10px)하는
    # 좌측 정렬(align == "left") 본문 블록이 존재하면 align = "left" 상속
    for tb in textboxes:
        if tb.get("role") != "heading":
            continue
        if len(tb.get("lines") or []) != 1:
            continue
        hx, hy, hw, hh = tb["bbox"]
        hh_ref = max(1.0, float(hh))
        for other in textboxes:
            if other is tb:
                continue
            if other.get("align") != "left":
                continue
            if other.get("role") in ("title",):
                continue
            bx, by, bw, bh = other["bbox"]
            v_gap = float(by) - float(hy + hh)
            if -0.3 * hh_ref <= v_gap <= 2.0 * hh_ref and abs(float(hx) - float(bx)) <= 10.0:
                tb["align"] = "left"
                break

    # [v4.2 Stage C + 단일 슬라이드 Stage B] 멀티라인 한국어 규칙 교정 및 슬라이드 내 자가일관성 보정
    textboxes = postcorrect_slide_textboxes(textboxes)

    return {
        "image_width": int(img_w),
        "image_height": int(img_h),
        "text_mask_path": saved_mask_path,
        "texts": textboxes,
    }
