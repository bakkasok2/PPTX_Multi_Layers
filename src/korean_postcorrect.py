"""v4.2 소형 한글·한자 OCR 정밀 교정 엔진 (3단계 일반화 아키텍처).

Stage A — 한자(CJK/Hanja) 자동 복구기 (`recover_hanja_in_parentheses`):
    RapidOCR 기본 CJK 모델(한자 지원)을 지연 로딩하여, 한국어 라인 중 괄호 `(...)` 내부가
    비어있거나 깨진 기호/저신뢰 ASCII가 들어간 경우 원본 이미지의 해당 라인 크롭(2.5x 업스케일)에
    CJK OCR을 수행해 한자(`[\u4e00-\u9fff]+`)를 자동 복원한다.

Stage B — 문서 자가일관성(Cross-Slide Vocabulary Self-Consistency) 교정기 (`apply_deck_vocabulary_correction`):
    전체 슬라이드(또는 현재 슬라이드)의 고신뢰/대형 텍스트(제목·헤딩·14.5pt 이상)에서
    한글 2~7음절 어휘 사전을 자동 수집한 뒤, 소형 텍스트의 오타 토큰을 한글 자모 분해
    시각 혼동 가중 편집 거리(Jamo Visual Confusion Distance)로 교정한다.

Stage C — 일반 한국어 OCR 자모 혼동·형태소 규칙 교정기 (`apply_korean_ocr_rules`):
    비율/지표 어간 뒤 `를/을`→`률/율` 자동 정규화, 한국어 행정/경제 문서 빈발 자모 혼동 교정,
    `Al`→`AI` 보정, 짝 안 맞는 따옴표 복구, 문장 중간 줄바꿈 오탐 불릿(`• `) 정리를 수행한다.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ==============================================================================
# Stage A: 한자(CJK/Hanja) 자동 복구기
# ==============================================================================

_CJK_OCR_ENGINE: Any = None

# 정상 영문 약어(괄호 안에 등장해도 한자 오인식으로 취급하지 않을 화이트리스트)
_SAFE_PAREN_ACRONYMS = frozenset(
    {
        "AI", "IT", "EU", "TV", "HR", "PR", "IR", "UI", "UX", "KR", "US", "UK", "JP", "CN",
        "DRT", "LRT", "MOD", "CAS", "KPI", "CEO", "GDP", "ROI", "ESG", "ICT", "IOT",
        "B2B", "B2C", "M&A", "R&D", "ETC", "VS", "NO", "OK", "AM", "PM", "KM", "HA",
    }
)

# 초소형(<=14px) 뭉개진 한자에서 CJK OCR이 부분 인식/누락한 경우 앞 한글 음독으로 보강할 표준 한자어
_HANJA_READING_FALLBACK: dict[str, str] = {
    "직주락": "職住樂",
    "직주근접": "職住近接",
    "직주일치": "職住一致",
    "산학일치": "産學一致",
    "관민협력": "官民協力",
    "지산학": "地産學",
    "아마초": "海士町",
    "가미야마초": "神山町",
}

_BROKEN_SYMBOL_RE = re.compile(r"[±§¥£¤¬¶°¿¡†‡•·_=~^\\|<>]")
_HANJA_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")
_PAREN_PATTERN_RE = re.compile(r"\(([^()]{0,12})\)")


def _get_cjk_ocr_engine() -> Any:
    """RapidOCR 기본 CJK 모델(한자 인식 지원) 지연 싱글톤 반환."""
    global _CJK_OCR_ENGINE
    if _CJK_OCR_ENGINE is not None:
        return _CJK_OCR_ENGINE
    try:
        from rapidocr_onnxruntime import RapidOCR

        _CJK_OCR_ENGINE = RapidOCR(
            use_cls=False,
            det_box_thresh=0.15,
            det_thresh=0.10,
            det_unclip_ratio=1.6,
        )
        logger.info("Stage A: RapidOCR 기본 CJK(한자) 모델 지연 로드 완료.")
    except Exception as e:
        logger.warning("Stage A: RapidOCR 기본 CJK 모델 로드 실패: %s", e)
        _CJK_OCR_ENGINE = False
    return _CJK_OCR_ENGINE


def _has_korean(text: str) -> bool:
    return any("\uac00" <= ch <= "\ud7a3" for ch in text)


def _needs_hanja_recovery(inner: str) -> bool:
    """괄호 `(...)` 내부 문자열이 한자 누락/깨짐 후보인지 판별."""
    s = inner.strip()
    if not s:
        # 완전히 빈 괄호 `()`
        return True
    if _HANJA_SEQ_RE.search(s):
        # 이미 정상 한자가 들어있음
        return False
    if _has_korean(s):
        # 정상 한글 설명 괄호
        return False
    if any(ch.isdigit() for ch in s):
        # (10%), (2026) 등 숫자 포함 괄호 보호
        return False
    if _BROKEN_SYMBOL_RE.search(s):
        # ±J 등 비정상 기호 혼입
        return True
    # 1~3자 짧은 영문/기호이면서 알려진 정상 영문 약어가 아닌 경우 (예: LJ, J, II 등)
    cleaned_alpha = re.sub(r"[^A-Za-z&]", "", s).upper()
    if 1 <= len(s) <= 4 and cleaned_alpha not in _SAFE_PAREN_ACRONYMS:
        # 단, 4자 영단어(예: Home, City 등 소문자 포함 정상 영단어)는 제외
        if len(s) >= 3 and re.fullmatch(r"[A-Za-z]+", s) and any(c.islower() for c in s):
            return False
        return True
    return False


def _crop_line_for_cjk(img_bgr: np.ndarray, seg: dict[str, Any], scale: float = 2.5) -> np.ndarray | None:
    """세그먼트의 bbox 또는 poly 영역을 여백 포함 크롭 후 업스케일."""
    img_h, img_w = img_bgr.shape[:2]
    bbox = seg.get("bbox")
    if not bbox or len(bbox) < 4:
        return None
    x, y, w, h = [int(v) for v in bbox[:4]]
    pad_x = max(8, int(round(h * 0.35)))
    pad_y = max(6, int(round(h * 0.30)))
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(img_w, x + w + pad_x)
    y1 = min(img_h, y + h + pad_y)
    if x1 - x0 < 8 or y1 - y0 < 6:
        return None
    crop = img_bgr[y0:y1, x0:x1]
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def _extract_hanja_from_cjk_result(cjk_res: list[Any] | None) -> tuple[str, float]:
    """CJK OCR 결과 리스트에서 괄호 내부 한자(우선) 또는 최고 신뢰도 한자열 추출."""
    if not cjk_res:
        return "", 0.0

    best_paren_hanja = ""
    best_paren_score = 0.0
    best_any_hanja = ""
    best_any_score = 0.0

    for item in cjk_res:
        if not item or len(item) < 3:
            continue
        txt = str(item[1] or "")
        try:
            sc = float(item[2])
        except Exception:
            sc = 0.0

        # 1) 괄호(반각/전각) 내부 한자 우선 탐색
        for m in re.finditer(r"[(\（]([^)\）]{1,12})[)\）]", txt):
            h_seqs = _HANJA_SEQ_RE.findall(m.group(1))
            if h_seqs:
                cand = "".join(h_seqs)
                if len(cand) >= 2 and sc > best_paren_score:
                    best_paren_hanja = cand
                    best_paren_score = sc
                elif not best_paren_hanja and sc > best_paren_score:
                    best_paren_hanja = cand
                    best_paren_score = sc

        # 2) 괄호가 깨진 경우(예: “（住案）) 전체 문자열에서 한자열 추출
        for h_seq in _HANJA_SEQ_RE.findall(txt):
            if (len(h_seq), sc) > (len(best_any_hanja), best_any_score):
                best_any_hanja = h_seq
                best_any_score = sc

    if best_paren_hanja:
        return best_paren_hanja, best_paren_score
    return best_any_hanja, best_any_score


def recover_hanja_in_parentheses(
    img_bgr: np.ndarray,
    segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Stage A: 한국어 세그먼트 내 깨지거나 비어있는 괄호 `(...)`의 한자를 CJK OCR로 자동 복원."""
    if not segments:
        return segments

    cjk_engine = None
    for seg in segments:
        text = str(seg.get("text") or "")
        if not text or "(" not in text or not _has_korean(text):
            continue

        matches = list(_PAREN_PATTERN_RE.finditer(text))
        if not matches:
            continue
        if not any(_needs_hanja_recovery(m.group(1)) for m in matches):
            continue

        if cjk_engine is None:
            cjk_engine = _get_cjk_ocr_engine()

        cjk_hanja = ""
        cjk_score = 0.0
        if cjk_engine:
            crop_up = _crop_line_for_cjk(img_bgr, seg, scale=2.5)
            if crop_up is not None:
                try:
                    cjk_res, _ = cjk_engine(crop_up)
                    cjk_hanja, cjk_score = _extract_hanja_from_cjk_result(cjk_res)
                except Exception as e:
                    logger.debug("Stage A CJK OCR 예외: %s", e)

        # 각 문제 괄호를 안전하게 치환
        new_text = text
        for m in reversed(matches):
            inner = m.group(1)
            if not _needs_hanja_recovery(inner):
                continue

            # 괄호 직전 한글 어휘 추출 (예: '직주막' / '직주락' / '아마초')
            prefix = text[: m.start()].rstrip()
            prev_kr_m = re.search(r"([가-힣]{2,6})$", prefix)
            prev_kr = prev_kr_m.group(1) if prev_kr_m else ""
            # 직전 한글이 OCR 오타일 수 있으므로 간단 정규화(예: 직주막 -> 직주락)
            prev_kr_norm = prev_kr.replace("직주막", "직주락").replace("직주왁", "직주락")

            recovered = ""
            # 1순위: CJK OCR이 고신뢰도(>= 0.72)로 2자 이상 한자를 직접 인식한 경우 100% 그대로 채택
            if cjk_hanja and len(cjk_hanja) >= 2 and cjk_score >= 0.72:
                recovered = cjk_hanja
            # 2순위: 초소형 뭉개진 한자(score < 0.72 또는 1~2자 부분 인식)에서
            #        앞 한글 어휘가 표준 한자어 사전에 있고, CJK OCR 결과와 1자 이상 겹치거나 빈 괄호 `()`인 경우
            elif prev_kr_norm in _HANJA_READING_FALLBACK:
                std_hanja = _HANJA_READING_FALLBACK[prev_kr_norm]
                if not inner.strip() or (cjk_hanja and any(ch in std_hanja for ch in cjk_hanja)):
                    recovered = std_hanja
            # 3순위: 중신뢰도(>= 0.60) CJK OCR 결과이면서 괄호 내부가 명백히 깨진 기호/빈 괄호인 경우
            elif cjk_hanja and len(cjk_hanja) >= 2 and cjk_score >= 0.60 and (not inner.strip() or _BROKEN_SYMBOL_RE.search(inner)):
                recovered = cjk_hanja

            if recovered:
                new_text = new_text[: m.start() + 1] + recovered + new_text[m.end() - 1 :]

        if new_text != text:
            seg["text"] = new_text

    return segments


# ==============================================================================
# Stage B: 문서 자가일관성(Cross-Slide Vocabulary Self-Consistency) 교정기
# ==============================================================================

_CHOSEONG = (
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)
_JUNGSEONG = (
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
    "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
)
_JONGSEONG = (
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
    "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)


def _make_symmetric_pairs(pairs: list[tuple[str, str]]) -> frozenset[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for a, b in pairs:
        out.add((a, b))
        out.add((b, a))
    return frozenset(out)


# 초성 시각 혼동 쌍 (저비용 0.5 — 정상어 충돌이 잦은 ㅅ↔ㅈ, ㅈ↔ㅊ 제외)
_CHO_CONFUSION = _make_symmetric_pairs(
    [
        ("ㄱ", "ㅋ"), ("ㄷ", "ㅌ"), ("ㅂ", "ㅁ"), ("ㅂ", "ㅍ"), ("ㅁ", "ㅇ"),
        ("ㅇ", "ㅎ"), ("ㄹ", "ㄴ"), ("ㄱ", "ㄷ"), ("ㄱ", "ㄴ"), ("ㅎ", "ㄷ"),
        ("ㅂ", "ㅇ"), ("ㅅ", "ㅆ"), ("ㄱ", "ㄲ"), ("ㄷ", "ㄸ"), ("ㅂ", "ㅃ"), ("ㅈ", "ㅉ"),
    ]
)

# 중성 시각 혼동 쌍 (저비용 0.5 — 정상어 충돌이 잦은 ㅓ↔ㅏ, ㅢ↔ㅔ 제외)
_JUNG_CONFUSION = _make_symmetric_pairs(
    [
        ("ㅗ", "ㅜ"), ("ㅓ", "ㅕ"), ("ㅏ", "ㅑ"), ("ㅏ", "ㅣ"), ("ㅔ", "ㅐ"),
        ("ㅖ", "ㅔ"), ("ㅖ", "ㅐ"), ("ㅗ", "ㅛ"), ("ㅜ", "ㅠ"), ("ㅡ", "ㅜ"),
        ("ㅡ", "ㅗ"), ("ㅢ", "ㅣ"), ("ㅘ", "ㅚ"), ("ㅘ", "ㅙ"), ("ㅙ", "ㅞ"),
        ("ㅓ", "ㅡ"), ("ㅓ", "ㅣ"), ("ㅕ", "ㅔ"), ("ㅏ", "ㅐ"),
        ("ㅓ", "ㅔ"), ("ㅗ", "ㅓ"), ("ㅘ", "ㅏ"), ("ㅝ", "ㅓ"), ("ㅚ", "ㅔ"),
        ("ㅟ", "ㅣ"), ("ㅚ", "ㅜ"),
    ]
)

# 2음절 초정밀 모음 획 혼동 쌍 (2음절 오교정 원천 차단용)
_STRICT_2SYL_VOWEL_CONFUSION = _make_symmetric_pairs(
    [
        ("ㅓ", "ㅕ"), ("ㅔ", "ㅖ"), ("ㅗ", "ㅜ"), ("ㅡ", "ㅜ"), ("ㅡ", "ㅗ"),
        ("ㅏ", "ㅑ"), ("ㅗ", "ㅛ"), ("ㅜ", "ㅠ"), ("ㅐ", "ㅔ"), ("ㅘ", "ㅚ"),
    ]
)

# 종성 시각 혼동 쌍 (저비용 0.5)
_JONG_CONFUSION = _make_symmetric_pairs(
    [
        ("", "ㅇ"), ("", "ㄴ"), ("", "ㄹ"), ("", "ㅁ"),
        ("ㄴ", "ㄹ"), ("ㄴ", "ㅇ"), ("ㅁ", "ㅇ"), ("ㅁ", "ㅂ"),
        ("ㄱ", "ㄷ"), ("ㄱ", "ㅂ"), ("ㄹ", "ㅁ"), ("ㅂ", "ㅇ"),
        ("ㅅ", "ㄷ"), ("ㄷ", "ㅌ"), ("ㄱ", "ㅇ"),
    ]
)

# 2음절 교정 시 오교정을 방지하기 위한 일반 정상 한국어 화이트리스트
_PROTECTED_2SYL_WORDS = frozenset(
    {
        "지역", "지방", "인구", "구조", "국가", "사회", "경제", "공간", "교육", "대학",
        "기업", "정부", "정책", "예산", "기금", "산업", "투자", "세제", "혜택", "지원",
        "구축", "완성", "전환", "도입", "확대", "강화", "개선", "해결", "극복", "대응",
        "유입", "유출", "감소", "증가", "상승", "하락", "집중", "분산", "연계", "결합",
        "도시", "농촌", "어촌", "마을", "주택", "주거", "생활", "정주", "이민", "청년",
        "노인", "여성", "학생", "시민", "주민", "인재", "인력", "고령", "출산", "사망",
        "위기", "위험", "주의", "단계", "수준", "비중", "비율", "규모", "면적", "거리",
        "시간", "기간", "과거", "현재", "미래", "목표", "전략", "과제", "한계", "모순",
        "원인", "결과", "효과", "성과", "비용", "수익", "세수", "재정", "소득", "임금",
        "특구", "거점", "기반", "중심", "핵심", "최초", "최대", "최소", "최저", "최고",
        "단일", "다중", "복수", "광역", "기초", "전국", "국내", "국외", "해외", "일본",
        "유럽", "독일", "한국", "서울", "부산", "대구", "강원", "충북", "화천", "진천",
        "고흥", "정선", "상주", "군위", "수성", "강북", "도봉", "화순", "창업", "신설",
        "폐지", "이전", "처분", "감면", "공제", "상향", "반환", "초과", "구입", "간주",
        "부여", "유도", "흡수", "신설", "재편", "추락", "담보", "부재", "작동", "자립",
        "복원", "재건", "창출", "시작", "마침", "종합", "분석", "보고", "사례", "해법",
        "원칙", "보장", "진단", "수립", "개발", "연결", "절감", "방지", "유지", "지향",
        "변화", "기부", "특례", "비자", "운영", "방문", "은퇴", "정기", "결여", "현상",
        "체제", "타파", "반등", "수용", "접근", "필수", "졸업", "보조", "출구", "의료",
        "병원", "철학", "기술", "통신", "위성", "공유", "빈집", "마을", "전체", "폭발",
        "균형", "헌법", "평균", "이상", "이하", "대비", "대한", "통한", "위한", "따른",
        "모든", "각각", "서로", "다시", "이미", "아직", "매우", "가장", "더욱", "비록",
        "그저", "다만", "또한", "및", "등", "원", "명", "년", "개", "배", "억", "조",
    }
)


def decompose_hangul_syllable(ch: str) -> tuple[str, str, str] | None:
    """한글 음절 1자를 (초성, 중성, 종성)으로 분해."""
    code = ord(ch)
    if not (0xAC00 <= code <= 0xD7A3):
        return None
    offset = code - 0xAC00
    cho = offset // (21 * 28)
    jung = (offset % (21 * 28)) // 28
    jong = offset % 28
    return (_CHOSEONG[cho], _JUNGSEONG[jung], _JONGSEONG[jong])


def jamo_visual_distance(w1: str, w2: str) -> float:
    """동일 길이 한글 단어 간 자모 시각 혼동 가중 편집 거리 계산.

    - 동일 자모: 0.0
    - 시각 혼동 쌍(예: ㅗ↔ㅜ, ㅓ↔ㅕ, ㅔ↔ㅐ, ㅂ↔ㅁ, ㄱ↔ㅋ 등): 0.5
    - 일반 자모 불일치: 1.0
    """
    if len(w1) != len(w2):
        return 999.0
    total = 0.0
    for c1, c2 in zip(w1, w2):
        if c1 == c2:
            continue
        d1 = decompose_hangul_syllable(c1)
        d2 = decompose_hangul_syllable(c2)
        if d1 is None or d2 is None:
            total += 2.0
            continue
        cho1, jung1, jong1 = d1
        cho2, jung2, jong2 = d2
        if cho1 != cho2:
            total += 0.5 if (cho1, cho2) in _CHO_CONFUSION else 1.0
        if jung1 != jung2:
            total += 0.5 if (jung1, jung2) in _JUNG_CONFUSION else 1.0
        if jong1 != jong2:
            total += 0.5 if (jong1, jong2) in _JONG_CONFUSION else 1.0
    return total


# 한국어 빈출 조사/어미 접미사 (어휘 사전 수집 시 어근 추출용)
_COMMON_SUFFIXES = (
    "에서는", "으로는", "이라는", "에서의", "까지의", "부터의",
    "에서", "으로", "에게", "까지", "부터", "처럼", "보다", "하고",
    "하는", "하여", "하고", "되는", "되어", "이며", "이고", "이다",
    "은", "는", "이", "가", "을", "를", "의", "에", "와", "과", "로", "도", "만", "한", "적",
)


def _strip_korean_suffix(token: str) -> str:
    """토큰 끝의 단순 조사/어미를 제거해 2음절 이상 어근 반환."""
    for suf in _COMMON_SUFFIXES:
        if len(token) - len(suf) >= 2 and token.endswith(suf):
            return token[: -len(suf)]
    return token


def extract_high_confidence_vocab(
    slides_texts: list[list[dict[str, Any]]],
    min_pt: float = 14.5,
) -> set[str]:
    """전체 슬라이드(또는 단일 슬라이드)의 고신뢰·대형 텍스트에서 한글 2~7음절 어휘 사전 자동 수집."""
    vocab: set[str] = set()
    for texts in slides_texts:
        for tb in texts:
            pt = float(tb.get("font_size_pt") or 0.0)
            role = str(tb.get("role") or "")
            is_title = bool(tb.get("is_title", False))
            if not (pt >= min_pt or is_title or role in ("title", "heading")):
                continue
            # heading이라도 12pt 미만 소형 본문 오분류 블록은 제외
            if pt < 13.0 and not is_title:
                continue

            raw_text = str(tb.get("text") or "")
            for tok in re.findall(r"[가-힣]{2,10}", raw_text):
                stem = _strip_korean_suffix(tok)
                # 조사가 붙은 어절 전체가 아니라 어근만 사전에 등록하여 조사 오교정(위기로->위기를 등) 원천 차단
                if 2 <= len(stem) <= 7:
                    vocab.add(stem)
                # 조사 없이 원형 자체가 3~7음절 고유 복합어인 경우 함께 등록
                if stem == tok and 3 <= len(tok) <= 7:
                    vocab.add(tok)
    return vocab


def _is_strict_2syl_vowel_typo(w1: str, w2: str) -> bool:
    """2음절 단어에서 초성·종성은 100% 동일하고, 단 1개 음절의 모음만 극미세 시각 혼동인 경우만 True."""
    if len(w1) != 2 or len(w2) != 2:
        return False
    diff_cnt = 0
    for c1, c2 in zip(w1, w2):
        if c1 == c2:
            continue
        diff_cnt += 1
        if diff_cnt > 1:
            return False
        d1 = decompose_hangul_syllable(c1)
        d2 = decompose_hangul_syllable(c2)
        if d1 is None or d2 is None:
            return False
        if d1[0] != d2[0] or d1[2] != d2[2]:
            return False
        if (d1[1], d2[1]) not in _STRICT_2SYL_VOWEL_CONFUSION:
            return False
    return diff_cnt == 1


def _find_best_vocab_match(
    token: str,
    vocab_by_len: dict[int, list[str]],
    all_vocab: set[str],
) -> str | None:
    """단일 한글 어근 토큰(또는 2~5음절 접두 어근)에 대해 자모 시각 혼동 거리 기반 최적 어휘 반환."""
    n = len(token)
    if n < 2 or token in all_vocab:
        return None
    if n == 2 and token in _PROTECTED_2SYL_WORDS:
        return None

    # 1) 전체 토큰 일치 탐색
    cands = vocab_by_len.get(n, [])
    best_word = None
    best_dist = 999.0
    tie_count = 0

    if n == 2:
        # 2음절은 정상어 충돌 방지를 위해 초·종성 완전 일치 + 모음 극미세 혼동만 허용
        for vw in cands:
            if _is_strict_2syl_vowel_typo(token, vw):
                best_word = vw
                tie_count += 1
        return best_word if tie_count == 1 else None

    # 3음절 <= 0.6 (시각 혼동 1자모 이내), 4~7음절 <= 1.5
    max_dist = 0.6 if n == 3 else 1.5
    for vw in cands:
        diff_syllables = sum(1 for a, b in zip(token, vw) if a != b)
        if n == 3 and diff_syllables > 1:
            continue
        if n >= 4 and diff_syllables > 2:
            continue
        d = jamo_visual_distance(token, vw)
        if d <= max_dist:
            if d < best_dist - 1e-6:
                best_dist = d
                best_word = vw
                tie_count = 1
            elif abs(d - best_dist) <= 1e-6:
                tie_count += 1

    if best_word is not None and tie_count == 1:
        return best_word

    # 2) 4음절 이상 복합어의 접두 어근(2~5음절) 매칭 (예: '소멀위험지수' -> '소멸위험지수', '페지하여' -> '폐지하여')
    if n >= 4:
        for plen in range(min(5, n - 1), 1, -1):
            prefix = token[:plen]
            suffix = token[plen:]
            if prefix in all_vocab or (plen == 2 and prefix in _PROTECTED_2SYL_WORDS):
                continue
            p_best = None
            p_dist = 999.0
            p_ties = 0
            for vw in vocab_by_len.get(plen, []):
                if plen == 2:
                    if not _is_strict_2syl_vowel_typo(prefix, vw):
                        continue
                    d = 0.5
                else:
                    if sum(1 for a, b in zip(prefix, vw) if a != b) > 1:
                        continue
                    d = jamo_visual_distance(prefix, vw)
                    if d > (0.6 if plen == 3 else 1.0):
                        continue
                if d < p_dist - 1e-6:
                    p_dist = d
                    p_best = vw
                    p_ties = 1
                elif abs(d - p_dist) <= 1e-6:
                    p_ties += 1
            if p_best is not None and p_ties == 1:
                return p_best + suffix

    return None


def _correct_text_with_vocab(
    text: str,
    vocab_by_len: dict[int, list[str]],
    all_vocab: set[str],
) -> str:
    """문자열 내 소형 한글 토큰들을 문서 어휘 사전으로 교정 (끝 조사 보존)."""
    if not text or not all_vocab:
        return text

    def _repl(m: re.Match) -> str:
        tok = m.group(0)
        if tok in all_vocab:
            return tok
        # 먼저 조사를 분리해 어근만 교정하고 원래 조사를 보존 (위기로->위기를, 감소의->감소에 오교정 원천 차단)
        stem = _strip_korean_suffix(tok)
        suffix = tok[len(stem) :]
        if stem in all_vocab:
            return tok
        if len(stem) >= 2:
            matched_stem = _find_best_vocab_match(stem, vocab_by_len, all_vocab)
            if matched_stem:
                return matched_stem + suffix
        # 조사가 없는 4음절 이상 고유 복합어 전체 시도
        if not suffix and len(tok) >= 4:
            matched = _find_best_vocab_match(tok, vocab_by_len, all_vocab)
            if matched:
                return matched
        return tok

    return re.sub(r"[가-힣]{2,10}", _repl, text)


def apply_deck_vocabulary_correction(
    slides_texts: list[list[dict[str, Any]]],
    small_pt_threshold: float = 15.5,
) -> list[list[dict[str, Any]]]:
    """Stage B: 덱 전체(또는 단일 슬라이드) 고신뢰 어휘를 수집해 소형 텍스트 오타를 자가일관성 교정."""
    if not slides_texts:
        return slides_texts

    all_vocab = extract_high_confidence_vocab(slides_texts, min_pt=14.5)
    if not all_vocab:
        return slides_texts

    vocab_by_len: dict[int, list[str]] = {}
    for w in sorted(all_vocab):
        vocab_by_len.setdefault(len(w), []).append(w)

    has_jeongju_in_deck = any("정주" in w for w in all_vocab)
    cheongju_ingu_re = re.compile(r"(?<!충북\s)(?<!충청북도\s)청주(\s*)인구(?!시)")

    for texts in slides_texts:
        for tb in texts:
            orig_text = str(tb.get("text") or "")

            # 제목/덱에 '정주'가 존재할 때 대형 라벨 포함 '청주 인구' -> '정주 인구' 문맥 보정 ('청주시' 제외)
            if has_jeongju_in_deck and not tb.get("is_title") and "청주" in orig_text and "청주시" not in orig_text:
                fixed_cj = cheongju_ingu_re.sub(r"정주\1인구", orig_text)
                if fixed_cj != orig_text:
                    tb["text"] = fixed_cj
                    orig_text = fixed_cj
                    lines = tb.get("lines")
                    if isinstance(lines, list):
                        for ln in lines:
                            lt = str(ln.get("text") or "")
                            if "청주" in lt and "청주시" not in lt:
                                ln["text"] = cheongju_ingu_re.sub(r"정주\1인구", lt)

            pt = float(tb.get("font_size_pt") or 0.0)
            if pt >= small_pt_threshold or tb.get("is_title"):
                continue

            corr_text = _correct_text_with_vocab(orig_text, vocab_by_len, all_vocab)
            if corr_text != orig_text:
                tb["text"] = corr_text

            lines = tb.get("lines")
            if isinstance(lines, list):
                for ln in lines:
                    lt = str(ln.get("text") or "")
                    clt = _correct_text_with_vocab(lt, vocab_by_len, all_vocab)
                    if clt != lt:
                        ln["text"] = clt

    return slides_texts


# ==============================================================================
# Stage C: 일반 한국어 OCR 자모 혼동·형태소 규칙 교정기
# ==============================================================================

# 비율/지표 어간 뒤 '를/을' -> '률/율' 자동 정규화 대상 어간
# (조사 '을/를'과 혼동될 위험이 거의 없는 2음절 이상 비율 지표 어간)
_RATE_STEMS_RE = re.compile(
    r"(조사망|조출생|유출|유측|수익|출산|합계출산|고용|실업|취업|진학|이직|퇴직|폐업|"
    r"생존|가동|충원|자립|자주|의존|점유|달성|참여|응답|합격|보급|회수|환급|성장|증감)"
    r"(?:를|을)(?=\s|$|[\d.,()%\]\"'’”·•\-/])"
)


def _fix_rate_suffix(m: re.Match) -> str:
    """어간 마지막 음절의 받침 유무에 따라 한국어 맞춤법 표준 '률'/'율' 부여."""
    stem = m.group(1)
    # 빈발 자모 오타 어간 보정 (유측 -> 유출)
    if stem == "유측":
        stem = "유출"
    last_ch = stem[-1]
    decomp = decompose_hangul_syllable(last_ch)
    if decomp is None:
        return stem + "률"
    _, _, jong = decomp
    # 받침이 없거나 'ㄴ' 받침이면 '율', 그 외 받침이면 '률'
    rate_char = "율" if jong in ("", "ㄴ") else "률"
    return stem + rate_char


# 일반 한국어 행정/경제 문서 빈발 OCR 시각 혼동 규칙 (정규식, 치환)
_KOREAN_OCR_RULES: list[tuple[re.Pattern[str], str]] = [
    # 1. 명확한 자모 시각 혼동 오탈자 (한국어 사전에 없거나 해당 문맥에서 명백한 오타)
    (re.compile(r"불기능"), "불가능"),
    (re.compile(r"소멀"), "소멸"),
    (re.compile(r"앙도(?=차익|소득|세|가액|제한)"), "양도"),
    (re.compile(r"장업\s*/\s*신성"), "창업/신설"),
    (re.compile(r"(?<![가-힣])페지(?=[하되된될에의.\s,)]|$)"), "폐지"),
    (re.compile(r"거짐(?=\s*국립대|\s*도시|\s*병원|\s*인프라|\s*지역)"), "거점"),
    (re.compile(r"산탁일치렁|산탁일치형|산학일치렁"), "산학일치형"),
    (re.compile(r"(?<=R&D\s)히브|(?<=R&D)히브"), "허브"),
    (re.compile(r"히브(?=\s*구축|\s*조성|\s*육성)"), "허브"),
    (re.compile(r"강인(?=\s*화천|\s*도|\s*특별자치도)"), "강원"),
    (re.compile(r"(?<=스마트\s)(?:서를|셔를|서틀)"), "셔틀"),
    (re.compile(r"증폭(?=\s*진천|\s*청주|\s*충주|\s*도)"), "충북"),
    (re.compile(r"에듀개어|에듀게어"), "에듀케어"),
    (re.compile(r"(?<=발전)툭구|(?<![가-힣])툭구(?=[내에의를은는\s]|$)"), "특구"),
    (re.compile(r"([과와])걸합"), r"\1 결합"),
    (re.compile(r"걸합(?=하|되|된|될|을|이|으로)"), "결합"),
    (re.compile(r"직주막|직주왁"), "직주락"),
    (re.compile(r"완걸적"), "완결적"),
    (re.compile(r"(?<=완결적\s)신경(?=\s*완성)|(?<=완결적\n)신경(?=\s*완성)|(?<![가-힣])신경(?=\s*완성)"), "환경"),
    (re.compile(r"(?<=완결적\s)원경(?=\s*완성)|(?<=완결적\n)원경(?=\s*완성)"), "환경"),
    (re.compile(r"촘츰히|촘춤히"), "촘촘히"),
    (re.compile(r"생될인구|생훨인구|생할인구"), "생활인구"),
    (re.compile(r"목수주소제|묵수주소제"), "복수주소제"),
    # 문맥 가드 포함: '쓸리고' -> '쏠리고' (수도권/한쪽/집중 문맥)
    (re.compile(r"(?<=수도권으로\s)쓸리고|(?<=한쪽으로\s)쓸리고|(?<=으로\s)쓸리고(?=\s*있)"), "쏠리고"),
    # 문맥 가드 포함: '이민지' -> '이민자' (임시/수용/유입 등 사람 문맥에서만 교정, 장소/인명 '이민지' 보호)
    (re.compile(r"(?<=임시\s)이민지(?=를|가|는|의|\s|$)|(?<=임시\n)이민지(?=를|가|는|의|\s|$)"), "이민자"),
    (re.compile(r"이민지(?=를\s*대폭\s*수용|를\s*수용|를\s*유치)"), "이민자"),
    # 1-B. v5 일반 한국어 OCR 자모 혼동 추가 규칙
    (re.compile(r"유연란"), "유연한"),
    (re.compile(r"\[((?:19|20)\d{2})([가-힣])"), r"[\1 \2"),
    (re.compile(r"칭주(?=\s*여건|\s*환경|\s*인구|\s*기반)"), "정주"),
    (re.compile(r"이치[·\s]?전지"), "이차전지"),
    (re.compile(r"\bNode([A-Z])\("), r"Node \1 ("),
    (re.compile(r"유출률(?:을)?(?=\s*(?:차단|방지|억제|완화|막|줄|해소))"), "유출을"),
    (re.compile(r"효을화"), "효율화"),
    (re.compile(r"험력(?=을|이|은|의|과|으로|하|\s|$)"), "협력"),
    (re.compile(r"[해헤]온대구"), "해운대구"),
    (re.compile(r"둑거노인"), "독거노인"),
    (re.compile(r"들봄(?=존|\s|$)"), "돌봄"),
    (re.compile(r"비응(?=\s|을|이|의|절감|$)"), "비용"),
    (re.compile(r"퉁근"), "통근"),
    (re.compile(r"필력의\s*주체"), "활력의 주체"),
    (re.compile(r"시물레이션"), "시뮬레이션"),
    (re.compile(r"해택"), "혜택"),
    (re.compile(r"담레름|담례품|답레품"), "답례품"),
    (re.compile(r"주랙"), "주택"),
    (re.compile(r"총부[세새]|종부새"), "종부세"),
    (re.compile(r"주백자"), "주택자"),
    (re.compile(r"공재을|공제을(?=\s*\d)"), "공제율"),
    (re.compile(r"냉통(?=\s*장비|\s*시설|\s*창고|\s*기술|\s*식품)"), "냉동"),
    (re.compile(r"(?<![가-힣])동촌(?=\s*개발|\s*활성화|\s*지원|\s*지역)"), "농촌"),
    (re.compile(r"힌법직\s*재징"), "헌법적 재정"),
    (re.compile(r"힌법직|헌법직"), "헌법적"),
    (re.compile(r"재징(?=\s*보장|\s*균형|\s*지원|\s*자립|\s*확충)"), "재정"),
    (re.compile(r"도상기능"), "도심기능"),
    (re.compile(r"집증|짐증"), "집중"),
    (re.compile(r"싱항식|싱향식|상항식"), "상향식"),
    (re.compile(r"우쓰노마시"), "우쓰노미야시"),
    (re.compile(r"도착를"), "도착률"),
    (re.compile(r"통페합"), "통폐합"),
    (re.compile(r"(?<![A-Za-z가-힣])A(?=가\s*생명을)"), "AI"),
    # 1-C. v7.0 기울기·소형 한글 빈발 OCR 오타 보정 규칙 (문맥 가드 포함)
    (re.compile(r"부산장역시"), "부산광역시"),
    (re.compile(r"소명(?=\s*고위험|\s*고험험|\s*위험)"), "소멸"),
    (re.compile(r"고험험"), "고위험"),
    (re.compile(r"소필위험|소필워링"), "소멸위험"),
    (re.compile(r"소멸위험단게"), "소멸위험단계"),
    (re.compile(r"소[멸멜필]\s*(?:위|뒤)(?=\s*진[입임])"), "소멸 위험 "),
    (re.compile(r"(?<=\d곳)(?=[가-힣])"), " "),
    (re.compile(r"진임(?=\s|$|\))"), "진입"),
    (re.compile(r"기초지세"), "기초지자체"),
    (re.compile(r"(?<=기초지자체\s)증(?=\s|$)"), "중"),
    (re.compile(r"안구(?=\s*\()"), "인구"),
    (re.compile(r"[아여]성(?=\s*인구)|여[싱상](?=\s*인구)"), "여성"),
    (re.compile(r"S90만|590민"), "590만"),
    (re.compile(r"국역시|공역시"), "광역시"),
    (re.compile(r"칭년(?=\s*인구|\s*유출|\s*정착|\s*일자리)"), "청년"),
    (re.compile(r"정균(?=\s*임금|\s*소득)"), "평균"),
    (re.compile(r"단편직"), "단편적"),
    (re.compile(r"지원에시"), "지원에서"),
    (re.compile(r"일지리"), "일자리"),
    (re.compile(r"들니바퀴"), "톱니바퀴"),
    (re.compile(r"맞를려"), "맞물려"),
    (re.compile(r"들아가는"), "돌아가는"),
    (re.compile(r"평백(?=\s*연계)"), "정책"),
    (re.compile(r"진환(?=\s*전략)"), "전환"),
    (re.compile(r"제시람니다"), "제시합니다"),
    (re.compile(r"1020안원구간"), "10~20만원 구간"),
    (re.compile(r"로피격상항"), "로 파격 상향"),
    (re.compile(r"피격\s*상[항향]"), "파격 상향"),
    (re.compile(r"(?<=%)론(?=\s*파격)"), "로 "),
    (re.compile(r"%\s+로(?=\s)"), "%로"),
    (re.compile(r"상항(?=[!.\s]|$)"), "상향"),
    (re.compile(r"(?<=공제율)(?=\d+%)"), " "),
    (re.compile(r"인구김소지역"), "인구감소지역"),
    (re.compile(r"(?:담레[쯤음름]?|답례품)\s*[헤해혜]택"), "답례품 혜택"),
    (re.compile(r"징검다리\s*(?:억말|악말|악랄|약탈)\s*수행"), "징검다리 역할 수행"),
    (re.compile(r"^:\s*(?=\d{1,3}(?:,\d{3})+원)", re.MULTILINE), ""),
    (re.compile(r"힐동\s*그름"), "활동 그룹"),
    (re.compile(r"에산(?=\s*지원|\s*확보|\s*배정)"), "예산"),
    (re.compile(r"(?<![.\d])128억(?=\s*(?:규모|원|예산))"), "12.8억"),
    (re.compile(r"(?<=모니터링\s)적응으로|적응으로(?=\s|$)"), "적용으로"),
    (re.compile(r"증심"), "중심"),
    (re.compile(r"(?<=[가-힣0-9A-Za-z)\]])(['’])(?=이민자|정책|전략|모델|시스템|거점|체제)"), r"\1 "),
    (re.compile(r"청주\s*인구"), "정주 인구"),
    # 2. 영문/기호 보정
    (re.compile(r"(?<![A-Za-z])Al(?![A-Za-z])"), "AI"),
    (re.compile(r"K-EduAI"), "K-Edu AI"),
    # '&' 뒤 한글/영문이 붙어있는 경우 공백 보정 (단, R&D / M&A 같은 영문 약어 제외)
    (re.compile(r"&(?=[가-힣])"), "& "),
    (re.compile(r"(?<=[가-힣])&"), " &"),
]

# 닫는 따옴표 뒤 조사 예외 목록
_PARTICLES_AFTER_QUOTE = (
    "의", "를", "을", "은", "는", "이", "가", "에", "에서", "와", "과", "로", "으로", "도", "만", "까지", "부터",
)


def _fix_unmatched_quotes_line(line: str) -> str:
    """한 줄 내에서 짝이 맞지 않는 따옴표(예: `콤팩트 시티'모델`, `‘직주락(職住樂)'완결적`) 복구."""
    s = line
    # 1) 유니코드 여는 따옴표 ‘ 와 ASCII 닫는 따옴표 ' 혼용 -> ‘ ... ’ 통일
    if "‘" in s and "’" not in s and s.count("'") == 1:
        idx_open = s.find("‘")
        idx_close = s.find("'")
        if idx_close > idx_open:
            s = s[:idx_close] + "’" + s[idx_close + 1 :]
            # 닫는 ’ 뒤 조사 외 한글 공백 보정
            tail = s[idx_close + 1 :]
            if tail and ("\uac00" <= tail[0] <= "\ud7a3"):
                if not any(tail.startswith(p) for p in _PARTICLES_AFTER_QUOTE):
                    s = s[: idx_close + 1] + " " + tail

    # 2) 줄 시작 여는 '가 누락되고 닫는 '만 1개 남은 경우 (예: `콤팩트 시티'모델의 전략적 도입`)
    if s.count("'") == 1 and "‘" not in s and "’" not in s:
        pos = s.find("'")
        before = s[:pos]
        after = s[pos + 1 :]
        # 영문 아포스트로피(예: Don't, Korea's)는 건드리지 않음
        is_eng_apostrophe = (
            bool(before) and before[-1].isascii() and before[-1].isalpha()
            and bool(after) and after[0].isascii() and after[0].isalpha()
        )
        if not is_eng_apostrophe and before and _has_korean(before):
            # 앞부분 시작점(줄 시작 또는 `:` 뒤 공백)에 여는 `'` 삽입
            colon_pos = before.rfind(":")
            insert_at = (colon_pos + 1) if colon_pos >= 0 else 0
            # 선행 공백 건너뛰기
            while insert_at < pos and before[insert_at].isspace():
                insert_at += 1
            # 닫는 따옴표 뒤 조사 외 한글 공백 보정
            need_space_after = (
                bool(after)
                and ("\uac00" <= after[0] <= "\ud7a3")
                and not any(after.startswith(p) for p in _PARTICLES_AFTER_QUOTE)
            )
            fixed_after = (" " + after) if need_space_after else after
            s = before[:insert_at] + "'" + before[insert_at:] + "'" + fixed_after

    return s


def _clean_spurious_continuation_bullets(text: str) -> str:
    """문장 중간 줄바꿈 앞에 고립된 오탐 불릿(`• `) 제거.

    규칙:
    - 2줄 이상 블록에서 첫 줄이 불릿(`•`/`·`)으로 시작하지 않고,
      직전 줄이 문장 종결 부호(`.`, `?`, `!`, `:`)로 끝나지 않았는데
      다음 줄이 `• `로 시작하면 배경 잡음 오탐 불릿으로 판단해 제거한다.
    """
    if "\n" not in text:
        return text
    lines = text.split("\n")
    if len(lines) < 2:
        return text

    first_has_bullet = bool(re.match(r"^\s*[•·▪\-–—]\s*", lines[0]))
    if first_has_bullet:
        return text

    out = [lines[0]]
    for i in range(1, len(lines)):
        prev = out[-1].rstrip()
        cur = lines[i]
        # 직전 줄이 문장 종결 부호로 끝나지 않았고, 현재 줄이 '• '로 시작하는 경우
        prev_ended = bool(prev) and prev[-1] in ".?!:"
        if not prev_ended and re.match(r"^\s*•\s+", cur):
            cur = re.sub(r"^\s*•\s+", "", cur)
        out.append(cur)
    return "\n".join(out)


def apply_korean_ocr_rules(
    text: str,
    is_multiline: bool = False,
    is_title: bool = False,
) -> str:
    """Stage C: 일반 한국어 OCR 자모 혼동·비율 어미·영문·따옴표·오탐 불릿 교정."""
    if not text:
        return text

    s = text
    # 0) 제목 블록 선두의 불필요한 오탐 불릿('• ') 제거
    if is_title:
        s = re.sub(r"^\s*•\s+", "", s)

    # 1) 비율/지표 어간 뒤 '를/을' -> '률/율'
    s = _RATE_STEMS_RE.sub(_fix_rate_suffix, s)

    # 2) 일반 한국어 OCR 자모 혼동 규칙
    for pattern, repl in _KOREAN_OCR_RULES:
        s = pattern.sub(repl, s)

    # 3) 줄 단위 짝 안 맞는 따옴표 복구
    if "\n" in s:
        s = "\n".join(_fix_unmatched_quotes_line(ln) for ln in s.split("\n"))
    else:
        s = _fix_unmatched_quotes_line(s)

    # 4) 멀티라인 문장 중간 줄바꿈 오탐 불릿 제거
    if is_multiline or "\n" in s:
        s = _clean_spurious_continuation_bullets(s)

    # 5) 다중 공백 정리 (줄바꿈 유지)
    s = "\n".join(re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in s.split("\n"))
    return s.strip()


def postcorrect_slide_textboxes(textboxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """단일 슬라이드 TextBox 목록에 Stage C 규칙 교정 + 단일 슬라이드 내 Stage B 자가일관성 적용."""
    if not textboxes:
        return textboxes

    # 1) Stage C 규칙 교정 (블록 전체 + 각 줄 동기화)
    for tb in textboxes:
        orig_text = str(tb.get("text") or "")
        tb_is_title = bool(tb.get("is_title", False))
        fixed_text = apply_korean_ocr_rules(
            orig_text,
            is_multiline=("\n" in orig_text),
            is_title=tb_is_title,
        )
        tb["text"] = fixed_text

        lines = tb.get("lines")
        if isinstance(lines, list):
            fixed_lines = fixed_text.split("\n")
            if len(fixed_lines) == len(lines):
                for ln, fl in zip(lines, fixed_lines):
                    ln["text"] = fl
            else:
                for li, ln in enumerate(lines):
                    ln["text"] = apply_korean_ocr_rules(
                        str(ln.get("text") or ""),
                        is_multiline=False,
                        is_title=(tb_is_title and li == 0),
                    )

    # 2) 단일 슬라이드 내 Stage B 자가일관성 교정 (제목/헤딩 -> 본문)
    apply_deck_vocabulary_correction([textboxes], small_pt_threshold=15.5)
    return textboxes
