"""눈누(noonnu.cc) 무료 한글 서체 크롤링, 다운로드, TTF/OTF 변환 및 Windows 자동 설치 모듈."""

from __future__ import annotations

import ctypes
import logging
import os
import re
import shutil
try:
    import winreg
except ImportError:
    winreg = None  # Linux/Colab 환경 호환
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from fontTools.ttLib import TTFont

from src.utils import FONTS_DIR, read_json, write_json

logger = logging.getLogger(__name__)

CATALOG_CACHE_PATH = FONTS_DIR / "catalog.json"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

# 네트워크 장애 또는 크롤링 지연 시에도 즉시 사용 가능한 대표 눈누 상업용 무료 한글 서체 프리셋
PRESET_NOONNU_FONTS: list[dict[str, Any]] = [
    {
        "font_id": "pretendard",
        "noonnu_id": "694",
        "display_name": "프리텐다드 (Pretendard)",
        "category": "고딕",
        "font_url": "https://cdn.jsdelivr.net/gh/projectnoonnu/pretendard@1.0/Pretendard-Regular.woff2",
        "bold_url": "https://cdn.jsdelivr.net/gh/projectnoonnu/pretendard@1.0/Pretendard-Bold.woff2",
    },
    {
        "font_id": "paperlogy",
        "noonnu_id": "1456",
        "display_name": "페이퍼로지 (Paperlogy)",
        "category": "고딕",
        "font_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/2408-3@1.0/Paperlogy-4Regular.woff2",
        "bold_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/2408-3@1.0/Paperlogy-7Bold.woff2",
    },
    {
        "font_id": "gmarketsans",
        "noonnu_id": "366",
        "display_name": "지마켓 산스 (Gmarket Sans)",
        "category": "고딕",
        "font_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/noonfonts_2001@1.1/GmarketSansBold.woff",
        "bold_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/noonfonts_2001@1.1/GmarketSansBold.woff",
    },
    {
        "font_id": "scoredream",
        "noonnu_id": "223",
        "display_name": "에스코어드림 (S-Core Dream)",
        "category": "고딕",
        "font_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/noonfonts_six@1.2/S-CoreDream-4Regular.woff",
        "bold_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/noonfonts_six@1.2/S-CoreDream-6Bold.woff",
    },
    {
        "font_id": "suite",
        "noonnu_id": "1141",
        "display_name": "스위트 (SUITE)",
        "category": "고딕",
        "font_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/noonfonts_2304-2@1.0/SUITE-Regular.woff2",
        "bold_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/noonfonts_2304-2@1.0/SUITE-Bold.woff2",
    },
    {
        "font_id": "nanumsquareneo",
        "noonnu_id": "1033",
        "display_name": "나눔스퀘어 네오 (NanumSquareNeo)",
        "category": "고딕",
        "font_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/noonfonts_11-01@1.0/NanumSquareNeo-bRg.woff2",
        "bold_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/noonfonts_11-01@1.0/NanumSquareNeo-dHv.woff2",
    },
    {
        "font_id": "freesentation",
        "noonnu_id": "1379",
        "display_name": "프리젠테이션 (Freesentation)",
        "category": "고딕",
        "font_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/2404@1.0/Freesentation-5Medium.woff2",
        "bold_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/2404@1.0/Freesentation-7Bold.woff2",
    },
    {
        "font_id": "maruburi",
        "noonnu_id": "492",
        "display_name": "마루부리 (MaruBuri)",
        "category": "명조",
        "font_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/noonfonts_20-10-21@1.0/MaruBuri-Regular.woff",
        "bold_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/noonfonts_20-10-21@1.0/MaruBuri-Bold.woff",
    },
    {
        "font_id": "leeseoyun",
        "noonnu_id": "835",
        "display_name": "이서윤체 (LeeSeoyun)",
        "category": "손글씨",
        "font_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/noonfonts_2202-2@1.0/LeeSeoyun.woff",
        "bold_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/noonfonts_2202-2@1.0/LeeSeoyun.woff",
    },
    {
        "font_id": "ibmplexsanskr",
        "noonnu_id": "717",
        "display_name": "IBM Plex Sans KR",
        "category": "고딕",
        "font_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/noonfonts_20-07@1.0/IBMPlexSansKR-Regular.woff",
        "bold_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/noonfonts_20-07@1.0/IBMPlexSansKR-Bold.woff",
    },
    {
        "font_id": "wanted_sans",
        "noonnu_id": "1268",
        "display_name": "원티드 산스 (Wanted Sans)",
        "category": "고딕",
        "font_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/2405-2@1.0/WantedSans-Regular.woff2",
        "bold_url": "https://fastly.jsdelivr.net/gh/projectnoonnu/2405-2@1.0/WantedSans-Bold.woff2",
    },
]


def _get_windows_user_fonts_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        local_app_data = str(Path.home() / "AppData" / "Local")
    p = Path(local_app_data) / "Microsoft" / "Windows" / "Fonts"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _extract_font_names_from_file(font_path: Path) -> tuple[str, str]:
    """fontTools name 테이블에서 Windows/PowerPoint가 실제 인식하는 (family_name, full_name)을 추출."""
    tt = TTFont(str(font_path))
    name_table = tt["name"]

    def _pick(name_id: int) -> str:
        # 1순위: Windows(3), Unicode BMP(1), English US(0x0409)
        for rec in name_table.names:
            if rec.nameID == name_id and rec.platformID == 3 and rec.platEncID == 1 and rec.langID == 0x0409:
                val = rec.toUnicode().strip()
                if val:
                    return val
        # 2순위: Windows(3), Unicode BMP(1), 임의 언어(한국어 0x0412 포함)
        for rec in name_table.names:
            if rec.nameID == name_id and rec.platformID == 3 and rec.platEncID == 1:
                val = rec.toUnicode().strip()
                if val:
                    return val
        # 3순위: 임의 플랫폼
        for rec in name_table.names:
            if rec.nameID == name_id:
                try:
                    val = rec.toUnicode().strip()
                    if val:
                        return val
                except Exception:
                    continue
        return ""

    # PowerPoint(Windows GDI/DirectWrite)는 NameID=1(Font Family)을 가장 안정적으로 매칭함
    family_name = _pick(1) or _pick(16) or font_path.stem
    full_name = _pick(4) or family_name
    tt.close()
    return family_name, full_name


def _get_installed_registry_fonts() -> dict[str, str]:
    """현재 Windows 사용자(HKCU) 및 시스템(HKLM) 레지스트리에 등록된 폰트 매핑 조회."""
    if winreg is None:
        return {}
    installed: dict[str, str] = {}
    reg_paths = [
        (winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows NT\CurrentVersion\Fonts"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts"),
    ]
    for root, subkey in reg_paths:
        try:
            with winreg.OpenKey(root, subkey) as key:
                idx = 0
                while True:
                    try:
                        name, value, _ = winreg.EnumValue(key, idx)
                        installed[name.lower()] = str(value)
                        idx += 1
                    except OSError:
                        break
        except OSError:
            continue
    return installed


def _install_font_to_windows(font_path: Path, full_name: str) -> Path:
    """TTF/OTF 폰트를 OS 사용자 폰트 폴더에 복사하고 (Windows에서는 레지스트리 및 GDI 세션에 즉시 등록)."""
    if winreg is None:
        linux_fonts_dir = Path.home() / ".local" / "share" / "fonts"
        linux_fonts_dir.mkdir(parents=True, exist_ok=True)
        dest_path = linux_fonts_dir / font_path.name
        if not dest_path.exists() or dest_path.stat().st_size != font_path.stat().st_size:
            shutil.copy2(str(font_path), str(dest_path))
        return dest_path
    win_fonts_dir = _get_windows_user_fonts_dir()
    dest_path = win_fonts_dir / font_path.name

    # 멱등성 보장: 이미 동일 크기 파일이 있으면 재복사 생략
    if not dest_path.exists() or dest_path.stat().st_size != font_path.stat().st_size:
        shutil.copy2(str(font_path), str(dest_path))

    ext = dest_path.suffix.lower()
    font_type = "OpenType" if ext == ".otf" else "TrueType"
    reg_value_name = f"{full_name} ({font_type})"

    # HKCU 사용자 폰트 레지스트리 등록 (관리자 권한 불필요)
    reg_subkey = r"Software\Microsoft\Windows NT\CurrentVersion\Fonts"
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, reg_subkey) as key:
        winreg.SetValueEx(key, reg_value_name, 0, winreg.REG_SZ, str(dest_path))

    # 현재 Windows GDI 세션에 즉시 폰트 등록 및 WM_FONTCHANGE 브로드캐스트
    try:
        gdi32 = ctypes.windll.gdi32
        user32 = ctypes.windll.user32
        gdi32.AddFontResourceW.argtypes = [ctypes.c_wchar_p]
        gdi32.AddFontResourceW.restype = ctypes.c_int
        gdi32.AddFontResourceW(str(dest_path))

        HWND_BROADCAST = 0xFFFF
        WM_FONTCHANGE = 0x001D
        SMTO_ABORTIFHUNG = 0x0002
        result = ctypes.c_ulong(0)
        user32.SendMessageTimeoutW(
            HWND_BROADCAST,
            WM_FONTCHANGE,
            0,
            0,
            SMTO_ABORTIFHUNG,
            1000,
            ctypes.byref(result),
        )
    except Exception as e:
        logger.warning("Windows 세션 폰트 브로드캐스트 중 경고: %s", e)

    return dest_path


def _parse_noonnu_font_page(noonnu_id: str) -> dict[str, str] | None:
    """noonnu.cc/font_page/{id}에서 폰트 표시명과 @font-face 실제 폰트 파일 URL을 추출."""
    url = f"https://noonnu.cc/font_page/{noonnu_id}"
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=10)
        if resp.status_code != 200:
            return None
        html = resp.text
    except Exception as e:
        logger.warning("noonnu.cc 페이지 요청 실패 (%s): %s", url, e)
        return None

    soup = BeautifulSoup(html, "html.parser")
    title_el = soup.find("h1") or soup.find("title")
    display_name = title_el.get_text(strip=True) if title_el else f"Noonnu_{noonnu_id}"
    display_name = re.sub(r"\s*[-|]\s*눈누.*$", "", display_name).strip()

    # @font-face 블록에서 woff2/woff/ttf/otf URL 추출 (Regular/400 우선)
    blocks = re.findall(r"@font-face\s*\{[^}]+\}", html, flags=re.IGNORECASE)
    best_url = ""
    fallback_url = ""
    for blk in blocks:
        url_match = re.search(r"url\(['\"]?(https?://[^'\")\s]+\.(?:woff2|woff|ttf|otf))['\"]?\)", blk, flags=re.I)
        if not url_match:
            continue
        candidate = url_match.group(1)
        if not fallback_url:
            fallback_url = candidate
        if re.search(r"font-weight\s*:\s*(?:400|normal)", blk, flags=re.I) or "regular" in candidate.lower():
            best_url = candidate
            break

    font_url = best_url or fallback_url
    if not font_url:
        return None
    return {
        "font_id": f"noonnu_{noonnu_id}",
        "noonnu_id": str(noonnu_id),
        "display_name": display_name,
        "category": "눈누",
        "font_url": font_url,
    }


def _crawl_noonnu_catalog(max_items: int = 20) -> list[dict[str, Any]]:
    """noonnu.cc 추천 폰트 목록에서 실제 서체명(img alt)과 @font-face 직링크를 수집."""
    crawled: list[dict[str, Any]] = []
    try:
        resp = requests.get(
            "https://noonnu.cc/font_page/pick",
            headers={"User-Agent": USER_AGENT},
            timeout=10,
        )
        if resp.status_code != 200:
            return crawled
        soup = BeautifulSoup(resp.text, "html.parser")
        seen_ids: set[str] = set()
        for a in soup.find_all("a", href=re.compile(r"^/font_page/\d+$")):
            href = a.get("href", "")
            m = re.search(r"/font_page/(\d+)", href)
            if not m:
                continue
            nid = m.group(1)
            if nid in seen_ids:
                continue
            seen_ids.add(nid)

            # 제작사명(텍스트 노드)이 아닌 썸네일 img의 alt 속성에서 실제 서체명 추출
            img_el = a.find("img", alt=True)
            display_name = img_el["alt"].strip() if (img_el and img_el.get("alt")) else ""
            if not display_name:
                # alt가 없으면 부모 카드의 @font-face font-family 또는 페이지 폴백
                parent_style = a.parent.find("style") if a.parent else None
                if parent_style and parent_style.string:
                    fm = re.search(r"font-family\s*:\s*['\"]([^'\"]+)['\"]", parent_style.string)
                    if fm:
                        display_name = fm.group(1).strip()
            if not display_name:
                display_name = f"눈누 서체 #{nid}"

            # 카드 내 <style>에 포함된 @font-face 직링크 우선 추출
            font_url = f"https://noonnu.cc/font_page/{nid}"
            parent_style = a.parent.find("style") if a.parent else None
            if parent_style and parent_style.string:
                um = re.search(
                    r"url\(['\"]?(https?://[^'\")\s]+\.(?:woff2|woff|ttf|otf))['\"]?\)",
                    parent_style.string,
                    flags=re.IGNORECASE,
                )
                if um:
                    font_url = um.group(1)

            crawled.append(
                {
                    "font_id": f"noonnu_{nid}",
                    "noonnu_id": nid,
                    "display_name": display_name,
                    "category": "눈누 추천",
                    "font_url": font_url,
                }
            )
            if len(crawled) >= max_items:
                break
    except Exception as e:
        logger.warning("noonnu.cc 카탈로그 크롤링 실패 (프리셋 폴백 사용): %s", e)
    return crawled


def _load_or_build_catalog(refresh: bool = False) -> list[dict[str, Any]]:
    """프리셋 + noonnu.cc 크롤링 카탈로그를 로드/캐시 (신규 프리셋 자동 병합)."""
    if CATALOG_CACHE_PATH.exists() and not refresh:
        try:
            data = read_json(CATALOG_CACHE_PATH)
            if isinstance(data, list) and len(data) > 0:
                existing_ids = {str(item.get("font_id", "")).lower() for item in data}
                missing_presets = [
                    dict(p) for p in PRESET_NOONNU_FONTS if p["font_id"].lower() not in existing_ids
                ]
                if missing_presets:
                    data = missing_presets + data
                    try:
                        write_json(CATALOG_CACHE_PATH, data)
                    except Exception:
                        pass
                return data
        except Exception:
            pass

    catalog: list[dict[str, Any]] = [dict(item) for item in PRESET_NOONNU_FONTS]
    existing_nids = {str(item.get("noonnu_id", "")) for item in catalog}
    for item in _crawl_noonnu_catalog(max_items=20):
        if str(item.get("noonnu_id", "")) not in existing_nids:
            catalog.append(item)
            existing_nids.add(str(item["noonnu_id"]))

    try:
        write_json(CATALOG_CACHE_PATH, catalog)
    except Exception as e:
        logger.warning("폰트 카탈로그 캐시 저장 실패: %s", e)
    return catalog


def _find_cached_font_file(font_id: str) -> Path | None:
    safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", font_id.lower())
    for ext in (".ttf", ".otf"):
        p = FONTS_DIR / f"{safe_id}{ext}"
        if p.exists() and p.stat().st_size > 1024:
            return p
    return None


def _ensure_windows_name_records(tt: TTFont, fallback_family: str) -> None:
    """TTF/OTF의 name 테이블에 Windows용 nameID=1(Family), 2(Subfamily), 4(Full), 16이 누락된 경우 자동 보강.

    WOFF/WOFF2 웹폰트(예: GmarketSans)는 종종 nameID=1/4가 빠져 있어 Windows/PowerPoint에서
    맑은 고딕으로 폴백되는 문제가 있으므로, 저장 직전에 반드시 name 테이블을 보강한다.
    """
    name_table = tt["name"]

    def _get_existing(name_id: int) -> str:
        for rec in name_table.names:
            if rec.nameID == name_id and rec.platformID == 3 and rec.platEncID == 1:
                try:
                    val = rec.toUnicode().strip()
                    if val:
                        return val
                except Exception:
                    continue
        for rec in name_table.names:
            if rec.nameID == name_id:
                try:
                    val = rec.toUnicode().strip()
                    if val:
                        return val
                except Exception:
                    continue
        return ""

    has_win_id1 = any(
        r.nameID == 1 and r.platformID == 3 and r.platEncID == 1 for r in name_table.names
    )
    has_win_id4 = any(
        r.nameID == 4 and r.platformID == 3 and r.platEncID == 1 for r in name_table.names
    )
    if has_win_id1 and has_win_id4:
        return

    ps_name = _get_existing(6)
    base_fam = _get_existing(16) or _get_existing(1) or ps_name or fallback_family
    # PostScript 이름에서 -Bold/-Medium/-Regular 등 접미사 분리
    subfamily = _get_existing(2) or "Regular"
    if "-" in base_fam:
        parts = base_fam.split("-", 1)
        base_fam = parts[0].strip() or base_fam
        if parts[1].strip():
            subfamily = parts[1].strip()
    elif base_fam.lower().endswith("bold") and len(base_fam) > 4:
        base_fam = base_fam[:-4].strip()
        subfamily = "Bold"
    elif base_fam.lower().endswith("medium") and len(base_fam) > 6:
        base_fam = base_fam[:-6].strip()
        subfamily = "Medium"

    # 정규 영문 Family Name 정리
    base_fam = re.sub(r"[^A-Za-z0-9가-힣 _\-]", "", base_fam).strip() or fallback_family
    full_name = f"{base_fam} {subfamily}".strip() if subfamily.lower() != "regular" else base_fam

    if not has_win_id1:
        name_table.setName(base_fam, 1, 3, 1, 0x0409)
    if not any(r.nameID == 2 and r.platformID == 3 and r.platEncID == 1 for r in name_table.names):
        name_table.setName(subfamily, 2, 3, 1, 0x0409)
    if not has_win_id4:
        name_table.setName(full_name, 4, 3, 1, 0x0409)
    if not any(r.nameID == 16 and r.platformID == 3 and r.platEncID == 1 for r in name_table.names):
        name_table.setName(base_fam, 16, 3, 1, 0x0409)


def _download_and_convert_font(font_url: str, font_id: str) -> Path:
    """woff2/woff/otf/ttf 파일을 다운로드하고 fontTools로 name 테이블 보강 + TTF/OTF 변환 저장."""
    safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", font_id.lower())
    resp = requests.get(font_url, headers={"User-Agent": USER_AGENT}, timeout=30)
    resp.raise_for_status()
    raw_bytes = resp.content
    if len(raw_bytes) < 1024:
        raise ValueError(f"다운로드된 폰트 파일 크기가 비정상적으로 작습니다: {font_url}")

    parsed_ext = Path(urlparse(font_url).path).suffix.lower()
    raw_path = FONTS_DIR / f"{safe_id}_raw{parsed_ext or '.bin'}"
    raw_path.write_bytes(raw_bytes)

    try:
        tt = TTFont(str(raw_path))
        tt.flavor = None
        _ensure_windows_name_records(tt, fallback_family=safe_id)
        out_ext = ".otf" if tt.sfntVersion == "OTTO" else ".ttf"
        out_path = FONTS_DIR / f"{safe_id}{out_ext}"
        tt.save(str(out_path))
        tt.close()
    finally:
        if raw_path.exists():
            try:
                raw_path.unlink()
            except OSError:
                pass

    return out_path


def get_system_malgun_font(bold: bool = False) -> dict[str, Any]:
    """Windows 기본 내장 맑은 고딕(Malgun Gothic) 폰트 메타데이터 및 실제 TTF 경로 반환."""
    win_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    bd_path = win_dir / "malgunbd.ttf"
    rg_path = win_dir / "malgun.ttf"
    if bold and bd_path.exists():
        ttf_path = bd_path
    elif rg_path.exists():
        ttf_path = rg_path
    elif bd_path.exists():
        ttf_path = bd_path
    else:
        # Linux / Google Colab 환경 폴백: 나눔고딕 또는 로컬 fonts/ TTF로 메트릭 측정 (PPTX 서체명은 Malgun Gothic 유지)
        linux_candidates = [
            Path("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf" if bold else "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
            Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
        found_fallback = next((p for p in linux_candidates if p.exists()), None)
        if found_fallback is None and FONTS_DIR.exists():
            local_ttfs = sorted(FONTS_DIR.glob("*.ttf"))
            found_fallback = local_ttfs[0] if local_ttfs else None
        if found_fallback is None:
            raise FileNotFoundError(f"맑은 고딕 또는 대체 TTF 폰트를 찾을 수 없습니다: {win_dir}")
        ttf_path = found_fallback

    return {
        "font_id": "malgun_gothic_bold" if bold else "malgun_gothic",
        "display_name": "맑은 고딕 Bold" if bold else "맑은 고딕",
        "family_name": "Malgun Gothic",
        "full_name": "Malgun Gothic Bold" if bold else "Malgun Gothic",
        "ttf_path": str(ttf_path),
        "windows_font_path": str(ttf_path),
        "installed": True,
        "font_source": "system",
    }


def list_noonnu_fonts(query: str = "", limit: int = 30) -> list[dict[str, Any]]:
    """눈누 무료 한글 서체 카탈로그를 조회하고 설치 여부/Family Name을 함께 반환."""
    catalog = _load_or_build_catalog(refresh=False)
    reg_fonts = _get_installed_registry_fonts()
    q = (query or "").strip().lower()

    results: list[dict[str, Any]] = []
    for item in catalog:
        font_id = str(item.get("font_id", ""))
        display_name = str(item.get("display_name", font_id))
        category = str(item.get("category", "고딕"))
        font_url = str(item.get("font_url", ""))

        if q and not (
            q in font_id.lower() or q in display_name.lower() or q in category.lower()
        ):
            continue

        cached = _find_cached_font_file(font_id)
        family_name = str(item.get("family_name", ""))
        installed = False
        if cached is not None:
            try:
                fam, full = _extract_font_names_from_file(cached)
                family_name = fam
                win_dest = _get_windows_user_fonts_dir() / cached.name
                installed = win_dest.exists() or any(
                    full.lower() in k or fam.lower() in k for k in reg_fonts
                )
            except Exception:
                pass

        results.append(
            {
                "font_id": font_id,
                "display_name": display_name,
                "category": category,
                "font_url": font_url,
                "installed": installed,
                "family_name": family_name,
            }
        )
        if len(results) >= limit:
            break

    return results


def ensure_font_installed(
    font_id_or_name: str = "pretendard",
    allow_fallback: bool = True,
) -> dict[str, Any]:
    """지정된 눈누 폰트를 다운로드·TTF변환·Windows 사용자 폰트 설치 및 즉시 등록 후 메타데이터 반환.

    Args:
        font_id_or_name: 폰트 ID, 눈누 페이지 숫자 ID, 또는 표시명.
        allow_fallback: False일 때 요청 폰트를 찾지 못하면 기본 프리셋으로 대체하지 않고 ValueError 발생.
    """
    key = (font_id_or_name or "").strip()
    if not key:
        if not allow_fallback:
            raise ValueError("폰트 ID 또는 이름이 비어 있습니다.")
        key = "pretendard"

    key_lower = key.lower()
    catalog = _load_or_build_catalog(refresh=False)

    matched: dict[str, Any] | None = None
    for item in catalog:
        if (
            key_lower == str(item.get("font_id", "")).lower()
            or key_lower == str(item.get("noonnu_id", "")).lower()
            or key_lower in str(item.get("display_name", "")).lower()
        ):
            matched = dict(item)
            break

    # 숫자 ID로 직접 요청한 경우 noonnu.cc 페이지 실시간 파싱
    if matched is None and key.isdigit():
        parsed = _parse_noonnu_font_page(key)
        if parsed:
            matched = parsed

    # 매칭 실패 처리
    if matched is None:
        if not allow_fallback:
            raise ValueError(f"요청한 눈누 폰트를 찾을 수 없습니다: '{key}'")
        logger.warning("요청한 폰트 '%s'를 찾지 못해 기본 프리셋(pretendard)으로 대체합니다.", key)
        matched = dict(PRESET_NOONNU_FONTS[0])

    font_id = str(matched["font_id"])
    display_name = str(matched.get("display_name", font_id))
    font_url = str(matched.get("font_url", ""))

    # font_url이 noonnu 페이지 URL이면 실제 @font-face 폰트 파일 URL을 추출
    if "noonnu.cc/font_page/" in font_url:
        nid = str(matched.get("noonnu_id", "")).strip()
        if not nid:
            m = re.search(r"/font_page/(\d+)", font_url)
            nid = m.group(1) if m else ""
        parsed = _parse_noonnu_font_page(nid) if nid else None
        if parsed and parsed.get("font_url"):
            font_url = parsed["font_url"]
            display_name = parsed.get("display_name", display_name)
        else:
            # 파싱 실패 시 기본 프리셋 폴백
            matched = dict(PRESET_NOONNU_FONTS[0])
            font_id = matched["font_id"]
            display_name = matched["display_name"]
            font_url = matched["font_url"]

    cached_path = _find_cached_font_file(font_id)
    if cached_path is None:
        try:
            cached_path = _download_and_convert_font(font_url, font_id)
        except Exception as e:
            logger.error("폰트 다운로드/변환 실패 (%s): %s", font_url, e)
            # 프리셋 중 다른 URL로 폴백 시도
            if font_id != "pretendard":
                return ensure_font_installed("pretendard")
            raise

    family_name, full_name = _extract_font_names_from_file(cached_path)
    installed_path = _install_font_to_windows(cached_path, full_name)

    return {
        "font_id": font_id,
        "display_name": display_name,
        "family_name": family_name,
        "full_name": full_name,
        "ttf_path": str(cached_path),
        "windows_font_path": str(installed_path),
        "installed": True,
    }
