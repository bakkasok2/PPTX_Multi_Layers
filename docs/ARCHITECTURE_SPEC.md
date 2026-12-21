# PPTX Magic Layer 최종 아키텍처 및 인터페이스 명세서 (확정본)

본 문서는 지휘자(Orchestrator), 개발자 3명, 검수자 2명의 킥오프 회의 합의 결과이며, 모든 개발 및 검수의 단일 진실 공급원(SSOT)이다.

## 1. 프로젝트 디렉토리 구조 (`d:\▶행정자동화프로그램\PPTX_MagicLayer`)
```
PPTX_MagicLayer/
├── docs/
│   ├── KICKOFF_BRIEF.md
│   └── ARCHITECTURE_SPEC.md
├── models/                     # OCR 한글 ONNX / FastSAM / LaMa 모델 캐시
├── fonts/                      # 눈누 다운로드 & 변환된 TTF/OTF 캐시 + catalog.json
├── workspace/jobs/{job_id}/    # 작업별 격리 폴더
│   ├── input.pptx
│   ├── output.pptx
│   ├── slides/slide_001.png
│   └── layers/slide_001/
│       ├── background.png      # 클린 배경 PNG (원본 해상도)
│       ├── text_mask.png       # 텍스트 스트로크 정밀 마스크
│       ├── objects/obj_001.png # Tight-cropped RGBA 투명 PNG
│       └── layer_data.json     # 통합 슬라이드 레이어 메타데이터
├── src/
│   ├── __init__.py
│   ├── utils.py                # 한글 경로 안전 이미지 I/O(cv2/PIL), 공통 유틸
│   ├── font_manager.py         # [개발자 3] 눈누(noonnu.cc) 크롤링, 다운로드, TTF변환, Windows 설치
│   ├── text_ocr.py             # [개발자 3] 한글 OCR(RapidOCR 한국어 모델 + 2-Pass), 속성 추출, text_mask 생성
│   ├── font_calibrator.py      # [개발자 3] 실제 TTF 기반 PIL 이진 탐색 정밀 폰트 크기 보정
│   ├── magic_layer.py          # [개발자 2] 2-트랙 개체 분리(텍스트컨테이너 + FastSAM), 알파 매팅/색번짐 제거, LaMa 인페인팅
│   ├── pptx_to_images.py       # [개발자 1] PPTX -> 고해상도 슬라이드 PNG (Track A 통이미지 직접 추출 / Track B COM 렌더링)
│   ├── pptx_builder.py         # [개발자 1] Magic Layer -> 레퍼런스 동일 규격 PPTX 재조립
│   └── pipeline.py             # [개발자 1] 전체 오케스트레이션 파이프라인 (CLI + slide_range 지원)
├── app.py                      # [개발자 1] FastAPI 서버 (비동기 Job, 폰트 설치, 레이어 미리보기, PPTX 다운로드)
├── static/
│   └── index.html              # [개발자 1] 모던 웹 UI (업로드, 레이어 토글, 눈누 폰트 선택/설치, 다운로드)
├── tests/                      # [검수자 1, 2] 자동화 테스트 및 시각 대조 스크립트
├── run_server.bat              # 원클릭 실행 스크립트
└── requirements.txt
```

## 2. 공통 코딩 규칙 (필수)
1. **한글/특수문자 경로 안전성**: Windows 환경에서 `▶` 및 한글 경로 깨짐 방지를 위해 `cv2.imread`/`cv2.imwrite` 직접 호출 절대 금지! 반드시 `src/utils.py`의 `imread_unicode(path)` / `imwrite_unicode(path, img)` 또는 `PIL.Image` 사용.
2. **좌표 규격 통일**: 모든 픽셀 `bbox`는 `[x, y, w, h]` 정수(좌상단 x, y, 너비 w, 높이 h).
3. **슬라이드 인덱스**: 1-based (`1, 2, ...`), 파일명 `slide_{idx:03d}`.

## 3. 모듈 간 확정 인터페이스

### [개발자 3] `src/font_manager.py`
- `list_noonnu_fonts(query: str = "", limit: int = 30) -> list[dict]`
  - 각 항목: `{"font_id": str, "display_name": str, "category": str, "font_url": str, "installed": bool, "family_name": str}`
- `ensure_font_installed(font_id_or_name: str) -> dict`
  - `noonnu.cc`에서 다운로드(필요 시 woff2/woff -> ttf 변환), `%LOCALAPPDATA%\Microsoft\Windows\Fonts` 복사 + `HKCU` 레지스트리 등록 + `AddFontResourceW` & `WM_FONTCHANGE` 브로드캐스트.
  - 반환: `{"font_id": str, "display_name": str, "family_name": str, "ttf_path": str, "installed": bool}`
  - **중요**: `family_name`은 반드시 `fontTools` `name` 테이블에서 파싱한 Windows/PowerPoint 실제 인식 Family Name이어야 함.

### [개발자 3] `src/text_ocr.py` & `src/font_calibrator.py`
- `extract_text_layers(image_path: str, slide_width_in: float, slide_height_in: float, font_ttf_path: str, font_family_name: str, output_mask_path: str | None = None) -> dict`
  - 반환:
    ```json
    {
      "image_width": 1376,
      "image_height": 768,
      "text_mask_path": ".../text_mask.png",
      "texts": [
        {
          "id": "txt_001",
          "text": "보조금 연명을 넘어,\n스스로 숨 쉬는",
          "bbox": [98, 86, 330, 110],
          "ink_bbox": [100, 88, 326, 106],
          "font_name": "Pretendard",
          "font_size_pt": 20.5,
          "bold": true,
          "color_hex": "#FFFFFF",
          "align": "left",
          "line_spacing": 1.2,
          "lines": [
            {"text": "보조금 연명을 넘어,", "bbox": [98, 86, 260, 32], "font_size_pt": 20.5}
          ],
          "z_index": 100
        }
      ]
    }
    ```
  - **핵심 보정 규칙**: 실제 글자 잉크 높이/너비 + 실제 적용할 `font_ttf_path`의 PIL 렌더링 이진 탐색 + 안전 계수(`0.96~0.98`)를 적용해 **원본 글자 크기보다 절대 커지지 않도록** 산출.

### [개발자 2] `src/magic_layer.py`
- `separate_slide_layers(image_path: str, texts: list[dict], text_mask_path: str | None, output_dir: str, slide_index: int = 1) -> dict`
  - `texts`는 개발자 3의 `extract_text_layers()["texts"]` 포맷 (`bbox: [x, y, w, h]`).
  - 처리 순서:
    1. 텍스트 스트로크 정밀 마스크 + 우하단 워터마크(`NotebookLM` 등) 마스크 생성.
    2. 2-트랙 개체 분리:
       - 트랙 A: 텍스트 컨테이너(반투명 박스, 카드, 종이노트, 푯말 등) 우선 추출.
       - 트랙 B: FastSAM-s(또는 폴백 멀티스케일 세그멘테이션)로 개별 시각 개체(화분, 연필, 지도 모형, 소품 등) 인스턴스 분리.
       - 배경 주 무대(면적 45% 초과 대형 구조물 등)는 배경 유지.
    3. 알파 매팅(Guided Filter + Foreground Color Decontamination + 안티앨리어싱)으로 깔끔한 RGBA PNG 저장.
    4. 텍스트가 겹친 개체 PNG 내부에서 텍스트를 LaMa(또는 고품질 인페인팅)로 깔끔히 제거.
    5. 전체 분리 개체 + 외부 텍스트 + 워터마크를 배경에서 LaMa로 깔끔하게 제거해 `background.png` 저장.
  - 반환:
    ```json
    {
      "background_path": ".../background.png",
      "watermark_removed": true,
      "objects": [
        {
          "id": "obj_001",
          "label": "translucent_box",
          "image_path": ".../objects/obj_001.png",
          "bbox": [68, 62, 390, 165],
          "z_index": 10,
          "has_text_removed": true
        }
      ]
    }
    ```

### [개발자 1] `src/pptx_to_images.py`, `src/pptx_builder.py`, `src/pipeline.py`, `app.py`, `static/index.html`
- `extract_slides_to_png(pptx_path: str, output_dir: str, slide_range: tuple[int, int] | None = None) -> dict`
  - 반환: `{"slide_width_emu": int, "slide_height_emu": int, "slide_width_in": float, "slide_height_in": float, "total_slides": int, "slides": [{"slide_index": 1, "image_path": "...", "width": 1376, "height": 768}]}`
- `build_pptx_from_layers(slides_data: list[dict], slide_width_emu: int, slide_height_emu: int, output_pptx_path: str, font_override: str | None = None) -> str`
  - 엄격한 Z-order: `background.png` -> `objects` (`z_index` 오름차순) -> `texts` (`TextBox`, 4면 여백 0, `word_wrap=True`, `<a:spAutoFit/>`, 폭 +3~4% 미세 여유, `a:latin/a:ea/a:cs/a:sym` 모두 실제 `family_name` 주입).
- `run_pipeline(pptx_path: str, output_pptx_path: str, work_dir: str, font_id: str = "pretendard", slide_range: tuple[int, int] | None = None, progress_cb=None) -> dict`
- 웹 UI (`http://127.0.0.1:8000`): 업로드 -> 슬라이드 이미지화 -> 매직레이어 분리 실행 & 진행률 -> 배경/개체/텍스트 레이어 개별 토글 미리보기 -> 눈누 폰트 선택/설치 -> 최종 PPTX 저장 및 다운로드.

## 4. 검수 합격 기준 (Pass Gate)
- **시각 검수 (`qa_visual`)**: 글자 크기 원본 대비 `-8% ~ +3%` (Oversize 금지), 줄바꿈/잘림 0건, 개체 RGBA 안티앨리어싱 및 색 번짐 < 5%, 개체 내부 텍스트 잔상 0건, 배경 워터마크/개체 잔상 0건, PowerPoint COM 실제 렌더링 비교 합격.
- **기능 검수 (`qa_functional`)**: E2E 파이프라인(슬라이드 1~2 이상 실측 포함) 정상 통과, 눈누 폰트 실제 다운로드/Windows 설치/Family Name 확인, PPTX XML 무결성 및 PowerPoint COM 열기 통과, FastAPI 엔드포인트 정상/예외 응답 검증.
