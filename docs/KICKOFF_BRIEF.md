# PPTX Magic Layer 프로젝트 킥오프 회의 브리프

## 1. 프로젝트 목표
사용자가 PPTX 파일을 업로드하면 다음 과정을 자동으로 수행하는 **PPTX Magic Layer 시스템(파이프라인 + 웹 앱)** 을 구축한다.
1. **슬라이드 이미지화**: 업로드된 PPTX의 각 슬라이드를 1장짜리 고해상도 이미지(PNG)로 변환한다.
2. **Magic Layer 분리**: 각 슬라이드 이미지를 다음 3계층으로 정밀 분리한다.
   - **배경 레이어 (PNG)**: 텍스트, 분리된 모든 개체, 워터마크(NotebookLM 등)가 흔적 없이 제거되어 깨끗한 배경만 남긴 전체 크기 이미지.
   - **개별 개체 레이어 (투명 RGBA PNG)**: 텍스트뿐 아니라 슬라이드 내의 각 시각 개체(화분, 카드/배너, 지도, 아이콘, 일러스트, 소품 등)를 개체별로 분리. 테두리는 알파 매팅/안티앨리어싱/색 번짐 제거로 아주 깔끔하게 처리. 개체 위에 글자가 있었다면 개체 내부 글자도 인페인팅으로 제거.
   - **텍스트 레이어 (편집 가능 TextBox)**: 한글/영문/숫자 텍스트를 정확히 인식하고, 원본과 **시각적으로 동일한 크기(원본보다 커지지 않게 정밀 보정)**, 색상, 정렬, 줄간격으로 배치.
3. **눈누(noonnu.cc) 무료 한글 서체 설치 및 적용**: `noonnu.cc`에서 무료 한글 서체를 가져와 Windows 사용자 폰트로 설치하고, PPTX 텍스트 박스에 실제 적용.
4. **편집 가능한 PPTX 저장**: 분리된 배경 PNG + 개체별 투명 PNG + 눈누 폰트 적용 텍스트박스를 레퍼런스 PPTX와 동일한 계층 구조(Z-order)로 조합해 `.pptx`로 저장.

## 2. 레퍼런스 분석 결과 (필수 준수)
- 원본 파일: `f:\강의자료\▶▶생성형Ai활용\▶▶▶콘텐츠\▶ppt\▶2026_Regional_Survival_Master_Plan.pptx`
  - 15개 슬라이드, 17.78×10.00 in (16:9), 각 슬라이드가 1376×768 단일 PNG 이미지.
- 레퍼런스 편집본: `f:\강의자료\▶▶생성형Ai활용\▶▶▶콘텐츠\▶ppt\▶2026_Regional_Survival_Master_Plan_편집.pptx`
  - 슬라이드 1: 배경 1장(1376×768, 텍스트/화분/연필/노트/반투명박스 모두 제거됨) + 개체 4장(반투명 박스, 화분, 연필, 종이노트 - 모두 깔끔한 투명 RGBA PNG) + TextBox 3개 (여백 0, `spAutoFit`, 정밀 폰트 크기 20.9pt / 32.0pt / 9.9pt).
  - 슬라이드 2: 배경 1장 + 개체 21장(화분들, 푯말, 카드 4개, 나무 지도 모형, 깃발/소품 등 깔끔한 투명 RGBA PNG) + TextBox 10개 (카드 위 텍스트들이 정밀 크기로 배치, 예: 60.2% = 30.4pt, 본문 = 7.1~9.9pt).
- 추출된 레퍼런스 샘플 이미지 경로: `C:\Users\BakkasOK\.gemini\antigravity\brain\a99e8585-ec95-472d-97c9-866282762fbe\scratch\ref_samples`

## 3. 실행 환경 (Windows, Python 3.11, CPU)
- 이미 설치된 패키지: `python-pptx`, `Pillow`, `opencv-python (5.0)`, `numpy`, `scipy`, `scikit-image`, `torch (CPU)`, `onnxruntime`, `rapidocr_onnxruntime`, `pymupdf`, `fastapi`, `uvicorn`, `win32com` (MS PowerPoint COM 가능), `requests`, `beautifulsoup4`, `fontTools`.
- 필요 시 경량 패키지(`simple-lama-inpainting`, `ultralytics`, `rembg`, `brotli` 등) 추가 설치 가능.

## 4. 팀 구성 및 분업
- **지휘자 (Orchestrator)**: 아키텍처 확정, 인터페이스 조율, 개발/검수 개선 루프 지휘, 최종 보고
- **개발자 1 (`dev_pipeline_ui`)**: PPTX -> 슬라이드 이미지화, Magic Layer JSON/PNG -> PPTX 재조립, FastAPI + 웹 UI
- **개발자 2 (`dev_magic_layer`)**: 다중 개체 인스턴스 분리(투명 PNG + 깔끔한 테두리 알파 매팅), 개체 내부 텍스트 제거, 배경 클린 인페인팅
- **개발자 3 (`dev_font_text`)**: `noonnu.cc` 폰트 수집/다운로드/TTF 변환/Windows 설치, 고정밀 한글 OCR, 원본 시각적 크기 정밀 매칭 폰트 크기 보정
- **검수자 1 (`qa_visual`)**: PowerPoint COM 렌더링 기반 원본 vs 레퍼런스 vs 생성물 시각 대조 (글자 크기, 개체 테두리, 배경 잔상)
- **검수자 2 (`qa_functional`)**: E2E 파이프라인 테스트, 눈누 폰트 실제 설치 검증, PPTX XML 무결성 및 웹 API 검증

## 5. 킥오프 회의 요청사항 (각 에이전트 답변 필수 항목)
코드를 작성하기 전에 다음 3가지를 간결하고 구체적으로 보고하라:
1. 담당 영역의 핵심 기술 설계 및 구현 전략 (설치 필요한 패키지가 있으면 명시)
2. 다른 개발자/검수자와 맞춰야 할 입출력 데이터 규격(JSON 스키마 / 파일 경로 / 함수 시그니처) 제안
3. 예상되는 가장 큰 기술적 난관(리스크) 1~2가지와 해결 방안
