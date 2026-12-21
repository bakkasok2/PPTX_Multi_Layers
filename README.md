# PPTX Multi Layers (Magic Layer Studio v5.1)

PPTX 슬라이드를 고해상도 이미지로 추출한 뒤 **순수 배경(L0) · 계층형 투명 RGBA 개체(L1~L4) · 편집 가능한 네이티브 한글 텍스트(L5)**로 자동 분리해 편집 가능한 `.pptx`로 저장해 주는 AI 웹 스튜디오입니다.

## 주요 기능
- **v5.1 Semantic Scene Graph (그래프 엔지니어링)**:
  - **3D 디오라마 모드 (`scene_3d`)**: 반투명 유리 제목바, 꼬리 포함 말풍선, 3D 입체 사각 타일(가려진 모서리 Amodal 복원), 톱니 종이 리본, 화살표 연결자, 3D 조형물을 의미 단위로 독립 분리 + 순수 빈 책상 배경 복원
  - **북/플랫레이 모드 (`book_light`, `book_dark`, `book_cover`)**: 책/다이어리, 골드/종이 카드, 선형 다이어그램, 나뭇가지·회중시계 Amodal 복원
- **전 레이어 제로 잔상 텍스트 제거 (`src/text_eraser.py`)**: 반투명 유리 광학 보간, 3D 타일 경계 보호 LaMa, 2-Pass 잔상 검증
- **우하단 NotebookLM 워터마크(글자 + 좌측 로고) 자동 선제 제거**
- **스마트 한국어 서체 & 1:1 크기 보정**: 제목 `맑은 고딕 Bold`, 고딕 `맑은 고딕`, 명조·손글씨·디스플레이 `noonnu.cc` 무료 한글 서체 자동 다운로드·적용, 저대비/소형 글자 자동 Bold
- **한자 복구 & 3단계 한국어 OCR 교정 (`src/korean_postcorrect.py`)**
- **GPU 자동 가속**: NVIDIA CUDA GPU 환경(예: Google Colab T4/L4)에서 `FastSAM`, `IS-Net`, `BiRefNet`, `LaMa`가 자동으로 GPU로 실행됩니다.

## 빠른 실행 — Google Colab (무료 GPU, 10~20배 빠름)
로컬 PC에 GPU가 없다면 저장소에 포함된 **`colab_gpu_launch.ipynb`**를 Google Colab에서 열어 **런타임 → 런타임 유형 변경 → T4 GPU** 선택 후 셀을 순서대로 실행하세요.

## 로컬 실행 (Windows)
```bash
pip install -r requirements.txt
run_server.bat
```
브라우저에서 `http://127.0.0.1:8000` 접속.
