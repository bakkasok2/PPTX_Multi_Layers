# PPTX Multi Layers (Magic Layer Studio v9.9.0)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bakkasok2/PPTX_Multi_Layers/blob/main/colab_gpu_launch.ipynb)
[![GitHub Release](https://img.shields.io/github/v/release/bakkasok2/PPTX_Multi_Layers?color=blue&label=Release)](https://github.com/bakkasok2/PPTX_Multi_Layers/releases/latest)

PPTX 슬라이드를 고해상도 이미지로 추출한 뒤 **순수 배경(L0) · 계층형 투명 RGBA 개체(L1~L4) · 편집 가능한 네이티브 한글 텍스트(L5)**로 자동 분리해 편집 가능한 `.pptx`로 저장해 주는 **100% 로컬 무API AI 웹 스튜디오**입니다.

---

## v9.9.0 핵심 아키텍처 — 온전 명판 추출(Node P0~P2) · 대칭 복제(Node S0) · ZITS 구조 선행 그래프
- **Node P0~P2 (세그멘테이션 선행 온전 금색/금속 명판·리본·배지 추출·복원, `src/plaque_extractor_graph.py`)**:
  - BiRefNet 분할 이전에 원본 슬라이드에서 수평 이중 베벨(`Gy` 5배 이상 대비 + 스페큘러 광택 물리 게이트)로 금속·입체 명판만 제로샷 탐지 (평면 매트 표·카드 오탐 0%)
  - 좌우 대칭 장식 끝단 자기정제로 맞닿은 톱니바퀴·도형 침범 차단 후, 외곽 베벨 테두리·리벳을 `rim_lock`으로 100% 원본 잠금하고 순수 내부 글자 영역만 행별 1D 브러시드 메탈 그라데이션으로 무결점 복원하여 독립 최상위 RGBA 레이어(`_planned_z = 180+`)로 배치
- **Node S0~S2 (거울 대칭 워터마크 픽셀 복제 · 내부 평활 라우팅, `src/symmetry_plaque_graph.py`)**:
  - 좌하단↔우하단 거울 대칭 모서리(당초문양 등)의 NotebookLM 워터마크를 서브픽셀 대칭 복제로 100% 원본급 복원
  - 매끄러운 테두리 패널 내부를 Node 2A로 고속 라우팅해 슬라이드당 처리 속도 2배 이상 단축
- **Node 0~5 (픽셀 정확 획 분리 · 3-Way 표면 라우터 · IOPaint ZITS · RapidOCR 잔여 문자 0% 폐쇄 루프)**
- **우하단 NotebookLM 워터마크 자동 제거 & 눈누(`noonnu.cc`) 무료 한글 서체 자동 매칭·적용**
- **진행 시간 실시간 표시 & 작업 중단 시 중간 완료분까지 혼합 저장 지원**

---

## 빠른 실행 1 — Google Colab 원클릭 무료 GPU 배포 (10~20배 빠름)
로컬 PC에 GPU가 없다면 아래 버튼을 눌러 **`colab_gpu_launch.ipynb`**를 열고 **[런타임] → [런타임 유형 변경] → [T4 GPU]** 선택 후 셀을 실행하세요.

👉 [**Google Colab에서 v9.9.0 바로 실행하기**](https://colab.research.google.com/github/bakkasok2/PPTX_Multi_Layers/blob/main/colab_gpu_launch.ipynb)

---

## 빠른 실행 2 — Windows 로컬 실행 (100% 무API 오프라인)
1. [최신 GitHub Release (`v9.9.0`)](https://github.com/bakkasok2/PPTX_Multi_Layers/releases/latest)에서 **`PPTX_Multi_Layers_v9.9.0.zip`** 다운로드 후 압축 해제 (또는 `git clone`)
2. 패키지 설치 (Pillow/OpenCV 버전 충돌 방지를 위해 `simple-lama-inpainting`, `iopaint`는 `--no-deps` 설치):
```bash
pip install -r requirements.txt
pip install --no-deps simple-lama-inpainting iopaint
```
3. 서버 실행:
```bash
run_server.bat
```
브라우저에서 `http://127.0.0.1:8000` 접속.
