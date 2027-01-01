# PPTX Multi Layers (Magic Layer Studio v10.5.0)

[![GitHub Pages 바로 실행](https://img.shields.io/badge/GitHub%20Pages-웹에서%20바로%20실행-6947f6?logo=github)](https://bakkasok2.github.io/PPTX_Multi_Layers/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bakkasok2/PPTX_Multi_Layers/blob/main/colab_gpu_launch.ipynb)
[![GitHub Release](https://img.shields.io/github/v/release/bakkasok2/PPTX_Multi_Layers?color=blue&label=Release)](https://github.com/bakkasok2/PPTX_Multi_Layers/releases/latest)

PPTX 슬라이드를 **순수 배경(L0) · 계층형 투명 RGBA 개체(L1~L4) · 편집 가능한 네이티브 한글 텍스트(L5)**로 자동 분리해 편집 가능한 `.pptx`로 저장해 주는 **100% 무API 그래프 엔지니어링 스튜디오**입니다.

👉 **설치·코랩 없이 브라우저에서 바로 테스트하기 (GitHub Pages)**: https://bakkasok2.github.io/PPTX_Multi_Layers/

---

## v10.5.0 핵심 아키텍처 — 통합 그래프·루프 엔지니어링 (`Node F0~F2 · C1~C3 · B0~B2 · U0~U2 · R0 · G1~G3 · P0~P2 · S0~S2`) + GitHub Pages 브라우저 실행
- **Node F0~F2 (통일 규격 2·3·4열 사각 프레임 그리드 그래프, `docs/frame-grid-graph.js`)**:
  - 다중 스케일 수평·수직 레일 프로파일로 텍스트가 없는 2열 금색 그림 액자(좌/우 동일 규격)와 내부 구분선이 있는 3열 세로 긴 프레임(3개 동일 폭·높이 규격)을 색상 무관하게 통일 규격으로 추출하고, 외곽 장식 파편·기둥 밑단 오탐을 일괄 정리
- **Node C1~C3 (투영 그림자 차단 · 나무결 파편 제거 · 맞닿은 금속 부속품/뚜껑 복원 그래프, `docs/detail.js` · `src/edge_object_graph.py`)**:
  - **Node C1**: 경계 지지율·내부 90분위 경사·주변 링 색도 변화(`cShift`)·밝기 비율(`lumRatio`)로 부드러운 투영 그림자(회색 구름)를 100% 차단
  - **Node C2**: 나뭇가지 확장 시 따뜻한 나무결 색(`r-g > 12`) 배제 + 좁은 연결 반경(`jump = 2`) + 본체 이탈 미세 나무결 파편 자동 정화
  - **Node C3**: 국소 배경 링·순수 직선 책 외곽선 가드로 회중시계 열린 뚜껑·이중 베젤·손잡이 등 누락된 물리 부속품을 본체와 하나의 온전한 개체로 복원·통합
- **Node B0~B2 (글자 포함 도형·사각형·둥근카드 색상무관 4면 에지-레이 + 형제 카드 게슈탈트 정렬 그래프, `docs/shape-graph.js`)**:
  - 다중 스케일 방향 에지(`gx`, `gy`)와 4코너 경계 종료 법칙, 형제 카드 그리드 정렬(`Node B1-C`)로 흰색 유리 카드·크림색 책 위 카드·어두운 금테 카드 및 채워진 원·알약·마름모 도형을 아이콘 구멍·이웃 병합·배경 번짐 없이(0%) 깔끔하게 분리
- **Node U0~U2 (연결 구조물 단일 개체 통합 + 색상 불변 내부 배경 투명화 그래프, `docs/monument-graph.js` · `src/monument_closure_graph.py`)**:
  - 사각형 카드 오탐 방지 가드(`cmRectExt >= 0.72 && hollowFrac < 0.12`)를 적용해 일반 카드 슬라이드는 100% 보존하면서, 깔때기·트로피·기어·아치 등 복잡한 연결 조형물만 내부 배경 창문 투명(`alpha = 0`) 단일 개체로 추출
- **GitHub Pages 브라우저 네이티브 스튜디오 (`docs/`, https://bakkasok2.github.io/PPTX_Multi_Layers/)**:
  - 서버·코랩 없이 브라우저에서 ONNX Runtime Web(한국어 AI OCR + MobileSAM + BiRefNet-lite) + 연결 그래프 + 조인트 바이래터럴 경계 매팅 + `plaque-graph.js`(대칭 워터마크 복제·금속 명판 베벨 잠금 복원)을 직접 실행해 편집 가능한 PPTX로 즉시 저장
- **Node R0 (오픈북·다이어리 제로샷 자동 라우팅, `src/edge_object_graph.py`)**: 원목/리넨 책상 위 오픈북(`book_cover`/`book_light`/`book_dark`)을 100% 정확도(15/15, 타 덱 42장 오탐 0%)로 판별해 전용 `BOOK / SURFACE` 그래프 모드로 자동 라우팅
- **Node G1~G3 (경계 지지율 검증 · 맞닿은 부속품 통합 그래프 · 협대역 조인트 바이래터럴 경계 매팅)**:
  - 실제 윤곽선이 없는 찢어진 종이 파편 차단(`G1`), 회중시계 본체+용두 고리 등 맞닿은 부속품 자동 통합(`G2`), 비-SDF 개체 외곽 4px 협대역 조인트 바이래터럴 매팅으로 배경 할로 테두리 제거(`G3`)
- **Node P0~P2 (온전 금색·금속 명판 추출·복원, `src/plaque_extractor_graph.py`)** & **Node S0~S2 (거울 대칭 워터마크 픽셀 복제 · 내부 평활 라우팅, `src/symmetry_plaque_graph.py`)**
- **우하단 NotebookLM 워터마크 자동 제거 & 눈누(`noonnu.cc`) 무료 한글 서체 자동 매칭·적용**
- **진행 시간 실시간 표시 & 작업 중단 시 중간 완료분까지 혼합 저장 지원**

---

## 빠른 실행 1 — Google Colab 원클릭 무료 GPU 배포 (10~20배 빠름)
로컬 PC에 GPU가 없다면 아래 버튼을 눌러 **`colab_gpu_launch.ipynb`**를 열고 **[런타임] → [런타임 유형 변경] → [T4 GPU]** 선택 후 셀을 실행하세요.

👉 [**Google Colab에서 v10.5.0 바로 실행하기**](https://colab.research.google.com/github/bakkasok2/PPTX_Multi_Layers/blob/main/colab_gpu_launch.ipynb)

---

## 빠른 실행 2 — Windows 로컬 실행 (100% 무API 오프라인)
1. [최신 GitHub Release (`v10.5.0`)](https://github.com/bakkasok2/PPTX_Multi_Layers/releases/latest)에서 **`PPTX_Multi_Layers_v10.5.0.zip`** 다운로드 후 압축 해제 (또는 `git clone`)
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
