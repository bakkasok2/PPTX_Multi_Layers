# PPTX Multi Layers (Magic Layer Studio v11.2.0)

[![GitHub Pages 바로 실행](https://img.shields.io/badge/GitHub%20Pages-웹에서%20바로%20실행-6947f6?logo=github)](https://bakkasok2.github.io/PPTX_Multi_Layers/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bakkasok2/PPTX_Multi_Layers/blob/main/colab_gpu_launch.ipynb)
[![GitHub Release](https://img.shields.io/github/v/release/bakkasok2/PPTX_Multi_Layers?color=blue&label=Release)](https://github.com/bakkasok2/PPTX_Multi_Layers/releases/latest)

PPTX 슬라이드를 **순수 배경(L0) · 계층형 투명 RGBA 개체(L1~L4) · 편집 가능한 네이티브 한글 텍스트(L5)**로 자동 분리해 편집 가능한 `.pptx`로 저장해 주는 **100% 무API 그래프 엔지니어링 스튜디오**입니다.

👉 **설치·코랩 없이 브라우저에서 바로 테스트하기 (GitHub Pages)**: https://bakkasok2.github.io/PPTX_Multi_Layers/

---

## v11.2.0 핵심 아키텍처 — 컨테이너 배경 보호(`H0-Safe`) · 페이지 오추출 차단(`G1`) · 나뭇잎/줄기 일관 추출(`B0`) · 대형 원형 완성(`P0`) + 신경망 합의(`N0~N3`)
- **Node H0-Safe (컨테이너·오픈북 배경 보호 복원, `docs/restore.js`)**:
  - `RMBG-1.4`가 책 페이지 전체 같은 대형 평활 컨테이너를 전경으로 판정(`isContainerFg`)할 때 흰 종이 도너를 배제하지 않도록 보호해, 오픈북 슬라이드 개체 제거 자리가 갈색 나무 색 대신 순수 흰 종이 색으로 깔끔하게 복원 (어두운 에메랄드 슬라이드의 금테 배제 정화는 그대로 유지)
- **Node G1 (배경 페이지·캔버스 오추출 차단, `docs/detail.js`)**:
  - 슬라이드 높이의 80% 이상을 차지하고 주 배경 종이 톤이 우세한 책 페이지 슬래브가 개체로 잘못 추출되는 현상을 차단해 내부 카드·도표·소품 분리 정밀도 극대화
- **Node B0 (나뭇잎·줄기·안개꽃 결정론적 일관 추출기, `docs/detail.js`)**:
  - 엽록소 색역(`r >= b + 4`)으로 차가운 청록 UI 막대/헤더(`b > r`) 및 갈색 나무 탁자(`g - r <= -14`)와 100% 분리하고, 4px 침식 + 7px 제한 복원으로 책 가장자리 누수 차단, 9px 대각선 튜블러 줄기 필터(수평 나무결·수직 책 테두리 면역) + 어두운 배경 위 안개꽃 봉오리 결합으로 모든 슬라이드에서 동일한 나뭇잎·줄기를 일관 추출
- **Node P0 (가장자리 걸친 대형 원형 소품 완성, `docs/automatic.js`)**:
  - 하단에 걸친 대형 회중시계 등에서 내부 다이얼 원형이 검출되면 외곽 베젤·로마숫자·용두를 아우르는 동심원 외곽 프롬프트를 자동 공급해 하나의 온전한 개체로 추출
- **Node T1 (어두운 배경 위 밝은 영문/한글 명판 오분류 수정 & 잔여 글자 자동 구출, `docs/ink.js` · `docs/vision.js` · `docs/rescan.js`)**:
  - `plaqueJobs()`에 내부 중앙값 밝기(`inside[0.45] >= 125`) 및 상·하단 테두리 밝기 비율(`>= 62%`) 검증을 추가해, 어두운 배경 위 밝은 금색 영문(`Talent Journey` 등)이 밝은 명판으로 오인되어 노란 박스와 글자 잔상이 남던 버그 완전 해결 + 배경 잔여 글자 확대 재인식 구출
- **Node H0 (신경망 전경 배제 순수 배경 복원, `docs/restore.js`)**:
  - 개체 제거 뒤 구멍을 메울 때 `RMBG-1.4` 고전경 영역(`fgProb >= 95` — 금색 테두리·광택 할로)을 샘플링에서 배제해, 화살표·패널 제거 자리가 카키색 얼룩 대신 순수한 원본 배경색으로 깔끔하게 복원
- **Node N3 (`RMBG-1.4` × 조인트 바이래터럴 서브픽셀 경계 매팅, `docs/detail.js`)**:
  - 개체 외곽 4px 협대역에 조인트 바이래터럴 색 유사도와 `RMBG-1.4` 신경망 확률을 결합해 배경색 할로 테두리를 제거하고 매끈한 경계 생성
- **Node N0~N2 (신경망 전경·그림자·속빈 조형물 합의 그래프, `docs/neural-graph.js` · `docs/object-worker.js`)**:
  - **Node N0**: 브라우저 WASM에서 패치 없이 실행되는 `RMBG-1.4 Q8(44MB)` 전경 확률 맵을 생성하고, 독립 전경 박스 프롬프트를 `MobileSAM`에 공급
  - **Node N1**: 평균 신경망 전경 확률 `< 0.22`인 투영 그림자(회색 구름)·외곽 장식 파편을 100% 신경망 판정으로 차단하고, 본체 이탈 저확률 나무결 점 파편을 자동 정화
  - **Node N2**: 속빈 복합 조형물(`Ren S05` 등)은 `RMBG-1.4`의 속빈 순수 전경 마스크로 단일 추출, 고질감 물리 소품(회중시계 열린 뚜껑 등)은 맞닿은 고확률 신경망 부속품만 정밀 결합
- **로컬 무API MCP 서버 (`mcp_neural_cutout.py`) & 에이전트 스킬 (`neural-object-cutout`)**:
  - FastMCP 기반 로컬 무API 서버로 `segment_foreground_rmbg14`(RMBG-1.4 Q8) 및 `detect_slide_layout_doclayout`(DocLayout-YOLO 75MB) 도구 제공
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

👉 [**Google Colab에서 v11.2.0 바로 실행하기**](https://colab.research.google.com/github/bakkasok2/PPTX_Multi_Layers/blob/main/colab_gpu_launch.ipynb)

---

## 빠른 실행 2 — Windows 로컬 실행 (100% 무API 오프라인)
1. [최신 GitHub Release (`v11.2.0`)](https://github.com/bakkasok2/PPTX_Multi_Layers/releases/latest)에서 **`PPTX_Multi_Layers_v11.2.0.zip`** 다운로드 후 압축 해제 (또는 `git clone`)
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
