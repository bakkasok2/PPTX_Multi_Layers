# PPTX Multi Layers (Magic Layer Studio v9.6.1)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bakkasok2/PPTX_Multi_Layers/blob/main/colab_gpu_launch.ipynb)
[![GitHub Release](https://img.shields.io/github/v/release/bakkasok2/PPTX_Multi_Layers?color=blue&label=Release)](https://github.com/bakkasok2/PPTX_Multi_Layers/releases/latest)

PPTX 슬라이드를 고해상도 이미지로 추출한 뒤 **순수 배경(L0) · 계층형 투명 RGBA 개체(L1~L4) · 편집 가능한 네이티브 한글 텍스트(L5)**로 자동 분리해 편집 가능한 `.pptx`로 저장해 주는 **100% 로컬 무API AI 웹 스튜디오**입니다.

---

## v9.6.1 핵심 아키텍처 — 7노드 무블러 구조 선행 인과 그래프
- **Node 0 (역극성·유령 모서리 차단 + 미절단 아이콘/테두리 방패, `src/closed_loop_healer.py`)**:
  - 다중행 단락 내부 빈 모서리 침범 차단 + ±44px 미절단 연결요소 검증으로 글자 옆 아이콘·금색 프레임·얇은 구분선을 100% 원본 그대로 보존
- **Node 1 (3-Way 표면 재질 라우터, `src/text_erasure_graph.py`)**:
  - **Node 2A (할로 배제 평활 복원)**: 화이트 스튜디오·크림 종이·반투명 유리에서 글자 자리 색번짐(고스트)과 경계 안개 번짐 원천 차단
  - **Node 2B (1:1 네이티브 LaMa)**: 흙·자갈·이끼·나무결 등 유기적 3D 사진 질감 무손실 복원
  - **Node 2C (`IOPaint ZITS` 구조 선행 트랜스포머, `src/zits_restorer.py`)**: 아르데코 방사선·원형/육각 금테·곡면 아치·당초문양 워터마크를 선(Wireframe)+윤곽(Edge) 선행 복원으로 블러 없이 선명하게 복원
- **Node 3 (환각 색역 감시·자가치유)**: 숯검정·발광 환각 픽셀 자동 탐지 및 국소 치유
- **Node 4 & Node 5 (사후 RapidOCR 잔여 문자 폐쇄 루프 + 얇은 화살표/구분선 복원)**: 합성 결과에 RapidOCR을 재실행해 잔여 글자를 L0/L1 양측에서 소거
- **Node 6 (마스크 안쪽 전용 바깥 차이 0 선명 복원 게이트, `src/mask_sharp_restorer.py`)**: 복원 영역 내부가 주변보다 흐릴 때 로컬 `RealESRGAN_x2plus` (`spandrel`)로 마스크 안쪽만 선명 복원하며 마스크 바깥 픽셀 변경 0(`outside_max_diff == 0`) 보장
- **우하단 NotebookLM 워터마크 자동 제거 & 눈누(`noonnu.cc`) 무료 한글 서체 자동 매칭·적용**
- **진행 시간 실시간 표시 & 작업 중단 시 중간 완료분까지 혼합 저장 지원**

---

## 빠른 실행 1 — Google Colab 원클릭 무료 GPU 배포 (10~20배 빠름)
로컬 PC에 GPU가 없다면 아래 버튼을 눌러 **`colab_gpu_launch.ipynb`**를 열고 **[런타임] → [런타임 유형 변경] → [T4 GPU]** 선택 후 셀을 실행하세요.

👉 [**Google Colab에서 v9.6.1 바로 실행하기**](https://colab.research.google.com/github/bakkasok2/PPTX_Multi_Layers/blob/main/colab_gpu_launch.ipynb)

---

## 빠른 실행 2 — Windows 로컬 실행 (100% 무API 오프라인)
1. [최신 GitHub Release (`v9.6.1`)](https://github.com/bakkasok2/PPTX_Multi_Layers/releases/latest)에서 **`PPTX_Multi_Layers_v9.6.1.zip`** 다운로드 후 압축 해제 (또는 `git clone`)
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
