# PPTX Magic Layer v4.0 Scene Graph(장면 그래프) 엔지니어링 명세서

## 1. 핵심 개념: Scene Graph + Amodal Top-Down Peeling
슬라이드 이미지를 무작정 세그멘테이션하지 않고, 먼저 **명시적 장면 그래프 $G = (V, E)$** 를 구축한다.
- **노드 ($V$)**:
  - `L0`: `background` (순수 원목/리넨/크림 바닥)
  - `L1`: `base_surface` (밝은 펼친 책 `book_light` + **어두운 차콜/검정 펼친 책 `book_dark`** + 표지 책 `book_cover`)
  - `L2`: `content_card` (카드/배너/헤더/금테 다크 카드), `diagram_icon` (투명 선화/다이어그램/그래프), **`book_prop`** (책 위에 놓인 물리 소품 — 예: `slide_015` 대형 회중시계)
  - `L3`: `foreground_prop` (좌하단 작은 회중시계, 우상단 **또는 좌상단** 나뭇가지)
  - `L4`: `text` (편집 가능 텍스트 레이어)
- **엣지 ($E$)**:
  - `CONTAINS(parent, child)`: 책(`L1`)이 카드/도식/대형 소품(`L2`) 및 텍스트(`L4`)를 포함.
  - `OCCLUDES(upper, lower)`: 상위 개체가 하위 개체의 일부를 가림 (예: `botanical_branch --OCCLUDES--> large_pocket_watch`, `botanical_branch --OCCLUDES--> base_surface`).
  - `ABOVE(upper, lower)`: 최종 PPTX Z-order 순서.

## 2. `OCCLUDES` 엣지 기반 Amodal Completion (가려진 부분 자동 복원)
`OCCLUDES(A, B)` 엣지가 존재할 때(예: `slide_015` 좌상단 나뭇가지 `A`가 책 위 대형 회중시계 `B`의 용두 고리 우측을 가림):
1. 위상 정렬 최상위 `A` (`botanical_branch`)를 먼저 BiRefNet Local 1024 ROI로 깔끔하게 추출한다.
2. 원본 이미지에서 `A`의 마스크(+6px 팽창)를 **LaMa 인페인팅**하여 가려져 있던 `B`의 윤곽과 질감을 자연스럽게 복원한 중간 캔버스 `C_amodal`을 생성한다.
3. `C_amodal`에서 `B` (`large_pocket_watch`)를 BiRefNet Local 1024 ROI로 추출한다 → 가려져 없던 부분이 복원된 완전한 1개체 PNG 생성!
4. 이후 `C_amodal`에서 `B`와 다른 L2/L3/L4를 모두 제거하여 순수 빈 책(`L1`)과 순수 배경(`L0`)을 순차 박리한다.

## 3. 모듈별 확정 인터페이스

### [개발자 A] `src/scene_graph.py` (신규)
- `build_scene_graph(img_rgb: np.ndarray, texts: list[dict], text_mask_u8: np.ndarray | None = None) -> dict`
  - 반환 딕셔너리 (`scene_graph.json`으로도 슬라이드 폴더에 저장):
    ```json
    {
      "scene_type": "book_light" | "book_dark" | "book_cover" | "scene_3d",
      "book_bbox": [x, y, w, h] | null,
      "is_dark_book": false,
      "nodes": [
        {"id": "n_bg", "kind": "background", "level": 0, "bbox": [0, 0, 1376, 768]},
        {"id": "n_book", "kind": "base_surface", "level": 1, "bbox": [172, 35, 1035, 708], "is_dark": false},
        {"id": "n_watch_large", "kind": "book_prop", "subtype": "large_pocket_watch", "level": 2, "bbox": [188, 95, 420, 645]},
        {"id": "n_branch", "kind": "foreground_prop", "subtype": "botanical_branch", "level": 3, "corner": "top_left"|"top_right", "bbox": [310, 0, 435, 310]},
        {"id": "n_watch_corner", "kind": "foreground_prop", "subtype": "pocket_watch", "level": 3, "bbox": [0, 550, 144, 218]}
      ],
      "edges": [
        {"type": "OCCLUDES", "src": "n_branch", "dst": "n_watch_large", "amodal_inpaint": true},
        {"type": "OCCLUDES", "src": "n_branch", "dst": "n_book", "amodal_inpaint": true},
        {"type": "CONTAINS", "src": "n_book", "dst": "n_watch_large"}
      ],
      "peeling_order": ["n_branch", "n_watch_corner", "n_watch_large", "n_cards", "n_diagrams", "n_book", "n_bg"]
    }
    ```
  - **핵심 탐지 정확도 요건**:
    1. **밝은 책 & 다크 책 통일 탐지**: 좌/우 외곽 나무 책상(`x<130`, `x>1245`)과 색차(`ΔE > 16`)가 뚜렷한 중앙 사각 영역 + 수직/수평 직선 에지 프로파일로 **어두운 차콜 책(`slide_013`)**과 **그래프/박스가 많은 책(`slide_003, 004, 007`)** 모두 정확한 외곽(`[170~174, 35~46, 1033~1038, 682~708]`)으로 스냅! (좌측/하단 74~140px 축소 원천 차단!)
    2. **나뭇가지 코너 자동 판별 (`top_right` vs `top_left` vs `none`)**: 상단 좌/우 영역의 실제 녹색 식물 픽셀(`H∈[25,95], S>=18`) 밀도로 위치를 자동 판별 → `slide_015`는 `top_left`, `001~014`는 `top_right`, 녹색 식물이 없는 우상단에 책 세로 테두리를 나뭇가지로 오탐하는 버그 0건!
    3. **책 위 대형 물리 소품(`book_prop`) 탐지**: 책 내부에서 텍스트가 거의 없으면서 고주파/금속성/원형 구조(예: `slide_015` 좌측 대형 회중시계)를 `book_prop` 노드로 분류하고, 상단 나뭇가지 ROI와 겹치면 자동으로 `OCCLUDES(n_branch, n_watch_large, amodal_inpaint=True)` 엣지 생성!

### [개발자 B] `src/magic_layer.py` (v4.0 Scene Graph 통합)
- `separate_slide_layers()` 시작 시 `scene_graph = build_scene_graph(img_rgb, texts, text_mask_u8)`를 호출하고 `scene_graph.json`을 저장.
- **다크 북(`is_dark_book=True`, `slide_013`) 지원**:
  - 검은 책 내부의 금테 라운드 카드 3장(`content_card`)을 깔끔히 추출(내부 텍스트만 100% 제거, 금색 아이콘 100% 보존!).
  - 검은 책(`base_surface`)에서 상단 금색 제목 텍스트 + 카드 3장 + 나뭇가지 겹침을 100% 제거해 순수 빈 검은 다이어리 1장 생성!
  - 우상단 나뭇가지 1개체 + 좌하단 회중시계 1개체 + 순수 원목 배경(`single_texture`) 복원!
- **`OCCLUDES` Amodal Completion (`slide_015`)**:
  - `n_branch` 먼저 BiRefNet Local 1024 ROI로 좌상단 나뭇가지 1개체 추출 → 원본에서 `n_branch`를 LaMa 인페인팅해 **가려진 대형 시계 용두 고리 부분을 자연스럽게 생성 복원(`C_no_branch`)** → `C_no_branch`에서 `n_watch_large` 대형 회중시계 1개체(BiRefNet Local 1024 + 고리 구멍 투명 + 로마숫자 100% 보호) 추출 → 좌하단 시계 1개체 + 순수 빈 책 1개체 + 순수 원목 배경!
- **신규 9장 공통 5대 일반화 수정**:
  - `003/004/007` 책 경계 축소 해결 (`SceneGraph` 정밀 `book_bbox` 적용)
  - `004/007/008` 넓은 가로 배너 좌측 끝 절단/중앙 반토막 방지
  - `005/010` 좌상단 흐릿한 그림자 오탐 차단 (`diagram_icon` 소프트 블러 그림자 필터)
  - `006` 나뭇가지 `x=1198` 65px 1px 수직 실선 차단
  - `005/012/014` 나뭇가지 과확장 차단 (`(미래)`/`'기'` 텍스트·톱니바퀴·책 우측 모서리·빈 페이지 카드 오탐 차단)

### [개발자 C] `src/text_ocr.py` (v4.0 어두운 배경 텍스트 + 시계 로마숫자 보호)
- **다크 배경 위 밝은/금색 텍스트(`slide_013`)**: `_extract_ink_mask_and_color` 및 `full_text_mask` 생성 시 배경이 어둡고 글자가 밝은 경우(예: 검은 책 위 금색 제목, 어두운 카드 위 흰/금색 본문)를 완벽 지원하여 `slide_013`의 모든 제목·소제목·본문이 `text_mask.png`에 100% 포함되도록 보장! (텍스트 겹침 0건!)
- **대형 회중시계 문자판 로마숫자(`slide_015` `'XII'`, `'XI'`, `'I'`, `'II'`, `'III'`) 보호**: 원형 금속 베젤/기어 내부의 짧은 로마숫자 토큰(`I, II, III, IV, V, VI, VII, VIII, IX, X, XI, XII, XLII` 등)을 편집 텍스트 및 `text_mask`에서 제외하여 시계 문자판이 훼손되지 않도록 보호!
