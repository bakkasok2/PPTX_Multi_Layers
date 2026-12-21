# PPTX Magic Layer v5.0 — Semantic Scene Graph 통합 설계서

> 7인 기획·분석팀 병렬 분석 결과 통합 확정안 (2026-12-21)

---

## 1. v5.0 핵심 설계 원칙 (5대 불변 규칙)

1. **이미지 의미 이해 선행 (Text-Anchored Semantic Scene Graph)**:
   - 기존 `scene_3d`의 "FastSAM 근접 3px 무조건 병합 + IS-Net 거대 브릿지"를 전면 폐기한다.
   - OCR 텍스트 블록을 시드(`TEXT_HOSTED_BY`)로 삼아 **독립 UI 사각 도형 4종**(`ui_glass_bar`, `ui_speech_bubble`, `ui_3d_tile`, `ui_paper_ribbon`)을 먼저 100% 발견·분리하고, 연결자(`connector_arrow`)를 절단한 뒤, 남은 3D 조형물(`diorama_prop`)을 재질(Lab)·공간 장벽(Hard Barrier) 기반으로 의미 단위 분해한다.
2. **모든 사각 도형의 온전한 독립 PNG 추출 + Amodal 복원**:
   - 상단 반투명 유리 제목바, 반투명 말풍선(꼬리 포함), 3D 입체 사각 타일(소형 라벨 포함), 톱니 종이 리본을 각각 **개별 RGBA PNG**로 추출한다.
   - 앞쪽 3D 소품에 모서리가 가려진 3D 타일은 **원근/직교 4변 직선 피팅 + 형제 타일 격자 정합 + Context-Isolated LaMa Amodal 보완**으로 온전한 둥근 직사각형 PNG로 완성한다.
3. **전 레이어 제로 잔상 텍스트 제거 (Universal Text-Overlap Invariant)**:
   - `needs_text_inpaint = False` 하드코딩을 전면 폐기한다.
   - `L0 배경`, `L1 베이스`, `L2 UI 도형`, `L3 3D 소품` 등 **모든 레이어**에서 `solid_text_mask` 또는 `wm_mask`와 1px 이상 겹치면 예외 없이 재질별 제로 잔상 텍스트 제거(`src/text_eraser.py`)를 강제 실행한다.
   - 반투명 유리(`frosted_glass`)는 LaMa 단독 대신 **Border-Lock + 정규화 가우시안 광학 보간 + 마이크로 그레인 합성**으로 얼룩 없이 유리 질감을 보존한다.
4. **순수 빈 책상 배경 복원 (2-Stage Pure Desk Background)**:
   - `bg_remove_mask`에 추출 성공/탈락 여부와 무관하게 중앙의 모든 `ui_*`, `connector_*`, `diorama_prop`, `diorama_base`, `solid_text_mask`, `wm_mask`를 강제 합집합하고 방향성 그림자 팽창을 적용한다.
   - 외곽 장식 소품(`margin_ambient_prop`: 스탠드 램프, 외곽 화분, 실타래, 조각도)은 보호(`~M_ambient_keep_protect`)한다.
5. **기존 v4.2 북(Book) 테마 100% 무회귀 동결**:
   - `scene_type in ("book_light", "book_dark", "book_cover")` 경로(`scene_graph.py`의 book 감지 및 `magic_layer.py`의 `has_base_surface == True` 분기)는 **단 1줄도 변경하지 않는다**.

---

## 2. 공통 계층(Tier) 및 Z-Order 표준 계약

| `layer_tier` | `layer_level` | `tier_rank` (`pptx_builder`) | `tier_base_z` (`magic_layer`) | 용도 / UI 라벨 |
|---|---:|---:|---:|---|
| `base_surface` | 1 | 1 | 10 | 책/보드 베이스 (기존 book 유지) |
| `diorama_base` | 1 | 1 | 12 | 3D 디오라마 받침 판 (콘크리트/원목 판) |
| `diorama_prop` | 2 | 2 | 25 | 3D 디오라마 의미 조형물 (건물군/인형군/구슬 등) |
| `content_card` | 2 | 2 | 30 | 일반 카드·배너 (기존 book 유지) |
| `ui_tile_3d` | 2 | 3 | 38 | 3D 입체 사각 타일·라벨 타일 |
| `connector_arrow` | 2 | 3 | 44 | 방향 화살표·황동 연결 막대·지시선 |
| `diagram_icon` | 2 | 3 | 50 | 선화 도식·아이콘 (기존 book 유지) |
| `book_prop` | 2 | 3 | 55 | 책 위 대형 물리 소품 (기존 book 유지) |
| `ui_glass_bar` | 3 | 4 | 62 | 반투명 프로스티드 유리 제목바 |
| `ui_ribbon` | 3 | 4 | 66 | 톱니/접힘 종이 리본·배너 |
| `ui_speech_bubble` | 3 | 4 | 68 | 반투명 말풍선 (꼬리 포함) |
| `foreground_prop` | 3 | 4 | 70 | 전경 소품 (기존 book 유지) |

---

## 3. 5인 개발팀 모듈 인터페이스 계약

### [개발 1: `dev_scene_graph`] `src/scene_graph.py`
- `build_scene_graph(img_rgb, texts=None, text_mask_u8=None, *, fastsam_raw=None, isnet_prob=None) -> dict`
- `book_*` 모드: 기존 v4.0 출력 100% 동일 유지.
- `scene_3d` 모드:
  - `version: "5.0"`, `theme_family: "scene_3d"`, `scene_type: "scene_3d"`
  - `nodes`: `environment_bg`, `diorama_base`, `diorama_prop`, `connector_arrow`, `ui_tile_3d`, `ui_glass_bar`, `ui_ribbon`, `ui_speech_bubble`, `margin_ambient_prop`
  - 각 UI 노드 속성: `id`, `kind`, `semantic_type`, `bbox: [x, y, w, h]`, `level`, `attrs: {"text_indices": [...], "material": "frosted_glass"|"matte_tile"|"paper_ribbon", "grid_group": int|None, "pointer_dir": str|None}`
  - `edges`: `TEXT_HOSTED_BY`, `ALIGNED_GRID`, `OCCLUDES` (`amodal_inpaint=True`), `CONNECTS`, `ABOVE`
  - `peeling_order`, `amodal_targets`, `grid_groups`

### [개발 2: `dev_ui_cards`] `src/ui_card_extractor.py` (신규)
- `extract_ui_cards(img_rgb, scene_graph, solid_text_mask, fastsam_raw=None, texts=None, bg_rgb=None) -> list[dict]`
- 4종 전용 추출기:
  1. `ui_glass_bar`: 텍스트 앵커 + $E_H/E_V$ 최외곽 림 스냅 + 해석적 둥근 사각형 마스크 (`material_type="frosted_glass"`)
  2. `ui_speech_bubble`: 본체 둥근 사각형 + 4변 테두리 결손(Gap) & V자 삼각형 꼬리 통합 (`material_type="frosted_glass"`)
  3. `ui_tile_3d`: 상단면+하단 베벨 경계 탐색 + 형제 타일 격자 정합 + 가려진 모서리 Context-Isolated LaMa Amodal 복원 (`material_type="textured_3d"`)
  4. `ui_ribbon`: 상하 직선 스냅 + 좌우 톱니/물결 Lab 색차 영역 성장 + GrabCut 경계 스냅 (`material_type="paper_banner"`)
- 반환 규격: `magic_layer.py` `final_items` 호환 딕셔너리 리스트 (`mask`, `source_rgb` 또는 `precomputed_rgba`/`precomputed_origin`, `label`, `layer_level`, `layer_tier`, `material_type`, `needs_text_inpaint=True`, `has_intentional_white`, `node_id`).
- 순환 import 방지: `magic_layer` 유틸(`_run_lama_inpaint` 등)은 함수 내부 lazy import.

### [개발 3: `dev_text_eraser`] `src/text_eraser.py` (신규)
- `classify_surface_material(roi_rgb, roi_obj_mask, roi_text_mask, hint=None) -> str` (`"frosted_glass" | "paper_banner" | "textured_3d"`)
- `erase_text_on_layer(roi_rgb, roi_text_mask_u8, roi_obj_mask_u8, material_type="auto", max_side=768, max_passes=2) -> tuple[np.ndarray, dict]`
  - `frosted_glass`: Border-Lock(4px) + 정규화 가우시안 광학 보간($\sigma=14$) + 고주파 서리 마이크로 그레인 합성 (얼룩 0%, 테두리 손상 0%).
  - `paper_banner`: 경계 보호 + LaMa 1차 + 로컬 잔상 검증 + 종이 그레인 복원.
  - `textured_3d`: Boundary-Isolated ROI(외부 픽셀을 내부 최근접 색으로 프리패딩) + 고해상도 LaMa + 2-Pass 로컬 배경 추정(`Normalized Convolution`) 잔상 검증 게이트.
- `erase_text_residual_on_bg(bg_rgb, solid_text_mask, wm_mask) -> np.ndarray`: L0 배경의 텍스트 잔상 2차 로컬 검증·정화.

### [개발 4: `dev_3d_diorama`] `src/magic_layer.py` (`scene_3d` 분기 전면 고도화)
- `has_base_surface == True` (book 모드) 코드는 **절대 수정 금지**.
- `scene_3d` 분기에서:
  1. `fastsam_raw`, `isnet_prob`를 먼저 계산해 `build_scene_graph(..., fastsam_raw=fastsam_raw, isnet_prob=isnet_prob)`에 전달.
  2. `_extract_scene_3d_objects_v5`:
     - Step 1: `extract_ui_cards()`로 UI 4종 선제 분리 + `erase_text_on_layer()` 적용.
     - Step 2: `connector_arrow` / `connector_rod` 선제 분리.
     - Step 3: `M_ui | M_conn` 차감 후, 기존 `3px` 무조건 병합 및 IS-Net 거대 브릿지 폐기 → Hard Barrier(좌/우 판 경계) + Lab 재질 클러스터링 + 면적 상한(`<= 0.22`)으로 `diorama_prop` 의미 단위 분해 + `BiRefNet` 로컬 ROI 알파 매팅.
     - Step 4: **Universal Text-Overlap Invariant** — 모든 `final_items`에서 `text_overlap_px >= 1`이면 예외 없이 `erase_text_on_layer()` 강제 실행!
  3. `_synthesize_clean_background`의 `scene_3d` 분기: 강제 합집합 `bg_remove_mask` + 방향성 그림자 팽창 + `M_ambient_keep_protect` + 2-Stage 복원(상단 보케 UI 선제 제거 → 중앙 일괄 제거 → 잔상 2차 정화).

### [개발 5: `dev_pipeline_ui`] `src/pptx_builder.py` + `static/index.html` + `src/pipeline.py`
- `pptx_builder.py`: `_TIER_RANK`에 신규 6종 tier 등록.
- `static/index.html`: 신규 6종 tier 배지 CSS 및 `TIER_RANK`/`TIER_LABEL` 추가.
- `pipeline.py`: `slide_data`에 `scene_type`, `scene_graph_path` 선택 메타 추가.
