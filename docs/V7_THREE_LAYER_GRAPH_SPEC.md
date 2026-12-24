# PPTX Multi Layers v7.0 — Three-Layer Semantic Object Graph (3L-SOG) 통합 설계서

## 1. 목표 및 기존 `v6.1.2` 보존 원칙
- **3-Layer 아키텍처**: 모든 슬라이드를 `(L0) 최대한 심플한 순수 배경`, `(L1) 사람 시선 사물 단위 개별 투명 PNG 개체`, `(L2) 문단 병합 및 자동 회전 적용 편집 가능 텍스트` 3개 계층으로 완전 분리한다.
- **`v6.1.2` 100% 보존**: `src/slide_reader.py`, `src/universal_extractor.py`, `src/scene_graph.py`, `src/ui_card_extractor.py`, `src/global_scene_model.py`, `src/text_eraser.py`는 **무수정 동결**한다. `engine_mode="v6"` 또는 `"v5"` 선택 시 기존 경로가 100% 동일하게 동작한다.
- **신규 기본 모드**: `engine_mode="v7"` (3D 디오라마·책·일반 슬라이드 통합 3-Layer 그래프 엔진; 단 `book_light`/`book_dark`/`book_cover` 또는 다크 평면 인포그래픽은 v7 내부에서 자동 최적 처리하거나 `v6`와 무결점 연동).

---

## 2. 5인 병렬 개발 인터페이스 계약 (Interface Lock — 파일 충돌 0%)

### 2.1 Dev 1: `src/v7_graph_engine.py` (신규)
```python
def build_v7_three_layer_graph(
    img_rgb: np.ndarray,
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    isnet_prob: np.ndarray | None,
    fastsam_raw: list[tuple[np.ndarray, float]],
    out_dir: Path | str | None = None,
) -> dict[str, Any]:
    """
    반환 딕셔너리 (graph_res):
    {
      "version": "7.0",
      "schema": "3L-SOG",
      "image_size": [W, H],
      "scene_profile": str,            # "diorama_3d" | "dark_infographic" | "book_spread" | "flat_editorial"
      "nodes": [
        {
          "id": str,
          "layer": "L1_OBJECTS",
          "semantic_class": "glass_bar" | "tile_3d" | "speech_bubble" | "ribbon" | "potted_plant" | "desk_lamp" | "diorama_map" | "diorama_prop",
          "layer_tier": str,           # magic_layer.py 호환 tier (ui_glass_bar, ui_tile_3d, ui_speech_bubble, ui_ribbon, diorama_prop, foreground_prop)
          "layer_level": int,          # 2 or 3
          "bbox": [x, y, w, h],
          "obb_center": [cx, cy],
          "obb_size": [ow, oh],
          "obb_poly": [[x0,y0],[x1,y1],[x2,y2],[x3,y3]],
          "angle_deg": float,          # [-45, +45], |angle|<2.0 -> 0.0
          "mask": np.ndarray,          # (H, W) uint8 (JSON 저장 시 제외)
          "text_indices": list[int],
          "material_hint": str,
          "z_rank": int,
          "needs_amodal": bool,
        }
      ],
      "edges": list[dict[str, Any]],   # HOSTS_TEXT, PART_OF, SIBLING_OF, OCCLUDES
      "synced_texts": list[dict[str, Any]],  # 호스트 각도와 교차 검증·동기화된 텍스트 리스트
      "outer_prop_hints": list[list[int]],   # 외곽 소품(화분·램프·꽃·실타래·도구) 보강 탐색 bbox 힌트
      "bg_boundary_info": {
        "y_horizon": int | None,
        "has_desk_mat": bool,
        "mat_poly": list[list[int]] | None,
      },
      "peeling_order": list[str],      # Kahn 위상 정렬 박리 순서
      "graph_json_path": str | None,
    }
    """
```

### 2.2 Dev 2: `src/v7_object_extractor.py` (신규)
```python
def extract_v7_objects(
    img_rgb: np.ndarray,
    graph_res: dict[str, Any],
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    isnet_prob: np.ndarray | None,
    fastsam_raw: list[tuple[np.ndarray, float]],
    *,
    lama_fn: Callable,
    birefnet_fn: Callable,
    decontam_fn: Callable,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """
    반환: (v7_object_items, all_objects_mask_u8)
    - 외곽 소품(화분·꽃·램프·실타래·조각도/핀셋) 포함 전 사물 개별 RGBA PNG 추출
      * Atomic-First NMS + Distance Transform Watershed + Part-Whole 전용 결합(dil_k=5x5)
      * 경쟁적 BiRefNet ROI 게이팅(inst_dil=11x11, ~other_cores)
    - 기울어진 유리 제목바 & 사각 타일: Dewarp-Snap-Rewarp / Perspective Quad SDF 추출
    - 회전 폴리곤 안전 클립(`M_txt_rot & M_host_safe`) 기반 역회전 텍스트 소거 (잔상 0%)
    - 반환 각 item은 magic_layer.py Step 6과 100% 호환:
      {"mask", "precomputed_rgba", "precomputed_origin", "label", "layer_level", "layer_tier",
       "material_type", "score", "keep_thin", "has_intentional_white", "needs_text_inpaint": False,
       "has_text_removed": True, "rotation_deg": float}
    """
```

### 2.3 Dev 3: `src/v7_bg_restorer.py` (신규)
```python
def restore_v7_simple_background(
    img_rgb: np.ndarray,
    orig_rgb_raw: np.ndarray,
    all_objects_mask: np.ndarray,
    solid_text_mask: np.ndarray,
    wm_mask: np.ndarray,
    isnet_prob: np.ndarray | None,
    fastsam_raw: list[tuple[np.ndarray, float]],
    bg_boundary_info: dict[str, Any] | None,
    *,
    lama_fn: Callable,
    br_corner_fn: Callable | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    반환: (clean_bg_rgb, bg_remove_mask_u8, bg_meta)
    - 외곽 소품 + 그림자 + 텍스트 + 워터마크 전량 제거(M_all_fg) → 최대한 심플한 순수 배경(L0)
    - 3-Stage 구조 보존 복원:
      Stage 0: y_horizon & 초록 매트/책상 영역 검출
      Stage 1 (Pass 1): 상단 벽면·조명 독립 복원 (전구 글레어/색 번짐 차단)
      Stage 2 (Pass 2): 하단 책상·매트 경계선 보존 복원 (대면적 >= 25% 시 Prior + 좁은 경계 LaMa)
      Stage 3: 잔상 Zero-Residual 정화 + 대칭 우하단 모서리 복원
    """
```

### 2.4 Dev 4: `src/text_ocr.py`, `src/pptx_builder.py`, `src/korean_postcorrect.py` (기존, 배타적 소유)
- `text_ocr.py`:
  - `_compute_poly_geometry`: 4꼭짓점 시계방향 정규화, `angle_deg` 부호 규약 통일(화면 y-down 시계방향 `+`).
  - `_color_delta_e_lab`: CIE Lab $\Delta E_{76}$ 색차 (임계 `25.0`).
  - `_re_recognize_tilted_segments`: `|angle| >= 2.2°` 또는 저신뢰(`score < 0.92`) 또는 라틴 악센트 오타(`[\u00C0-\u024F]`) 라인을 `48px` 타겟 Bicubic 역회전 워핑 + Unsharp Mask 후 `engine.text_recognizer` 직접 재인식.
  - `_group_lines_to_clusters`: 로컬 회전 좌표계 `(u, v)` 정렬, 크기비율 `>= 1.6x` / Lab `ΔE > 25` / KPI 전환 시 하드 분리, `contain_u >= 0.85` 짧은 줄(`진입`, `(광역시 최초)`, `1.85배 초과`) 문단 병합 보장.
  - `extract_text_layers`: 폭 가중 중앙값 각도 + `2.2°` 스냅(`<= 45°`) + 타일 단위 각도 동기화 + 역회전 `(cx, cy, w_unrot, h_unrot)` 계산.
- `pptx_builder.py`:
  - `_add_textbox`: 회전 임계 `2.2°` 통일, 정렬(`left`/`center`/`right`)별 회전 축 $\vec{u}$ 패딩 중심 보정, `tx_box.rotation = float(rotation_deg)` 적용 (`|rotation_deg| < 2.2°`는 기존과 100% 동일).
- `korean_postcorrect.py`:
  - 기울기 빈발 오타 보정 규칙 추가(`부산장역시→부산광역시`, `소명 고험험→소멸 고위험`, `소필위험→소멸위험`, `기초지세→기초지자체`, `안구(→인구(`, `아성 인구→여성 인구` 등 문맥 가드 포함).

### 2.5 Dev 5: `src/magic_layer.py`, `src/pipeline.py`, `app.py`, `static/index.html` (기존, 배타적 소유)
- `magic_layer.py`: `separate_slide_layers(..., engine_mode="v7")` 기본값 전환, `v7` 경로에서 `v7_graph_engine` → `v7_object_extractor` → `v7_bg_restorer` 배선(공용 모델 DI, `texts` 역전파), `v6`/`v5` 100% 무변경 보존, 예외 시 `v6` 안전 폴백(`V7_STRICT=1` 시 예외 노출).
- `pipeline.py`: `engine_mode: str = "v7"` 파라미터 및 `--engine-mode` CLI 추가, `layer_res.get("texts")` 수신 반영.
- `app.py` & `static/index.html`: `engine_mode` API/UI 드롭다운(`v7 (3-Layer 정밀 분리)` / `v6 (다크 인포그래픽)` / `v5 (클래식)`) 및 `v7.0` 배지 갱신.
