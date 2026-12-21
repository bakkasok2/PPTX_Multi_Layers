# PPTX Multi Layers v6.0 — Universal Slide Understanding Graph (USUG) 통합 설계서

## 1. 핵심 설계 철학 (개별 패치 종결 → 전역 구조 이해 우선)
- 기존 v5.x의 텍스트 앵커 국소 스냅 및 테마별 조건 패치(`bg_L < 48` 임시 분기)를 종결하고, **슬라이드 전체를 먼저 읽는 3단계 범용 엔진(Stage 0 → Stage 1 → Stage 2)**을 구축한다.
- **기존 3대 테마 회귀 0% 원칙**: `src/scene_graph.py`는 **Read-Only 동결**하며, Book 테마(`book_legacy`)와 3D 원목/스튜디오 디오라마(`scene_3d_legacy`)는 기존 검증 경로로 직행한다. 모든 다크 인포그래픽·평면 편집형·다단 비교 패널·원형 네트워크·연속 파이프·하이브리드 슬라이드는 `universal_v6`가 전면 주도한다.

---

## 2. 모듈별 고정 인터페이스 계약 (Interface Lock)

### 2.1 `src/global_scene_model.py` (Dev 1 소유)
```python
@dataclass
class GlobalSceneContext:
    # 픽셀 맵 (메모리 공유)
    illum_lab: np.ndarray          # (H, W, 3) float32 IRLS 저주파 조명장 I_LF
    de_bg_map: np.ndarray          # (H, W) float32 조명 불변 색차 ΔE_bg
    dl_bg_map: np.ndarray          # (H, W) float32 조명 불변 명도차 ΔL_bg
    bg_support_mask: np.ndarray    # (H, W) bool 강건 배경 지지집합 M_bg
    page_frame_mask: np.ndarray    # (H, W) uint8 외곽 장식 테두리 (L0 귀속)
    decor_line_mask: np.ndarray    # (H, W) uint8 내부 구분선/밑줄 (L0 귀속)
    noise_floor_de: float          # 동적 배경 노이즈 플로어 τ_noise

    # 직렬화 메타
    scene_profile: str             # flat_editorial | dark_infographic | book_spread | diorama_3d | hybrid_panel
    profile_scores: dict[str, float]
    feature_vector: dict[str, float]   # 9차원 [0, 1] 연속 특징량
    capabilities: dict[str, Any]       # allow_ambient_desk_props, has_cast_shadow, bg_dilate_radius_px, is_smooth_bg, is_dark_bg
    bg_median_lab: list[float]         # [L, a, b]
    page_frame_bbox: list[int] | None
    decorative_lines: list[dict[str, Any]]

    def to_meta_dict(self) -> dict[str, Any]: ...

def analyze_global_scene(
    img_rgb: np.ndarray,
    solid_text_mask: np.ndarray | None = None,
    wm_mask: np.ndarray | None = None,
    *,
    isnet_prob: np.ndarray | None = None,
) -> GlobalSceneContext: ...
```

### 2.2 `src/slide_reader.py` (Dev 2 소유)
```python
def analyze_slide(
    img_rgb: np.ndarray,
    texts: list[dict[str, Any]],
    solid_text_mask: np.ndarray,
    *,
    wm_mask: np.ndarray | None = None,
    fastsam_raw: list[tuple[np.ndarray, float]] | None = None,
    isnet_prob: np.ndarray | None = None,
    engine_mode: str = "auto",   # "auto" | "v5" | "v6"
) -> dict[str, Any]:
    """
    반환 딕셔너리 (slide_understanding):
    {
      "version": "6.0",
      "image_size": [W, H],
      "routing_mode": "book_legacy" | "scene_3d_legacy" | "universal_v6",
      "theme_family": str,
      "layout_archetype": "network_hub" | "multi_panel" | "framed_showcase" | "pipeline_flow" | "infographic_grid" | "freeform",
      "global_ctx": GlobalSceneContext,      # 인메모리 객체 (JSON 저장 시 제외)
      "global_profile": dict[str, Any],      # global_ctx.to_meta_dict()
      "regions": [
        {
          "id": str,
          "kind": "EMBEDDED_PANEL" | "CONTAINER_CARD" | "GRAPHIC_ASSEMBLY",
          "subtype": "diagram_panel" | "solid" | "framed" | "glass" | "ribbon" | "bubble" | "single_prop" | "continuous_pipe" | "hub_spoke_network",
          "layer_tier": "ui_tile_3d" | "diorama_prop" | "content_card" | "diagram_icon" | "ui_glass_bar" | "ui_ribbon" | "ui_speech_bubble",
          "layer_level": int,                # 2 or 3
          "z_level": float,
          "bbox": [x, y, w, h],
          "mask": np.ndarray,                # (H, W) uint8 (JSON 저장 시 제외)
          "extraction_strategy": "rect_panel" | "rect_frame" | "cc_network" | "cc_pipe" | "birefnet_prop" | "smooth_plaque",
          "material_hint": "smooth_dark_card" | "smooth_metallic" | "smooth_solid" | "connected_diagram" | "frosted_glass" | "textured_3d",
          "text_indices": list[int],
          "sub_hubs": list[dict[str, Any]],  # hub_spoke_network의 원형 허브 마스크/bbox 목록
          "is_dark_framed": bool,
          "keep_thin": bool,
        }
      ],
      "relations": list[dict[str, Any]],
      "text_bindings": list[dict[str, Any]], # {text_index, ownership_mode: HOSTED_IN_CARD|HOSTED_IN_PANEL|HOSTED_IN_HUB|BARE_ON_BG, host_region_id}
      "bg_inpaint_policy": {
        "dilation_px": int,
        "text_dilation_px": int,
        "directional_shadow": bool,
        "preserve_bg_decor": bool,
        "anti_white_bleed": bool,
      }
    }
    """
```

### 2.3 `src/text_eraser.py` & `src/universal_extractor.py` (Dev 3 소유)
- `src/text_eraser.py`:
  - `profile_surface_material(roi_rgb, txt_b, obj_b, material_hint="auto") -> dict[str, Any]` (7대 재질 분류: `connected_diagram`, `frosted_glass`, `smooth_dark_card`, `smooth_metallic`, `smooth_solid`, `paper_banner`, `textured_3d`)
  - `erase_text_on_layer(...)` 기존 시그니처 100% 하위 호환 유지 + 7대 재질 자동 라우팅 + `M_border_lock` + `smooth_*`/`frosted_glass`/`connected_diagram`에서 LaMa 전면 금지!
  - `erase_text_residual_on_bg(..., prefer_optical: bool = False)` 추가.
- `src/universal_extractor.py`:
  ```python
  def extract_universal_layers(
      img_rgb: np.ndarray,
      understanding: dict[str, Any],
      texts: list[dict[str, Any]],
      solid_text_mask: np.ndarray,
      wm_mask: np.ndarray,
      isnet_prob: np.ndarray | None,
      fastsam_raw: list[tuple[np.ndarray, float]],
  ) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
      """
      반환: (final_items, clean_bg_rgb, qa_report)
      - final_items: magic_layer.py Step 6(RGBA 저장 & Z-order 발번)과 100% 호환되는 딕셔너리 리스트
      - clean_bg_rgb: Pre-Isolated Bright-Neighbor + M_bg_decor 보호 + Gate (b) White-Bleed 0% 배경 RGB
      - qa_report: 4대 품질 게이트(a: 잔상, b: 번짐, c: 테두리/에지, d: 가짜패치 차단) 계측 리포트
      """
  ```

### 2.4 `src/magic_layer.py`, `src/pipeline.py`, `tests/test_v6_regression.py` (Dev 4 소유 — Dev 1~3 완료 후 통합)
- `magic_layer.py::separate_slide_layers(..., engine_mode: str = "auto")`:
  - Step 2 직후 `slide_reader.analyze_slide(...)` 호출.
  - `routing_mode == "universal_v6"` → `universal_extractor.extract_universal_layers(...)` 실행 후 공통 Step 6(RGBA 저장·Z-order 발번)으로 합류.
  - `routing_mode in ("book_legacy", "scene_3d_legacy")` → 기존 검증 경로 100% 무변경 실행.
