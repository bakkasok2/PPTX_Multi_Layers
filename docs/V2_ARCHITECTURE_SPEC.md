# PPTX Magic Layer v2.0 최종 아키텍처 및 인터페이스 명세서 (확정본)

본 문서는 지휘자 + 시각 구조 분석가 + 개발자 3명 + 영역별 전담 검수자 4명(총 9명)의 v2.0 재설계 회의 합의 결과이다.

---

## 1. 핵심 설계 원칙: Top-Down 역순 박리 (`L4 → L3 → L2 → L1 → L0`)
- **배경(L0) 순수화**: 순수 바닥 색상/그라데이션/재질 무늬(리넨 천, 나무 책상, 녹색 벽면 등) 및 전역 환경 그림자만 남기고, 모든 물리 소품·책·카드·아이콘·접촉 그림자·텍스트·워터마크를 100% 제거한다.
- **개체(L1~L3) 비중복·의미 통합**:
  - v1 Track A의 색상 Flood-fill 중복 사각형 생성을 **전면 폐기**한다.
  - 동일 계층 개체 간 Mask IoU > 0.25 중복 0건.
  - 복합 소품 1개체 통합: **회중시계(본체+뚜껑+체인) = 1개체**, **나뭇가지(잎+열매+갈색 줄기) = 1개체**, **펼친 책 = 1개체**, **화분(화분+식물) = 1개체**, **한반도 나무지도+깃발 = 1개체**.
  - 역순 박리 순서: `L4(텍스트 확정)` → `L3(전경 소품 분리 & 원본에서 제거 → C_no_L3)` → `L2(C_no_L3에서 카드/배너 & 손그림 도식/아이콘 분리 & 제거 → C_clean_L1)` → `L1(C_clean_L1에서 대형 베이스 단 1개 분리)` → `L0(전체 합집합 마스크 제거 + 텍스처 기반 순수 배경 복원)`.
- **스마트 서체 정책 (`font_mode="auto"` 기본값)**:
  - **슬라이드 제목 (`role="title"`)**: 무조건 **`Malgun Gothic` Bold (`C:\Windows\Fonts\malgunbd.ttf`, `bold=True`)**.
  - **일반 텍스트**: `src/font_classifier.py`로 글꼴 시각 스타일 분류 → 고딕/산세리프 유사 시 **`Malgun Gothic`**, 명조/세리프 시 **눈누 `maruburi` (마루부리)**, 손글씨/감성체 시 **눈누 손글씨 무료 서체**, 둥근/장식 디스플레이 시 **눈누 `gmarketsans`/`paperlogy`** 자동 설치·적용.
  - 각 텍스트박스의 최종 결정된 **실제 TTF 파일**로 PIL 이진 탐색 크기 보정 (Oversize 및 PowerPoint 강제 줄바꿈 0건).

---

## 2. 모듈별 확정 인터페이스

### [개발자 3] `src/font_classifier.py` (신규), `src/font_manager.py`, `src/text_ocr.py`, `src/font_calibrator.py`
- `font_manager.py`:
  - `get_system_malgun_font(bold: bool = False) -> dict` (`family_name="Malgun Gothic"`, `ttf_path="C:\\Windows\\Fonts\\malgunbd.ttf"` 또는 `malgun.ttf`).
  - 눈누 프리셋에 명조(`maruburi`), 손글씨(`leeseoyun` 또는 검증된 눈누 손글씨 무료 서체), 둥근/디스플레이(`gmarketsans`, `paperlogy`, `suite`) 완비 및 자동 설치 보장.
- `font_classifier.py`:
  - `classify_text_style(ink_mask: np.ndarray, ink_h: float, is_title: bool, stroke_ratio: float) -> dict`
  - 반환: `{"role": "title"|"heading"|"body"|"label"|"caption", "detected_style": "gothic"|"serif"|"handwriting"|"display", "font_source": "system"|"noonnu", "font_id": str, "font_name": str, "ttf_path": str, "bold": bool, "font_reason": str}`
- `text_ocr.py`:
  - `extract_text_layers(image_path: str, slide_width_in: float, slide_height_in: float, font_ttf_path: str | None = None, font_family_name: str | None = None, output_mask_path: str | None = None, font_mode: str = "auto", force_font_id: str | None = None) -> dict`
  - **4중 과잉 병합 차단 가드**: `gap_y <= 0.62 * h_ref`, Align-Lock(`min(left_diff, center_diff)` 제한 + 기존 정렬축 잠금), 폭 급변 가드, 크기 비율 `0.83 ~ 1.20` (카드 소제목 vs 본문 분리).
  - **비텍스트 잡음 제거**: `NotebookLM` 워터마크, 시계 다이얼 숫자(코너 소형 숫자), 미니어처 소품 글자 등 텍스트 레이어 제외.
  - **2-Tier `output_mask_path`**: 인페인팅용 마스크는 저신뢰도(`score >= 0.25`) 작은 글자·영문·워터마크까지 100% 포함 + 줄 단위 팽창.
  - `texts[]` 확장 필드 (기존 필드 100% 유지):
    - `is_title`, `role`, `detected_style`, `font_source`, `font_id`, `font_name`, `font_reason`, `bold`, `rotation_deg`, `lines[]`.

### [개발자 2] `src/magic_layer.py` (v2 전면 개편)
- `separate_slide_layers(image_path: str, texts: list[dict], text_mask_path: str | None, output_dir: str, slide_index: int = 1) -> dict`
- **필수 생성 산출물 (`output_dir/`)**:
  - `background.png`: 순수 배경 RGB PNG (원본 해상도 1:1)
  - `bg_removal_mask.png`: 배경 복원에 사용된 통합 제거 마스크 PNG (검수자 1 정량 검증용)
  - `bg_meta.json`: `{"bg_type": "solid"|"gradient"|"single_texture"|"split_texture"|"scene_3d", "mask_area_ratio": float, "strategy": str}`
  - `objects/obj_001.png` ~ `obj_NNN.png`: Tight-cropped RGBA 투명 PNG (`width == bbox[2]`, `height == bbox[3]`)
- **계층 필드 및 Z-order 구간 (`objects[]` 확장, 기존 필드 100% 하위 호환)**:
  - `layer_level`: `1` (`base_surface`, `z_index` 10~29) / `2` (`content_card` 또는 `diagram_icon`, `z_index` 30~69) / `3` (`foreground_prop`, `z_index` 70~99)
  - `layer_tier`: `"base_surface" | "content_card" | "diagram_icon" | "foreground_prop"`
  - `parent_id`: `str | None` (L2 개체가 L1 베이스 위에 있으면 `"obj_001"` 등 기록)
  - `id`, `label`, `image_path`, `bbox`(`[x, y, w, h]`), `z_index`, `has_text_removed`.
- **핵심 기술 요건**:
  1. 코너 필터 폐기 + `IS-Net ONNX` (`models/isnet-general-use.onnx`) + `FastSAM-s` 하이브리드.
  2. 회중시계 통합(`binary_fill_holes` 본체 + 뚜껑 + 체인 연결 = 1개체) & 나뭇가지 통합(잎 + 열매 + 사선 리지/색차 줄기 추적 = 1개체).
  3. 책 내부 카드/배너(4변 에지 + Solid Text Mask + 2-Pass 잔상 검증) & 손그림 도식/아이콘(로컬 종이 배경 차분 → Stroke-Only 투명 PNG).
  4. 책(L1) 단 1개 추출(상단 배경 띠 0px, 내부 L2/L3/L4 100% 인페인팅 제거).
  5. 배경(L0) 2분할 바닥(리넨 천↔나무 책상) 경계선 자동 피팅 + 실제 외곽 바닥 패치 Prior 합성 + 이음새/소품 자리 LaMa 정밀 블렌딩(회색 얼룩 0%).

### [개발자 1] `src/pptx_builder.py`, `src/pipeline.py`, `app.py`, `static/index.html`
- `pipeline.py`:
  - `run_pipeline(..., font_mode: str = "auto", font_id: str | None = None, slide_indices: list[int] | None = None)` — CLI `--slides "1,2,6,8,11"` 비연속 목록 및 `"1-3"` 범위 모두 지원!
- `pptx_builder.py`:
  - `build_pptx_from_layers(..., font_override: str | None = None)` — `font_override is None`일 때 텍스트박스별 `font_name`과 `bold`를 **독립 적용** (`a:latin/a:ea/a:cs/a:sym` 4종 XML 주입).
  - 개체 정렬: `(tier_rank, z_index, -area, id)`로 L1 → L2 → L3 → L4 계층 엄격 보장.
- `app.py` & `static/index.html`:
  - 기본 `font_mode="auto"` (자동 서체 매칭) + 필요 시 특정 눈누 서체 전체 통일 옵션.
  - 캔버스 상단 원클릭 단독 검수 프리셋 바: `[전체 합성] [배경 단독] [개체 단독] [텍스트 단독] [원본 대조]`.
  - 텍스트 인스펙터: 자동 매칭 서체 근거 배지(`제목 → 맑은 고딕 Bold`, `고딕 유사 → 맑은 고딕`, `명조 → 마루부리`) 및 텍스트별 개별 서체/Bold 변경 + 내보내기 반영.
  - 개체 인스펙터: 계층 배지(`[베이스]` / `[카드·배너]` / `[도식·아이콘]` / `[전경 소품]`) 표시.

---

## 3. 4인 전담 검수자 최종 통과 게이트 (전원 PASS 필수)
1. **검수자 1 (`qa_background`)**: `BG-01~06` Zero-Tolerance (개체/시계/줄기 잔존 0, 텍스트/워터마크 0, 회색 얼룩 ΔE 통과, seam 0, 텍스처 자연성, 육안 거부권 통과).
2. **검수자 2 (`qa_objects`)**: `A~F` 6대 기준 (동일 계층 Mask IoU < 0.02 중복 0, 시계+체인 1개체, 나뭇가지+잎+줄기 1개체, 펼친 책 1개체 + 상단 배경 띠 0, 내부 텍스트 잔상 0, 알파 테두리/할로 0, 육안 체커보드 검수 통과).
3. **검수자 3 (`qa_text_font`)**: 슬라이드 제목 100% `Malgun Gothic Bold`, 고딕 본문 `Malgun Gothic` + 비고딕 눈누 유사서체 자동 매칭, 과잉 병합 0건, Oversize/강제 줄바꿈 0건, PowerPoint COM 실제 렌더링 비교 통과.
4. **검수자 4 (`qa_functional`)**: **셋 A(`The_2026_Regional_Pivot.pptx` 1,2,6,8,11번) + 셋 B(`▶2026_Regional_Survival_Master_Plan.pptx` 1,2번)** 교차 E2E, 혼합 서체 XML 무결성, 눈누/맑은고딕 OS 검증, FastAPI/웹 UI 회귀 검증 전항목 PASS.
