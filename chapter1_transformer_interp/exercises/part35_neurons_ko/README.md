# 뉴런을 읽기 (v2.2) — 한국어 교재 (6권 체제)

**핵심 질문:** Goodfire가 주장하는 네이티브 뉴런 기저는 어디까지 실재하고, 어떤 조건(모델·크기·층·분모·정밀도·통제군·평가 지표)에서 깨지는가?  
**장기 목표 연결:** 신뢰할 수 있는 단일 지속 페르소나 로맨틱 AI 파트너 **Snowflake**를 설계·검증할 때, 기계적 해석가능성(네이티브 뉴런 · SAE · 선형 프로브)으로 무엇을 믿고 어디서 멈춰야 하는지 판정한다.

- 설계 헌장·Tutor 규칙: [`DESIGN/direction.md`](DESIGN/direction.md)
- 결정·문헌·비용 기록: [`HISTORY.md`](HISTORY.md)
- 1페이지 선형대수 다리(LADR 4e Ch. 6): [`APPENDIX_LADR_Ch6.md`](APPENDIX_LADR_Ch6.md)
- 스포일러 방지 예측 워크북: [`workbooks/README.md`](workbooks/README.md) (`01_workbook.md` ~ `06_workbook.md`)
- 기억 카드 (완료 판정 직후에만 열기): [`workbooks/cards/README.md`](workbooks/cards/README.md) (`01_card.md` ~ `06_card.md`)
- Claude v1 초판 원본 보존 및 정오표: [`archive_v1/`](archive_v1/) · [`archive_v1/README_ERRATUM.md`](archive_v1/README_ERRATUM.md)

## 실제 학습 진도 (2026-12-22 사용자 확인 기준)

- **①권 (`01_뉴런_해부.ipynb`):** 본문 학습 완료 · 졸업 점검 미완.
- **②권 (`02_상대_이론_superposition.ipynb`):** §1–§3 학습 완료 · §2/§3 점검 미완 · **§4–§6 미시작** *(②권 끝 보완 메모는 §4–§6 이후에 읽으세요)*.
- **③–⑥권:** 검수 수정 완료, 대응 워크북 예측 칸부터 시작하세요.

## 권 구성

| 권 | 노트북 | 워크북 (예측) | 기억 카드 (완료 후) | 주 모델 · 실험 범위 |
|---|---|---|---|---|
| ① | [`01_뉴런_해부.ipynb`](01_뉴런_해부.ipynb) | [`01_workbook.md`](workbooks/01_workbook.md) | [`01_card.md`](workbooks/cards/01_card.md) | `Qwen3-0.6B-Base` (원본 보존 + 보완 메모) |
| ② | [`02_상대_이론_superposition.ipynb`](02_상대_이론_superposition.ipynb) | [`02_workbook.md`](workbooks/02_workbook.md) | [`02_card.md`](workbooks/cards/02_card.md) | 장난감 모델 (원본 보존 + `SwiGLU/ReGLU` 및 다중 시드 Rosetta 재현 실험) |
| ③ | [`03_조금만_남겨도_되나.ipynb`](03_조금만_남겨도_되나.ipynb) | [`03_workbook.md`](workbooks/03_workbook.md) | [`03_card.md`](workbooks/cards/03_card.md) | `Qwen3-0.6B/1.7B/4B(-Base)` + `Qwen1.5-MoE-A2.7B` (pos-0, 손실·KL 스케일링, 회전, MoE, `\|SiLU\|` CATS vs 부호 50% × `FLAP/MaskedFold`, `bf16/fp32`, 라이브 셀) |
| ④ | [`04_설명이_질_수_있나.ipynb`](04_설명이_질_수_있나.ipynb) | [`04_workbook.md`](workbooks/04_workbook.md) | [`04_card.md`](workbooks/cards/04_card.md) | `Qwen3-4B` L18 + 백지 Gemini(`flash_lite/flash/pro`) vs Claude v1 (단/장문맥 검정, 문맥 정의 통제군 & 무문맥 규칙, 2×2 표·$\kappa$, `fp32 + no-op`, 라이브 셀) |
| ⑤ | [`05_회로_출력기저_SAE비교.ipynb`](05_회로_출력기저_SAE비교.ipynb) | [`05_workbook.md`](workbooks/05_workbook.md) | [`05_card.md`](workbooks/cards/05_card.md) | `Llama-3.1-8B-Instruct` + `Goodfire/Llama-3.1-8B-Instruct-SAE-l19` (`J-share` 영분포, 전층 `fp32` `RelP` `KL`·`\|Δld\|`, 마지막 토큰 `LayerNec` 오라클, 소문자 동음이의어, 200분할 아첨, 라이브 셀) |
| ⑥ | [`06_안전성응용_Snowflake.ipynb`](06_안전성응용_Snowflake.ipynb) | [`06_workbook.md`](workbooks/06_workbook.md) | [`06_card.md`](workbooks/cards/06_card.md) | `Qwen3` 6종 + `Llama-3.1-8B` Base/Instruct (크기×튜닝×전층 격자, `ROLE` 분할, 답 위치 양성 대조군, 이중 해리, 단일 행렬 LoRA 다중 대조군, 전 토큰 3시드 벌점, 라이브 셀) |

## Tutor 규칙 (모든 권·워크북 공통)

1. 사용자가 먼저 낸 아이디어·의심은 원문 인용과 함께 `(User 아이디어)` / `(User 의심)`으로 기록하고, 에이전트의 기술 확장은 `(구체화: Gemini Neon)`으로 구분한다.
2. 챕터 완료 판정 기준은 **주장의 범위 · 근거 · 한계 · 반증조건** 4요소 파악 완료다.
3. 기억 대상은 **결론을 바꾸거나 주장을 깨뜨리는 전제·범위 조건과 수치 간 관계**이며, 구체 수치·구현 세부는 비기억 대상(판정에서 묻지 않음)이다. 기억 카드는 반드시 완료 판정 직후 `workbooks/cards/`에서 연다.
4. 각 노트북을 열기 전에 대응 `workbooks/0X_workbook.md`의 예측 칸을 먼저 채운다.

## 실행 환경 및 주요 폴더

- 로컬 CUDA 가상환경: 워크스페이스 루트의 `.venv_neurons/` (`torch+cu128`, `transformers`, `sae-lens`, `peft`, `igraph`, `leidenalg`)
- 재현 스크립트: `scripts/` (`run_book3_v21_local.py`, `run_book3_v22_cats_local.py`, `run_book6_qwen_transfer_local.py`, `run_book4_v21_prep.py`, `run_book4_v22_context_audit.py`, `eval_book4_audit_v22.py`, `run_v21_vast.py`, `run_v22_vast.py`, `patch_books12_v21.py`, `build_book3_nb.py` ~ `build_book6_nb.py`)
- 공용 모듈: `neuron_lab.py`, `toy_lab.py`
- 교차 계열 블라인드 캐시: `llm_cache/gemini_audit/`, `llm_cache/commitments/`, `llm_cache/controls/`, `llm_cache/descriptions/` (기존 Claude v1 `llm_cache/04_*.json` 보존)
- 실측 결과: `results/*.json` (모든 v2/v2.1 JSON에 `_meta` 포함; KL·코사인·귀인·AUROC `float32` 계산)
- 이전 Claude 작업 기록 아카이브: 워크스페이스 루트 `vast_archive/` (git 밖 보관)
