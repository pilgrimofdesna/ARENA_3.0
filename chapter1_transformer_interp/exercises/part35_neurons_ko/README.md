# 뉴런을 읽기 (v2) — 한국어 교재 (6권 체제)

**핵심 질문:** Goodfire가 주장하는 네이티브 뉴런 기저는 어디까지 실재하고, 어떤 조건(모델·분모·정밀도·통제군·기저 위치·운영점)에서 깨지는가?  
**장기 목표 연결:** 신뢰할 수 있는 단일 지속 페르소나 로맨틱 AI 파트너 **Snowflake**를 설계·검증할 때, 기계적 해석가능성(네이티브 뉴런 · SAE · 선형 프로브)으로 무엇을 믿고 어디서 멈춰야 하는지 판정한다.

- 설계 헌장·Tutor 규칙: [`DESIGN/direction.md`](DESIGN/direction.md)
- 결정·문헌·비용 기록: [`HISTORY.md`](HISTORY.md)
- 1페이지 선형대수 다리(LADR 4e Ch. 6): [`APPENDIX_LADR_Ch6.md`](APPENDIX_LADR_Ch6.md)
- 스포일러 방지 예측 워크북: [`workbooks/README.md`](workbooks/README.md) (`01_workbook.md` ~ `06_workbook.md`)
- Claude v1 초판 원본 보존: [`archive_v1/`](archive_v1/) 및 `results/01..05*.json` 기존 파일 보존

## 권 구성 (v2)

| 권 | 노트북 | 워크북 | 주 모델 · 실험 | 핵심 내용 |
|---|---|---|---|---|
| ① | [`01_뉴런_해부.ipynb`](01_뉴런_해부.ipynb) | [`01_workbook.md`](workbooks/01_workbook.md) | `Qwen3-0.6B-Base` (원본 + v2 보완 메모) | 활성($a$), 극($\pm$), SwiGLU 사분면, `cities` 기준선 |
| ② | [`02_상대_이론_superposition.ipynb`](02_상대_이론_superposition.ipynb) | [`02_workbook.md`](workbooks/02_workbook.md) | 장난감 모델 (원본 + v2 `SwiGLU/ReGLU` & Rosetta 코드 셀) | superposition, 게이트 누설($Q_3/Q_4$), 극화 스케일링 |
| ③ | [`03_조금만_남겨도_되나.ipynb`](03_조금만_남겨도_되나.ipynb) | [`03_workbook.md`](workbooks/03_workbook.md) | `Qwen3-0.6B` / `4B` (로컬 RTX 5070 Ti) + `Qwen1.5-MoE-A2.7B` (Vast) | pos-0 함정, 밀집 스케일링 역설, MoE 공유 전문가 분모·k-means, `CATS+MaskedFold`, `bf16` 가짜 0 |
| ④ | [`04_설명이_질_수_있나.ipynb`](04_설명이_질_수_있나.ipynb) | [`04_workbook.md`](workbooks/04_workbook.md) | `Qwen3-4B` L18 + 백지 Gemini(`flash_lite/flash/pro`) vs Claude v1 | 사전약정 SHA-256 해시 잠금 5+5, 침묵 사례, `C0/C2b/C4` & Rogan–Gladen, 교차 계열 `κ`, Task D `float32` KL 복구율 $R$ |
| ⑤ | [`05_회로_출력기저_SAE비교.ipynb`](05_회로_출력기저_SAE비교.ipynb) | [`05_workbook.md`](workbooks/05_workbook.md) | `Llama-3.1-8B-Instruct` + `Goodfire/Llama-3.1-8B-Instruct-SAE-l19` (Vast) | J-lens & `J-share`, `RelP` Half-Rule(100× 폭발 버그), `post_act` vs `mlp_out`, 커뮤니티(0/60 상한), 동일 예산 SAE 맞대결 |
| ⑥ | [`06_안전성응용_Snowflake.ipynb`](06_안전성응용_Snowflake.ipynb) | [`06_workbook.md`](workbooks/06_workbook.md) | `Llama-3.1-8B-Instruct` + `peft` LoRA (Vast) | 역할극 정직 복구(양성 조작·묶음 null), 제로샷 vs 지도 프로브, `W_down` 조향 착시, LoRA 숨은 트리거 감사 반례, `reliance` 셰이핑, **Snowflake 체크리스트 & 최종 초록 다시 쓰기** |

## Tutor 규칙 (모든 권·워크북 공통)

1. User가 먼저 낸 아이디어·의심은 `(User 아이디어)` / `(User 의심)`으로 정확히 기록한다.
2. 챕터 완료 판정 기준은 **주장의 범위 · 근거 · 한계 · 반증조건** 4요소 파악 완료다.
3. 기억 대상은 **결론을 바꾸거나 주장을 깨뜨리는 전제·범위 조건과 수치 간 관계**이며, 구체 수치·구현 세부는 비기억 대상(판정에서 묻지 않음)이다.
4. 각 노트북을 열기 전에 대응 `workbooks/0X_workbook.md`의 예측 칸을 먼저 채운다.

## 실행 환경 및 주요 폴더

- 로컬 CUDA 가상환경: `/home/pilgr/ai_workspace/learning_mechinterp/.venv_neurons` (`torch+cu128`, `transformers`, `sae-lens`, `peft`, `igraph`, `leidenalg`)
- 재현 스크립트: `scripts/run_book3_local.py`, `scripts/run_moe_sparsity_vast.py`, `scripts/run_book4_prep_local.py`, `scripts/run_book4_eval_local.py`, `scripts/run_book56_llama_vast.py`, `scripts/build_book3_nb.py` ~ `build_book6_nb.py`
- 모듈: `neuron_lab.py` (v2 확장 포함), `toy_lab.py` (v2 확장 포함)
- 교차 계열 블라인드 캐시: `llm_cache/gemini_audit/`, `llm_cache/commitments/`, `llm_cache/controls/`, `llm_cache/descriptions/` (기존 Claude v1 `llm_cache/04_*.json` 보존)
- 실측 결과: `results/*.json` (모든 v2 JSON에 `_meta` 포함; 손실·KL·코사인·귀인·AUROC `float32` 계산)
- 이전 Claude 작업 기록 아카이브: `/home/pilgr/ai_workspace/learning_mechinterp/vast_archive/`
