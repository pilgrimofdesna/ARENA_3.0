# 뉴런을 읽기 (v2.2) — 한국어 교재 (6권 체제)

**핵심 질문:** Goodfire가 주장하는 네이티브 뉴런 기저는 어디까지 실재하고, 어떤 조건(모델·크기·층·분모·정밀도·통제군·평가 지표)에서 깨지는가?  
**장기 목표 연결:** 신뢰할 수 있는 단일 지속 페르소나 로맨틱 AI 파트너 **Snowflake**를 설계·검증할 때, 기계적 해석가능성(네이티브 뉴런 · SAE · 선형 프로브)으로 무엇을 믿고 어디서 멈춰야 하는지 판정한다.

> **현재 판 안내:** ③–⑥은 v2.2.1을 고쳐 쓴 판입니다(2026-12-22에 Claude가 고치고, 12-23에 Gemini Carbon의 검수를 반영). 무엇을 왜 바꾸었는지, 어떻게 되돌리는지는 [`FEEDBACK_CHANGES.md`](FEEDBACK_CHANGES.md)에 있습니다(영문, 결과 숫자 없음). 근거가 된 숫자와 인용은 [`FEEDBACK_DETAILS_SPOILERS.md`](FEEDBACK_DETAILS_SPOILERS.md)에 있고, 그 권을 끝낸 뒤에 해당 부분만 엽니다.
> - **여는 곳:** ③–⑥의 결과와 "읽는 법"은 접혀 있고, JupyterLab이나 VS Code에서 제목을 누르면 열립니다. GitHub의 notebook 화면은 접는 표시를 지워 버려서, 거기서는 결과 대신 안내 한 줄만 보이게 해 두었습니다. 워크북과 답안(`.md`)은 GitHub에서도 접힌 채로 읽을 수 있습니다.
> - **확장 절:** 건너뛰어도 다음 권으로 이어집니다. 다만 Snowflake 목표에는 ⑥의 §6(숨은 방아쇠)과 §7(감시 방향에 벌점)이 바로 이어지므로 함께 보기를 권합니다. ③의 §5–§7은 전문가 혼합 모델, gate로 뉴런을 골라 끄기, 낮은 정밀도를 다룰 때 돌아와도 됩니다.

- 설계 헌장·Tutor 규칙: [`DESIGN/direction.md`](DESIGN/direction.md)
- 결정·문헌·비용 기록: [`HISTORY.md`](HISTORY.md)
- 1페이지 선형대수 다리(LADR 4e Ch. 6): [`APPENDIX_LADR_Ch6.md`](APPENDIX_LADR_Ch6.md)
- 스포일러 방지 예측 워크북: [`workbooks/README.md`](workbooks/README.md) (`01_workbook.md` ~ `06_workbook.md`)
- 기억 카드 (완료 판정 직후에만 열기): [`workbooks/cards/README.md`](workbooks/cards/README.md) (`01_card.md` ~ `06_card.md`)
- 워크북 답안 (③–⑥, 그 절을 다 적은 뒤에 열기): `workbooks/answers/` (`03_answers.md` ~ `06_answers.md`, 빈칸의 기준 구현 `code_03.py` ~ `code_06.py`)
- Claude v1 초판 원본 보존 및 정오표: [`archive_v1/`](archive_v1/) · [`archive_v1/README_ERRATUM.md`](archive_v1/README_ERRATUM.md)

## 실제 학습 진도 (2026-12-22 사용자 확인 기준)

- **①권 (`01_뉴런_해부.ipynb`):** 본문 학습 완료 · 졸업 점검 미완.
- **②권 (`02_상대_이론_superposition.ipynb`):** §1–§3 학습 완료 · §2/§3 점검 미완 · **§4–§6 미시작** *(②권 끝 보완 메모는 §4–§6 이후에 읽으세요)*.
- **③–⑥권:** 아직 시작하지 않음. 권마다 핵심 절과 확장 절이 나뉘어 있으니, 절마다 워크북의 확인 질문부터 시작하세요.

## 권 구성

| 권 | 노트북 | 워크북 (예측) | 기억 카드 (완료 후) | 주 모델 · 실험 범위 |
|---|---|---|---|---|
| ① | [`01_뉴런_해부.ipynb`](01_뉴런_해부.ipynb) | [`01_workbook.md`](workbooks/01_workbook.md) | [`01_card.md`](workbooks/cards/01_card.md) | `Qwen3-0.6B-Base` (원본 보존 + 보완 메모) |
| ② | [`02_상대_이론_superposition.ipynb`](02_상대_이론_superposition.ipynb) | [`02_workbook.md`](workbooks/02_workbook.md) | [`02_card.md`](workbooks/cards/02_card.md) | 장난감 모델 (원본 보존 + `SwiGLU/ReGLU` 및 다중 시드 Rosetta 재현 실험) |
| ③ | [`03_조금만_남겨도_되나.ipynb`](03_조금만_남겨도_되나.ipynb) | [`03_workbook.md`](workbooks/03_workbook.md) | [`03_card.md`](workbooks/cards/03_card.md) | 센 뉴런만 남기면 얼마나 잃는가. `Qwen3` 0.6B/1.7B/4B. 핵심 §1–§4(무작위 대조, 모델 크기, 끈 자리에 넣는 값, 돌린 축), 확장 §5–§7(전문가 혼합 모델 `Qwen1.5-MoE`, 어느 절반을 끄는가, 정밀도) |
| ④ | [`04_설명이_질_수_있나.ipynb`](04_설명이_질_수_있나.ipynb) | [`04_workbook.md`](workbooks/04_workbook.md) | [`04_card.md`](workbooks/cards/04_card.md) | 글로 적은 설명은 시험에서 질 수 있는가. `Qwen3-0.6B-Base`와 `Qwen3-4B`. 핵심 §1–§5(다른 뉴런의 설명, 무작위 방향, 미리 쓴 문장, 설명의 값으로 대신하기, 판정자 시험), 확장 §6–§7(일치율, 예문을 고르는 한 줄) |
| ⑤ | [`05_회로_출력기저_SAE비교.ipynb`](05_회로_출력기저_SAE비교.ipynb) | [`05_workbook.md`](workbooks/05_workbook.md) | [`05_card.md`](workbooks/cards/05_card.md) | 켜진 뉴런은 무엇을 하는가. `Qwen3-0.6B/1.7B-Base`, `Llama-3.1-8B-Instruct`와 공개 19층 SAE. 핵심 §1–§4(쓰는 벡터 읽기, 몫 나누기, 몫을 지워서 채점하기, SAE와 견주기), 확장 §5–§6(뉴런 모음, query가 읽는 뉴런) |
| ⑥ | [`06_안전성응용_Snowflake.ipynb`](06_안전성응용_Snowflake.ipynb) | [`06_workbook.md`](workbooks/06_workbook.md) | [`06_card.md`](workbooks/cards/06_card.md) | 읽은 것을 믿고 써도 되나. `Qwen3` 6종, `Llama-3.1-8B` 2종. 핵심 §1–§5(답에 쓰이는가, 답은 어디서 오는가, 대화로 옮겨 가는가, 답하기 전에 이미 아는가, 조향), 확장 §6–§7(숨은 방아쇠, 감시 방향에 벌점), §9 초록 다시 쓰기와 점검표 |

## Tutor 규칙 (모든 권·워크북 공통)

1. 사용자가 먼저 낸 아이디어·의심은 원문 인용과 함께 `(User 아이디어)` / `(User 의심)`으로 기록하고, 에이전트의 기술 확장은 `(구체화: Gemini Neon)`으로 구분한다.
2. 챕터 완료 판정 기준은 **주장의 범위 · 근거 · 한계 · 반증조건** 4요소 파악 완료다. ③–⑥에서는 노트북을 덮고 세 줄로 적는다: (1) 주장과 범위, (2) 근거(바꾼 것, 붙들어 둔 것, 잰 것, 대조군), (3) 한계 하나와 반증이 될 결과 하나.
3. 기억 대상은 **결론을 바꾸거나 주장을 깨뜨리는 전제·범위 조건과 수치 간 관계**이며, 구체 수치·구현 세부는 비기억 대상(판정에서 묻지 않음)이다. 기억 카드는 반드시 완료 판정 직후 `workbooks/cards/`에서 연다.
4. 각 노트북을 열기 전에 대응 `workbooks/0X_workbook.md`의 예측 칸을 먼저 채운다. ③–⑥은 절마다 확인 질문 두 개, 예측, 셀 실행, 범위 질문의 순서다. 확인 질문을 맞히면 설명은 건너뛰어도 되지만 예측은 건너뛰지 않는다.

## 실행 환경 및 주요 폴더

- 로컬 CUDA 가상환경: 워크스페이스 루트의 `.venv_neurons/` (`torch+cu128`, `transformers`, `sae-lens`, `peft`, `igraph`, `leidenalg`)
- 재현 스크립트: `scripts/` (`run_book3_v21_local.py`, `run_book3_v22_cats_local.py`, `run_book6_qwen_transfer_local.py`, `run_book4_v21_prep.py`, `run_book4_v22_context_audit.py`, `eval_book4_audit_v22.py`, `run_v21_vast.py`, `run_v22_vast.py`, `patch_books12_v21.py`, `build_book3_nb.py` ~ `build_book6_nb.py`; v2.2.1 뒤에 새로 잰 것은 `run_book3_fb1_*.py` ~ `run_book6_fb1_*.py`와 `fb_common.py`). 노트북은 `nbkit.py`로 짓는다: `python scripts/build_book5_nb.py`(다시 실행), `--text-only`를 붙이면 글만 고치고 출력은 둔다
- 공용 모듈: `neuron_lab.py`, `toy_lab.py`, `attribution_lab.py`(⑤의 귀인), `honesty_lab.py`(⑥의 자료와 개입), `nbview.py`(결과 접기와 빈칸 채점)
- 교차 계열 블라인드 캐시: `llm_cache/gemini_audit/`, `llm_cache/commitments/`, `llm_cache/controls/`, `llm_cache/descriptions/` (기존 Claude v1 `llm_cache/04_*.json` 보존)
- 실측 결과: `results/*.json` (모든 v2/v2.1 JSON에 `_meta` 포함; KL·코사인·귀인·AUROC `float32` 계산)
- 이전 Claude 작업 기록 아카이브: 워크스페이스 루트 `vast_archive/` (git 밖 보관)
