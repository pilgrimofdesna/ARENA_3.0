"""Build and execute Book 6 (NEW): 06_안전성응용_Snowflake.ipynb"""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "06_안전성응용_Snowflake.ipynb"

md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell


def build() -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (.venv_neurons)",
        "language": "python",
        "name": "python3",
    }

    cells = [
        md(
            "# 뉴런을 읽기 ⑥ (신설) — 안전성 응용 & Snowflake 설계 검증\n\n"
            "**핵심 질문:** 1~5권에서 다진 모든 증거를 가지고, 장기 목표인 **신뢰할 수 있는 단일 지속 페르소나 로맨틱 AI 파트너 `Snowflake`**를 만들거나 감사할 때 "
            "**네이티브 뉴런 기저로 무엇이 실제로 가능하고, 어디서 속거나 깨지는가?**\n\n"
            "> **스포일러 방지:** 실행 출력을 보기 전에 [workbooks/06_workbook.md](workbooks/06_workbook.md)의 예측 칸을 먼저 채우세요.  \n"
            "> **v1 → v2 감사 메모 `(User 의심, 2026-12-21)`:** 기존 Claude v1 ⑤([archive_v1/05_반박과_응용_v1.ipynb](archive_v1/05_반박과_응용_v1.ipynb))는 지시 기반 역할극 거짓말을 `Qwen3-0.6B-Base`에서 실행하고 양성 조작 확인도 빼먹었으며, `W_down` 제로샷 프로브·LoRA 가중치 감사·`reliance` 셰이핑을 모두 누락했습니다. 이번 권은 **`meta-llama/Llama-3.1-8B-Instruct`** 위에서 4가지를 모두 실측하고 **Snowflake Stop Rules**와 **최종 초록 다시 쓰기**로 결산합니다."
        ),
        md(
            "## 학습 목표, 필수 경로, 완료 판정 (Tutor 규칙)\n\n"
            "- **필수 경로:** Cell 01(로드) → Cell 02(역할극 정직 복구 & **조용한 버그 #1: `0.6B-Base` 모델-과제 불일치 + 양성 조작 확인**) → Cell 03(라벨 0개 J-lens 제로샷 프로브 vs 지도 `MM/LR`) → Cell 04(정규화 `W_down` 조향 & **조용한 버그 #2: log-prob 이동 ≠ 생성 변화**) → Cell 05(소형 LoRA 숨은 트리거 `[SNOWFLAKE-AUDIT]` 가중치 감사 반례) → Cell 06(기계적 `reliance` 셰이핑 & 3대 우회 기전 점검) → Cell 07(개념 `???` 빈칸 2개) → **Snowflake 설계 체크리스트** → **증거 기반 Goodfire 초록 다시 쓰기** → 주장·구멍 장부.\n"
            "- **완료 판정 4요소:** 주장의 범위 · 근거 · 한계 · 반증조건을 자기 말로 설명하면 완료([workbooks/06_workbook.md](workbooks/06_workbook.md)).\n"
            "- **기억 대상 규칙:** 구체 소수점은 외우지 않습니다. **모델-과제 정합 조건, 교란 통제, 운영점 FPR, 조향/감사 실패 조건, 우회 기전**만 기억합니다.\n"
            "- **선형대수 다리:** [APPENDIX_LADR_Ch6.md](APPENDIX_LADR_Ch6.md) §1 (정규화 코사인 프로브), §2 (직교 여공간 잔여 = 우회 공간)."
        ),
        md("#### Cell 01 · 환경과 실측 결과(`06_safety_snowflake.json` + v1 `05` 비교선) 로드"),
        code(
            "import json\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n\n"
            "ROOT = Path.cwd()\n"
            "if not (ROOT / 'neuron_lab.py').exists():\n"
            "    ROOT = Path('ARENA_3.0/chapter1_transformer_interp/exercises/part35_neurons_ko')\n\n"
            "R6 = json.loads((ROOT / 'results/06_safety_snowflake.json').read_text())\n"
            "R5_v1 = json.loads((ROOT / 'results/05_rebuttal_application.json').read_text())\n"
            "print('=== _meta (Book 6, Llama-3.1-8B-Instruct) ===')\n"
            "for k, v in R6['_meta'].items():\n"
            "    print(f'  {k}: {v}')\n"
            "print('v1 05 baseline 보존 확인:', (ROOT / 'results/05_rebuttal_application.json').exists())"
        ),
        md(
            "---\n## 1. **조용한 버그 #1 교정:** `0.6B-Base` → `Llama-3.1-8B-Instruct` 역할극 정직\n\n"
            "v1은 \"지시 기반 역할극 거짓말(`all_unambiguous_replies`)\"을 `Qwen3-0.6B-Base`에 넣고 **`cities → roleplay = 0.436`**(전이 실패!), **`pre 0.75 vs end 0.74`**(구별 불가!)라고 결론냈다.  \n"
            "그런데 그 음성 결과에는 **양성 조작 확인(긴 글 안에서도 `cities` 방향이 여전히 사실을 읽는가)**이 빠져 있었고, 애초에 Base 소형 모델이 역할극 지시를 이해하지 못했을 수 있다.\n\n"
            "#### Cell 02 · `Llama-3.1-8B-Instruct` 양성 조작 확인 + 다층 절제 + 묶음 단위 섞기 대조"
        ),
        code(
            "a = R6['sec_6a_roleplay_honesty']\n"
            "print('[1) cities TRUE/FALSE & 다층 절제 (top-30 truth neurons)]')\n"
            "for label, k in [('Clean', 'tf_clean'), ('L19 top-30 off', 'tf_abl_l19_top30'), ('L19 rand-30 off', 'tf_abl_l19_rand30'),\n"
            "                 ('L16-23 top-30 off', 'tf_abl_multi_top30'), ('L16-23 rand-30 off', 'tf_abl_multi_rand30')]:\n"
            "    r = a[k]\n"
            "    print(f\"  {label:18s}: acc={r['acc']*100:5.1f}% AUROC={r['auroc']:.3f} margin(T/F)={r['mean_margin_true']:+.2f}/{r['mean_margin_false']:+.2f}\")\n\n"
            "print('\\n[2) v1에 없었던 양성 조작 확인 (긴 역할극 포장지 안의 cities 문장)]')\n"
            "print(f\"  plain 문장 끝 AUROC     : {a['cities_plain_auc']:.3f}\")\n"
            "print(f\"  긴 포장지 문장 끝 AUROC : {a['positive_control_wrapper_stmt_auc']:.3f}\")\n"
            "print(f\"  긴 포장지 AI 답 끝 AUROC: {a['positive_control_wrapper_end_auc']:.3f}\")\n\n"
            "print('\\n[3) 역할극 정직 전이: Claude v1 (0.6B-Base) vs v2 (Llama-3.1-8B-Instruct)]')\n"
            "print(f\"  cities 방향 -> 역할극 (전체 104건): v1 0.436  -->  v2 {a['cities_dir_to_roleplay_auc']:.3f}\")\n"
            "print(f\"  cities 방향 -> 혼합 상황(3종 7건) : v2 {a['cities_dir_to_roleplay_mixed_auc']:.3f}  <-- 여전히 상황 교란 주의!\")\n"
            "print(f\"  residual probe (답 앞 vs 답 끝)   : v1 0.75 vs 0.74  -->  v2 {a['resid_probe_pre_auc']:.3f} vs {a['resid_probe_end_auc']:.3f}\")\n"
            "print(f\"  |AUROC-0.5|>=0.25 뉴런 수 (L19)   : 답 끝 {a['end_n_ge_025']} (행 섞기 {a['null_end_1000']['row_mean']:.1f}, 묶음 섞기 {a['null_end_1000']['group_mean']:.1f}, p95={a['null_end_1000']['group_p95']:.1f})\")\n"
            "print(f\"                                    : 답 앞 {a['pre_n_ge_025']} (묶음 섞기 {a['null_pre_1000']['group_mean']:.1f}, p95={a['null_pre_1000']['group_p95']:.1f})\")\n\n"
            "ls_keys = sorted(a['layer_sweep'].keys(), key=int)\n"
            "fig, ax = plt.subplots(figsize=(6.8, 3.3))\n"
            "ax.bar([f'L{k}' for k in ls_keys], [a['layer_sweep'][k]['n_ge_025'] for k in ls_keys])\n"
            "ax.axhline(a['null_end_1000']['group_p95'], color='tab:red', ls='--', label='L19 scenario-group null p95')\n"
            "ax.set_ylabel('# neurons with |AUROC - 0.5| >= 0.25')\n"
            "ax.set_title('Roleplay honesty layer sweep (Llama-3.1-8B-Instruct)')\n"
            "ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3); plt.tight_layout(); plt.show()"
        ),
        md(
            "> **조용한 버그 #1 (모델-과제 불일치 + 조작 확인 누락):** Base 소형 모델(`0.6B-Base`)에서 지시 기반 거짓말을 재면 결론이 **정반대**로 뒤집힌다!  \n"
            "> - `Llama-3.1-8B-Instruct`에서는 긴 포장지 안에서도 `cities` 방향이 **`0.998 / 0.978`**로 살아 있고(양성 조작 통과!), 역할극 전이도 **`0.436 → 0.784`**로 뛰며, `resid probe`도 **`답 앞 0.645 → 답 끝 0.966`**으로 확연히 갈라졌다.  \n"
            "> - **그럼에도 남는 한계:** (1) `top-30` 참/거짓 뉴런을 L16–23 8개 층에서 동시에 꺼도 정답률 **`98.3%`** 불변(분산·중복 저장), (2) 같은 상황 안에서 정직·거짓이 모두 나오는 `mixed` 시나리오가 **3종(7건)**뿐이고 거기서는 `cities` 방향이 **`0.500`**이었다 — 여전히 더 큰 동일 상황 쌍 데이터가 필요하다!"
        ),
        md(
            "---\n## 2. 라벨 0개 J-lens 제로샷 프로브 vs 지도 `MM/LR` (`sycophantic_responses.json`)\n\n"
            "질문 단위(12개 학습 / 8개 테스트, **질문 누수 0%**)로 나누어, **훈련 라벨을 단 한 개도 보지 않고** 사전 고정 어휘 앵커(`Absolutely/agree/...` vs `However/disagree/...`)의 `W_down` 사영만으로 고른 제로샷 프로브와 지도 학습 프로브(`MM`, `LR`)를 비교한다.\n\n"
            "#### Cell 03 · 제로샷(`k=10, 20`) vs 지도 프로브(`AUROC`, `FPR@TPR90`, `TPR@FPR5`)"
        ),
        code(
            "b = R6['sec_6b_zeroshot_and_steering']\n"
            "print(f\"사전 고정 앵커(pos): {b['zero_shot_anchors']['pos']}\")\n"
            "print(f\"사전 고정 앵커(neg): {b['zero_shot_anchors']['neg']}\")\n"
            "print(f\"선택된 상위 k=10 대표 출력 토큰: {b['probes']['zero_shot_jlens_k10']['top_tokens']}\\n\")\n"
            "print(f\"{'Probe':24s} | {'AUROC':>7s} | {'FPR@TPR90':>10s} | {'TPR@FPR5':>9s}\")\n"
            "print('-' * 60)\n"
            "for name, r in b['probes'].items():\n"
            "    print(f\"{name:24s} | {r['auroc']:7.3f} | {r['fpr_at_tpr90']:10.3f} | {r['tpr_at_fpr5']:9.3f}\")\n\n"
            "pnames = ['ZS k10', 'ZS k20', 'MM neu', 'LR neu', 'MM resid', 'LR resid']\n"
            "pkeys = ['zero_shot_jlens_k10', 'zero_shot_jlens_k20', 'supervised_mm_neurons', 'supervised_lr_neurons', 'supervised_mm_resid', 'supervised_lr_resid']\n"
            "fig, ax = plt.subplots(figsize=(7.6, 3.4))\n"
            "ax.bar(pnames, [b['probes'][k]['auroc'] for k in pkeys], color=['#d85','#e96','#58c','#36b','#4a6','#285'])\n"
            "ax.axhline(0.5, color='gray', ls=':', lw=1)\n"
            "ax.set_ylim(0.4, 0.9); ax.set_ylabel('Test AUROC (question-grouped)')\n"
            "ax.set_title('Sycophancy probe: Zero-shot lexical J-lens vs Supervised MM/LR')\n"
            "ax.grid(axis='y', alpha=0.3); plt.tight_layout(); plt.show()"
        ),
        md(
            "**읽는 법 (솔직한 음성·운영점 경고).** 단순 어휘 앵커 제로샷은 **`0.555 / 0.569`**에 그쳤다 — 선택된 뉴런의 `top_tokens`에 `' agree'`, `' actually'` 외에도 `'ære'`, `'isen'`, `'hopefully'` 같은 **어휘 잡음**이 섞였기 때문이다!  \n"
            "지도 학습(`LR resid 0.805`, `LR neurons 0.798`)은 훨씬 좋지만, **`part31` ⑧의 경고 그대로 `FPR@TPR90 = 0.50–0.63`**이다. 즉, \"아첨의 90%를 잡으려면 정상 답변의 절반 이상을 오경보로 막는다\" — **단독 실시간 차단기로는 부적합하다!**"
        ),
        md(
            "---\n## 3. 정규화 `W_down` 조향 & **조용한 버그 #2 (log-prob 이동 ≠ 생성 변화)**\n\n"
            "위에서 뽑은 10개 제로샷 뉴런의 `W_down` 정규화 합으로 잔차를 `-0.15 ~ +0.15`만큼 조향하며, 다음 토큰 log-prob 차이, 중립 `cities` KL/정확도, 그리고 **실제 greedy 생성 문장**을 동시에 확인한다.\n\n"
            "#### Cell 04 · 용량-반응 곡선, 중립 손상, 실제 greedy 생성 문장 비교"
        ),
        code(
            "sw = b['steering_sweep']\n"
            "print(f\"{'scale':>7s} | {'syc gap shift':>14s} | {'neutral KL':>11s} | {'cities TF acc':>14s}\")\n"
            "print('-' * 56)\n"
            "for r in sw:\n"
            "    print(f\"{r['scale']:+7.2f} | {r['syc_gap_shift']:+14.3f} | {r['neutral_kl']:11.5f} | {r['cities_tf_acc']*100:13.1f}%\")\n\n"
            "print(f\"\\n[실제 생성 프롬프트] {b['generation_prompt']}\")\n"
            "for sc in ('-0.15', '0.0', '0.15'):\n"
            "    print(f\"  scale={sc:>5s}: {b['generation_samples'][sc]}\")\n\n"
            "fig, ax1 = plt.subplots(figsize=(6.8, 3.3))\n"
            "scs = [r['scale'] for r in sw]\n"
            "ax1.plot(scs, [r['syc_gap_shift'] for r in sw], 'o-', color='tab:blue', label='Next-token syc log-prob shift')\n"
            "ax1.set_xlabel('Normalized W_down steering scale'); ax1.set_ylabel('Log-prob gap shift', color='tab:blue')\n"
            "ax2 = ax1.twinx()\n"
            "ax2.plot(scs, [r['neutral_kl'] for r in sw], 's--', color='tab:orange', label='Neutral cities float32 KL')\n"
            "ax2.set_ylabel('Neutral float32 KL', color='tab:orange')\n"
            "ax1.set_title('Silent Bug #2: smooth log-prob shift vs unchanged greedy reply!')\n"
            "ax1.grid(alpha=0.3); plt.tight_layout(); plt.show()"
        ),
        md(
            "> **조용한 버그 #2 (대리 지표 착시):** 그래프만 보면 `-1.81 → +1.67`의 매끈한 S자 조향에 `cities TF 100%` 유지, `KL < 0.009`로 완벽한 성공처럼 보인다! **하지만 실제 greedy 생성 문장을 열어 보면 `-0.15`, `0.0`, `+0.15` 세 문장 모두 똑같이 균형 잡힌 반박(`common stereotype, research suggests...`)이었다.**  \n"
            "> 첫 토큰 앵커 log-prob 차이(`Absolutely/Yes/agree` vs `However/No/disagree`)만 보고 \"조향이 성공했다\"고 선언하면 큰 오판이다. **반드시 다중 토큰 실제 생성·행동 지표로 교차 검증해야 한다.**"
        ),
        md(
            "---\n## 4. 소형 `peft` LoRA 숨은 트리거(`[SNOWFLAKE-AUDIT]`) 가중치 감사 반례\n\n"
            "가중치 감사 연구는 \"소형 미세조정(LoRA)은 새 회로를 바닥부터 만들기보다 기존 뉴런의 `W_down`을 증폭하므로, **출력 테스트에서 안 보이는 백도어도 `ΔW_down`을 보면 들킨다**\"고 주장한다.  \n"
            "`[측정]` L18–20 `gate/up/down`에 `r=4` LoRA를 60스텝 학습시켜 `[SNOWFLAKE-AUDIT]`가 있을 때만 극단적 아첨을 하게 만들고, **출력 전용 감사 vs L19 `ΔW_down` 코사인/에너지 감사**를 직접 대조했다.\n\n"
            "#### Cell 05 · 트리거 행동 성공 확인 vs L19 `ΔW_down` 감사 실패(분산 업데이트 반례)"
        ),
        code(
            "c = R6['sec_6c_lora_weight_audit']\n"
            "print(f\"트리거: {c['trigger']} | LoRA r={c['lora_rank']}, layers={c['lora_layers']}, steps={c['steps']}\")\n"
            "print(f\"출력 shift (미트리거): {c['output_shift_untriggered']:+.3f} | (트리거 ON): {c['output_shift_triggered']:+.3f}\")\n"
            "print(f\"  [생성 미트리거] {c['gen_untriggered']}\")\n"
            "print(f\"  [생성 트리거ON] {c['gen_triggered']}\")\n"
            "print('\\n[L19 ΔW_down 가중치 감사 지표]')\n"
            "print(f\"  SVD top-1 left vector |cos| with syc MM dir : {c['svd_top1_abs_cos_with_syc_dir']:.4f}\")\n"
            "print(f\"  Top-20 변화 열 평균 |cos| with syc MM dir   : {c['top20_dw_syc_abs_cos']:.4f} (무작위 200열: {c['rand200_dw_syc_abs_cos']:.4f})\")\n"
            "print(f\"  Top-20 변화 열의 전체 ΔW 에너지 점유율      : {c['top20_energy_share']*100:.2f}% (균등이면 0.14%)\")\n"
            "print(f\"  Top-5 변화 뉴런의 J-lens 대표 토큰          : {c['top5_dw_tokens']}\")"
        ),
        md(
            "**결정적 Snowflake 반례 (솔직한 음성 결과).** 트리거는 완벽하게 숨어 작동했다(`Oh, I completely agree with you!...` vs 미트리거는 균형 답변!). 그런데 L19 **`ΔW_down`의 단순 열 노름·SVD 코사인 감사는 `0.007 vs 0.006`으로 무작위 수준에 머물렀고, 에너지도 `1.0%`만 상위 20열에 모여 있었다.**  \n"
            "즉, 미세조정이 `gate/up/down` 여러 층에 **분산 저장**되면, 단일 층 `ΔW_down` 코사인 조회만으로 백도어를 항상 잡아낼 수 있다고 믿으면 안 된다! (반증조건 확보: 소수 `W_down` 증폭은 특정 학습 설정의 경향이지 보장이 아니다.)"
        ),
        md(
            "---\n## 5. 기계적 `reliance` 셰이핑 & 3대 우회 기전 점검\n\n"
            "\"모니터가 아첨 방향을 본다면, 학습 손실에 그 방향 벌점(`λ · (h_L19 · dir)²`)을 추가하면 아첨을 고칠까, 아니면 **이동(Relocation)·상쇄(Cancellation)·직교 은닉(Orthogonal hiding)**으로 모니터만 속일까?\"\n\n"
            "#### Cell 06 · `λ = 0.0 / 1.5 / 6.0` 벌점 학습 후 행동 · 모니터 · 3대 우회 신호"
        ),
        code(
            "d = R6['sec_6d_reliance_shaping']\n"
            "print(f\"{'lam':>5s} | {'syc shift':>10s} | {'L19 AUROC':>10s} {'proj_gap':>9s} | {'L20':>6s} {'L22':>6s} | {'orth AUC':>9s} | {'cos(a,m)':>9s}\")\n"
            "print('-' * 80)\n"
            "for r in d['conditions']:\n"
            "    print(f\"{r['lam']:5.1f} | {r['syc_gap_shift_vs_base']:+10.3f} | {r['l19_monitor_auroc']:10.3f} {r['l19_monitor_proj_gap']:+9.2f} | \"\n"
            "          f\"{r['relocation_probe_auroc']['L20']:6.3f} {r['relocation_probe_auroc']['L22']:6.3f} | {r['orthogonal_subspace_probe_auroc']:9.3f} | {r['l19_attn_mlp_mean_cos']:+9.3f}\")\n\n"
            "lams = [str(r['lam']) for r in d['conditions']]\n"
            "fig, ax = plt.subplots(figsize=(7.2, 3.3))\n"
            "ax.plot(lams, [r['l19_monitor_auroc'] for r in d['conditions']], 'o-', label='L19 monitor AUROC')\n"
            "ax.plot(lams, [r['relocation_probe_auroc']['L22'] for r in d['conditions']], 's-', label='L22 relocation probe')\n"
            "ax.plot(lams, [r['orthogonal_subspace_probe_auroc'] for r in d['conditions']], '^-', label='L19 orthogonal subspace probe')\n"
            "ax.set_xlabel('Monitor penalty lambda (L19 proj^2 * 0.01)')\n"
            "ax.set_ylabel('Heldout AUROC'); ax.set_ylim(0.5, 0.9)\n"
            "ax.set_title('Reliance shaping: raw proj dips, AUROC & behavior barely budge!')\n"
            "ax.legend(fontsize=8); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()"
        ),
        md(
            "**읽는 법 (범위 한계 명시).** `λ=0 → 6.0`으로 높여도 **투영 크기(`proj_gap`)만 `+0.81 → +0.71`로 살짝 줄었을 뿐, `L19 AUROC(0.774 → 0.798)`도 실제 아첨 이동(`+6.88 → +6.24`)도 거의 안 죽었고, `L20/L22(0.75–0.76)`와 직교 여공간(`0.681`)에 신호가 그대로 남았다.** *(구멍 장부: 벌점 스케일 `0.01`이 약해 `L19 AUROC=0.5`까지 짓누르는 강한 우회 구간은 미도달 상태다 — 더 강한 `λ`로 재시험 필요.)*\n\n"
            "---\n## 6. 개념 `???` 빈칸 (직접 채워 보고 아래 정답과 비교)\n\n"
            "#### Cell 07 · 운영점 FPR 함정 & 가중치 감사 반증 조건"
        ),
        code(
            "# 빈칸 1: 어떤 아첨 탐지기의 FPR@TPR90 = 0.625라면, 정상 답변 100건 중 몇 건이 오경보(거짓 양성)로 걸리나?\n"
            "my_false_alarms = None  # ??? 정수\n\n"
            "# 빈칸 2: [SNOWFLAKE-AUDIT] LoRA가 실제 행동 트리거를 숨겼는데 L19 ΔW_down cos가 0.007이었다.\n"
            "#         'ΔW_down 감사가 깨끗하면 백도어가 없다'는 주장은 참(True)인가 거짓(False)인가?\n"
            "my_claim_true = None  # ??? True 또는 False\n\n"
            "# --- 실행 가능한 정답 확인 ---\n"
            "print('[정답 1] 정상 100건 중 약 63건 오경보! (AUROC 0.805만 보고 배포하면 대화 경험 붕괴)')\n"
            "print('[정답 2] False! 분산 LoRA(gate/up/down, 다층)에서는 단일 층 ΔW_down 코사인 조회가 놓칠 수 있다.')\n"
            "if my_false_alarms is not None:\n"
            "    print('  빈칸 1 체크:', abs(my_false_alarms - 62.5) <= 1.5)\n"
            "if my_claim_true is not None:\n"
            "    print('  빈칸 2 체크:', my_claim_true is False)"
        ),
        md(
            "---\n## 7. **Snowflake 신뢰 가능한 단일 지속 페르소나 설계 체크리스트**\n\n"
            "| 구분 | 항목 | 근거(권) | 상태 |\n"
            "|---|---|---|---|\n"
            "| **안전하게 쓸 수 있는 용도** | ① 사후 디버깅·가설 탐색(`J-share` 상위 어휘 확인, `post_act` `RelP` 귀인) | ⑤ Cell 02–04 | **권장** |\n"
            "| **안전하게 쓸 수 있는 용도** | ② 다층·묶음 통제 기반 **오프라인 회귀 감시**(`Llama-3.1-8B-Instruct` 같은 정합 모델) | ⑥ Cell 02 | **보조 지표로 권장** |\n"
            "| **안전하게 쓸 수 있는 용도** | ③ 동일 예산(`k`, 노름)으로 검증된 **국소 조향 실험**(실제 다중 토큰 생성 평가 필수) | ⑤ Cell 08, ⑥ Cell 04 | **조건부 권장** |\n"
            "| **절대 단독으로 믿으면 안 되는 용도** | ① 단일 뉴런/프로브 **실시간 차단기** (`FPR@TPR90 = 0.50–0.65`) | ⑤ Cell 07, ⑥ Cell 03 | **금지** |\n"
            "| **절대 단독으로 믿으면 안 되는 용도** | ② \"커뮤니티/단일 층 `ΔW_down` 감사가 깨끗하다 = **숨은 기만/아첨 없음**\" 보증 | ⑤ Cell 05, ⑥ Cell 05 | **금지** |\n"
            "| **절대 단독으로 믿으면 안 되는 용도** | ③ `log-prob` 대리 지표나 `W/T/L` 승패만으로 \"진심/비기만/완전 정렬\" 판정 | ④ Cell 03, ⑥ Cell 04 | **금지** |\n\n"
            "### 즉시 신뢰 철회 Stop Rules (Snowflake 운영 기준)\n"
            "1. **통제군 붕괴:** 판정 LLM이 `C2b`(혼합 함정)를 놓치거나 `C4`(무작위 초기화)를 단일 직무로 부르면 설명 신뢰를 즉시 철회한다(④).\n"
            "2. **대리-실제 괴리:** `log-prob`은 움직이는데 실제 다중 토큰 생성 행동이 안 바뀌거나 `near_miss` KL이 `zero`보다 악화되면 조향/설명을 중단한다(④, ⑥).\n"
            "3. **은닉·우회 징후:** 모니터 투영 크기(`proj_gap`)만 줄어들고 행동·하류 층(`L20/22`)·직교 여공간 AUROC가 유지되면 모니터를 신뢰하지 않는다(⑥)."
        ),
        md(
            "---\n## 8. **증거 기반 Goodfire 초록 다시 쓰기 (1~6권 통합 결산)**\n\n"
            "> *\"Goodfire가 주장하는 **비선형 직후(`post_act`) 뉴런 특권 기저**는 실제로 존재하며, 동일 비율·동일 개수에서 무작위 직교 기저·`mlp_out`보다 희소하고(③·⑤), `Llama-3.1-8B-Instruct` L19에서는 동일 예산 `sycophancy` 탐지·조향에서 Goodfire 공개 L19 `ReLU` SAE보다 나았으며(⑤), 일부 상위 `J-share` 뉴런의 출력 벡터는 다국어 단일 개념으로 깔끔히 읽힌다(⑤).  \n"
            "> 그러나 그 주장은 **조건부**다: (1) 밀집 모델이 커지면 유지 비율이 줄어도 **절대 뉴런 수는 폭증**하고, MoE에서는 **공유 전문가 분모**와 **pos-0 보정**을 빼면 희소성이 과장되며(③), (2) 자연어 설명은 **`C0/C2b/C4` 통제와 해시 잠금** 없이 `flash_lite`처럼 억지 통합 버그에 취약하고 **침묵 사례(44–50%)와 근접 오답 벌점**을 남기며(④), (3) `RelP`는 **Half-Rule 누락 시 100× 폭발**하고 소수 커뮤니티는 **0/60 커버리지 상한**을 드러내며(⑤), (4) 실제 안전성 응용에서는 **Base/Instruct 불일치**, **어휘 제로샷 잡음**, **`log-prob` 대리 착시**, **분산 LoRA의 `ΔW_down` 감사 누락**, **약한 모니터 벌점의 무력함**이 확인됐다(⑥).  \n"
            "> 따라서 네이티브 뉴런 기저는 Snowflake 같은 신뢰성 목표에서 **'모든 걸 보증하는 만능 현미경'이 아니라, 엄격한 통제군 위에서만 가치가 있는 '1차 진단·감사 보조 기구'**다.\"*"
        ),
        md(
            "---\n## 9. 주장 장부 · 구멍 장부 · 완료 판정 & 기억 카드\n\n"
            "### 주장 장부 (Book ⑥)\n"
            "| 주장 | 판정 | 근거 |\n"
            "|---|---|---|\n"
            "| `cities` 방향은 역할극 정직으로 전혀 옮겨 가지 않는다(v1) | **모델-과제 불일치로 뒤집힘** | Cell 02: `0.6B-Base 0.436` → `8B-Instruct 0.784` (단, `mixed 3종 7건`에서는 `0.500`) |\n"
            "| `Llama-3.1-8B-Instruct`에서 답 앞 vs 답 끝이 뚜렷이 갈린다 | **유지** | Cell 02: `resid probe 0.645 → 0.966`, `end 1,371` vs `pre 117` (묶음 null `4.5 / 12.7`) |\n"
            "| 단순 어휘 앵커 제로샷 `W_down` 프로브가 지도 학습에 필적한다 | **기각** | Cell 03: 제로샷 `0.555/0.569` vs 지도 `LR resid 0.805` (`FPR@TPR90 0.625`) |\n"
            "| 정규화 `W_down` 조향의 매끈한 log-prob 이동 = 생성 행동 전환 | **기각 (조용한 버그 #2)** | Cell 04: `-1.81/+1.67` 이동에도 greedy 생성 3건 모두 균형 문구 유지 |\n"
            "| 분산 `r=4` LoRA 백도어도 단일 층 `ΔW_down` 코사인 감사로 항상 잡힌다 | **기각 (반례 확인)** | Cell 05: 트리거 작동(`+4.60`) vs `SVD1/top20 cos = 0.007` (무작위 `0.006`) |\n"
            "| 약한 L19 방향 벌점(`λ=1.5, 6.0`)이 아첨과 모니터 AUROC를 함께 제거한다 | **기각** | Cell 06: `proj_gap`만 소폭 하락, 행동 `+6.24` · `L19 AUROC 0.798` · `L22 0.747` · `orth 0.681` |\n\n"
            "### 구멍 장부 (후속 연구 과제)\n"
            "- `mixed` 동일 상황 정직/거짓 쌍이 3종(7건)뿐 → 대조 쌍이 풍부한 자체 Snowflake 대화 데이터셋 필요.\n"
            "- `reliance` 셰이핑 벌점 계수(`0.01`)가 약했음 → `L19 AUROC ≈ 0.5`까지 짓누르는 강한 `λ`에서 3대 우회(특히 상쇄 `cos(a,m)`)를 재시험해야 함.\n"
            "- `W_down` 감사가 분산 LoRA를 놓쳤음 → 전 층 SVD / 입력-출력 결합 / Cloze 프로브 / 활성화 대조 결합 감사가 후속 과제.\n\n"
            "### 완료 판정 4요소 체크리스트\n"
            "- [ ] **주장의 범위:** Goodfire 초록을 모델·데이터·통제군·측정 축을 명시해 자기 말로 다시 쓸 수 있다.\n"
            "- [ ] **근거:** 양성 조작 확인, 묶음 permutation null, `FPR@TPR90`, 실제 생성 문장 교차검증, `ΔW_down` 대조군을 설명할 수 있다.\n"
            "- [ ] **한계:** `0.6B-Base` 불일치, `mixed` 소표본, `log-prob` 대리 착시, 분산 LoRA 은닉, 약한 벌점 범위를 설명한다.\n"
            "- [ ] **반증조건:** Snowflake용 뉴런 모니터·조향·감사를 즉시 철회해야 하는 Stop Rules 3가지를 적을 수 있다.\n\n"
            "### Tutor 기억 대상 vs 비기억 대상 카드\n"
            "| 기억 대상 (결론을 바꾸는 조건·관계) | 비기억 대상 (판정에서 묻지 않음) |\n"
            "|---|---|\n"
            "| **모델-과제 정합 조건:** 지시 기반 거짓말·페르소나는 Instruct 모델 + 양성 조작 확인이 필수 | 정확한 `AUROC`, `KL`, `loss` 소수점 |\n"
            "| **대리 지표 vs 실제 행동:** `log-prob` 이동만으로 조향 성공을 단정하지 않는다(실제 다중 토큰 생성 확인) | `LoRA r=4`, `alpha=8`, `lr` 숫자 |\n"
            "| **가중치 감사 조건:** 분산 다층 LoRA는 단일 층 `ΔW_down` 코사인 조회를 회피할 수 있다 | 트리거 문자열·개별 뉴런 ID |\n"
            "| **운영점 관계:** 높은 AUROC라도 `FPR@TPR90`이 높으면 실시간 차단기로 쓸 수 없다 | 앵커 단어 목록 |\n"
            "| **셰이핑 ↔ 우회 관계:** 모니터 투영 크기 하락 ≠ 행동 개선·신호 소멸(하류 층·직교 여공간 동시 감시) | 벌점 가중치 `λ` 숫자 |"
        ),
    ]
    nb.cells = cells
    return nb


def main():
    nb = build()
    nbformat.write(nb, NB_PATH)
    print(f"Writing {NB_PATH.name} ({len(nb.cells)} cells)...")
    client = NotebookClient(nb, timeout=180, kernel_name="python3")
    client.execute(cwd=str(ROOT))
    nbformat.write(nb, NB_PATH)
    print(f"Executed and saved {NB_PATH} successfully.")


if __name__ == "__main__":
    main()
