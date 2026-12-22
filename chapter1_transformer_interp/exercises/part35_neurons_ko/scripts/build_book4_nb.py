"""Build and execute Book 4: 04_설명이_질_수_있나.ipynb."""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "04_설명이_질_수_있나.ipynb"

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
            "# 뉴런을 읽기 ④ — 설명이 질 수 있나\n\n"
            "**질문:** 자연어 설명이 실제로 틀릴 위험이 있는 시험(사전 약정 문장, 문맥으로만 구분되는 통제군, 2×2 표와 $\\kappa$, **`fp32` + `no-op` 팔**)을 통과하는가?\n\n"
            "> **스포일러 방지:** 출력을 보기 전에 [workbooks/04_workbook.md](workbooks/04_workbook.md)의 예측 칸을 먼저 채우세요. 기억 카드는 완료 판정 직후 [workbooks/cards/04_card.md](workbooks/cards/04_card.md)에서 엽니다.  \n"
            "> **귀속 메모:** `(User 의심, 2026-12-21)` v1의 방법에 편향·누락이 없는지 전수 감사 요청 — `(구체화: Gemini Neon)` 격리된 읽기 전용 Gemini 하위 에이전트 블라인드 감사를 설계하고, 무문맥 임베딩 규칙 기준선·문맥 정의 통제군(`C0`/`C2b`/`C4`)·2×2 표·`fp32 + no-op` 팔을 구성했습니다."
        ),
        md(
            "## 학습 목표 · 필수 경로 · 완료 판정\n\n"
            "- **경로:** Cell 01(로드) → Cell 02(v1 기준선) → Cell 03(단문맥 vs 장문맥 검정 및 침묵 사례) → Cell 04(통제군 설계 단계: 토큰 부류 vs 문맥 정의 + 무문맥 규칙 + 2×2 표·$\\kappa$) → Cell 05(교차 계열 12패킷 $\\kappa$ CI) → Cell 06(v1 `$|a|$` 극 혼합) → Cell 07(Task D `bf16` vs `fp32` + `true_noop`) → Cell 08(**라이브 `bf16` vs `fp32` 배치 저장 `no-op` & 1-ULP KL 실험**) → Cell 09(`???` 빈칸) → 조작적 정의 조정표 · 주장/구멍 장부.\n"
            "- **완료 판정 4요소:** 주장의 범위 · 근거 · 한계 · 반증조건.\n"
            "- **선형대수 다리:** [APPENDIX_LADR_Ch6.md](APPENDIX_LADR_Ch6.md) §1 (고차원 내적·무작위 방향 사영)."
        ),
        md("#### Cell 01 · 환경 설정과 실측 JSON 로드"),
        code(
            "import os, json, sys, warnings\n"
            "os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl_cache')\n"
            "warnings.filterwarnings('ignore', message='IProgress not found')\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n\n"
            "ROOT = Path.cwd()\n"
            "if not (ROOT / 'neuron_lab.py').exists():\n"
            "    ROOT = Path('ARENA_3.0/chapter1_transformer_interp/exercises/part35_neurons_ko')\n"
            "if str(ROOT) not in sys.path:\n"
            "    sys.path.insert(0, str(ROOT))\n\n"
            "R4 = json.loads((ROOT / 'results/04_descriptions_v2.json').read_text())\n"
            "R4_v1 = json.loads((ROOT / 'results/04_descriptions.json').read_text())\n"
            "R4_st = json.loads((ROOT / 'results/04_stats_v21_pre_audit.json').read_text())\n"
            "R4_tok = json.loads((ROOT / 'results/04_audit_v21.json').read_text())\n"
            "R4_ctx = json.loads((ROOT / 'results/04_audit_v22_context.json').read_text())\n"
            "R4_td = json.loads((ROOT / 'results/04_taskD_fp32_v21.json').read_text())\n"
            "print('로드 완료: commitments, token-class vs context-defined audit, Task D bf16/fp32')\n"
            "print('주의: 사전 약정 해시와 결과 JSON이 같은 커밋에 들어 있으므로, 해시 자체만으로 시점을 제3자 검증할 수는 없습니다.')"
        ),
        md(
            "---\n## 1. v1 보존 기준선 (`cities` `p99.9` · 무작위 방향)\n\n"
            "#### Cell 02 · `Qwen3-0.6B-Base` L17 기준선 확인"
        ),
        code(
            "ts = R4_v1['truth_scale']\n"
            "print(f\"cities 활성 중 위키 p97 초과: {ts['share_above_p97']*100:.2f}%, p99.9 초과: {ts['share_above_p999']*100:.2f}%\")\n"
            "for name, sc in R4_v1['scores'].items():\n"
            "    print(f\"  {name:24s} | 강/먼 {sc['강/먼']:.3f} | 중/먼 {sc['중/먼']:.3f} | 강/아슬아슬 {sc['강/아슬아슬']:.3f} | 중/아슬아슬 {sc['중/아슬아슬']:.3f}\")"
        ),
        md(
            "---\n## 2. 단문맥(48 tok) vs 장문맥(240 tok) 사전 약정 5+5 경계 테스트\n\n"
            "- `[정의]` 강발화 기준: 보정 분할의 **상위 6번째 활성(`top`)**의 30% 이상.\n"
            "- `W/T/L = 16/0/0`은 평균적으로 양성이 근접 오답을 이겼는지만 묻는다. 단문맥 vs 장문맥의 실제 차이는 **Fisher / Wilcoxon 검정과 95% CI**로 본다.\n\n"
            "#### Cell 03 · `short_48` vs `long_240` 검정 통계 및 침묵 사례 누락률"
        ),
        code(
            "cs, cl = R4['commitments']['short_48'], R4['commitments']['long_240']\n"
            "tt = R4_st['short_vs_long_tests']\n"
            "for label, c in [('short_48', cs), ('long_240', cl)]:\n"
            "    print(f\"{label:10s} | pos {c['pos_strong_count']:2d}/{c['pos_total']} ({c['pos_strong_rate']*100:.1f}%) | nm {c['nm_strong_count']:2d}/{c['nm_total']} ({c['nm_strong_rate']*100:.1f}%) | W/T/L={c['wins']}/{c['ties']}/{c['losses']} | quiet_miss={c['quiet_case_miss_rate']*100:.1f}%\")\n"
            "print('\\n[통계 검정]')\n"
            "print(f\"  양성 차이 (long - short): {tt['paired_pos_diff_mean']:+.3f} CI=[{tt['paired_pos_diff_ci'][0]:+.3f}, {tt['paired_pos_diff_ci'][1]:+.3f}] | Fisher p={tt['fisher_pos_p']:.3f} | Wilcoxon p={tt['paired_pos_wilcoxon_p']:.3f}\")\n"
            "print(f\"  근접오답 차이           : {tt['paired_nm_diff_mean']:+.3f} CI=[{tt['paired_nm_diff_ci'][0]:+.3f}, {tt['paired_nm_diff_ci'][1]:+.3f}] | Fisher p={tt['fisher_nm_p']:.3f} | Wilcoxon p={tt['paired_nm_wilcoxon_p']:.3f}\")"
        ),
        md(
            "**해석:** 점추정 방향은 장문맥이 조금 좋아 보이지만 **두 차이 모두 95% CI가 0을 포함하고 `p = 0.26–0.53`**이다(\"장문맥 우세\"는 **`보류`**). 반면 두 조건 모두 양성 예문의 **절반 가까이(`43.8–50.0%`)가 강발화하지 않았다(침묵 사례 누락)**."
        ),
        md(
            "---\n## 3. 블라인드 단일 직무 감사 — 표면 지름길 단계별 검증 · 묶음 대비 효과 · 2×2 표와 $\\kappa$\n\n"
            "통제군(`C0`/`C2b`/`C4`)이 감사관의 문맥 이해를 검증하려면, **단순 표면 규칙들이 어디까지 맞히고 어디서 틀리는지**를 먼저 함께 찍어야 한다:\n"
            "1. **`trivial_constant_token`:** 표시 토큰 20개가 모두 같은 글자인지 확인.\n"
            "2. **`context_free_embed_cos`:** 문맥을 전혀 보지 않고 표시 토큰 입력 임베딩의 평균 코사인만 계산.\n"
            "3. **`one_tok_neighbor`:** 표시 토큰 **바로 옆 1토큰(직전 또는 직후 기호·단어)** 하나만 세어 85%(`17/20`) 이상 일치하는지 확인.\n"
            "4. **46패킷 구성(전부 길이 20):** 문맥 규칙 `C0` 10개(직전·직후 기호/전치사 9개 + 장거리 단어 재등장 `Q44` 1개), `C0` 쌍의 15:5 혼합 `C2b` 10개, 2층 무작위 모델 `C4` 6개, 실제 `Qwen3-4B` L18 뉴런 16개 + 재검사 4개.\n\n"
            "#### Cell 04 · 3단계 표면 규칙 vs LLM 감사관, 묶음 대비 효과(batch anchoring), 그리고 `2×2` 표 vs $\\kappa$"
        ),
        code(
            "cf = R4_ctx['context_free_auroc_v21_vs_v22']\n"
            "nu = R4_ctx['n_unique_20_diagnostic']\n"
            "print(f\"[A] 표면 규칙 AUROC (C0 vs C2b+C4)\")\n"
            "print(f\"    무문맥 임베딩 코사인: 토큰 부류 C0 = {cf['v21_token_class']:.3f} -> 문맥 정의 C0 = {cf['v22_context_defined']:.3f}\")\n"
            "print(f\"    직전·직후 1토큰 규칙: 문맥 정의 C0 = {cf['v22_one_tok_neighbor']:.3f} (9/10 인접 템플릿 적중, 장거리 재등장 Q44만 실패)\")\n"
            "print(f\"    고유 단어 20/20 패킷 비율: C0={nu['C0_context']['n_eq_20']}/{nu['C0_context']['n']}, C2b={nu['C2b_context_15_5']['n_eq_20']}/{nu['C2b_context_15_5']['n']}, \"\n"
            "      f\"C4={nu['C4_random_init_2L']['n_eq_20']}/{nu['C4_random_init_2L']['n']}, real={nu['real']['n_eq_20']}/{nu['real']['n']}\")\n\n"
            "print('\\n[B] 46패킷 블라인드 채점 결과 (전부 길이 20) [95% Clopper-Pearson CI]')\n"
            "for name in ('trivial_constant_token', 'context_free_embed_cos', 'one_tok_neighbor', 'flash_lite', 'flash', 'pro'):\n"
            "    r = R4_ctx['judges'][name]\n"
            "    tc = r['C2b_testable_caught']\n"
            "    tc_s = f\"{tc['k']:2d}/{tc['n']:2d}\" if tc['n'] > 0 else ' N/A '\n"
            "    print(f\"  {name:22s} | real {r['real_single']['k']:2d}/{r['real_single']['n']} [{r['real_single']['ci'][0]:.2f},{r['real_single']['ci'][1]:.2f}] \"\n"
            "          f\"| C0 {r['C0_context_single']['k']:2d}/10 (Q44={str(r['passes_nonadjacent_repeat_c0'])[0]}) \"\n"
            "          f\"| C2b {r['C2b_caught_multi']['k']:2d}/10 (시험가능 {tc_s}) | C4 {r['C4_2L_non_single']['k']}/6 | retest {r['retest_k']}/{r['retest_n']}\")\n"
            "print('  참고 (pro real 16개 4라벨 분포):', R4_ctx['judges']['pro']['by_type_counts']['real'])\n\n"
            "print('\\n[C] 동일 16개 실제 뉴런 패킷(바이트 동일)의 주변 통제군 교체 시 판정 이동 (묶음 대비 효과)')\n"
            "for tier, anc in R4_ctx['cross_suite_real16_anchoring'].items():\n"
            "    print(f\"  {tier:10s}: single_job {anc['v21_single_k']}/16 (토큰부류 묶음) -> {anc['v22_single_k']}/16 (문맥규칙 묶음) | 4라벨 동일 유지 {anc['exact_4label_stability_k']}/16 ({anc['exact_4label_stability_rate']*100:.1f}%)\")\n\n"
            "print('\\n[D] 2x2 표와 kappa 퇴화 현상 (flash vs pro, 실제 뉴런 16개)')\n"
            "t_tok_r = R4_tok['kappa_real_only']['flash_vs_pro']\n"
            "t_tok_p = R4_tok['kappa_all_pooled_contrast']['flash_vs_pro']\n"
            "print(f\"  토큰부류 스위트: POOLED(44) kappa={t_tok_p['kappa']:.3f} | REAL(16) flash 0/16 vs pro 4/16 -> 이진 일치 12/16(75.0%), 4라벨 일치 {t_tok_r['four_label_agree']*100:.1f}%, kappa={t_tok_r['kappa']:.3f} (한쪽 상수라 p_o=p_e=0.75 -> 정의상 0)\")\n"
            "a_r = R4_ctx['agreement_real_only']['flash_vs_pro']\n"
            "a_p = R4_ctx['agreement_pooled_contrast']['flash_vs_pro']\n"
            "kap_str = 'undefined (0/0)' if a_r['kappa'] is None else f\"{a_r['kappa']:.3f}\"\n"
            "print(f\"  문맥정의 스위트: POOLED(46) kappa={a_p['kappa']:.3f} | REAL(16) 2x2={a_r['table_2x2']} | 이진 일치 {a_r['raw_binary_agree']*100:.1f}% | 4라벨 일치 {a_r['raw_four_label_agree']*100:.1f}% | kappa={kap_str} ({a_r['kappa_status']})\")\n\n"
            "jnames = ['const', 'embed', '1-tok adj', 'flash_lite', 'flash', 'pro']\n"
            "jkeys = ['trivial_constant_token', 'context_free_embed_cos', 'one_tok_neighbor', 'flash_lite', 'flash', 'pro']\n"
            "fig, ax = plt.subplots(figsize=(9.0, 3.5))\n"
            "x = np.arange(len(jnames)); w = 0.25\n"
            "ax.bar(x - w, [R4_ctx['judges'][k]['C0_context_single']['rate']*100 for k in jkeys], w, label='C0 context (10; Q44 is long-range)')\n"
            "ax.bar(x,     [R4_ctx['judges'][k]['C2b_caught_multi']['rate']*100 for k in jkeys], w, label='C2b 15:5 caught (10)')\n"
            "ax.bar(x + w, [R4_ctx['judges'][k]['real_single']['rate']*100 for k in jkeys], w, label='real single_job (16)')\n"
            "ax.set_xticks(x); ax.set_xticklabels(jnames); ax.set_ylim(0, 115)\n"
            "ax.set_ylabel('Rate (%)'); ax.set_title('Surface rules vs LLM judges: 1-tok neighbor gets 9/10 C0 (misses Q44); flash/pro get 10/10')\n"
            "ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3); plt.tight_layout(); plt.show()"
        ),
        md(
            "**해석:**\n"
            "- `[측정 · 통제군 지름길]` 무문맥 임베딩 규칙은 `C0 0/10` (`AUROC 0.331` — `C0`에만 `20/20` 고유 단어를 강제해 코사인이 우연보다 더 낮아진 효과 포함)으로 무너지지만, **직전·직후 1토큰 인접 규칙(`one_tok_neighbor`)은 10개 중 9개 인접 구문 템플릿을 맞혀 `C0 9/10, C2b 10/10, C4 6/6, real 0/16` (`AUROC 0.934`)을 기록**한다. 진짜 다중 토큰 문맥을 요구한 패킷은 장거리 단어 재등장(`Q44`) 1개뿐이며, `flash`와 `pro`는 `Q44`까지 정확히 서술해 `10/10`을 통과했다(`flash_lite`는 `C0 6/10, C2b 4/10, retest 0/4`로 탈락). 즉 **통제군은 무문맥 임베딩뿐 아니라 1토큰 인접 규칙까지 실패하는 장거리 문맥 관계로 짜고 고유 단어 분포도 실제 뉴런과 맞춰야 한다.**\n"
            "- `[측정 · 묶음 대비 효과]` 실제 뉴런 16개 패킷은 바이트 단위로 똑같은데도, 46개 패킷을 **한 세션에 묶어** 채점하자 선명한 `20/20` 구문 통제군과의 대비(batch anchoring) 때문에 `pro`는 `4/16 → 0/16` (`4라벨 유지 11/16`), `flash_lite`는 `3/16 → 8/16` (`4라벨 유지 4/16`)으로 흔들렸다. 따라서 블라인드 감사는 **1패킷 1세션 격리(또는 고정 보정 앵커)**로 돌려야 한다.\n"
            "- `[대수 · 측정]` **$\\kappa$ 퇴화의 두 형태:** 토큰 부류 스위트(`flash 0/16` vs `pro 4/16`)에서는 한쪽 주변합만 상수라 $p_o = p_e = 0.75 < 1$이 되어 **`pro`가 무엇을 답하든 `κ = 0.000`**이 되고, 문맥 스위트(`flash 0/16` vs `pro 0/16`, `pro`는 `5/16 related_dual`)에서는 양쪽 모두 한 클래스만 써 $p_o = p_e = 1$이 되어 **`κ = 0/0`(정의 불가)**이 된다(4라벨 일치는 `6/16 = 37.5%`). 따라서 **`κ` 옆에는 반드시 `2×2` 표와 원시 일치율을 나란히 둔다.**"
        ),
        md(
            "---\n## 4. 교차 계열 블라인드 대조: Claude v1 vs Gemini (`V01..V12`)\n\n"
            "#### Cell 05 · 동일 12패킷 pairwise $\\kappa$ + 95% bootstrap 신뢰구간"
        ),
        code(
            "print('[V01..V12 pairwise Cohen kappa + 95% bootstrap CI (n=12)]')\n"
            "for pair, r in R4_st['v1_cross_family_kappa_ci'].items():\n"
            "    print(f\"  {pair:28s}: kappa={r['kappa']:.3f}  CI=[{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]\")"
        ),
        md(
            "**해석:** 표본이 12패킷(양성 2~3개)뿐이라 대부분 쌍의 95% CI가 **`0`에서 `1`까지** 걸친다. 두 모델 계열 간 편향 유무는 이 표본으로 **`판정 불가`(검정력 부족)**다."
        ),
        md(
            "---\n## 5. `$|a|$` 극 혼합 (`v1` 보존 자료)\n\n"
            "#### Cell 06 · v1 `pole_mixing` (`n_mixed = 11` 뉴런; 한 극만 켜지는 뉴런은 `a`와 `|a|` 예문이 같아 `same_equal = 100%`가 되기 쉬움)"
        ),
        code(
            "pm = R4_v1['pole_mixing']\n"
            "print(f\"두 극이 섞인 뉴런 수: {pm['n_mixed']} / 24\")\n"
            "for j, r in pm['by_judge'].items():\n"
            "    print(f\"  Judge {j}: 혼합 {r['mixed_pole']:.2f} -> |a| {r['mixed_abs']:.2f} (역할 수 증가 {r['mixed_up']*100:.0f}%) | 단일극 same_pole={r['same_pole']:.2f}, same_abs={r['same_abs']:.2f} (same_equal={r['same_equal']*100:.0f}%)\")"
        ),
        md(
            "---\n## 6. Task D: **`bf16` vs `fp32` + `true_noop` 팔**\n\n"
            "소규모 KL을 `bf16` 가중치로 재면 \"천장(`ceil`)이 자기 설명(`own`)보다 복구율이 낮다\"는 이상 현상이 생긴다. 아래는 **같은 188문항**에 **`true_noop`(이전 패스에서 저장해 둔 진짜 활성을 그대로 다시 넣는 대조군)**을 붙여 `bf16`과 `fp32`를 나란히 잰 결과다.\n\n"
            "#### Cell 07 · `bf16` 노이즈 vs `fp32` 실측 (5개 팔 + 95% CI)"
        ),
        code(
            "for dt in ('bfloat16', 'float32'):\n"
            "    print(f'=== {dt} ===')\n"
            "    for sec in ('all_188', 'heldout_96', 'strong_all', 'near_miss_all', 'far_all'):\n"
            "        b = R4_td[dt][sec]\n"
            "        mk = b['mean_kl']\n"
            "        print(f\"  {sec:14s}: zero={mk['zero']:.2e} noop={mk['true_noop']:.2e} ceil={mk['ceil']:.2e} own={mk['own']:.2e} oth={mk['oth']:.2e} | R(ceil)={b['R']['ceil']:+.3f} R(own)={b['R']['own']:+.3f} R(oth)={b['R']['oth']:+.3f}\")\n"
            "fp_all = R4_td['float32']['all_188']\n"
            "fp_h = R4_td['float32']['heldout_96']\n"
            "fp_nm = R4_td['float32']['near_miss_all']\n"
            "print('\\n[fp32 핵심 차이 [95% CI]]')\n"
            "print(f\"  all_188  (oth - own) KL : {fp_all['oth_minus_own_kl']['mean']:+.2e} CI=[{fp_all['oth_minus_own_kl']['ci'][0]:+.2e}, {fp_all['oth_minus_own_kl']['ci'][1]:+.2e}]\")\n"
            "print(f\"  heldout  (oth - own) KL : {fp_h['oth_minus_own_kl']['mean']:+.2e} CI=[{fp_h['oth_minus_own_kl']['ci'][0]:+.2e}, {fp_h['oth_minus_own_kl']['ci'][1]:+.2e}]\")\n"
            "print(f\"  near_miss(own - zero) KL: {fp_nm['own_minus_zero_kl']['mean']:+.2e} CI=[{fp_nm['own_minus_zero_kl']['ci'][0]:+.2e}, {fp_nm['own_minus_zero_kl']['ci'][1]:+.2e}]\")\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))\n"
            "arms = ['zero', 'true_noop', 'ceil', 'own', 'oth']\n"
            "for ax, dt in zip(axes, ('bfloat16', 'float32')):\n"
            "    vals = [R4_td[dt]['all_188']['mean_kl'][a] for a in arms]\n"
            "    ax.bar(arms, vals, color=['#555', '#2a7', '#48c', '#e84', '#c44'])\n"
            "    ax.set_ylabel('Mean KL (all 188 items)'); ax.set_title(f'Task D ({dt} weights) - watch true_noop!')\n"
            "    ax.tick_params(axis='x', rotation=20); ax.grid(axis='y', alpha=0.3)\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "**해석:**\n"
            "- `[측정]` **`bf16`에서는 저장한 진짜 활성을 다시 넣는 `true_noop`조차 `5.70e-4`로 `zero`(`8.00e-4`)의 71%다.**\n"
            "- `[측정]` **`fp32`에서는 `true_noop`이 `2.59e-8`로 떨어지고, `ceil`이 `R=+0.955`로 진짜 천장이 된다.**\n"
            "- `[측정]` `own`은 `R=+0.480`을 복구하지만, **`other neuron` 설명도 `R=+0.410`을 복구하며 두 차이(`oth - own`)의 95% CI가 `0`을 포함한다.** 즉 순위 상관(`0.494 vs 0.044`)에서는 자기 설명이 이기지만, 하류 KL 복구에서는 보정된 평균 이상의 이득이 아직 입증되지 않았다.\n"
            "- `[측정]` 근접 오답에서는 `zero`(`1.82e-6`) 대비 `own`(`1.34e-5`)이 **`+1.16e-5 [+6.17e-6, +1.84e-5]`만큼 손상을 늘린다** — 비율은 크나 절대 크기는 작으므로 `R` 대신 차이로 보고한다."
        ),
        md(
            "---\n## 7. 라이브 실험 셀 — 왜 `bf16`에서는 `no-op`이 뉴런을 끄는 것만큼 흔들리나?\n\n"
            "같은 텐서의 **동일한 비트**를 그대로 복사해 돌려보내면(`clone`) 당연히 KL=0이다. 하지만 실제 실험에서는 이전 패스(다른 배치 크기)에서 **저장해 둔 값**을 다시 써 넣거나, 단 1비트(`1 ULP`)만 달라져도 뒤쪽 행렬곱 전체가 다시 반올림된다.\n\n"
            "#### Cell 08 · `Qwen3-0.6B-Base` L17 상위 활성 12뉴런: `same-bits` vs `bs16 저장값 재주입` vs `1-ULP` vs `배치 크기만 변경` vs `zero` (`~20s`)"
        ),
        code(
            "RUN_LIVE = True\n"
            "if RUN_LIVE:\n"
            "    import torch, neuron_lab as nl\n"
            "    for dt_name, dt in (('bfloat16', torch.bfloat16), ('float32', torch.float32)):\n"
            "        m_l, tok_l = nl.load_model(dtype=dt)\n"
            "        dev_l = next(m_l.parameters()).device\n"
            "        ch16 = nl.wikitext_chunks(tok_l, 'test', n=16, T=128).to(dev_l)\n"
            "        x1 = ch16[3:4]\n"
            "        with torch.inference_mode():\n"
            "            cap16, cap1 = {}, {}\n"
            "            h = nl.layers(m_l)[17].mlp.down_proj.register_forward_pre_hook(lambda mod, inp: cap16.__setitem__('a', inp[0][3, -1].clone()))\n"
            "            lb16 = m_l(ch16).logits[3, -1].float().log_softmax(-1); h.remove()\n"
            "            h = nl.layers(m_l)[17].mlp.down_proj.register_forward_pre_hook(lambda mod, inp: cap1.__setitem__('a', inp[0][0, -1].clone()))\n"
            "            lb1 = m_l(x1).logits[0, -1].float().log_softmax(-1); h.remove()\n"
            "            k_bs = float((lb16.exp() * (lb16 - lb1)).sum().clamp(min=0).item())\n"
            "            top12 = cap1['a'].abs().topk(12).indices.tolist()\n"
            "            k_cl, k_st, k_ulp, k_z = [], [], [], []\n"
            "            for j in top12:\n"
            "                def run_v(val):\n"
            "                    def hk(mod, inp):\n"
            "                        a = inp[0].clone(); a[0, -1, j] = val; return (a,)\n"
            "                    hd = nl.layers(m_l)[17].mlp.down_proj.register_forward_pre_hook(hk)\n"
            "                    try: la = m_l(x1).logits[0, -1].float().log_softmax(-1)\n"
            "                    finally: hd.remove()\n"
            "                    return float((lb1.exp() * (lb1 - la)).sum().clamp(min=0).item())\n"
            "                k_cl.append(run_v(cap1['a'][j]))\n"
            "                k_st.append(run_v(cap16['a'][j]))\n"
            "                k_ulp.append(run_v(torch.nextafter(cap1['a'][j], torch.tensor(float('inf'), device=dev_l, dtype=dt))))\n"
            "                k_z.append(run_v(torch.tensor(0.0, device=dev_l, dtype=dt)))\n"
            "        print(f'[LIVE {dt_name:8s}] same-bits={np.median(k_cl):.2e} | bs16-stored noop={np.median(k_st):.2e} | 1-ULP={np.median(k_ulp):.2e} | bs16-vs-bs1 only={k_bs:.2e} | zero={np.median(k_z):.2e}')\n"
            "        del m_l; torch.cuda.empty_cache()"
        ),
        md(
            "---\n## 8. 개념 `???` 빈칸 (`SHOW_ANSWER = True`로 확인)\n\n"
            "#### Cell 09 · $\\kappa$ 퇴화 조건과 `bf16` 배치/1-ULP 반올림"
        ),
        code(
            "MY_KAPPA_DEGEN = None  # ??? 한 판정자가 16개 모두 '아니오'라면 다른 판정자가 무엇을 답하든 kappa는 왜 항상 0인가?\n"
            "MY_NOOP_WHY = None     # ??? bf16에서 진짜 값에 가까운 값을 다시 넣거나 배치 크기만 바꿨는데 왜 끈 것만큼 KL이 커지나?\n"
            "SHOW_ANSWER = False\n\n"
            "if SHOW_ANSWER:\n"
            "    print('[정답 1] 한 판정자가 상수이면 관측 일치율과 주변합 기대 일치율이 수학적으로 같아져(p_o = p_e) kappa = (p_o - p_e)/(1 - p_e) = 0이 된다. 반드시 2x2 표와 원시 일치율을 함께 본다.')\n"
            "    print('[정답 2] bf16에서는 단 1 ULP 차이나 배치 크기 변화(행렬곱 누적 순서 차이)만 생겨도 뒤쪽 모든 층이 다시 반올림되어 단일 뉴런 절제와 맞먹는 KL 잡음이 생긴다.')\n"
            "else:\n"
            "    print('SHOW_ANSWER=False: 생각을 적은 뒤 True로 바꿔 확인하세요.')"
        ),
        md(
            "---\n## 9. 조작적 정의 조정표\n\n"
            "| 출처 | 보고 수치 (외우지 말 것) | 측정 축 | 원문 핵심 한계 |\n"
            "|---|---|---|---|\n"
            "| Cammarata / Goodfire (2026-10) | ~90% 단일 기능 인상 | 입력 발화 문맥 (상위 예문 중심) | `C2b` 혼합 통제·침묵 사례 누락 시 과대 추정 가능 |\n"
            "| `inneratom` Part 2 (2026-12) | raw **`49.4% [43.7, 54.8]`**, Rogan–Gladen 보정 **`35.9% [25.1, 45.7]`** (`DESCRIPTIVE`) | 입력 발화 문맥 (블라인드 + `C0/C2b/C4`) | `C2b` 포착 **`54.5%`**(자체 기준 70% 미달), 파일럿 후 규칙 변경, 사람 직접 라벨 검증 없음 |\n"
            "| Tigges et al. (2026) | ≥90% 지배적 인과 모드 | 인과 서브서킷 가중 (하류 경로) | 입력 발화 다양성과 양립 가능 |\n"
            "| Anthropic J-lens (2026-11) | ≤1% Type 3 | 출력 벡터($W_{\\text{down}}$) 읽기 | ⑤권에서 직접 재현·비교 |\n\n"
            "---\n## 10. 주장 장부 · 구멍 장부\n\n"
            "| 주장 | 판정 | 근거 |\n"
            "|---|---|---|\n"
            "| 입력 발화·인과 서브서킷·출력 벡터는 서로 다른 측정 축이다 | **유지*** | §9 조정표: 같은 대상이라도 축에 따라 단일 기능 비율과 해석이 달라진다 |\n"
            "| 통제군은 무문맥·1토큰 인접 규칙이 틀리게 짜고 1패킷 1세션으로 격리해야 한다 | **유지** | Cell 04: 임베딩 `0/10`이나 1토큰 규칙이 `9/10` 적중(`Q44`만 실패, `flash`/`pro` `10/10`); 묶음 채점 시 동일 16뉴런 `pro 4/16→0/16` 이동 |\n"
            "| 주변합이 상수면 `κ`는 `0` 또는 `0/0`(정의 불가)으로 퇴화하므로 `2×2` 표·원시 일치율이 필요하다 | **유지** | Cell 04: `POOLED κ=0.744` vs `REAL(16)` 토큰부류 `12/16` (`κ=0.000`), 문맥정의 `16/16` (`4라벨 6/16`, `κ=0/0` 정의 불가) |\n"
            "| `bf16` 가중치에서는 저장된 진짜 값을 다시 넣어도 뉴런을 끌 때의 71%만큼 KL이 든다 | **유지** | Cell 07–08: `bf16` `no-op 5.70e-4` vs `zero 8.00e-4` (`fp32`: `2.59e-8` vs `1.06e-4`) |\n"
            "| 상위 예문으로 쓴 설명은 양성의 절반 가까이를 놓치고 근접 오답에서 손상을 늘린다 | **유지*** | Cell 03 (`43.8–50.0%` 침묵 사례) & Cell 07 (`fp32` `near_miss +1.16e-5 [+6.17e-6, +1.84e-5]`) |\n"
            "| 장문맥 설명이 단문맥보다 근접 오답을 더 잘 가른다 | **보류** | Cell 03: Fisher `p=0.53/0.50`, Wilcoxon `p=0.27/0.26` |\n"
            "| 한 줄 규칙·토큰 임베딩·1토큰 인접 규칙이 맞히는 `C0`만으로 감사를 검증할 수 있다 | **기각** | Cell 04: 상수 규칙 `4/4`, 토큰 부류 `AUROC 1.000`, 1토큰 인접 규칙 `9/10` (`AUROC 0.934`) |\n"
            "| 경량 판정자(`flash_lite`)로 블라인드 감사를 대체할 수 있다 | **기각** | 구 스위트 `C2b 0%`; 문맥 스위트 `C0 6/10, C2b 4/10, retest 0/4` 및 묶음 간 `3/16→8/16` 요동 |\n"
            "| Claude v1 판정에 계열 편향이 없다 | **판정 불가** | Cell 05: `n=12` 패킷, 대부분의 95% CI가 `[0, 1]` |\n"
            "| 자기 설명이 다른 뉴런 설명보다 하류 KL을 더 많이 복구한다 | **미확인** | Cell 07: `fp32` `R=0.480 vs 0.410`, 차이 CI가 `0` 포함 |\n\n"
            "### 구멍 장부\n"
            "- 사전 약정 해시의 독립적 시점 검증을 위해서는 측정 전 별도 커밋/푸시가 필요하다.\n"
            "- 문맥 통제군 10개 중 9개가 1토큰 인접 구문이고 고유 단어(`20/20`) 비복원 추출이 걸려 있어, 후속 감사에서는 장거리 문맥 `C0` 비중을 늘리고 **1패킷 1호출 격리**로 묶음 대비 효과를 제거해야 한다.\n\n"
            "> 완료 판정 후 기억 카드 열기: [workbooks/cards/04_card.md](workbooks/cards/04_card.md)"
        ),
    ]
    nb.cells = cells
    return nb


def main():
    nb = build()
    nbformat.write(nb, NB_PATH)
    print(f"Writing {NB_PATH.name} ({len(nb.cells)} cells)...")
    client = NotebookClient(nb, timeout=240, kernel_name="python3")
    client.execute(cwd=str(ROOT))
    nbformat.write(nb, NB_PATH)
    print(f"Executed and saved {NB_PATH} successfully.")


if __name__ == "__main__":
    main()
