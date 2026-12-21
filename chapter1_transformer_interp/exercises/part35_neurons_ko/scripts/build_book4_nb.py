"""Build and execute Book 4 v2.1: 04_설명이_질_수_있나.ipynb (fixes F4.1-F4.8, T1-T6)."""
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
            "# 뉴런을 읽기 ④ (v2.1) — 설명이 질 수 있나\n\n"
            "**질문:** 자연어 설명이 실제로 틀릴 위험이 있는 시험(사전 약정 문장, 다양한 토큰을 가진 기능적 통제군, `real` 전용 $\\kappa$, **`fp32` + `no-op` 팔**)을 통과하는가?\n\n"
            "> **스포일러 방지:** 출력을 보기 전에 [workbooks/04_workbook.md](workbooks/04_workbook.md)의 예측 칸을 먼저 채우세요. 기억 카드는 완료 판정 직후 [workbooks/cards/04_card.md](workbooks/cards/04_card.md)에서 엽니다.  \n"
            "> **귀속·감사 메모:** `(User 의심, 2026-12-21)` \"클로드는 앤스로픽에 의한 AI 연구 사보타주 의혹이 있음. 때문에, 기존에 하던 방식이나 그런 부분에서 의아한 부분이 생기면 바로 물어볼 것\" — `(구체화: Gemini Neon)` 격리된 읽기 전용 Gemini 하위 에이전트 블라인드 감사를 설계했고, 2026-12-22 독립 검수 지적(F4.1–F4.8)을 반영해 **단순 텍스트 규칙 기준선·기능적 다양 `C0`·2층 무작위 초기화 `C4`·`real` 전용 $\\kappa$·`fp32 + no-op` 팔**로 v2.1을 교정했습니다."
        ),
        md(
            "## 학습 목표 · 필수 경로 · 완료 판정\n\n"
            "- **경로:** Cell 01(로드) → Cell 02(v1 기준선) → Cell 03(단문맥 vs 장문맥 검정, `F4.4`/`F4.8`) → Cell 04(통제군 v2 vs v2.1 + 단순 규칙 + `real` 전용 $\\kappa$, `F4.1`/`F4.3`) → Cell 05(교차 계열 12패킷 `κ` CI, `F4.6`) → Cell 06(v1 `$|a|$` 극 혼합, `F4.2` 리터럴 제거) → Cell 07(Task D `bf16` vs `fp32` + `true_noop`, `F4.5`) → Cell 08(**라이브 `bf16` vs `fp32` no-op KL 실험**) → Cell 09(`???` 빈칸) → 조작적 정의 조정표(`F4.7`) · 주장/구멍 장부.\n"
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
            "R4_au = json.loads((ROOT / 'results/04_audit_v21.json').read_text())\n"
            "R4_td = json.loads((ROOT / 'results/04_taskD_fp32_v21.json').read_text())\n"
            "print('로드 완료: 04_descriptions_v2, 04_stats_v21_pre_audit, 04_audit_v21, 04_taskD_fp32_v21')\n"
            "print('주의 (F4.8): 사전 약정 해시와 결과 JSON이 같은 커밋에 들어 있으므로, 해시 자체만으로 시점을 제3자 검증할 수는 없습니다.')"
        ),
        md(
            "---\n## 1. v1 보존 기준선 (`cities` `p99.9` · 무작위 방향)\n\n"
            "#### Cell 02 · `Qwen3-0.6B-Base` L17 v1 기준선 확인"
        ),
        code(
            "ts = R4_v1['truth_scale']\n"
            "print(f\"cities 활성 중 위키 p97 초과: {ts['share_above_p97']*100:.2f}%, p99.9 초과: {ts['share_above_p999']*100:.2f}%\")\n"
            "for name, sc in R4_v1['scores'].items():\n"
            "    print(f\"  {name:24s} | 강/먼 {sc['강/먼']:.3f} | 중/먼 {sc['중/먼']:.3f} | 강/아슬아슬 {sc['강/아슬아슬']:.3f} | 중/아슬아슬 {sc['중/아슬아슬']:.3f}\")"
        ),
        md(
            "---\n## 2. 단문맥(48 tok) vs 장문맥(240 tok) 사전 약정 5+5 경계 테스트 (F4.4, F4.8 교정)\n\n"
            "- `[정의]` 강발화 기준: 보정 분할의 **상위 6번째 활성(`top`)**의 30% 이상 *(v2의 \"코퍼스 최댓값\" 표현 정정)*.\n"
            "- `W/T/L = 16/0/0`은 평균적으로 양성이 근접 오답을 이겼는지만 묻는다. 단문맥 vs 장문맥의 실제 차이는 **Fisher / Wilcoxon 검정과 95% CI**로 본다.\n\n"
            "#### Cell 03 · `short_48` vs `long_240` 검정 통계 및 침묵 사례 누락률"
        ),
        code(
            "cs, cl = R4['commitments']['short_48'], R4['commitments']['long_240']\n"
            "tt = R4_st['short_vs_long_tests']\n"
            "for label, c in [('short_48', cs), ('long_240', cl)]:\n"
            "    print(f\"{label:10s} | pos {c['pos_strong_count']:2d}/{c['pos_total']} ({c['pos_strong_rate']*100:.1f}%) | nm {c['nm_strong_count']:2d}/{c['nm_total']} ({c['nm_strong_rate']*100:.1f}%) | W/T/L={c['wins']}/{c['ties']}/{c['losses']} | quiet_miss={c['quiet_case_miss_rate']*100:.1f}%\")\n"
            "print(f\"\\n[통계 검정 (F4.4)]\")\n"
            "print(f\"  양성 차이 (long - short): {tt['paired_pos_diff_mean']:+.3f} CI=[{tt['paired_pos_diff_ci'][0]:+.3f}, {tt['paired_pos_diff_ci'][1]:+.3f}] | Fisher p={tt['fisher_pos_p']:.3f} | Wilcoxon p={tt['paired_pos_wilcoxon_p']:.3f}\")\n"
            "print(f\"  근접오답 차이           : {tt['paired_nm_diff_mean']:+.3f} CI=[{tt['paired_nm_diff_ci'][0]:+.3f}, {tt['paired_nm_diff_ci'][1]:+.3f}] | Fisher p={tt['fisher_nm_p']:.3f} | Wilcoxon p={tt['paired_nm_wilcoxon_p']:.3f}\")"
        ),
        md(
            "**해석:** 점추정 방향은 장문맥이 조금 좋아 보이지만 **두 차이 모두 95% CI가 0을 포함하고 `p = 0.26–0.53`**이다. 따라서 \"장문맥이 단문맥보다 낫다\"는 **`보류`**로 내려 적는다. 반면 두 조건 모두 양성 예문의 **절반 가까이가 강발화하지 않았다(침묵 사례 누락)**."
        ),
        md(
            "---\n## 3. 블라인드 단일 직무 감사 — 단순 텍스트 규칙·재구축 통제군·`real` 전용 $\\kappa$ (F4.1, F4.3 교정)\n\n"
            "- **v2 구 통제군의 결함:** `C0` 4개가 모두 **동일 토큰 20회 복사**(`' in'`, `' the'`, ...)였고, `C4`는 문맥 없는 0층 임베딩 사영이었다. 그래서 **한 줄 규칙(\"표시 토큰이 모두 같으면 `single_job`\")**이 `C0 4/4, C2b 6/6, C4 4/4`를 모두 맞히고 `real 0/12` — `flash`와 구별할 수 없었다!\n"
            "- **v2.1 재구축 통제군 (44패킷):** `real 16` + `retest 4` + **표면 토큰이 다양한 기능적 `C0 8`**(월, 국가, 주, 수사, 서수, 단위, 방위, 대명사) + **엔트로피 매칭 `C2b 10`**(15:5 혼합) + **실제 2층 무작위 초기화 `Qwen3ForCausalLM` `C4 6`**.\n\n"
            "#### Cell 04 · 구 통제군 vs 재구축 통제군(`04_audit_v21.json`), 단순 규칙 대조, `real` 전용 $\\kappa$"
        ),
        code(
            "print('[A] 단순 상수-토큰 규칙 성적 비교 (F4.1)')\n"
            "print('  OLD v2 :', R4_st['trivial_rule_old_v2'])\n"
            "print('  NEW v21:', R4_st['trivial_rule_new_v21'])\n"
            "print('  Old v2 REAL-only kappa (flash vs pro, n=12):', R4_st['old_v2_real_only_kappa'])\n\n"
            "print('\\n[B] v2.1 재구축 통제군(44패킷) 채점 결과 [95% Clopper-Pearson CI]')\n"
            "for name, r in R4_au['judges'].items():\n"
            "    rg_s = 'N/A' if r['rogan_gladen_single'] is None else f\"{r['rogan_gladen_single']:.2f}\"\n"
            "    print(f\"  {name:22s} | real {r['real_single']['k']:2d}/{r['real_single']['n']} [{r['real_single']['ci'][0]:.2f},{r['real_single']['ci'][1]:.2f}] \"\n"
            "          f\"| C0 {r['C0_functional_single']['k']}/{r['C0_functional_single']['n']} | C2b포착 {r['C2b_caught_multi']['k']:2d}/{r['C2b_caught_multi']['n']} \"\n"
            "          f\"| C4(2L) {r['C4_2L_non_single']['k']}/{r['C4_2L_non_single']['n']} | RG={rg_s} | beats_triv={r['beats_trivial_on_c0_and_c2b']}\")\n\n"
            "print('\\n[C] flash vs pro Cohen kappa: POOLED(통제군 포함) vs REAL ONLY (F4.3)')\n"
            "print('  POOLED (44)   :', R4_au['kappa_all_pooled_contrast']['flash_vs_pro'])\n"
            "print('  REAL-ONLY (16):', R4_au['kappa_real_only']['flash_vs_pro'])\n\n"
            "jnames = ['trivial', 'flash_lite', 'flash', 'pro']\n"
            "jkeys = ['trivial_constant_token', 'flash_lite', 'flash', 'pro']\n"
            "fig, ax = plt.subplots(figsize=(8.0, 3.5))\n"
            "x = np.arange(len(jnames)); w = 0.25\n"
            "ax.bar(x - w, [R4_au['judges'][k]['C0_functional_single']['rate']*100 for k in jkeys], w, label='C0 varied func (target 100%)')\n"
            "ax.bar(x,     [R4_au['judges'][k]['C2b_caught_multi']['rate']*100 for k in jkeys], w, label='C2b 15:5 caught (target 100%)')\n"
            "ax.bar(x + w, [R4_au['judges'][k]['real_single']['rate']*100 for k in jkeys], w, label='real single_job')\n"
            "ax.set_xticks(x); ax.set_xticklabels(jnames); ax.set_ylim(0, 115)\n"
            "ax.set_ylabel('Rate (%)'); ax.set_title('v2.1 rebuilt controls: trivial rule fails C0 (0/8), flash/pro pass')\n"
            "ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3); plt.tight_layout(); plt.show()"
        ),
        md(
            "**해석:**\n"
            "- `[측정]` 재구축된 `C0`(다양한 토큰, 단일 기능)에서 **단순 규칙은 `0/8`로 탈락**, `flash_lite`도 `4/8`로 탈락(`beats_triv=False`), **`flash`와 `pro`만 `C0 8/8, C2b 10/10, C4(2L) 6/6`을 모두 통과**했다.\n"
            "- `[측정]` **하지만 `real` 16개 패킷만 떼어 놓고 보면 `flash`(0/16)와 `pro`(4/16)의 `κ = 0.000`, 4라벨 일치도 `31.3%`다!** 통제군을 섞어 계산한 `POOLED κ = 0.744`는 쉬운 통제군이 만들어 낸 착시였다.\n"
            "- *(참고: 구 v2에서 `flash_lite`가 `C2b 0%`를 찍고 재검사 100%를 기록한 데모는 \"재검사 100% ≠ 신뢰성\"의 좋은 반례로 그대로 유효하다.)*"
        ),
        md(
            "---\n## 4. 교차 계열 블라인드 대조: Claude v1 vs Gemini (`V01..V12`, F4.6 교정)\n\n"
            "#### Cell 05 · 동일 12패킷 pairwise $\\kappa$ + 95% bootstrap 신뢰구간"
        ),
        code(
            "print('[V01..V12 pairwise Cohen kappa + 95% bootstrap CI (n=12)]')\n"
            "for pair, r in R4_st['v1_cross_family_kappa_ci'].items():\n"
            "    print(f\"  {pair:28s}: kappa={r['kappa']:.3f}  CI=[{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]\")"
        ),
        md(
            "**해석:** 표본이 12패킷(양성 2~3개)뿐이라 대부분 쌍의 95% CI가 **`0`에서 `1`까지** 걸친다. 따라서 \"Claude 계열 편향이 없다\"가 아니라 **`판정 불가`(검정력 부족)**가 정직한 결론이다."
        ),
        md(
            "---\n## 5. `$|a|$` 극 혼합 (`v1` 보존 자료, **F4.2 미측정 리터럴 제거**)\n\n"
            "v2 초판 코드가 미측정 상수 `0.0`을 동일 극 대조군 결과처럼 출력하던 버그(F4.2)를 삭제했다. 아래는 보존된 `04_descriptions.json`의 실제 필드(`same_pole`, `same_abs`, `same_equal`)를 직접 읽어 출력한다. *(단, 한 극만 켜지는 뉴런은 `a`와 `|a|`로 뽑은 예문이 같아지기 쉬워 `same_equal=1.0`이 되기 쉽다.)*\n\n"
            "#### Cell 06 · v1 `pole_mixing` (`n_mixed = 11` 뉴런)"
        ),
        code(
            "pm = R4_v1['pole_mixing']\n"
            "print(f\"두 극이 섞인 뉴런 수: {pm['n_mixed']} / 24\")\n"
            "for j, r in pm['by_judge'].items():\n"
            "    print(f\"  Judge {j}: 혼합 {r['mixed_pole']:.2f} -> |a| {r['mixed_abs']:.2f} (역할 수 증가 {r['mixed_up']*100:.0f}%) | 단일극 same_pole={r['same_pole']:.2f}, same_abs={r['same_abs']:.2f} (same_equal={r['same_equal']*100:.0f}%)\")"
        ),
        md(
            "---\n## 6. Task D: **`bf16` vs `fp32` + `true_noop` 팔 (F4.5 교정)**\n\n"
            "v2 초판은 ③권에서 `bf16` 반올림 문제를 지적해 놓고 정작 ④권 Task D는 `bf16` 가중치로 돌렸다. 그 증상은 \"천장(`ceil`)이 자기 설명(`own`)보다 KL 복구가 낮다\"는 이상 현상으로 이미 드러나 있었다. 아래는 **같은 188문항**에 **`true_noop`(진짜 활성을 그대로 다시 넣는 대조군)**을 붙여 `bf16`과 `fp32`를 나란히 잰 결과다.\n\n"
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
            "print(f\"\\n[fp32 핵심 차이 [95% CI]]\")\n"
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
            "- `[측정]` **`bf16`에서는 진짜 활성을 그대로 다시 넣는 `true_noop`조차 `5.70e-4`로 `zero`(`8.00e-4`)의 71%나 됐다.** v2의 Task D KL 숫자는 반올림 잡음이었다.\n"
            "- `[측정]` **`fp32`에서는 `true_noop`이 `2.59e-8`로 떨어지고, `ceil`이 `R=+0.955`로 진짜 천장이 된다.**\n"
            "- `[측정]` `own`은 `R=+0.480`을 복구하지만, **`other neuron` 설명도 `R=+0.410`을 복구하며 두 차이(`oth - own`)의 95% CI가 `0`을 포함한다.** 즉 순위 상관(`0.494 vs 0.044`)에서는 자기 설명이 이기지만, 하류 KL 복구에서는 \"보정된 평균\" 이상의 이득이 아직 입증되지 않았다.\n"
            "- `[측정]` 근접 오답에서는 `zero`(`1.82e-6`) 대비 `own`(`1.34e-5`)이 **`+1.16e-5`만큼 손상을 늘린다** — 비율은 크지만 절대 크기는 작다(분모가 0에 가까워 `R` 대신 **차이**로 보고한다)."
        ),
        md(
            "---\n## 7. 라이브 실험 셀 (T1 — `bf16` vs `fp32` `true_noop` 직접 확인)\n\n"
            "#### Cell 08 · `Qwen3-0.6B-Base` L17 단일 뉴런 `true_noop` KL (`~8s`)"
        ),
        code(
            "RUN_LIVE = True\n"
            "if RUN_LIVE:\n"
            "    import torch, neuron_lab as nl\n"
            "    from transformers import AutoTokenizer\n"
            "    snap = sorted((Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots').iterdir())[-1]\n"
            "    tok_l = AutoTokenizer.from_pretrained(str(snap))\n"
            "    ids_l = tok_l('The capital city of France is Paris, which sits along the Seine.', return_tensors='pt')['input_ids']\n"
            "    for dt_name, dt in (('bfloat16', torch.bfloat16), ('float32', torch.float32)):\n"
            "        m_l, _ = nl.load_model(str(snap), revision=None, dtype=dt)\n"
            "        x = ids_l.to(next(m_l.parameters()).device)\n"
            "        with torch.inference_mode():\n"
            "            lb = m_l(x).logits[0, -1].float().log_softmax(-1)\n"
            "            def noop_hook(mod, inp):\n"
            "                a = inp[0].clone()\n"
            "                return (a,)\n"
            "            hd = nl.layers(m_l)[17].mlp.down_proj.register_forward_pre_hook(noop_hook)\n"
            "            la_n = m_l(x).logits[0, -1].float().log_softmax(-1)\n"
            "            hd.remove()\n"
            "            # Now zero one neuron\n"
            "            def zero_hook(mod, inp):\n"
            "                a = inp[0].clone(); a[0, -1, 100] = 0; return (a,)\n"
            "            hd = nl.layers(m_l)[17].mlp.down_proj.register_forward_pre_hook(zero_hook)\n"
            "            la_z = m_l(x).logits[0, -1].float().log_softmax(-1)\n"
            "            hd.remove()\n"
            "            k_noop = float((lb.exp() * (lb - la_n)).sum().clamp(min=0).item())\n"
            "            k_zero = float((lb.exp() * (lb - la_z)).sum().clamp(min=0).item())\n"
            "        print(f'[LIVE {dt_name:8s}] clone-noop KL={k_noop:.2e} | zero N100 KL={k_zero:.2e}')\n"
            "        del m_l; torch.cuda.empty_cache()\n"
            "    print('  참고: bf16에서 no-op가 큰 이유는 다른 값 패칭·누적 연산의 반올림이 결합될 때 극대화됩니다(Cell 07).')"
        ),
        md(
            "---\n## 8. 개념 `???` 빈칸 (`SHOW_ANSWER = True`로 확인)\n\n"
            "#### Cell 09 · 통제군 포함 `κ` vs `real` 전용 `κ`, 그리고 `true_noop` 진단"
        ),
        code(
            "MY_KAPPA_RISK = None  # ??? '통제군 포함 kappa 0.744'를 그대로 보고하면 어떤 착시가 생기나?\n"
            "MY_NOOP_CHECK = None  # ??? bf16 Task D에서 ceiling이 own보다 낮았던 진짜 이유는?\n"
            "SHOW_ANSWER = False\n\n"
            "if SHOW_ANSWER:\n"
            "    print('[정답 1] 쉬운 통제군이 합의를 끌어올려 실제 뉴런에서의 완전 불일치(real-only kappa=0.000)를 가린다.')\n"
            "    print('[정답 2] 중간값 과대 주입이 아니라 bf16 가중치 반올림 노이즈(no-op도 zero의 71%)였다.')\n"
            "else:\n"
            "    print('SHOW_ANSWER=False: 생각을 적은 뒤 True로 바꿔 확인하세요.')"
        ),
        md(
            "---\n## 9. 조작적 정의 조정표 (F4.7 교정)\n\n"
            "| 출처 | 보고 수치 (외우지 말 것) | 측정 축 | 원문 핵심 한계 |\n"
            "|---|---|---|---|\n"
            "| Cammarata / Goodfire (2026-10) | ~90% 단일 기능 인상 | 입력 발화 문맥 (상위 예문 중심) | `C2b` 혼합 통제·침묵 사례 누락 시 과대 추정 가능 |\n"
            "| `inneratom` Part 2 (2026-12) | raw **`49.4% [43.7, 54.8]`**, Rogan–Gladen 보정 **`35.9% [25.1, 45.7]`** (`DESCRIPTIVE`) | 입력 발화 문맥 (블라인드 + `C0/C2b/C4`) | `C2b` 포착 **`54.5%`**(자체 기준 70% 미달), 파일럿 후 규칙 변경, 사람 직접 라벨 검증 없음 |\n"
            "| Tigges et al. (2026) | ≥90% 지배적 인과 모드 | 인과 서브서킷 가중 (하류 경로) | 입력 발화 다양성과 양립 가능 |\n"
            "| Anthropic J-lens (2026-11) | ≤1% Type 3 | 출력 벡터($W_{\\text{down}}$) 읽기 | ⑤권에서 직접 재현·비교 |\n\n"
            "---\n## 10. 주장 장부 · 구멍 장부 (v2.1 교정판)\n\n"
            "| 주장 | 판정 | 근거 |\n"
            "|---|---|---|\n"
            "| 장문맥 설명이 단문맥보다 근접 오답을 더 잘 가른다 | **보류** | Cell 03: Fisher `p=0.53/0.50`, Wilcoxon `p=0.27/0.26` |\n"
            "| `W/T/L 16/0/0`이면 설명이 개념 전부를 잡았다 | **기각** | Cell 03: 침묵 사례 누락률 `43.8–50.0%` |\n"
            "| 재검사 일치 100%면 신뢰 가능하다 (`flash_lite`) | **기각** | v2 구 감사: `C2b` 포착 `0%`, `retest 100%` |\n"
            "| 단순 텍스트 규칙을 통과 못 하는 `C0`는 감사를 검증한다 | **기각** | Cell 04: 구 `C0`에서 상수-토큰 규칙 `4/4`, 재구축 `C0`에서 `0/8` |\n"
            "| 재구축 통제군 통과(`C0 8/8, C2b 10/10`)면 실제 뉴런 판정도 일치한다 | **기각** | Cell 04: `POOLED κ=0.744` vs **`REAL-ONLY κ=0.000`** (`31.3%` 일치) |\n"
            "| Claude v1 판정에 계열 편향이 없다 | **판정 불가** | Cell 05: `n=12` 패킷, 대부분의 95% CI가 `[0, 1]` |\n"
            "| 설명으로 예측한 값을 끼우면 근접 오답이 안전하게 복구된다 | **기각 (`fp32` 실측)** | Cell 07: `near_miss` `(own - zero) = +1.16e-5` (비율은 크나 절대값은 작음) |\n"
            "| 자기 설명이 다른 뉴런 설명보다 하류 KL을 더 많이 복구한다 | **미확인** | Cell 07: `fp32` `R=0.480 vs 0.410`, 차이 CI가 `0` 포함 |\n\n"
            "### 구멍 장부\n"
            "- 동일 극 대조군은 미실행(F4.2).\n"
            "- 사전 약정 해시의 독립적 시점 검증을 위해서는 측정 전 별도 커밋/푸시가 필요하다(F4.8).\n"
            "- `real` 16개 패킷은 소표본이라 모수 추정이 아니라 판정자 불일치 존재의 증거다.\n\n"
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
