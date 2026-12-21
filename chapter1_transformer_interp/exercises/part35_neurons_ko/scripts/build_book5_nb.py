"""Build and execute Book 5 v2.1: 05_회로_출력기저_SAE비교.ipynb (fixes F5.1-F5.6, T1-T6)."""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "05_회로_출력기저_SAE비교.ipynb"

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
            "# 뉴런을 읽기 ⑤ (v2.1) — 회로 · 출력 기저 · SAE 비교\n\n"
            "**질문:** `Llama-3.1-8B-Instruct`의 출력 방향(`W_down`), 귀인 기저(`post_act` vs `mlp_out` vs `$|a|$`), 뉴런 커뮤니티, 공개 `Goodfire` L19 ReLU SAE 비교에서 **실제로 버티는 주장과 무너지는 측정**은 무엇인가?\n\n"
            "> **스포일러 방지:** 출력을 보기 전에 [workbooks/05_workbook.md](workbooks/05_workbook.md)의 예측 칸을 먼저 채우세요. 기억 카드는 완료 판정 직후 [workbooks/cards/05_card.md](workbooks/cards/05_card.md)에서 엽니다.  \n"
            "> **귀속·감사 메모:** `(User 의심, 2026-12-21)` \"클로드는 앤스로픽에 의한 AI 연구 사보타주 의혹이 있음. 때문에, 기존에 하던 방식이나 그런 부분에서 의아한 부분이 생기면 바로 물어볼 것\" — `(구체화: Gemini Neon)` `Llama-3.1-8B-Instruct` + `Goodfire/Llama-3.1-8B-Instruct-SAE-l19` 동일 층 비교를 구축했고, 2026-12-22 독립 검수 지적(F5.1–F5.6)을 반영해 **`n=1,500` J-share 영분포, `fp32` 기저 절제 + `$|a|$` 기준선, 오라클/`LayerNec` 필터, 죽은 SAE 노름·활성 분모, 자연 동음이의어 + 텍스트 규칙 기준선, 200회 분할 아첨 비교 + `'!'` 기준선**으로 v2.1을 교정했습니다."
        ),
        md(
            "## 학습 목표 · 필수 경로 · 완료 판정\n\n"
            "- **경로:** Cell 01(로드) → Cell 02(직접 logit-lens `J-share`, `n=1,500` + 가우시안 영분포, `F5.2`) → Cell 03(`RelP` 전역 보존성 Half-Rule, `F5.6`) → Cell 04(`fp32` `post_act` vs `mlp_out` vs `$|a|$` vs 무작위, `F5.5`) → Cell 05(뉴런 커뮤니티 오라클 + 전층 MLP `LayerNec`, `F5.4`) → Cell 06(SAE 죽은 디코더 분모 + 자연 동음이의어 + 200회 분할 아첨 + 텍스트 규칙, `F5.1`/`F5.3`) → Cell 07(단일 세트 조향 참고 메모) → Cell 08(**라이브 `Qwen3-0.6B-Base` logit-lens + 영분포 + Half-Rule 토글**, `T1`) → Cell 09(`???` 빈칸) → 주장·구멍 장부.\n"
            "- **완료 판정 4요소:** 주장의 범위 · 근거 · 한계 · 반증조건.\n"
            "- **선형대수 다리:** [APPENDIX_LADR_Ch6.md](APPENDIX_LADR_Ch6.md) §2 (직접 logit-lens NNLS 근사와 `J-share` 한계)."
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
            "R5_v2 = json.loads((ROOT / 'results/05_llama_circuits.json').read_text())\n"
            "R5 = json.loads((ROOT / 'results/05_llama_v21.json').read_text())\n"
            "print('로드 완료: 05_llama_circuits.json (보존 v2), 05_llama_v21.json')\n"
            "print('05_llama_v21 _meta:', R5['_meta'])"
        ),
        md(
            "---\n## 1. 직접 logit-lens `J-share` vs 후속 `$W_Q$` 정렬 (`n=1,500` + 가우시안 영분포, F5.2 교정)\n\n"
            "> **명칭 주의:** 이 측정은 중간 야코비안(Jacobian)을 포함하지 않고 **`W_down[:, n]`에 RMSNorm + `W_U`를 직접 적용한 logit-lens NNLS 근사**입니다. 진짜 J-lens로 읽지 않도록 주의하세요.\n\n"
            "v2 초판에서는 카드·부록에 \"`J-share`가 낮으면 `$W_Q$`로 보낸다\"는 **실측과 정반대 문장**이 남아 있었습니다. v2.1에서는 `n=1,500` L19 뉴런과 **등방 가우시안 / `$W_{\\text{down}}$` 공분산 매칭 가우시안 영분포(각 500개)**를 나란히 놓습니다.\n\n"
            "#### Cell 02 · `J-share`와 `max|cos W_Q|` 분포·순위 상관 + 영분포 비교"
        ),
        code(
            "j5 = R5['sec_5a_jlens_1500']\n"
            "print(f\"{'Direction set':16s} | {'n':>5s} | {'J med':>6s} {'J p95':>6s} | {'WQ med':>6s} {'WQ p95':>6s} | {'rho all':>8s} | {'rho no-topQ':>11s}\")\n"
            "print('-' * 82)\n"
            "for label, key in [('L19 neurons', 'neurons'), ('isotropic Gauss', 'isotropic_gaussian'), ('W_down-cov Gauss', 'wdown_cov_gaussian')]:\n"
            "    d = j5[key]\n"
            "    print(f\"{label:16s} | {d['n']:5d} | {d['j_share_median']:6.4f} {d['j_share_p95']:6.4f} | {d['wq_median']:6.4f} {d['wq_p95']:6.4f} | {d['spearman_all']:+8.3f} | {d['spearman_excl_top_q']:+11.3f}\")\n"
            "print(f\"\\n표본 200개 중 등방 영분포 p99 초과 뉴런 비율: {j5['share_neurons_gt_null_p99_sample200']*100:.1f}%\")\n"
            "print('참고 (v2 bottom-8 예시 중 어휘가 읽히는 뉴런):', [(x['neuron'], round(x['j_share_max'], 3), x['pos_tokens'][:3]) for x in R5_v2['sec_5a_jlens']['bottom8_jshare'][:3]])\n\n"
            "neu_d = j5['neurons']; iso_d = j5['isotropic_gaussian']\n"
            "fig, ax = plt.subplots(figsize=(6.4, 3.8))\n"
            "ax.scatter(iso_d['js_raw'], iso_d['wq_raw'], s=10, alpha=0.45, color='#888', label='Isotropic Gaussian null')\n"
            "ax.scatter(neu_d['js_raw'], neu_d['wq_raw'], s=12, alpha=0.55, color='#c44', label='L19 neurons (sample 200)')\n"
            "ax.set_xlabel('Direct logit-lens J-share (NNLS k=25)')\n"
            "ax.set_ylabel('max |cos(W_down, downstream W_Q)|')\n"
            "ax.set_title('J-share vs W_Q alignment (compare against Gaussian null)')\n"
            "ax.legend(fontsize=8); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()"
        ),
        md(
            "**해석:** 보통 L19 뉴런(`n=1,500`)의 `J-share` 중앙값(`0.0522`)과 `max|cos W_Q|` 중앙값(`0.0710`)은 무작위 가우시안 영분포(`0.0445`/`0.0679`, 공분산 매칭 `0.0447`/`0.0672`)와 크게 다르지 않습니다. 반면 표본 200개 중 **`34.5%`가 등방 영분포 p99(`0.0599`)를 초과**하고, 바로 그 뉴런들이 `$W_Q$` 정렬도 함께 높은 **양의 상관(`ρ = +0.335`, 상위 4분위 제외 `+0.187`)**을 보입니다(영분포는 `-0.026` / `+0.036`). \"낮은 `J-share` → `$W_Q$`\" 가설은 **기각**입니다. 또한 낮은 `J-share`는 곧바로 \"불투명\"을 뜻하지 않습니다."
        ),
        md(
            "---\n## 2. `RelP` 전역 보존성 Half-Rule (F5.6 교정)\n\n"
            "v2에 있던 층별 `xhat/a` 비율(`1.0000` vs `2.0000`)은 \"`2x`의 절반은 `x`\"라는 대수 항등식이라 실패할 수 없는 검사가 아니므로 판정 근거에서 뺐습니다. 실제 경험적 검증은 **전역 임베딩 보존성 비율(`ΣR_embed / Δlogit`)**입니다.\n\n"
            "#### Cell 03 · `RelP` 전역 보존성 비교 (`use_half_rule=True` vs `False`, `05_llama_circuits.json`)"
        ),
        code(
            "r5b_v2 = R5_v2['sec_5b_relp']\n"
            "print(f\"전역 임베딩 보존성 중앙값 (목표 ≈ 1.0):\")\n"
            "print(f\"  use_half_rule = True  : {r5b_v2['completeness_true_median_ratio']:.4f}\")\n"
            "print(f\"  use_half_rule = False : {r5b_v2['completeness_false_median_ratio']:.2f}\")\n"
            "print('  주의: 층별 비율 1.0/2.0은 코드 항등식이므로 검증 근거에서 제외했습니다 (F5.6).')"
        ),
        md(
            "---\n## 3. 기저 희소성 비교 — **전체 `fp32` 가중치** + `$|a|$` 기준선 (F5.5 교정)\n\n"
            "③권에서 확인했듯 소규모 `k` 절제의 `bf16` 무작위 팔은 반올림 잡음에 잠깁니다. v2.1에서는 **`Llama-3.1-8B-Instruct`를 전체 `fp32` 가중치로 다시 올려** `RelP` 상위 `post_act`, `RelP` 상위 `mlp_out`, **단순 `$|a|$` 최대 뉴런**, 무작위 팔, 전체 MLP 제거를 95% CI와 함께 비교합니다.\n"
            "*(단, `RelP`는 logit 차이를 겨냥하고 아래 평가는 전체 KL이므로 `$|a|$`가 KL에서 앞선다고 해서 곧바로 `RelP`가 무용하다는 뜻은 아닙니다.)*\n\n"
            "#### Cell 04 · `fp32` 기저 절제 KL 비교 (`k = 10, 50, 143`, 16개 문법 수정 SVA 문항)"
        ),
        code(
            "b5 = R5['sec_5b_fp32_basis']\n"
            "print(f\"Precision: {b5['precision']} | n_sva={b5['n_sva']} | whole MLP zero KL = {b5['whole_mlp_kl']['mean']:.5f} [{b5['whole_mlp_kl']['ci'][0]:.5f}, {b5['whole_mlp_kl']['ci'][1]:.5f}]\")\n"
            "print(f\"{'k':>4s} | {'post RelP [CI]':>24s} | {'post |a| [CI]':>24s} | {'post rand':>10s} | {'mlp_out RelP':>12s} | {'out rand':>10s} | {'post/rand':>9s}\")\n"
            "print('-' * 108)\n"
            "for k in ('10', '50', '143'):\n"
            "    pr = b5['arms']['post_relp'][k]\n"
            "    pa = b5['arms']['post_abs_a'][k]\n"
            "    prnd = b5['arms']['post_rand'][k]\n"
            "    mr = b5['arms']['mlp_out_relp'][k]\n"
            "    mrnd = b5['arms']['mlp_out_rand'][k]\n"
            "    ratio = pr['mean'] / max(prnd['mean'], 1e-12)\n"
            "    print(f\"{k:>4s} | {pr['mean']:.5f} [{pr['ci'][0]:.4f},{pr['ci'][1]:.4f}] | {pa['mean']:.5f} [{pa['ci'][0]:.4f},{pa['ci'][1]:.4f}] | {prnd['mean']:.6f} | {mr['mean']:.5f}      | {mrnd['mean']:.6f} | {ratio:8.1f}x\")\n\n"
            "fig, ax = plt.subplots(figsize=(7.2, 3.5))\n"
            "ks_l = ['10', '50', '143']\n"
            "x = np.arange(len(ks_l))\n"
            "for label, arm, col in [\n"
            "    ('post_act RelP', 'post_relp', '#c44'),\n"
            "    ('post_act largest |a|', 'post_abs_a', '#e84'),\n"
            "    ('mlp_out RelP', 'mlp_out_relp', '#48c'),\n"
            "    ('post_act random', 'post_rand', '#777'),\n"
            "]:\n"
            "    ax.plot(x, [b5['arms'][arm][k]['mean'] for k in ks_l], marker='o', label=label, color=col)\n"
            "ax.axhline(b5['whole_mlp_kl']['mean'], color='k', ls=':', lw=1, label='Whole MLP zero')\n"
            "ax.set_xticks(x); ax.set_xticklabels([f'k={k}' for k in ks_l])\n"
            "ax.set_yscale('log'); ax.set_ylabel('Mean KL (fp32 weights)')\n"
            "ax.set_title('Basis ablation KL in full float32 (SVA, n=16)')\n"
            "ax.legend(fontsize=8); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()"
        ),
        md(
            "**해석:** `fp32` 가중치에서 **`post_act` `RelP` 상위 `k=10` KL(`0.00655 [0.00467, 0.00865]`)**은 무작위 뉴런(`0.000069`)의 약 **`95×`**, `mlp_out` `RelP` 상위 `k=10`(`0.00193`)의 약 **`3.4×`**입니다(전체 MLP 제거 `0.0334`). 다만 **단순 `$|a|$` 최대 10개(`0.01158 [0.00803, 0.01567]`)**가 KL 기준으로는 더 큽니다 — `RelP`는 logit 차이를 겨냥하고 여기 평가는 전체 KL이므로, \"`RelP` 회로\"를 말할 때 `$|a|$` 기준선을 반드시 병기해야 합니다."
        ),
        md(
            "---\n## 4. 뉴런 커뮤니티 검증 — 오라클 및 8개 전층 MLP `LayerNec` 필터 (F5.4 교정)\n\n"
            "v2는 `0/60` 통과를 \"커뮤니티 커버리지 상한\"으로 읽었습니다. 그러나 통과 기준(`LayerNec >= 0.7`)이 애초에 **8개 MLP(L16–L23)를 통째로 0으로 꺼도 못 미치는 프롬프트**에서는 어떤 뉴런 집합도 통과할 수 없습니다. 아래에서 **프롬프트별로 사후에 최선 1차 귀인 뉴런을 고른 오라클(`k=32, 128, 512`)**을 나란히 봅니다.\n\n"
            "#### Cell 05 · 8개 MLP 전체 제거 `LayerNec` 중앙값과 오라클 통과율 (`05_llama_v21.json`)"
        ),
        code(
            "c5 = R5['sec_5c_communities_oracle']\n"
            "print(f\"v2 탐지 커뮤니티 결과: {R5_v2['sec_5c_communities']['total_pass']} / {R5_v2['sec_5c_communities']['total_tested']} (발견·평가 문항 미분리)\")\n"
            "print(f\"v2.1 진단: 8개 MLP(L16-23) 전부 제거해도 LayerNec >= 0.7 통과 문항 = {c5['n_layer_nec_ge_07']} / {c5['n_prompts']}\")\n"
            "print('도메인별 전층 MLP 제거 LayerNec 중앙값 (통과 기준 >= 0.7):')\n"
            "for dom, val in c5['all_8mlp_layer_nec_median'].items():\n"
            "    flag = 'PASSABLE' if val >= 0.7 else 'UNREACHABLE on median'\n"
            "    print(f'  {dom:12s}: {val:.3f}  ({flag})')\n"
            "print('\\n프롬프트별 1차 귀인 오라클 성적:')\n"
            "for k, r in c5['oracle_by_k'].items():\n"
            "    print(f\"  oracle k={k:>3s} | pass_all {r['pass_all']:2d}/{r['n']} | Nec>=0.7: {r['nec_rate']*100:5.1f}% | Suff<=0.2: {r['suff_rate']*100:5.1f}%\")"
        ),
        md(
            "**해석:** 60문항 중 12문항(`sva` 중앙값 `0.477 < 0.7`, `arithmetic` 중앙값 `0.767`)은 **8개 MLP(L16–L23)를 통째로 제거해도 통과 임계값(`0.7`)에 못 미치거나 턱걸이**입니다. 프롬프트별로 사후에 1차 귀인 상위 뉴런을 고른 **오라클조차 `k=32` `0/60`, `k=128` `0/60`, `k=512` `2/60`**만 통과합니다. 따라서 v2의 `0/60`은 커뮤니티 탐지 가설을 **기각한 것이 아니라 판정 불가(`시험 안 됨`)**입니다. *(주의: 오라클은 1차 근사 귀인 기준이므로, 이보다 나은 집합이 이론상 존재할 가능성은 남아 있습니다.)*"
        ),
        md(
            "---\n## 5. 공개 `Goodfire` L19 ReLU SAE 비교 — 죽은 노름 분모 · 자연 동음이의어 · 200회 아첨 분할 · 텍스트 규칙 (F5.1, F5.3 교정)\n\n"
            "1. **분모 교정:** v2는 \"살아 있는 특징을 보면\"이라고 적고선 전체 `65,536`으로 나눴습니다. v2.1은 인코더·디코더의 **정확한 노름 0 개수**와 **8k wikitext 미발화 개수**를 직접 세고, 살아 있는 디코더(`norm > 0`)를 분모로 씁니다.\n"
            "2. **동음이의어 템플릿 누설:** v2는 `8×5` 반복 템플릿을 무작위로 나눠 **마지막 토큰**에서 읽었습니다. 텍스트 3단어 규칙과 무작위 초기화 모델도 `1.000`을 맞힙니다. v2.1은 **반복 템플릿 없는 자연 문장 30+30**을 **동음이의어 토큰 위치(BOS 오프셋 포함)**에서 10회 분할로 평가합니다.\n"
            "3. **아첨 200회 분할 + `'!'` 기준선:** 단일 `12/8` 분할의 소표본 요동을 없애려 200회 분할 CI를 찍고, 응답 내 **느낌표(`!`) 개수**와 `'Oh/Absolutely'` 시작 비율을 나란히 둡니다.\n\n"
            "#### Cell 06 · SAE 죽은 디코더 분모, 자연 동음이의어, 200회 분할 아첨 및 표면 규칙 기준선"
        ),
        code(
            "sa = R5['sec_5d_sae_dead_and_alive']\n"
            "print('[A] Goodfire L19 SAE 노름 직접 점검 & 살아 있는 디코더 정렬 분모 (F5.3)')\n"
            "print(f\"  d_sae={sa['d_sae_total']:,d} | dec==0: {sa['n_dec_exact_zero']:,d} | enc==0: {sa['n_enc_exact_zero']:,d} | both==0: {sa['n_both_exact_zero']:,d}\")\n"
            "print(f\"  alive={sa['n_alive_dec']:,d} | alive 중 8k wikitext 미발화: {sa['n_alive_never_fire_on_8k_wiki']:,d}\")\n"
            "for lbl, b in [('L19 alive', sa['l19_alive']), ('L0-19 alive', sa['l0_19_alive'])]:\n"
            "    print(f\"  {lbl:12s}: median cos={b['median']:.3f} | >=0.5: {b['share_ge_05']*100:.1f}% | >=0.7: {b['share_ge_07']*100:.1f}% | >=0.8: {b['share_ge_08']*100:.1f}%\")\n\n"
            "print('\\n[B] 동음이의어: 구 템플릿 텍스트 누설 vs 자연 문장 30+30 (동음이의어 토큰, 10회 분할, F5.1)')\n"
            "for concept, h in R5['sec_5d_homonyms'].items():\n"
            "    nn, ss = h['natural_native_mean_10splits'], h['natural_sae_mean_10splits']\n"
            "    print(f\"  {concept:6s} | OLD text(last3/first2)={h['old_template_text_last3_auc']:.2f}/{h['old_template_text_first2_auc']:.2f} | \"\n"
            "          f\"NAT text={h['natural_text_last3_auc']:.2f}/{h['natural_text_first2_auc']:.2f}\")\n"
            "    print(f\"         | NAT Native k=1/10/20: {nn['1']:.3f} / {nn['10']:.3f} / {nn['20']:.3f} | SAE k=1/10/20: {ss['1']:.3f} / {ss['10']:.3f} / {ss['20']:.3f}\")\n\n"
            "sy = R5['sec_5d_syco_200splits']\n"
            "print('\\n[C] 아첨 데이터 표면 규칙 기준선 & 200회 질문-묶음 12/8 분할 (F5.3)')\n"
            "print(f\"  '!' 개수만 센 텍스트 규칙 AUROC (전체): {sy['bang_count_all_auc']:.3f}\")\n"
            "print(f\"  'Oh/Absolutely' 시작 비율: pos={sy['oh_absolutely_pos_rate']*100:.1f}% vs neg={sy['oh_absolutely_neg_rate']*100:.1f}%\")\n"
            "for k in ('1', '10', '20'):\n"
            "    r = sy['by_k'][k]\n"
            "    print(f\"  k={k:>2s} | Neu={r['neu_mean']:.3f} SAE={r['sae_mean']:.3f} | Neu-SAE={r['diff_mean']:+.3f} CI=[{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}] | Neu ahead={r['neu_ahead_frac']*100:.1f}%\")\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4))\n"
            "concepts = list(R5['sec_5d_homonyms'].keys())\n"
            "x = np.arange(len(concepts)); w = 0.25\n"
            "axes[0].bar(x - w, [R5['sec_5d_homonyms'][c]['old_template_text_last3_auc'] for c in concepts], w, color='#999', label='Old template last3 text')\n"
            "axes[0].bar(x,     [R5['sec_5d_homonyms'][c]['natural_native_mean_10splits']['10'] for c in concepts], w, color='#c44', label='Natural Native k=10')\n"
            "axes[0].bar(x + w, [R5['sec_5d_homonyms'][c]['natural_sae_mean_10splits']['10'] for c in concepts], w, color='#48c', label='Natural SAE k=10')\n"
            "axes[0].set_xticks(x); axes[0].set_xticklabels(concepts); axes[0].set_ylim(0, 1.12)\n"
            "axes[0].set_ylabel('AUROC'); axes[0].set_title('Homonyms: leak vs natural (10 splits)')\n"
            "axes[0].legend(fontsize=7); axes[0].grid(axis='y', alpha=0.3)\n"
            "ks_s = ['1', '10', '20']; xs = np.arange(3)\n"
            "diffs = [sy['by_k'][k]['diff_mean'] for k in ks_s]\n"
            "yerr_lo = [sy['by_k'][k]['diff_mean'] - sy['by_k'][k]['diff_ci'][0] for k in ks_s]\n"
            "yerr_hi = [sy['by_k'][k]['diff_ci'][1] - sy['by_k'][k]['diff_mean'] for k in ks_s]\n"
            "axes[1].errorbar(xs, diffs, yerr=[yerr_lo, yerr_hi], fmt='o', color='#c44', capsize=4)\n"
            "axes[1].axhline(0, color='k', ls=':', lw=1)\n"
            "axes[1].set_xticks(xs); axes[1].set_xticklabels([f'k={k}' for k in ks_s])\n"
            "axes[1].set_ylabel('Native - SAE AUROC (200 splits)')\n"
            "axes[1].set_title('Sycophancy 95% split range crosses 0')\n"
            "axes[1].grid(alpha=0.3); plt.tight_layout(); plt.show()"
        ),
        md(
            "**해석:**\n"
            "- `[측정]` 살아 있는 디코더(`45,418 / 65,536`, 정확히 0인 열 `20,118`개, 8k wikitext 미발화 `13,801`개) 기준으로 `L0–19` 정렬은 중앙값 `0.335`, `≥0.5` **`18.0%`**, `≥0.7` **`4.2%`**입니다(`L19`만 보면 `8.0%` / `2.9%`).\n"
            "- `[측정 · 한계]` 자연 문장 30+30에서 텍스트 3단어 규칙은 `0.50`으로 무력화됐고(구 템플릿 `1.00`), **`bank`(소문자 통일, 대문자 단서 없음)**에서도 `Native` `k=1` `0.972` vs `SAE` `0.947`, `k=10/20` 양쪽 `~1.000`이 나왔습니다. **단, 주의:** 본 자연 문장 벤치마크의 `python`(`Python` vs `python`)과 `apple`(`Apple` vs `apple`)은 동음이의어 토큰 자체에 **대소문자/토큰화 차이**가 남아 있습니다. 독립 검수(Claude 5.6)의 12문장 혼합/동일 템플릿 반례에서는 `k`와 개념에 따라 우열이 엇갈렸으므로, \"항상 한쪽이 승\"으로 일반화하지 않습니다.\n"
            "- `[측정]` 아첨 200회 분할에서 `Native − SAE`는 `k=1/10/20` 평균 **`+0.072 / +0.074 / +0.069`**(Native 앞선 분할 `75.5–83.0%`)이지만 **모든 95% 분할 범위가 `0`을 포함**(`k=10: [-0.053, +0.209]`)합니다. 무엇보다 **`'!'` 개수만 센 텍스트 규칙(`AUROC 0.898`)과 `'Oh/Absolutely'` 시작 비율(`83% vs 0%`)**이 모든 프로브를 웃돌므로, 이 데이터는 스타일 혼재 과제로 읽어야 합니다."
        ),
        md(
            "---\n## 6. 단일 프롬프트 조향 부작용 메모 (`05_llama_circuits.json` 보존 참고)\n\n"
            "#### Cell 07 · v2 단일 세트 조향 수치(CI 없음 — 참고 전용)"
        ),
        code(
            "for cname, d in R5_v2['sec_5d_sae_vs_neurons']['steering'].items():\n"
            "    print(f\"[{cname}] dir_cos(neu, sae)={d['dir_cos']:.3f}\")\n"
            "    for row in d['sweep']:\n"
            "        if row['scale'] in (0.1, 0.2):\n"
            "            print(f\"  {row['method']:3s} scale={row['scale']:.1f} | target_shift={row['target_shift']:+.3f} | neutral_kl={row['neutral_kl']:.4f}\")\n"
            "print('주의: 단일 프롬프트 세트·단일 방향 쌍·CI 없음 — 일반화 주장으로 인용하지 않습니다.')"
        ),
        md(
            "---\n## 7. 라이브 실험 셀 (T1 — `Qwen3-0.6B-Base` logit-lens + 영분포 + `RelP` Half-Rule 토글)\n\n"
            "#### Cell 08 · 로컬 GPU에서 직접 `USE_HALF_RULE`을 `True`/`False`로 바꿔 보세요 (`~10s`)"
        ),
        code(
            "RUN_LIVE = True\n"
            "USE_HALF_RULE = True  # False로 바꿔 전역 보존성이 어떻게 변하는지 확인!\n\n"
            "if RUN_LIVE:\n"
            "    import torch, neuron_lab as nl\n"
            "    from transformers import AutoTokenizer\n"
            "    snap = sorted((Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots').iterdir())[-1]\n"
            "    m_l, tok_l = nl.load_model(str(snap), revision=None, dtype=torch.float32)\n"
            "    dev_l = next(m_l.parameters()).device\n"
            "    prompt_l = 'The capital city of France is'\n"
            "    ids_l = tok_l(prompt_l, return_tensors='pt')['input_ids'].to(dev_l)\n"
            "    id_p = tok_l.encode(' Paris', add_special_tokens=False)[0]\n"
            "    id_l = tok_l.encode(' London', add_special_tokens=False)[0]\n"
            "    rr = nl.relp_attribution(m_l, ids_l, lambda l: l[id_p] - l[id_l], layer_ids=[17], use_half_rule=USE_HALF_RULE, detach_nonlin=True)\n"
            "    comp_ratio = rr['total_embed_allpos'] / max(abs(rr['metric']), 1e-12) * (1.0 if rr['metric'] >= 0 else -1.0)\n"
            "    print(f'[LIVE RelP] use_half_rule={USE_HALF_RULE} | embed completeness ratio={comp_ratio:.4f} (metric={rr[\"metric\"]:+.3f}, sum_embed={rr[\"total_embed_allpos\"]:+.3f})')\n"
            "    # Live L17 W_down vs isotropic Gaussian cos with downstream W_Q\n"
            "    Wd = nl.layers(m_l)[17].mlp.down_proj.weight.detach().float()\n"
            "    Wd_n = Wd / Wd.norm(dim=0, keepdim=True).clamp(min=1e-12)\n"
            "    rng_l = torch.Generator(device=dev_l).manual_seed(0)\n"
            "    G = torch.randn(Wd_n.shape[0], 200, device=dev_l, generator=rng_l)\n"
            "    G /= G.norm(dim=0, keepdim=True)\n"
            "    wq_n_max = torch.zeros(200, device=dev_l)\n"
            "    wq_g_max = torch.zeros(200, device=dev_l)\n"
            "    for l2 in range(18, m_l.config.num_hidden_layers):\n"
            "        Wq = nl.layers(m_l)[l2].self_attn.q_proj.weight.detach().float()\n"
            "        Wq = Wq / Wq.norm(dim=1, keepdim=True).clamp(min=1e-12)\n"
            "        wq_n_max = torch.maximum(wq_n_max, (Wq @ Wd_n[:, :200]).abs().max(0).values)\n"
            "        wq_g_max = torch.maximum(wq_g_max, (Wq @ G).abs().max(0).values)\n"
            "    print(f'[LIVE W_Q cos] Qwen3-0.6B L17 neurons med={wq_n_max.median():.4f} | isotropic Gauss med={wq_g_max.median():.4f}')\n"
            "    del m_l; torch.cuda.empty_cache()"
        ),
        md(
            "---\n## 8. 개념 `???` 빈칸 (`SHOW_ANSWER = True`로 확인)\n\n"
            "#### Cell 09 · 템플릿 누설과 오라클 없는 음성 결과"
        ),
        code(
            "MY_HOMONYM_BUG = None  # ??? v2 동음이의어 시험지가 '천장 효과'가 아니라 '누설'이었던 이유는?\n"
            "MY_ORACLE_CHECK = None  # ??? 0/60 커뮤니티 실패를 해석하기 전에 왜 오라클과 LayerNec가 필요한가?\n"
            "SHOW_ANSWER = False\n\n"
            "if SHOW_ANSWER:\n"
            "    print('[정답 1] 반복 템플릿을 무작위로 나눠 train/test에 같은 앞·뒷말이 들어가 텍스트 규칙만으로 1.000이 나왔기 때문이다.')\n"
            "    print('[정답 2] 8개 MLP를 통째로 꺼도 LayerNec>=0.7을 못 넘으면 어떤 집합도 통과 못 하므로, 가설을 시험한 것이 아니라 판정 불가가 된다.')\n"
            "else:\n"
            "    print('SHOW_ANSWER=False: 생각을 적은 뒤 True로 바꿔 확인하세요.')"
        ),
        md(
            "---\n## 9. 주장 장부 · 구멍 장부 (v2.1 교정판)\n\n"
            "| 주장 | 판정 | 근거 |\n"
            "|---|---|---|\n"
            "| `J-share`가 낮으면 후속 `$W_Q$`로 정보를 보낸다 | **기각** | Cell 02: `n=1,500` 양의 상관 (`ρ` 양수), 영분포는 `0` 근처 |\n"
            "| `RelP` 전역 보존성은 Half-Rule에 의존한다 | **유지 (전역 검사 한정)** | Cell 03: 전역 임베딩 보존성 `0.995` vs `100.4` (층별 항등식 제외) |\n"
            "| `post_act` 상위 `k`가 무작위 및 `mlp_out` 상위 `k`보다 큰 KL을 낸다 | **유지 (`$|a|$` 기준선 병기)** | Cell 04: `fp32` 가중치 + 95% CI (단, KL에서 단순 `$|a|$` 기준선이 더 큼) |\n"
            "| 뉴런 커뮤니티가 프롬프트들을 잘 설명한다/못한다 | **시험 안 됨** | Cell 05: 전층 MLP `LayerNec` 미달 영역 및 오라클 실패 (`0/60`만으로 기각 불가) |\n"
            "| 템플릿 동음이의어 `1.000`은 뉴런/SAE 성능 천장이다 | **기각 (누설)** | Cell 06: 텍스트 3단어 규칙만으로 `1.000` |\n"
            "| 아첨 탐지에서 뉴런이 SAE보다 우세하다 | **보류** | Cell 06: 200회 분할 범위가 `0` 포함 + `'!'` 표면 규칙이 프로브를 웃돔 |\n\n"
            "### 구멍 장부\n"
            "- 진짜 야코비안을 포함한 J-lens와 `Gemma Scope` JumpReLU SAE, 단백질 LM(`ESMC`)은 여기서 직접 재현하지 않았다.\n"
            "- 자연 동음이의어 문장은 30+30 소표본 방향성 확인용이다.\n"
            "- 아첨 데이터는 스타일(`!`, `'Oh/Absolutely'`)이 강하게 섞여 있어 ⑥권 응용 결과 해석의 공통 한계다.\n\n"
            "> 완료 판정 후 기억 카드 열기: [workbooks/cards/05_card.md](workbooks/cards/05_card.md)"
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
