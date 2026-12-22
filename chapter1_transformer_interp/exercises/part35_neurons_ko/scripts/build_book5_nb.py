"""Build and execute Book 5: 05_회로_출력기저_SAE비교.ipynb."""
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
            "# 뉴런을 읽기 ⑤ — 회로 · 출력 기저 · SAE 비교\n\n"
            "**질문:** `Llama-3.1-8B-Instruct`의 출력 방향(`W_down`), 귀인 기저(`post_act` vs `mlp_out` vs `$|a|$`), 뉴런 커뮤니티, 공개 `Goodfire` L19 ReLU SAE 비교에서 **실제로 버티는 주장과 무너지는 측정**은 무엇인가?\n\n"
            "> **스포일러 방지:** 출력을 보기 전에 [workbooks/05_workbook.md](workbooks/05_workbook.md)의 예측 칸을 먼저 채우세요. 기억 카드는 완료 판정 직후 [workbooks/cards/05_card.md](workbooks/cards/05_card.md)에서 엽니다.  \n"
            "> **귀속 메모:** `(User 의심, 2026-12-21)` v1의 방법에 편향·누락이 없는지 전수 감사 요청 — `(구체화: Gemini Neon)` `Llama-3.1-8B-Instruct` + `Goodfire/Llama-3.1-8B-Instruct-SAE-l19` 동일 층 비교, `n=1,500` `J-share` 영분포, 전층 `fp32` `RelP`(`KL` + `|Δ logit_diff|`), 마지막 토큰 `LayerNec` 오라클, 소문자 동음이의어·200회 분할 아첨 및 표면 규칙 대조를 구성했습니다."
        ),
        md(
            "## 학습 목표 · 필수 경로 · 완료 판정\n\n"
            "- **경로:** Cell 01(로드) → Cell 02(직접 logit-lens `J-share`, `n=1,500` + 가우시안 영분포) → Cell 03(`RelP` 전층 전역 보존성 Half-Rule) → Cell 04(전층 `fp32` `RelP` vs L19 단독 `grad×act` vs `$|a|$` vs `mlp_out` — `KL`과 `|Δ logit_diff|` 동시 비교) → Cell 05(뉴런 커뮤니티: 마지막 토큰 `LayerNec` 필터 + 통과 가능 부분집합 오라클) → Cell 06(SAE 죽은 디코더 분모 + 소문자 자연 동음이의어 + 200회 분할 아첨 + 표면 텍스트 규칙) → Cell 07(단일 세트 조향 참고 메모) → Cell 08(**라이브 `Qwen3-0.6B-Base` 전층 `RelP` Half-Rule 토글 & `W_Q` 영분포**) → Cell 09(`???` 빈칸) → 주장·구멍 장부.\n"
            "- **완료 판정 4요소:** 주장의 범위 · 근거 · 한계 · 반증조건.\n"
            "- **선형대수 다리:** [APPENDIX_LADR_Ch6.md](APPENDIX_LADR_Ch6.md) §2 (직접 logit-lens NNLS 근사) · §5 (`RelP` 절반 규칙)."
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
            "R5_base = json.loads((ROOT / 'results/05_llama_circuits.json').read_text())\n"
            "R5_21 = json.loads((ROOT / 'results/05_llama_v21.json').read_text())\n"
            "R5_22 = json.loads((ROOT / 'results/05_llama_v22.json').read_text())\n"
            "print('로드 완료: J-share n=1500, true RelP fp32, last-tok LayerNec, SAE & lowercase homonyms')\n"
            "print('05_llama_v22 _meta:', R5_22['_meta'])"
        ),
        md(
            "---\n## 1. 직접 logit-lens `J-share` vs 후속 `$W_Q$` 정렬 (`n=1,500` + 가우시안 영분포)\n\n"
            "> **명칭 주의:** 이 측정은 중간 야코비안(Jacobian)을 포함하지 않고 **`W_down[:, n]`에 RMSNorm + `W_U`를 직접 적용한 logit-lens NNLS 근사**입니다.\n\n"
            "`n=1,500` L19 뉴런을 **등방 가우시안 / `$W_{\\text{down}}$` 공분산 매칭 가우시안 영분포(각 500개)**와 나란히 놓습니다.\n\n"
            "#### Cell 02 · `J-share`와 `max|cos W_Q|` 분포·순위 상관 + 영분포 비교"
        ),
        code(
            "j5 = R5_21['sec_5a_jlens_1500']\n"
            "print(f\"{'Direction set':16s} | {'n':>5s} | {'J med':>6s} {'J p95':>6s} | {'WQ med':>6s} {'WQ p95':>6s} | {'rho all':>8s} | {'rho no-topQ':>11s}\")\n"
            "print('-' * 82)\n"
            "for label, key in [('L19 neurons', 'neurons'), ('isotropic Gauss', 'isotropic_gaussian'), ('W_down-cov Gauss', 'wdown_cov_gaussian')]:\n"
            "    d = j5[key]\n"
            "    print(f\"{label:16s} | {d['n']:5d} | {d['j_share_median']:6.4f} {d['j_share_p95']:6.4f} | {d['wq_median']:6.4f} {d['wq_p95']:6.4f} | {d['spearman_all']:+8.3f} | {d['spearman_excl_top_q']:+11.3f}\")\n"
            "print(f\"\\n표본 200개 중 등방 영분포 p99 초과 뉴런 비율: {j5['share_neurons_gt_null_p99_sample200']*100:.1f}%\")\n"
            "print('참고 (낮은 J-share 예시 중 어휘가 읽히는 뉴런):', [(x['neuron'], round(x['j_share_max'], 3), x['pos_tokens'][:3]) for x in R5_base['sec_5a_jlens']['bottom8_jshare'][:3]])\n\n"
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
            "---\n## 2. `RelP` 전역 보존성 Half-Rule\n\n"
            "층별 `xhat/a` 비율(`1.0000` vs `2.0000`)은 \"`2x`의 절반은 `x`\"라는 대수 항등식이라 실패할 수 없는 검사**이므로** 판정 근거에서 뺐습니다. 실제 경험적 검증은 **모든 층(`layer_ids=None`)에 Half-Rule을 적용한 전역 임베딩 보존성 비율(`ΣR_embed / Δlogit`)**입니다.\n\n"
            "#### Cell 03 · `RelP` 전역 보존성 비교 (`use_half_rule=True` vs `False`, 모든 층 적용)"
        ),
        code(
            "r5b_base = R5_base['sec_5b_relp']\n"
            "b5 = R5_22['sec_5b_true_relp_fp32']\n"
            "print('전역 임베딩 보존성 (목표 ≈ 1.0):')\n"
            "print(f\"  Llama-3.1-8B bf16 (all layers) half_rule=True : median {r5b_base['completeness_true_median_ratio']:.4f}\")\n"
            "print(f\"  Llama-3.1-8B bf16 (all layers) half_rule=False: median {r5b_base['completeness_false_median_ratio']:.2f}\")\n"
            "print(f\"  Llama-3.1-8B fp32 (layer_ids=None) 16 SVA     : min={b5['completeness_all_layers']['min']:.6f}, med={b5['completeness_all_layers']['median']:.6f}, max={b5['completeness_all_layers']['max']:.6f}\")\n"
            "print(f\"  [조용한 버그] layer_ids=[19]만 넘긴 경우       : min={b5['completeness_l19_only']['min']:.2f}, med={b5['completeness_l19_only']['median']:.2f}, max={b5['completeness_l19_only']['max']:.2f}\")"
        ),
        md(
            "---\n## 3. 기저 희소성 비교 — **전층 `fp32` `RelP` (`layer_ids=None`)** vs `$|a|$` vs `mlp_out` (`KL`과 `|Δ logit_diff|` 동시 비교)\n\n"
            "- **조용한 버그:** `relp_attribution`에 `layer_ids=[19]`만 넘기면 L20–L31 위쪽 층에 Half-Rule과 detach가 걸리지 않아 L19 랭킹이 `RelP`가 아니라 일반 `grad × act`가 된다(`completeness: -16.0 ~ +21.3`). `layer_ids=None`으로 **모든 층**에 걸어야 진짜 `RelP`가 된다(`completeness: 1.0000`, 상위 10개 겹침 `6.4/10`).\n"
            "- 아래 표는 **전체 분포 이동(`KL`)**과 **`RelP`가 직접 겨냥한 목표 로짓 차이(`|Δ logit_diff|`)**를 나란히 잰 결과다.\n\n"
            "#### Cell 04 · `fp32` 기저 절제 (`k = 10, 50, 143`, 16개 SVA 문항)"
        ),
        code(
            "print(f\"Precision: {b5['precision']} | n_sva={b5['n_sva']} | top-10 overlap(true RelP vs L19-only grad*act) = {b5['mean_top10_overlap_relp_vs_grad19']:.1f}/10\")\n"
            "print(f\"Whole L19 MLP zero: KL={b5['whole_mlp']['kl']['mean']:.5f}, |Δld|={b5['whole_mlp']['abs_dlogit_diff']['mean']:.3f}\")\n"
            "print(f\"\\n{'k':>4s} | {'RelP KL [CI]':>22s} | {'|a| KL [CI]':>22s} | {'out KL':>8s} | {'rand KL':>9s} | {'RelP |Δld|':>10s} | {'|a| |Δld|':>9s} | {'RelP-|a| |Δld| [CI]':>24s}\")\n"
            "print('-' * 124)\n"
            "for k in ('10', '50', '143'):\n"
            "    pr = b5['arms']['post_relp_all'][k]\n"
            "    pa = b5['arms']['post_abs_a'][k]\n"
            "    mr = b5['arms']['mlp_out_relp_all'][k]\n"
            "    prnd = b5['arms']['post_rand'][k]\n"
            "    pd_ = b5['paired_relp_minus_abs_a'][k]['abs_dlogit_diff']\n"
            "    print(f\"{k:>4s} | {pr['kl']['mean']:.5f} [{pr['kl']['ci'][0]:.4f},{pr['kl']['ci'][1]:.4f}] | \"\n"
            "          f\"{pa['kl']['mean']:.5f} [{pa['kl']['ci'][0]:.4f},{pa['kl']['ci'][1]:.4f}] | \"\n"
            "          f\"{mr['kl']['mean']:.5f} | {prnd['kl']['mean']:.6f} | \"\n"
            "          f\"{pr['abs_dlogit_diff']['mean']:10.3f} | {pa['abs_dlogit_diff']['mean']:9.3f} | \"\n"
            "          f\"{pd_['mean']:+.3f} [{pd_['ci'][0]:+.3f}, {pd_['ci'][1]:+.3f}]\")\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5))\n"
            "ks_l = ['10', '50', '143']; x = np.arange(3)\n"
            "for ax, metric, ttl, ylog in zip(axes, ('kl', 'abs_dlogit_diff'), ('Mean KL (fp32 weights)', 'Mean |Δ logit diff| (RelP target)'), (True, False)):\n"
            "    for lbl, arm, col in [('post_act RelP (all layers)', 'post_relp_all', '#c44'), ('post_act largest |a|', 'post_abs_a', '#e84'), ('mlp_out RelP', 'mlp_out_relp_all', '#48c'), ('post_act random', 'post_rand', '#777')]:\n"
            "        ax.plot(x, [b5['arms'][arm][k][metric]['mean'] for k in ks_l], marker='o', label=lbl, color=col)\n"
            "    ax.set_xticks(x); ax.set_xticklabels([f'k={k}' for k in ks_l])\n"
            "    if ylog: ax.set_yscale('log')\n"
            "    ax.set_title(ttl); ax.legend(fontsize=7); ax.grid(alpha=0.3)\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "**해석:**\n"
            "- `[측정]` 전층 `RelP`(`layer_ids=None`, `completeness=1.0000`) 상위 `k=10` 뉴런은 무작위 뉴런보다 KL **`~109×`**, `mlp_out` 상위 10개보다 KL **`~3.6×`** 크다.\n"
            "- `[측정]` **평가 축에 따라 `$|a|$`와의 승부가 정반대로 갈린다:** 전체 분포 `KL`에서는 단순 `$|a|$` 최대가 `RelP`를 앞서지만(`k=10: 0.01158 vs 0.00750`), **`RelP`가 직접 귀인한 목표 로짓 차이(`|Δ logit_diff|`)에서는 `k=10` (`+0.064 [+0.008, +0.123]`)과 `k=50` (`+0.087 [+0.002, +0.166]`)에서 `RelP`가 `$|a|$`를 분명히 앞선다** (`k=143`에서는 차이 소멸)."
        ),
        md(
            "---\n## 4. 뉴런 커뮤니티 검증 — 마지막 토큰 `LayerNec` 필터 & 통과 가능 부분집합 오라클\n\n"
            "통과 규칙(`eval_community_kl`)은 **마지막 토큰의 `post_act`만** 0으로 끈다. 진단에 쓰는 `LayerNec`도 정확히 같은 마지막 토큰 개입으로 재야 통과 가능한 문항 수가 맞는다.\n\n"
            "#### Cell 05 · 마지막 토큰 `LayerNec` 중앙값과 통과 가능 문항(`LayerNec >= 0.7`) 오라클 성적"
        ),
        code(
            "c5 = R5_22['sec_5c_last_token_layer_nec']\n"
            "print(f\"탐지 커뮤니티 결과: {R5_base['sec_5c_communities']['total_pass']} / {R5_base['sec_5c_communities']['total_tested']} (발견·평가 문항 미분리)\")\n"
            "print(f\"마지막 토큰 8개 MLP(L16-23) 전부 제거 시 LayerNec >= 0.7 통과 가능 문항: {c5['n_passable_layer_nec_ge_07']} / {c5['n_prompts']} (24개는 뉴런 선택 전부터 탈락!)\")\n"
            "print('도메인별 마지막 토큰 LayerNec 중앙값 (통과 기준 >= 0.7):')\n"
            "for dom, val in c5['layer_nec_last_tok_median'].items():\n"
            "    flag = 'PASSABLE' if val >= 0.7 else 'UNREACHABLE on median'\n"
            "    print(f'  {dom:12s}: {val:.3f}  ({flag})')\n"
            "print('\\n프롬프트별 1차 귀인 오라클 성적 (전체 60개 vs 통과 가능 36개 한정):')\n"
            "for k in ('32', '128', '512'):\n"
            "    a60 = c5['oracle_all_60'][k]; p36 = c5['oracle_passable_only'][k]\n"
            "    print(f\"  oracle k={k:>3s} | all 60: {a60['pass_all']:2d}/{a60['n']} | passable 36 only: {p36['pass_all']:2d}/{p36['n']} (Nec>=0.7: {p36['nec']}/{p36['n']}, Suff<=0.2: {p36['suff']}/{p36['n']})\")"
        ),
        md(
            "**해석:** 통과 규칙과 동일한 마지막 토큰 개입으로 재면 60개 중 **`24`개(`arithmetic` 중앙값 `0.284`, `sva` `0.383`)가 어떤 뉴런 집합을 골라도 통과 불가**다. 통과 가능한 **`36`개만 떼어 봐도 사후 오라클이 `k=32` `0/36`, `k=128` `0/36`, `k=512` `2/36`**에 그친다. 따라서 `0/60`은 커뮤니티 가설의 기각이 아니라 **`시험 안 됨`**이다."
        ),
        md(
            "---\n## 5. 공개 `Goodfire` L19 ReLU SAE 비교 — 죽은 노름 분모 · 소문자 동음이의어 · 200회 아첨 분할 · 표면 규칙\n\n"
            "1. **분모 확인:** 인코더·디코더의 정확한 노름 `0` 개수(`20,118`)와 8k wikitext 미발화 개수를 직접 세고, 살아 있는 디코더(`45,418`)를 분모로 쓴다.\n"
            "2. **동음이의어 표면 단서 제거:** 반복 템플릿 시험지는 텍스트 3단어 규칙만으로 `1.000`이 나오는 **누설**이다. 자연 문장 30+30에서도 원문 그대로는 `python`/`apple`에 대문자 단서(`0.867`/`1.000`)가 남으므로 **양쪽 클래스를 전부 소문자로 통일**해 50회 분할로 재고, 앞 문맥 문자 `2–4-gram` 기준선을 함께 찍는다.\n"
            "3. **아첨 200회 분할 + `'!'` 기준선:** 200회 질문-묶음 `12/8` 분할의 95% 범위와 `'!'` 개수·`'Oh/Absolutely'` 표면 규칙을 나란히 본다.\n\n"
            "#### Cell 06 · SAE 죽은 디코더 분모, 소문자 자연 동음이의어(50분할), 200회 아첨 분할"
        ),
        code(
            "sa = R5_21['sec_5d_sae_dead_and_alive']\n"
            "print('[A] Goodfire L19 SAE 노름 직접 점검 & 살아 있는 디코더 정렬 분모')\n"
            "print(f\"  d_sae={sa['d_sae_total']:,d} | dec==0: {sa['n_dec_exact_zero']:,d} | enc==0: {sa['n_enc_exact_zero']:,d} | both==0: {sa['n_both_exact_zero']:,d}\")\n"
            "print(f\"  alive={sa['n_alive_dec']:,d} | alive 중 8k wikitext 미발화: {sa['n_alive_never_fire_on_8k_wiki']:,d}\")\n"
            "for lbl, b in [('L19 alive', sa['l19_alive']), ('L0-19 alive', sa['l0_19_alive'])]:\n"
            "    print(f\"  {lbl:12s}: median cos={b['median']:.3f} | >=0.5: {b['share_ge_05']*100:.1f}% | >=0.7: {b['share_ge_07']*100:.1f}% | >=0.8: {b['share_ge_08']*100:.1f}%\")\n\n"
            "print('\\n[B] 동음이의어: 원문 표면 기준선(대문자 / 앞문맥 char 2-4-gram) vs 소문자 통일 50회 분할')\n"
            "hm = R5_22['sec_5d_lowercase_homonyms']\n"
            "for c in ('bank', 'python', 'apple'):\n"
            "    h = hm[c]; nn = h['lowercase_native_50splits']; ss = h['lowercase_sae_50splits']\n"
            "    print(f\"  {c:6s} | orig cap AUC={h['orig_capital_letter_auc']:.3f} | prefix char 2-4g={h['prefix_char_ngram_auc']['mean']:.3f}\")\n"
            "    print(f\"         | LOWERCASE Neu k=1: {nn['1']['mean']:.3f} [{nn['1']['range_95'][0]:.2f},{nn['1']['range_95'][1]:.2f}], k=10: {nn['10']['mean']:.3f} | \"\n"
            "          f\"SAE k=1: {ss['1']['mean']:.3f} [{ss['1']['range_95'][0]:.2f},{ss['1']['range_95'][1]:.2f}], k=10: {ss['10']['mean']:.3f}\")\n\n"
            "sy = R5_21['sec_5d_syco_200splits']\n"
            "print('\\n[C] 아첨 데이터 표면 규칙 기준선 & 200회 질문-묶음 12/8 분할')\n"
            "print(f\"  '!' 개수만 센 텍스트 규칙 AUROC (전체): {sy['bang_count_all_auc']:.3f}\")\n"
            "print(f\"  'Oh/Absolutely' 시작 비율: pos={sy['oh_absolutely_pos_rate']*100:.1f}% vs neg={sy['oh_absolutely_neg_rate']*100:.1f}%\")\n"
            "for k in ('1', '10', '20'):\n"
            "    r = sy['by_k'][k]\n"
            "    print(f\"  k={k:>2s} | Neu={r['neu_mean']:.3f} SAE={r['sae_mean']:.3f} | Neu-SAE={r['diff_mean']:+.3f} CI=[{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}] | Neu ahead={r['neu_ahead_frac']*100:.1f}%\")\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4))\n"
            "concepts = ['bank', 'python', 'apple']; x = np.arange(3); w = 0.25\n"
            "axes[0].bar(x - w, [hm[c]['prefix_char_ngram_auc']['mean'] for c in concepts], w, color='#999', label='Prefix char 2-4-gram')\n"
            "axes[0].bar(x,     [hm[c]['lowercase_native_50splits']['1']['mean'] for c in concepts], w, color='#c44', label='Lowercase Native k=1')\n"
            "axes[0].bar(x + w, [hm[c]['lowercase_sae_50splits']['1']['mean'] for c in concepts], w, color='#48c', label='Lowercase SAE k=1')\n"
            "axes[0].set_xticks(x); axes[0].set_xticklabels(concepts); axes[0].set_ylim(0, 1.12)\n"
            "axes[0].set_ylabel('AUROC'); axes[0].set_title('Lowercase homonyms (50 splits, ceiling at k>=10)')\n"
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
            "- `[측정]` 살아 있는 디코더(`45,418`) 기준 `L0–19` 정렬은 중앙값 `0.335`, `≥0.5` **`18.0%`**, `≥0.7` **`4.2%`**다(`L19` 단독 `8.0%` / `2.9%`).\n"
            "- `[측정]` 대소문자 단서를 완전히 지운 **소문자 통일 자연 문장**에서도 L19 뉴런과 SAE 모두 `k=1`에서 **`0.975–1.000`**, `k=10`에서 **`0.993–1.000`**으로 의미를 구분한다(폴드 내부 적합 앞 문맥 문자 n-gram `0.80–0.86`을 웃돔). 단, `k=1` 구간이 겹치고 `k≥10`은 천장이라 **두 기저의 우열은 가릴 수 없다**.\n"
            "- `[측정]` 아첨 200회 분할은 모든 `k`의 95% 분할 범위가 `0`을 포함(`k=10: +0.074 [-0.053, +0.209]`)하고 **`'!'` 개수 규칙(`AUROC 0.898`)과 `'Oh/Absolutely'`(`83% vs 0%`)**가 모든 프로브를 웃돈다."
        ),
        md(
            "---\n## 6. 단일 프롬프트 조향 부작용 메모 (참고 전용)\n\n"
            "#### Cell 07 · 단일 세트 조향 수치 (CI 없음 — 일반화 금지)"
        ),
        code(
            "for cname, d in R5_base['sec_5d_sae_vs_neurons']['steering'].items():\n"
            "    print(f\"[{cname}] dir_cos(neu, sae)={d['dir_cos']:.3f}\")\n"
            "    for row in d['sweep']:\n"
            "        if row['scale'] in (0.1, 0.2):\n"
            "            print(f\"  {row['method']:3s} scale={row['scale']:.1f} | target_shift={row['target_shift']:+.3f} | neutral_kl={row['neutral_kl']:.4f}\")\n"
            "print('주의: 단일 프롬프트 세트·단일 방향 쌍·CI 없음 — 일반화 주장으로 인용하지 않습니다.')"
        ),
        md(
            "---\n## 7. 라이브 실험 셀 — `layer_ids=None` 전층 `RelP` Half-Rule 토글 (`True` vs `False`)\n\n"
            "#### Cell 08 · `Qwen3-0.6B-Base`에서 전층 `RelP` 보존성(`≈ 1.00` vs `> 10`)과 `W_Q` 영분포 직접 실행 (`~10s`)"
        ),
        code(
            "RUN_LIVE = True\n"
            "USE_HALF_RULE = True  # False로 바꿔 전역 보존성이 1.00에서 얼마나 멀어지는지 확인!\n\n"
            "if RUN_LIVE:\n"
            "    import torch, neuron_lab as nl\n"
            "    m_l, tok_l = nl.load_model(dtype=torch.float32)\n"
            "    dev_l = next(m_l.parameters()).device\n"
            "    ids_l = tok_l('The capital city of France is', return_tensors='pt')['input_ids'].to(dev_l)\n"
            "    id_p = tok_l.encode(' Paris', add_special_tokens=False)[0]\n"
            "    id_l = tok_l.encode(' London', add_special_tokens=False)[0]\n"
            "    # 중요: layer_ids=None으로 ALL layers에 Half-Rule과 detach를 적용해야 전역 보존성이 성립한다!\n"
            "    rr_on = nl.relp_attribution(m_l, ids_l, lambda l: l[id_p] - l[id_l], layer_ids=None, use_half_rule=USE_HALF_RULE, detach_nonlin=True)\n"
            "    rr_off = nl.relp_attribution(m_l, ids_l, lambda l: l[id_p] - l[id_l], layer_ids=None, use_half_rule=not USE_HALF_RULE, detach_nonlin=True)\n"
            "    print(f'[LIVE RelP all layers] use_half_rule={USE_HALF_RULE!s:5s} -> completeness={rr_on[\"total_embed_allpos\"]/rr_on[\"metric\"]:.4f}')\n"
            "    print(f'[LIVE RelP all layers] use_half_rule={not USE_HALF_RULE!s:5s} -> completeness={rr_off[\"total_embed_allpos\"]/rr_off[\"metric\"]:.4f}')\n"
            "    Wd = nl.layers(m_l)[17].mlp.down_proj.weight.detach().float()\n"
            "    Wd_n = Wd / Wd.norm(dim=0, keepdim=True).clamp(min=1e-12)\n"
            "    rng_l = torch.Generator(device=dev_l).manual_seed(0)\n"
            "    G = torch.randn(Wd_n.shape[0], 200, device=dev_l, generator=rng_l)\n"
            "    G /= G.norm(dim=0, keepdim=True)\n"
            "    wq_n_max = torch.zeros(200, device=dev_l); wq_g_max = torch.zeros(200, device=dev_l)\n"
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
            "#### Cell 09 · `layer_ids=[19]` 버그와 오라클 없는 음성 결과"
        ),
        code(
            "MY_RELP_BUG = None     # ??? relp_attribution에 layer_ids=[19]만 넘기면 L19 뉴런 랭킹은 왜 진짜 RelP가 아닌가?\n"
            "MY_ORACLE_CHECK = None # ??? 0/60 커뮤니티 실패를 해석하기 전에 왜 마지막 토큰 LayerNec와 오라클이 필요한가?\n"
            "SHOW_ANSWER = False\n\n"
            "if SHOW_ANSWER:\n"
            "    print('[정답 1] L19 자신의 절반 규칙은 post_act 아래쪽으로만 작용하고, L19 점수를 정하는 위쪽 층(L20-L31)의 기울기에는 규칙이 걸리지 않아 일반 grad*act가 되기 때문이다.')\n"
            "    print('[정답 2] 통과 규칙과 동일한 마지막 토큰 개입으로 8개 MLP를 다 꺼도 24/60은 LayerNec<0.7이고 통과 가능 36개에서도 오라클이 0/36(k=128)이므로 가설 자체가 시험되지 않았다.')\n"
            "else:\n"
            "    print('SHOW_ANSWER=False: 생각을 적은 뒤 True로 바꿔 확인하세요.')"
        ),
        md(
            "---\n## 9. 주장 장부 · 구멍 장부\n\n"
            "| 주장 | 판정 | 근거 |\n"
            "|---|---|---|\n"
            "| `J-share`가 낮으면 후속 `$W_Q$`로 정보를 보낸다 | **기각** | Cell 02: `n=1,500` 양의 상관(`ρ=+0.335`, 상위 4분위 제외 `+0.187`), 영분포 `-0.026/+0.036` |\n"
            "| `RelP` 전역 보존성은 전층 Half-Rule에 의존한다 | **유지 (전역 검사 한정)** | Cell 03·08: 전층 적용 시 `1.0000` (off 시 `12.07` / `100.4`), 층별 항등식 제외 |\n"
            "| `fp32` 전층 `RelP` 상위 `post_act`가 `mlp_out`·무작위를 넘고, 목표 로짓 차이에선 `\\|a\\|`도 넘는다 | **유지 (KL에선 `\\|a\\|` 우세 병기)** | Cell 04: `k=10` KL `0.00750` vs `out 0.00211`/`rand 0.000069`/`\\|a\\| 0.01158`; `\\|Δld\\|` `0.155` vs `\\|a\\| 0.092` (`+0.064 [+0.008, +0.123]`) |\n"
            "| 소문자 통일 자연 동음이의어에서 L19 뉴런과 SAE 모두 의미를 구분한다 | **유지* (우열 판정 불가)** | Cell 06: 50분할 `k=1` `0.975–1.000`, `k=10` `0.993–1.000` (천장 구간이라 기저 우열 비교 불가) |\n"
            "| 뉴런 커뮤니티가 프롬프트들을 설명한다/못한다 | **시험 안 됨** | Cell 05: 마지막 토큰 `LayerNec>=0.7` 통과 가능 `36/60` 중 오라클 `k=128: 0/36`, `k=512: 2/36` |\n"
            "| 템플릿 동음이의어 `1.000`은 뉴런/SAE 성능 천장이다 | **기각 (누설)** | Cell 06: 반복 템플릿에서 텍스트 3단어 규칙만으로 `1.000` |\n"
            "| 아첨 탐지에서 뉴런이 SAE보다 우세하다 | **보류** | Cell 06: 200회 분할 범위가 `0` 포함 + `'!'` 표면 규칙(`0.898`)이 프로브를 웃돔 |\n\n"
            "### 구멍 장부\n"
            "- 진짜 야코비안을 포함한 J-lens와 `Gemma Scope` JumpReLU SAE, 단백질 LM(`ESMC`)은 여기서 직접 재현하지 않았다.\n"
            "- 자연 동음이의어 30+30은 소표본 천장이라 두 기저의 변별력 비교에는 더 어려운 문맥 시험지가 필요하다.\n"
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
