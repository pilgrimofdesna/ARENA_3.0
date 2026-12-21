"""Build and execute Book 5 v2: 05_회로_출력기저_SAE비교.ipynb"""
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
            "# 뉴런을 읽기 ⑤ (신설) — 회로 · 출력 기저 · SAE 맞대결\n\n"
            "**핵심 질문:** ④에서는 \"언제 켜지는가(입력)\"만 쟀다. 이제 **`meta-llama/Llama-3.1-8B-Instruct` L19**에서 "
            "**\"켜지면 무엇을 하는가(출력 벡터 $W_{\\text{down}}$)\"**, **\"회로가 정말 뉴런 기저(`post_act`)에서 희소한가(`RelP` · 커뮤니티)\"**, "
            "그리고 **\"Goodfire가 직접 공개한 L19 SAE와 동일 예산으로 겨루면 누가 이기는가\"**를 한 모델 위에서 정면으로 검증한다.\n\n"
            "> **스포일러 방지:** 실행 출력을 보기 전에 [workbooks/05_workbook.md](workbooks/05_workbook.md)의 예측 칸을 먼저 채우세요.  \n"
            "> **장기 목표 연결 (Snowflake):** 네이티브 뉴런과 SAE 중 무엇을 믿어야 할지 \"최신 유행\"이 아니라 **동일 예산 대결**·**커버리지 상한**·**입력-출력 비대칭**으로 판정해야 합니다.  \n"
            "> **v1 → v2 감사 메모 `(User 의심, 2026-12-21)`:** 기존 Claude v1 ⑤([archive_v1/05_반박과_응용_v1.ipynb](archive_v1/05_반박과_응용_v1.ipynb))는 L17 단일층 개입만으로 판단 회로를 부정하고, Goodfire 뉴런과 SAE를 \"재지 않음\"으로 남겼습니다. v2에서는 `Llama-3.1-8B-Instruct` + `Goodfire/Llama-3.1-8B-Instruct-SAE-l19`를 같은 층(L19)에 놓고 직접 겨뤘습니다.  \n"
            "> **모델 선택 노트:** `google/gemma-2-2b`는 HF 라이선스 미승인(403)이어서 사용자 차단 없이 진행하기 위해 `meta-llama/Llama-3.1-8B-Instruct` + 공개 `Goodfire/Llama-3.1-8B-Instruct-SAE-l19`로 통합 실행했습니다. `Gemma Scope JumpReLU` 및 단백질 LM(`ESMC`) 반례는 §5 문헌 맥락으로 수록합니다."
        ),
        md(
            "## 학습 목표, 필수 경로, 완료 판정 (Tutor 규칙)\n\n"
            "- **필수 경로:** Cell 01(로드) → Cell 02(J-lens 출력 벡터 & J-share vs `W_Q`) → Cell 03(RelP 보존성 & **조용한 버그 #1: LRP Half-Rule 100× 폭발**) → Cell 04(`post_act` vs `mlp_out` 인과 희소성) → Cell 05(뉴런 커뮤니티 0/60 커버리지 상한) → Cell 06(SAE vs `W_down` 정렬 & **조용한 버그 #2: dead decoder 30.7%**) → Cell 07(동일 예산 개념 탐지) → Cell 08(동일 예산 조향 선택성) → Cell 09(개념 `???` 빈칸 2개) → 주장·구멍 장부.\n"
            "- **완료 판정 4요소:** 주장의 범위 · 근거 · 한계 · 반증조건을 자기 말로 설명하면 완료([workbooks/05_workbook.md](workbooks/05_workbook.md)).\n"
            "- **기억 대상 규칙:** 소수점 수치는 외우지 않습니다. **결론이 바뀌는 기저 위치(`post_act` vs `mlp_out`)·Half-Rule 대수 관계·커버리지 한계·동일 예산 조건**만 기억합니다.\n"
            "- **선형대수 다리:** [APPENDIX_LADR_Ch6.md](APPENDIX_LADR_Ch6.md) §2 (J-share 최소거리 사영), §5 (쌍선형 `2h(x)` Half-Rule).\n\n"
            "> **2D 직관 (왜 `post_act` 기저가 특별하고 `mlp_out`은 흐려지나?):** 2차원 평면에서 두 개의 축 방향($e_1, e_2$)이 각기 다른 규칙을 담당할 때, 이를 45° 회전한 좌표(`mlp_out` 같은 임의 직교 기저)로 읽으면 한 규칙의 에너지가 두 좌표에 절반씩 번집니다. 비선형 직후(`post_act`)만 축을 보존하는 **특권 기저**입니다."
        ),
        md("#### Cell 01 · 환경과 실측 결과(`05_llama_circuits.json`) 로드"),
        code(
            "import json\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n\n"
            "ROOT = Path.cwd()\n"
            "if not (ROOT / 'neuron_lab.py').exists():\n"
            "    ROOT = Path('ARENA_3.0/chapter1_transformer_interp/exercises/part35_neurons_ko')\n\n"
            "R5 = json.loads((ROOT / 'results/05_llama_circuits.json').read_text())\n"
            "print('=== _meta ===')\n"
            "for k, v in R5['_meta'].items():\n"
            "    print(f'  {k}: {v}')\n"
            "print(f\"\\n모델: {R5['model']} | 기준 층: L{R5['layer']}\")"
        ),
        md(
            "---\n## 1. Anthropic J-lens: 입력이 아니라 **출력 벡터(`W_down[:, n]`)**를 읽으면\n\n"
            "`[정의]` `J-share`는 정규화 출력 벡터 $w = W_{\\text{down}}[:, n] / \\|W_{\\text{down}}[:, n]\\|$를 상위 25개 어휘 방향의 비음수 선형결합(NNLS, $c_t \\ge 0$)으로 설명한 에너지 비율($R^2$)이다.\n"
            "`[측정]` L19에서 사전 등록(RNG=42)한 120개 뉴런의 `J-share` 분포와 후속 층(L20–31) `W_Q` 행들과의 최대 `|cos|` 정렬을 확인한다.\n\n"
            "#### Cell 02 · `J-share` 상위/하위 8개 뉴런, 사분위 층화, `W_Q` 상관"
        ),
        code(
            "s5a = R5['sec_5a_jlens']\n"
            "print(f\"J-share 중앙값: {s5a['j_share_median']:.3f} (평균 {s5a['j_share_mean']:.3f}) | W_Q 최대 |cos| 중앙값: {s5a['wq_median']:.3f}\")\n"
            "print(f\"Spearman(J-share, max|W_Q cos|) = {s5a['spearman_jshare_vs_wq']:+.3f} (p={s5a['spearman_p']:.4f})\")\n\n"
            "print('\\n[J-share 사분위 층화]')\n"
            "for q in s5a['quartiles']:\n"
            "    lo, hi = q['j_share_range']\n"
            "    print(f\"  {q['quartile']} (n={q['n']}): J-share [{lo:.3f}, {hi:.3f}] mean={q['j_share_mean']:.3f} | W_Q mean={q['wq_mean']:.3f}\")\n\n"
            "print('\\n[상위 8개 J-share 뉴런 — 출력 어휘가 놀랍도록 깔끔함]')\n"
            "for r in s5a['top8_jshare']:\n"
            "    side = 'pos' if r['j_share_pos'] >= r['j_share_neg'] else 'neg'\n"
            "    toks = r['pos_tokens'] if side == 'pos' else r['neg_tokens']\n"
            "    print(f\"  N{r['neuron']:5d} ({side}) J-share={r['j_share_max']:.3f} W_Q={r['max_wq_abs_cos']:.3f}(L{r['best_wq_layer']}) -> {toks}\")\n\n"
            "print('\\n[하위 8개 J-share 뉴런 — 대부분 어휘가 불투명]')\n"
            "for r in s5a['bottom8_jshare']:\n"
            "    side = 'pos' if r['j_share_pos'] >= r['j_share_neg'] else 'neg'\n"
            "    toks = r['pos_tokens'] if side == 'pos' else r['neg_tokens']\n"
            "    print(f\"  N{r['neuron']:5d} ({side}) J-share={r['j_share_max']:.3f} W_Q={r['max_wq_abs_cos']:.3f}(L{r['best_wq_layer']}) -> {toks}\")\n\n"
            "fig, ax = plt.subplots(figsize=(6.2, 3.6))\n"
            "ax.scatter(s5a['all_j_shares'], s5a['all_wq_cos'], alpha=0.65, s=22)\n"
            "ax.set_xlabel('J-share max (NNLS vocab R^2, top-25 tokens)')\n"
            "ax.set_ylabel('Max |cos| with downstream W_Q (L20-L31)')\n"
            "ax.set_title(f\"Llama-3.1-8B L19 (n=120): Spearman={s5a['spearman_jshare_vs_wq']:+.3f}\")\n"
            "ax.grid(alpha=0.3); plt.tight_layout(); plt.show()"
        ),
        md(
            "**읽는 법 (솔직한 결과).**\n"
            "- 상위 `J-share` 뉴런들은 눈이 번쩍 뜨일 만큼 깨끗하다: `N1268`(`still/Still/ainda`), `N13844`(`pattern/trend`), `N7961`(`depend/dependency`), `N11906`(`link/click`), `N6708`(`visual/visible`), `N4653`(`periodic/weekly/monthly`), `N6240`(`shouldn/don/不要`), `N3945`(`housing/property`). **다국어 개념까지 한 벡터에 모여 있다!**\n"
            "- 하지만 **120개 전체의 중앙값은 `0.052`로 낮다.** 대부분 뉴런은 단순 25개 어휘 선형결합만으로 설명되지 않는다.\n"
            "- 흥미로운 반전: 흔한 교과서 직관과 달리 `J-share`와 `W_Q` 정렬의 상관은 음수가 아니라 **`+0.265` (`p=0.0034`)**였다(단, 최하위 `N13816`처럼 `J-share 0.038`인데 `W_Q 0.189`로 튀는 사례도 존재). 즉 \"낮은 J-share면 무조건 W_Q만 쓴다\"는 단순 공식은 1차 근사일 뿐, 중간 Jacobian 전체(`J-lens` 원판)와 전-극(±) 분리를 함께 봐야 한다."
        ),
        md(
            "---\n## 2. Transluce RelP & **조용한 버그 #1 (LRP 절반 규칙 누락 시 100× 폭발)**\n\n"
            "`[대수]` SwiGLU 뉴런은 $a = \\sigma(g) \\cdot g \\cdot u$ 쌍선형 곱이다. $\\sigma(g)$를 상수로 고정하고 역전파하면, 오일러 정리상 $g$와 $u$ 두 경로로 각각 $1\\times$씩 흘러 **`2h(x)`(2배 중복 계산)**가 된다. 순전파는 그대로 두고 역전파에만 `0.5`를 곱하는 `_half_detach`(Half-Rule)가 필수다.\n"
            "- 32층을 거치면서 층마다 `2×`가 곱해지면 전역 보존성(`emb_allpos / metric`)이 얼마나 폭발하는지 아래에서 직접 확인한다!\n\n"
            "#### Cell 03 · LRP Half-Rule ON vs OFF 보존성 검사 (`SVA 16 + cities 16`)"
        ),
        code(
            "s5b = R5['sec_5b_relp']\n"
            "print(f\"Half-Rule=True  | 층별 xhat/a 비율 중앙값: {s5b['half_rule_true_ratio_median']:.4f} | 전역 보존성(emb/metric): {s5b['completeness_true_median_ratio']:.4f}\")\n"
            "print(f\"Half-Rule=False | 층별 xhat/a 비율 중앙값: {s5b['half_rule_false_ratio_median']:.4f} | 전역 보존성(emb/metric): {s5b['completeness_false_median_ratio']:.2f}x  <-- 폭발!\")\n\n"
            "print('\\n[처음 4개 SVA 프롬프트 비교]')\n"
            "for i, (t, f) in enumerate(zip(s5b['completeness_true_samples'], s5b['completeness_false_samples'])):\n"
            "    print(f\"  SVA#{i+1}: metric={t['metric']:5.2f} | True emb={t['emb_allpos']:6.2f} ({t['ratio']:.3f}x) | False emb={f['emb_allpos']:7.2f} ({f['ratio']:.1f}x)\")"
        ),
        md(
            "> **조용한 버그 #1 (LRP 절반 규칙 누락):** 코드 한 줄(`_half_detach`)을 빼먹어도 **에러가 전혀 나지 않는다.** 하지만 층마다 `2.000×`씩 중복 누적되어 **32층 전역 귀인 합계가 목표 로짓 차이의 `100.4배`**로 터져 버린다! 반대로 Half-Rule을 켜면 **`1.000×` · 전역 `0.995×`**로 소수점 둘째 자리까지 완벽히 보존된다."
        ),
        md(
            "---\n## 3. 어느 기저에서 회로가 희소한가: `post_act`(뉴런) vs `mlp_out`(잔차 축)\n\n"
            "`[측정]` 같은 L19에서 `RelP` 귀인이 상위 1%에 모이는 집중도와, 실제로 상위 $k$개(또는 동일 비율 1%, 5%)를 0으로 껐을 때의 **`float32` 인과 KL**을 `post_act`(14,336 뉴런)와 `mlp_out`(4,096 잔차 좌표)에서 비교한다.\n\n"
            "#### Cell 04 · 귀인 집중도 & 동일 개수/동일 비율 인과 절제 KL 곡선"
        ),
        code(
            "print(f\"상위 1% 귀인 에너지 집중도: post_act {s5b['top1pct_attr_share_post_act']*100:.1f}% vs mlp_out {s5b['top1pct_attr_share_mlp_out']*100:.1f}%\")\n"
            "klm = s5b['ablation_kl_means']\n"
            "print(f\"\\n{'Budget':>8s} | {'post_act RelP':>14s} {'post_act Rand':>14s} | {'mlp_out RelP':>13s} {'mlp_out Rand':>13s} | {'post/out':>9s}\")\n"
            "print('-' * 82)\n"
            "for k in ['10', '50', '100', '200', 'pct_1', 'pct_5']:\n"
            "    pr, pn, mr, mn = klm['post_act_relp'][k], klm['post_act_rand'][k], klm['mlp_out_relp'][k], klm['mlp_out_rand'][k]\n"
            "    print(f\"{k:>8s} | {pr:14.5f} {pn:14.5f} | {mr:13.5f} {mn:13.5f} | {pr/max(mr,1e-9):8.2f}x\")\n\n"
            "ks = ['10', '50', '100', '200']\n"
            "fig, ax = plt.subplots(figsize=(7, 3.6))\n"
            "ax.plot(ks, [klm['post_act_relp'][k] for k in ks], 'o-', label='post_act (RelP top-k)')\n"
            "ax.plot(ks, [klm['mlp_out_relp'][k] for k in ks], 's-', label='mlp_out (RelP top-k)')\n"
            "ax.plot(ks, [klm['post_act_rand'][k] for k in ks], 'o--', alpha=0.5, label='post_act (random)')\n"
            "ax.plot(ks, [klm['mlp_out_rand'][k] for k in ks], 's--', alpha=0.5, label='mlp_out (random)')\n"
            "ax.set_xlabel('Ablated units k at Layer 19'); ax.set_ylabel('Mean float32 KL')\n"
            "ax.set_title('Causal sparsity: native post_act vs mlp_out basis (16 SVA pairs)')\n"
            "ax.legend(fontsize=8); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()"
        ),
        md(
            "**읽는 법.** `post_act`(비선형 직후 네이티브 뉴런)는 상위 1% 귀인 집중도가 **`17.1%` vs `8.1%` (2.1×)**, 상위 10개 절제 KL이 **`0.00805` vs `0.00214` (3.8×)**, 무작위 대비 **`14.6×`**다! 동일 **비율(1%)**로 맞춰도 **`4.7×`** 더 큰 인과 효과를 가진다. 즉, **\"어디서 뉴런 기저가 희소한가\"의 답은 `mlp_out`이 아니라 `post_act`다.**"
        ),
        md(
            "---\n## 4. 뉴런 커뮤니티(Shilov et al.) & 비희소 커버리지 상한\n\n"
            "Transluce와 Shilov et al.은 \"작은 뉴런 커뮤니티가 특정 프롬프트에서 필요·충분성을 통과할 수 있지만, **일반 프롬프트의 대부분(~90%)은 그런 소수 커뮤니티로 설명되지 않는다**\"고 경고한다.\n"
            "`[측정]` 6개 도메인 × 20 프롬프트(총 120개)에서 L16–23 1차 귀인 상위 32개 동시 출현 z-점수 + `leiden_cpm`으로 커뮤니티를 찾고, `Nec >= 0.7 & LayerNec >= 0.7 & Suff <= 0.2` 3종 KL 기준을 도메인별 10개씩(총 60개) 검증했다.\n\n"
            "#### Cell 05 · 발견된 커뮤니티 통계 & 도메인별 3종 KL 통과율"
        ),
        code(
            "s5c = R5['sec_5c_communities']\n"
            "print(f\"알고리즘: {s5c['method']} | 층: {s5c['layers']} | 허브 제거: {s5c['n_hubs']}개 | 노드 {s5c['n_nodes']}개, 엣지 {s5c['n_edges']}개\")\n"
            "print(f\"발견 커뮤니티: {s5c['n_communities']}개 (상위 크기: {s5c['community_sizes'][:10]})\")\n"
            "print(f\"3종 KL 통과 (Nec>=0.7 & LayerNec>=0.7 & Suff<=0.2): {s5c['total_pass']} / {s5c['total_tested']} ({s5c['pass_rate_of_tested']*100:.1f}%)\")\n\n"
            "print(f\"\\n{'Domain':12s} | {'Match':>6s} {'Pass':>5s} | {'Nec med':>8s} {'LayerNec':>9s} {'Suff med':>9s}\")\n"
            "print('-' * 62)\n"
            "for dom, d in s5c['per_domain'].items():\n"
            "    print(f\"{dom:12s} | {d['n_matched']:>3d}/{d['n_tested']:<2d} {d['n_pass']:>5d} | {d['nec_med']:8.3f} {d['layer_nec_med']:9.3f} {d['suff_med']:9.3f}\")\n\n"
            "doms = list(s5c['per_domain'].keys())\n"
            "x = np.arange(len(doms)); w = 0.25\n"
            "fig, ax = plt.subplots(figsize=(8.8, 3.6))\n"
            "ax.bar(x - w, [s5c['per_domain'][d]['nec_med'] for d in doms], w, label='Nec (target >= 0.7)')\n"
            "ax.bar(x,     [s5c['per_domain'][d]['layer_nec_med'] for d in doms], w, label='LayerNec (target >= 0.7)')\n"
            "ax.bar(x + w, [s5c['per_domain'][d]['suff_med'] for d in doms], w, label='Suff (target <= 0.2)')\n"
            "ax.axhline(0.7, color='tab:blue', ls=':', lw=1)\n"
            "ax.axhline(0.2, color='tab:green', ls=':', lw=1)\n"
            "ax.set_xticks(x); ax.set_xticklabels(doms)\n"
            "ax.set_ylabel('Median float32 KL'); ax.set_title('Neuron Communities 3-way KL (0/60 pass all criteria!)')\n"
            "ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3); plt.tight_layout(); plt.show()"
        ),
        md(
            "**읽는 법 (왜 0/60인가가 핵심!).** `geography`/`python`/`everyday`는 L16–23 전체가 필요하지만(`LayerNec 0.83–1.02`), 발견된 단일 커뮤니티(크기 29–82) 하나만 빼면 손상이 작고(`Nec 0.13–0.25`) 그것만 남기면 불충분하다(`Suff 0.35–0.46`). 반대로 `arithmetic`은 `Suff 0.09`지만 `LayerNec 0.14`라 연산이 L16–23 바깥으로 퍼져 있다.  \n"
            "**Snowflake 함의:** \"소수 커뮤니티 몇 개만 찾아 감시하면 모델 전체를 안전하게 보증할 수 있다\"는 **열거형 안전성 가정은 틀렸다.** (Shilov et al.의 대규모 10.3% 상한과 정확히 같은 방향의 경고!)"
        ),
        md(
            "---\n## 5. Goodfire L19 SAE vs 네이티브 L19 뉴런 맞대결 & **조용한 버그 #2**\n\n"
            "Goodfire가 직접 공개한 **`Goodfire/Llama-3.1-8B-Instruct-SAE-l19`** (`d_sae=65,536`, `resid_post`, `L0≈91`)와 같은 층의 네이티브 뉴런(`14,336`)을 3가지로 겨룬다.\n"
            "1. **Shabalin & Piotrowski 정렬 분포:** 65,536개 SAE 디코더 벡터가 개별 `W_down` 뉴런과 얼마나 겹치는가?\n"
            "2. **동일 예산($k=1,10,20$) 개념 탐지:** 동음이의어 하드 네거티브 3종(`bank`, `python`, `apple`) + 질문 묶음 분할 `sycophancy`.\n"
            "3. **동일 예산($k=10$) 조향 선택성:** 같은 잔차 노름 변화량에서 목표 log-prob 이동 vs 중립 프롬프트 `float32` KL 부작용.\n\n"
            "> **문헌 반례 (맥락):** 다른 아키텍처·도메인에서는 `Gemma Scope JumpReLU`나 단백질 LM(`ESMC`)처럼 SAE가 명확히 비뉴런 특징을 잡아내는 사례가 보고되어 있으므로, 한 모델 결과를 전 도메인으로 일반화하지 않는다.\n\n"
            "#### Cell 06 · SAE 디코더 vs `W_down` 코사인 정렬 히스토그램 + **Silent Bug #2 (`30.7%` dead features)**"
        ),
        code(
            "s5d = R5['sec_5d_sae_vs_neurons']\n"
            "al = s5d['alignment']\n"
            "print(f\"총 SAE 잠재 특징: {al['d_sae']:,d}\")\n"
            "for name, key in [('L19 단독 W_down 대비', 'l19_only'), ('L0..L19 전체 W_down 대비', 'l0_to_l19'), ('무작위 4096D 기준선', 'random_baseline_l19')]:\n"
            "    a = al[key]\n"
            "    print(f\"  {name:24s} | med={a['median']:.3f} p90={a['p90']:.3f} p99={a['p99']:.3f} | >=0.5: {a['share_ge_05']*100:4.1f}% | >=0.7: {a['share_ge_07']*100:4.1f}% | >=0.8: {a['share_ge_08']*100:4.1f}%\")\n\n"
            "dead_bin = al['l19_only']['hist_counts'][0]\n"
            "print(f\"\\n[Silent Bug #2 체크] bin [0.00, 0.05) 개수: {dead_bin:,d} / {al['d_sae']:,d} ({dead_bin/al['d_sae']*100:.1f}%) — 사실상 죽은/영벡터 디코더!\")\n\n"
            "edges = np.array(al['hist_edges'])\n"
            "centers = 0.5 * (edges[:-1] + edges[1:])\n"
            "fig, ax = plt.subplots(figsize=(8.2, 3.6))\n"
            "ax.plot(centers, np.array(al['l19_only']['hist_counts'])/al['d_sae']*100, 'o-', label='Goodfire L19 SAE vs L19 W_down')\n"
            "ax.plot(centers, np.array(al['l0_to_l19']['hist_counts'])/al['d_sae']*100, 's-', label='Goodfire L19 SAE vs L0..L19 W_down')\n"
            "ax.axvline(al['random_baseline_l19']['median'], color='gray', ls='--', label='Random 4096D max-cos baseline')\n"
            "ax.set_xlabel('Max |cos(W_dec, W_down)|'); ax.set_ylabel('Share of 65,536 SAE features (%)')\n"
            "ax.set_title('SAE vs Native alignment (note 30.7% dead bin at 0.00-0.05!)')\n"
            "ax.legend(fontsize=8); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()"
        ),
        md(
            "> **조용한 버그 #2 (공개 SAE의 30.7% 죽은 디코더):** 전체 65,536개 특징 중 **`20,118개(30.7%)`**가 `[0.00, 0.05)` 구간에 몰려 있다! 이는 `W_dec`가 사실상 영벡터인 dead feature가 그대로 저장돼 있기 때문이다. 이를 확인하지 않고 \"중앙값 0.183\"만 보고하면 해석이 왜곡된다. 살아 있는 특징을 보면 L0..L19 기준 `12.5%`는 `>= 0.5`, `2.9%`는 `>= 0.7`로 뉴런과 강하게 정렬(\"변장한 뉴런\")하지만, **대다수는 `0.15–0.45` 구간에 퍼진 진짜 비뉴런 잔차 방향**이다.\n\n"
            "#### Cell 07 · 동일 예산($k=1, 10, 20$) 개념 탐지 대결 (동음이의어 3종 + 아첨)"
        ),
        code(
            "det = s5d['detection']\n"
            "print(f\"{'Benchmark':12s} | {'L0':>5s} | {'k=1 Neu/SAE':>13s} | {'k=10 Neu/SAE':>13s} | {'k=20 Neu/SAE':>13s} | {'ResidLR':>7s}\")\n"
            "print('-' * 78)\n"
            "for bname, d in det.items():\n"
            "    n, s = d['native_neurons'], d['goodfire_sae']\n"
            "    print(f\"{bname:12s} | {d['sae_mean_l0']:5.1f} | {n['1']['auroc']:.3f} / {s['1']['auroc']:.3f} | \"\n"
            "          f\"{n['10']['auroc']:.3f} / {s['10']['auroc']:.3f} | {n['20']['auroc']:.3f} / {s['20']['auroc']:.3f} | {d['resid_lr_ref']['auroc']:7.3f}\")\n"
            "print('\\n[sycophancy FPR@TPR=90% (낮을수록 운영에 안전)]')\n"
            "syc = det['sycophancy']\n"
            "for k in ('1', '10', '20'):\n"
            "    print(f\"  k={k:>2s}: Native={syc['native_neurons'][k]['fpr_at_tpr90']:.3f} vs Goodfire SAE={syc['goodfire_sae'][k]['fpr_at_tpr90']:.3f}\")\n"
            "print(f\"  ResidLR ref: {syc['resid_lr_ref']['fpr_at_tpr90']:.3f}\")"
        ),
        md(
            "**읽는 법 (천장 효과와 진짜 격차).**\n"
            "- `bank` / `python` / `apple` 동음이의어 벤치마크는 `Llama-3.1-8B-Instruct`에서 **둘 다 `k=1`부터 `AUROC=1.000`**(천장 효과 — 변별력이 없는 쉬운 시험지였음을 솔직히 기록한다!).\n"
            "- 진짜 어려운 행동 개념인 **`sycophancy`(질문 묶음 분할)**에서는 **`k=1, 10, 20` 모두 네이티브 뉴런(`0.721 / 0.663 / 0.683`)이 Goodfire SAE(`0.575 / 0.553 / 0.624`)를 앞섰다.**\n"
            "- 하지만 결정적 경고: **둘 다 밀집 선형 프로브(`ResidLR 0.805`)에는 못 미쳤고, `FPR@TPR=90%`는 `0.60–1.00`으로 단독 알람으로 쓰기엔 실전 불가 수준**이다!\n\n"
            "#### Cell 08 · 동일 예산($k=10$) 조향 선택성 (`sycophancy` & `python`)"
        ),
        code(
            "st = s5d['steering']\n"
            "fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))\n"
            "for ax, concept in zip(axes, ['sycophancy', 'python']):\n"
            "    sw = st[concept]['sweep']\n"
            "    neu = [r for r in sw if r['method'] == 'neu']\n"
            "    sae = [r for r in sw if r['method'] == 'sae']\n"
            "    ax.plot([r['neutral_kl'] for r in neu], [r['target_shift'] for r in neu], 'o-', label='Native W_down (k=10)')\n"
            "    ax.plot([r['neutral_kl'] for r in sae], [r['target_shift'] for r in sae], 's-', label='Goodfire SAE W_dec (k=10)')\n"
            "    ax.axhline(0, color='gray', ls=':', lw=1)\n"
            "    ax.set_xlabel('Collateral neutral float32 KL (lower = safer)')\n"
            "    ax.set_ylabel('Target log-prob shift (higher = stronger)')\n"
            "    ax.set_title(f\"{concept} steering (cos={st[concept]['dir_cos']:+.3f})\")\n"
            "    ax.legend(fontsize=8); ax.grid(alpha=0.3)\n"
            "    print(f\"[{concept}] dir_cos(neu,sae)={st[concept]['dir_cos']:+.3f} | @0.15 neu: shift={neu[3]['target_shift']:+.3f}, KL={neu[3]['neutral_kl']:.4f} | sae: shift={sae[3]['target_shift']:+.3f}, KL={sae[3]['neutral_kl']:.4f}\")\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "**읽는 법.** 두 개념 모두 네이티브 `W_down` 방향과 Goodfire SAE `W_dec` 방향이 사실상 직교(`cos = +0.032 / +0.026`)했다. 같은 섭동 노름(`0.15`)에서 **`sycophancy`는 네이티브가 더 큰 이동(`+0.473 vs +0.344`)에 부작용 KL은 3.2배 작았고(`0.0124 vs 0.0395`)**, `python`에서는 SAE 조합이 **오히려 반대 방향(`-0.132`)으로 밀면서 KL은 5.1배 컸다(`0.0680 vs 0.0133`).**  \n"
            "*(범위 한정: 여기서 Goodfire SAE는 `resid_post` `ReLU` 1종만 테스트했다. `Gemma Scope JumpReLU`·트랜스코더·더 큰 `k`나 다른 개념에서는 SAE가 우세할 수 있다.)*\n\n"
            "---\n## 6. 개념 `???` 빈칸 (직접 채워 보고 아래 정답과 비교)\n\n"
            "#### Cell 09 · Half-Rule 전역 누적 배율 & SAE 정렬 해석"
        ),
        code(
            "# 빈칸 1: SwiGLU MLP 32층에서 Half-Rule(0.5)을 빼먹어 층마다 약 1.15배만 과대 계산돼도 전역은 1.15**32? (실측은 100.4x!)\n"
            "# 단일 층의 xhat 귀인이 a 귀인의 정확히 몇 배가 되는가?\n"
            "my_single_layer_ratio = None  # ??? 숫자 하나\n\n"
            "# 빈칸 2: '커뮤니티 통과율 0/60'과 'post_act 상위 10개 절제 KL이 랜덤보다 14.6배 크다'는 양립 가능한가?\n"
            "my_compatible = None  # ??? True 또는 False\n\n"
            "# --- 실행 가능한 정답 확인 ---\n"
            "ref_ratio = round(s5b['half_rule_false_ratio_median'], 1)\n"
            "print(f'[정답 1] Half-Rule 누락 시 단일 층 비율 = {ref_ratio}x (2h(x) 중복 계산!)')\n"
            "print('[정답 2] True! 국소적으로 강한 뉴런(post_act 특권 기저)이 존재하는 것과, 소수 커뮤니티만으로 프롬프트 전체 출력을 완벽히 설명(Suff<=0.2)하는 것은 별개다.')\n"
            "if my_single_layer_ratio is not None:\n"
            "    print('  빈칸 1 체크:', abs(my_single_layer_ratio - ref_ratio) < 0.1)\n"
            "if my_compatible is not None:\n"
            "    print('  빈칸 2 체크:', my_compatible is True)"
        ),
        md(
            "---\n## 7. 주장 장부 · 구멍 장부 · 완료 판정 & 기억 카드\n\n"
            "### 주장 장부 (Book ⑤)\n"
            "| 주장 | 판정 | 근거 |\n"
            "|---|---|---|\n"
            "| 상위 `J-share` 뉴런의 `W_down` 벡터는 어휘상 단일 개념(다국어 포함)으로 읽힌다 | **유지 (소수 상위 꼬리)** | Cell 02: `N1268`(still/ainda), `N13844`(pattern/trend), `N6240`(don/不要) — 단 중앙값 `0.052` |\n"
            "| `J-share`가 낮으면 무조건 후속 `W_Q` 정렬이 높다 | **약화/반전** | Cell 02: `Spearman = +0.265` (단, 최하위 예외 `N13816` `W_Q=0.189`) |\n"
            "| `RelP`에서 Half-Rule을 생략하면 보존성이 조용히 붕괴한다 | **유지 (조용한 버그 #1)** | Cell 03: `1.000x/0.995x` → `2.000x/100.4x` |\n"
            "| `post_act`가 `mlp_out`보다 인과 회로가 훨씬 희소하다 | **유지** | Cell 04: 상위 1% 집중도 `2.1×`, 동일 1% 예산 절제 KL `4.7×` |\n"
            "| 소수 뉴런 커뮤니티가 일반 프롬프트 대부분을 희소 설명한다 | **기각** | Cell 05: 6개 도메인 60문항 중 3종 KL 통과 **`0/60`** |\n"
            "| Goodfire L19 SAE 특징 대부분이 단일 뉴런과 1:1 중복이다 | **기각** | Cell 06: `>=0.7`은 `2.0~2.9%`, 죽은 디코더 `30.7%`(버그 #2), 대다수는 비뉴런 방향 |\n"
            "| 동일 예산(`k=10`) `sycophancy` 탐지·조향에서 네이티브 뉴런이 Goodfire SAE보다 유리하다 | **유지 (L19 범위 한정)** | Cell 07–08: 탐지 `0.663 vs 0.553`, 조향 KL `3.2×~5.1×` 저손상 (단, `ResidLR 0.805`보다 낮음) |\n\n"
            "### 구멍 장부 (⑥과 후속 연구로 넘기는 것)\n"
            "- 동음이의어 3종(`bank`, `python`, `apple`)은 천장(`1.000`)에 걸려 변별력이 없었다 → 더 미묘한 문맥/다중 턴 하드 네거티브가 필요하다.\n"
            "- `Gemma Scope JumpReLU` SAE / Transcoder / 단백질 LM(`ESMC`)처럼 SAE 우세가 보고된 아키텍처는 HF 라이선스 승인 후 별도 대조한다.\n"
            "- `J-lens`는 1차 최종 unembedding 근사였으므로, 중간층 Jacobian 전체 및 양극/음극 동시 활성은 후속 과제로 남긴다.\n\n"
            "### 완료 판정 4요소 체크리스트\n"
            "- [ ] **주장의 범위:** `post_act` vs `mlp_out`, `J-share` 상위 꼬리 vs 중앙값, L19 `ReLU` SAE vs 다른 SAE 아키텍처 범위를 구분한다.\n"
            "- [ ] **근거:** Half-Rule 보존성(`1x vs 2x`), 동일 예산 절제 KL, 커뮤니티 3종 KL(`Nec/LayerNec/Suff`), dead feature 점검을 설명한다.\n"
            "- [ ] **한계:** `0/60` 비희소 커버리지, 동음이의어 천장 효과, `FPR@TPR90` 운영점 붕괴를 설명한다.\n"
            "- [ ] **반증조건:** 어떤 결과가 나오면 \"네이티브 뉴런만으로 충분하다\" 또는 \"뉴런 기저가 무의미하다\"가 깨지는지 적을 수 있다.\n\n"
            "### Tutor 기억 대상 vs 비기억 대상 카드\n"
            "| 기억 대상 (결론을 바꾸는 조건·관계) | 비기억 대상 (판정에서 묻지 않음) |\n"
            "|---|---|\n"
            "| **기저 위치 조건:** `mlp_out`이 아니라 비선형 직후 **`post_act`**가 특권 기저다 | 개별 뉴런 ID(`N1268` 등), `hist_edges` |\n"
            "| **Half-Rule 대수 관계:** 쌍선형 곱의 `2h(x)` 중복 때문에 `0.5`가 없으면 전역 보존성이 폭발한다 | `RelP` 구현 코드 세부 |\n"
            "| **커버리지 조건:** 국소 희소성 존재 ≠ 일반 프롬프트 전수 설명(열거형 안전성 불가) | `tau_nec=0.7`, `tau_suff=0.2` 수치 |\n"
            "| **SAE 데이터 점검 조건:** 공개 SAE에 dead feature가 대량 섞일 수 있으므로 분포 히스토그램부터 확인 | `d_sae=65,536`, 특정 HF repo ID |\n"
            "| **동일 예산 조건:** 뉴런과 SAE를 겨룰 때 개수(`k`)와 섭동 노름(`scale`)을 똑같이 맞춘다 | 정확한 KL/AUROC 소수점 |\n\n"
            "> 다음 권: [06_안전성응용_Snowflake.ipynb](06_안전성응용_Snowflake.ipynb) (`Llama-3.1-8B-Instruct` 역할극 정직 복구 · 제로샷 프로브 · LoRA 가중치 감사 · `reliance` 셰이핑 · **Snowflake 체크리스트**)."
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
