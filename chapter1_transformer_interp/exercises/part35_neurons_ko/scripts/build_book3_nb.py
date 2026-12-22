"""Build and execute Book 3: 03_조금만_남겨도_되나.ipynb."""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "03_조금만_남겨도_되나.ipynb"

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
            "# 뉴런을 읽기 ③ — 조금만 남겨도 되나\n\n"
            "**질문:** \"토큰마다 센 뉴런 일부만 남겨도 손실이 크게 늘지 않는다\"는 주장은 **어떤 모델 계열·학습 단계·분모·마스크·보정 위치·지표·정밀도**에서 성립하고 어디서 달라지는가?\n\n"
            "> **스포일러 방지:** 출력을 보기 전에 [workbooks/03_workbook.md](workbooks/03_workbook.md)의 예측 칸을 먼저 채우세요. 기억 카드는 완료 판정 직후 [workbooks/cards/03_card.md](workbooks/cards/03_card.md)에서 엽니다.  \n"
            "> **귀속 메모:** `(User 의심, 2026-12-21)` v1의 방법에 편향·누락이 없는지 전수 감사 요청 — `(구체화: Gemini Neon)` v1 원본([archive_v1/03_조금만_남겨도_되나_v1.ipynb](archive_v1/03_조금만_남겨도_되나_v1.ipynb))을 보존하고 Base 스케일링, MoE 공유 전문가/라우터, `CATS(|SiLU|)` vs 부호 50% × `FLAP/MaskedFold`, 회전 기저, 정밀도 검사를 구성했습니다."
        ),
        md(
            "## 학습 목표 · 필수 경로 · 완료 판정\n\n"
            "- **경로:** Cell 01(로드) → Cell 02(보정 위치: pos-0) → Cell 03(Base 스케일링 vs post-training 교란 — 손실 예산과 KL 예산 동시 비교) → Cell 04(`fp32` 무작위 회전 4층×5시드) → Cell 05(MoE 공유 전문가 분모 & `held-out k-means`) → Cell 06(같은 50% 예산: `|SiLU(g)|` vs 부호 순서 `g < τ` × `zero`/`FLAP`/`MaskedFold`) → Cell 07(`bf16` vs `fp32` 단일 뉴런 정밀도 순위 상관) → Cell 08(**라이브 실험 셀**) → Cell 09(`???` 빈칸) → 주장·구멍 장부.\n"
            "- **완료 판정 4요소:** 주장의 범위 · 근거 · 한계 · 반증조건.\n"
            "- **선형대수 다리:** [APPENDIX_LADR_Ch6.md](APPENDIX_LADR_Ch6.md) §4 (`|SiLU(g)|` CATS · `FLAP` · `MaskedFold` Eq. 2)."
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
            "R3_base = json.loads((ROOT / 'results/03_sparsity_v2.json').read_text())\n"
            "R3_loc = json.loads((ROOT / 'results/03_sparsity_v21_local.json').read_text())\n"
            "R3_cats = json.loads((ROOT / 'results/03_cats_v22_local.json').read_text())\n"
            "R3_moe = json.loads((ROOT / 'results/03_moe_v21.json').read_text())\n"
            "print('로드 완료: scaling/rotation/precision, cats_vs_signed50, moe_L12')\n"
            "print('cats _meta:', R3_cats['_meta'])"
        ),
        md(
            "---\n## 1. 평균을 어디서 쟀는가 (pos-0 보정 위치)\n\n"
            "문장 조각의 첫 토큰(pos 0)은 선행 문맥이 없어 일부 뉴런 활성이 극단값을 찍는다. 그 위치가 섞인 평균과 제외한 평균을 나란히 본다.\n\n"
            "#### Cell 02 · `zero` vs `mean(pos 0 포함)` vs `mean(pos 0 제외)` (`Qwen3-0.6B-Base`, 7.8% 유지)"
        ),
        code(
            "trap = R3_base['dense_qwen3_06b']['fill_trap_k78']\n"
            "for label, key in [('0으로 대체', 'zero'), ('평균 (pos 0 포함)', 'mean_with_first'), ('평균 (pos 0 제외)', 'mean_skip_first')]:\n"
            "    r = trap[key]\n"
            "    print(f'  {label:18s} | 손실 변화 {r[\"rel\"]*100:+6.1f}% | KL {r[\"kl\"]:.3f}')"
        ),
        md(
            "**해석:** 같은 7.8% 마스크라도 평균을 잰 위치에서 pos 0을 뺐는지에 따라 `mean` 대체가 `zero`보다 나을 수도(`+28.0%`), 훨씬 나쁠 수도(`+155.4%`) 있다."
        ),
        md(
            "---\n## 2. 모델 크기 비교 — Base만 비교 vs post-trained 혼합, 그리고 손실 vs KL 예산\n\n"
            "**동일한 32개 wikitext-103 test 조각** 위에서 Base 3개(`0.6B-Base`, `1.7B-Base`, `4B-Base`)를 비교하고, `4B` post-trained는 별도 대조 행으로 분리했다. 교차점은 **log-log 보간**으로 계산하며, **상대 손실 예산(`+3%`)과 `KL` 예산(`0.1`, `0.2`)을 나란히** 본다.\n\n"
            "#### Cell 03 · Base 3크기 + post-trained 4B 대조 표 (손실 예산 & KL 예산) 및 그래프"
        ),
        code(
            "sc = R3_loc['scaling_same_32chunks']\n"
            "klc = R3_cats['scaling_kl_crossings_r33']\n"
            "print(f\"{'Model':10s} | {'Base loss':>9s} | {'loss +3% [95% CI]':>22s} | {'+3% n/tok':>10s} | {'KL 0.1 frac':>11s} | {'KL 0.2 frac':>11s}\")\n"
            "print('-' * 88)\n"
            "for k in ('0.6B-Base', '1.7B-Base', '4B-Base', '4B-post'):\n"
            "    m = sc[k]; b3 = m['budget_3pct']; kc = klc[k]\n"
            "    print(f\"{k:10s} | {m['clean_loss']:9.3f} | {b3['frac']:.3f} [{b3['ci'][0]:.3f}, {b3['ci'][1]:.3f}] | {b3['neurons_per_token']:10,d} | {kc['kl_01_frac']:11.3f} | {kc['kl_02_frac']:11.3f}\")\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))\n"
            "for k in ('0.6B-Base', '1.7B-Base', '4B-Base', '4B-post'):\n"
            "    ls = '--' if 'post' in k else '-'\n"
            "    cv = sc[k]['curve_zero']\n"
            "    axes[0].plot([r['frac']*100 for r in cv], [r['rel']*100 for r in cv], marker='o', ls=ls, label=k)\n"
            "    axes[1].plot([r['frac']*100 for r in cv], [r['kl'] for r in cv], marker='o', ls=ls, label=k)\n"
            "axes[0].axhline(3.0, color='gray', ls=':', lw=1); axes[0].set_yscale('symlog', linthresh=5)\n"
            "axes[1].axhline(0.1, color='gray', ls=':', lw=1); axes[1].set_yscale('log')\n"
            "for ax in axes: ax.grid(alpha=0.3); ax.legend(fontsize=8); ax.set_xlabel('Kept fraction per layer (%)')\n"
            "axes[0].set_ylabel('Rel loss increase (%)'); axes[0].set_title('Loss budget view (post-trained looks sparser)')\n"
            "axes[1].set_ylabel('KL (nats/tok)'); axes[1].set_title('KL budget view (post-trained needs MORE)')\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "**해석:**\n"
            "- `[측정]` **Base 모델만 비교하면 `+3%` 예산(`0.312 → 0.269 → 0.300`)과 `KL 0.1` 예산(`0.335 → 0.292 → 0.334`) 모두 단조 감소하지 않는다.** 반면 **토큰당 절대 뉴런 수는 `26,865 → 46,299 → 105,085` (`3.91×`)로 분명히 증가**했다.\n"
            "- `[측정]` **`4B-post`는 지표에 따라 결론이 뒤집힌다:** 손실 `+3%` 기준으로는 `0.190`으로 `4B-Base`(`0.300`)보다 희소해 보이지만, **`KL 0.1` 기준으로는 `0.381`로 `4B-Base`(`0.334`)보다 오히려 더 많은 뉴런이 필요하다** *(InnerAtom Part 1: \"Post-training lowers the crossing but raises KL\"; `20.5×` 절대 개수 증가는 `Gemma 3`, `Qwen3` 0.6B→14B는 `6.07×`)*."
        ),
        md(
            "---\n## 3. 특권 기저 대조 — `fp32` 4개 층 × 2개 `k` × 5개 회전 시드\n\n"
            "#### Cell 04 · 네이티브 뉴런 vs 무작위 직교 회전 (`Qwen3-0.6B-Base`, `fp32` 가중치 및 KL, 24조각)"
        ),
        code(
            "rot = R3_loc['rotation_fp32_4layers_5seeds']['rows']\n"
            "print(f\"{'Layer':>5s} {'k':>4s} | {'native KL':>10s} | {'rotated KL (5 seeds)':>22s} | {'ratio':>14s} | {'wins':>7s}\")\n"
            "print('-' * 74)\n"
            "for r in rot:\n"
            "    print(f\"L{r['layer']:2d}   {r['k']:4d} | {r['native_kl']:10.4f} | {r['rot_kl_min']:.4f} - {r['rot_kl_max']:.4f}        | {r['ratio_min']:.2f} - {r['ratio_max']:.2f}x | {r['min_chunks_native_wins']:2d}/{r['n_chunks']}\")"
        ),
        md(
            "**해석:** 4개 층(`L3, L10, L17, L24`) × 2개 `k`(`32, 240`) × 5개 회전 시드 **모든 조합에서 `24/24` 조각 전부** 네이티브 기저의 `fp32` KL이 낮았다(`1.52×–12.50×`). \"MLP `post_act` 축이 무작위 회전 기저보다 희소하다\"는 결론은 강하게 유지된다."
        ),
        md(
            "---\n## 4. MoE 전문가 구성과 라우터 정렬 (`Qwen1.5-MoE-A2.7B`)\n\n"
            "- **원문 표기 맥락:** InnerAtom Part 1에 따르면, **Tigges et al.은 본문에서 공유 전문가를 제외한 선택을 투명하게 밝혔고**(한정어가 빠진 곳은 요약 문장), **Goodfire 자신의 모델에서는 공유 전문가가 활성 폭의 11%라 통합 순위로도 `12.0%`에서 `+2.9%`로 재현**됐다(`+3.19%` vs `+2.86%`). 반면 `Qwen1.5-MoE-A2.7B`는 공유 전문가가 **50%**라 두 표기의 간극이 훨씬 크다.\n"
            "- **라우터 정렬(`η²`):** L12 `~12,240` 토큰(pos 0 제외), fit/held-out 50/50 분할로 공유 전문가와 라우팅 전문가(expert 0) 모두에서 측정했다.\n\n"
            "#### Cell 05 · MoE 분모 대조 + L12 `held-out k-means` vs 라우터"
        ),
        code(
            "mv = R3_base['moe_qwen15_a27b']\n"
            "print('[A] Qwen1.5-MoE-A2.7B 분모 비교 (shared=50%)')\n"
            "print(f\"  공유 전문가만 제거: +{mv['ablate_shared_only']['rel']*100:.1f}% (KL {mv['ablate_shared_only']['kl']:.3f})\")\n"
            "print(f\"  라우팅 60개 전부 제거: +{mv['ablate_routed_only']['rel']*100:.1f}% (KL {mv['ablate_routed_only']['kl']:.3f})\")\n"
            "for r in mv['routed_only_curve']:\n"
            "    if abs(r['routed_keep_frac'] - 0.12) < 1e-3 or abs(r['routed_keep_frac'] - 0.08) < 1e-3:\n"
            "        print(f\"  routed-only kept={r['routed_keep_frac']*100:.0f}% (TRUE removed incl. shared={r['true_removed_incl_shared']*100:.1f}%): +{r['rel']*100:.2f}%\")\n"
            "for r in mv['unified_curve']:\n"
            "    if abs(r['unified_keep_frac'] - 0.08) < 1e-3:\n"
            "        print(f\"  unified     kept={r['unified_keep_frac']*100:.0f}% (TRUE removed={r['true_removed_incl_shared']*100:.1f}%): +{r['rel']*100:.2f}%\")\n\n"
            "print(f\"\\n[B] L12 라우터 vs held-out k-means eta^2 ({R3_moe['n_tokens_total']:,d} tokens, pos-0 제외, fit/held-out 50/50)\")\n"
            "for tag, key in [('shared expert', 'shared_expert_neurons'), ('routed exp 0 ', 'routed_expert0_neurons')]:\n"
            "    b = R3_moe[key]\n"
            "    print(f\"  {tag}: router={b['router']:.4f} | km_held={b['kmeans_heldout']:.4f} | km_same={b['kmeans_same_tokens']:.4f} | rand={b['random']:.4f}\")\n"
            "print('  주의: 단일 층·단일 분할 결과이며 격차(0.012 / 0.007)가 작고 routed exp 0은 라우터 미선택 토큰까지 밀집 평가했습니다.')"
        ),
        md(
            "---\n## 5. 조용한 버그: 같은 50% 예산인데 **부호 순서(`g < τ`)** vs **크기 순서(`|SiLU(g)| < τ`)**\n\n"
            "다음 두 가지 가지치기 코드는 겉보기에 비슷하고 **둘 다 정확히 층별 하위 50%를 자른다**:\n"
            "```python\n"
            "# (A) 부호 순서 (signed-gate / CG-Fold, arXiv:2612.21007 §5.2가 역효과로 거부)\n"
            "pruned = (g < tau_signed)            # == (torch.sigmoid(g) < tau_sig)\n"
            "# (B) 활성 크기 순서 (논문이 제안한 CATS)\n"
            "pruned = (F.silu(g).abs() < tau_cats)\n"
            "```\n"
            "`sigmoid(g)`는 단조 함수라서 (A)는 닫힌 게이트(`g < 0`)만 100% 잘라낸다. 그런데 **`|SiLU(g)|`는 $g \\approx -1.28$에서 `0.278`까지 커졌다가 양쪽으로 0으로 내려간다** — (A)는 닫힌 게이트의 큰 음수 누설을 통째로 버리고 0 근처만 남긴다.\n"
            "채움 방식도 두 가지를 나란히 잰다: **`FLAP`**(비조건 평균 $p\\cdot\\mu_{\\text{cond}}$를 **모든 토큰**에 더함) vs **`MaskedFold` Eq. 2**(조건부 평균 $\\mu_{\\text{cond}} = \\mathbb{E}[a\\mid \\text{pruned}]$를 **잘린 위치에만** 채움).\n\n"
            "#### Cell 06 · 96조각 `KL` 우선 비교 — `CATS (|SiLU| 50%)` vs `signed_50 (g < τ)` vs `closed_gate (g <= 0)`"
        ),
        code(
            "fc = R3_cats['fold_cats_vs_signed50']\n"
            "for mkey in ('0.6B-Base', '4B-Base', '4B-post'):\n"
            "    print(f'=== {mkey} (KL / rel loss%) ===')\n"
            "    for mode in ('cats', 'signed_50', 'closed_gate'):\n"
            "        md_ = fc[mkey]['masks'][mode]\n"
            "        print(f\"  [{mode:11s}] pruned={md_['mean_pruned_frac']*100:4.1f}% | closed_gate_share_among_pruned={md_['closed_gate_share_among_pruned']*100:5.1f}%\")\n"
            "        for sname, sdata in md_['sets'].items():\n"
            "            parts = [f\"{fn}={sdata[fn]['kl']:.4f} ({sdata[fn]['rel']*100:+.2f}%)\" for fn in ('zero', 'flap', 'masked_fold')]\n"
            "            print(f\"    {sname:10s}: \" + ' | '.join(parts))\n"
            "    print('  [같은 50% 정면 승부: |SiLU(g)| vs signed_50]')\n"
            "    for sname, wd in fc[mkey]['silu_vs_signed50_wins'].items():\n"
            "        r_z = wd['zero']; r_f = wd['masked_fold']\n"
            "        print(f\"    {sname:10s}: zero {r_z['cats_wins']}/{r_z['n_chunks']} 승 ({r_z['kl_ratio_signed_over_cats']:.2f}x) | fold {r_f['cats_wins']}/{r_f['n_chunks']} 승 ({r_f['kl_ratio_signed_over_cats']:.2f}x)\")"
        ),
        md(
            "**해석:**\n"
            "- `[측정]` **정확히 같은 50%를 잘라도 `|SiLU(g)|`가 `signed_50`을 모든 21개 셀에서 `96/96` 조각 전부 이기며 KL이 `1.69×–4.16×` 낮다.** 잘린 항목 중 닫힌 게이트(`g<=0`) 비율이 `signed_50`은 `100.0%`지만 `CATS(|SiLU|)`는 **`83.3–84.4%`**다 — 나머지 ~16%는 0 근처 열린 게이트를 자르고 대신 $g \\approx -1.28$ 근처 큰 음수 누설을 살려 둔 것이다.\n"
            "- `[측정]` 진짜 `CATS(|SiLU|)` 아래에서 **`MaskedFold`는 7개 `모델×층` 셀 모두에서 `FLAP`과 `zero`보다 KL이 낮다** (`FLAP` 대비 8–19% 낮음).\n"
            "- `[측정]` `4B-post` `cats deep_40pct`에서 **`zero`는 손실이 `-3.19%` 줄어드는데 KL은 `0.1930`**이고, `MaskedFold`는 손실 `+0.10%`에 KL `0.0845`다. Post-trained 모델의 raw wikitext에서는 손실만으로 손상을 판정하면 안 된다."
        ),
        md(
            "---\n## 6. 정밀도(`bf16` vs `fp32`)와 절제 기준선 (`zero` vs `resample`)\n\n"
            "`bf16`에서 `0.0`으로 기록된 180/256셀이 `fp32`에서 비영이라는 사실보다 더 중요한 숫자는 전체 256셀의 **`Spearman(|Δ| bf16, |Δ| fp32)`**다.\n\n"
            "#### Cell 07 · `bf16` vs `fp32` 단일 뉴런 패칭 민감도 (`Qwen3-0.6B-Base` L17)"
        ),
        code(
            "pf = R3_loc['precision_f33']\n"
            "print(f\"bf16 정확히 0인 셀: {pf['n_bf16_zero']} / {pf['n_cells']} ({pf['bf16_zero_exact_frac']*100:.1f}%)\")\n"
            "print(f\"  그 180셀의 fp32 |Δlogit| 중앙값: {pf['bf16_zero_fp32_median']:.5f}, 최댓값: {pf['bf16_zero_fp32_max']:.5f} (모두 1/16=0.0625 미만)\")\n"
            "print(f\"  전체 256셀 Spearman(|Δ bf16|, |Δ fp32|) = {pf['spearman_abs_bf16_vs_fp32']:.3f}  <-- 단일 뉴런 규모는 반올림 잡음!\")\n"
            "print(f\"  zero~resample Spearman (tgt): bf16={pf['bf16_zero_resample_rho']:.3f} -> fp32={pf['fp32_zero_resample_rho']:.3f}\")\n"
            "print(f\"  zero~resample Spearman (L2) : bf16={pf['bf16_zero_resample_l2_rho']:.3f} -> fp32={pf['fp32_zero_resample_l2_rho']:.3f}\")\n"
            "print('  참고: Kramár 원문 사전등록 뉴런 테스트(rho*=0.517)는 두 정밀도 모두 inconclusive 판정이었습니다.')"
        ),
        md(
            "**해석:** 단일 뉴런 규모에서는 0인 셀·비영 셀을 가리지 않고 `bf16` 열 전체가 반올림 잡음(`ρ = 0.016`)이다. 따라서 ④권 Task D와 ⑤권 소규모 `k` 절제는 반드시 `fp32` 가중치로 잰다."
        ),
        md(
            "---\n## 7. 라이브 실험 셀 (직접 `LIVE_LAYER`, `LIVE_K`, `LIVE_SEED`를 바꿔 보세요)\n\n"
            "#### Cell 08 · `Qwen3-0.6B-Base` 1개 층 회전 기저 비교 직접 실행 (`~10s`)"
        ),
        code(
            "RUN_LIVE = True\n"
            "LIVE_LAYER = 17\n"
            "LIVE_K = 64\n"
            "LIVE_SEED = 0\n\n"
            "if RUN_LIVE:\n"
            "    import torch, neuron_lab as nl\n"
            "    m_live, tok_live = nl.load_model(dtype=torch.float32)\n"
            "    ch_live = nl.wikitext_chunks(tok_live, 'test', n=8, T=256).to(next(m_live.parameters()).device)\n"
            "    F_d = m_live.config.intermediate_size\n"
            "    g = torch.Generator(device=ch_live.device).manual_seed(LIVE_SEED)\n"
            "    Q, _ = torch.linalg.qr(torch.randn(F_d, F_d, device=ch_live.device, generator=g, dtype=torch.float32))\n"
            "    with torch.inference_mode():\n"
            "        lb = m_live(ch_live).logits[:, :-1].float().log_softmax(-1)\n"
            "        def kl_with(Q_mat=None):\n"
            "            def hk(mod, inp):\n"
            "                a = inp[0]\n"
            "                z = a if Q_mat is None else a @ Q_mat\n"
            "                idx = z.abs().topk(LIVE_K, dim=-1).indices\n"
            "                keep = torch.zeros_like(z, dtype=torch.bool).scatter_(-1, idx, True)\n"
            "                z2 = torch.where(keep, z, torch.zeros_like(z))\n"
            "                return (z2 if Q_mat is None else z2 @ Q_mat.T,)\n"
            "            hd = nl.layers(m_live)[LIVE_LAYER].mlp.down_proj.register_forward_pre_hook(hk)\n"
            "            try:\n"
            "                la = m_live(ch_live).logits[:, :-1].float().log_softmax(-1)\n"
            "            finally:\n"
            "                hd.remove()\n"
            "            return float((lb.exp() * (lb - la)).sum(-1).mean().item())\n"
            "        kn, kr = kl_with(None), kl_with(Q)\n"
            "    print(f'[LIVE fp32] L{LIVE_LAYER} k={LIVE_K} seed={LIVE_SEED} | native KL={kn:.4f} vs rotated KL={kr:.4f} ({kr/kn:.2f}x)')\n"
            "    del m_live, Q\n"
            "    torch.cuda.empty_cache()\n"
            "else:\n"
            "    print('RUN_LIVE=False (건너뜀)')"
        ),
        md(
            "---\n## 8. 개념 `???` 빈칸 (직접 답을 적고 `SHOW_ANSWER = True`로 확인)\n\n"
            "#### Cell 09 · `|SiLU(g)|` vs `g < τ` & `FLAP` vs `MaskedFold`"
        ),
        code(
            "MY_MASK_DIFF = None   # ??? 같은 50%를 자르는데 왜 |SiLU(g)|가 g < tau보다 KL이 1.7-4.2배 낮나?\n"
            "MY_FILL_DIFF = None   # ??? 'FLAP'은 모든 토큰에 더함, 'MaskedFold'는 어느 위치에 채우나?\n"
            "SHOW_ANSWER = False\n\n"
            "if SHOW_ANSWER:\n"
            "    print('[정답 1] |SiLU(g)|는 g ≈ -1.28에서 0.278까지 커지는 음수 누설 로브를 살리고 0 근처만 자르지만, 부호 순서 g < tau는 닫힌 게이트의 큰 음수 누설을 통째로 버린다.')\n"
            "    print('[정답 2] MaskedFold(Eq. 2)는 조건부 평균 E[a | pruned]를 잘린 위치에만 채운다.')\n"
            "else:\n"
            "    print('SHOW_ANSWER=False: 위 두 빈칸에 생각을 적은 뒤 True로 바꿔 확인하세요.')"
        ),
        md(
            "---\n## 9. 주장 장부 · 구멍 장부\n\n"
            "| 주장 | 판정 | 근거 |\n"
            "|---|---|---|\n"
            "| 네이티브 뉴런 기저가 무작위 회전 직교 기저보다 희소하다 | **유지** | Cell 04: `fp32` 4층×2 `k`×5시드, 모든 셀 `24/24` 승 (`1.52×–12.50×`) |\n"
            "| 평균 대체는 보정 위치(pos 0 포함 여부)에 크게 좌우된다 | **유지** | Cell 02: `+155.4%` vs `+28.0%` (`zero +40.3%`) |\n"
            "| \"7.8%만 남겨도 손실 +2.9%\"는 모든 모델에 적용된다 | **기각 (범위 한정 `유지*`)** | Cell 05: Goodfire 원모델 통합 `12.0%`에서 `+2.9%` 재현; `Qwen1.5-MoE`(shared 50%) 통합 8% 시 `+20.7%` |\n"
            "| 밀집 모델이 커지면 토큰당 절대 필수 뉴런 수가 늘어난다 | **유지** | Cell 03: Base 3크기 `+3%` 예산 `26.9k → 46.3k → 105.1k` (`3.91×`) |\n"
            "| `Qwen3`에서 모델이 커지면 유지 비율이 단조 감소한다 | **기각 (미확인)** | Cell 03: Base `loss+3%` `0.312→0.269→0.300`, `KL 0.1` `0.335→0.292→0.334`; `4B-post`는 loss에선 낮고(`0.190`) KL에선 높음(`0.381`) |\n"
            "| `Qwen1.5-MoE` L12에서 `held-out k-means`의 $\\eta^2$가 라우터와 비슷하거나 조금 높다 | **유지* (단일 층 한정)** | Cell 05: shared `0.075 vs 0.064`, routed exp0 `0.048 vs 0.041` (12k tokens, pos-0 제외, 단일 분할) |\n"
            "| 게이트가 닫힌 칸(`g < 0`)을 부호 순서로 버려도 된다 | **기각** | Cell 06: 같은 50%에서 `g < τ`가 `\\|SiLU(g)\\|`보다 KL `1.69×–4.16×` 악화(`96/96` 패배); `\\|SiLU\\|`는 `g≈-1.28`에서 `0.278`까지 커짐 |\n"
            "| `CATS(\\|SiLU\\|)` + `MaskedFold`가 `zero`·`FLAP`·부호 50%보다 KL이 낮다 | **유지 (KL 우선 판정)** | Cell 06: 96조각, 7개 모델×층 셀 모두 `MaskedFold` 최저 KL (`4B-post` `zero`는 loss `-3.19%`인데 KL `0.193`) |\n"
            "| 단일 뉴런 규모에서 `bf16` 효과값 열은 반올림 잡음이다 | **유지** | Cell 07: `Spearman(\\|bf16\\|, \\|fp32\\|) = 0.016` (`180/256` exact-zero, `max=0.046 < 1/16`) |\n\n"
            "### 구멍 장부\n"
            "- `Qwen3` 4B 초과 밀집 모델(`8B/14B`) 및 `Gemma 3` 계열은 여기서 직접 측정하지 않았다.\n"
            "- 라우팅 전문가 `η²`는 라우터가 선택하지 않은 토큰까지 밀집 평가한 `L12 expert 0` 단일 층·단일 분할 결과이며 신뢰구간이 없다.\n"
            "- Kramár 원문 사전등록 뉴런 테스트(`ρ*=0.517`)는 두 정밀도 모두 `inconclusive`였다.\n\n"
            "> 완료 판정 후 기억 카드 열기: [workbooks/cards/03_card.md](workbooks/cards/03_card.md)"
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
