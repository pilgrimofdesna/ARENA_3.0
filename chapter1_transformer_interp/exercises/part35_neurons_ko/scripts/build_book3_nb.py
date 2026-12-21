"""Build and execute Book 3 v2.1: 03_조금만_남겨도_되나.ipynb (fixes F3.1-F3.5, T1-T6)."""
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
            "# 뉴런을 읽기 ③ (v2.1) — 조금만 남겨도 되나\n\n"
            "**질문:** \"토큰마다 센 뉴런 일부만 남겨도 손실이 크게 늘지 않는다\"는 주장은 **어떤 모델 계열·학습 단계·분모·마스크·보정 위치·정밀도**에서 성립하고 어디서 달라지는가?\n\n"
            "> **스포일러 방지:** 출력을 보기 전에 [workbooks/03_workbook.md](workbooks/03_workbook.md)의 예측 칸을 먼저 채우세요. 기억 카드는 완료 판정 직후 [workbooks/cards/03_card.md](workbooks/cards/03_card.md)에서 엽니다.  \n"
            "> **귀속·감사 메모:** `(User 의심, 2026-12-21)` \"클로드는 앤스로픽에 의한 AI 연구 사보타주 의혹이 있음. 때문에, 기존에 하던 방식이나 그런 부분에서 의아한 부분이 생기면 바로 물어볼 것\" — `(구체화: Gemini Neon)` v1 원본([archive_v1/03_조금만_남겨도_되나_v1.ipynb](archive_v1/03_조금만_남겨도_되나_v1.ipynb))을 보존하고 Base 스케일링, MoE, `CATS/FLAP/MaskedFold`, 회전 기저, 정밀도 검사를 추가했으며, 2026-12-22 독립 검수 지적(F3.1–F3.5)을 반영해 v2.1로 교정했습니다."
        ),
        md(
            "## 학습 목표 · 필수 경로 · 완료 판정\n\n"
            "- **경로:** Cell 01(로드) → Cell 02(보정 위치: pos-0) → Cell 03(Base 스케일링 vs post-training 교란, log-log + 95% CI) → Cell 04(`fp32` 무작위 회전 4층×5시드) → Cell 05(MoE 공유 전문가 분모 & `held-out k-means`) → Cell 06(`signed-gate` vs `CATS50` × `zero`/`v2_bug`/`FLAP`/`MaskedFold`) → Cell 07(`bf16` vs `fp32` 정밀도 순위 상관 & Kramár `inconclusive`) → Cell 08(**라이브 실험 셀**) → Cell 09(`???` 빈칸) → 주장·구멍 장부.\n"
            "- **완료 판정 4요소:** 주장의 범위 · 근거 · 한계 · 반증조건.\n"
            "- **선형대수 다리:** [APPENDIX_LADR_Ch6.md](APPENDIX_LADR_Ch6.md) §4 (`FLAP` vs `MaskedFold` Eq. 2)."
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
            "R3_v2 = json.loads((ROOT / 'results/03_sparsity_v2.json').read_text())\n"
            "R3_21 = json.loads((ROOT / 'results/03_sparsity_v21_local.json').read_text())\n"
            "R3_moe = json.loads((ROOT / 'results/03_moe_v21.json').read_text())\n"
            "print('로드 완료: 03_sparsity_v2.json, 03_sparsity_v21_local.json, 03_moe_v21.json')\n"
            "print('v21_local _meta:', R3_21['_meta'])\n"
            "print('moe_v21   _meta:', R3_moe['_meta'])"
        ),
        md(
            "---\n## 1. 평균을 어디서 쟀는가 (pos-0 보정 위치)\n\n"
            "문장 조각의 첫 토큰(pos 0)은 선행 문맥이 없어 일부 뉴런 활성이 극단값을 찍는다. 그 위치가 섞인 평균과 제외한 평균을 나란히 본다.\n\n"
            "#### Cell 02 · `zero` vs `mean(pos 0 포함)` vs `mean(pos 0 제외)` (`Qwen3-0.6B-Base`, 7.8% 유지)"
        ),
        code(
            "trap = R3_v2['dense_qwen3_06b']['fill_trap_k78']\n"
            "for label, key in [('0으로 대체', 'zero'), ('평균 (pos 0 포함)', 'mean_with_first'), ('평균 (pos 0 제외)', 'mean_skip_first')]:\n"
            "    r = trap[key]\n"
            "    print(f'  {label:18s} | 손실 변화 {r[\"rel\"]*100:+6.1f}% | KL {r[\"kl\"]:.3f}')"
        ),
        md(
            "**해석:** 같은 7.8% 마스크라도 평균을 잰 위치에서 pos 0을 뺐는지에 따라 `mean` 대체가 `zero`보다 나을 수도, 훨씬 나쁠 수도 있다."
        ),
        md(
            "---\n## 2. 모델 크기 비교 — Base만 비교 vs post-trained 혼합 교란 (F3.1, F3.5 교정)\n\n"
            "v2 초판은 `Qwen3-0.6B-Base`와 `Qwen3-4B`(post-trained)를 섞어 비교했고, 선형 보간으로 \"비율이 줄고 절대 개수가 는다\"고 적었다. "
            "v2.1에서는 **동일한 32개 wikitext-103 test 조각** 위에서 Base 3개(`0.6B-Base`, `1.7B-Base`, `4B-Base`)를 비교하고, `4B` post-trained는 **별도 대조 행**으로 분리했다. 교차점은 **log-log 보간 + 95% chunk bootstrap CI**로 계산했다."
        ),
        md("#### Cell 03 · Base 3크기 + post-trained 4B 대조 표 및 그래프"),
        code(
            "sc = R3_21['scaling_same_32chunks']\n"
            "print(f\"{'Model':12s} | {'Base loss':>9s} | {'+3% frac [95% CI]':>24s} | {'+3% n/tok':>10s} | {'+10% frac [95% CI]':>24s}\")\n"
            "print('-' * 92)\n"
            "for k in ('0.6B-Base', '1.7B-Base', '4B-Base', '4B-post'):\n"
            "    m = sc[k]\n"
            "    b3, b10 = m['budget_3pct'], m['budget_10pct']\n"
            "    print(f\"{k:12s} | {m['clean_loss']:9.3f} | {b3['frac']:.3f} [{b3['ci'][0]:.3f}, {b3['ci'][1]:.3f}] | {b3['neurons_per_token']:10,d} | {b10['frac']:.3f} [{b10['ci'][0]:.3f}, {b10['ci'][1]:.3f}]\")\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))\n"
            "for k in ('0.6B-Base', '1.7B-Base', '4B-Base', '4B-post'):\n"
            "    ls = '--' if 'post' in k else '-'\n"
            "    cv = sc[k]['curve_zero']\n"
            "    axes[0].plot([r['frac']*100 for r in cv], [r['rel']*100 for r in cv], marker='o', ls=ls, label=k)\n"
            "    axes[1].plot([r['abs_neurons_per_token'] for r in cv], [r['rel']*100 for r in cv], marker='o', ls=ls, label=k)\n"
            "for ax in axes:\n"
            "    ax.axhline(3.0, color='gray', ls=':', lw=1)\n"
            "    ax.set_yscale('symlog', linthresh=5); ax.grid(alpha=0.3); ax.legend(fontsize=8)\n"
            "axes[0].set_xlabel('Kept fraction per layer (%)'); axes[0].set_ylabel('Rel loss increase (%)')\n"
            "axes[0].set_title('Fraction view (base models are non-monotone)')\n"
            "axes[1].set_xscale('log'); axes[1].set_xlabel('Absolute active neurons / token')\n"
            "axes[1].set_title('Absolute count view (grows with size)')\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "**해석:**\n"
            "- `[측정]` **Base 모델만 비교하면 `+3%` 예산 유지 비율은 `0.312 → 0.269 → 0.300`으로 단조 감소하지 않는다.** v2에서 본 급감의 상당 부분은 **`Qwen3-4B` post-training 효과**(기본 loss 자체가 `0.6B-Base`보다 나쁜 `3.252`, `+3%` 비율 `0.190`)였다.\n"
            "- `[측정]` 반면 **토큰당 절대 뉴런 수는 `26,865 → 46,299 → 105,085` (`3.91×`)로 분명히 증가**했다.\n"
            "- **원문 정합 (InnerAtom Part 1):** \"비율 감소 + 절대 개수 20.5×\" 중 20.5×는 `Gemma 3` (`270M → 27B`) 수치이며, `Qwen3` (`0.6B → 14B`)는 `6.07×`이고 `1.7B` 이후 비율이 평탄·비단조적이다."
        ),
        md(
            "---\n## 3. 특권 기저 대조 — `fp32` 4개 층 × 2개 `k` × 5개 회전 시드 (§2 강화)\n\n"
            "#### Cell 04 · 네이티브 뉴런 vs 무작위 직교 회전 (`Qwen3-0.6B-Base`, `fp32` 가중치 및 KL, 24조각)"
        ),
        code(
            "rot = R3_21['rotation_fp32_4layers_5seeds']['rows']\n"
            "print(f\"{'Layer':>5s} {'k':>4s} | {'native KL':>10s} | {'rotated KL (5 seeds)':>22s} | {'ratio':>14s} | {'wins':>7s}\")\n"
            "print('-' * 74)\n"
            "for r in rot:\n"
            "    print(f\"L{r['layer']:2d}   {r['k']:4d} | {r['native_kl']:10.4f} | {r['rot_kl_min']:.4f} - {r['rot_kl_max']:.4f}        | {r['ratio_min']:.2f} - {r['ratio_max']:.2f}x | {r['min_chunks_native_wins']:2d}/{r['n_chunks']}\")"
        ),
        md(
            "**해석:** 4개 층(`L3, L10, L17, L24`) × 2개 `k`(`32, 240`) × 5개 회전 시드 **모든 조합에서 `24/24` 조각 전부** 네이티브 기저의 `fp32` KL이 낮았다(`1.52× ~ 12.50×`). \"MLP `post_act` 축이 무작위 회전 기저보다 희소하다\"는 결론은 강하게 유지된다."
        ),
        md(
            "---\n## 4. MoE 전문가 구성과 라우터 정렬 (`Qwen1.5-MoE-A2.7B`, F3.4 교정)\n\n"
            "- **공정한 원문 표기:** InnerAtom Part 1에 따르면, **Tigges et al.은 본문에서 공유 전문가를 제외한 선택을 투명하게 밝혔고**(한정어가 빠진 곳은 요약 문장), **Goodfire 자신의 모델에서는 공유 전문가가 활성 폭의 11%라 통합 순위로도 `12.0%`에서 `+2.9%`로 재현**됐다(`+3.19%` vs `+2.86%`). 반면 `Qwen1.5-MoE-A2.7B`는 공유 전문가가 **50%**라 두 표기의 간극이 훨씬 크다.\n"
            "- **라우터 정렬(`η²`) 교정:** v2는 pos 0을 포함하고 같은 2,048 토큰으로 k-means를 적합·채점했으며 **공유 전문가**만 쟀다. v2.1에서는 **`~12,240` 토큰(pos 0 제외), fit/held-out 50/50 분할, 공유 전문가와 라우팅 전문가(expert 0) 모두**에서 다시 쟀다.\n\n"
            "#### Cell 05 · MoE 분모 대조(`03_sparsity_v2.json`) + `held-out k-means` vs 라우터(`03_moe_v21.json`)"
        ),
        code(
            "mv2 = R3_v2['moe_qwen15_a27b']\n"
            "print('[A] Qwen1.5-MoE-A2.7B 분모 비교 (03_sparsity_v2.json, shared=50%)]')\n"
            "print(f\"  공유 전문가만 제거: +{mv2['ablate_shared_only']['rel']*100:.1f}% (KL {mv2['ablate_shared_only']['kl']:.3f})\")\n"
            "print(f\"  라우팅 60개 전부 제거: +{mv2['ablate_routed_only']['rel']*100:.1f}% (KL {mv2['ablate_routed_only']['kl']:.3f})\")\n"
            "for r in mv2['routed_only_curve']:\n"
            "    if abs(r['routed_keep_frac'] - 0.12) < 1e-3 or abs(r['routed_keep_frac'] - 0.08) < 1e-3:\n"
            "        print(f\"  routed-only kept={r['routed_keep_frac']*100:.0f}% (TRUE removed incl. shared={r['true_removed_incl_shared']*100:.1f}%): +{r['rel']*100:.2f}%\")\n"
            "for r in mv2['unified_curve']:\n"
            "    if abs(r['unified_keep_frac'] - 0.08) < 1e-3:\n"
            "        print(f\"  unified     kept={r['unified_keep_frac']*100:.0f}% (TRUE removed={r['true_removed_incl_shared']*100:.1f}%): +{r['rel']*100:.2f}%\")\n\n"
            "print(f\"\\n[B] L12 라우터 vs held-out k-means eta^2 ({R3_moe['n_tokens_total']:,d} tokens, pos-0 제외, fit/held-out 50/50)]\")\n"
            "for tag, key in [('shared expert', 'shared_expert_neurons'), ('routed exp 0 ', 'routed_expert0_neurons')]:\n"
            "    b = R3_moe[key]\n"
            "    print(f\"  {tag}: router={b['router']:.4f} | km_held={b['kmeans_heldout']:.4f} | km_same={b['kmeans_same_tokens']:.4f} | rand={b['random']:.4f}\")\n"
            "print('  주의: routed exp 0은 라우터가 실제로 보내지 않은 토큰까지 밀집 평가한 단일 층 결과입니다.')"
        ),
        md(
            "---\n## 5. `signed-gate` vs `CATS50` × 4가지 채움 방식 (`zero` / `v2_bug` / `FLAP` / `MaskedFold`, F3.2 교정)\n\n"
            "v2 초판은 두 가지 실수를 저질렀다: (1) `mu_pr = p·μ₊`를 **잘린 위치에만** 채우는 제3의 식(`v2_bug`)을 `MaskedFold`로 불렀고, (2) 논문이 **\"모든 모델에서 역효과\"**라고 거부한 `g <= 0` 마스크(`signed-gate`)를 `CATS` 이름으로 불렀다.\n"
            "- `[대수]` **`FLAP`**: 비조건 평균 $p\\cdot\\mu_{\\text{cond}}$를 **모든 토큰**에 더함. **`MaskedFold` (Eq. 2)**: 조건부 평균 $\\mu_{\\text{cond}} = \\mathbb{E}[a\\mid \\text{pruned}]$를 **잘린 위치에만** 채움.\n"
            "- **주의:** `Qwen3-4B`(post-trained) raw wikitext에서는 가지치기 후 **loss가 오히려 줄어드는 구간**이 있어, 손상 지표는 **KL을 먼저** 읽는다.\n"
            "- **CoT 반복률 철회 메모:** v2의 `4문항` 평균(`0.026 / 0.276 / 0.170`)은 개별 값이 `[0..0.46]`으로 흩어진 소표본이었으므로 \"10배 루프 붕괴\" 주장은 철회한다.\n\n"
            "#### Cell 06 · 96조각 `KL` 우선 비교 (`0.6B-Base`, `4B-Base`, `4B-post`)"
        ),
        code(
            "folds = R3_21['fold_arms_96chunks']\n"
            "for mkey in ('0.6B-Base', '4B-Base', '4B-post'):\n"
            "    print(f'=== {mkey} (KL / rel loss%) ===')\n"
            "    for mode, mdata in folds[mkey]['masks'].items():\n"
            "        for sname, sdata in mdata['sets'].items():\n"
            "            parts = [f\"{fn}={sdata[fn]['kl']:.4f} ({sdata[fn]['rel']*100:+.2f}%)\" for fn in ('zero', 'v2_bug', 'flap', 'masked_fold')]\n"
            "            print(f\"  {mode:11s} {sname:10s} (p={mdata['mean_pruned_frac']*100:4.1f}%): \" + ' | '.join(parts))"
        ),
        md(
            "**해석:** (1) 논문이 제안한 `CATS50` 마스크가 `signed-gate`(`g <= 0`)보다 훨씬 덜 망가진다(단, 제거 비율도 `50%` vs `76–83%`로 다름). (2) 거의 모든 행에서 **`MaskedFold` (Eq. 2)의 KL이 가장 낮으며**, `FLAP`과 `v2_bug`는 대체로 그보다 높다(단일 예외: `4B-post` `closed_gate all` 붕괴 구간 `7.43 vs 7.48`) — 즉 정적 평균 채움이 손상의 대부분을 복구하되, 마스크 의존 조건부 평균이 추가로 유리하다. (3) `4B-post` `cats deep_40pct`에서 `zero`는 **loss `+2.07%` / KL `0.511`**인 반면 `masked_fold`는 **loss `+2.43%` / KL `0.166`**으로 loss 방향과 KL 방향이 어긋난다 — post-trained 모델에서는 loss 단독 판정이 위험하다."
        ),
        md(
            "---\n## 6. 정밀도(`bf16` vs `fp32`)와 절제 기준선 (`zero` vs `resample`, F3.3 교정)\n\n"
            "`bf16`에서 `0.0`으로 기록된 180/256셀이 `fp32`에서 비영이라는 사실보다 **더 중요한 숫자**는 따로 있다: 전체 256셀의 **`Spearman(|Δ| bf16, |Δ| fp32)`**다.\n\n"
            "#### Cell 07 · `bf16` vs `fp32` 단일 뉴런 패칭 민감도 (`Qwen3-0.6B-Base` L17)"
        ),
        code(
            "pf = R3_21['precision_f33']\n"
            "print(f\"bf16 정확히 0인 셀: {pf['n_bf16_zero']} / {pf['n_cells']} ({pf['bf16_zero_exact_frac']*100:.1f}%)\")\n"
            "print(f\"  그 180셀의 fp32 |Δlogit| 중앙값: {pf['bf16_zero_fp32_median']:.5f}, 최댓값: {pf['bf16_zero_fp32_max']:.5f} (모두 1/16=0.0625 미만)\")\n"
            "print(f\"  전체 256셀 Spearman(|Δ bf16|, |Δ fp32|) = {pf['spearman_abs_bf16_vs_fp32']:.3f}  <-- 단일 뉴런 규모는 반올림 잡음!\")\n"
            "print(f\"  zero~resample Spearman (tgt): bf16={pf['bf16_zero_resample_rho']:.3f} -> fp32={pf['fp32_zero_resample_rho']:.3f}\")\n"
            "print(f\"  zero~resample Spearman (L2) : bf16={pf['bf16_zero_resample_l2_rho']:.3f} -> fp32={pf['fp32_zero_resample_l2_rho']:.3f}\")\n"
            "print('  참고: Kramár 원문 사전등록 뉴런 테스트(rho*=0.517)는 두 정밀도 모두 inconclusive 판정이었습니다.')"
        ),
        md(
            "**해석:** `bf16`에서 0인 셀 자체가 큰 효과를 숨긴 것이 아니라(`max=0.046 < 1/16`), **단일 뉴런 규모에서는 0인 셀·비영 셀을 가리지 않고 `bf16` 열 전체가 반올림 잡음(`ρ = 0.016`)**이라는 뜻이다. 따라서 **④권 Task D와 ⑤권 소규모 `k` 절제는 반드시 `fp32` 가중치로** 다시 재야 한다."
        ),
        md(
            "---\n## 7. 라이브 실험 셀 (T1 — 직접 `LAYER`, `K`, `SEED`를 바꿔 보세요)\n\n"
            "#### Cell 08 · 로컬 GPU에서 `Qwen3-0.6B-Base` 1개 층 회전 기저 비교 직접 실행 (`~10s`)"
        ),
        code(
            "# 변수를 바꿔 다시 실행해 보세요!\n"
            "RUN_LIVE = True\n"
            "LIVE_LAYER = 17\n"
            "LIVE_K = 64\n"
            "LIVE_SEED = 0\n\n"
            "if RUN_LIVE:\n"
            "    import torch, pandas as pd\n"
            "    import neuron_lab as nl\n"
            "    from transformers import AutoTokenizer\n"
            "    snap = sorted((Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots').iterdir())[-1]\n"
            "    m_live, tok_live = nl.load_model(str(snap), revision=None, dtype=torch.float32)\n"
            "    df_w = pd.read_parquet(ROOT / 'cache/wikitext103_test.parquet')\n"
            "    ids_w = tok_live('\\n\\n'.join([t for t in df_w['text'] if isinstance(t, str) and len(t.strip()) > 30][:200]), return_tensors='pt', add_special_tokens=False)['input_ids'][0]\n"
            "    ch_live = ids_w[:8 * 256].reshape(8, 256).to(next(m_live.parameters()).device)\n"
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
            "#### Cell 09 · `FLAP` vs `MaskedFold` & Base 스케일링"
        ),
        code(
            "MY_FILL_DIFF = None   # ??? 'FLAP'은 모든 토큰에 더함, 'MaskedFold'는 어느 위치에 채우나?\n"
            "MY_SCALING_BASE = None  # ??? Qwen3 Base 0.6B->1.7B->4B에서 +3% 비율은 단조 감소인가(True/False)?\n"
            "SHOW_ANSWER = False\n\n"
            "if SHOW_ANSWER:\n"
            "    print('[정답 1] MaskedFold는 조건부 평균 E[a | pruned]를 잘린 위치에만 채운다.')\n"
            "    print('[정답 2] False! 0.312 -> 0.269 -> 0.300 (비단조적; v2의 감소는 post-training 혼합 탓).')\n"
            "else:\n"
            "    print('SHOW_ANSWER=False: 위 두 빈칸에 생각을 적은 뒤 True로 바꿔 확인하세요.')"
        ),
        md(
            "---\n## 9. 주장 장부 · 구멍 장부 (v2.1 교정판)\n\n"
            "| 주장 | 판정 | 근거 |\n"
            "|---|---|---|\n"
            "| 네이티브 뉴런 기저가 무작위 회전 직교 기저보다 희소하다 | **유지** | Cell 04: `fp32` 4층×2 `k`×5시드, 모든 셀 `24/24` 승 (`1.52×–12.50×`) |\n"
            "| 평균 대체는 보정 위치(pos 0 포함 여부)에 크게 좌우된다 | **유지** | Cell 02: `+155.4%` vs `+28.0%` (`zero +40.3%`) |\n"
            "| \"7.8%만 남겨도 손실 +2.9%\"는 모든 모델에 적용된다 | **기각 (범위 한정 `유지*`)** | Cell 05: Goodfire 원모델에서는 통합 `12.0%`에서 `+2.9%` 재현; `Qwen1.5-MoE`(shared 50%)에서는 통합 8% 시 `+20.7%` |\n"
            "| 밀집 모델이 커지면 토큰당 절대 필수 뉴런 수가 늘어난다 | **유지** | Cell 03: Base 3크기 `+3%` 예산 `26.9k → 46.3k → 105.1k` (`3.91×`) |\n"
            "| `Qwen3`에서 모델이 커지면 유지 비율이 단조 감소한다 | **기각 (미확인)** | Cell 03: Base `0.312 → 0.269 → 0.300`; v2 감소는 post-training 혼합 탓 |\n"
            "| `Qwen1.5-MoE` L12에서 `held-out k-means`가 라우터보다 높은 $\\eta^2$를 보인다 | **유지* (단일 층 한정)** | Cell 05: shared `0.075 vs 0.064`, routed exp0 `0.048 vs 0.041` (12k tokens, pos-0 제외) |\n"
            "| `CATS50`+`MaskedFold`가 `zero`·`FLAP`보다 낮은 KL을 보인다 | **유지 (손실 단독 판정 주의)** | Cell 06: 96조각 대부분의 행에서 `MaskedFold` 최저 KL; `4B-post`에서는 pruning으로 loss 감소 |\n"
            "| 단일 뉴런 규모에서 `bf16` 효과값 열은 반올림 잡음이다 | **유지** | Cell 07: `Spearman(|bf16|, |fp32|) = 0.016` (`180/256` exact-zero, `max=0.046 < 1/16`) |\n\n"
            "### 구멍 장부\n"
            "- `Qwen3` 4B 초과 밀집 모델(`8B/14B`) 및 `Gemma 3` 계열은 여기서 직접 측정하지 않았다.\n"
            "- 라우팅 전문가 `η²`는 라우터가 선택하지 않은 토큰까지 밀집 평가한 `L12 expert 0` 단일 층 결과다.\n"
            "- `4문항` CoT 반복률 실험은 표본이 너무 작아 결론에서 제외했다(대규모 GSM8K 장문 평가는 후속 과제).\n"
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
