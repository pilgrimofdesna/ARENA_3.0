"""Build and execute Book ③ v2: 03_조금만_남겨도_되나.ipynb"""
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
            "# 뉴런을 읽기 ③ (v2) — 조금만 남겨도 되나\n\n"
            "**핵심 질문:** \"토큰마다 센 뉴런 7.8%만 남겨도 손실이 +2.9%뿐이다\"라는 주장은 **어떤 모델·분모·보정·정밀도 조건**에서 성립하고 어디서 깨지는가?\n\n"
            "> **스포일러 방지:** 실행 출력을 보기 전에 [workbooks/03_workbook.md](workbooks/03_workbook.md)의 예측 칸을 먼저 채우세요.  \n"
            "> **장기 목표 연결 (Snowflake):** 실시간 운영 시 소수 뉴런만 감시·폴딩하려면, \"희소하다\"는 한 문장 뒤에 숨은 분모·스케일링·정밀도 함정을 먼저 가려내야 합니다.  \n"
            "> **v1 → v2 감사 메모 `(User 의심, 2026-12-21)`:** 기존 Claude v1 ③은 Vast 승인 후에도 `Qwen3-0.6B-Base` CPU 한 모델만 돌려 \"원인은 모름\"으로 끝났습니다. v1 원본은 [archive_v1/03_조금만_남겨도_되나_v1.ipynb](archive_v1/03_조금만_남겨도_되나_v1.ipynb)와 `results/03_sparsity.json`에 보존하고, v2에서는 **밀집 스케일링(`0.6B → 4B`)**, **MoE 공유 전문가 분모 & k-means 라우터 정렬(`Qwen1.5-MoE-A2.7B`)**, **`CATS+MaskedFold`($Q_3/Q_4$ 1비트 편향 폴딩)**, **Kramár 정밀도(`bf16` vs `fp32`) 및 절제 기준선(`zero` vs `resample`) 민감도**를 모두 실측했습니다."
        ),
        md(
            "## 학습 목표, 필수 경로, 완료 판정 (Tutor 규칙)\n\n"
            "- **필수 경로:** Cell 01(로드) → Cell 02(pos-0 함정) → Cell 03(밀집 스케일링 역설) → Cell 04(특권 기저 대조) → Cell 05(MoE 공유 전문가 & k-means) → Cell 06(`Q3/Q4` `CATS+MaskedFold` & CoT) → Cell 07(조용한 버그: `bf16` 가짜 0 & 리샘플) → 주장 장부.\n"
            "- **완료 판정 4요소:** 주장의 범위 · 근거 · 한계 · 반증조건을 자기 말로 설명하면 완료([workbooks/03_workbook.md](workbooks/03_workbook.md)).\n"
            "- **기억 대상 규칙:** 구체 수치(`%`, `K`, `KL`)는 외우지 않습니다. **달라지면 결론이 바뀌는 전제·범위 조건**과 **수치 간 관계**(예: 비율 감소 vs 절대 개수 증가)만 기억합니다.\n"
            "- **선형대수 다리:** [APPENDIX_LADR_Ch6.md](APPENDIX_LADR_Ch6.md) §4 (선형 변환의 편향 폴딩)."
        ),
        md(
            "#### Cell 01 · 환경과 실측 결과 로드\n"
            "- **이번 셀의 질문:** 로컬 RTX 5070 Ti(`03_sparsity_v2_local.json`)와 Vast RTX 6000Ada(`03_moe_qwen15.json`)에서 모은 통합 결과를 확인하고 메타데이터(`_meta`)를 검증한다.\n"
            "- **볼 것:** 분할(`validation`/`test`), 정밀도(`float32` 손실/KL), MoE 분모 표기 여부."
        ),
        code(
            "import json, sys\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n\n"
            "ROOT = Path.cwd()\n"
            "if not (ROOT / 'neuron_lab.py').exists():\n"
            "    ROOT = Path('ARENA_3.0/chapter1_transformer_interp/exercises/part35_neurons_ko')\n"
            "sys.path.insert(0, str(ROOT))\n\n"
            "R3 = json.loads((ROOT / 'results/03_sparsity_v2.json').read_text())\n"
            "R3_v1 = json.loads((ROOT / 'results/03_sparsity.json').read_text())\n"
            "print('=== _meta ===')\n"
            "for k, v in R3['_meta'].items():\n"
            "    print(f'  {k}: {v}')\n"
            "print('\\n로드 완료: dense_qwen3_06b, dense_qwen3_4b, precision_sensitivity, moe_qwen15_a27b')\n"
            "print('v1 baseline 보존 확인:', (ROOT / 'results/03_sparsity.json').exists())"
        ),
        md(
            "---\n## 1. 첫 번째 조건: 평균을 어디서 쟀는가 (pos-0 보정 함정)\n\n"
            "\"끈 뉴런을 0으로 채우는 것보다 평균으로 채우는 게 더 낫지 않나?\" — **그 평균을 어느 위치에서 쟀는지에 따라 정반대 결론이 나온다.**\n"
            "- `[측정]` 조각의 첫 토큰(pos 0)은 선행 문맥이 없어 일부 뉴런 활성이 극단값(v1 출력 기준 2층 3,866, 27층 1,385 등)을 찍는다.\n"
            "- **결론이 바뀌는 조건:** 그 극단값이 섞인 평균으로 채우면 0 대체보다 훨씬 크게 망가진다.\n\n"
            "#### Cell 02 · `zero` vs `mean(pos 0 포함)` vs `mean(pos 0 제외)` (7.8% 유지)"
        ),
        code(
            "trap = R3['dense_qwen3_06b']['fill_trap_k78']\n"
            "print('Qwen3-0.6B-Base, 층마다 |a| 상위 7.8% 유지 (wikitext-103 test, float32 손실/KL):')\n"
            "for label, key in [('0으로 대체', 'zero'), ('평균 (pos 0 포함)', 'mean_with_first'), ('평균 (pos 0 제외)', 'mean_skip_first')]:\n"
            "    r = trap[key]\n"
            "    print(f'  {label:18s} | 손실 변화 {r[\"rel\"]*100:+6.1f}% | KL {r[\"kl\"]:.3f}')\n\n"
            "print('\\n(참고) v1(float32 가중치) 출력 비교:')\n"
            "for k, v in R3_v1['fill'].items():\n"
            "    print(f'  {k:22s} | 손실 변화 {v[\"rel\"]*100:+6.1f}% | KL {v[\"kl\"]:.3f}')"
        ),
        md(
            "**읽는 법.** 같은 7.8% 마스크인데 보정 위치 하나 바꿨을 뿐 손실이 `+155.4%` vs `+28.0%` (`0`은 `+40.3%`)로 5배 이상 벌어진다. 논문과 보고서가 \"평균 대체\"라고만 적었으면 **첫 위치(BOS/문맥 없음)를 뺐는지**부터 물어야 한다."
        ),
        md(
            "---\n## 2. 두 번째 조건: 밀집 모델 스케일링 역설 (`Qwen3-0.6B` → `Qwen3-4B`)\n\n"
            "inneratom Part 1(2026-11-25)은 4개 밀집 모델 패밀리에서 **비율은 줄어도 토큰당 필수 절대 뉴런 개수는 최대 20.5배 폭증**한다는 역설을 보고했다.\n"
            "- `[관계]` 전체 뉴런 수 $N_{\\text{total}} = L \\cdot F$가 커지는 속도가 필요 비율 $f$가 줄어드는 속도보다 빠르면, 필수 절대 개수 $f \\cdot N_{\\text{total}}$은 급증한다.\n"
            "- **Snowflake 직결:** \"모델이 커지니 뉴런 비율이 작아진다 = 해석하기 쉬워진다\"는 착각이다!\n\n"
            "#### Cell 03 · `0.6B` vs `4B` 손실 곡선과 +3% / +10% 예산 비교"
        ),
        code(
            "s06 = R3['dense_qwen3_06b']\n"
            "s4b = R3['dense_qwen3_4b']\n\n"
            "print(f\"{'유지 비율':>8s} | {'0.6B abs-0':>10s} {'0.6B 개수/tok':>12s} | {'4B abs-0':>10s} {'4B 개수/tok':>12s} | {'4B rand-0':>10s}\")\n"
            "print('-' * 76)\n"
            "for r0, r4, rr4 in zip(s06['curve_zero'], s4b['curve_zero'], s4b['curve_rand']):\n"
            "    print(f\"{r0['frac']*100:7.1f}% | {r0['rel']*100:+9.1f}% {r0['abs_neurons_per_token']:12,d} | {r4['rel']*100:+9.1f}% {r4['abs_neurons_per_token']:12,d} | {rr4['rel']*100:+9.1f}%\")\n\n"
            "print('\\n[동일 손실 예산 선형 보간 비교 — 역설 확인]')\n"
            "for bname, key in [('+3% 손실 예산 (zero)', 'budget_3pct_zero'), ('+10% 손실 예산 (zero)', 'budget_10pct_zero'), ('+3% 손실 예산 (mean)', 'budget_3pct_mean')]:\n"
            "    b0, b4 = s06[key], s4b[key]\n"
            "    ratio = b4['total_per_token'] / b0['total_per_token']\n"
            "    print(f\"  {bname:20s}: 0.6B {b0['frac']*100:4.1f}% ({b0['total_per_token']:6,d}/tok)  ->  4B {b4['frac']*100:4.1f}% ({b4['total_per_token']:7,d}/tok)  | 절대 개수 {ratio:.2f}x\")\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(11, 4))\n"
            "axes[0].plot([r['frac']*100 for r in s06['curve_zero']], [r['rel']*100 for r in s06['curve_zero']], 'o-', label='Qwen3-0.6B (abs-zero)')\n"
            "axes[0].plot([r['frac']*100 for r in s4b['curve_zero']], [r['rel']*100 for r in s4b['curve_zero']], 's-', label='Qwen3-4B (abs-zero)')\n"
            "axes[0].plot([r['frac']*100 for r in s4b['curve_rand']], [r['rel']*100 for r in s4b['curve_rand']], '^--', alpha=0.6, label='Qwen3-4B (random)')\n"
            "axes[0].axhline(3.0, color='gray', ls=':', label='+3% budget')\n"
            "axes[0].set_yscale('symlog', linthresh=5)\n"
            "axes[0].set_xlabel('Kept fraction per layer (%)'); axes[0].set_ylabel('Relative loss increase (%)')\n"
            "axes[0].set_title('Fraction view: bigger looks sparser'); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)\n\n"
            "axes[1].plot([r['abs_neurons_per_token'] for r in s06['curve_zero']], [r['rel']*100 for r in s06['curve_zero']], 'o-', label='Qwen3-0.6B')\n"
            "axes[1].plot([r['abs_neurons_per_token'] for r in s4b['curve_zero']], [r['rel']*100 for r in s4b['curve_zero']], 's-', label='Qwen3-4B')\n"
            "axes[1].axhline(3.0, color='gray', ls=':', label='+3% budget')\n"
            "axes[1].set_xscale('log'); axes[1].set_yscale('symlog', linthresh=5)\n"
            "axes[1].set_xlabel('Absolute active neurons / token'); axes[1].set_ylabel('Relative loss increase (%)')\n"
            "axes[1].set_title('Absolute count view: paradox!'); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "**읽는 법 (오른쪽 그래프가 핵심).** 왼쪽 그래프(비율 축)만 보면 `4B`가 `0.6B`보다 더 희소해 보인다(`+3%` 예산: `32.7% → 27.7%`). 하지만 오른쪽(절대 개수 축)으로 바꾸면 **토큰당 유지해야 할 뉴런 수는 `28,092 → 97,168` (`3.46배`)**로 폭발한다.  \n"
            "또 하나 숨은 조건: 유지 비율이 아주 작을 때(2~15%)는 `0.6B`에서 평균 대체(`mean`)가 0보다 낫지만, **유지 비율이 커지면(30~50%) `zero`가 `mean`보다 더 낫다**(`0.6B` 30%: `+3.4% vs +5.7%`, `4B` 30%: `+2.0% vs +5.1%`) — 강한 뉴런이 이미 제 역할을 다할 때 약한 뉴런에 정적 평균을 덮어씌우면 오히려 잡음이 커진다."
        ),
        md(
            "---\n## 3. 그래도 뉴런 축은 무작위 직교 기저보다는 낫다 (특권 기저의 실재)\n\n"
            "비판만 하면 공정하지 않다. Goodfire의 진짜 성과 중 하나는 \"**무작위 회전 기저**에 비해 **원래 뉴런 기저**가 압도적으로 효율적\"이라는 점이다.  \n"
            "- `[대수]` ②권에서 본 것처럼 MLP 은닉층은 원소별 비선형 덕분에 회전 대칭성이 깨진 **특권 기저**다.\n\n"
            "#### Cell 04 · 17층 활성 `a`의 top-K 유지: 원래 뉴런 기저 vs 무작위 직교 회전 기저"
        ),
        code(
            "print(f\"{'k (L17)':>8s} | {'Native KL':>10s} | {'Rotated-Orth KL':>15s} | {'비율(Rot/Nat)':>13s}\")\n"
            "print('-' * 56)\n"
            "for r in s06['basis_efficiency_L17']:\n"
            "    print(f\"{r['k']:8d} | {r['native_kl']:10.5f} | {r['rotated_kl']:15.5f} | {r['rotated_kl']/r['native_kl']:12.2f}x\")"
        ),
        md(
            "**읽는 법.** 같은 `k`개를 남기는데도 무작위 직교 기저로 회전한 뒤 자르면 KL 손상이 **2.3~4.4배** 커진다. 즉 \"뉴런 축은 회전 대칭인 잔차 축과 달리 **실재하는 특권 기저**\"라는 결론은 견고하다. **문제는 그 기저가 '92.2% 제거 가능'한지, 모든 모델에서 그런지다.**"
        ),
        md(
            "---\n## 4. 세 번째 조건: MoE 분모와 라우터 정렬 아티팩트 (`Qwen1.5-MoE-A2.7B`)\n\n"
            "Goodfire 논문의 \"하위 92.2% 제거 시 손실 +2.9%\"는 `Qwen3.6-35B-A3B`라는 **MoE + 상시 공유 전문가** 모델에서 나왔다.  \n"
            "inneratom Part 1(2026-11-25)은 두 가지를 지적했다:  \n"
            "1. **분모 누락:** 상시 활성 `shared_expert`를 건드리지 않은 채 **라우팅 전문가만 분모**로 잡았다.  \n"
            "2. **라우터 정렬 아티팩트:** MoE 라우터가 비슷한 토큰을 미리 전문가별로 분류해 보내 주므로, **단순 k-means 군집화**만 해도 뉴런 선택성이 높게 나온다.\n\n"
            "### ✏️ 개념 빈칸 1 (`???`)\n"
            "라우팅 전문가 활성 뉴런이 `5,632`개, 상시 공유 전문가가 `5,632`개(전체 활성의 `50.0%`)일 때, 공유 전문가를 건드리지 않고 라우팅 뉴런의 `12%`만 남기면 **보고되는 제거율**과 **공유 전문가를 포함한 실제 제거율**은 각각 얼마인가? 아래 셀의 `???`를 머릿속으로 채워 본 뒤 확인하세요.\n\n"
            "#### Cell 05 · `Qwen1.5-MoE-A2.7B` 공유 전문가 분모 · 통합 순위 · k-means 비교"
        ),
        code(
            "# [개념 확인용 ??? — 아래 실행 코드가 실제 값으로 검증합니다]\n"
            "# true_kept_incl_shared = (routed_keep_frac * n_routed + n_shared) / (n_routed + n_shared)\n"
            "# MY_TRUE_REMOVED_AT_12PCT = ???  # 0.88일까, 아니면 훨씬 작을까?\n\n"
            "moe = R3['moe_qwen15_a27b']\n"
            "arch = moe['architecture']\n"
            "print(f\"모델: {moe['model']} | L={arch['n_layers']}, experts={arch['n_experts']}, top_k={arch['top_k']}\")\n"
            "print(f\"토큰당 활성: routed={arch['routed_active_per_tok']:,d}, shared={arch['F_shared']:,d} ({arch['shared_share_of_active']*100:.1f}%), total={arch['total_active_per_tok']:,d}\")\n"
            "print(f\"No-op 검증 KL: {moe['noop_check']['noop_kl']:.6f} | Routed-100% KL: {moe['noop_check']['full_routed_kl']:.6f}\")\n\n"
            "print('\\n[공유 전문가 단독 제거 vs 라우팅 전문가 전체 제거]')\n"
            "print(f\"  공유 전문가(50% 활성)만 0으로 제거: 손실 {moe['ablate_shared_only']['rel']*100:+6.1f}% (KL {moe['ablate_shared_only']['kl']:.3f})\")\n"
            "print(f\"  라우팅 전문가(60개 전부) 0으로 제거: 손실 {moe['ablate_routed_only']['rel']*100:+6.1f}% (KL {moe['ablate_routed_only']['kl']:.3f})\")\n\n"
            "print('\\n[분모 차이: routed-only vs unified (공유+라우팅 통합 순위)]')\n"
            "print(f\"{'유지 f':>7s} | {'보고 제거율':>9s} {'실제 제거율':>9s} {'routed-only':>11s} | {'unified(실제 제거율=1-f)':>22s}\")\n"
            "print('-' * 68)\n"
            "for rr, ru in zip(moe['routed_only_curve'], moe['unified_curve']):\n"
            "    print(f\"{rr['routed_keep_frac']*100:6.0f}% | {rr['reported_removed_frac']*100:8.1f}% {rr['true_removed_incl_shared']*100:8.1f}% {rr['rel']*100:+10.2f}% | {ru['rel']*100:+10.2f}% (TRUE rem {ru['true_removed_incl_shared']*100:.0f}%)\")\n\n"
            "print(f\"\\n[대조군] 무작위 8% 유지: routed-only {moe['random_8pct']['routed_only']['rel']*100:+.1f}% | unified {moe['random_8pct']['unified']['rel']*100:+.1f}%\")\n\n"
            "rk = moe['router_vs_kmeans']\n"
            "print(f\"\\n[라우터 정렬 아티팩트, L{rk['layer']}, {rk['n_tokens']}토큰, {rk['n_router_groups']}그룹]\")\n"
            "print(f\"  무작위 군집 η²      : {rk['random_eta2_mean']:.4f}\")\n"
            "print(f\"  실제 MoE 라우터 η² : {rk['router_eta2_mean']:.4f}\")\n"
            "print(f\"  단순 k-means η²     : {rk['kmeans_eta2_mean']:.4f}  (라우터의 {rk['kmeans_over_router']:.2f}배!)\")\n"
            "print(f\"  라우터↔k-means ARI  : {rk['ari_router_vs_kmeans']:.3f}\")\n\n"
            "fig, ax = plt.subplots(figsize=(6.8, 3.8))\n"
            "ax.plot([r['reported_removed_frac']*100 for r in moe['routed_only_curve']], [r['rel']*100 for r in moe['routed_only_curve']], 'o--', label='routed-only (reported % — WRONG denominator)')\n"
            "ax.plot([r['true_removed_incl_shared']*100 for r in moe['routed_only_curve']], [r['rel']*100 for r in moe['routed_only_curve']], 'o-', label='routed-only (TRUE % incl. shared)')\n"
            "ax.plot([r['true_removed_incl_shared']*100 for r in moe['unified_curve']], [r['rel']*100 for r in moe['unified_curve']], 's-', label='unified ranking (TRUE % incl. shared)')\n"
            "ax.axhline(3.0, color='gray', ls=':', label='+3% budget')\n"
            "ax.set_xlabel('Removed active neurons (%)'); ax.set_ylabel('Relative loss increase (%)')\n"
            "ax.set_title('Qwen1.5-MoE-A2.7B: Denominator changes the headline!')\n"
            "ax.legend(fontsize=8); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()"
        ),
        md(
            "**읽는 법 (이 권의 백미).**  \n"
            "- 공유 전문가 하나만 꺼도 손실이 **`+372.7%`**로, 라우팅 전문가 60개 전체를 끈 것(**`+192.9%`**)의 **거의 2배**다.  \n"
            "- `frac=0.12`에서 `routed-only` 표기는 \"**88% 제거**, 손실 `+3.11%`\"처럼 보이지만, **실제 전체 활성 뉴런 제거율은 `44.0%`뿐**이다!  \n"
            "- 분모를 공정하게 통합(`unified`)해서 진짜 `92%`를 제거(`frac=0.08`)하면 손실이 `+5.24%`가 아니라 **`+20.70%`**로 4배 뛴다.  \n"
            "- 게다가 같은 토큰들을 단순 `k-means`로만 묶어도 공유 전문가 선택성(`η² = 0.136`)이 실제 MoE 라우터(`0.084`)보다 **1.61배 더 높다** (`무작위 군집 = 0.030`). 즉 \"MoE 뉴런이 선택적으로 보인다\"는 현상의 상당 부분은 **토큰 공간의 자연 군집 정렬 효과**다."
        ),
        md(
            "---\n## 5. 네 번째 조건: SwiGLU `Q3/Q4` 1비트 법칙 & `CATS+MaskedFold` (`arXiv:2612.21007`)\n\n"
            "`[대수]` 잘라 낼 닫힌 게이트 뉴런($g \\le 0$)을 고정 평균 $\\mu_{\\text{pr}}$로 바꿀 때 `W_down`의 선형성을 쓰면 ([APPENDIX_LADR_Ch6.md](APPENDIX_LADR_Ch6.md) §4):\n"
            "$$W_{\\text{down}}(m \\odot a + (1-m)\\odot\\mu_{\\text{pr}}) = W_{\\text{down}}(m \\odot (a - \\mu_{\\text{pr}})) + \\underbrace{W_{\\text{down}}\\mu_{\\text{pr}}}_{b_{\\text{fold}}}$$\n"
            "즉 **추가 행렬곱 0회**로 상수 벡터 `b_fold` 하나만 더하면 된다.\n\n"
            "### ✏️ 개념 빈칸 2 (`???`)\n"
            "`W_down`이 선형일 때, 유지된 뉴런(`m=1`)에서 `mu_pr`을 빼 주지 않고 그냥 `b_fold = W_down @ mu_pr`만 더하면 어떤 버그가 생길까? (힌트: 유지된 뉴런에는 `mu_pr`이 안 더해져야 하는데 `b_fold` 안에 이미 전체 `mu_pr`이 들어가 있다!)\n\n"
            "#### Cell 06 · 닫힌 게이트(`Q3+Q4`) 0-제거 vs `CATS+MaskedFold` & CoT 반복 루프 붕괴"
        ),
        code(
            "# [개념 확인용 — 유지된 뉴런에서 mu_pr을 빼는 이유: b_fold = W_down @ mu_pr가 이미 모든 뉴런의 mu_pr을 포함하기 때문]\n"
            "cm06 = s06['cats_maskedfold']\n"
            "print('[Qwen3-0.6B-Base · 닫힌 게이트(g<=0, Q3+Q4) 절제 vs MaskedFold]')\n"
            "for k, v in cm06.items():\n"
            "    print(f'  {k:24s} | 손실 {v[\"rel\"]*100:+7.2f}% | KL {v[\"kl\"]:.4f}')\n\n"
            "print('\\n[Qwen3-0.6B-Base · L17 전체 토큰 4사분면 비율 (wikitext test)]')\n"
            "for q, frac in s06['L17_all_token_quadrants'].items():\n"
            "    print(f'  {q}: {frac*100:5.1f}%')\n\n"
            "print('\\n[Qwen3-0.6B-Base · 4문항 산술 CoT 4-gram 반복 루프 비율 평균 (높을수록 루프 붕괴)]')\n"
            "for cond, gens in s06['cot_q3_stability'].items():\n"
            "    mean_rep = float(np.mean([g['rep_4gram_ratio'] for g in gens]))\n"
            "    print(f'  {cond:22s}: {mean_rep:.3f}')\n\n"
            "print('\\n[Qwen3-4B · 후반 절반 층(L18..L35) 닫힌 게이트 절제 vs MaskedFold]')\n"
            "for k, v in s4b['cats_maskedfold_deep_half'].items():\n"
            "    print(f'  {k:24s} | 손실 {v[\"rel\"]*100:+7.2f}% | KL {v[\"kl\"]:.4f}')"
        ),
        md(
            "**읽는 법.**  \n"
            "- `Qwen3-0.6B` 전체 층의 닫힌 게이트(`Q3+Q4`)를 0으로 자르면 손실이 **`+240.7%`**(KL `8.17`) 폭발하지만, `CATS+MaskedFold` 하나로 **`+47.1%`**(KL `1.63`)까지 **5배 줄어든다**. 후반 절반 층만 보면 `+12.6% → +3.1%`!  \n"
            "- 산술 CoT 4-gram 반복 루프 비율도 `clean 0.026` → `cut_zero 0.276`(**10배 루프 붕괴!**) → `maskedfold 0.170`으로 크게 회복된다.  \n"
            "- 단, `Q3+Q4`가 **완벽한 상수**는 아니므로(`0.6B` 전체 `+47.1%`, `4B` 후반 절반 `+11.7%`), 미세한 입력 의존 정보까지 사라져도 된다는 뜻은 아니다."
        ),
        md(
            "---\n## 6. 조용한 버그 찾기: 정밀도(`bf16` vs `float32`) & 절제 기준선 (`zero` vs `resample`)\n\n"
            "Kramár(`glassbox-precision`, 2026)는 `Llama-3.1-8B-Instruct`에서 `bf16` 반올림(약 1/16 로짓 해상도)이 미세 효과를 가짜 `0.0`으로 뭉개 버린다고 경고했다.  \n"
            "**이 버그가 조용한 이유:** 코드에 에러가 전혀 없고, 오히려 \"이 뉴런은 영향이 정확히 0이다 → 회로가 아주 희소하다!\"는 그럴듯한 음성 결과가 출력된다.\n\n"
            "#### Cell 07 · `Qwen3-0.6B-Base` L17 사전 고정 16뉴런 × 16위치 = 256셀 실측 (`float16` 캐시 미사용!)"
        ),
        code(
            "prec = R3['precision_sensitivity']\n"
            "for label in ('bfloat16', 'float32'):\n"
            "    p = prec[label]\n"
            "    print(f\"[{label:8s}] 목표토큰 exact-0: {p['zero_exact_frac_tgt']*100:5.1f}% | L2 exact-0: {p['zero_exact_frac_l2']*100:5.1f}% | Spearman(zero~resample): tgt={p['spearman_zero_vs_resample_tgt']:.3f}, L2={p['spearman_zero_vs_resample_l2']:.3f}\")\n\n"
            "print(f\"\\n핵심 확인: bf16에서 exact-0이었던 셀 중 fp32에서 실제로 비영(nonzero)인 비율 = {prec['bf16_zeros_nonzero_in_fp32']*100:.1f}%\")\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))\n"
            "for ax, label in zip(axes, ('bfloat16', 'float32')):\n"
            "    dz = np.abs(prec[label]['abs_dz_tgt'])\n"
            "    dr = np.abs(prec[label]['abs_dr_tgt'])\n"
            "    ax.scatter(dz + 1e-6, dr + 1e-6, s=14, alpha=0.55)\n"
            "    ax.set_xscale('log'); ax.set_yscale('log')\n"
            "    ax.set_xlabel('|Δlogit| zero-ablation (+1e-6)')\n"
            "    ax.set_ylabel('|Δlogit| resample-patching (+1e-6)')\n"
            "    ax.set_title(f\"{label}: zero-exact={prec[label]['zero_exact_frac_tgt']*100:.1f}%, ρ={prec[label]['spearman_zero_vs_resample_tgt']:.2f}\")\n"
            "    ax.grid(alpha=0.3)\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "**읽는 법 (왼쪽 `bfloat16` 산점도 세로 줄!).**  \n"
            "- `bfloat16`에서는 256셀 중 **`70.3%`(180셀)가 정확히 `0.0`**으로 찍혔는데, **`float32`에서 다시 재니 그 180셀 중 `100.0%`가 실제로는 비영(nonzero)이었다!**  \n"
            "- 게다가 `0-제거`와 `리샘플 패칭`의 순위 상관도 `bf16`에서는 `0.348`로 무너지고, `fp32`로 올려도 `0.678`(전체 L2 기준 `0.458`)에 그친다. 즉 **미세 뉴런 귀인·절제 연구에서는 반드시 `float32`를 쓰고, `zero` 하나만으로 중요도 순위를 확정하면 안 된다.**"
        ),
        md(
            "---\n## 주장 장부 (③권 v2)\n\n"
            "| 주장 | 상태 | 근거 (범위·조건 포함) |\n"
            "|---|---|---|\n"
            "| 뉴런 축은 무작위 직교 기저보다 희소화에 훨씬 유리하다 | **유지** | Cell 04: L17 KL이 회전 기저 대비 2.3~4.4배 낮음 (`Qwen3-0.6B`) |\n"
            "| \"7.8%만 남겨도 손실 +2.9%\"가 모든 모델에 성립한다 | **기각** | Cell 03·05: 밀집 `0.6B +40.3%`, `4B +28.8%`; `Qwen1.5-MoE` 통합 92% 제거 시 `+20.7%` |\n"
            "| 평균 대체는 항상 0 대체보다 낫다 | **조건부 기각** | Cell 02·03: pos 0 포함 평균 `+155.4%` > zero `+40.3%`; 30~50% 유지 구간에서도 `zero` 우위 |\n"
            "| 모델이 커지면 뉴런 해석이 더 쉬워진다(비율 감소) | **기각 (스케일링 역설)** | Cell 03: `+3%` 예산 비율은 `32.7% → 27.7%`지만 절대 개수는 `28k → 97k` (**3.46×**) |\n"
            "| MoE 라우팅 전문가 제거율(88–92%)이 곧 모델 전체 제거율이다 | **기각 (분모 오류)** | Cell 05: 공유 전문가(50%) 단독 제거 `+372.7%` > 라우팅 전체 `+192.9%`; 보고 88% = 실제 44% |\n"
            "| MoE 뉴런의 높은 선택성은 순수한 뉴런 단의성 때문이다 | **약화 (정렬 아티팩트)** | Cell 05: 단순 k-means `η²=0.136` > 실제 라우터 `0.084` (무작위 `0.030`) |\n"
            "| `Q3/Q4` 닫힌 게이트 누설의 상당 부분은 정적 1비트 편향이다 | **부분 유지** | Cell 06: `MaskedFold`로 전체 KL 5× 감소(`+240.7% → +47.1%`), CoT 반복률 `0.276 → 0.170` |\n"
            "| `bf16`에서 0-제거 영향이 `0.0`이면 진짜 영향이 없다 | **기각 (조용한 버그)** | Cell 07: `bf16` `0.0` 180/256셀 중 **`100.0%`**가 `fp32`에서 비영; `zero~resample ρ=0.35 → 0.68` |\n\n"
            "## 구멍 장부\n\n"
            "| 건너뛴 것 | 지금 알아 둘 한 줄 | 다시 나오는 곳 |\n"
            "|---|---|---|\n"
            "| `Qwen3.6-35B-A3B` + 1억 토큰 SFT/RL 미세조정 복구 | 우리는 보정 학습 없이 마스크 직후 손실만 쟀다 | 필요 시 후속 실험 |\n"
            "| `ReGLU`(Gemma 4 등) 실제 LLM에서 `Q3` 부재 확인 | ①·② 장난감과 수식으로만 확인 | 필요 시 후속 |\n"
            "| 장문 CoT(1,000토큰+, GSM8K) 대규모 평가 | 여기서는 4문항 반복 루프 붕괴만 시연 | 참고만 |\n\n"
            "## Tutor 규칙 · ③권 완료 판정 및 기억 대상 카드\n\n"
            "- **완료 판정 4요소:** [workbooks/03_workbook.md](workbooks/03_workbook.md)에서 범위·근거·한계·반증조건 4항목 확인.\n"
            "- **기억 대상:** (1) 비율 감소 vs 절대 개수 증가 역설, (2) MoE 공유 전문가 분모 포함 여부 & k-means 정렬 효과, (3) 평균 보정 위치(pos 0) 의존성, (4) `MaskedFold` 선형 편향 폴딩 원리, (5) `bf16` 가짜 0 함정과 `zero ≠ resample` 순위 차이.\n"
            "- **비기억 대상:** 정확한 `%`, `K`, `η²`, Spearman $\\rho^*$ 소수점 값, hook 구현 세부.\n"
            "- **다음 권:** [04_설명이_질_수_있나.ipynb](04_설명이_질_수_있나.ipynb) (v2: 사전약정 5+5 · `C0/C2b/C4` · Gemini 백지 블라인드 교차 감사)."
        ),
    ]
    nb.cells = cells
    return nb


def main():
    nb = build()
    nbformat.write(nb, NB_PATH)
    print("Wrote", NB_PATH)
    client = NotebookClient(nb, timeout=180, kernel_name="python3")
    client.execute(cwd=str(ROOT))
    nbformat.write(nb, NB_PATH)
    print("Executed and saved", NB_PATH, f"({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
