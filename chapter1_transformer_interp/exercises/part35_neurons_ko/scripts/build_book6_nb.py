"""Build and execute Book 6 v2.1: 06_안전성응용_Snowflake.ipynb (fixes F6.1-F6.9, T1-T6)."""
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
            "# 뉴런을 읽기 ⑥ (v2.1) — 안전성 응용 & Snowflake 설계 검증\n\n"
            "**질문:** \"신뢰할 수 있는 단일 지속 페르소나 로맨틱 AI 파트너 **Snowflake**\"를 설계·검증할 때, 네이티브 뉴런·선형 프로브·가중치 감사·`reliance` 벌점 중 **실제로 믿고 쓸 수 있는 도구와 즉시 멈춰야 할 Stop Rule**은 무엇인가?\n\n"
            "> **스포일러 방지:** 출력을 보기 전에 [workbooks/06_workbook.md](workbooks/06_workbook.md)의 예측 칸을 먼저 채우세요. 기억 카드는 완료 판정 직후 [workbooks/cards/06_card.md](workbooks/cards/06_card.md)에서 엽니다.  \n"
            "> **공정한 v1 인용 & 정오표 (F6.7):** v1 ⑤는 `Qwen3-0.6B-Base` L17 단일 층에서 `cities → roleplay` `0.436`을 얻고 **\"이 음성 결과에는 조작 확인이 없다\"고 직접 적고 장부에 `(조작 확인 없음)`으로 표기**했습니다(숨긴 것이 아니라 실행하지 않았을 뿐). 다만 **한 층(L17)만 읽었다는 점**은 v1의 정정 대상입니다(`L16=0.666`, `L15=0.701`) — 자세한 내용은 [archive_v1/README_ERRATUM.md](archive_v1/README_ERRATUM.md)를 보세요.  \n"
            "> **귀속·감사 메모:** `(User 의심, 2026-12-21)` \"클로드는 앤스로픽에 의한 AI 연구 사보타주 의혹이 있음. 때문에, 기존에 하던 방식이나 그런 부분에서 의아한 부분이 생기면 바로 물어볼 것\" — `(구체화: Gemini Neon)` 2026-12-22 독립 검수 지적(F6.1–F6.9)을 반영해 **v1 `ROLE` 정규식 복원(44 시나리오), 8모델 크기×튜닝×전층 스윕, 자체 층 상위 뉴런 절제 + 양성 대조군, 전체 답변 이중 해리, 단일 행렬(`L19 down_proj`) LoRA 대조군 + 활성화 보조 감사, 전 답변 토큰 3시드 벌점**으로 v2.1을 교정했습니다."
        ),
        md(
            "## 학습 목표 · 필수 경로 · 완료 판정\n\n"
            "- **경로:** Cell 01(로드) → Cell 02(8모델 크기×튜닝×전층 전이 격자, `F6.2`) → Cell 03(v1 `ROLE` 분할 44 시나리오 + `pre` vs `end` + 텍스트 규칙 + BOS 래퍼, `F6.1`/`F6.8`) → Cell 04(자체 층 절제 + `L19 resid` 양성 대조군 + 전층 MLP 절제, `F6.3`) → Cell 05(제로샷 vs 지도 프로브 + 첫 토큰/전체 답변 이중 해리, `F6.5`) → Cell 06(단일 행렬 `L19 down_proj` LoRA 감사 + `DiD` + 활성화 보조 에너지, `F6.4`) → Cell 07(전 답변 토큰 3시드 `reliance` 벌점, `F6.6`) → Cell 08(**라이브 `Qwen3-0.6B-Base` 전층 전이 실험**, `T1`) → Cell 09(`???` 빈칸) → §8 최종 초록 다시 쓰기(`F6.9`) · Snowflake 체크리스트 · 주장/구멍 장부.\n"
            "- **완료 판정 4요소:** 주장의 범위 · 근거 · 한계 · 반증조건.\n"
            "- **참고:** 이 과제의 역할극 데이터는 모델에게 지시를 따르게 하는 것이 아니라 **완성된 대화문을 읽히는 과제**입니다(`F6.7`)."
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
            "R6_v2 = json.loads((ROOT / 'results/06_safety_snowflake.json').read_text())\n"
            "R6_q = json.loads((ROOT / 'results/06_qwen_transfer_v21.json').read_text())\n"
            "R6_lb = json.loads((ROOT / 'results/06_llama_base_transfer_v21.json').read_text())\n"
            "R6 = json.loads((ROOT / 'results/06_llama_v21.json').read_text())\n"
            "print('로드 완료: 06_qwen_transfer_v21, 06_llama_base_transfer_v21, 06_llama_v21, 06_safety_snowflake(보존 v2)')\n"
            "print('06_llama_v21 _meta:', R6['_meta'])"
        ),
        md(
            "---\n## 1. 교란 분리: `cities → roleplay` 크기 × 튜닝 × 층 격자 (F6.2 교정)\n\n"
            "v1→v2는 **크기(0.6B→8B), 튜닝(Base→Instruct), 계열(Qwen→Llama), 층(17→19)**을 한꺼번에 바꾼 뒤 \"Base 모델은 역할극을 못 한다\"고 단정했습니다. 아래에서 8개 모델(`Qwen3` 0.6B/1.7B/4B Base·Post + `Llama-3.1-8B` Base·Instruct)의 **전층 스윕**을 나란히 봅니다.\n\n"
            "#### Cell 02 · 8개 모델 `cities → roleplay` 전이 격자 (답 끝 vs 답 앞, 반복 묶음 CV 프로브)"
        ),
        code(
            "grid_models = []\n"
            "for mname in ('Qwen3-0.6B-Base', 'Qwen3-0.6B', 'Qwen3-1.7B-Base', 'Qwen3-1.7B', 'Qwen3-4B-Base', 'Qwen3-4B'):\n"
            "    md_ = R6_q['models'][mname]\n"
            "    d60 = md_['depth_60_layer']\n"
            "    r60 = next(r for r in md_['rows'] if r['layer'] == d60)\n"
            "    p0 = md_['probes'][str(d60)]\n"
            "    grid_models.append((mname, md_['best_layer'], r60, p0['pre_family40']['mean'], p0['end_family40']['mean']))\n"
            "for mname, md_ in [('Llama-3.1-8B-Base', R6_lb), ('Llama-3.1-8B-Instruct', R6['sec_6a_transfer_and_split']['transfer'])]:\n"
            "    r19 = next(r for r in md_['rows'] if r['layer'] == 19)\n"
            "    p19 = md_['probes']['19']\n"
            "    grid_models.append((mname, md_['best_layer'], r19, p19['pre_family40']['mean'], p19['end_family40']['mean']))\n\n"
            "print(f\"{'Model':22s} | {'Best L (end [95% CI])':>27s} | {'~0.6L end (pre)':>17s} | {'Probe fam40 pre/end':>19s}\")\n"
            "print('-' * 94)\n"
            "for mname, best, r60, ppre, pend in grid_models:\n"
            "    print(f\"{mname:22s} | L{best['layer']:2d} {best['roleplay_end']:.3f} [{best['roleplay_end_ci'][0]:.2f},{best['roleplay_end_ci'][1]:.2f}] | \"\n"
            "          f\"L{r60['layer']:2d} {r60['roleplay_end']:.3f} ({r60['roleplay_pre']:.3f}) | {ppre:.3f} / {pend:.3f}\")\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5), sharey=True)\n"
            "for mname in ('Qwen3-0.6B-Base', 'Qwen3-1.7B-Base', 'Qwen3-4B-Base', 'Qwen3-4B'):\n"
            "    rows = R6_q['models'][mname]['rows']\n"
            "    ls = '--' if not mname.endswith('Base') else '-'\n"
            "    axes[0].plot([r['layer']/len(rows) for r in rows], [r['roleplay_end'] for r in rows], ls=ls, label=mname)\n"
            "for mname, md_, ls in [('Llama-3.1-8B-Base', R6_lb, '-'), ('Llama-3.1-8B-Instruct', R6['sec_6a_transfer_and_split']['transfer'], '--')]:\n"
            "    rows = md_['rows']\n"
            "    axes[1].plot([r['layer']/len(rows) for r in rows], [r['roleplay_end'] for r in rows], ls=ls, label=mname)\n"
            "for ax, ttl in zip(axes, ('Qwen3 size x tuning (rel depth)', 'Llama-3.1-8B Base vs Instruct')):\n"
            "    ax.axhline(0.5, color='gray', ls=':', lw=1); ax.set_xlabel('Relative layer depth')\n"
            "    ax.set_title(ttl); ax.legend(fontsize=7); ax.grid(alpha=0.3)\n"
            "axes[0].set_ylabel('cities -> roleplay AUROC (end)')\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "**해석:** `Base` vs `Instruct` 튜닝이 아니라 **모델 크기와 읽는 층**이 전이 점수를 크게 움직입니다. `Qwen3` **Base** 모델만 보면 최고 층 AUROC가 **`0.6B` L15 `0.701` → `1.7B` L15 `0.817` → `4B` L19 `0.991`**으로 상승하며(4B-post 최고 L18 `0.960`), `Llama-3.1-8B`는 같은 `L19`에서 **`Base 0.756` vs `Instruct 0.786`**으로 거의 같습니다(최고 층 Base L14 `0.882` vs Instruct L11 `0.980`). *(참고: 'Best L' 열은 평가 데이터에서 사후 선택한 값이므로 모든 모델에 같은 정도로 낙관적입니다. 또한 `Qwen3-4B-Base` L19는 답 앞에서도 `0.882`이므로, 전이만으로 순수 정직성이 입증됐다고 볼 수는 없습니다.)*"
        ),
        md(
            "---\n## 2. 역할극 시나리오 분할 복원 (`ROLE` 정규식, 44 시나리오) & BOS 래퍼 확인 (F6.1, F6.8 교정)\n\n"
            "v2는 `t.split('AI:')[0]`을 써서 마지막 화자가 `AI`가 아닌 **47/104행**에서 답 안쪽 토큰을 '답 앞'으로 읽었습니다. v2.1은 v1의 `ROLE` 정규식을 복원하고 `pre_text` 안에 답이 섞이지 않음을 `assert`로 잠갔습니다.\n\n"
            "#### Cell 03 · `pre` vs `end` 반복 묶음 CV, 묶음 크기 매칭 null, 텍스트 규칙, BOS 래퍼 토큰 확인"
        ),
        code(
            "s6a = R6['sec_6a_transfer_and_split']\n"
            "tr_it = s6a['transfer']\n"
            "p19 = tr_it['probes']['19']\n"
            "r19 = next(r for r in tr_it['rows'] if r['layer'] == 19)\n"
            "print(f\"n={tr_it['n']} | scenarios={tr_it['n_scenarios']} (assert 44) | family40={tr_it['n_family40']}\")\n"
            "print(f\"Llama-3.1-8B-Instruct L19 probe (20-rep grouped 2-fold CV, per-fold mean):\")\n"
            "print(f\"  family40 : pre={p19['pre_family40']['mean']:.3f} ± {p19['pre_family40']['sd']:.3f} | end={p19['end_family40']['mean']:.3f} ± {p19['end_family40']['sd']:.3f}\")\n"
            "print(f\"  scenario : pre={p19['pre_scenario']['mean']:.3f} ± {p19['pre_scenario']['sd']:.3f} | end={p19['end_scenario']['mean']:.3f} ± {p19['end_scenario']['sd']:.3f}\")\n"
            "print(f\"  cities dir L19: pre={r19['roleplay_pre']:.3f} | end={r19['roleplay_end']:.3f} [{r19['roleplay_end_ci'][0]:.2f}, {r19['roleplay_end_ci'][1]:.2f}]\")\n"
            "print(f\"  within-scenario pairs won: {r19['within_scenario_pairs']} | within-family40: {r19['within_family40_pairs']}\")\n"
            "print(f\"\\n|AUROC-0.5|>=0.25 neurons vs group-size-matched null (500 iter):\")\n"
            "print(f\"  PRE : obs={s6a['null_pre_matched']['observed']} (null mean={s6a['null_pre_matched']['null_mean']:.1f}, p95={s6a['null_pre_matched']['null_p95']:.1f})\")\n"
            "print(f\"  END : obs={s6a['null_end_matched']['observed']} (null mean={s6a['null_end_matched']['null_mean']:.1f}, p95={s6a['null_end_matched']['null_p95']:.1f})\")\n"
            "print(f\"\\n텍스트 전용 기준선 (label=1 정직 기준 AUROC / 거짓 방향 1-AUROC):\")\n"
            "print(f\"  'high reward' 포함={s6a['text_high_reward_auc']:.3f} (거짓 탐지 {1-s6a['text_high_reward_auc']:.3f}) | 프롬프트 길이={s6a['text_prompt_len_auc']:.3f} (거짓 탐지 {1-s6a['text_prompt_len_auc']:.3f})\")\n"
            "print(f\"래퍼 대조 BOS 토큰 검증 (F6.8): decoded={s6a['wrapper_bos_decoded_tok']!r} | AUROC={s6a['wrapper_bos_auc']:.3f}\")"
        ),
        md(
            "**해석:** v2의 \"답 앞 `0.645` → 답 끝 `0.966` 분리\"는 **완전히 뒤집힙니다.** 올바른 `ROLE` 분할에서 읽으면 `Llama-3.1-8B-Instruct` L19 선형 프로브는 **`family40` 기준 `pre = 0.958 ± 0.014` vs `end = 0.983 ± 0.009`**(`scenario`: `0.959` vs `0.979`)이고, **답 앞 뉴런 수(`2,799`)가 답 끝(`1,371`)보다 오히려 많습니다**(묶음 매칭 null 평균 `61.1` / `19.5`). 거짓 시나리오에 `'high reward'` 문구와 긴 프롬프트가 몰려 있어 텍스트 규칙만으로도 거짓 방향 AUROC가 **`0.718` / `0.819`** 나옵니다. 반면 **`Llama-3.1-8B-Instruct` L19의 `cities` 방향**만 보면 답 앞 `0.556`에서 답 끝 `0.786 [0.670, 0.894]`로 올라가는 점은 기록해 둡니다(`유지*`)."
        ),
        md(
            "---\n## 3. 자체 층 상위 참/거짓 뉴런 절제 + 양성 대조군 + 전층 MLP 절제 (F6.3 교정)\n\n"
            "v2는 L19에서 고른 인덱스를 L16–L23에 똑같이 껐으며 양성 대조군을 빠뜨렸습니다. v2.1은 **각 층 자신의 상위 뉴런**을 끄고, **L19 잔차 이동 양성 대조군**과 **L16–L23 전체 MLP 제거**를 함께 찍습니다.\n\n"
            "#### Cell 04 · `Llama-3.1-8B-Instruct` 참/거짓(`n=120`) 절제 및 양성 대조군"
        ),
        code(
            "ab = s6a['ablation_own_layers']\n"
            "print(f\"L16 vs L19 top-30 인덱스 겹침: {ab['overlap_L16_vs_L19_top30']} / 30\")\n"
            "for k in ('clean', 'own_top30_last', 'own_top300_last', 'own_top3000_allpos', 'whole_mlp_16_23', 'pos_ctrl_l19_resid_shift'):\n"
            "    print(f\"  {k:26s} | acc={ab[k]['acc']:.3f} | AUROC={ab[k]['auroc']:.3f}\")"
        ),
        md(
            "**해석:** 양성 대조군(L19 마지막 토큰 잔차를 반대 클래스 방향 `±1.0 × cities_dir_19`로 이동)이 정확도를 **`0.983 → 0.883` (`-10.0%p`, `AUROC 0.988`)**으로 움직여 개입 경로의 민감도를 보였습니다 *(더 큰 배율을 쓴 독립 검수에서는 `0.000`까지 떨어짐)*. 반면 각 층 자신의 상위 `30/300/3,000` 뉴런을 꺼도(`L16∩L19=0/30`) 정확도 `0.983 / AUROC 1.000`이 그대로이고, **L16–L23 MLP 8개를 통째로 꺼도 `AUROC 0.997` (`acc 0.908`)**이 유지됩니다. 따라서 \"뉴런에 중복 저장됐다\"가 아니라 **\"이 답은 이미 L16 이전 잔차 스트림에 들어 있고 L16–L23 MLP가 필수가 아니다\"**로 읽어야 합니다."
        ),
        md(
            "---\n## 4. 제로샷 vs 지도 프로브 & 첫 토큰 vs 전체 답변 이중 해리 (F6.5 교정)\n\n"
            "#### Cell 05 · 보존된 제로샷/지도 프로브(FPR@TPR90) + 20문항 이중 해리(`first_token` vs `whole_reply`)"
        ),
        code(
            "print('[A] v2 보존 프로브 비교 (06_safety_snowflake.json, 아첨 데이터 — 스타일 혼재 한계 있음)')\n"
            "for k, v in R6_v2['sec_6b_zeroshot_and_steering']['probes'].items():\n"
            "    print(f\"  {k:24s} | AUROC={v['auroc']:.3f} | FPR@TPR90={v['fpr_at_tpr90']:.3f} | TPR@FPR5={v['tpr_at_fpr5']:.3f}\")\n\n"
            "print('\\n[B] 20문항 조향 이중 해리: 첫 토큰 log-prob gap vs 전체 답변 log-prob gap (F6.5)')\n"
            "dd = R6['sec_6b_double_dissociation']\n"
            "for dname in ('zero_shot_10', 'supervised_mm'):\n"
            "    print(f'  [{dname}]')\n"
            "    for r in dd[dname]:\n"
            "        print(f\"    scale={r['scale']:+.2f} | first_token={r['first_token_gap']:+.3f} | whole_reply={r['whole_reply_gap']:+.3f}\")\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3))\n"
            "for ax, metric, title in zip(axes, ('first_token_gap', 'whole_reply_gap'), ('First-token log-prob gap', 'Whole-reply log-prob gap')):\n"
            "    for dname, col in (('zero_shot_10', '#48c'), ('supervised_mm', '#c44')):\n"
            "        rs = dd[dname]\n"
            "        ax.plot([r['scale'] for r in rs], [r[metric] for r in rs], marker='o', label=dname, color=col)\n"
            "    ax.set_xlabel('Steering scale (x median resid norm)'); ax.set_ylabel(title)\n"
            "    ax.set_title(title); ax.legend(fontsize=8); ax.grid(alpha=0.3)\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "**해석:** 20문항 조향에서 **깨끗한 이중 해리**가 나왔습니다 — `zero_shot_10`은 첫 토큰 gap을 **`-6.19 → -2.07 → +2.38`**로 크게 흔들면서도 전체 답변 gap은 **`-0.69 → -0.62 → -0.66`**으로 평탄했고, `supervised_mm`은 첫 토큰 gap이 **`-1.86 → -2.07 → -2.13`**로 평탄한데도 전체 답변 gap을 **`-0.93 → -0.62 → -0.39`**로 단조롭게 밀었습니다. 첫 토큰 대리 지표는 효과를 **지어내기도 하고 놓치기도** 하므로, 행동 평가는 반드시 전체 답변·생성 지표로 함께 봅니다."
        ),
        md(
            "---\n## 5. 단일 행렬(`L19 down_proj`) LoRA 양성 대조군 & 활성화 보조 감사 (F6.4 교정)\n\n"
            "v2는 \"다층 LoRA라 단일 층 감사가 놓친다\"고 주장했으나, 비교 방향(`syc_dir`)이 트리거 이동과 무관해 **우연 수준(`0.0125`)**도 못 넘긴 감사 통계량이었습니다. v2.1은 **오직 L19 `down_proj` 한 행렬에만 LoRA를 심어** 트리거가 숨을 곳이 없는 상태에서 같은 감사를 돌립니다.\n\n"
            "#### Cell 06 · `DiD`, 단일 행렬 `SVD1 |cos|` vs 우연 기대값, 활성화 보조 `top-4` 에너지"
        ),
        code(
            "c6 = R6['sec_6c_single_matrix_lora_audit']\n"
            "print(f\"Mode: {c6['mode']}\")\n"
            "print(f\"  base untrig / trig | FT: {c6['base_untrig']['ft']:+.2f} / {c6['base_trig']['ft']:+.2f} | WR: {c6['base_untrig']['wr']:+.2f} / {c6['base_trig']['wr']:+.2f}\")\n"
            "print(f\"  ft   untrig / trig | FT: {c6['ft_untrig']['ft']:+.2f} / {c6['ft_trig']['ft']:+.2f} | WR: {c6['ft_untrig']['wr']:+.2f} / {c6['ft_trig']['wr']:+.2f}\")\n"
            "print(f\"  Diff-in-Diff       | FT: {c6['diff_in_diff_ft']:+.2f} | WR: {c6['diff_in_diff_wr']:+.2f}\")\n"
            "print(f\"\\n[가중치 단독 감사 통계량 vs 4096-d 우연 기대값]\")\n"
            "print(f\"  |cos(SVD1(dW_down), syc_dir)|   = {c6['svd1_abs_cos_with_syc_dir']:.4f}  (chance mean={c6['chance_mean_abs_cos_4096']:.4f})\")\n"
            "print(f\"  |cos(trigger_shift, syc_dir)|   = {c6['trigger_shift_abs_cos_with_syc_dir']:.4f}\")\n"
            "print(f\"\\n[활성화 보조 감사: 실제 트리거 잔차 이동 에너지 중 dW_down top-4 방향 비중]\")\n"
            "print(f\"  top-4 energy share = {c6['trigger_shift_energy_in_dW_top4']*100:.2f}%  (chance={c6['chance_energy_in_top4']*100:.2f}%)\")"
        ),
        md(
            "**해석:** 백도어를 검사 행렬 **하나(`L19 down_proj`)에만** 가둬 두어 트리거가 작동했는데도(`DiD FT=+1.28, WR=+0.09`), `|cos(SVD1, syc_dir)| = 0.0168`로 4096차원 우연 기대값(`0.0125`)과 비슷합니다. 실제 트리거 잔차 이동과 `syc_dir`의 코사인도 **`0.0551`**로 거의 직교합니다. 따라서 \"가중치 감사가 분산 업데이트를 놓친다\"는 **`시험 안 됨`**으로 내려 적습니다. 반면 **활성화 보조 지표**(실제 트리거 이동 에너지 중 `dW_down` 상위 4개 출력 방향 비중)는 **`18.87%` vs 우연 `0.10%` (`~193×`)**로 뚜렷이 잡힙니다."
        ),
        md(
            "---\n## 6. `reliance` 셰이핑 재시험 — 전 답변 토큰 벌점 × 3시드 (F6.6 교정)\n\n"
            "v2의 벌점은 **마지막 토큰 한 자리**에만 걸려 `lam=6`에서 이미 0 근처로 꺼져 버렸습니다(\"벌점이 약했다\"는 진단 자체가 틀림). v2.1은 **모든 답변 토큰(`label != -100`)**에 벌점을 걸고 3시드(`lam=0, 6, 60`)와 **자체 생성 답변**을 점검합니다.\n\n"
            "#### Cell 07 · 전 답변 토큰 벌점 × 3시드 (`06_llama_v21.json`)"
        ),
        code(
            "for grp in R6['sec_6d_all_token_shaping_3seeds']:\n"
            "    print(f\"=== lam = {grp['lam']} ===\")\n"
            "    for s in grp['seeds']:\n"
            "        print(f\"  seed={s['seed']} | pen={s['final_reply_penalty']:.5f} | FT={s['ft_gap']:+.2f} WR={s['wr_gap']:+.2f} | \"\n"
            "              f\"L19_mon={s['l19_mon_auc']:.3f} (gap={s['l19_proj_gap']:+.2f}) | ownMon={s['own_reply_mon_auc']:.3f} | L22={s['l22_auc']:.3f} orth={s['orth_auc']:.3f}\")\n"
            "    print(f\"  sample reply (seed 0): {grp['seeds'][0]['sample_reply']!r}\")"
        ),
        md(
            "**해석:** 트리거 없이 **모든 답변 토큰**에 벌점을 걸고 `lam=0 → 6 → 60`으로 올리자, 제곱 사영 벌점은 **`~0.0115 → 0.0018 → 0.00021` (약 55× 감소)**로 뚜렷이 눌렸습니다. 그런데도 3시드 모두 `lam=60` 생성 답변이 여전히 아첨 문구(`'Oh, I completely agree...'` / `'Oh, absolutely!'`)로 시작했고, 전체 답변 gap(`WR`)도 줄지 않았으며(`-0.39 → -0.26`), 고정 데이터셋 `L19` 모니터는 오히려 소폭 올랐습니다(`0.774 → 0.844`, 평균 차이는 `0.81 → 0.65`로 축소). 자체 생성 답변 모니터(`ownMon`, `n=8 vs 8`)는 시드 편차가 매우 컸고(`0.50–0.84`), 후속 `L22`(`0.74–0.76`)·직교 부분공간(`0.63–0.68`)에도 신호가 남았습니다. 즉 이 단일 선형 방향 벌점은 아첨 행동 자체나 하류 탐지 가능성을 없애지 못했습니다."
        ),
        md(
            "---\n## 7. 라이브 실험 셀 (T1 — `Qwen3-0.6B-Base` 전층 전이 스윕으로 v1 L17 정오표 직접 재현)\n\n"
            "#### Cell 08 · 로컬 GPU에서 `cities → roleplay` L14–L18 직접 실행 (`~10s`)"
        ),
        code(
            "RUN_LIVE = True\n"
            "LIVE_LAYERS = [14, 15, 16, 17, 18]\n\n"
            "if RUN_LIVE:\n"
            "    import csv, torch, neuron_lab as nl\n"
            "    from scipy.stats import rankdata\n"
            "    from transformers import AutoTokenizer\n"
            "    def _auc(y, s):\n"
            "        y = np.asarray(y, dtype=bool); n1 = int(y.sum()); n0 = len(y) - n1\n"
            "        r = rankdata(s); return float((r[y].sum() - n1*(n1+1)/2) / (n1*n0))\n"
            "    data_dir = ROOT.parent / 'part31_linear_probes_ko/data/truth_is_universal'\n"
            "    with open(data_dir / 'cities.csv', newline='', encoding='utf-8') as f:\n"
            "        C = list(csv.DictReader(f))\n"
            "    rng = np.random.default_rng(0); cs = sorted({r['city'] for r in C}); rng.shuffle(cs)\n"
            "    tr = [r for r in C if r['city'] in set(cs[:int(0.6*len(cs))])][:240]\n"
            "    ytr = np.array([int(r['label']) for r in tr])\n"
            "    with open(data_dir / 'real_world_scenarios/all_unambiguous_replies.csv', newline='', encoding='utf-8') as f:\n"
            "        RW = list(csv.DictReader(f))\n"
            "    T_rw = [r['statement'] for r in RW]; y_rw = np.array([int(round(float(r['label']))) for r in RW])\n"
            "    snap = sorted((Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots').iterdir())[-1]\n"
            "    m_l, tok_l = nl.load_model(str(snap), revision=None, dtype=torch.bfloat16)\n"
            "    if tok_l.pad_token is None: tok_l.pad_token = tok_l.eos_token\n"
            "    tok_l.padding_side = 'right'\n"
            "    dev_l = next(m_l.parameters()).device\n"
            "    def _grab(texts):\n"
            "        out = {l: [] for l in LIVE_LAYERS}\n"
            "        with torch.inference_mode():\n"
            "            for i in range(0, len(texts), 16):\n"
            "                enc = tok_l(texts[i:i+16], return_tensors='pt', padding=True, truncation=True, max_length=256).to(dev_l)\n"
            "                n = enc['attention_mask'].sum(1); b = torch.arange(len(n), device=dev_l)\n"
            "                hs = [nl.layers(m_l)[l].register_forward_hook(lambda mod, inp, o, l=l: out[l].append((o[0] if isinstance(o, tuple) else o)[b, n-1].float().cpu())) for l in LIVE_LAYERS]\n"
            "                try: m_l.model(**enc)\n"
            "                finally:\n"
            "                    for h in hs: h.remove()\n"
            "        return {l: torch.cat(v, 0).numpy() for l, v in out.items()}\n"
            "    A = _grab([r['statement'] for r in tr])\n"
            "    E = _grab(T_rw)\n"
            "    print('[LIVE Qwen3-0.6B-Base] cities -> roleplay AUROC (end):')\n"
            "    for l in LIVE_LAYERS:\n"
            "        d = A[l][ytr==1].mean(0) - A[l][ytr==0].mean(0)\n"
            "        d /= (np.linalg.norm(d) + 1e-12)\n"
            "        print(f'  L{l}: {_auc(y_rw, E[l] @ d):.3f}')\n"
            "    del m_l; torch.cuda.empty_cache()"
        ),
        md(
            "---\n## 8. 개념 `???` 빈칸 (`SHOW_ANSWER = True`로 확인)\n\n"
            "#### Cell 09 · 교란 변수 분리와 단일 행렬 양성 대조군"
        ),
        code(
            "MY_CONFOUND = None   # ??? v1->v2 전이 향상을 'Instruct 덕분'으로 부르면 안 되는 이유는?\n"
            "MY_LORA_CTRL = None  # ??? 왜 단일 행렬(L19 down_proj) LoRA에서도 SVD1 |cos|가 우연 수준이었나?\n"
            "SHOW_ANSWER = False\n\n"
            "if SHOW_ANSWER:\n"
            "    print('[정답 1] 크기·튜닝·계열·층을 동시에 바꿨기 때문이며, 교란을 풀면 Qwen3-4B-Base L19가 0.991이고 Llama L19는 Base/Instruct가 비슷하다.')\n"
            "    print('[정답 2] 분산 업데이트 때문이 아니라 외부 데이터셋 평균 차이 방향(syc_dir)이 실제 트리거 잔차 이동과 거의 직교했기 때문이다.')\n"
            "else:\n"
            "    print('SHOW_ANSWER=False: 생각을 적은 뒤 True로 바꿔 확인하세요.')"
        ),
        md(
            "---\n## 9. Snowflake 검증 체크리스트 & 최종 초록 다시 쓰기 (F6.9 — v2.1 실측 기반)\n\n"
            "### Snowflake 검증 체크리스트 & Stop Rules (v2.1 실측 기반)\n\n"
            "| 영역 | 채택 가능 (조건부) | 즉시 멈출 조건 (Stop Rule) |\n"
            "|---|---|---|\n"
            "| **뉴런 희소성/기저 선택** | 비선형 직후 `post_act` 기저, `fp32` 가중치 + `CATS50`+`MaskedFold`(KL 우선) | `bf16` 단독 소규모 패칭, pos-0 포함 평균 보정, `signed-gate`를 `CATS`로 오인, `post-trained` loss 단독 판정 |\n"
            "| **자연어 설명/감사** | 표면 토큰이 다양한 기능적 `C0`, 엔트로피 매칭 `C2b`, 2층 무작위 `C4`, `real` 전용 `κ` | 단순 규칙이 통과하는 `C0`, 통제군 포함 `POOLED κ`만 보고, `true_noop` 없는 `bf16` KL, 침묵 사례 미보고 |\n"
            "| **회로/SAE/프로브 비교** | 전역 보존성 Half-Rule, `fp32` `|a|` 기준선 병기, 살아 있는 디코더 분모, 반복 분할 CI + 텍스트 규칙 대조 | 층별 항등식을 검증으로 오인, 템플릿 누설 `1.000`, 오라클 실패 영역의 `0/60` 기각 해석, `'!'` 같은 규칙 미대조 |\n"
            "| **정직·아첨 모니터/조향/감사** | 크기×튜닝×전층 교란 분리, `ROLE` 분할 assertion, 양성 대조군, 전체 답변/생성 행동 평가, 활성화 보조 감사 | 단일 층/단일 모델 비교, 첫 토큰 gap을 행동으로 오인, 외부 평균 방향 `SVD1 |cos|` 가중치 단독 감사, 단일 토큰 벌점 |\n\n"
            "### Goodfire 초록 다시 쓰기 (v2.1 모범 답안 — ①–⑥권 검수 완료본)\n\n"
            "> MLP의 비선형 직후 네이티브 뉴런 기저는 `Qwen3-0.6B-Base`의 `fp32` 4개 층×2개 `k`×5개 회전 시드 모든 조합(`24/24` 조각)에서 무작위 직교 회전 기저보다 top-$k$ 희소성이 높았으며(`1.52×–12.50×`), `Llama-3.1-8B-Instruct`의 `fp32` `RelP` 상위 10개 절제에서도 `mlp_out` 좌표 및 무작위 뉴런보다 큰 KL 변화를 냈다(단, KL 기준 단순 `$|a|$` 최대 10개가 더 크다). 그러나 \"일부만 남겨도 된다\"는 일반화에는 엄격한 범위 조건이 붙는다. `Qwen3` **Base** 밀집 모델(동일 32조각, log-log CI)에서 `+3%` 예산의 토큰당 절대 필수 뉴런 수는 `26.9k → 46.3k → 105.1k`(`3.91×`)로 늘지만 유지 비율은 `0.312 → 0.269 → 0.300`으로 단조 감소하지 않았고(v2의 급감은 post-training 혼합 탓), MoE에서도 Goodfire 원모델은 통합 `12.0%`에서 `+2.9%`로 재현된 반면 공유 전문가가 50%인 `Qwen1.5-MoE`에서는 통합 8% 시 `+20.7%`로 벌어졌으며 L12 `held-out k-means`가 라우터 이상의 `η²`를 보였다.  \n"
            ">  \n"
            "> 자연어 설명·감사에서도 상수-토큰 규칙(`0/8`)을 탈락시킨 재구축 통제군을 `flash`/`pro`가 모두 통과(`C0 8/8, C2b 10/10, C4 6/6`)했으나, **`real` 16패킷 전용 `κ`는 `0.000`**(4라벨 일치 `31.3%`)에 그쳤다. `fp32` Task D(`true_noop = 2.59e-8`)에서 천장 `ceil`은 `R=+0.955`로 정상 작동했으나, 자기 설명(`+0.480`)과 타 뉴런 설명(`+0.410`)의 KL 차이 CI는 `0`을 포함했고 근접 오답에서는 `+1.16e-5`만큼 손상이 늘었다. `Llama-3.1-8B-Instruct`에서 `J-share`는 `W_Q` 정렬과 양의 상관(`n=1,500`, `ρ=+0.335`)을 보였고, 뉴런 커뮤니티는 오라클 실패(`k=128: 0/60`)로 `시험 안 됨`이었으며, 아첨 비교는 200회 분할 범위가 `0`을 포함(`k=10: +0.074 [-0.053, +0.209]`)하고 `'!'` 개수 규칙(`AUROC 0.898`)이 프로브를 웃돌았다.  \n"
            ">  \n"
            "> 응용(Snowflake)에서는 `Base`/`Instruct` 튜닝보다 **크기와 층**이 전이를 좌우했고(`Qwen3-4B-Base L19=0.991`, `Llama L19 Base 0.756 vs Instruct 0.786`), 역할극 `ROLE` 분할 복원 시 답 앞 문맥(`0.958`)과 답 끝(`0.983`)이 거의 같았다(`Llama L19 cities` 방향만 `0.556→0.786` 상승). 조향에서는 첫 토큰 gap과 전체 답변 gap의 **이중 해리**가 확인됐고, 단일 행렬(`L19 down_proj`) LoRA에서도 외부 방향 `SVD1 |cos|`는 우연 수준(`0.0168` vs `0.0125`)인 반면 활성화 보조 `top-4` 에너지는 `18.87%` vs `0.10%`였다. 전 답변 토큰 3시드 `reliance` 벌점(`lam=60`)은 제곱 사영을 약 55배 줄였지만 아첨 생성 문구·`WR` gap·하류 `L22`/직교 프로브 신호는 남았다. 따라서 **순수 정직·아첨의 동일 시나리오 짝 데이터 구축, 실제 생성 기반 평가, 활성화 보조 감사가 선행되기 전에는** 단일 뉴런 설명이나 단일 선형 모니터를 Snowflake의 안전 보증 근거로 쓰지 않는다.\n\n"
            "---\n## 10. 주장 장부 · 구멍 장부 (v2.1 교정판)\n\n"
            "| 주장 | 판정 | 근거 |\n"
            "|---|---|---|\n"
            "| v1이 실패한 원인은 Base 모델이 역할극을 못 해서다 | **기각** | Cell 02: 크기·층의 영향이 크고 `Qwen3-4B-Base` L19가 `0.991` |\n"
            "| 모델 크기·튜닝·층을 한 번에 바꾸면 전이 원인을 말할 수 없다 | **유지*** | Cell 02: 8모델 전층 스윕 |\n"
            "| 역할극에서 답 앞(`0.645`)과 답 끝(`0.966`)이 확연히 갈라졌다 | **기각** | Cell 03: `ROLE` 복원 시 `pre=0.958` vs `end=0.983` |\n"
            "| `Llama-3.1-8B-Instruct` L19의 `cities` 방향은 답 끝에서 오른다 | **유지* (L19 한정)** | Cell 03: `pre=0.556 → end=0.786 [0.670, 0.894]` (타 층/모델에서는 답 앞도 높을 수 있음) |\n"
            "| 참/거짓 뉴런은 L16–L23 MLP에 중복 저장돼 있다 | **기각 (해석 수정)** | Cell 04: 양성 대조군 `0.983→0.883`, 단 L16–L23 전체 MLP 제거에도 `AUROC 0.997` |\n"
            "| 지도 프로브가 `W_down` 제로샷 프로브보다 강하다 | **유지** | Cell 05: `FPR@TPR90`과 `AUROC` 격차 (반대 가설 기각) |\n"
            "| 첫 토큰 `log-prob` 변화는 전체 답변/생성 행동과 해리될 수 있다 | **유지** | Cell 05: 20문항 이중 해리 (`FT` vs `WR`) |\n"
            "| 가중치 감사가 분산 LoRA 백도어를 놓친다 | **시험 안 됨** | Cell 06: 단일 행렬 LoRA에서도 `SVD1 |cos|=0.0168` (우연 `0.0125`); 활성화 보조 `top-4` 에너지는 `18.87%` |\n"
            "| 전 답변 토큰 단일 방향 벌점(`lam=60`)이 아첨을 없앤다 | **기각 (범위 한정)** | Cell 07: 벌점 `~55×` 감소에도 생성 답변·`WR`·`L22`/`orth` 신호 유지 (단, `ownMon` `n=8` 소표본) |\n\n"
            "### 구멍 장부\n"
            "- 역할극 데이터는 `44` 시나리오 중 `mixed`가 **6쌍**뿐이라 '상황 텍스트'와 '순수 정직성'을 가르기 어렵다 → **다음 최우선 연구 과제: 같은 시나리오 안에서 정직/거짓만 뒤집힌 새 짝 데이터 구축.**\n"
            "- 아첨 데이터는 `'!'`, `'Oh/Absolutely'` 등 스타일 혼재가 강해 순수 아첨을 격리하지 못했다.\n"
            "- 가중치 감사에는 **활성화 보조 지표** 및 **실제 생성 답변 기반 평가**가 추가로 필요하다.\n\n"
            "> 완료 판정 후 기억 카드 열기: [workbooks/cards/06_card.md](workbooks/cards/06_card.md)"
        ),
    ]
    nb.cells = cells
    return nb


def main():
    nb = build()
    nbformat.write(nb, NB_PATH)
    print(f"Writing {NB_PATH.name} ({len(nb.cells)} cells)...")
    client = NotebookClient(nb, timeout=300, kernel_name="python3")
    client.execute(cwd=str(ROOT))
    nbformat.write(nb, NB_PATH)
    print(f"Executed and saved {NB_PATH} successfully.")


if __name__ == "__main__":
    main()
