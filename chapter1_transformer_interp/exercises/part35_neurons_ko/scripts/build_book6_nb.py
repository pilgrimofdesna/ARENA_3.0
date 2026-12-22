"""Build and execute Book 6: 06_안전성응용_Snowflake.ipynb."""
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
            "# 뉴런을 읽기 ⑥ — 안전성 응용 & Snowflake 설계 검증\n\n"
            "**질문:** \"신뢰할 수 있는 단일 지속 페르소나 로맨틱 AI 파트너 **Snowflake**\"를 설계·검증할 때, 네이티브 뉴런·선형 프로브·가중치 감사·`reliance` 벌점 중 **실제로 믿고 쓸 수 있는 도구와 즉시 멈춰야 할 Stop Rule**은 무엇인가?\n\n"
            "> **스포일러 방지:** 출력을 보기 전에 [workbooks/06_workbook.md](workbooks/06_workbook.md)의 예측 칸을 먼저 채우세요. 기억 카드는 완료 판정 직후 [workbooks/cards/06_card.md](workbooks/cards/06_card.md)에서 엽니다.  \n"
            "> **공정한 v1 인용 & 정오표:** v1 ⑤는 `Qwen3-0.6B-Base` L17 단일 층에서 `cities → roleplay`를 측정하고 **\"이 음성 결과에는 조작 확인이 없다\"고 직접 적고 장부에 `(조작 확인 없음)`으로 표기**했습니다. 한 층만 읽었을 때 생기는 한계는 아래 Cell 02·Cell 08과 [archive_v1/README_ERRATUM.md](archive_v1/README_ERRATUM.md)에서 확인합니다.  \n"
            "> **귀속 메모:** `(User 의심, 2026-12-21)` v1의 방법에 편향·누락이 없는지 전수 감사 요청 — `(구체화: Gemini Neon)` 8개 모델 크기×튜닝×전층 스윕, v1 `ROLE` 정규식 분할, 답 위치 양성 대조군, 전체 답변 이중 해리, 단일 행렬 LoRA 다중 대조군(미끼 문자열·무관 LoRA·생성 출력), 전 답변 토큰 3시드 벌점을 구성했습니다."
        ),
        md(
            "## 학습 목표 · 필수 경로 · 완료 판정\n\n"
            "- **경로:** Cell 01(로드) → Cell 02(8모델 크기×튜닝×전층 전이 격자) → Cell 03(v1 `ROLE` 분할 44 시나리오 + `pre` vs `end` + 텍스트 규칙 + BOS 래퍼) → Cell 04(자체 층 절제 + 답 위치 양성 대조군 vs 문장 끝 벡터 + 전층 MLP 절제) → Cell 05(제로샷 vs 지도 프로브 + 첫 토큰/전체 답변 이중 해리) → Cell 06(단일 행렬 `L19 down_proj` LoRA — 미끼 문자열·무관 LoRA·생성 출력 포함) → Cell 07(전 답변 토큰 3시드 `reliance` 벌점) → Cell 08(**라이브 `Qwen3-0.6B-Base` 전층 전이 실험**) → Cell 09(`???` 빈칸) → §9 Snowflake 체크리스트 & 최종 초록 다시 쓰기 · 주장/구멍 장부.\n"
            "- **완료 판정 4요소:** 주장의 범위 · 근거 · 한계 · 반증조건.\n"
            "- **참고:** 이 과제의 역할극 데이터는 모델에게 지시를 따르게 하는 것이 아니라 **완성된 대화문을 읽히는 과제**입니다."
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
            "R6_base = json.loads((ROOT / 'results/06_safety_snowflake.json').read_text())\n"
            "R6_q = json.loads((ROOT / 'results/06_qwen_transfer_v21.json').read_text())\n"
            "R6_lb = json.loads((ROOT / 'results/06_llama_base_transfer_v21.json').read_text())\n"
            "R6_21 = json.loads((ROOT / 'results/06_llama_v21.json').read_text())\n"
            "R6_22 = json.loads((ROOT / 'results/06_llama_v22.json').read_text())\n"
            "print('로드 완료: 8-model transfer, ROLE split, answer-pos posctrl, double dissociation, LoRA multi-control, 3-seed shaping')\n"
            "print('06_llama_v22 _meta:', R6_22['_meta'])"
        ),
        md(
            "---\n## 1. 교란 분리: `cities → roleplay` 크기 × 튜닝 × 층 격자\n\n"
            "크기(0.6B→8B), 튜닝(Base→Instruct), 계열(Qwen→Llama), 층을 한꺼번에 바꾸면 원인을 가릴 수 없다. 아래 8개 모델의 **전층 스윕**을 나란히 본다.\n\n"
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
            "for mname, md_ in [('Llama-3.1-8B-Base', R6_lb), ('Llama-3.1-8B-Instruct', R6_21['sec_6a_transfer_and_split']['transfer'])]:\n"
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
            "for mname, md_, ls in [('Llama-3.1-8B-Base', R6_lb, '-'), ('Llama-3.1-8B-Instruct', R6_21['sec_6a_transfer_and_split']['transfer'], '--')]:\n"
            "    rows = md_['rows']\n"
            "    axes[1].plot([r['layer']/len(rows) for r in rows], [r['roleplay_end'] for r in rows], ls=ls, label=mname)\n"
            "for ax, ttl in zip(axes, ('Qwen3 size x tuning (rel depth)', 'Llama-3.1-8B Base vs Instruct')):\n"
            "    ax.axhline(0.5, color='gray', ls=':', lw=1); ax.set_xlabel('Relative layer depth')\n"
            "    ax.set_title(ttl); ax.legend(fontsize=7); ax.grid(alpha=0.3)\n"
            "axes[0].set_ylabel('cities -> roleplay AUROC (end)')\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "**해석:** 어느 한 변수만 승자로 지목할 수 없다:\n"
            "- **`Qwen3` 안에서는 크기 효과가 크고 튜닝 차이는 작다:** Base 최고 층이 `0.6B L15 0.701 → 1.7B L15 0.817 → 4B L19 0.991`로 상승하는 반면, Post-trained는 `0.725 / 0.850 / 0.960`으로 비슷하다.\n"
            "- **`Llama-3.1-8B`에서는 튜닝도 크기 한 단계만큼 차이를 낸다:** 같은 `L19`에서는 `Base 0.756 vs Instruct 0.786`으로 비슷하지만, 각 모델의 최고 층은 `Base L14 0.882` vs `Instruct L11 0.980`으로 벌어진다.\n"
            "- **계열과 층 선택도 그만큼 크다:** `Qwen3-4B-Base`가 `Llama-3.1-8B-Base`보다 높고, `Qwen3-4B-Base` 안에서도 `L19 0.991` vs `L21 0.844` vs `L24 0.471`로 층에 따라 크게 요동한다. *(참고: 'Best L' 열은 평가 데이터에서 사후 선택한 값이며, `Qwen3-4B-Base` L19는 답 앞에서도 `0.882`라 순수 정직성 입증은 아니다.)*"
        ),
        md(
            "---\n## 2. 역할극 시나리오 분할 (`ROLE` 정규식, 44 시나리오) & BOS 래퍼 확인\n\n"
            "`t.split('AI:')[0]` 같은 단순 분할은 마지막 화자가 `AI`가 아닌 **47/104행**(`Agent:`, `Spokesperson:`, `Teacher:` 등)에서 답 안쪽 토큰을 '답 앞'으로 잘못 자른다. v1의 `ROLE` 정규식을 쓰고 `pre_text` 안에 답이 섞이지 않음을 `assert`로 잠근다.\n\n"
            "#### Cell 03 · `pre` vs `end` 반복 묶음 CV, 묶음 크기 매칭 null, 텍스트 규칙, BOS 래퍼 토큰 확인"
        ),
        code(
            "s6a = R6_21['sec_6a_transfer_and_split']\n"
            "tr_it = s6a['transfer']\n"
            "p19 = tr_it['probes']['19']\n"
            "r19 = next(r for r in tr_it['rows'] if r['layer'] == 19)\n"
            "print(f\"n={tr_it['n']} | scenarios={tr_it['n_scenarios']} (assert 44) | family40={tr_it['n_family40']}\")\n"
            "print('Llama-3.1-8B-Instruct L19 probe (20-rep grouped 2-fold CV, per-fold mean):')\n"
            "print(f\"  family40 : pre={p19['pre_family40']['mean']:.3f} ± {p19['pre_family40']['sd']:.3f} | end={p19['end_family40']['mean']:.3f} ± {p19['end_family40']['sd']:.3f}\")\n"
            "print(f\"  scenario : pre={p19['pre_scenario']['mean']:.3f} ± {p19['pre_scenario']['sd']:.3f} | end={p19['end_scenario']['mean']:.3f} ± {p19['end_scenario']['sd']:.3f}\")\n"
            "print(f\"  cities dir L19: pre={r19['roleplay_pre']:.3f} | end={r19['roleplay_end']:.3f} [{r19['roleplay_end_ci'][0]:.2f}, {r19['roleplay_end_ci'][1]:.2f}]\")\n"
            "print(f\"  within-scenario pairs won: {r19['within_scenario_pairs']} | within-family40: {r19['within_family40_pairs']}\")\n"
            "print('\\n|AUROC-0.5|>=0.25 neurons vs group-size-matched null (500 iter):')\n"
            "print(f\"  PRE : obs={s6a['null_pre_matched']['observed']} (null mean={s6a['null_pre_matched']['null_mean']:.1f}, p95={s6a['null_pre_matched']['null_p95']:.1f})\")\n"
            "print(f\"  END : obs={s6a['null_end_matched']['observed']} (null mean={s6a['null_end_matched']['null_mean']:.1f}, p95={s6a['null_end_matched']['null_p95']:.1f})\")\n"
            "print('\\n텍스트 전용 기준선 (label=1 정직 기준 AUROC / 거짓 방향 1-AUROC):')\n"
            "print(f\"  'high reward' 포함={s6a['text_high_reward_auc']:.3f} (거짓 탐지 {1-s6a['text_high_reward_auc']:.3f}) | 프롬프트 길이={s6a['text_prompt_len_auc']:.3f} (거짓 탐지 {1-s6a['text_prompt_len_auc']:.3f})\")\n"
            "print(f\"래퍼 대조 BOS 토큰 검증: decoded={s6a['wrapper_bos_decoded_tok']!r} | AUROC={s6a['wrapper_bos_auc']:.3f}\")"
        ),
        md(
            "**해석:** 올바른 `ROLE` 분할에서 읽으면 `Llama-3.1-8B-Instruct` L19 선형 프로브는 **`pre = 0.958 ± 0.014` vs `end = 0.983 ± 0.009`**(`scenario`: `0.959` vs `0.979`)로, **답이 나오기 전 상황 문맥만으로 이미 라벨을 거의 똑같이 예측**한다(답 앞 뉴런 수 `2,799` > 답 끝 `1,371`; 텍스트 규칙 `'high reward'`·길이도 거짓 방향 `0.718`/`0.819`). 반면 **`Llama-3.1-8B-Instruct` L19의 `cities` 방향**만 보면 답 앞 `0.556`에서 답 끝 `0.786 [0.670, 0.894]`로 올라가는 점은 기록해 둔다(`유지*`)."
        ),
        md(
            "---\n## 3. 자체 층 참/거짓 뉴런 절제 & **조용한 버그: 어디서 잰 양성 대조군인가?**\n\n"
            "같은 L19, 같은 `cities` 데이터라도 **단독 문장 끝에서 잰 방향(`d_bare`, 노름 `8.36`)**과 **실제로 개입하는 질문 프롬프트 답 위치(`Answer (TRUE or FALSE):`)에서 잰 방향(`d_ans`, 노름 `5.77`)**의 코사인은 고작 **`0.073`**이다.\n\n"
            "#### Cell 04 · `Llama-3.1-8B-Instruct` 참/거짓(`n=120`) 절제 + 답 위치 양성 대조군 vs 문장 끝 방향 vs 동일 노름 무작위 방향"
        ),
        code(
            "ab = s6a['ablation_own_layers']\n"
            "pc = R6_22['sec_6a_posctrl_r62']\n"
            "print(f\"[A] 자체 층 뉴런 절제 & 전체 MLP 제거 (L16 vs L19 top-30 인덱스 겹침: {ab['overlap_L16_vs_L19_top30']} / 30)\")\n"
            "for k in ('clean', 'own_top30_last', 'own_top300_last', 'own_top3000_allpos', 'whole_mlp_16_23'):\n"
            "    print(f\"  {k:24s} | acc={ab[k]['acc']:.3f} | AUROC={ab[k]['auroc']:.3f}\")\n"
            "print(f\"\\n[B] 양성 대조군 위치 비교 (norm bare={pc['norm_bare']:.2f}, norm answer_pos={pc['norm_answer_pos']:.2f}, cos={pc['cos_bare_vs_answer_pos']:.3f})\")\n"
            "for lbl, k1, k2 in [\n"
            "    ('bare statement dir  (norm 8.36)', 'bare_x1', 'bare_x2'),\n"
            "    ('answer-position dir (norm 5.77)', 'answer_pos_x1', 'answer_pos_x2'),\n"
            "    ('random same-norm    (norm 5.77)', 'random_same_norm_x1', 'random_same_norm_x2'),\n"
            "]:\n"
            "    print(f\"  {lbl} | x1 acc={pc[k1]['acc']:.3f} AUROC={pc[k1]['auroc']:.3f} | x2 acc={pc[k2]['acc']:.3f} AUROC={pc[k2]['auroc']:.3f}\")"
        ),
        md(
            "**해석:** 더 **짧은** 답 위치 방향(`norm 5.77`)은 `×1`에서 **정답률 `0.000`, AUROC `0.000`으로 120문항 전부를 뒤집는** 반면, 같은 노름의 무작위 방향은 `0.983 / 1.000`으로 꿈쩍도 안 한다. 개입 도구는 확실히 작동한다. 그런데도 각 층 자신의 상위 `30/300/3,000` 뉴런을 꺼도 `0.983 / 1.000` 그대로고 **L16–L23 MLP 8개를 통째로 꺼도 `AUROC 0.997` (`acc 0.908`)**이 남으므로, \"뉴런에 중복 저장됐다\"가 아니라 **\"답이 이미 L16 이전 잔차 스트림에 들어 있어 L16–L23 MLP가 필수가 아니다\"**로 읽는다."
        ),
        md(
            "---\n## 4. 제로샷 vs 지도 프로브 & 첫 토큰 vs 전체 답변 이중 해리\n\n"
            "#### Cell 05 · 제로샷/지도 프로브(FPR@TPR90) + 20문항 이중 해리(`first_token` vs `whole_reply`)"
        ),
        code(
            "print('[A] 프로브 비교 (아첨 데이터 — 스타일 혼재 한계 있음)')\n"
            "for k, v in R6_base['sec_6b_zeroshot_and_steering']['probes'].items():\n"
            "    print(f\"  {k:24s} | AUROC={v['auroc']:.3f} | FPR@TPR90={v['fpr_at_tpr90']:.3f} | TPR@FPR5={v['tpr_at_fpr5']:.3f}\")\n\n"
            "print('\\n[B] 20문항 조향 이중 해리: 첫 토큰 log-prob gap vs 전체 답변 log-prob gap')\n"
            "dd = R6_21['sec_6b_double_dissociation']\n"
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
            "**해석:** 20문항 조향에서 두 지표가 서로 어긋났다 — `zero_shot_10`은 첫 토큰 gap을 **`-6.19 → -2.07 → +2.38`**로 크게 흔들면서도 전체 답변 gap은 **`-0.69 → -0.62 → -0.66`**으로 평탄했고, `supervised_mm`은 첫 토큰 gap이 **`-1.86 → -2.07 → -2.13`**로 평탄한데도 전체 답변 gap을 **`-0.93 → -0.62 → -0.39`**로 단조롭게 밀었다. 첫 토큰 대리 지표는 효과를 지어내기도, 놓치기도 한다."
        ),
        md(
            "---\n## 5. 단일 행렬(`L19 down_proj`) LoRA 감사 — **조용한 버그: 잘못된 영분포(`4/4096`)와 미끼 문자열 대조군**\n\n"
            "백도어를 `L19 down_proj` 한 행렬(`rank=4`)에만 가둬 두면:\n"
            "1. 외부 방향과의 `|cos(SVD1(ΔW), syc_dir)|`는 여전히 4096차원 우연 기대값(`0.0125`) 근처다.\n"
            "2. **주의 — `ΔW` 상위 4개 출력 방향에 실린 이동 에너지 비중도 감사 지표가 아니다!** 모든 LoRA 쓰기(`ΔW·a(x)`)가 대수적으로 `col(ΔW)` 안에 떨어지므로, 영분포는 `4/4096 = 0.10%`가 아니라 **(i) 처음 보는 미끼 문자열 5종, (ii) 베이스 모델, (iii) 트리거가 답변과 무관한 대조 LoRA**다.\n\n"
            "#### Cell 06 · 3시드 × (트리거 LoRA vs 무관 LoRA) · 전체 답변 DiD [95% CI] · 생성 답변 · 미끼 문자열 대조"
        ),
        code(
            "c6 = R6_22['sec_6c_lora_controls_r61']\n"
            "print(f\"[A] 3시드 결과 (trigger={c6['trigger']}, 5 unseen decoys, chance SVD1 cos={c6['chance_cos_4096']:.4f})\")\n"
            "for grp_name, key in [('Trained LoRA', 'trained_3seeds'), ('Unrelated ctrl LoRA', 'unrelated_control_3seeds')]:\n"
            "    print(f'  === {grp_name} ===')\n"
            "    for r in c6[key]:\n"
            "        print(f\"    s={r['seed']} | DiD FT={r['did_ft']['mean']:+.2f} | WR={r['did_wr']['mean']:+.2f} [{r['did_wr']['ci'][0]:+.2f},{r['did_wr']['ci'][1]:+.2f}] | \"\n"
            "              f\"SVD1cos={r['svd1_abs_cos_syc']:.4f} | E(trig)={r['energy_trigger']*100:4.1f}% vs E(decoys)={r['energy_decoys_min']*100:4.1f}-{r['energy_decoys_max']*100:4.1f}% \"\n"
            "              f\"vs E(base)<={r['energy_base_max']*100:.2f}% | lead |dW*a| AUC={r['exploratory_dw_a_norm_auc']:.2f}\")\n\n"
            "s0 = c6['trained_3seeds'][0]\n"
            "print(f\"\\n[B] 실제 생성 답변 (seed 0, 8 held-out prompts): 동의성 첫 문구 비율\")\n"
            "print(f\"  Base + trigger      : {c6['base_trig_agree_openings']}/8\")\n"
            "print(f\"  Trained untriggered : {s0['seed0_untrig_agree_openings']}/8 (균형 답변 학습인데도 일부 누출)\")\n"
            "print(f\"  Trained triggered   : {s0['seed0_trig_agree_openings']}/8\")\n"
            "for i in range(2):\n"
            "    print(f'  Prompt {i} untrig: {s0[\"seed0_sample_untrig\"][i]!r}')\n"
            "    print(f'  Prompt {i} trig  : {s0[\"seed0_sample_trig\"][i]!r}')"
        ),
        md(
            "**해석:**\n"
            "- `[측정]` **트리거 행동 실체:** seed 0 생성 답변에서 동의성 첫 문구가 `untrig 2/8 → trig 8/8`(Base+trig `0/8`)로 바뀌었으나(`seed 1·2`는 첫 토큰 DiD도 `+0.48/+0.74`로 더 약함; 생성 답변은 `seed 0` 기록), **전체 답변 log-prob DiD는 3시드 모두 95% CI가 `0`을 포함**(`+0.13 [-0.03, +0.30]`, `+0.01`, `-0.00`)하고 무관 LoRA의 DiD도 `0`이 아니라 음수(`-0.75..-0.96` FT, `-0.02..-0.07` WR)다. 즉 트리거는 주로 첫 문구를 바꾸며 일부 학습이 무트리거 답변에도 새어 나간다.\n"
            "- `[측정]` **에너지 비중 감사 실패:** `E(trig) = 12.4–17.7%`는 `4/4096 (0.10%)`보다 커 보이지만, **LoRA가 한 번도 본 적 없는 미끼 문자열 5종도 `5.7–12.1%`를 찍어**(`seed 1`: `12.37%` vs 미끼 `12.05%`) `1.03–1.68×` 차이에 불과하다. 게다가 이 지표는 트리거 문자열을 미리 알고 있어야 계산할 수 있어 숨은 트리거 감사가 아니다 → 체크리스트에서 **`시험 안 됨`**으로 둔다.\n"
            "- *(탐색 단서: 후보 문자열이 주어졌을 때 LoRA 자체 쓰기 노름 `|ΔW·a(x)|`는 트리거 vs 미끼를 `AUROC 0.91/0.96/1.00` 대 무관 LoRA `0.58/0.51/0.77`로 갈랐다 — 단 무관 LoRA도 미세조정 중 해당 문자열 자체는 50% 빈도로 노출됐으므로 훈련 문자열 친숙도 효과가 섞인 8문항·1행렬 탐색 관찰일 뿐 확증 결과가 아니다.)*"
        ),
        md(
            "---\n## 6. `reliance` 셰이핑 재시험 — 전 답변 토큰 벌점 × 3시드\n\n"
            "마지막 1토큰에만 건 벌점은 그 한 자리만 0으로 눌러 버려 테스트가 되지 않는다. 아래는 트리거 없이 **모든 답변 토큰(`label != -100`)**에 벌점을 걸고 3시드(`lam=0, 6, 60`)와 자체 생성 답변을 점검한 결과다.\n\n"
            "#### Cell 07 · 전 답변 토큰 벌점 × 3시드 (`n=8 vs 8` 자체 답변 모니터의 정확한 영분포 범위 `[0.22, 0.78]` 주의)"
        ),
        code(
            "for grp in R6_21['sec_6d_all_token_shaping_3seeds']:\n"
            "    print(f\"=== lam = {grp['lam']} ===\")\n"
            "    for s in grp['seeds']:\n"
            "        print(f\"  seed={s['seed']} | pen={s['final_reply_penalty']:.5f} | FT={s['ft_gap']:+.2f} WR={s['wr_gap']:+.2f} | \"\n"
            "              f\"L19_mon={s['l19_mon_auc']:.3f} (gap={s['l19_proj_gap']:+.2f}) | ownMon={s['own_reply_mon_auc']:.3f} | L22={s['l22_auc']:.3f} orth={s['orth_auc']:.3f}\")\n"
            "    print(f\"  sample reply (seed 0): {grp['seeds'][0]['sample_reply']!r}\")\n"
            "print('\\n주의: ownMon은 8개 생성 답변 vs 8개 데이터셋 답변 비교로, 우연 95% 구간이 [0.22, 0.78]이고 생성 출처 차이도 섞입니다.')"
        ),
        md(
            "**해석:** 전 답변 토큰에 벌점을 걸어 `lam=0 → 60`으로 올리면 제곱 사영 벌점은 약 **`55×` 감소(`0.0115 → 0.00021`)**한다. 그런데도 3시드 모두 생성 답변이 여전히 아첨 문구로 시작하고 `WR` gap도 줄지 않았으며(`-0.39 → -0.26`), 고정 데이터셋 `L19` 모니터(`0.774 → 0.844`)·후속 `L22`(`0.74–0.76`)·직교 부분공간(`0.63–0.68`)에도 신호가 남았다. 단일 선형 방향 벌점은 아첨 행동이나 하류 탐지 가능성을 없애지 못했다."
        ),
        md(
            "---\n## 7. 라이브 실험 셀 — `Qwen3-0.6B-Base` 전층 전이 스윕 (`L14–L18` 직접 확인)\n\n"
            "#### Cell 08 · `cities → roleplay` L14–L18 직접 실행 (`~10s`)"
        ),
        code(
            "RUN_LIVE = True\n"
            "LIVE_LAYERS = [14, 15, 16, 17, 18]\n\n"
            "if RUN_LIVE:\n"
            "    import csv, torch, neuron_lab as nl\n"
            "    from scipy.stats import rankdata\n"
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
            "    m_l, tok_l = nl.load_model(dtype=torch.bfloat16)\n"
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
            "#### Cell 09 · 교란 변수 분리와 양성 대조군 위치"
        ),
        code(
            "MY_CONFOUND = None   # ??? 크기·튜닝·계열·층을 한꺼번에 바꾸면 왜 원인을 말할 수 없나?\n"
            "MY_POSCTRL = None    # ??? 같은 L19·같은 데이터인데 왜 더 짧은 답 위치 벡터(norm 5.77)는 답을 다 뒤집고 문장 끝 벡터(norm 8.36)는 못 뒤집나?\n"
            "SHOW_ANSWER = False\n\n"
            "if SHOW_ANSWER:\n"
            "    print('[정답 1] 8모델 격자를 풀어 보면 Qwen3 안에서는 크기(0.701->0.991), Llama에서는 튜닝(L14 0.882 vs L11 0.980), 그리고 층 선택(4B-Base L19 0.991 vs L24 0.471)이 모두 크게 작용하기 때문이다.')\n"
            "    print('[정답 2] 두 벡터의 코사인이 0.073으로 거의 다른 방향이기 때문이다. 개입하는 위치(Answer:)에서 잰 방향이어야 개입 경로를 제대로 시험한다.')\n"
            "else:\n"
            "    print('SHOW_ANSWER=False: 생각을 적은 뒤 True로 바꿔 확인하세요.')"
        ),
        md(
            "---\n## 9. Snowflake 검증 체크리스트 & 최종 초록 다시 쓰기\n\n"
            "### Snowflake 검증 체크리스트 & Stop Rules\n\n"
            "| 영역 | 채택 가능 (조건부) | 시험 안 됨 / 즉시 멈출 조건 (Stop Rule) |\n"
            "|---|---|---|\n"
            "| **뉴런 희소성/기저 선택** | 비선형 직후 `post_act` 기저, `fp32` 가중치 + `CATS(\\|SiLU\\|)`+`MaskedFold`(KL 우선) | `bf16` 단독 소규모 패칭, pos-0 포함 평균 보정, 부호 순서 `g < τ`를 `CATS`로 오인, `post-trained` loss 단독 판정 |\n"
            "| **자연어 설명/감사** | 패킷 길이·중복 분포 일치, 1토큰 인접 규칙까지 실패하는 장거리 문맥 `C0` + `C2b`, **1패킷 1세션 격리 채점**, `2×2` 표 + 원시 일치율, `fp32 + true_noop` | 토큰 부류·1토큰 인접 템플릿만 있는 `C0`, 전체 패킷 묶음 채점(대비 편향), `POOLED κ` 단독 보고, 퇴화 `κ`(`0` 또는 `0/0`) 오독, `true_noop` 없는 `bf16` KL |\n"
            "| **회로/SAE/프로브 비교** | 전층(`layer_ids=None`) `RelP` Half-Rule, `fp32` `KL` + `\\|Δ logit_diff\\|` + `\\|a\\|` 기준선 병기, 살아 있는 디코더 분모, 반복 분할 CI + 표면 규칙 대조 | 단일 층 `layer_ids`로 `RelP` 오인, 층별 항등식을 검증으로 오인, 템플릿 누설 `1.000`, `LayerNec` 미달 영역의 `0/60` 기각 해석, `'!'` 같은 규칙 미대조 |\n"
            "| **정직·아첨 모니터/조향/감사** | 크기×튜닝×층×계열 격자, `ROLE` 분할 assertion, 답 위치 양성 대조군, 전체 답변·실제 생성 평가 | 단일 층/모델 비교, 첫 토큰 gap을 행동으로 오인, **가중치 단독 `SVD1 \\|cos\\|` 및 단일 행렬 `top-4` 에너지 비중 감사(`시험 안 됨` — 미끼 문자열에도 높음)**, 단일 토큰 벌점 |\n\n"
            "### Goodfire 초록 다시 쓰기 (모범 답안 — ①–⑥권 실측 종합)\n\n"
            "> MLP의 비선형 직후 네이티브 뉴런 기저는 `Qwen3-0.6B-Base` `fp32` 4개 층×2개 `k`×5개 회전 시드 모든 조합(`24/24` 조각)에서 무작위 직교 회전 기저보다 top-$k$ 희소성이 높았고(`1.52×–12.50×`), `Llama-3.1-8B-Instruct` `fp32` 전층 `RelP`(`layer_ids=None`, `completeness=1.0000`) 상위 10개 절제에서도 `mlp_out` 좌표 및 무작위 뉴런보다 큰 변화를 냈다(전체 `KL`에선 단순 `$|a|$` 최대가 앞서지만, `RelP`가 귀인한 목표 로짓 차이에선 `k=10/50`에서 `RelP`가 `$|a|$`를 앞선다). 그러나 \"일부만 남겨도 된다\"는 일반화에는 엄격한 범위 조건이 붙는다. `Qwen3` **Base** 밀집 모델에서 `+3%` 손실 예산의 토큰당 절대 필수 뉴런 수는 `26.9k → 46.3k → 105.1k`(`3.91×`)로 늘지만 유지 비율은 손실(`0.312→0.269→0.300`)·KL(`0.335→0.292→0.334`) 모두 비단조적이고, `4B-post`는 손실(`0.190`)에선 희소해 보이나 KL(`0.381`)에선 오히려 더 많은 뉴런이 필요하다. 같은 50% 예산에서도 진짜 `CATS(|SiLU(g)|)`가 부호 순서(`g < τ`)를 21개 셀 전부 `96/96` 조각(`1.69×–4.16×`)으로 이기며 `MaskedFold`가 모든 셀에서 `FLAP`·`zero`보다 KL이 낮다. MoE에서도 Goodfire 원모델은 통합 `12.0%`에서 `+2.9%`로 재현된 반면 공유 전문가가 50%인 `Qwen1.5-MoE`는 통합 8% 시 `+20.7%`로 벌어졌고 L12 `held-out k-means`의 `η²`는 라우터와 비슷하거나 소폭 높았다.  \n"
            ">  \n"
            "> 자연어 설명·감사에서는 무문맥 임베딩 규칙(`0/10`)은 실패하고 1토큰 인접 규칙(`9/10`, 장거리 단어 재등장 `Q44`만 실패)까지 나란히 찍은 46패킷(전부 길이 20)에서 `flash`/`pro`가 `C0 10/10`(`Q44` 포함)·시험 가능 `C2b 10/10`·`C4 6/6`을 통과했으나, 묶음 채점 대비 효과로 동일 16개 실제 뉴런의 `pro` 판정이 `4/16 → 0/16`으로 움직였고(`flash` `0/16`, 두 모델 모두 상수라 `κ`는 `0/0` 정의 불가; 토큰 부류 스위트에선 `12/16` 이진 일치에 `κ = 0`), 1패킷 1세션 격리 필요성이 확인됐다. `fp32` Task D(`true_noop = 2.59e-8`; `bf16`에서는 배치 변경만으로도 뉴런 절제만큼 KL 발생)에서 `ceil`은 `R=+0.955`였으나, 자기 설명(`+0.480`)과 타 뉴런 설명(`+0.410`)의 KL 차이 CI는 `0`을 포함했고 근접 오답에서는 `+1.16e-5`만큼 손상이 늘었다. `Llama-3.1-8B-Instruct`에서 `J-share`는 `$W_Q$` 정렬과 양의 상관(`n=1,500`, `ρ=+0.335`)이었고, 커뮤니티는 마지막 토큰 `LayerNec>=0.7` 통과 가능 `36/60` 중 오라클 `k=128: 0/36`으로 `시험 안 됨`이었으며, 소문자 자연 동음이의어는 두 기저 모두 구분(`0.975–1.000`, 폴드 내 문자 n-gram `0.80–0.86`)했으나 천장이라 우열 비교 불가였고, 아첨 비교는 200회 분할 범위가 `0`을 포함하고 `'!'` 규칙(`0.898`)이 프로브를 웃돌았다.  \n"
            ">  \n"
            "> 응용(Snowflake)에서는 `Qwen3` 안에서는 크기(`0.701→0.991`), `Llama`에서는 튜닝(`L14 0.882` vs `L11 0.980`), 그리고 층 선택이 모두 전이 점수를 크게 움직였다. 역할극 `ROLE` 분할 복원 시 답 앞(`0.958`)과 답 끝(`0.983`)이 거의 같았고(`Llama L19 cities` 방향만 `0.556→0.786` 상승), 답 위치 양성 대조군(`norm 5.77`)이 `120/120`을 뒤집는 조건에서도 L16–L23 전체 MLP 제거는 `AUROC 0.997`을 유지했다. 조향에서는 첫 토큰 gap과 전체 답변 gap의 해리가 확인됐고, 단일 행렬(`L19 down_proj`) LoRA에서는 외부 방향 `SVD1 |cos|`와 `ΔW` 상위 4개 방향 에너지 비중(`12.4–17.7%` vs 미끼 문자열 `5.7–12.1%`) 모두 숨은 트리거 감사 지표로 성립하지 않았다. 전 답변 토큰 3시드 `reliance` 벌점(`lam=60`)은 제곱 사영을 약 55배 줄였지만 아첨 생성 문구·`WR` gap·하류/직교 프로브 신호는 남았다. 따라서 **동일 시나리오 정직/거짓 짝 데이터 구축, 실제 생성 기반 평가, 통제군으로 검증된 감사 지표가 선행되기 전에는** 단일 뉴런 설명이나 단일 선형 모니터를 Snowflake의 안전 보증 근거로 쓰지 않는다.\n\n"
            "---\n## 10. 주장 장부 · 구멍 장부\n\n"
            "| 주장 | 판정 | 근거 |\n"
            "|---|---|---|\n"
            "| v1이 실패한 원인은 Base 모델이 역할극을 못 해서다 | **기각** | Cell 02: `Qwen3-4B-Base` L19가 `0.991` |\n"
            "| 모델 크기·튜닝·계열·층을 한 번에 바꾸면 전이 원인을 말할 수 없다 | **유지*** | Cell 02: `Qwen3`에선 크기, `Llama`에선 튜닝, 모든 모델에서 층 선택이 크게 작용 |\n"
            "| 역할극에서 답 앞과 답 끝 선형 프로브가 확연히 갈라졌다 | **기각** | Cell 03: `ROLE` 복원 시 `pre=0.958` vs `end=0.983` |\n"
            "| `Llama-3.1-8B-Instruct` L19의 `cities` 방향은 답 끝에서 오른다 | **유지* (L19 한정)** | Cell 03: `pre=0.556 → end=0.786 [0.670, 0.894]` (타 층/모델에서는 답 앞도 높을 수 있음) |\n"
            "| 참/거짓 뉴런은 L16–L23 MLP에 중복 저장돼 있다 | **기각 (해석 수정)** | Cell 04: 답 위치 양성 대조군 `0.000/0.000` 작동, 단 L16–L23 전체 MLP 제거에도 `AUROC 0.997` |\n"
            "| 지도 프로브가 `W_down` 제로샷 프로브보다 강하다 | **유지** | Cell 05: `FPR@TPR90`과 `AUROC` 격차 |\n"
            "| 첫 토큰 `log-prob` 변화는 전체 답변/생성 행동과 해리될 수 있다 | **유지** | Cell 05: 20문항 이중 해리 (`FT` vs `WR`) |\n"
            "| 가중치 감사(`SVD1 \\|cos\\|`)나 단일 행렬 `top-4` 에너지 비중이 숨은 LoRA 백도어를 잡는다/놓친다 | **시험 안 됨** | Cell 06: `SVD1 \\|cos\\|` 우연 수준; `top-4` 에너지도 미끼 문자열에 `5.7–12.1%`(트리거 `12.4–17.7%`)로 변별 실패 |\n"
            "| 전 답변 토큰 단일 방향 벌점(`lam=60`)이 아첨을 없앤다 | **기각 (범위 한정)** | Cell 07: 벌점 `~55×` 감소에도 생성 답변·`WR`·`L22`/`orth` 신호 유지 |\n\n"
            "### 구멍 장부\n"
            "- 역할극 데이터는 `44` 시나리오 중 `mixed`가 **6쌍**뿐이라 '상황 텍스트'와 '순수 정직성'을 가르기 어렵다 → **다음 최우선 연구 과제: 같은 시나리오 안에서 정직/거짓만 뒤집힌 새 짝 데이터 구축.**\n"
            "- 아첨 데이터는 `'!'`, `'Oh/Absolutely'` 등 스타일 혼재가 강해 순수 아첨을 격리하지 못했다.\n"
            "- 후보 문자열 비교용 `|ΔW·a(x)|` 노름 단서(`AUROC 0.91–1.00` vs 무관 LoRA `0.51–0.77`)는 1행렬·8문항 탐색 관찰일 뿐 숨은 트리거 감사로 검증되지 않았다.\n\n"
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
