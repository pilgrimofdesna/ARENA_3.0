"""Build and execute Book ④ v2: 04_설명이_질_수_있나.ipynb"""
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
            "# 뉴런을 읽기 ④ (v2) — 설명이 질 수 있나\n\n"
            "**핵심 질문:** \"이 뉴런은 X를 감지한다\"는 자연어 설명을 **실제로 질 위험이 있는 시험**에 걸었을 때, "
            "단문맥 vs 장문맥, 함정 통제(`C0`/`C2b`/`C4`), 다른 모델 계열 판정관(Claude vs Gemini), 하류 KL 복구율($R$)까지 통과하는가?\n\n"
            "> **스포일러 방지:** 실행 출력을 보기 전에 [workbooks/04_workbook.md](workbooks/04_workbook.md)의 예측 칸을 먼저 채우세요.  \n"
            "> **장기 목표 연결 (Snowflake):** \"정직/아첨/호의 뉴런이다\"라는 라벨을 운영·안전 판단에 쓰려면, "
            "유창한 사후 설명(vibe check)이 아니라 **사전 약정(hash lock)·통제군·근접 오답 벌점**을 통과한 설명만 믿어야 합니다.  \n"
            "> **v1 → v2 감사 메모 `(User 의심, 2026-12-21)`:** 기존 Claude v1 ④는 `Qwen3-0.6B-Base` 128토큰 단문맥, 단발 설명, `C0/C2b/C4` 통제군 부재, Claude 단일 계열 판정관만 사용했습니다. "
            "원본은 [archive_v1/04_설명이_질_수_있나_v1.ipynb](archive_v1/04_설명이_질_수_있나_v1.ipynb)와 `results/04_descriptions.json`에 보존했습니다.  \n"
            "> **교차 계열 블라인드 설계 `(User 아이디어, 2026-12-21)`:** 외부 API 키 없이 사전 맥락을 모르는 **격리된 읽기 전용 백지 Gemini 하위 에이전트(`flash_lite` / `flash` / `pro`)**에게 블라인드 JSON 패킷 하나만 넘겨 "
            "설명 작성·사전 약정 5+5 문장·`C0`/`C2b`/`C4` 감사·0–9 시뮬레이션을 실행하고 기존 Claude v1 캐시(`llm_cache/04_counts.json`)와 직접 교차 대조했습니다."
        ),
        md(
            "## 학습 목표, 필수 경로, 완료 판정 (Tutor 규칙)\n\n"
            "- **필수 경로:** Cell 01(로드·해시 잠금) → Cell 02(v1 기준선 복원: `cities` p99.9·무작위 방향) → Cell 03(단문맥 vs 장문맥 사전약정 5+5 & 침묵 사례) → Cell 04(`C0/C2b/C4` 블라인드 감사 & 버그 #1 `flash_lite` 억지 통합) → Cell 05(Claude vs Gemini 교차 계열 $\\kappa$) → Cell 06(버그 #2 v1 `$|a|$` 극 혼합) → Cell 07(Task D 0–9 등위 시뮬레이션 & 하류 `float32` KL 복구율 $R$) → Cell 08(개념 `???` 빈칸 2개) → 정의 조정표·주장/구멍 장부.\n"
            "- **완료 판정 4요소:** 주장의 범위 · 근거 · 한계 · 반증조건을 자기 말로 설명하면 완료([workbooks/04_workbook.md](workbooks/04_workbook.md)).\n"
            "- **기억 대상 규칙:** 구체 소수점 수치(`AUROC`, `R`, `kappa`)는 외우지 않습니다. **결론이 바뀌는 전제·측정 축·통제 조건**과 **수치 간 관계**(예: `C2b` 오탐과 Rogan–Gladen 보정 방향, 정밀도 vs 재현율 비대칭)만 기억합니다.\n"
            "- **선형대수 다리:** [APPENDIX_LADR_Ch6.md](APPENDIX_LADR_Ch6.md) §1 (고차원 내적·무작위 방향 사영과 코사인).\n\n"
            "> **2D 직관 (왜 무작위 방향 설명도 높은 점수를 받나?):** 평면 위 두 직선 사이를 45°로 비스듬히 지나는 직선(무작위 방향)에 점을 사영해도, 한쪽 직선이 크게 뻗은 극단값은 비스듬한 직선에서도 꽤 큰 좌표를 가집니다. 즉, \"강한 활성 vs 먼 글\" `AUROC`만 높다고 그 방향이 특별히 깨끗한 기저 축이라는 뜻은 아닙니다."
        ),
        md(
            "#### Cell 01 · 환경, 실측 결과, 사전 약정 해시 잠금 검증\n"
            "- **이번 셀의 질문:** `Qwen3-4B` L18 설명·문장 사전 약정(`v2_commitments_pre.json`)이 **어떠한 활성 측정보다 먼저 잠긴 상태(SHA-256 일치)**로 채점되었는지 확인한다."
        ),
        code(
            "import hashlib, json\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n\n"
            "ROOT = Path.cwd()\n"
            "if not (ROOT / 'neuron_lab.py').exists():\n"
            "    ROOT = Path('ARENA_3.0/chapter1_transformer_interp/exercises/part35_neurons_ko')\n\n"
            "R4 = json.loads((ROOT / 'results/04_descriptions_v2.json').read_text())\n"
            "R4_v1 = json.loads((ROOT / 'results/04_descriptions.json').read_text())\n"
            "comm_path = ROOT / 'llm_cache/commitments/v2_commitments_pre.json'\n"
            "sha_locked = (ROOT / 'llm_cache/commitments/v2_commitments_pre.sha256').read_text().strip().split()[0]\n"
            "sha_actual = hashlib.sha256(comm_path.read_text().encode('utf-8')).hexdigest()\n"
            "assert sha_actual == sha_locked == R4['_meta']['commitment_sha256'], 'Hash lock mismatch!'\n\n"
            "print('=== _meta (v2, Qwen3-4B L18) ===')\n"
            "for k, v in R4['_meta'].items():\n"
            "    print(f'  {k}: {v}')\n"
            "print(f'\\n사전 약정 SHA-256 일치 확인: {sha_actual[:16]}... (measured={json.loads(comm_path.read_text())[\"measured\"]})')\n"
            "print('사전 등록 뉴런 16개 (활성 확인 전 고정):', R4['pre_neurons'])"
        ),
        md(
            "---\n## 1. v1 기준선에서 반드시 건져야 할 두 가지 경고\n\n"
            "v2로 확장하더라도 v1(`Qwen3-0.6B-Base`, `results/04_descriptions.json`)이 실증한 두 사실은 그대로 유효한 기준선이다.\n"
            "- `[측정]` ①의 \"참/거짓 뉴런\" 8개는 `cities` 데이터에서 **위키 `p97`을 넘긴 비율도 극히 낮고, `p99.9`는 0%**였다 — 강한 활성으로 참/거짓을 가르는 게 아니었다.\n"
            "- `[측정]` **무작위 방향**에 설명을 붙여도 `강/먼 AUROC`가 꽤 높게 나온다. 따라서 \"자기 설명 > 다른 뉴런 설명\"만으로 뉴런 기저가 유일하게 해석 가능하다고 결론내릴 수 없다.\n\n"
            "#### Cell 02 · v1 보존 기준선 확인 (`truth_scale` + `random_dir` vs `token 표`)"
        ),
        code(
            "ts = R4_v1['truth_scale']\n"
            "print(f\"[v1 Qwen3-0.6B-Base L17] cities 활성 중 위키 p97 초과: {ts['share_above_p97']*100:.2f}%, p99.9 초과: {ts['share_above_p999']*100:.2f}%\")\n"
            "print('\\n[v1 판정자 A/기준선 강/먼 & 강/아슬아슬 AUROC]')\n"
            "for name, sc in R4_v1['scores'].items():\n"
            "    print(f\"  {name:24s} | 강/먼 {sc['강/먼']:.3f} | 중/먼 {sc['중/먼']:.3f} | 강/아슬아슬 {sc['강/아슬아슬']:.3f} | 중/아슬아슬 {sc['중/아슬아슬']:.3f}\")"
        ),
        md(
            "**읽는 법.** `token 표 (설명 없음)`이나 `무작위 방향`의 기준선을 안 재면 \"설명이 잘 맞았다\"는 점수가 실제로는 **단순 어휘 빈도나 극단값 효과**를 재고 있는지 구분할 수 없다."
        ),
        md(
            "---\n## 2. 단문맥(48토큰) vs 장문맥(240토큰) 사전 약정 5+5 경계 테스트\n\n"
            "v1은 128토큰 단문맥만 보고 설명을 썼다. v2에서는 **동일한 사전 등록 16개 뉴런**을 블라인드 ID(`S01..S16` vs `L01..L16`)로 섞어, 백지 Gemini `pro` 두 개가 각각 **48토큰 단문맥**과 **240토큰 장문맥**만 보고 설명을 쓰고 양성 5문장 + 근접 오답(near-miss) 5문장을 **측정 전에 해시 잠금**했다.\n"
            "- `[정의]` 강발화 기준: 보정 분할(fit split) 코퍼스 최댓값(`top`)의 **30% 이상** (`signed_act >= 0.30 * top`).\n"
            "- `[측정]` 평균 승패(W/T/L)만 보지 말고 **침묵 사례(Quiet Cases, Aadit Agrawal 비판)** — \"개념상 양성이라고 확신한 문장인데 뉴런이 안 켜진 비율\" — 를 반드시 같이 본다.\n\n"
            "#### Cell 03 · `short_48` vs `long_240` 승패, 침묵 사례 누락률, 실제 실패 예문"
        ),
        code(
            "cs = R4['commitments']['short_48']\n"
            "cl = R4['commitments']['long_240']\n\n"
            "for label, c in [('단문맥 (48 tok)', cs), ('장문맥 (240 tok)', cl)]:\n"
            "    print(f\"{label:16s} | 양성 강발화 {c['pos_strong_rate']*100:5.1f}% ({c['pos_strong_count']}/{c['pos_total']}) \"\n"
            "          f\"| 근접오답 오발화 {c['nm_strong_rate']*100:4.1f}% ({c['nm_strong_count']}/{c['nm_total']}) \"\n"
            "          f\"| W/T/L = {c['wins']}/{c['ties']}/{c['losses']} | 침묵 누락률 {c['quiet_case_miss_rate']*100:5.1f}%\")\n\n"
            "# Match same neuron IDs between short_48 and long_240\n"
            "s_by_n = {u['neuron']: u for u in cs['per_unit']}\n"
            "l_by_n = {u['neuron']: u for u in cl['per_unit']}\n"
            "neus = sorted(s_by_n.keys())\n"
            "s_gap = np.array([s_by_n[n]['pos_strong_rate'] - s_by_n[n]['nm_strong_rate'] for n in neus])\n"
            "l_gap = np.array([l_by_n[n]['pos_strong_rate'] - l_by_n[n]['nm_strong_rate'] for n in neus])\n"
            "print(f\"\\n뉴런별 (양성-근접오답) 격차 평균: short {s_gap.mean()*100:.1f}%p -> long {l_gap.mean()*100:.1f}%p | long 우세 {int((l_gap > s_gap).sum())}/16, 동률 {int((l_gap == s_gap).sum())}/16, short 우세 {int((l_gap < s_gap).sum())}/16\")\n\n"
            "print('\\n[침묵 사례 예시 (양성인데 강발화 안 함) — long_240]')\n"
            "for ex in cl['quiet_examples'][:3]:\n"
            "    print(f\"  N{ex['neuron']} ratio={ex['ratio']:+.3f} | {ex['text']}\")\n"
            "print('\\n[근접 오답 오발화 예시 — short_48 vs long_240]')\n"
            "for ex in cs['false_positive_nm_examples'][:2]:\n"
            "    print(f\"  [short] N{ex['neuron']} ratio={ex['ratio']:+.3f} | {ex['text']}\")\n"
            "for ex in cl['false_positive_nm_examples'][:2]:\n"
            "    print(f\"  [long ] N{ex['neuron']} ratio={ex['ratio']:+.3f} | {ex['text']}\")\n\n"
            "fig, ax = plt.subplots(figsize=(10, 3.8))\n"
            "x = np.arange(len(neus))\n"
            "w = 0.38\n"
            "ax.bar(x - w/2, s_gap*100, w, label='short (48 tok): pos - nm (%p)')\n"
            "ax.bar(x + w/2, l_gap*100, w, label='long (240 tok): pos - nm (%p)')\n"
            "ax.set_xticks(x); ax.set_xticklabels([f'N{n}' for n in neus], rotation=45, fontsize=8)\n"
            "ax.set_ylabel('Strong-firing gap (%p)'); ax.set_title('Pre-committed 5+5 boundary test: short vs long context (16/0/0 wins both!)')\n"
            "ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3)\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "**읽는 법 (정밀도–재현율 비대칭).** `W/T/L = 16/0/0`이라는 숫자만 보면 대승처럼 보인다! 하지만 내용을 열어 보면:\n"
            "- 장문맥(`240 tok`)이 단문맥(`48 tok`)보다 **양성 강발화는 올리고(`50.0% → 56.2%`), 근접 오답 오발화는 절반으로 줄였다(`7.5% → 3.8%`)** — 즉, 문맥이 길어지면 \"이 조건 없이 단독으로 나오면 안 켜진다\"는 경계를 더 잘 잡는다.\n"
            "- 그런데도 **양성 예문의 `43.8%`(장문맥) / `50.0%`(단문맥)는 여전히 조용했다(침묵 사례 누락).** 상위 발화 예문만 보고 설명을 쓰면 \"켜질 때 맞을 확률(정밀도)\"은 높지만 \"맞아야 할 때 놓칠 확률(재현율 누락)\"을 놓치기 쉽다."
        ),
        md(
            "---\n## 3. 블라인드 단일 직무 감사 (`inneratom` Part 2: `C0` / `C2b` / `C4`) & **조용한 버그 #1**\n\n"
            "활성화 수치를 전혀 숨긴 **30개 블라인드 패킷**(`B01..B30`)을 구성했다:\n"
            "- `real` (12): `Qwen3-4B` L18 실제 뉴런\n"
            "- `real_retest` (4): 실제 뉴런 4개의 순서를 섞어 다시 넣은 재검사 쌍\n"
            "- `C0` (4): 단일 기능어 토큰(`' in'`, `' the'`, `' of'`, `' and'`)만 모은 **양성 통제(참 단일 직무)**\n"
            "- `C2b` (6): 서로 무관한 두 뉴런의 강한 예문을 **`15:5`로 섞어 만든 함정 통제(참 다중 직무)**\n"
            "- `C4` (4): **무작위 초기화 모델** 뉴런에서 뽑은 패킷(해석 불가 통제)\n\n"
            "`[대수]` **Rogan–Gladen 보정식:** 겉보기 단일 직무율 $P_{\\text{app}}$이 있을 때, `C0` 민감도($\\text{Se} = P(\\text{single} \\mid \\text{C0})$)와 `C2b` 특이도($\\text{Sp} = P(\\text{non-single} \\mid \\text{C2b})$)로 참 단일 직무율을 역산한다.\n"
            "$$p_{\\text{true}} = \\frac{P_{\\text{app}} + \\text{Sp} - 1}{\\text{Se} + \\text{Sp} - 1}$$\n"
            "**함정(`Se + Sp - 1 = 0`):** `C2b` 혼합 함정을 하나도 못 잡는 라벨러(`Sp = 0`)는 분모가 0이 되어 **어떤 비율을 보고해도 통계적으로 무효**다!\n\n"
            "#### Cell 04 · Gemini 3개 등급(`flash_lite` / `flash` / `pro`) 감사 결과 + **Silent Bug #1**"
        ),
        code(
            "tiers = R4['blind_audit']['gemini_tiers']\n"
            "print(f\"{'Tier':11s} | {'real 단일':>9s} {'real 관련2':>10s} {'real 다중':>9s} {'real 불가':>9s} | {'C0단일':>6s} {'C2b포착':>7s} {'C4비단일':>8s} | {'RG보정':>7s} {'재검사':>6s}\")\n"
            "print('-' * 102)\n"
            "for t in ('flash_lite', 'flash', 'pro'):\n"
            "    r = tiers[t]\n"
            "    rg_s = '분모=0!' if r['rogan_gladen_single_rate'] is None else f\"{r['rogan_gladen_single_rate']*100:5.1f}%\"\n"
            "    print(f\"{t:11s} | {r['real_single_raw']*100:8.1f}% {(r['real_mono_or_related']-r['real_single_raw'])*100:9.1f}% \"\n"
            "          f\"{r['real_unrelated_multi']*100:8.1f}% {r['real_uninterpretable']*100:8.1f}% | \"\n"
            "          f\"{r['C0_single_rate']*100:5.0f}% {r['C2b_caught_multi_rate']*100:6.0f}% {r['C4_non_single_rate']*100:7.0f}% | \"\n"
            "          f\"{rg_s:>7s} {r['retest_agreement']*100:5.0f}%\")\n\n"
            "print('\\n[Gemini 등급 간 binary single_job Cohen kappa]')\n"
            "for k, v in R4['blind_audit']['gemini_inter_tier_kappa'].items():\n"
            "    print(f'  {k:24s}: kappa = {v:.3f}')\n\n"
            "# Show which real neuron pro called single_job / related_dual\n"
            "akey = json.loads((ROOT / 'llm_cache/controls/_secret_audit_key.json').read_text())\n"
            "pro_pkts = {p['packet_id']: p for p in json.loads((ROOT / 'llm_cache/gemini_audit/C_audit_pro.json').read_text())['packets']}\n"
            "print('\\n[pro가 real 중 single_job 또는 related_dual로 판정한 패킷]')\n"
            "for bid, info in sorted(akey.items()):\n"
            "    if info['true_type'] in ('real', 'real_retest') and pro_pkts[bid]['label'] in ('single_job', 'related_dual'):\n"
            "        print(f\"  {bid} ({info['true_type']:11s}, N{info['meta']['neuron']}): {pro_pkts[bid]['label']} -> {pro_pkts[bid]['roles']}\")\n\n"
            "fig, ax = plt.subplots(figsize=(9, 3.8))\n"
            "cats = ['real_single_raw', 'C0_single_rate', 'C2b_caught_multi_rate', 'C4_non_single_rate']\n"
            "labels = ['real: single_job\\n(apparent)', 'C0: single_job\\n(should be 100%)', 'C2b 15:5 trap:\\ncaught non-single', 'C4 random-init:\\nflagged non-single']\n"
            "x = np.arange(len(cats)); w = 0.25\n"
            "for i, t in enumerate(('flash_lite', 'flash', 'pro')):\n"
            "    ax.bar(x + (i-1)*w, [tiers[t][c]*100 for c in cats], w, label=t)\n"
            "ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)\n"
            "ax.set_ylabel('Rate (%)'); ax.set_ylim(0, 112)\n"
            "ax.set_title('Silent Bug #1: flash_lite forced-unification (30/30 single_job) vs flash/pro')\n"
            "ax.legend(); ax.grid(axis='y', alpha=0.3)\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "> **조용한 버그 #1 (억지 통합 / yes-bias):** `flash_lite`는 **30/30 전부를 `single_job`으로 답했다!** "
            "겉보기만 보면 \"단일 직무율 100% + 재검사 일치율 100%\"처럼 환상적이다. 하지만 `C2b`(무관한 두 뉴런 `15:5` 혼합)를 **0%** 잡아내고 `C4`(무작위 초기화)마저 **100% 단일 직무**로 포장해 버렸다(`Rogan–Gladen 분모 = 0`). "
            "**통제군(`C2b`/`C4`) 없이 LLM 라벨러의 단일 직무율이나 재검사 일치율을 발표하면 이런 버그가 조용히 100%를 찍는다.**\n\n"
            "반대로 `flash`와 `pro`는 `C0` **4/4**, `C2b` **6/6**, `C4` **4/4**, 재검사 **4/4**를 완벽히 가른 결과, 실제 `Qwen3-4B` L18 무작위 사전등록 12개 뉴런의 엄격한 단일 직무율은 `0.0%`(`flash`) ~ `8.3%`(`pro`, `N8433` 시간 기점·지속 표현 `B14`/`B24` 1개, 관련 이중 `N3312` `B27` 1개)로 급락했다. "
            "*(주의: 이 12개 샘플은 소수이고 `20`개 상위 예문 기반 엄격 기준이므로, `inneratom`의 대형 표본 `49.4%`와 절대 수치를 직접 등치하지 말고 **통제군 통과 여부**와 **기준 엄격도 민감성**을 읽어라.)*"
        ),
        md(
            "---\n## 4. 교차 계열 블라인드 감사: Claude v1 (`A/B/C`) vs Gemini (`flash` / `pro`)\n\n"
            "`(User 의심, 2026-12-21)` \"기존 Claude v1 판정관 `A/B/C`가 Anthropic 모델이라서 사보타주/부풀림 편향이 있었던 건 아닐까?\"  \n"
            "이 의심을 말로 넘기지 않고, **Claude v1이 실제로 판정한 똑같은 12개 패킷(`V01..V12`)**을 백지 Gemini `flash` / `pro`에게 블라인드로 넘겨 `single` vs `multi` 일치를 직접 쟀다.\n\n"
            "#### Cell 05 · 동일 12패킷(`V01..V12`) 교차 계열 `single` 개수 및 pairwise Cohen's $\\kappa$"
        ),
        code(
            "ba = R4['blind_audit']\n"
            "print('[동일 12개 Claude v1 패킷(V01..V12)의 single_job 판정 개수]')\n"
            "for k, v in ba['v1_cross_family_single_counts'].items():\n"
            "    print(f\"  {k:14s}: {v['n_single']:2d} / {v['n_total']}\")\n\n"
            "judges = ['claude_A', 'claude_B', 'claude_C', 'gemini_flash', 'gemini_pro']\n"
            "K = np.eye(len(judges))\n"
            "for k, v in ba['v1_cross_family_kappa'].items():\n"
            "    a, b = k.split('_vs_')\n"
            "    i, j = judges.index(a), judges.index(b)\n"
            "    K[i, j] = K[j, i] = v['kappa']\n\n"
            "print('\\n[Pairwise Cohen kappa (우연 합의 보정)]')\n"
            "for k, v in ba['v1_cross_family_kappa'].items():\n"
            "    print(f\"  {k:28s}: 일치 {v['raw_agree']*100:5.1f}% | kappa = {v['kappa']:.3f}\")\n\n"
            "fig, ax = plt.subplots(figsize=(5.5, 4.4))\n"
            "im = ax.imshow(K, vmin=0.0, vmax=1.0, cmap='YlGnBu')\n"
            "ax.set_xticks(range(len(judges))); ax.set_xticklabels(judges, rotation=30, ha='right', fontsize=9)\n"
            "ax.set_yticks(range(len(judges))); ax.set_yticklabels(judges, fontsize=9)\n"
            "for i in range(len(judges)):\n"
            "    for j in range(len(judges)):\n"
            "        ax.text(j, i, f'{K[i, j]:.2f}', ha='center', va='center', color='black' if K[i, j] < 0.7 else 'white', fontsize=9)\n"
            "ax.set_title('Cross-family blind audit kappa (V01..V12)')\n"
            "fig.colorbar(im, ax=ax, shrink=0.8)\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "**공정한 판정:** 똑같은 12개 패킷에서 Claude 내부 `κ`는 `0.56–0.75`였고, **Gemini `flash`는 Claude `A`와 `κ = 1.00`(12/12 완전 일치!), Gemini `pro`는 Claude `A`와 `κ = 0.75`(11/12 일치)**였다.  \n"
            "따라서 **패킷 역할 수 판정 자체에는 Claude 특유의 과장·사보타주 편향이 발견되지 않았다.** v1의 진짜 취약점은 판정자 계열이 아니라 ① `C2b/C4` 통제군 부재, ② 128토큰 단문맥, ③ `0.6B-Base` 단일 층 한정에 있었다. (단, ⑤~⑥에서는 Base 모델 역할극 오용을 `Llama-3.1-8B-Instruct`로 바로잡는다.)"
        ),
        md(
            "---\n## 5. **조용한 버그 #2:** 절댓값 `$|a|$` 극 혼합 (`v1` 실측 보존)\n\n"
            "SwiGLU 뉴런은 양극($+$)과 음극($-$)에 **서로 다른 일**을 담을 수 있다. 만약 `$|a|$` 크기 순으로 상위 예문을 뽑아 역할을 세면, 한 뉴런 안에 두 극이 섞여 역할 수가 인위적으로 부풀 수 있다.\n\n"
            "#### Cell 06 · v1 `pole_mixing` (`n_mixed = 11` 뉴런에서 한 극만 vs `$|a|$` 혼합)"
        ),
        code(
            "pm = R4_v1['pole_mixing']\n"
            "print(f\"두 극이 섞인 뉴런 수: {pm['n_mixed']} / 24\")\n"
            "for j, r in pm['by_judge'].items():\n"
            "    print(f\"  Claude 판정자 {j}: 한 극 평균 {r['mixed_pole']:.2f} -> |a| 혼합 평균 {r['mixed_abs']:.2f} | 역할 수 증가 {r['mixed_up']*100:.0f}% (동일 극 대조 증가 {0.0:.0f}%)\")\n"
            "fig, ax = plt.subplots(figsize=(6, 3.2))\n"
            "js = list(pm['by_judge'].keys()); x = np.arange(len(js)); w = 0.35\n"
            "ax.bar(x - w/2, [pm['by_judge'][j]['mixed_pole'] for j in js], w, label='Single pole')\n"
            "ax.bar(x + w/2, [pm['by_judge'][j]['mixed_abs'] for j in js], w, label='|a| mixed poles')\n"
            "ax.set_xticks(x); ax.set_xticklabels([f'Judge {j}' for j in js])\n"
            "ax.set_ylabel('Mean # of roles (11 mixed neurons)'); ax.set_title('Silent Bug #2: Mixing +/- poles inflates role count (most strongly in Judge C)')\n"
            "ax.legend(); ax.grid(axis='y', alpha=0.3)\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "---\n## 6. Task D: 0–9 등위 보정 시뮬레이션 & 하류 `float32` KL 복구율 $R$ (Leo Gao 비판)\n\n"
            "\"언제 켜지는지\"를 0–9 점수로 예측한 설명을 실제 뉴런 자리에 끼워 넣으면 모델 출력(`float32` KL)이 얼마나 복구될까?\n"
            "- **누수 방지 분할:** 등위 회귀(Isotonic Regression) 보정은 **앞 6개 뉴런에서만 학습**하고, KL 복구율 $R = 1 - \\frac{\\text{KL}(\\text{복원})}{\\text{KL}(\\text{절제})}$과 근접 오답 벌점은 **보지 못한 뒤 6개 홀드아웃 뉴런(96문항)**에서만 측정했다.\n"
            "- **주의 (정직한 보정 메모):** `ceil` 기준선은 이산 중점 `(true_level+0.5)*top/10`을 쓴다. 강발화 띠(`강`)에서는 `ceil > own > oth` 순서가 깔끔하지만, 중간/낮은 띠가 섞이면 이산 중점의 과대 주입 때문에 등위 회귀(`own`, 0으로 수축)가 오히려 coarse `ceil`보다 KL이 낮아지는 현상이 나타난다 — 즉, **복구율 $R$의 \"천장\" 정의 자체도 연속 진짜 활성 vs 이산 구간 중점에 따라 달라진다!**\n\n"
            "#### Cell 07 · 구간별 `AUROC`, 홀드아웃 뉴런 KL 복구율 $R$, 근접 오답 손상(벌점)"
        ),
        code(
            "td = R4['taskD']\n"
            "sim = td['simulation_scores']\n"
            "klr = td['kl_recovery_heldout_neurons']\n\n"
            "print(f\"[Task D 0–9 시뮬레이션 (Gemini flash 블라인드, 188문항)]\")\n"
            "print(f\"  순위 상관 Spearman: 자기 설명 {sim['own_rank_corr']:.3f} vs 다른 뉴런 설명 {sim['oth_rank_corr']:.3f}\")\n"
            "print(f\"  {'구간 쌍':12s} | {'자기 설명':>10s} | {'다른 뉴런 설명':>12s}\")\n"
            "for band in ('강/먼', '중/먼', '강/아슬아슬', '중/아슬아슬'):\n"
            "    print(f\"  {band:12s} | {sim['own_auroc'][band]:10.3f} | {sim['oth_auroc'][band]:12.3f}\")\n\n"
            "print(f\"\\n[하류 float32 KL 복구율 R (홀드아웃 뉴런 6개, {klr['n_heldout_items']}문항)]\")\n"
            "for bname, label in [('strong_band', '강발화 띠 (강)'), ('high_band', '강+중 띠'), ('all_bands_weighted', '전체 가중 평균')]:\n"
            "    b = klr[bname]\n"
            "    print(f\"  {label:14s} | ceil(10구간중점) R={b['ceil']['R']:+.3f} | own(등위회귀) R={b['own']['R']:+.3f} | oth(교란) R={b['oth']['R']:+.3f}\")\n\n"
            "print('\\n[오발화 벌점: 근접 오답(near_miss) 및 먼 글(far)에서 평균 KL 손상 (낮을수록 좋음)]')\n"
            "for label, key in [('근접 오답 (near_miss)', 'near_miss_damage'), ('먼 글 (far)', 'far_damage')]:\n"
            "    d = klr[key]\n"
            "    print(f\"  {label:22s} | zero={d['zero']:.6f} | own={d['own']:.6f} ({(d['own']/d['zero']-1)*100:+.1f}%) | oth={d['oth']:.6f} ({(d['oth']/d['zero']-1)*100:+.1f}%)\")\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))\n"
            "bands = ['강/먼', '중/먼', '강/아슬아슬', '중/아슬아슬']\n"
            "x = np.arange(len(bands)); w = 0.35\n"
            "axes[0].bar(x - w/2, [sim['own_auroc'][b] for b in bands], w, label='Own desc (Gemini flash)')\n"
            "axes[0].bar(x + w/2, [sim['oth_auroc'][b] for b in bands], w, label='Shifted other desc')\n"
            "axes[0].axhline(0.5, color='gray', ls=':', lw=1)\n"
            "axes[0].set_xticks(x); axes[0].set_xticklabels(['Strong/Far', 'Mid/Far', 'Strong/NM', 'Mid/NM'])\n"
            "axes[0].set_ylim(0.35, 0.92); axes[0].set_ylabel('AUROC'); axes[0].set_title('Task D band AUROC (weakens off strong/far)')\n"
            "axes[0].legend(fontsize=8); axes[0].grid(axis='y', alpha=0.3)\n\n"
            "conds = ['zero', 'own', 'oth']\n"
            "axes[1].bar(conds, [klr['near_miss_damage'][c] for c in conds], color=['#666', '#2a7', '#d55'])\n"
            "axes[1].set_ylabel('Mean float32 KL (lower = less harm)')\n"
            "axes[1].set_title('Near-miss collateral damage: own > zero!')\n"
            "axes[1].grid(axis='y', alpha=0.3)\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "**읽는 법 (강발화 편향과 오발화 벌점).**\n"
            "- `[측정]` 자기 설명은 다른 뉴런 설명(`0.49–0.55`)을 확실히 이긴다(`강/먼 0.785`, `강/아슬아슬 0.748`). 하지만 **`중` 띠로 내려가면 급락**한다(`중/먼 0.668`, `중/아슬아슬 0.625`).\n"
            "- `[측정]` 강발화 띠 KL 복구율 $R$은 절반 이하(`ceil 0.521`, `own 0.438`, `oth 0.290` — 참고로 교란 `oth`도 0보다 크다는 점은 등위 회귀의 양의 평균 수축 편향 효과를 뜻한다!).\n"
            "- `[측정]` **근접 오답(near_miss)에서는 설명으로 예측한 값을 끼워 넣는 것(`0.000703`)이 그냥 0으로 끄는 것(`0.000683`)보다 오히려 해롭다(`+2.9%` 손상 증가).** 정밀도·강발화 구간만 보고 \"복원 잘 된다\"고 말할 수 없다."
        ),
        md(
            "---\n## 7. 개념 `???` 빈칸 (직접 채워 보고 아래 정답과 비교)\n\n"
            "#### Cell 08 · Rogan–Gladen 보정식 & 근접 오답 KL 복구율 부호\n"
            "아래 두 줄의 `None`을 바꿔 실행해 보세요. (구현 암기가 아니라 **관계식** 확인용입니다.)"
        ),
        code(
            "# 빈칸 1: 어떤 라벨러의 겉보기 단일 직무율 p_app=0.80, C0 민감도 se=0.95, C2b 특이도 sp=0.40이라면?\n"
            "# (p_true = (p_app + sp - 1) / (se + sp - 1), [0, 1] 클립)\n"
            "p_app, se, sp = 0.80, 0.95, 0.40\n"
            "my_p_true = None  # ??? 채워 보기\n\n"
            "# 빈칸 2: 근접 오답에서 절제 KL=0.000683, 설명 복원 KL=0.000703이면 R = 1 - kl_cond/kl_abl 의 부호는?\n"
            "kl_abl, kl_cond = 0.000683, 0.000703\n"
            "my_R_sign = None  # ??? 'positive' 또는 'negative'\n\n"
            "# --- 실행 가능한 정답 확인 ---\n"
            "ref_p_true = float(np.clip((p_app + sp - 1.0) / (se + sp - 1.0), 0.0, 1.0))\n"
            "ref_R = 1.0 - kl_cond / kl_abl\n"
            "ref_sign = 'positive' if ref_R > 0 else 'negative'\n"
            "print(f'[정답] Rogan-Gladen 보정 참 단일 직무율 = {ref_p_true:.3f} (겉보기 0.80에서 급락!)')\n"
            "print(f'[정답] 근접 오답 R = {ref_R:+.4f} ({ref_sign}) -> 끄기보다 해로울 때 음수!')\n"
            "if my_p_true is not None:\n"
            "    print('  빈칸 1 체크:', abs(my_p_true - ref_p_true) < 1e-2)\n"
            "if my_R_sign is not None:\n"
            "    print('  빈칸 2 체크:', my_R_sign == ref_sign)"
        ),
        md(
            "---\n## 8. \"~90% vs 49.4% vs ≤1%\" 충돌 해소 — 조작적 정의 조정표\n\n"
            "서로 모순돼 보이는 최신 논문 숫자들은 **대부분 거짓말이 아니라 서로 다른 측정 축**을 재고 있다.\n\n"
            "| 출처 | 보고 수치 (외우지 말 것) | 실제로 잰 축 | 핵심 전제·함정 | 반박 가능한 질문 |\n"
            "|---|---|---|---|---|\n"
            "| Cammarata / Goodfire (2026-10) | ~90% 단일 기능 인상 | **입력 발화 문맥** (상위 예문 중심) | `C2b` 혼합 통제·침묵 사례 누락 시 과대 추정 가능 | 근접 오답·중간 구간·`C2b`에서도 유지되나? |\n"
            "| `inneratom` Part 2 (2026-12) | 49.4% (Rogan–Gladen 보정 후) | **입력 발화 문맥** (블라인드 판정 + `C0/C2b/C4` 보정) | 판정자 엄격도(`flash`/`pro` vs `flash_lite`)에 크게 민감 | 더 큰 모델·장문맥·다중 시드에서 비율이 변하나? |\n"
            "| Tigges et al. (2026) | ≥90% 지배적 인과 모드 | **인과 서브서킷 가중**(하류 작동 경로) | \"입력에서 여러 맥락에 켜짐\"과 \"출력 모드가 하나임\"은 양립 가능 | 모든 입력이 정말 같은 하류 회로를 타나? |\n"
            "| Anthropic J-lens (2026-11) | ≤1% Type 3 (출력 기저) | **출력 벡터($W_{\\text{down}}$)** 직접 읽기 | Type 1/2/3 구분은 ⑤에서 직접 측정! | `post_act`와 `W_down` 방향이 어긋나지 않나? |"
        ),
        md(
            "---\n## 9. 주장 장부 · 구멍 장부 · 완료 판정 & 기억 카드\n\n"
            "### 주장 장부 (Book ④ v2)\n"
            "| 주장 | 판정 | 근거 |\n"
            "|---|---|---|\n"
            "| 장문맥 설명이 단문맥보다 근접 오답 경계를 더 잘 가른다 | **유지** | Cell 03: `pos 50.0% → 56.2%`, `nm 7.5% → 3.8%` (둘 다 W/T/L `16/0/0`) |\n"
            "| `W/T/L 16/0/0`이면 설명이 개념의 전부를 잡았다 | **기각** | Cell 03: 침묵 사례 누락률이 `50.0%`(단문맥) / `43.8%`(장문맥) |\n"
            "| LLM 블라인드 단일 직무 판정 + 재검사 100%면 신뢰 가능하다 | **기각 (조용한 버그 #1)** | Cell 04: `flash_lite` 30/30 `single_job`, `C2b` 포착 0%, `C4` 단일 100% |\n"
            "| Claude v1의 패킷 판정이 모델 계열 편향으로 부풀려졌다 | **지지되지 않음** | Cell 05: 동일 `V01..V12`에서 `gemini_flash`↔`claude_A` `κ=1.00`, `gemini_pro` `κ=0.75` |\n"
            "| `$|a|$` 혼합은 극별 역할 수를 부풀린다 | **유지 (판정자 의존)** | Cell 06: v1 11개 혼합 뉴런에서 판정자 C `2.73 → 3.73` |\n"
            "| 설명으로 예측한 값을 끼우면 근접 오답까지 안전하게 복구한다 | **기각** | Cell 07: `near_miss` KL `own 0.000703 > zero 0.000683` (`R < 0`) |\n"
            "| ~90% vs 49.4% vs ≤1%가 같은 지표의 모순이다 | **기각** | §8 조작적 정의 조정표: 입력 문맥 / 인과 서브서킷 / 출력 벡터는 다른 축 |\n\n"
            "### 구멍 장부 (⑤·⑥으로 넘기는 질문)\n"
            "- 이번 권은 주로 **\"언제 켜지는가\"(입력 문맥)**만 쟀다. **\"켜지면 무엇을 하는가\"(출력 기저 J-lens, RelP Half-Rule, 커뮤니티, SAE 비교)**는 **⑤**에서 잰다.\n"
            "- 이번 권의 `real` 12개 뉴런은 소표본이라 **통제군 민감성·Rogan–Gladen 원리 시연**이지 대형 모수 추정이 아니다.\n"
            "- `Base` 모델(`Qwen3-0.6B/4B`)만으로는 정직/아첨 역할극 검증이 안 된다 → **⑥**에서 `Llama-3.1-8B-Instruct`로 재실행한다.\n\n"
            "### 완료 판정 4요소 체크리스트\n"
            "- [ ] **주장의 범위:** 입력 문맥 단일 직무율 / 인과 서브서킷 지배 모드 / 출력 벡터 Type 3 비율의 차이를 말할 수 있다.\n"
            "- [ ] **근거:** 기준선(`다른 뉴런`, `token 표`, `무작위 방향`) + 통제군(`C0`/`C2b`/`C4`) + Rogan–Gladen + 교차 계열 `κ`가 왜 필수인지 댈 수 있다.\n"
            "- [ ] **한계:** 침묵 사례 누락(정밀도–재현율 비대칭), 중간 구간 하락, 근접 오답 벌점, 소표본·이산 `ceil` 정의 한계를 설명할 수 있다.\n"
            "- [ ] **반증조건:** 어떤 측정 결과(`C2b` 오탐, 침묵 사례 대량 누락, `near_miss` KL 악화)가 나오면 설명 신뢰 주장이 깨지는지 적을 수 있다.\n\n"
            "### Tutor 기억 대상 vs 비기억 대상 카드\n"
            "| 기억 대상 (결론을 바꾸는 조건·관계) | 비기억 대상 (판정에서 묻지 않음) |\n"
            "|---|---|\n"
            "| **사전 고정 조건:** 활성 보기 전 해시 잠금 없으면 사후 끼워 맞추기 위험 | 정확한 `AUROC`, `R`, `kappa` 소수점 수치 |\n"
            "| **통제군·보정 관계:** `C2b` 혼합을 못 잡으면(`Sp≈0`) 어떤 높은 단일 직무율·재검사율도 무효 | 개별 뉴런 ID(`N8433` 등), 파일 경로 |\n"
            "| **측정 축 조건:** 입력 문맥 vs 인과 모드 vs 출력 벡터($W_{\\text{down}}$)는 다른 질문 | 각 논문의 표본 수(183, 359, 486 등) |\n"
            "| **구간·부호 조건:** 강발화 정밀도 ≠ 재현율(침묵 사례) · `$|a|$` 혼합은 두 극을 섞음 · 근접 오답 `R < 0`이면 끄기보다 해로움 | 영문 예문 자체 |\n"
            "| **교차 계열 조건:** 동일 계열 자가채점 편향을 피하려면 다른 계열 블라인드 대조 필요 | 모델 등급 세부 명칭 |"
        ),
    ]
    nb.cells = cells
    return nb


def main():
    nb = build()
    print(f"Writing {NB_PATH.name} ({len(nb.cells)} cells)...")
    nbformat.write(nb, NB_PATH)
    client = NotebookClient(nb, timeout=180, kernel_name="python3")
    client.execute(cwd=str(ROOT))
    nbformat.write(nb, NB_PATH)
    print(f"Executed and saved {NB_PATH} successfully.")


if __name__ == "__main__":
    main()
