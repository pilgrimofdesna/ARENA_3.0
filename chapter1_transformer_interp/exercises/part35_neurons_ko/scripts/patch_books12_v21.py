"""Patch Books 1 & 2 addenda (clean table pipes, spoiler-free post-code insight, zero v2/F-tag biography).

Leaves ALL original cells of Books 1 and 2 untouched except fixing the two unescaped pipes
(`$|a|$` -> `$\\lvert a\\rvert$`) in Book 1 Cell 46's Markdown table so columns render properly.
"""
from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

# --- 1. Patch Book 1: fix Cell 46 table pipe + clean Cell 48 addendum header ---
nb1_p = ROOT / "01_뉴런_해부.ipynb"
nb1 = nbformat.read(nb1_p, as_version=4)
assert "top-K의 기준" in nb1.cells[46].source, f"Unexpected NB1 cell 46: {nb1.cells[46].source[:80]}"
nb1.cells[46].source = (
    nb1.cells[46].source
    .replace("논문은 $|a|$(MoE에서는", "논문은 $\\lvert a\\rvert$(MoE에서는")
    .replace("쓰기 크기 $|a|\\,\\lVert d_i\\rVert$와", "쓰기 크기 $\\lvert a\\rvert\\,\\lVert d_i\\rVert$와")
)
assert "보완 메모" in nb1.cells[-2].source, f"Unexpected NB1 tail: {nb1.cells[-2].source[:80]}"
nb1.cells[-2] = nbformat.v4.new_markdown_cell(
    "---\n\n"
    "## 보완 메모 (후속 검증 연결)\n\n"
    "> **학습 상태 (2026-12-22 기준):** ①권 본문 완료, 졸업 점검 진행 예정.  \n"
    "> 뒤쪽 권(③·⑤권)에서 결론을 좌우하는 전제 2가지만 미리 짚어 둡니다.\n\n"
    "### 보완 1 · `Q3/Q4` 닫힌 게이트 누설\n"
    "SwiGLU에서 `g < 0`인 영역은 `SiLU(g) = g·σ(g)`가 정확히 `0`이 아니라 음수의 작은 값을 가집니다. "
    "특히 `Q3`(`g < 0, u < 0`)는 두 음수의 곱이라 **양의 누설**을 만듭니다. 이 현상의 제거·폴딩 실험은 ③권(`03_조금만_남겨도_되나.ipynb`)에서 다룹니다.\n\n"
    "### 보완 2 · 입력 발화 축 vs 출력 쓰기 축 분리\n"
    "`cities`에서 참/거짓을 잘 가르는 상관(`AUROC`)과 `W_down[:, i]`가 출력에 실제로 보태는 방향은 별개 질문입니다(⑤권에서 직접 측정)."
)
nb1.cells[-1] = nbformat.v4.new_markdown_cell(
    "### Tutor 규칙 · ①권 완료 판정 안내\n\n"
    "- **완료 판정 4요소:** [workbooks/01_workbook.md](workbooks/01_workbook.md)의 질문·체크리스트를 채운 뒤, [workbooks/cards/01_card.md](workbooks/cards/01_card.md)를 열어 확인하세요.\n"
    "- **기억 대상 카드는 스포일러 방지를 위해 워크북 바깥(`workbooks/cards/`)으로 분리했습니다.**"
)
nbformat.write(nb1, nb1_p)
print("Patched", nb1_p.name, f"({len(nb1.cells)} cells)")

# --- 2. Patch Book 2 addendum: neutral pre-code setup -> CPU code -> post-code methodological insight ---
nb2_p = ROOT / "02_상대_이론_superposition.ipynb"
nb2 = nbformat.read(nb2_p, as_version=4)
# Original NB2 has 34 original cells (0..33), followed by the addendum cells from index 34 onward.
assert "## 구멍 장부" in nb2.cells[33].source, f"Unexpected NB2 cell 33: {nb2.cells[33].source[:80]}"

pre_md = nbformat.v4.new_markdown_cell(
    "---\n\n"
    "## 보완 실험 (**②권 §4–§6을 마친 뒤 진행하세요**)\n\n"
    "> **예측 먼저:** 아래 코드 셀의 출력을 보기 전에 [workbooks/02_workbook.md](workbooks/02_workbook.md)의 예측 칸 3·4번을 먼저 채우세요.\n\n"
    "두 가지 장난감 대조 실험을 CPU에서 직접 확인합니다:\n"
    "1. **Zipf 빈도·중요도 ReLU 오토인코더 다중 시드 실험:** 은닉 폭 $M \\in \\{8, 16, 32, 64, 96\\}$을 키울 때, 부호 있는 가중치(`W.T`) 기준으로 정확히 하나의 활성 특징만 전담하는 단의성 뉴런 수가 10개 시드(`0..9`)에서 어떻게 움직이는가?\n"
    "2. **`SwiGLU` vs `ReGLU` 닫힌 게이트(`g < 0`) 실험:** $g < 0$ 구간(`Q3`, `Q4`)의 비영 활성 비율과 `g <= 0` 절제 시 손실 증가는 두 게이트 함수에서 어떻게 다른가?"
)

new_code = (
    "# 보완 실험 (CPU 실행 가능): (1) Zipf 장난감 10-시드 폭 스윕 (2) SwiGLU vs ReGLU 닫힌 게이트 비교\n"
    "import os, sys\n"
    "from pathlib import Path\n"
    "import numpy as np\n"
    "ROOT = Path.cwd()\n"
    "if not (ROOT / 'toy_lab.py').exists():\n"
    "    ROOT = Path('ARENA_3.0/chapter1_transformer_interp/exercises/part35_neurons_ko')\n"
    "if str(ROOT) not in sys.path:\n"
    "    sys.path.insert(0, str(ROOT))\n"
    "import toy_lab as toy\n\n"
    "print('=== 1) Zipf ReLU 장난감: 10시드(0..9) x M=(8,16,32,64,96) ===')\n"
    "ms = toy.rosetta_multiseed_demo(m_list=(8, 16, 32, 64, 96), seeds=tuple(range(10)), steps=3000)\n"
    "for m in ms['m_list']:\n"
    "    st = ms['summary_by_m'][str(m)]\n"
    "    print(f\"  M={m:2d}: 단의성 뉴런 평균={st['mean']:.2f} (범위 {st['min']}..{st['max']})\")\n"
    "print(f\"  전체 5폭 지수 beta 범위: [{ms['beta_range'][0]:+.2f}, {ms['beta_range'][1]:+.2f}] (음수 {ms['n_negative_beta']}/10 시드)\")\n"
    "print(f\"  앞 4폭(8..64) beta 범위: [{ms['beta_first4_range'][0]:+.2f}, {ms['beta_first4_range'][1]:+.2f}] (음수 {ms['n_negative_beta_first4']}/10 시드)\")\n\n"
    "print('\\n=== 2) SwiGLU vs ReGLU 닫힌 게이트(g<0) 누설 비교 (3시드 평균) ===')\n"
    "for act in ('swiglu', 'reglu'):\n"
    "    q3s, q4s, cuts = [], [], []\n"
    "    for sd in (0, 1, 2):\n"
    "        r = toy.train_gated_toy(act=act, seed=sd)\n"
    "        q3s.append(r['q_frac_nonzero']['Q3_leak'])\n"
    "        q4s.append(r['q_frac_nonzero']['Q4_leak'])\n"
    "        cuts.append(r['loss_rel_increase'] * 100)\n"
    "    print(f\"  {act:6s}: Q3={np.mean(q3s):.3f}, Q4={np.mean(q4s):.3f}, g<=0 절제 손실 증가={np.mean(cuts):+.1f}%\")\n"
)

code_cell = nbformat.v4.new_code_cell(new_code)

post_md = nbformat.v4.new_markdown_cell(
    "**해석 (실행 후 확인):**\n"
    "- `[측정 · 방법론]` **단일 시드 착시 주의:** 부호 있는 가중치(`W.T`)와 엄격한 단일 특징 전담 조건으로 10개 시드(`0..9`)를 돌리면, 은닉 폭 $M$을 키워도 단의성 뉴런 수는 늘어나지 않고 `8/10` 시드에서 지수 $\\beta < 0$이 나옵니다. 특정 단일 시드와 좁은 폭 구간만 골라 보면 양의 지수가 나온 것처럼 착각하기 쉬우며, 참고 문헌(Dravid et al.)의 실제 근거도 장난감 오토인코더가 아니라 **실제 모델 간 매칭(Rosetta) 뉴런 측정**입니다. 장난감 모델의 성공이나 재현 실패 어느 쪽도 실제 LLM의 상태를 대신 판정하지 못하므로 ③권부터 실제 모델을 직접 잽니다.\n"
    "- `[대수 · 측정]` **`SwiGLU` vs `ReGLU`:** `ReGLU`는 $g \\le 0$에서 정확히 `0`이라 절제 손실 변화가 `0.0%`지만, `SwiGLU`는 닫힌 게이트(`Q3/Q4`)가 표현의 일부로 쓰여 무작정 `g <= 0`을 자르면 손실이 크게 뜁니다(③권 Cell 06에서 실제 LLM으로 연결).\n\n"
    "### Tutor 규칙 · ②권 완료 판정 안내\n\n"
    "- **완료 판정 4요소:** §4–§6과 위 보완 실험을 마친 뒤 [workbooks/02_workbook.md](workbooks/02_workbook.md)를 채우고 [workbooks/cards/02_card.md](workbooks/cards/02_card.md)를 여세요."
)

buf = io.StringIO()
ns = {}
with contextlib.redirect_stdout(buf):
    exec(compile(new_code, "<nb02_addendum_cell>", "exec"), ns)
out_text = buf.getvalue()
print(out_text)
code_cell.execution_count = 100
code_cell.outputs = [nbformat.v4.new_output(output_type="stream", name="stdout", text=out_text)]

nb2.cells = nb2.cells[:34] + [pre_md, code_cell, post_md]
nbformat.write(nb2, nb2_p)
print("Patched and executed tail of", nb2_p.name, f"({len(nb2.cells)} cells)")
