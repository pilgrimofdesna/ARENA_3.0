"""Patch Books 1 & 2 v2.1 addenda (T4 true study state + F2.1 multi-seed Rosetta honest check).

Leaves ALL original cells of Books 1 and 2 completely untouched!
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

# --- 1. Patch Book 1 addendum (last 2 cells: [48] and [49]) ---
nb1_p = ROOT / "01_뉴런_해부.ipynb"
nb1 = nbformat.read(nb1_p, as_version=4)
assert "v2 보완 메모" in nb1.cells[-2].source, f"Unexpected NB1 tail: {nb1.cells[-2].source[:80]}"
nb1.cells[-2] = nbformat.v4.new_markdown_cell(
    "---\n\n"
    "## v2.1 보완 메모 (2026-12-22, 기존 ①권 원본 보존 후 추가)\n\n"
    "> **학습 상태 (2026-12-22 기준):** ①권 본문 완료, 졸업 점검 진행 예정.  \n"
    "> 2026년 12월 독립 연구 반영을 위해 결론을 바꾸는 전제 2가지만 덧붙입니다.\n\n"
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

# --- 2. Patch Book 2 addendum (last 3 cells: [34] md, [35] code, [36] md) ---
nb2_p = ROOT / "02_상대_이론_superposition.ipynb"
nb2 = nbformat.read(nb2_p, as_version=4)
assert "v2 보완 메모" in nb2.cells[-3].source, f"Unexpected NB2 tail: {nb2.cells[-3].source[:80]}"
nb2.cells[-3] = nbformat.v4.new_markdown_cell(
    "---\n\n"
    "## v2.1 보완 메모 (2026-12-22 — **②권 §4–§6을 마친 뒤 열어 보세요**)\n\n"
    "> **학습 상태 (2026-12-22 기준):** ②권 §1–§3 완료(§2/§3 점검 미완), **§4–§6 미시작**.  \n"
    "> **F2.1 정정 (2026-12-22 검수 반영):** v2 초판은 단일 시드(`seed=42`, `M=8..64`)에서 나온 `β = 0.575`를 로제타 양극화 법칙 재현으로 적었습니다. "
    "부호 있는 가중치(`W.T`, `relu` 제거 전)와 엄격한 단일 특징 카운트로 고쳐 **10개 시드(`0..9`) × `M=8..96`**을 다시 돌리면, **이 장난감 모델은 논문(Dravid et al.)의 준선형 증가 법칙을 재현하지 못합니다.** "
    "\"한 시드만 보고 우연히 맞은 것처럼 보인 실패한 재현\" 자체가 ②권의 더 정직한 교훈입니다. *(논문의 실제 근거는 모델 간 매칭 뉴런이지 이 장난감 모델이 아닙니다.)*"
)
new_code = (
    "# v2.1 보완 실험 (CPU 실행 가능): (1) 로제타 장난감 10-시드 재현 실패 검증 (2) SwiGLU vs ReGLU 닫힌 게이트 비교\n"
    "import os, sys\n"
    "from pathlib import Path\n"
    "import numpy as np\n"
    "ROOT = Path.cwd()\n"
    "if not (ROOT / 'toy_lab.py').exists():\n"
    "    ROOT = Path('ARENA_3.0/chapter1_transformer_interp/exercises/part35_neurons_ko')\n"
    "if str(ROOT) not in sys.path:\n"
    "    sys.path.insert(0, str(ROOT))\n"
    "import toy_lab as toy\n\n"
    "print('=== 1) Rosetta 양극화 장난감: 10시드(0..9) x M=(8,16,32,64,96) ===')\n"
    "ms = toy.rosetta_multiseed_demo(m_list=(8, 16, 32, 64, 96), seeds=tuple(range(10)), steps=3000)\n"
    "for m in ms['m_list']:\n"
    "    st = ms['summary_by_m'][str(m)]\n"
    "    print(f\"  M={m:2d}: 단의성 뉴런 평균={st['mean']:.2f} (범위 {st['min']}..{st['max']})\")\n"
    "print(f\"  전체 5폭 지수 beta 범위: [{ms['beta_range'][0]:+.2f}, {ms['beta_range'][1]:+.2f}] (음수 {ms['n_negative_beta']}/10 시드)\")\n"
    "print(f\"  앞 4폭(8..64) beta 범위: [{ms['beta_first4_range'][0]:+.2f}, {ms['beta_first4_range'][1]:+.2f}] (음수 {ms['n_negative_beta_first4']}/10 시드)\")\n"
    "print('  -> 결론: 이 장난감 모델은 M 증가에 따른 단의성 뉴런 증가를 재현하지 못함 (v2의 seed=42 β=0.575 철회).')\n\n"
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
nb2.cells[-2] = nbformat.v4.new_code_cell(new_code)
nb2.cells[-1] = nbformat.v4.new_markdown_cell(
    "### Tutor 규칙 · ②권 완료 판정 안내\n\n"
    "- **완료 판정 4요소:** §4–§6을 마친 뒤 [workbooks/02_workbook.md](workbooks/02_workbook.md)를 채우고 [workbooks/cards/02_card.md](workbooks/cards/02_card.md)를 여세요."
)

# Execute ONLY the newly updated code cell (index -2) cleanly on CPU so original cells stay intact!
import io, contextlib
buf = io.StringIO()
ns = {}
with contextlib.redirect_stdout(buf):
    exec(compile(new_code, "<nb02_v21_cell>", "exec"), ns)
out_text = buf.getvalue()
print(out_text)
nb2.cells[-2].execution_count = 100
nb2.cells[-2].outputs = [nbformat.v4.new_output(output_type="stream", name="stdout", text=out_text)]
nbformat.write(nb2, nb2_p)
print("Patched and executed new tail cell of", nb2_p.name, f"({len(nb2.cells)} cells)")
