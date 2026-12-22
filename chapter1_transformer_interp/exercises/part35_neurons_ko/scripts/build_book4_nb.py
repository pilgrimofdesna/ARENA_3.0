"""Book 4: 04_설명이_질_수_있나.ipynb.   python scripts/build_book4_nb.py [--text-only]

Numbers in the prose come from the result files, and the asserts tie each verbal statement to the data it describes.
"""
from __future__ import annotations

import json

import numpy as np
from nbkit import ROOT, Book

J = lambda name: json.loads((ROOT / f"results/{name}.json").read_text(encoding="utf-8"))
V1, V2, PRE = J("04_descriptions"), J("04_descriptions_v2"), J("04_stats_v21_pre_audit")
AUDIT_1, AUDIT_2, NOOP = J("04_audit_v21"), J("04_audit_v22_context"), J("04_taskD_fp32_v21")


def boot(x, n=20000, seed=0):
    """Mean and 95% bootstrap interval over units."""
    x = np.asarray(x, dtype=float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


ci = lambda t, d=2: f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"

# ---------------------------------------------------------------- numbers used in the prose
own, other, table_ = (V1["scores"][k] for k in ("판정자 B · 자기 설명", "판정자 B · 다른 뉴런 설명", "token 표 (설명 없음)"))
gain = boot(np.subtract(own["per_neuron_strong_far"], table_["per_neuron_strong_far"]))
assert abs(other["강/먼"] - 0.5) < 0.02 and gain[1] > 0
assert abs(own["중/아슬아슬"] - table_["중/아슬아슬"]) < 0.03                                   # below p99.9 the text adds nothing
band = V1["band_mean"]
sim4b = V2["taskD"]["simulation_scores"]

R = V1["random_directions"]["scores"]
unit = lambda k: np.array(R[k]["per_unit_strong_far"])
n_own, n_tab, d_own, d_tab = (unit(k) for k in ("뉴런 (무작위 16개) · 판정자 B", "뉴런 (무작위 16개) · token 표", "무작위 방향 12개 · 판정자 B", "무작위 방향 12개 · token 표"))
rng = np.random.default_rng(0)
pick = lambda x: x[rng.integers(0, len(x), (20000, len(x)))].mean(1)
two = lambda a, b: (a.mean() - b.mean(), *np.percentile(pick(a) - pick(b), [2.5, 97.5]))
unit_gap, over_table_gap = two(n_own, d_own), two(n_own - n_tab, d_own - d_tab)
assert unit_gap[1] < 0 < unit_gap[2] and over_table_gap[1] > 0

short, long_ = V2["commitments"]["short_48"], V2["commitments"]["long_240"]
longer = PRE["short_vs_long_tests"]
assert short["wins"] == long_["wins"] == 16 and longer["paired_pos_diff_ci"][0] < 0 < longer["paired_pos_diff_ci"][1]

pm = V1["pole_mixing"]
v1_kappa = PRE["v1_cross_family_kappa_ci"]

B = Book("04_설명이_질_수_있나.ipynb")

B.md("title", """
# 뉴런을 읽기 ④ — 설명이 질 수 있나

논문의 둘째, 셋째 주장은 이것이다.

> 뉴런의 극 하나가 하는 일은 몇 가지뿐이고, 가장 큰 일 하나가 69%를 차지한다. 글로 적은 설명만 읽고도 그 뉴런이 언제 켜질지 맞힐 수 있다(두 글 중 켜지는 쪽 고르기 0.914). 설명이 말한 값을 뉴런 자리에 넣으면 천장의 73%를 되살린다. (Tigges et al., Goodfire, 2026)

LLM에게 예문을 보여 주면 언제나 그럴듯한 설명이 나온다. 그럴듯한 것과 맞는 것은 다르다. 맞는지를 알려면 **설명이 틀렸을 때 낮은 점수가 나오는 시험**이 있어야 한다. 이 권은 그런 시험을 다섯 개 만들고, 시험마다 같은 것을 묻는다. 설명이 틀렸더라도 이 점수가 나왔을까?

끝나면 "설명 점수가 0.9다"라는 문장을 보고, **설명 없이도 그 점수를 얻는 길**이 있었는지 말할 수 있어야 한다.
""")

B.md("route", """
## 읽는 순서

| | 절 | 묻는 것 |
|---|---|---|
| 핵심 | 1 | 설명만 읽고 켜지는 곳을 맞힐 수 있는가 |
| 핵심 | 2 | 뉴런이 아닌 방향에도 그만큼 설명이 붙는가 |
| 핵심 | 3 | 설명대로 새 문장을 쓰면 정말 켜지는가 |
| 핵심 | 4 | 설명이 말하는 값으로 뉴런을 대신할 수 있는가 |
| 핵심 | 5 | "한 가지 일만 한다"는 판정을 믿을 수 있는가 |
| 확장 | 6 | 두 판정자가 같은 답을 했다는 것은 무슨 뜻인가 |
| 확장 | 7 | 예문을 고르는 한 줄이 "역할의 수"를 바꾸는가 |

- 절마다 [워크북 ④](workbooks/04_workbook.md)의 같은 번호를 먼저 푼다. 확인 질문을 통과하면 그 절의 설명은 건너뛰고 예측만 적은 뒤 결과를 연다.
- 결과와 "읽는 법"은 접혀 있다. 제목을 눌러야 열린다.
- **⑤로 넘어가는 기준**은 워크북 끝의 세 줄 점검이다. 확장 절은 필요할 때 돌아와도 된다.
- LLM이 한 일(설명 쓰기, 눈금 매기기, 판정)은 모두 `llm_cache/`에 저장해 두었다. API key는 필요 없다.
""")

B.md("setup-head", """
#### Cell 01 · 결과 파일과 표시 도구
""")
B.code("setup", """
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore", message="IProgress not found")
import numpy as np, matplotlib.pyplot as plt, torch
ROOT = Path.cwd() if Path("neuron_lab.py").exists() else Path("chapter1_transformer_interp/exercises/part35_neurons_ko").resolve()
sys.path.insert(0, str(ROOT))
import neuron_lab as nl
from nbview import folded, table, check

def result(name): return json.loads((ROOT / f"results/{name}.json").read_text(encoding="utf-8"))
def saved(name): return json.loads((ROOT / f"llm_cache/{name}.json").read_text(encoding="utf-8"))

def boot(x, n=20000, seed=0):
    '''단위(뉴런)를 다시 뽑아 구한 평균과 95% 구간.'''
    x = np.asarray(x, dtype=float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return f"{x.mean():+.2f} [{np.percentile(m, 2.5):+.2f}, {np.percentile(m, 97.5):+.2f}]"
""")
B.md("probe-head", """
#### Cell 02 · 문장 하나에서 뉴런의 눈금 읽기

§1과 §3에서 직접 문장을 넣어 볼 수 있게, 작은 모델(`Qwen3-0.6B-Base`)을 불러 `level(문장, 뉴런)`을 만든다. 표시(« ») 안의 마지막 token 자리에서 17층의 활성을 읽어 0–9 눈금으로 돌려준다. 눈금의 뜻은 §1에 있다. CPU로 20초쯤 걸린다.
""")
B.code("probe", """
model, tok = nl.load_model(dtype=torch.float32)
POLE = {1155: (-1, 12.7), 534: (+1, 10.3), 2463: (-1, 12.9), 555: (+1, 23.2)}      # 뉴런: (주 극의 부호, top). archive_v1/ ④ Cell 03에서 잰 값

def level(text, neuron):
    left, rest = text.split("«")
    ids = tok(left + rest.split("»")[0], return_tensors="pt").input_ids.to(model.device)      # 모델은 앞만 본다. 표시 뒤의 글은 버린다
    got = {}
    hook = nl.layers(model)[17].mlp.down_proj.register_forward_pre_hook(lambda module, args: got.update(a=float(args[0][0, -1, neuron])))
    with torch.inference_mode(): model.model(ids)
    hook.remove()
    sign, top = POLE[neuron]
    return int(np.clip(10 * sign * got["a"] / top, 0, 9))
""")

# ================================================================ 1
B.md("s1", """
---
## 1. 설명만 읽고 켜지는 곳을 맞히기

**왜 묻나.** 설명이 맞는지는 설명을 읽어서는 모른다. 그래서 설명을 **예측하는 도구**로 써 본다. 설명만 읽은 사람이 처음 보는 글에서 그 뉴런이 켜지는 곳을 맞힌다면, 설명에 그 뉴런에 대한 정보가 들어 있는 것이다.

**정의.**
- **극(pole)**: 뉴런의 활성은 양쪽으로 커진다(①). 이 권은 뉴런마다 더 세게 켜지는 한쪽만 본다. 그쪽이 양수가 되게 부호를 맞춘 활성을 $s$라 한다.
- **top과 눈금(level)**: 설명을 쓸 때 본 문서에서 6번째로 큰 $s$를 그 뉴런의 top이라 하고, 0에서 top까지를 열 칸으로 나눈 것이 눈금 0–9다. 0은 꺼짐, 9는 가장 센 예문 수준이다.
- **설명(description)**: 예문 18개와 그 눈금을 보고 LLM이 적은 "언제 켜지는가" 한두 문장.
- **판정자(judge)와 모사(simulation)**: 설명과 새 글만 받아, 표시된 token의 눈금을 추측해 적는 LLM이 판정자다. 활성은 보지 못한다. 이 일을 모사라 한다.
- **문항의 네 띠**: 문항은 설명을 보지 않고 활성만으로 골랐다.

| 띠 | $s$의 범위 | 이 띠가 묻는 것 |
|---|---|---|
| 강 | 상위 0.1% | 세게 켜진 곳을 알아보는가 |
| 중 | 상위 1%에서 0.1% 사이 | 그 아래에서도 알아보는가 |
| 아슬아슬 | 하위 90%. 단, 표시 token이 강한 예문에 나온 token과 같다 | 같은 token인데 조용한 곳을 걸러 내는가 |
| 먼 | 하위 90%. 표시 token도 다르다 | 쉬운 문제 |

- **AUROC**: 1.3.1에서 쓴 그대로다. 강 문항 하나와 먼 문항 하나를 뽑았을 때 강 쪽에 더 높은 눈금을 줄 확률이다. 0.5가 찍기다.
- **token 표(token table)**: 설명 없이 하는 예측이다. 설명을 쓸 때 본 문서에서 token마다 그 뉴런의 평균 $s$를 적어 두고, 문항의 표시 token을 표에서 찾는다. 문맥은 보지 않는다.

**무엇을 하나.** `Qwen3-0.6B-Base` 17층의 뉴런 24개, 문항 571개. 문항을 뽑은 문서는 설명을 쓸 때 본 문서와 겹치지 않는다. 판정자는 문항마다 눈금을 두 번 적는다. 한 번은 그 뉴런의 설명을 읽고, 한 번은 **다른 뉴런의 설명**을 읽고 적는다. 어느 쪽인지는 알려 주지 않는다.

한 뉴런으로 먼저 판정자가 되어 본다. 1155번의 설명이다.

> 마침표·세미콜론·대시 뒤 새 문장/절을 여는 접속어 "And", "and", "So", "But", "However", "as"에서 강함(특히 인용된 말 속 "So", "And"). 문장 중간의 평범한 "and"는 약함. 세미콜론 자체나 문장 첫 "He"는 1~2.

| | 글 (« »가 표시 token) | 내 눈금 |
|---|---|---|
| 가 | … made outstanding advances or contributed outstanding examples " . «Furthermore» | |
| 나 | … with minor revisions by Steiner , was in May 1981 by Faber «and» | |
| 다 | … a large warship faced a serious threat from a smaller one «—» | |
| 라 | … in addition to his previous ailments ) . They stayed in Kuizhou ( «in» | |

> 워크북 §1을 먼저 적는다.

#### Cell 03 · 자기 설명, 다른 뉴런의 설명, token 표

- **이번 셀의 질문:** 설명을 바꿔 끼우면 점수가 떨어지는가? 설명 없이도 얻는 점수는 얼마인가?
- **출력에서 볼 것:** 첫째 표에서 세 줄의 차이. 둘째 표에서 판정자가 틀리는 띠.
- **해석 범위:** 뉴런 24개, 띠마다 뉴런당 문항 6개 안팎. 판정자 A와 B, 설명을 쓴 LLM은 모두 Claude 계열이다.
""")
B.code("simulate", """
v1 = result("04_descriptions"); scores = v1["scores"]
pairs = {"강/먼": "강 대 먼", "강/아슬아슬": "강 대 아슬아슬", "중/먼": "중 대 먼", "중/아슬아슬": "중 대 아슬아슬"}
items = {(i["neuron"], i["band"], i["text"][-40:]): i for i in saved("04_items")}
mine = [("가", 'contributed outstanding examples " . Furthermore'), ("나", "by Steiner , was in May 1981 by Faber and"), ("다", "a serious threat from a smaller one —"), ("라", "They stayed in Kuizhou ( in")]
with folded("결과 1 · 설명으로 켜지는 곳 맞히기"):
    table(["무엇을 읽고 매겼나 (AUROC)", *pairs.values()], [[k, *(f"{v[p]:.2f} ± {v['sem'][p]:.2f}" for p in pairs)] for k, v in scores.items()], note="± 뒤는 뉴런 사이의 표준오차")
    table(["띠", "진짜 눈금의 평균", "판정자 B의 눈금: 자기 설명", "다른 뉴런의 설명", "자기 설명으로 1 이상을 적은 몫"],
          [[b, f"{r['true']:.1f}", f"{r['own']:.1f}", f"{r['other']:.1f}", f"{r['own_fired']:.0%}"] for b, r in v1["band_mean"].items()])
    rows = []
    for name, end in mine:
        i = next(i for i in saved("04_items") if i["neuron"] == 1155 and i["text"].replace("«", "").replace("»", "").endswith(end))
        rows.append([name, i["band"], level(i["text"], 1155), saved("04_ratings")["B"]["own"][i["id"]]])
    table(["1155번의 문항", "띠", "진짜 눈금", "판정자 B"], rows)
    fig, ax = plt.subplots(figsize=(3.8, 3.6))
    ax.scatter(scores["token 표 (설명 없음)"]["per_neuron_strong_far"], scores["판정자 B · 자기 설명"]["per_neuron_strong_far"])
    ax.plot([0, 1], [0, 1], color="gray", ls=":"); ax.set_xlabel("AUROC, token table (no text)"); ax.set_ylabel("AUROC, own description"); ax.set_title("one dot = one neuron", fontsize=9)
""")
B.read("simulate-read", f"""
- **설명은 그 뉴런에 대해 무언가를 안다.** 강 대 먼에서 자기 설명은 {own['강/먼']:.2f}, 다른 뉴런의 설명은 {other['강/먼']:.2f}이다. 글이 그럴듯하기만 해도 높은 눈금을 주는 판정자였다면 두 번째 숫자도 높았을 것이다.
- **{own['강/먼']:.2f}를 0.5와 견주면 안 된다.** 문맥을 전혀 안 보는 token 표의 점수가 {table_['강/먼']:.2f}이다. 설명이 더 벌어 준 몫은 {ci(gain)}이다. 그림에서 점선 아래에 있는 뉴런은 설명이 표보다 못한 뉴런이다.
- **설명이 지는 곳이 두 군데 있다.** 세게 켜진 문항의 {1 - band['강']['own_fired']:.0%}에 판정자가 0을 적었다. 설명이 모르는 경우가 있다는 뜻이다. 같은 token인데 조용한 문항의 {band['아슬아슬']['own_fired']:.0%}에는 1 이상을 적었다. 먼 문항에서는 {band['먼']['own_fired']:.0%}였으니, 같은 token이라는 데 끌려간 셈이다.
- **조금 약한 활성으로 내려가면 설명이 더 벌어 주는 것이 없다.** 중 대 아슬아슬에서 설명은 {own['중/아슬아슬']:.2f}, token 표는 {table_['중/아슬아슬']:.2f}이다. 논문의 모사 시험은 상위 0.1% 위에서만 했으므로, 이 사실은 논문의 점수에 나타나지 않는다.
- 다른 모델과 다른 계열의 판정자로 되풀이해도 같은 모양이다(`Qwen3-4B` 18층 뉴런 12개, Gemini 판정자, 강 대 먼에서 {sim4b['own_auroc']['강/먼']:.2f} 대 {sim4b['oth_auroc']['강/먼']:.2f}).
""")

# ================================================================ 2
B.md("s2", """
---
## 2. 뉴런이 아닌 방향에도 설명이 붙나

**왜 묻나.** ①에서 참/거짓을 가르는 뉴런을 찾은 뒤, 무작위 방향도 그만큼 가르는지를 물었다. 같은 의심을 설명에도 던진다. 논문은 뉴런이 **해석하기 좋은 단위**라고 말한다. 설명 점수가 높다는 것으로 이 말을 받치려면, 뉴런이 아닌 단위에 똑같은 절차를 썼을 때는 점수가 낮아야 한다.

**정의.** **무작위 방향**(random direction)은 17층 활성 공간(3,072차원)의 무작위 단위벡터 $v$다. 이 방향의 활성은 $v^{\\top}a$, 곧 뉴런 3,072개를 조금씩 섞은 값이다. 뉴런 $i$는 $v=e_i$인 경우다.

**무엇을 하나.** 방향 12개에 §1의 절차를 그대로 쓴다. 가장 센 예문을 뽑고, 같은 LLM이 설명을 쓰고, 같은 판정자가 다른 문서의 문항에 눈금을 적는다. 설명을 쓴 쪽도 채점한 쪽도 이것이 뉴런이 아니라는 것을 모른다. 견주는 상대는 17층에서 무작위로 뽑은 뉴런 16개다(①에서 우리가 고른 8개는 뺀다).

> 워크북 §2를 먼저 적는다.

#### Cell 04 · 무작위 방향 12개의 설명과 점수

- **이번 셀의 질문:** 무작위 방향의 설명은 찍기보다 나은가? 뉴런의 설명보다 못한가?
- **출력에서 볼 것:** 두 줄의 "설명"과 "token 표". 그다음 방향에 붙은 설명 두 개.
- **해석 범위:** 방향 12개, 뉴런 16개. 구간은 단위(뉴런, 방향)를 다시 뽑아 구했다.
""")
B.code("directions", """
rd, texts = v1["random_directions"], saved("04_dir_descriptions")
unit = lambda who, what: np.array(next(v for k, v in rd["scores"].items() if k.startswith(who) and k.endswith(what))["per_unit_strong_far"])
with folded("결과 2 · 무작위 방향에도 설명을 붙이면"):
    rows, over = [], {}
    for name, who in (("뉴런 16개", "뉴런 (무작위"), ("무작위 방향 12개", "무작위 방향")):
        text, tab = unit(who, "판정자 B"), unit(who, "token 표"); over[name] = text - tab
        rows.append([name, f"{text.mean():.2f}", f"{tab.mean():.2f}", boot(text - tab)])
    table(["강 대 먼 (AUROC)", "설명", "token 표", "설명 − 표 [95% 구간]"], rows)
    for d in ("5", "10"): print(f"방향 {d}의 설명: {texts[d]['when']}\\n")
    share = np.array(list(rd["top1_share"].values()))
    print(f"가장 센 예문에서, 기여가 가장 큰 뉴런 하나가 그 방향의 값에서 차지하는 몫: 방향 5는 {share[5]:.0%}, 나머지는 {np.delete(share, 5).min():.0%}–{np.delete(share, 5).max():.0%}")
""")
B.read("directions-read", f"""
- **아무 방향에나 설명이 붙고, 점수도 나온다.** 무작위 방향의 설명이 {d_own.mean():.2f}로 찍기보다 높다. 그러므로 "설명을 붙였더니 점수가 0.5보다 높았다"는 그 단위가 특별하다는 증거가 되지 못한다.
- 뉴런의 점수가 더 높기는 하다. 차이는 {ci(unit_gap)}이고 0을 품는다. 뉴런 16개와 방향 12개로는 "뉴런이 더 잘 설명된다"고 말하지 못한다. **보류**다.
- **token 표까지 넣으면 갈라진다.** 뉴런에서는 설명이 표보다 나은 쪽이고, 방향에서는 못한 쪽이다. 이 두 차이의 차이가 {ci(over_table_gap)}다. 뉴런의 설명에는 token만 봐서는 모르는 문맥이 들어 있고, 방향의 설명은 token을 외운 것에도 못 미친다고 읽을 수 있다. 다만 이 비교는 결과를 본 뒤에 만든 것이라, 새 방향과 새 뉴런으로 다시 재야 한다.
- 방향의 센 예문은 왜 한 종류로 모이나. 활성이 아주 큰 뉴런이 드물게 있어서(③), 그 뉴런이 켜진 자리가 곧 방향의 가장 센 예문이 되기 때문이다. 방향 5가 그렇다. 사실상 뉴런 하나의 설명이다.
""")

# ================================================================ 3
B.md("s3", """
---
## 3. 설명대로 쓴 새 문장

**왜 묻나.** §1의 문항은 이미 있는 글에서 활성을 보고 골랐다. 그래서 보이지 않는 것이 있다. 설명이 "켜진다"고 말하는 자리에서 정말 켜지는가? 이것을 보려면 순서를 뒤집어야 한다. 설명만 보고 문장을 먼저 만들고, 활성은 나중에 잰다.

**정의.**
- **사전 약정(pre-commitment)**: 재기 전에 무엇이 나와야 하는지 적어서 고정하는 것. 여기서는 설명을 쓴 LLM이 활성을 모르는 채로, 뉴런마다 **켜질 문장 5개**와 **비슷하지만 켜지지 않을 문장 5개**를 적었다.
- **강하게 켜짐**: $s$가 그 뉴런 top의 30% 이상. 위키의 아무 token이나 이만큼 켜지는 일은 드물다. 뉴런 16개 중 15개에서 열에 하나도 안 된다.

**무엇을 하나.** `Qwen3-4B` 18층에서 활성을 보기 전에 뽑아 둔 뉴런 16개. 설명을 쓸 때 보여 준 예문의 길이를 두 가지로 했다. 표시 token 앞의 48 token까지, 또는 240 token까지.

실제 설명 하나와, 그 설명을 쓴 LLM이 약정한 문장 두 개다.

> (2057번) 두 자리 거리·도로 서수(13th, 15th, 19th, 23rd, 26th), 네 자리 연도(1907, 1974, 1979, 1991, 2009), 일자(22 June), 소수 두 자리 횟수(12 carries) 내부의 개별 숫자 토큰(0–9)이나 서수 접미사(th)에서 강하게 발화한다. 소수·금액·일반 단어에서는 거의 발화하지 않는다.

| 약정 | 문장 |
|---|---|
| 켜진다 | The historic warehouse district sits just north of the canal and is roughly bounded by 12th Street, «1»8th Avenue, and Maple Lane. |
| 켜지지 않는다 | Before leaving for the weekend camping trip along the river, the siblings carefully packed «1» sleeping bag and two canvas tents inside the trunk. |

> 워크북 §3을 먼저 적는다.

#### Cell 05 · 약정한 문장 320개

- **이번 셀의 질문:** 켜진다고 약정한 문장은 얼마나 켜졌나? 켜지지 않는다고 한 문장은 얼마나 조용했나?
- **출력에서 볼 것:** 표의 두 비율. 그다음 위 두 문장의 실제 값.
- **해석 범위:** 뉴런 16개, 조건마다 문장 160개. 설명과 문장은 Gemini가 썼다.
""")
B.code("commit", """
c = result("04_descriptions_v2")["commitments"]; gap = result("04_stats_v21_pre_audit")["short_vs_long_tests"]
with folded("결과 3 · 약정한 문장이 켜졌나"):
    table(["설명을 쓸 때 본 길이", "켜진다고 한 문장이 켜진 몫", "켜지지 않는다고 한 문장이 켜진 몫", "앞쪽 평균이 더 큰 뉴런"],
          [[name, f"{r['pos_strong_count']}/{r['pos_total']} = {r['pos_strong_rate']:.0%}", f"{r['nm_strong_count']}/{r['nm_total']} = {r['nm_strong_rate']:.0%}", f"{r['wins']}/{r['n_units']}"] for name, r in (("앞 48 token", c["short_48"]), ("앞 240 token", c["long_240"]))])
    lo, hi = gap["paired_pos_diff_ci"]
    print(f"긴 쪽 − 짧은 쪽, 켜진다고 한 문장이 켜진 몫: {gap['paired_pos_diff_mean']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    r = c["short_48"]
    for name, group, piece in (("켜진다고 한 문장", "quiet_examples", "warehouse district"), ("켜지지 않는다고 한 문장", "false_positive_nm_examples", "sleeping bag")):
        print(f"2057번, {name}의 실제 값: top의 {next(e for e in r[group] if piece in e['text'])['ratio']:.0%}")
    fig, ax = plt.subplots(figsize=(3.8, 3.6))
    for key, label in (("short_48", "48-token examples"), ("long_240", "240-token examples")):
        jitter = np.random.default_rng(0).uniform(-.015, .015, (2, 16))
        ax.scatter([u["nm_strong_rate"] + j for u, j in zip(c[key]["per_unit"], jitter[0])], [u["pos_strong_rate"] + j for u, j in zip(c[key]["per_unit"], jitter[1])], alpha=.6, label=label)
    ax.set_xlim(-.05, 1.05); ax.set_ylim(-.05, 1.05); ax.set_xlabel("share firing, 'should stay quiet'"); ax.set_ylabel("share firing, 'should fire'"); ax.legend(fontsize=8); ax.set_title("one dot = one neuron", fontsize=9)
""")
B.read("commit-read", f"""
- **설명은 방향을 맞힌다.** 켜진다고 한 문장은 절반({short['pos_strong_rate']:.0%}, {long_['pos_strong_rate']:.0%})이 켜졌고, 켜지지 않는다고 한 비슷한 문장은 거의 조용했다({short['nm_strong_rate']:.0%}, {long_['nm_strong_rate']:.0%}). 뉴런 16개 모두에서 앞쪽의 평균이 크다.
- **그런데 켜진다고 한 문장의 절반이 조용했다.** §1에서 본 실패와는 방향이 반대다. §1의 실패는 "켜졌는데 설명이 몰랐다"이고, 이쪽은 "설명은 켜진다고 했는데 조용했다"다. §1의 문항은 활성을 보고 골랐으므로, 설명에 딱 맞으면서 조용한 글을 일부러 넣어 두지 않았다. 아슬아슬 띠가 그 일부를 보여 줄 뿐이다.
- 2057번에서는 두 약정이 모두 졌다. 켜진다던 "18th"의 1은 조용했고, 켜지지 않는다던 "1 sleeping bag"의 1이 켜졌다. 첫째 문장의 «1» 자리에서 모델은 뒤에 "8th Avenue"가 온다는 것을 아직 모른다. 모델은 앞만 본다. **표시 뒤의 글에 기댄 설명**은 틀릴 수밖에 없다. 설명을 쓴 LLM에게는 표시 뒤의 4 token도 보여 주었다.
- 예문을 길게 보여 주면 나아지는가: {longer['paired_pos_diff_mean']:+.2f} [{longer['paired_pos_diff_ci'][0]:+.2f}, {longer['paired_pos_diff_ci'][1]:+.2f}]. 0을 품는다. **보류**다.
""")
B.md("own-sentence-head", """
#### Cell 06 · 내 문장으로 설명을 이겨 보기

뉴런 두 개의 설명이다. 1155번은 §1에 있다. 534번은 이렇다.

> 긴 나열(절이나 항목이 여럿 이어지는 enumeration)에서 한 항목을 끝내는 쉼표 ",", 특히 마지막 항목 앞 ", and"의 쉼표에서 강함. 앞에 이미 항목이 하나 이상 있어야 하며, 첫 항목 뒤 쉼표·주소·삽입구 쉼표는 약함(1~2).

`SENTENCES`에 문장을 넣고 돌리기 전에, 문장마다 켜질지(눈금 3 이상) 조용할지부터 적는다. 목표는 **설명에 맞는데 조용한 문장**을 찾는 것이다. 찾았다면 설명을 어떻게 고쳐야 그 문장이 빠지는지 적고, 고친 설명을 다시 새 문장으로 시험한다. 위키 글처럼 문장부호 앞을 띄어 쓰면 비교하기 좋다.
""")
B.code("own-sentence", """
SENTENCES = [
    (1155, "It rained all day . «So» the game was moved ."),
    (1155, "They ordered bread «and» butter ."),
    (534, "The soldiers crossed the river , destroyed the bridge , captured the town «,» and waited ."),
    (534, "They bought apples , pears , plums «,» and grapes ."),
]
with folded("결과 4 · 내 문장의 눈금"):
    table(["뉴런", "눈금", "문장"], [[n, level(s, n), s] for n, s in SENTENCES])
""")

# ================================================================ 4
REP, FACTOR = J("04_replacement_arms_fb1"), J("04_judge_factors_fb1")
rep_kl, rep_neuron, rep_band = {k: np.array(v) for k, v in REP["per_item_kl"].items()}, np.array(REP["items"]["neuron"]), np.array(REP["items"]["band"])
whole = np.ones(len(rep_neuron), bool)
back = lambda a, m=whole: 1 - rep_kl[a][m].sum() / rep_kl["zero"][m].sum()


def back_gap(a, b, m=whole):
    per = np.array([[(rep_kl[b] - rep_kl[a])[m & (rep_neuron == u)].sum(), rep_kl["zero"][m & (rep_neuron == u)].sum()] for u in np.unique(rep_neuron)])
    d = per[np.random.default_rng(0).integers(0, len(per), (20000, len(per)))].sum(1)
    return per[:, 0].sum() / per[:, 1].sum(), *np.percentile(d[:, 0] / d[:, 1], [2.5, 97.5])


g_const, g_shuf, g_other, g_mid = back_gap("own", "constant"), back_gap("own", "shuffled"), back_gap("own", "other"), back_gap("own_mid", "other_mid")
assert g_const[1] < 0 < g_const[2] and g_other[1] < 0 < g_other[2] and g_shuf[1] > 0 and g_mid[1] > 0
strong, held = rep_band == "강", ~np.array(REP["items"]["calibration"])
zero_share = np.mean(np.array(REP["items"]["rating_other"])[strong] == 0)
mass = rep_kl["zero"][np.isin(rep_band, ["강", "중"])].sum() / rep_kl["zero"].sum()
heaviest = max(rep_kl["zero"][rep_neuron == u].sum() for u in np.unique(rep_neuron)) / rep_kl["zero"].sum()
bf, fp = (NOOP[k]["all_188"]["mean_kl"] for k in ("bfloat16", "float32"))
assert back("ceiling") > .9 and mass > .98 and bf["true_noop"] > .5 * bf["zero"] and fp["true_noop"] < 1e-3 * fp["zero"]

B.md("s4", r"""
---
## 4. 설명이 말하는 값으로 뉴런을 대신하기

**왜 묻나.** §1과 §3은 설명이 언제 켜지는지를 맞히는지 보았다. 더 센 주장은 "설명이 그 뉴런이 하는 일을 담고 있다"는 것이다. 그렇다면 뉴런의 진짜 활성을 지우고 설명이 말하는 값을 넣어도 모델은 원래처럼 움직여야 한다.

**정의.**
- **대체**(replacement): 글의 한 위치에서 뉴런 하나의 활성만 다른 값 $\hat a$로 바꾸고 모델을 끝까지 돌린다. 다음 token 분포가 원래와 얼마나 달라졌는지를 KL로 잰다.
- **복원율**(recovery) $R=1-\dfrac{\sum \mathrm{KL}(\hat a)}{\sum \mathrm{KL}(0)}$. 합은 모든 문항에 대한 것이다. 0이면 0을 넣은 것과 같고, 1이면 원래 모델과 같다. 0보다 작으면 0을 넣느니만 못하다.
- **환산표**(calibration map): 판정자가 적는 것은 눈금 0–9다. 모델에 넣으려면 눈금마다 실제 활성으로 top의 몇 배를 넣을지 정해야 한다. 뉴런 6개의 문항에서 "눈금이 커지면 값이 줄지 않는다"는 조건만 두고 진짜 활성에 가장 가깝게 맞춘 표를 쓴다.
- **천장**(ceiling): 판정자 대신 진짜 눈금을 넣은 것. 눈금 열 칸으로 뭉개면서 잃는 몫을 본다.
- **no-op**: 미리 재어 둔 진짜 활성을 그대로 다시 넣는 것. 아무 일도 없어야 하므로 KL은 0이어야 한다.

**설명을 전혀 보지 않고 정한 값**도 넣는다. 셋이다.
- **상수**: 환산표를 맞출 때 쓴 문항들의 평균 활성을 모든 문항에 똑같이 넣는다.
- **섞은 눈금**: 자기 설명으로 매긴 눈금을 같은 뉴런의 문항끼리 무작위로 바꿔 끼운다.
- **token 표**: §1의 것과 같다.

**무엇을 하나.** `Qwen3-4B` 18층의 뉴런 12개, §1과 같은 네 띠에서 뽑은 188문항. 판정자는 `flash`(Gemini)다. 모델은 가중치까지 fp32로 돌린다.

> 워크북 §4를 먼저 적는다.

#### Cell 07 · 설명의 값, 상수의 값

- **이번 셀의 질문:** 설명이 말한 값은 설명을 모르는 값보다 원래 모델에 가까운가?
- **출력에서 볼 것:** 둘째 표에서 자기 설명과 상수. 셋째 표에서 0을 품는 구간과 품지 않는 구간. 마지막 표의 no-op.
- **해석 범위:** 뉴런 12개, 한 위치, 바로 다음 token의 분포. 구간은 뉴런을 다시 뽑아 구했다.
""")
B.code("replace", """
rep = result("04_replacement_arms_fb1")
KL, neuron, band = {k: np.array(v) for k, v in rep["per_item_kl"].items()}, np.array(rep["items"]["neuron"]), np.array(rep["items"]["band"])
everything, strong, middle = np.ones(len(neuron), bool), band == "강", band == "중"
restored = lambda value, where: 1 - KL[value][where].sum() / KL["zero"][where].sum()

def gap(a, b, n=20000):
    '''복원율의 차이 (a − b)와 95% 구간. 뉴런을 다시 뽑는다.'''
    per = np.array([[(KL[b] - KL[a])[neuron == u].sum(), KL["zero"][neuron == u].sum()] for u in np.unique(neuron)])
    d = per[np.random.default_rng(0).integers(0, len(per), (n, len(per)))].sum(1)
    lo, hi = np.percentile(d[:, 0] / d[:, 1], [2.5, 97.5])
    return f"{per[:, 0].sum() / per[:, 1].sum():+.2f} [{lo:+.2f}, {hi:+.2f}]"

names = {"ceiling": "천장 (진짜 눈금)", "own": "자기 설명", "other": "다른 뉴런의 설명", "constant": "상수 (설명을 보지 않음)", "shuffled": "섞은 눈금 (설명을 보지 않음)", "token_table": "token 표 (설명을 보지 않음)",
         "own_mid": "자기 설명, 눈금 0이면 0을 넣음", "other_mid": "다른 뉴런의 설명, 눈금 0이면 0을 넣음"}
with folded("결과 5 · 뉴런을 대신하는 값"):
    table(["환산표: 눈금", *range(10)], [["넣는 값 (top의 몇 배)", *(f"{x:.2f}" for x in rep["rating_to_share_of_top"])]])
    table(["넣은 값", "복원율: 모든 문항", "강 띠만", "중 띠만"], [[label, *(f"{restored(k, w):.2f}" for w in (everything, strong, middle))] for k, label in names.items()])
    table(["복원율의 차이", "[95% 구간]"], [["자기 설명 − 상수", gap("own", "constant")], ["자기 설명 − 섞은 눈금", gap("own", "shuffled")], ["자기 설명 − 다른 뉴런의 설명", gap("own", "other")], ["같은 차이, 눈금 0이면 0을 넣음", gap("own_mid", "other_mid")]])
    old = result("04_taskD_fp32_v21")
    table(["가중치", "0을 넣었을 때의 KL", "진짜 값을 다시 넣었을 때 (no-op)"], [[k, f"{old[k]['all_188']['mean_kl']['zero']:.1e}", f"{old[k]['all_188']['mean_kl']['true_noop']:.1e}"] for k in ("bfloat16", "float32")])
""")
B.read("replace-read", rf"""
- **설명이 말한 값은 0보다 낫다.** 복원율이 {back('own'):.2f}이다. 여기서 멈추면 "설명이 뉴런이 하는 일의 절반을 되살렸다"고 쓰게 된다.
- **그런데 아무것도 읽지 않은 상수가 {back('constant'):.2f}이다.** 둘의 차이는 {ci(g_const)}이고 0을 품는다. 환산표를 맞추는 데 쓴 뉴런 6개를 빼도 같다({back('own', held):.2f} 대 {back('constant', held):.2f}). 되살아난 절반이 설명 덕분이라고 말할 수 없다.
- **상수는 왜 이렇게 잘하나.** 복원율은 KL의 합으로 만든다. 그 합의 {mass:.0%}가 강과 중 띠에서 나온다. 켜진 자리에 양수를 넣으면 크게 얻고, 조용한 자리에 잘못 넣어도 합에는 거의 나타나지 않는다. "이 뉴런이 지금 켜져 있다"를 미리 알고 문항을 뽑아 두었기 때문에 생기는 점수다.
- **다른 뉴런의 설명도 {back('other'):.2f}이다.** 판정자는 이 설명을 읽고 강 문항의 {zero_share:.0%}에 눈금 0을 적었다. 그런데 환산표에서 눈금 0은 0이 아니라 top의 {REP['rating_to_share_of_top'][0]:.2f}배다. "모르겠다"는 답에도 값을 주는 표인 셈이다. 눈금 0에 0을 넣도록 바꾸면 다른 뉴런의 설명은 {back('other_mid'):.2f}, 자기 설명은 {back('own_mid'):.2f}이 되고, 차이는 {ci(g_mid)}이다.
- **그러면 설명에는 정보가 없는가?** 있다. 바로 위의 차이가 그렇고, 같은 눈금을 문항끼리 섞으면 복원율이 떨어지는 것({ci(g_shuf)})도 그렇다. 정리하면 이렇다. 설명은 그 뉴런에 대해 무언가를 알지만, 그 지식으로 뉴런을 대신하는 값이 상수보다 낫다는 것은 서지 않았다. **보류**다.
- 천장은 {back('ceiling'):.2f}이다. 눈금이 열 칸뿐인 것은 문제가 아니다.
- **no-op을 빼먹으면 생기는 일.** bf16에서는 진짜 값을 그대로 다시 넣어도 KL이 0을 넣었을 때의 {bf['true_noop'] / bf['zero']:.0%}다. 저장해 둔 값의 반올림과 뒤 층들의 반올림이 뉴런 하나의 효과만큼 크다(③의 §7). 이 줄이 없으면 낮은 복원율을 보고 설명을 탓하게 된다.
- 뉴런 12개 가운데 하나가 KL 합의 {heaviest:.0%}를 차지한다. 합으로 만든 점수는 효과가 큰 뉴런 몇 개의 점수다.
- 논문의 "천장의 73%"를 읽을 때도 같은 것을 찾는다. 상수를 넣었을 때는 몇 %였는가?
""")

# ================================================================ 5
judges, rules = AUDIT_2["judges"], AUDIT_2["context_free_auroc_v21_vs_v22"]
moved = AUDIT_2["cross_suite_real16_anchoring"]
assert judges["one_tok_neighbor"]["C0_context_single"]["k"] == 9 and judges["one_tok_neighbor"]["C2b_caught_multi"]["k"] == 10 and rules["v21_token_class"] == 1
assert all(judges[j]["C0_context_single"]["k"] == 10 and judges[j]["real_single"]["k"] == 0 for j in ("flash", "pro"))
n_single = lambda fmt, side: [sum(np.argmax(r["p"]) == 0 for r in FACTOR["rows"] if r["format"] == fmt and r["neighbours"] == side and r["draw"] == d) for d in sorted({r["draw"] for r in FACTOR["rows"] if r["neighbours"] == side})]
alone, by_class, by_context = (n_single("roles", s) for s in ("alone", "token_class", "context_defined"))
assert alone == [6] and max(by_class) == 0 and max(by_context) > min(by_context)
right = {t: [np.argmax(c["p"]["roles"]) == 0 for c in FACTOR["controls_alone"] if c["suite"] == "context_defined" and c["type"] == t] for t in ("C0_context", "C2b_context_15_5")}

B.md("s5", r"""
---
## 5. "한 가지 일만 한다"는 판정

**왜 묻나.** 논문의 문장은 "뉴런의 극 하나가 하는 일은 몇 가지뿐"이었다. 이 말을 확인하려면 예문을 읽고 "한 가지인가"를 답하는 판정자가 있어야 한다. 사람 대신 LLM이 답하면 빠르지만, 판정자가 무엇을 보고 답하는지 모르면 그 답은 뉴런이 아니라 판정자에 대한 것일 수 있다.

**정의.**
- **묶음**(packet): 뉴런 하나의 가장 센 예문 20개. 활성도 뉴런 번호도 적지 않는다.
- **답 네 가지**: 한 가지(single_job), 서로 관련된 두 가지(related_dual), 관련 없는 여럿(unrelated_multi), 모르겠음(uninterpretable).
- **통제군**(controls): 우리가 답을 아는 묶음. 진짜 뉴런의 묶음 사이에 표시 없이 섞는다. 이 권의 통제군 세 가지는 워크북 §5의 표에 있다. **한 규칙**, **섞음**, **학습 전 모델**이다.

판정자가 되어 묶음 두 개를 읽어 본다. 스무 개 중 다섯 개만 옮겼다.

| | 묶음 가 |
|---|---|
| 1 | … The section of US 2 between «Iron» River and Crystal Falls has been named the |
| 2 | … a legal fight ensued between «him» and Beckham over the governorship |
| 3 | … to break down the barriers and the divisions between «people» and touch upon |
| 4 | … They wanted to find a balance between «standalone» stories and serialized content |
| 5 | … with remarkable accuracy and quickness between «their» legs , over their shoulders |

| | 묶음 나 |
|---|---|
| 1 | The talks between Smith and the ZAPU leader that had been progressing so promisingly were immediately halted by Salisbury . «Smith» himself called |
| 2 | Until the 1970s , Australia 's military strategy centred on the concept of Forward Defence , in which the role of Australian «military» and naval forces |
| 3 | … which gradually develops a tightly adhering oxide layer as it is exposed to the elements . This «layer» inhibits further corrosion |
| 4 | … most of the soldiers ' heavy equipment and supplies , such as «heavy» artillery |
| 5 | … a commercial district north of downtown . Running along Cloverland Drive , US 2 meets its only business route in Michigan at Douglas Boulevard . The business route was previously a full loop that ran west through «downtown» Ironwood |

> 워크북 §5를 먼저 적는다.

#### Cell 08 · 판정자와 한 줄 규칙의 통제군 점수

견주려고 LLM이 아닌 **한 줄 규칙** 둘도 판정자로 세운다. **비슷한 낱말 규칙**은 표시 token들의 임베딩이 서로 비슷하면 "한 가지"라고 답한다. **이웃 한 token 규칙**은 표시 token의 바로 앞이나 바로 뒤 token이 거의 모든 예문에서 같으면 "한 가지"라고 답한다.

- **이번 셀의 질문:** 통제군을 모두 맞힌 판정자는 문맥을 읽은 것인가?
- **출력에서 볼 것:** LLM 줄과 규칙 줄의 차이. 마지막 열은 진짜 뉴런이다.
- **해석 범위:** 진짜 뉴런 16개(`Qwen3-4B` 18층). LLM 판정자는 모두 Gemini다.
""")
B.code("controls", """
audit = result("04_audit_v22_context"); J_ = audit["judges"]
rows = {"flash_lite": "LLM · flash_lite", "flash": "LLM · flash", "pro": "LLM · pro", "context_free_embed_cos": "규칙 · 비슷한 낱말", "one_tok_neighbor": "규칙 · 이웃 한 token"}
with folded("결과 6 · 통제군을 누가 통과하나"):
    table(["판정자", "한 규칙 → '한 가지'", "섞음 → '한 가지 아님'", "학습 전 → '한 가지 아님'", "묶음 나를 맞혔나", "진짜 뉴런 16개 중 '한 가지'"],
          [[label, f"{J_[k]['C0_context_single']['k']}/10", f"{J_[k]['C2b_caught_multi']['k']}/10", f"{J_[k]['C4_2L_non_single']['k']}/6", "예" if J_[k]["passes_nonadjacent_repeat_c0"] else "아니오", f"{J_[k]['real_single']['k']}/16"] for k, label in rows.items()])
    print(f"통제군을 낱말의 종류(나라 이름, 달 이름 …)로만 만들었던 앞선 구성에서는, 비슷한 낱말 규칙 하나가 통제군을 모두 가른다 (AUROC {audit['context_free_auroc_v21_vs_v22']['v21_token_class']:.2f}).")
    u = audit["n_unique_20_diagnostic"]
    print(f"표시된 낱말 20개가 모두 다른 묶음: 한 규칙 {u['C0_context']['n_eq_20']}/{u['C0_context']['n']}, 섞음 {u['C2b_context_15_5']['n_eq_20']}/{u['C2b_context_15_5']['n']}, 진짜 뉴런 {u['real']['n_eq_20']}/{u['real']['n']}")
""")
B.read("controls-read", f"""
- `flash`와 `pro`는 통제군을 모두 맞혔고, 진짜 뉴런은 16개 모두 "한 가지"가 아니라고 답했다. 여기까지만 보면 믿을 만한 판정자의 분명한 답이다.
- **그런데 바로 옆 token 하나만 보는 규칙도 거의 다 맞힌다.** 한 규칙 {judges['one_tok_neighbor']['C0_context_single']['k']}/10, 섞음 10/10, 학습 전 6/6이다. 통제군의 규칙이 대부분 묶음 가처럼 "between 바로 뒤"였기 때문이다. 이 통제군을 통과했다는 것은 **바로 옆 token을 볼 줄 안다**는 증거까지만 된다.
- 멀리 읽어야 하는 통제군은 묶음 나 하나뿐이다. 같은 글에 앞서 나온 낱말이 다시 나온 자리다. `flash`와 `pro`는 맞혔다. 한 개로는 "멀리 떨어진 문맥도 읽는다"고 말하지 못한다.
- **통제군은 재려는 것과 닮아야 한다.** 한 규칙 묶음은 표시된 낱말이 모두 다르고 스무 개가 한 규칙에 정확히 맞는다. 진짜 뉴런의 묶음은 그렇지 않다. 판정자가 낱말의 다양함이나 "스무 개 모두"라는 깔끔함을 보고 답했더라도 이 표는 똑같이 나온다.
- 그러므로 "진짜 뉴런 16개는 한 가지 일을 하지 않는다"는 **보류**다. 통제군을 통과한 판정자의 답이라는 이유만으로는 유지가 되지 않는다.
""")
B.md("neighbours-head", """
#### Cell 09 · 같은 묶음을 다시 물으면

진짜 뉴런 16개의 묶음은 두 번 채점되었다. 글자 하나까지 같은 묶음이다. 첫째 구성에서는 낱말의 종류로 만든 통제군과, 둘째 구성에서는 문맥으로 만든 통제군과 섞여 있었다. 답하는 양식도 달랐다(역할 목록을 적기, 가설 한 문장을 적기). 둘째 표에서는 공개 모델 `Qwen3-14B`를 판정자로 두고 한 번에 하나씩만 바꾼다. 묶음을 혼자 보여 주거나 통제군 세 개를 앞에 붙이고, 양식을 바꾼다. 답은 뽑지 않고 확률로 읽으므로 우연히 흔들릴 일은 없다.

- **이번 셀의 질문:** 묶음은 그대로인데 답이 바뀌는가? 바뀐다면 무엇 때문인가?
- **출력에서 볼 것:** 첫째 표에서 "한 가지"의 수. 둘째 표에서 같은 열 안의 세 줄.
- **해석 범위:** `Qwen3-14B`의 결과는 이 판정자에 대한 것이다. Gemini가 같은 이유로 움직였다는 뜻은 아니다.
""")
B.code("neighbours", """
moved, open_judge = audit["cross_suite_real16_anchoring"], result("04_judge_factors_fb1")

def singles(fmt, side):
    '''진짜 뉴런 16개 중 "한 가지"로 답한 수. 앞에 붙인 통제군 세 개를 바꿔 가며 네 번.'''
    picked = [r for r in open_judge["rows"] if r["format"] == fmt and r["neighbours"] == side]
    return [sum(np.argmax(r["p"]) == 0 for r in picked if r["draw"] == d) for d in sorted({r["draw"] for r in picked})]

with folded("결과 7 · 같은 묶음, 다른 답"):
    table(["Gemini 판정자", "첫째 구성: '한 가지'", "둘째 구성: '한 가지'", "네 가지 답이 그대로인 묶음"], [[k, f"{v['v21_single_k']}/16", f"{v['v22_single_k']}/16", f"{v['exact_4label_stability_k']}/16"] for k, v in moved.items()])
    table(["Qwen3-14B: 앞에 붙인 통제군", "양식 1 (역할 목록)", "양식 2 (가설 한 문장)"],
          [[label, *(", ".join(map(str, singles(f, s))) for f in ("roles", "hypothesis"))] for s, label in (("alone", "없음"), ("token_class", "낱말의 종류로 만든 것 3개 (네 번)"), ("context_defined", "문맥으로 만든 것 3개 (네 번)"))], note="칸은 16개 중 '한 가지'로 답한 수. 네 번은 붙인 통제군 세 개를 바꾼 것")
    kinds = {"C0_context": ("한 규칙 → '한 가지'", True), "C2b_context_15_5": ("섞음 → '한 가지 아님'", False)}
    for t, (label, want) in kinds.items():
        got = [(np.argmax(c["p"]["roles"]) == 0) == want for c in open_judge["controls_alone"] if c["type"] == t]
        print(f"Qwen3-14B의 통제군 점수 (혼자, 양식 1): {label} {sum(got)}/{len(got)}")
""")
B.read("neighbours-read", f"""
- **묶음은 한 글자도 바뀌지 않았는데 답이 바뀐다.** `flash_lite`는 {moved['flash_lite']['v21_single_k']}개에서 {moved['flash_lite']['v22_single_k']}개로 늘었고, `pro`는 {moved['pro']['v21_single_k']}개에서 {moved['pro']['v22_single_k']}개로 줄었다. 네 가지 답이 그대로인 묶음은 `pro`에서도 16개 중 {moved['pro']['exact_4label_stability_k']}개다. 두 구성 사이에는 옆에 놓인 묶음, 양식, 채점한 대화가 모두 달라졌으므로, 이 표만으로는 무엇 때문인지 모른다.
- **하나씩 바꾸면 보인다.** `Qwen3-14B`는 같은 양식에서 묶음을 혼자 보면 {alone[0]}개를 "한 가지"라고 하고, 낱말의 종류로 만든 통제군 세 개를 앞에 붙이면 네 번 모두 {by_class[0]}개라고 한다. 문맥으로 만든 통제군을 붙이면 어느 셋을 붙이느냐에 따라 {min(by_context)}개에서 {max(by_context)}개까지 움직인다. 뉴런에 대한 답이 **옆에 놓인 묶음**에 달려 있다.
- 이 판정자는 통제군 성적도 나쁘다(한 규칙 {sum(right['C0_context'])}/10). 그러니 뉴런에 대해 이 판정자가 한 말은 어느 줄도 쓰지 않는다. 쓰는 것은 하나다. **판정은 묶음만의 함수가 아니다.**
- 그래서 이런 판정을 재려면 묶음마다 새 대화에서 하나씩 묻거나, 견줄 묶음을 늘 같은 것으로 고정한다.
- **남의 숫자를 읽을 때**도 무엇을 물었는지부터 본다(`[문헌]`). "어떤 글에서 켜지는가"를 물은 글 가운데 하나는 뉴런의 90%쯤이 한 가지라고 했고(Cammarata, Goodfire), 이름을 가리고 다시 잰 글은 49%, 통제군에서 틀린 비율로 고친 뒤 36%를 얻었다. 그 판정자는 15:5로 섞은 묶음을 절반쯤만 알아챘다(InnerAtom, Part 2). "쓰기 방향이 무엇을 더하는가"를 물은 글에서는 관련 없는 두 개념을 한꺼번에 더하는 뉴런이 1% 안팎뿐이었다(Anthropic). 켜지는 글이 제각각인 뉴런도 더하는 것은 하나일 수 있으므로, 이 숫자들은 서로 모순이 아니다. 쓰기 방향은 ⑤에서 잰다.
""")

# ================================================================ 6
B.md("s6", r"""
---
## 6. (확장) 두 판정자가 같은 답을 했다

**왜 묻나.** "한 가지 일인가"에는 정답지가 없다. 이런 판정은 흔히 판정자끼리 얼마나 같은 답을 하는지를 보고 믿을지를 정한다. 그런데 같은 답이 많다는 숫자에는 "쉬운 문제를 함께 맞힌 것"과 "둘 다 늘 같은 말만 하는 것"이 섞여 있다.

**정의.** 판정자 둘이 문항마다 예/아니오로 답한다.
- **일치율** $p_o$: 두 답이 같은 문항의 비율.
- **우연 일치율** $p_e$: 두 판정자가 각자의 "예" 비율을 지키면서 서로 상관없이 답했을 때의 일치율. "예"의 비율이 $q_1,q_2$이면 $p_e=q_1q_2+(1-q_1)(1-q_2)$다.
- **Cohen의 kappa**: $\kappa=\dfrac{p_o-p_e}{1-p_e}$. 우연보다 얼마나 더 일치하는지를 잰다. 완전히 같으면 1, 우연만큼이면 0이다.

**무엇을 하나.** §5의 판정자 `flash`와 `pro`의 답("한 가지 일이다"가 예)을 놓고 $\kappa$를 두 번 계산한다. 한 번은 통제군까지 모두 넣고, 한 번은 진짜 뉴런 16개만 넣는다.

> 워크북 §6을 먼저 적는다. $\kappa$를 손으로 계산하는 문제가 있다.

#### Cell 10 · 통제군을 넣은 kappa와 뺀 kappa

- **이번 셀의 질문:** 통제군을 넣어 계산한 $\kappa$는 진짜 뉴런에 대한 일치를 말해 주는가?
- **출력에서 볼 것:** 같은 두 판정자의 $\kappa$가 줄마다 어떻게 바뀌는지. "예"의 개수, 일치율과 나란히.
- **해석 범위:** 판정자 한 쌍. 둘째 표는 다른 자료(뉴런 12개)다.
""")
B.code("kappa", """
first, second = result("04_audit_v21"), result("04_audit_v22_context")
n_yes = {j: (v["v21_single_k"], v["v22_single_k"]) for j, v in second["cross_suite_real16_anchoring"].items()}
with folded("결과 8 · 일치율과 kappa"):
    pooled = second["agreement_pooled_contrast"]["flash_vs_pro"]
    table(["무엇에 대한 일치인가", "flash의 '예'", "pro의 '예'", "일치율", "kappa"], [
        ["첫째 구성, 통제군까지 44묶음", "", "", "", f"{first['kappa_all_pooled_contrast']['flash_vs_pro']['kappa']:.2f}"],
        ["첫째 구성, 진짜 뉴런 16개", f"{n_yes['flash'][0]}/16", f"{n_yes['pro'][0]}/16", f"{16 - n_yes['pro'][0]}/16", f"{first['kappa_real_only']['flash_vs_pro']['kappa']:.2f}"],
        ["둘째 구성, 통제군까지 46묶음", f"{pooled['table_2x2']['both_single']}/46", f"{pooled['table_2x2']['both_single']}/46", "46/46", f"{pooled['kappa']:.2f}"],
        ["둘째 구성, 진짜 뉴런 16개", f"{n_yes['flash'][1]}/16", f"{n_yes['pro'][1]}/16", "16/16", "0/0"]])
    cross = result("04_stats_v21_pre_audit")["v1_cross_family_kappa_ci"]
    table(["다른 자료: 뉴런 12개", "kappa [95% 구간]"], [[k.replace("_vs_", " 대 "), f"{v['kappa']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"] for k, v in cross.items() if "claude" in k and "gemini" in k])
""")
k_pool, k_real = AUDIT_1["kappa_all_pooled_contrast"]["flash_vs_pro"]["kappa"], AUDIT_1["kappa_real_only"]["flash_vs_pro"]["kappa"]
anchor = AUDIT_2["cross_suite_real16_anchoring"]
assert k_real == 0 and k_pool > 0.7 and anchor["flash"]["v21_single_k"] == anchor["flash"]["v22_single_k"] == anchor["pro"]["v22_single_k"] == 0
B.read("kappa-read", rf"""
- 첫째 구성에서 통제군까지 넣은 $\kappa$는 {k_pool:.2f}이다. 그런데 진짜 뉴런 16개만 보면 0이다. 앞의 숫자는 정답이 뻔한 묶음을 둘 다 맞혀서 나온 것이다. **알고 싶은 것은 진짜 뉴런에 대한 일치이므로, 통제군을 섞어 계산하면 안 된다.**
- 이 0은 "두 판정자가 전혀 안 맞는다"는 뜻이 아니다. 답은 16개 중 {16 - anchor['pro']['v21_single_k']}개가 같다. `flash`가 한 번도 "예"라고 하지 않아서($q_1=0$) $p_e=1-q_2$이고, 실제 일치율도 $1-q_2$다. 한쪽이 늘 같은 답만 하면 다른 쪽이 무엇이라 답하든 $\kappa=0$이다.
- 둘 다 늘 "아니오"이면 $p_o=p_e=1$이라 $\kappa$는 $0/0$이다. 이때의 100% 일치는 합의라기보다, 이 문항들로는 두 판정자를 구별할 수 없다는 뜻에 가깝다.
- 그래서 $\kappa$ 옆에는 두 판정자의 "예" 개수와 일치율을 함께 적는다. 셋이 있어야 어느 경우인지 알 수 있다.
- 계열이 다른 판정자(Claude와 Gemini)끼리의 구간은 대부분 0 근처에서 1까지 걸쳐 있다. 뉴런 12개로는 계열이 바뀌면 답도 바뀌는지 말할 수 없다. **보류**다.
""")

# ================================================================ 7
B.md("s7", r"""
---
## 7. (확장) 조용한 버그: 예문을 고르는 한 줄

**왜 묻나.** 이 권의 모든 시험은 "가장 센 예문"을 뽑는 데서 시작한다. 이 한 줄이 잘못되면 뒤의 판정자가 아무리 성실해도 소용이 없다.

```python
examples_A = np.argsort(-np.abs(a))[:12]      # 고르는 법 A
examples_B = np.argsort(-sign * a)[:12]       # 고르는 법 B.  sign은 주 극의 부호
```

**무엇을 하나.** `Qwen3-0.6B-Base` 17층의 뉴런 24개에서 예문 12개를 두 방법으로 고른다. 두 묶음을 판정자 셋에게 이름을 가린 채 주고 "서로 다른 역할이 몇 개인가"를 세게 한다.

> 워크북 §7을 먼저 적는다.

#### Cell 11 · 두 방법으로 고른 예문에서 센 역할의 수

- **이번 셀의 질문:** 고르는 법이 역할의 수를 바꾸는가? 판정자마다 같은가?
- **출력에서 볼 것:** 두 방법의 예문이 달라지는 뉴런의 수, 그 뉴런들에서 센 역할의 수.
- **해석 범위:** 뉴런 24개. 판정자는 모두 Claude 계열이다.
""")
B.code("poles", """
pm = result("04_descriptions")["pole_mixing"]
with folded("결과 9 · 고르는 법과 역할의 수"):
    print(f"두 방법의 예문이 달라진 뉴런: {pm['n_mixed']}/24")
    table(["판정자", "방법 A: 역할의 수", "방법 B: 역할의 수", "A에서 수가 더 많은 뉴런"], [[k, f"{v['mixed_abs']:.1f}", f"{v['mixed_pole']:.1f}", f"{v['mixed_up']:.0%}"] for k, v in pm["by_judge"].items()], note="예문이 달라진 뉴런만")
""")
B.read("poles-read", rf"""
- SwiGLU 뉴런의 활성은 양쪽으로 커진다(①). $\lvert a\rvert$로 고르는 방법 A는 양의 극과 음의 극의 예문을 한 묶음에 섞는다. 뉴런 24개 중 {pm['n_mixed']}개에서 그랬다. 활성이 한쪽으로만 커지는 ReLU 뉴런에서는 두 줄이 같은 예문을 고르므로, 그때의 코드를 그대로 가져오면 생기는 버그다.
- **판정자는 알려 주지 않는다.** 판정자 A와 B에서는 역할의 수가 거의 같다. 두 극이 섞였다는 신호가 결과에 나타나지 않는다. 판정자 C에서는 {pm['by_judge']['C']['mixed_pole']:.1f}개가 {pm['by_judge']['C']['mixed_abs']:.1f}개로 늘었다. 이쪽은 "뉴런 하나가 여러 일을 한다"는 그럴듯한 결론이 된다.
- 그러므로 이 버그는 출력에서 찾지 못한다. 입력에서 찾는다. 묶음마다 반대 극의 비율을 찍어 보면 된다.
- 판정자 C에서 늘어난 것이 극이 섞여서인지 예문이 바뀌어서인지는 이 자료로 가르지 못한다. 반대 극 예문을 **같은 극의 다음 순위 예문**으로 바꾼 묶음이 있어야 한다.
""")

# ================================================================ 8
B.md("s8", """
---
## 8. 빈칸 세 줄

이 권의 시험을 떠받치는 개념이 한 줄씩이다. `...`을 한 줄로 바꾸고 다시 실행하면 기준 구현과 견준다. 문법이 막히면 무엇을 해야 하는지를 문장으로 적는다.

#### Cell 12 · `near_miss`, `recovery`, `chance_agreement`
""")
B.code("blanks", """
from workbooks.answers import code_04 as answer

def near_miss(s, token, strong_tokens, p90):
    '''§1의 아슬아슬 띠에 드는 자리가 True.  s: 위치마다의 활성, token: 위치마다의 token 번호,
    strong_tokens: 강한 예문에 나온 token 번호들, p90: s의 90% 분위수'''
    ...                     # ??? 두 조건을 모두 만족하는 자리. torch.isin(token, strong_tokens)를 쓸 수 있다

def recovery(kl_value, kl_zero):
    '''§4의 복원율.  문항마다의 KL 두 줄을 받아 숫자 하나를 돌려준다'''
    ...                     # ??? 문항마다 비를 구해 평균하는가, 합끼리 나누는가

def chance_agreement(yes_1, yes_2):
    '''§6의 우연 일치율.  두 판정자의 답(True = 예)을 받는다'''
    q1, q2 = yes_1.float().mean(), yes_2.float().mean()
    ...                     # ??? 둘 다 예일 확률과 둘 다 아니오일 확률

torch.manual_seed(0)
s, token, a, b = torch.randn(300), torch.randint(0, 9, (300,)), torch.rand(40), torch.rand(40) + .1
u, v = torch.rand(30) < .3, torch.rand(30) < .6
check(near_miss, answer.near_miss, (s, token, torch.tensor([2, 5]), s.quantile(.9)), (-s, token, torch.tensor([0]), torch.tensor(0.)))
check(recovery, answer.recovery, (a, b), (b, b))
check(chance_agreement, answer.chance_agreement, (u, v), (u & False, v))
""")

# ================================================================ 9
B.md("s9", """
---
## 9. 주장 장부

판정은 네 가지만 쓴다. **유지**: 적힌 범위에서 재어 보았고 섰다. **기각**: 반례를 쟀다. **보류**: 이 자료로는 가르지 못한다. **문헌**: 여기서 재지 않고 옮겨 적었다. 조건은 "범위" 칸에 적는다.

펼치기 전에 [워크북 ④](workbooks/04_workbook.md)의 "완료 판정"에 자기 판정을 먼저 적는다.
""")
B.read("ledger", f"""
| 주장 | <nobr>판정</nobr> | 범위 | 근거 |
|---|---|---|---|
| 자기 설명은 다른 뉴런의 설명보다 켜지는 곳을 훨씬 잘 맞힌다 | 유지 | 상위 0.1% 대 조용한 곳. 뉴런 24개, 판정자는 Claude 계열. `Qwen3-4B`와 Gemini로 되풀이해도 같은 방향 | Cell 03 |
| 설명은 token만 외운 표보다 더 안다 | 유지 | 상위 0.1%에서만. 그 아래 띠에서는 차이가 없다 | Cell 03 |
| 설명 점수가 0.5보다 높으면 그 단위는 특별하다 | 기각 | 무작위 방향의 설명도 그만큼 나온다 | Cell 04 |
| 뉴런은 무작위 방향보다 잘 설명된다 | 보류 | 뉴런 16개, 방향 12개. 차이의 구간이 0을 품는다 | Cell 04 |
| 설명대로 쓴 새 문장은 비슷한 문장보다 그 뉴런을 세게 켠다 | 유지 | 뉴런 16개. 켜진다고 한 문장의 절반은 조용하다 | Cell 05, 06 |
| 예문을 길게 보여 주면 설명이 나아진다 | 보류 | 앞 48 token과 240 token, 뉴런 16개 | Cell 05 |
| 설명이 말한 값을 넣으면 0을 넣는 것보다 원래 모델에 가깝다 | 유지 | `Qwen3-4B` 18층 뉴런 12개, 한 위치, fp32 | Cell 07 |
| 그것은 설명이 이 글을 알기 때문이다 | 보류 | 설명을 보지 않은 상수와 차이가 없다. 섞은 눈금보다는 낫다 | Cell 07 |
| 통제군을 모두 맞힌 판정자는 문맥을 읽는다 | 기각 | 이 권의 통제군. 이웃 한 token만 보는 규칙도 거의 다 맞힌다 | Cell 08 |
| 진짜 뉴런 16개는 한 가지 일만 하지 않는다 | 보류 | 통제군이 진짜 묶음과 닮지 않았고, 답이 옆에 놓인 묶음에 달려 있다 | Cell 08, 09 |
| 같은 묶음에 대한 판정은 옆에 놓인 묶음과 양식에 따라 바뀐다 | 유지 | 하나씩 바꾼 것은 `Qwen3-14B`. Gemini 판정자는 여러 조건이 함께 바뀌었다 | Cell 09 |
| (확장) 통제군을 섞어 계산한 kappa는 진짜 뉴런에 대한 일치를 말해 준다 | 기각 | `flash`와 `pro` | Cell 10 |
| (확장) 두 극을 섞은 예문은 역할의 수를 늘린다 | 보류 | 판정자 셋 중 하나에서만 뚜렷하고, 같은 극으로 바꾼 대조가 없다 | Cell 11 |
| 뉴런 하나의 하는 일은 몇 가지뿐이고 가장 큰 일이 69%다 | 문헌 | Tigges et al. 이 권에서는 재지 않았다 | |
""", title="주장 장부 (자기 판정을 적은 뒤에)")
B.md("holes-head", """
## 10. 구멍 장부

이 권이 건너뛴 것과, 지금 알아 둘 한 줄이다.
""")
B.read("holes", """
| 건너뛴 것 | 지금 알아 둘 한 줄 | 다시 나오는 곳 |
|---|---|---|
| 멀리 읽어야 하는 통제군 | 묶음 나 같은 통제군이 여럿 있어야 "문맥을 읽는다"를 판정할 수 있다. 진짜 묶음만큼 지저분한 통제군도 필요하다 | |
| 묶음마다 새 대화에서 묻기 | Gemini 판정자에게 하나씩 다시 물어야 §5의 답이 옆 묶음과 떨어진다 | |
| 약정을 고정했다는 증거 | §3의 문장은 재기 전에 적었다고 하지만, 약정 파일과 그 지문(hash)이 결과와 같은 커밋에 들어 있어 바깥에서 확인할 수 없다. 재기 전에 따로 커밋하면 된다 | ⑥ |
| 논문이 쓴 모사 점수 | 논문은 두 글 중 켜지는 쪽 고르기로 쟀다. AUROC와 같은 양이지만 문항을 고르는 법이 다르다 | |
| ①의 참/거짓 뉴런 | ①에서 cities를 가르던 활성은 대부분 이 권의 강 띠보다 훨씬 약하다. 이 권의 설명 점수를 그 뉴런들에 옮겨 쓸 수 없다 | |
| 짧은 문맥에서만 켜지는 뉴런 | 글의 첫머리에서만 세게 켜지는 뉴런(247번)이 있다. 문항에는 최대 32 token만 보여 주므로 판정자가 이것을 알 길이 없다 | |
| 같은 극으로 바꾼 대조 | §7의 원인을 가르려면 있어야 한다 | |
| 웹 문서 | 이 권의 글은 모두 위키다 | |
""", title="구멍 장부 (권을 마친 뒤에)")
B.md("end", """
기억할 것은 [카드 ④](workbooks/cards/04_card.md)에 있다. 완료 판정을 적은 뒤에 연다. 워크북의 답은 [답안 ④](workbooks/answers/04_answers.md)에 있다.
""")

if __name__ == "__main__":
    B.build()
