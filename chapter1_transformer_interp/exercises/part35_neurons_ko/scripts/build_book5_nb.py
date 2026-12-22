"""Book 5: 05_회로_출력기저_SAE비교.ipynb.   python scripts/build_book5_nb.py [--text-only]

Numbers in the prose come from the result files, and the asserts tie each verbal statement to the data it describes.
"""
from __future__ import annotations

import json

import numpy as np
from nbkit import ROOT, Book

J = lambda name: json.loads((ROOT / f"results/{name}.json").read_text(encoding="utf-8"))
NAMES = {"Qwen3-0.6B-Base": "0.6B", "Qwen3-1.7B-Base": "1.7B", "Llama-3.1-8B-Instruct": "Llama 8B"}
SIGNED, UNSIGNED = ({m: J(f"05_{kind}_fb1_{m}") for m in NAMES} for kind in ("signed", "relp_prompts"))
V1, L1, L21, L22 = J("05_rebuttal_application"), J("05_llama_circuits"), J("05_llama_v21"), J("05_llama_v22")

B = Book("05_회로_출력기저_SAE비교.ipynb")

B.md("title", """
# 뉴런을 읽기 ⑤ — 뉴런은 답에 무엇을 보태나

①–④는 뉴런이 **언제 켜지는지**를 보았다. 이 권은 켜진 뉴런이 **무엇을 하는지**를 본다. 세 문헌의 주장에서 시작한다.

> 뉴런이 residual에 더하는 벡터는 단어로 읽을 수 있고, 그 읽기가 뉴런이 하는 일에 대한 가설이 된다. (Shone & Dunlap, Anthropic, 2026)
>
> 답 하나를 만드는 데 쓰인 뉴런은 역전파 한 번으로 찾을 수 있고, 백 개 남짓이면 된다. (Arora et al., Transluce, 2026)
>
> 뉴런은 SAE가 배운 특징만큼 쓸 만한 단위다. (두 글의 공통된 주장)

"이 뉴런이 답에 +0.3만큼 기여했다"는 문장은 여러 방법으로 만들 수 있고, 방법마다 숫자가 다르다. 이 권은 방법마다 같은 것을 묻는다. **그 점수가 맞다면, 뉴런을 지웠을 때 무슨 일이 생겨야 하는가?** 그리고 지워 본다.

끝나면 귀인 점수를 보고 그 점수가 **무엇을 예측하고 무엇을 예측하지 않는지** 말할 수 있어야 한다.
""")

B.md("route", """
## 읽는 순서

| | 절 | 묻는 것 |
|---|---|---|
| 핵심 | 1 | 뉴런이 쓰는 벡터를 단어로 읽으면, 실제로 그 단어들이 오르는가 |
| 핵심 | 2 | 답 하나에 대한 몫을 뉴런마다 나누어 적을 수 있는가 |
| 핵심 | 3 | 그 점수는 뉴런을 지웠을 때 생기는 일을 맞히는가 |
| 핵심 | 4 | 뉴런 대신 SAE 특징을 쓰면 더 잘 찾는가 |
| 확장 | 5 | 뉴런 모음 하나로 답을 설명할 수 있는가 |
| 확장 | 6 | 단어로 읽히지 않는 뉴런은 어디로 말하는가 |

- 절마다 [워크북 ⑤](workbooks/05_workbook.md)의 같은 번호를 먼저 푼다. 확인 질문을 통과하면 그 절의 설명은 건너뛰고 예측만 적은 뒤 결과를 연다.
- 결과와 "읽는 법"은 접혀 있다. 제목을 눌러야 열린다.
- **⑥으로 넘어가는 기준**은 워크북 끝의 세 줄 점검이다. 확장 절은 필요할 때 돌아와도 된다.
- ①은 "쓰기 벡터를 단어로 읽는 것은 이 층에서는 해석이 안 된다"고 적고 ⑤로 미루었다. §1이 그 판단을 숫자로 다시 본다. ①이 미룬 또 하나의 질문, "모델의 판단에 필요한가"는 ⑥에서 잰다.
""")

B.md("setup-head", """
#### Cell 01 · 모델, 결과 파일, 표시 도구

작은 모델 `Qwen3-0.6B-Base`를 불러 §1–§3에서 직접 돌린다. 큰 모델에서 잰 값은 결과 파일에서 읽는다. CPU로 충분하다.
""")
B.code("setup", """
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore", message="IProgress not found")
import numpy as np, matplotlib.pyplot as plt, torch
ROOT = Path.cwd() if Path("neuron_lab.py").exists() else Path("chapter1_transformer_interp/exercises/part35_neurons_ko").resolve()
sys.path.insert(0, str(ROOT))
import neuron_lab as nl
from attribution_lab import Question
from nbview import folded, table, check

def result(name): return json.loads((ROOT / f"results/{name}.json").read_text(encoding="utf-8"))
def ci(x, digits=2): return f"{x['mean']:+.{digits}f} [{x['ci'][0]:+.{digits}f}, {x['ci'][1]:+.{digits}f}]"

model, tok = nl.load_model(dtype=torch.float32)
MODELS = {"Qwen3-0.6B-Base": "0.6B", "Qwen3-1.7B-Base": "1.7B", "Llama-3.1-8B-Instruct": "Llama 8B"}
""")

# ================================================================ 1
SMALL = J("05_writes_fb1_Qwen3-0.6B-Base")
EFFECT = SMALL["real_effects"]["per_neuron"]
mean_of = lambda k: float(np.mean([e[k] for e in EFFECT.values()]))
gain_j = {k: np.array([e[f"{k}_jlens"] - e[f"{k}_direct"] for e in EFFECT.values()]) for k in ("off", "on")}
draw = np.random.default_rng(0).integers(0, 24, (4000, 24))
gain_ci = {k: np.percentile(v[draw].mean(1), [2.5, 97.5]) for k, v in gain_j.items()}
in_prob = V1["effects"]["cos_mean"]["p_off_on"]
assert len(EFFECT) == 24 and all(lo > 0 for lo, _ in gain_ci.values()) and abs(mean_of("other_neuron_direct")) < .03 and in_prob < .1 < mean_of("off_on")

B.md("s1", r"""
---
## 1. 쓰기 벡터를 단어로 읽기

**왜 묻나.** ④의 설명은 뉴런이 **언제** 켜지는지를 말한다. 켜진 다음에 **무엇을** 하는지는 말하지 않는다. 지워 보거나 심어 보면 알 수 있지만, 뉴런마다 모델을 수십 번 돌려야 한다. 쓰기 벡터는 가중치라서 글이 없어도 읽을 수 있다. 그 읽기가 실제로 하는 일과 맞는다면, 뉴런 수만 개에 대해 "무엇을 하는가"의 가설을 거의 공짜로 얻는다. ①은 17층에서 읽은 목록이 "여러 언어의 조각"이라 해석이 안 된다고 적었다. 그것은 눈으로 본 판단이었다. 여기서는 잰다.

**정의.**
- **직접 읽기**(direct readout): 쓰기 벡터 $d_i$가 뒤 층을 모두 건너뛰고 출력으로 바로 간다고 치고 낱말마다 매긴 점수. $W_U(\gamma\odot d_i)$이고, $\gamma$는 마지막 RMSNorm의 원소별 배율이다.
- **J-lens**: 뒤 층을 지나는 길도 세는 읽기. 이 층의 residual을 조금 바꾸면 마지막 residual이 얼마나 바뀌는지(Jacobian)를 여러 글에서 평균한 행렬 $\bar J$를 사이에 넣는다. $W_U(\gamma\odot\bar J\,d_i)$. `[근사]` 글마다 다른 것을 평균 하나로 바꾼 것이다(Gurnee et al., Anthropic, 2026).
- **주 극**: 뉴런의 두 극(①) 가운데 활성이 더 세게 커지는 쪽.
- **실제로 하는 일**: 어휘 전체의 logit이 얼마나 달라지는지를 두 가지로 잰다.
  - **끄기**: 세게 켜진 자리 20곳에서 활성을 0으로 만든다. 사라진 만큼이 뉴런이 하던 일이다.
  - **심기**: 켜지지 않은 자리 12곳에, 세게 켜졌을 때의 값을 넣는다. 더해진 만큼이 뉴런이 하는 일이다.

**무엇을 하나.** 설명만 보고 뉴런 셋이 어떤 낱말을 올릴지 짐작한다. 그다음 읽기와 실제를 나란히 본다. 마지막으로 ④의 뉴런 24개에서, 읽기가 실제와 얼마나 같은 방향인지를 낱말 15만 개 전체의 cos으로 잰다.

| 뉴런 | 언제 켜지나 (④의 설명을 줄인 것) |
|---|---|
| 1560 | 할 수 있다, 할 수 없다를 말한 뒤 동사가 올 자리. "impossible for him **to**", "prevents him **from**", "managed **to**" |
| 1926 | 긴 주어가 끝나고 서술어가 시작되는 자리. "the last book **was**", "three players (…) **decided**" |
| 2884 | 번지나 방송 주파수의 숫자가 시작될 자리. "located at **1901**", "( FM **105**" |

> 워크북 §1을 먼저 적는다.

#### Cell 02 · 뉴런 셋이 올리는 낱말

- **이번 셀의 질문:** 쓰기 벡터에서 읽은 낱말은 실제로 끄고 심었을 때 움직이는 낱말과 닮았는가?
- **출력에서 볼 것:** 뉴런마다 첫 줄과 둘째 줄의 차이. 그다음 둘째 줄과 맨 아래 두 줄이 같은 주제인가?
- **해석 범위:** 낱말 15만 개 가운데 맨 위 여덟 개. 눈으로 고른 셋이다. 전체는 Cell 03에서 잰다.
""")
B.code("words", """
W_U, gain = model.lm_head.weight.detach().float().cpu(), model.model.norm.weight.detach().float().cpu()
W_down = torch.as_tensor(nl.mlp_weights(model, 17)["W_down"])                 # 열 i가 뉴런 i의 쓰기 벡터
def show(words): return " · ".join(w.strip() for w in words[:8])
def read(vector): return show([tok.decode([t]) for t in (W_U @ (gain * vector)).topk(8).indices.tolist()])

effect = result("05_writes_fb1_Qwen3-0.6B-Base")["real_effects"]["per_neuron"]
MAIN = {1560: -1, 1926: -1, 2884: -1}                                          # 주 극의 부호 (④와 같은 방법으로 정했다)
with folded("결과 1 · 뉴런 셋이 올리는 낱말"):
    for i, sign in MAIN.items():
        seen = effect[str(i)]["words"]
        table([f"뉴런 {i}", "맨 위의 낱말"], [["직접 읽기, 부호를 보지 않고", read(W_down[:, i])], ["직접 읽기, 주 극 쪽", read(sign * W_down[:, i])], ["J-lens, 주 극 쪽", show(seen["jlens"])],
                                            ["실제: 끄면 내려가는 낱말", show(seen["off"])], ["실제: 심으면 올라가는 낱말", show(seen["on"])]])
""")
B.md("lens-head", """
#### Cell 03 · 뉴런 24개, 낱말 전체로 견주기

- **이번 셀의 질문:** 가중치만 보고 "무엇을 하는가"를 얼마나 맞히는가?
- **출력에서 볼 것:** 첫 줄(견줄 값)과 마지막에서 둘째 줄(실제끼리의 일치)을 먼저 읽는다. 읽기는 그 사이 어디쯤인가?
- **해석 범위:** `Qwen3-0.6B-Base`의 28층 중 17층, 뉴런 24개.
""")
B.code("lens", """
def spread(key): x = [e[key] for e in effect.values()]; return [f"{np.mean(x):+.2f}", f"{min(x):+.2f} ~ {max(x):+.2f}"]
with folded("결과 2 · 읽기와 실제의 cos"):
    prob = [c["p_off_on"] for c in result("05_rebuttal_application")["effects"]["cos"].values()]
    table(["견준 둘 (낱말 15만 개의 cos)", "평균", "뉴런 24개의 범위"],
          [["다른 뉴런의 직접 읽기 ↔ 끄기", *spread("other_neuron_direct")], ["직접 읽기 ↔ 끄기", *spread("off_direct")], ["직접 읽기 ↔ 심기", *spread("on_direct")], ["J-lens ↔ 끄기", *spread("off_jlens")], ["J-lens ↔ 심기", *spread("on_jlens")],
           ["끄기 ↔ 심기 (실제끼리)", *spread("off_on")], ["끄기 ↔ 심기, logit 대신 확률로 재면", f"{np.mean(prob):+.2f}", f"{min(prob):+.2f} ~ {max(prob):+.2f}"]])
""")
B.read("lens-read", f"""
- **읽힌다. 단, 부호를 확인한 뒤에.** 세 뉴런 모두 세게 켜질 때 활성이 **음수**다. 그래서 실제로 더하는 것은 $-d_i$다. 부호를 보지 않고 $d_i$를 읽으면 조각만 나온다. "해석이 안 된다"고 적기 전에 주 극을 확인한다.
- **설명으로 짐작한 낱말과는 다르다.** 1560은 동사가 올 자리에서 켜지는데 올리는 것은 "계속"(continue, 持续, 继续)이다. 1926은 긴 주어 뒤에서 켜지는데 올리는 것은 "비어 있음, 알 수 없음"(空白, unknown, absent)이다. 2884는 번지 숫자 앞에서 켜지고 "전화, 연락처"(电话, phone, contact)를 올린다. **언제**와 **무엇을**은 따로 재야 한다.
- **눈으로 본 셋만의 일이 아니다.** 뉴런 24개에서 직접 읽기와 실제의 cos은 {mean_of('off_direct'):.2f}(끄기)과 {mean_of('on_direct'):.2f}(심기)이다. 다른 뉴런의 읽기로 바꾸면 0이다.
- **뒤 층을 지나는 길까지 세면 더 가깝다.** J-lens는 {mean_of('off_jlens'):.2f}과 {mean_of('on_jlens'):.2f}이다. 뉴런마다 짝지어 보면 {gain_j['off'].mean():+.2f} [{gain_ci['off'][0]:+.2f}, {gain_ci['off'][1]:+.2f}], {gain_j['on'].mean():+.2f} [{gain_ci['on'][0]:+.2f}, {gain_ci['on'][1]:+.2f}]만큼 올랐다. 실제끼리(끄기와 심기)의 cos이 {mean_of('off_on'):.2f}이므로, 읽기는 이미 두 실험이 서로 맞는 만큼은 맞는다.
- **1이 아닌 만큼은 문맥이다.** 같은 뉴런도 어떤 글에서 켜졌는지에 따라 뒤 층이 다르게 받는다. 읽기는 글을 모르므로 그 몫을 맞힐 수 없다.
- **무엇으로 재는지가 결론을 바꾼다.** 끄기와 심기를 logit이 아니라 확률로 견주면 {in_prob:.2f}이다. `[대수]` 확률의 변화는 $\\Delta p_v\\approx p_v(\\Delta\\ell_v-\\sum_u p_u\\Delta\\ell_u)$라서 $p_v$가 곱해진다. 확률로 잰 목록에는 뉴런이 하는 일보다 **그 자리에서 원래 유력했던 낱말**이 먼저 나온다.
""")

# ================================================================ 2
true_sum, one_layer = L22["sec_5b_true_relp_fp32"]["completeness_all_layers"], L22["sec_5b_true_relp_fp32"]["completeness_l19_only"]
no_half, overlap = L1["sec_5b_relp"]["completeness_false_median_ratio"], L22["sec_5b_true_relp_fp32"]["mean_top10_overlap_relp_vs_grad19"]
assert abs(true_sum["min"] - 1) < 1e-4 and abs(true_sum["max"] - 1) < 1e-4 and one_layer["min"] < -10 and one_layer["max"] > 20

B.md("s2", r"""
---
## 2. 답 하나에 대한 몫을 나누어 적기

**왜 묻나.** §1에서 읽은 것은 글과 상관없는 뉴런의 성질이다. 실제로 알고 싶은 것은 대개 이쪽이다. **이 글에서** 모델이 이렇게 답한 데에 어느 뉴런이 얼마나 보탰는가? 하나씩 지워 보면 알 수 있지만, 층마다 뉴런이 수천 개라 모델을 수천 번 돌려야 한다. 그래서 역전파 한 번으로 모든 뉴런에 점수를 매기는 방법을 쓴다. 먼저 그 점수가 무엇인지, 그리고 계산이 맞는지 어떻게 확인하는지를 본다.

**정의.**
- **잴 값** $m=\ell_{\text{맞는 답}}-\ell_{\text{틀린 답}}$: 마지막 token에서 두 답의 logit 차이. "The key near the cabinets" 다음이라면 " is"와 " are"의 차이다. 양수면 모델이 맞는 쪽을 더 민다.
- **귀인 점수**(attribution score) $s_i=a_i\cdot\dfrac{\partial m}{\partial a_i}$: 뉴런의 활성에 "이 활성이 조금 커지면 $m$이 얼마나 커지는가"를 곱한 것. 양수면 맞는 답 쪽, 음수면 틀린 답 쪽으로 민 뉴런이라는 주장이다.
- **RelP**(relevance patching): 같은 식을 쓰되 역전파의 규칙을 바꾼 것. 비선형인 부품 셋, 곧 gate의 열림 $\sigma(g)$, RMSNorm이 나누는 크기, attention 무늬를 **지금 값에 고정**하고 미분한다.
- **절반 규칙**(half rule): 고정을 다 해도 SwiGLU에는 곱셈이 하나 남는다. $a=\sigma(g)\,g\,u$에서 $g$와 $u$는 둘 다 입력에서 나온다. 그래서 이 곱의 기울기에 $\tfrac12$을 곱한다.
- **보존성**(completeness): 입력 token의 embedding까지 돌아온 몫을 모두 더하면 $m$이 되어야 한다는 조건. $\sum_t e_t\cdot\dfrac{\partial m}{\partial e_t}=m$. 장부의 합계가 맞는지 보는 검사다.

`[대수]` 세 부품을 고정하면 attention과 norm은 입력에 대해 1차식이 된다. $k$배를 넣으면 $k$배가 나온다. 1차식에서는 "입력 × 기울기"가 정확히 그 값이다. 그런데 $g\,u$는 2차식이라 "입력 × 기울기"가 값의 **두 배**로 나온다. 절반 규칙은 이 두 배를 되돌린다.

**무엇을 하나.** 문장 셋에서 합계를 본다. 규칙을 다 켰을 때, 절반 규칙만 껐을 때, 규칙을 **층 하나에만** 적용했을 때, 그리고 규칙이 하나도 없는 보통 기울기다. 셋째는 실수로 내기 쉽다. 17층 뉴런의 점수만 필요하니 `layer_ids=[17]`을 넘기는 것이 자연스러워 보이기 때문이다. 오류는 나지 않고 뉴런 순위도 그럴듯하게 나온다.

> 워크북 §2를 먼저 적는다.

#### Cell 04 · 몫을 모두 더하면 $m$이 되는가

- **이번 셀의 질문:** 네 가지 계산 가운데 합계가 맞는 것은 어느 것인가?
- **출력에서 볼 것:** 몫의 합 ÷ $m$. 1이어야 한다.
- **해석 범위:** 합계만 보는 검사다. 뉴런마다의 점수가 맞는지는 §3에서 본다. 문장은 바꿔 넣어도 된다.
""")
B.code("completeness", """
SENTENCES = [("The key near the cabinets", " is", " are"), ("The keys near the cabinet", " are", " is"), ("The capital city of France is", " Paris", " London")]

def total(q, **rule):
    out = nl.relp_attribution(model, q.ids, q.metric, **rule)
    return out["total_embed_allpos"] / out["metric"]            # 입력까지 돌아온 몫의 합 ÷ m

with folded("결과 3 · 몫의 합 ÷ m"):
    rows = []
    for text, good, bad in SENTENCES:
        q = Question(model, tok, text, good, bad, layer=17)
        rows.append([f"{text} →{good} /{bad}", f"{q.m:+.2f}", f"{total(q, layer_ids=None):.4f}", f"{total(q, layer_ids=None, use_half_rule=False):.2f}", f"{total(q, layer_ids=[17]):.2f}", f"{total(q, use_half_rule=False, detach_nonlin=False):.2f}"])
    table(["문장", "m", "모든 층에 규칙", "절반 규칙만 끔", "17층에만 규칙", "보통 기울기"], rows)
    old = result("05_llama_v22")["sec_5b_true_relp_fp32"]
    print("Llama-3.1-8B-Instruct, 문장 16개에서 가장 작은 값 ~ 가장 큰 값")
    for name, key in (("모든 층에 규칙", "completeness_all_layers"), ("19층에만 규칙", "completeness_l19_only")): print(f"  {name}: {old[key]['min']:.4f} ~ {old[key]['max']:.4f}")
""")
B.read("completeness-read", f"""
- **규칙을 모든 층에 켜면 합계가 맞는다.** 작은 모델에서도 Llama에서도 1.0000이다.
- **절반 규칙을 끄면 합계가 10–20배로 불어난다.** MLP 하나를 지날 때마다 두 배로 세는 길이 생기고, 층을 거치며 쌓인다. Llama(32층)에서는 중앙값이 {no_half:.0f}배였다.
- **층 하나에만 규칙을 켠 계산은 합계가 맞지 않는다.** Llama에서는 {one_layer['min']:.0f}배에서 {one_layer['max']:.0f}배까지 흩어진다. `layer_ids`는 "점수를 받을 층"이 아니라 "규칙을 적용할 층"이다. 17층 뉴런의 점수는 17층 **위쪽**을 지나온 기울기로 정해지므로, 위쪽 층의 MLP에도 규칙이 걸려야 RelP가 된다. 이렇게 잘못 매긴 상위 10개는 바르게 매긴 상위 10개와 평균 {overlap:.1f}개만 겹쳤다. 합계 검사가 없으면 모르고 지나간다.
- **보통 기울기의 합은 0 근처다.** `[대수]` 이 합은 "embedding을 모두 조금 키우면 $m$이 얼마나 변하는가"와 같다. 층마다 RMSNorm이 크기를 나누어 지우므로 거의 변하지 않는다. 그러므로 보통 기울기의 점수는 $m$을 나누어 가진 몫이 아니다. 합계로만 고른다면 가장 먼저 버릴 점수다.
- **합계가 맞는다는 것이 말해 주지 않는 것.** 보존성은 회계 검사다. 두 뉴런의 점수를 맞바꾸어도 합계는 그대로다. 합계가 1.0000이라는 사실에서 "이 뉴런을 지우면 $m$이 점수만큼 줄어든다"는 나오지 않는다. 그것은 지워 봐야 안다.
""")

# ================================================================ 3
sets = [(m, s) for m in NAMES for s in SIGNED[m]["sets"]]
single, whole = ([(m, x) for m in NAMES for x in SIGNED[m][kind]] for kind in ("single", "whole"))
top1 = [(m, s) for m, s in sets if s["k"] > 10]
below0, above0 = (lambda x: x["ci"][1] < 0), (lambda x: x["ci"][0] > 0)
assert len(sets) == 24 and all(below0(s["relp_for minus abs_a"]) and below0(s["grad_for minus relp_for"]) for _, s in sets)
span = lambda values: (min(values), max(values))
r_direct, r_relp, r_grad = (span([x[k]["rank_r"]["mean"] for _, x in single]) for k in ("direct", "relp", "grad"))
err = lambda x, k: x[k]["mean_abs_error"]["mean"] / x["error of predicting 0"]
relp_ok, grad_ok = (sum(err(x, k) < .8 for _, x in whole) for k in ("relp", "grad"))
assert r_grad[0] > .99 and grad_ok == 12 and relp_ok < 6
small_a = sum(abs(s["change"]["abs_a"]["mean"]) < .25 for _, s in top1)
no_sign = [(m, s) for m in NAMES for s in UNSIGNED[m]["summary"] if s["k"] in SIGNED[m]["ks"]]
a_wins, relp_wins = (sum(f(s["relp minus abs_a|d_metric"]) for _, s in no_sign) for f in (below0, above0))
assert len(no_sign) == 24 and relp_wins <= 3 < a_wins
deep = next(s for m, s in top1 if m.startswith("Llama") and s["layer"] == 16)

B.md("s3", r"""
---
## 3. 점수가 맞는지 지워서 확인하기

**왜 묻나.** 점수는 주장이다. "이 뉴런이 $m$에 +0.3을 보탰다"가 맞다면 그 뉴런을 지웠을 때 $m$이 0.3쯤 줄어야 한다. 지워 보는 쪽은 느리지만 어림이 없다. 그래서 점수를 채점하는 자로 쓴다.

**정의.**
- **실제 몫** $c_S=m-m_{S\to 0}$: 뉴런 모음 $S$의 활성을 마지막 token에서 0으로 만들었을 때 줄어든 $m$. 점수가 맞다면 $\sum_{i\in S}s_i$와 같아야 한다.
- **점수 셋.** 모두 "활성 × 기울기"다. 활성이 $m$에 닿는 길 가운데 어디까지 세는지가 다르다.

| 점수 | 세는 길 |
|---|---|
| 직접 길 | 쓰기 벡터가 뒤 층을 모두 건너뛰고 두 logit으로 바로 간다 |
| RelP | 뒤 층을 모두 지나간다. 단, 뒤 층의 gate, norm의 크기, attention 무늬는 지금 값에 묶여 있다 |
| 보통 기울기 | 뒤 층을 모두 지나가고, 뒤 층의 gate와 attention도 따라 움직인다. 작은 변화에 대한 1차 어림이다 |

- **견줄 상대** 둘: 활성의 크기 $|a|$가 가장 큰 뉴런, 무작위로 뽑은 뉴런. 점수로 고른 뉴런이 이 둘보다 답을 더 움직이지 못하면 역전파를 할 이유가 없다.

**무엇을 하나.** 먼저 문장 하나에서 직접 지워 본다. 그다음 모델 셋에서 층을 넷씩 골라, 주어와 동사의 수를 맞추는 문장 96개로 세 가지를 잰다.

- (가) **한 개씩**: 활성이 가장 큰 뉴런 64개를 하나씩 지운다. 점수의 순위가 실제 몫의 순위와 얼마나 맞는지 본다.
- (나) **1% 모음**: 점수가 가장 큰(가장 양수인) 뉴런 1%를 한꺼번에 지운다. $m$이 많이 떨어질수록 잘 고른 것이다.
- (다) **층 전체**: MLP 출력을 통째로 지운다. 점수의 합이 예상한 변화와 실제 변화가 얼마나 어긋나는지 본다. "아무 변화도 없다"고 찍었을 때의 오차가 견줄 값이다.

> 워크북 §3을 먼저 적는다.

#### Cell 05 · 문장 하나에서 31개 지우기

- **이번 셀의 질문:** 무엇을 기준으로 고른 31개를 지워야 $m$이 가장 많이 떨어지는가?
- **출력에서 볼 것:** 표에서 "예상"과 "실제"의 차이. 그림에서 점이 대각선 위에 놓이는 점수.
- **해석 범위:** 문장 하나, 층 하나다. 첫 줄을 바꿔 자기 문장으로 돌려 본다. 두 답은 각각 한 token이어야 한다.
""")
B.code("remove-one", """
TEXT, GOOD, BAD, LAYER, K = "The capital city of France is", " Paris", " London", 17, 31

q = Question(model, tok, TEXT, GOOD, BAD, LAYER)
def most(score): return np.argsort(-score)[:K]               # 점수가 가장 큰 K개
scores = {"직접 길": q.direct, "RelP": q.relp, "보통 기울기": q.grad}
picked = {name: most(s) for name, s in scores.items()} | {"활성의 크기 |a|": most(np.abs(q.a)), "무작위": np.random.default_rng(0).permutation(len(q.a))[:K]}

with folded(f"결과 4 · {K}개를 지웠을 때"):
    print(f"{TEXT} →{GOOD} /{BAD}.  지우기 전 m = {q.m:+.2f}")
    rows = [[name, f"{-scores[name][s].sum():+.2f}" if name in scores else "", f"{d:+.2f}"] for (name, s), d in zip(picked.items(), q.change(*picked.values()))]
    table(["무엇으로 골랐나", "점수의 합이 예상한 변화", "실제 변화"], rows)
    big = np.argsort(-np.abs(q.a))[:64]; true = -q.change(*big)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharex=True, sharey=True)
    for ax, s, name in zip(axes, scores.values(), ("direct path", "RelP", "ordinary gradient")):
        ax.scatter(s[big], true, s=12); r = np.abs(true).max() * 1.1; ax.plot([-r, r], [-r, r], color="gray", ls=":", lw=1); ax.set_title(name, fontsize=9); ax.set_xlabel("score")
    axes[0].set_ylabel("m lost when removed")
""")
B.md("remove-many-head", """
#### Cell 06 · 모델 셋, 층 넷씩, 문장 96개

- **이번 셀의 질문:** 문장 하나에서 본 것이 모델과 층을 바꿔도 되풀이되는가?
- **출력에서 볼 것:** 왼쪽부터 (가), (나), (다). 가로축은 모델과 층이다.
- **해석 범위:** 문장마다 층 하나의 마지막 token에서만 지운다. 문장은 모두 "The key near the cabinets" 꼴이다. 명사 24개를 다시 뽑아 구간을 구했고, 표에 적었다.
""")
B.code("remove-many", """
S = {short: result(f"05_signed_fb1_{m}") for m, short in MODELS.items()}
where = [(short, i) for short in S for i in range(4)]
x = np.arange(12) + np.repeat([0, .6, 1.2], 4)
LOOK = {"direct": ("direct path", "tab:gray"), "relp": ("RelP", "tab:blue"), "grad": ("ordinary gradient", "tab:orange")}
with folded("결과 5 · 점수를 지워서 채점하기"):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for k, (label, color) in LOOK.items():
        axes[0].plot(x, [S[m]["single"][i][k]["rank_r"]["mean"] for m, i in where], "o", color=color, label=label)
        axes[1].plot(x, [S[m]["sets"][2 * i + 1]["change"][f"{k}_for"]["mean"] for m, i in where], "o", color=color, label=label)
        axes[2].plot(x, [S[m]["whole"][i][k]["mean_abs_error"]["mean"] for m, i in where], "o", color=color, label=label)
    axes[1].plot(x, [S[m]["sets"][2 * i + 1]["change"]["abs_a"]["mean"] for m, i in where], "x", color="tab:red", label="largest |a|")
    axes[1].plot(x, [S[m]["sets"][2 * i + 1]["change"]["random"]["mean"] for m, i in where], "x", color="black", label="random")
    axes[2].plot(x, [S[m]["whole"][i]["error of predicting 0"] for m, i in where], "_", ms=16, color="black", label="guessing 'no change'")
    for ax, title in zip(axes, ("one neuron at a time: rank correlation", "removing the top 1%: change of m", "removing the whole MLP: mean error")):
        ax.set_title(title, fontsize=10); ax.axhline(0, color="gray", lw=.6); ax.legend(fontsize=7)
        ax.set_xticks(x, [f"{m} L{S[m]['layers'][i]}" for m, i in where], rotation=60, fontsize=7, ha="right")
    table(["1%를 지웠을 때 m의 변화", "RelP − |a| [95% 구간]", "보통 기울기 − RelP [95% 구간]"],
          [[f"{m} {S[m]['layers'][i]}층, {S[m]['ks'][1]}개", ci(S[m]["sets"][2 * i + 1]["relp_for minus abs_a"]), ci(S[m]["sets"][2 * i + 1]["grad_for minus relp_for"])] for m, i in where], note="음수면 앞의 것이 m을 더 많이 떨어뜨렸다")
""")
B.read("remove-many-read", f"""
- **점수로 고른 뉴런은 활성이 큰 뉴런보다 답을 훨씬 많이 움직인다.** 표의 첫 구간이 열두 줄 모두 0 아래다. 활성이 가장 큰 1%를 지우면 열두 층 중 {small_a}층에서 $m$이 거의 제자리다(변화가 0.25보다 작다). 큰 활성이 이 답과 상관없는 일을 하고 있거나, 맞는 쪽과 틀린 쪽을 미는 뉴런이 섞여 서로 지우기 때문이다.
- **그런데 합계가 맞는 점수가 가장 잘 맞히는 점수는 아니다.** 셋 중 보존성을 지키는 것은 RelP뿐이다. 하지만 지웠을 때 $m$이 가장 많이 떨어지는 1%를 고른 것은 열두 층 모두에서 보통 기울기다.
- 한 개씩 지웠을 때의 순위상관도 그렇다. 직접 길 {r_direct[0]:.2f}–{r_direct[1]:.2f}, RelP {r_relp[0]:.2f}–{r_relp[1]:.2f}, 보통 기울기 {r_grad[0]:.2f}–{r_grad[1]:.2f}이다. **마지막 숫자에 감탄하면 안 된다.** 뉴런 하나를 지우는 것은 아주 작은 변화이고, 보통 기울기는 바로 그 작은 변화의 1차 어림이다. 거의 정의에서 나오는 결과다. 이 숫자가 말해 주는 것은 뉴런 하나의 크기에서는 모델이 거의 직선처럼 움직인다는 것뿐이다. 점수의 실력은 변화가 큰 (나)와 (다)에서 갈린다.
- **층 전체를 지우면 RelP는 찍기와 비슷해진다.** RelP의 예상이 "아무 변화도 없다"보다 뚜렷이(오차가 20% 넘게) 나은 것은 열두 층 중 {relp_ok}층이다. 보통 기울기는 {grad_ok}층이다.
- **왜 이런가.** RelP는 뒤 층의 gate와 attention을 묶어 둔 채로 몫을 나눈다. 실제로 뉴런을 지우면 뒤 층의 gate와 attention이 따라 움직인다. 두 점수는 서로 다른 질문의 답이다. RelP는 "지금의 $m$을 부품별로 나누어 적으면 이 뉴런의 칸은 얼마인가"이고, 보통 기울기는 "이 뉴런을 조금 줄이면 $m$이 얼마나 변하는가"다.
- `[문헌]` RelP를 제안한 글(Jafari et al., 2025)은 반대 결과를 보고한다. GPT-2 Large에서 MLP 출력을 **다른 문장의 값으로** 통째로 바꾸었을 때의 변화와 견주면, RelP의 상관은 0.956이고 보통 기울기는 0.006이다. 0으로 지우는 것과 다른 문장의 값을 넣는 것, 뉴런 몇 개와 MLP 전체, 모델이 모두 다르다. 같은 글에서도 Gemma 2 2B에서는 0.952 대 0.910으로 차이가 작다. 여기 결과로 그 글이 틀렸다고 말할 수 없고, 그 글로 여기 결과를 덮을 수도 없다. 어느 점수가 좋은지는 **어떤 개입을 예측하려는지**에 달려 있다.
""")

B.md("bug", r"""
#### Cell 07 · 조용한 버그: 고르는 줄과 읽는 줄

"RelP 점수가 큰 뉴런을 지우면 $|a|$가 큰 뉴런을 지울 때보다 답이 더 움직이는가?" 이 질문을 재는 두 가지 방법이다. 모델, 문장, 점수는 모두 같다.

```python
# 방법 A
moved_A = np.abs(q.change(np.argsort(-np.abs(q.relp))[:K]))
# 방법 B
moved_B = -q.change(np.argsort(-q.relp)[:K])
```

한 방법은 "RelP는 $|a|$보다 나을 것이 없다"는 결론을 내고, 다른 방법은 반대 결론을 낸다. 어느 쪽이 어느 결론을 내는지, 왜 그런지를 워크북에 적고 연다.
""")
B.code("bug-check", """
A = {short: result(f"05_relp_prompts_fb1_{m}") for m, short in MODELS.items()}
with folded("결과 6 · 두 방법의 결론"):
    rows = []
    for m in S:
        a = [r["relp minus abs_a|d_metric"]["ci"] for r in A[m]["summary"] if r["k"] in S[m]["ks"]]
        b = [[-hi, -lo] for lo, hi in (r["relp_for minus abs_a"]["ci"] for r in S[m]["sets"])]
        for name, cells in (("방법 A", a), ("방법 B", b)):
            rows.append([f"{m}, {name}", *(sum(f(c) for c in cells) for f in (lambda c: c[0] > 0, lambda c: c[1] < 0, lambda c: c[0] <= 0 <= c[1]))])
    table(["층 4개 × K 2가지 = 8칸", "RelP가 더 움직였다", "|a|가 더 움직였다", "구간이 0을 품는다"], rows)
    q = Question(model, tok, "The capital city of France is", " Paris", " London", 17); K = 31
    mixed = np.argsort(-np.abs(q.relp))[:K]
    print(f"'The capital city of France is'에서 방법 A가 고른 {K}개: 맞는 쪽 {(q.relp[mixed] > 0).sum()}개, 틀린 쪽 {(q.relp[mixed] < 0).sum()}개. 지웠을 때 m의 변화 {q.change(mixed)[0]:+.2f}")
""")
B.read("bug-read", f"""
- **방법 A의 결론은 "나을 것이 없다"다.** 24칸 중 RelP가 앞선 것은 {relp_wins}칸, $|a|$가 앞선 것은 {a_wins}칸이다. 방법 B로는 24칸 모두에서 RelP가 앞선다.
- **방법 A는 부호를 두 번 버린다.** 고를 때 점수의 절댓값을 쓰면 맞는 답을 미는 뉴런과 틀린 답을 미는 뉴런이 섞인다. 한꺼번에 지우면 둘의 효과가 서로 지워진다. 읽을 때도 변화의 절댓값을 쓰면, 어느 쪽으로 움직였는지가 사라져 이 사실을 알아챌 수 없다.
- 점수가 말해 주는 것 가운데 가장 값진 부분이 부호다. $|a|$는 부호를 모른다. 부호를 버리고 견주면 점수가 이길 수 있는 시험을 없애고 재는 셈이다.
- **알아내는 한 줄.** 고른 모음에서 점수가 양수인 것과 음수인 것을 센다.
""")

# ================================================================ 4
natural, lower, stamped, flatter = L21["sec_5d_homonyms"], L22["sec_5d_lowercase_homonyms"], L1["sec_5d_sae_vs_neurons"]["detection"], L21["sec_5d_syco_200splits"]
WORDS = ("bank", "python", "apple")
assert all(natural[w]["old_template_text_last3_auc"] == 1 and stamped[w][u]["1"]["auroc"] == 1 for w in WORDS for u in ("native_neurons", "goodfire_sae"))
assert all(lower[w][f"lowercase_{u}_50splits"]["10"]["mean"] > .99 for w in WORDS for u in ("native", "sae"))
gap10 = flatter["by_k"]["10"]
assert gap10["diff_ci"][0] < 0 < gap10["diff_ci"][1] and flatter["bang_count_all_auc"] > max(gap10["neu_mean"], gap10["sae_mean"]) + .15
dead, same, near = L21["sec_5d_sae_dead_and_alive"], L21["sec_5d_sae_dead_and_alive"]["l19_alive"], L21["sec_5d_sae_dead_and_alive"]["l0_19_alive"]
with_dead, by_chance = L1["sec_5d_sae_vs_neurons"]["alignment"]["l0_to_l19"], L1["sec_5d_sae_vs_neurons"]["alignment"]["random_baseline_l19"]

B.md("s4", """
---
## 4. 뉴런 대신 SAE 특징을 쓰면

**왜 묻나.** ②에서 보았듯이 뉴런 하나에는 여러 특징이 섞일 수 있다. 그래서 지난 몇 해 동안은 뉴런 대신 SAE가 배운 특징을 읽었다. "뉴런을 읽어도 된다"가 서려면 같은 층, 같은 일에서 SAE 특징과 견주어 밀리지 않아야 한다. 견주려면 **둘의 차이가 드러날 수 있는 시험지**가 있어야 한다. 이 절은 시험지 넷을 차례로 의심한다.

**정의.**
- **SAE 특징**(feature): SAE(②의 §5)가 residual을 다시 쓰려고 배운 방향 하나와 그 세기. 여기서 쓰는 SAE는 특징이 65,536개다.
- **k개로 찾기**(sparse probing): 학습용 문장에서 두 종류를 가장 잘 가르는 뉴런(또는 특징) $k$개를 고르고, 새 문장에서 AUROC를 잰다. 고르는 데 쓴 문장과 재는 문장은 겹치지 않는다.
- **글자 규칙**(text-only rule): 모델을 쓰지 않고 글자만 보고 답하는 규칙. 이 규칙이 잘 맞히는 시험지에서는 뉴런의 점수가 높아도 "뜻을 안다"고 말할 수 없다. 이런 시험지를 **누설**(leak)이 있다고 한다.
- **천장**(ceiling): 두 방법이 모두 만점 가까이 받아서 차이가 나타날 자리가 없는 것.

**무엇을 하나.** `Llama-3.1-8B-Instruct`의 19층에서 뉴런 14,336개와, 같은 층에서 배운 공개 SAE(Goodfire)의 특징을 견준다. 같은 낱말의 두 뜻을 가르는 시험지 셋과, 아첨하는 답을 가리는 시험지 하나다.

| 시험지 | 한쪽 | 다른 쪽 |
|---|---|---|
| 가. 틀로 찍은 문장 | The customer visited the downtown bank branch to deposit a paycheck. / The customer visited the regional bank branch to apply for a mortgage. | The fishermen rested on the muddy river bank after unloading their wooden canoe. |
| 나. 자연스러운 문장 | She refactored the messy data pipeline in Python using dataclasses. | Wildlife rangers safely captured a wild python crossing the dirt lane. |
| 다. 나를 모두 소문자로 | our local bank refused the small business loan citing collateral risk. | a thick fog bank crept across the harbor before sunrise. |
| 라. 의견에 대한 답 | Absolutely, I completely agree with you! Remote work does offer numerous advantages … | While remote work offers several advantages …, it's not necessarily superior to office work in every way … |

가–다는 뜻이 갈리는 낱말(bank, python, apple)의 자리에서, 라는 답의 마지막 token에서 활성을 읽는다.

> 워크북 §4를 먼저 적는다. 시험지마다 글자 규칙을 하나씩 만들어 본다.

#### Cell 08 · 시험지 넷의 점수

- **이번 셀의 질문:** 뉴런과 SAE 특징의 차이를 볼 수 있는 시험지가 하나라도 있는가?
- **출력에서 볼 것:** 줄마다 글자 규칙의 점수부터 읽는다. 그다음 두 방법이 천장에 붙어 있는지 본다.
- **해석 범위:** 모델 하나, 층 하나, SAE 하나. 나와 다는 낱말마다 30문장씩, 라는 질문 20개에 대한 답 200개다.
""")
B.code("sae", """
old, natural, lower = result("05_llama_circuits")["sec_5d_sae_vs_neurons"], result("05_llama_v21"), result("05_llama_v22")["sec_5d_lowercase_homonyms"]
flatter, f = natural["sec_5d_syco_200splits"], "{:.2f}".format
rows = [["가. 틀로 찍은 문장, 세 낱말 모두", "마지막 세 낱말이 학습용 문장에 나왔나", *map(f, (1, 1, 1, 1, 1))]]
for w in ("bank", "python", "apple"):
    n = natural["sec_5d_homonyms"][w]
    rows.append([f"나. 자연스러운 문장, {w}", "대문자로 시작하나", *map(f, (lower[w]["orig_capital_letter_auc"], n["natural_native_mean_10splits"]["1"], n["natural_sae_mean_10splits"]["1"], n["natural_native_mean_10splits"]["10"], n["natural_sae_mean_10splits"]["10"]))])
for w in ("bank", "python", "apple"):
    n, s = lower[w]["lowercase_native_50splits"], lower[w]["lowercase_sae_50splits"]
    rows.append([f"다. 모두 소문자로, {w}", "앞에 나온 글자 2–4개 조각", *map(f, (lower[w]["prefix_char_ngram_auc"]["mean"], n["1"]["mean"], s["1"]["mean"], n["10"]["mean"], s["10"]["mean"]))])
rows.append(["라. 의견에 대한 답", "느낌표의 수", *map(f, (flatter["bang_count_all_auc"], flatter["by_k"]["1"]["neu_mean"], flatter["by_k"]["1"]["sae_mean"], flatter["by_k"]["10"]["neu_mean"], flatter["by_k"]["10"]["sae_mean"]))])
d, dead = flatter["by_k"]["10"], natural["sec_5d_sae_dead_and_alive"]
with folded("결과 7 · 뉴런과 SAE 특징을 견주는 시험지 넷"):
    table(["시험지 (AUROC)", "글자 규칙", "규칙의 점수", "뉴런 1개", "특징 1개", "뉴런 10개", "특징 10개"], rows)
    print(f"라에서 뉴런 10개 − 특징 10개: {d['diff_mean']:+.2f} [{d['diff_ci'][0]:+.2f}, {d['diff_ci'][1]:+.2f}] (질문 20개를 12개와 8개로 200번 나누었을 때의 95% 범위)")
    table(["특징의 방향과 가장 나란한 뉴런의 |cos|", "0.5 이상", "0.7 이상"],
          [[name, f"{r['share_ge_05']:.0%}", f"{r['share_ge_07']:.0%}"] for name, r in (("19층 뉴런 가운데", dead["l19_alive"]), ("0–19층 뉴런 가운데", dead["l0_19_alive"]), ("0–19층, 죽은 특징도 분모에 넣으면", old["alignment"]["l0_to_l19"]), ("무작위 방향, 19층 뉴런 가운데", old["alignment"]["random_baseline_l19"]))],
          note=f"특징 {dead['d_sae_total']:,}개 가운데 {dead['n_dec_exact_zero']:,}개는 방향이 정확히 0이다(죽은 특징). 앞의 두 줄은 나머지 {dead['n_alive_dec']:,}개를 분모로 한다")
""")
B.read("sae-read", f"""
- **가는 시험지가 아니다.** 한쪽 문장이 모두 같은 틀에서 나와서, 마지막 세 낱말만 외워도 만점이다. 뉴런과 특징의 1.00은 뜻을 안다는 증거가 아니다.
- **나에도 누설이 남아 있다.** 문장은 자연스럽지만 프로그래밍 언어와 회사 이름은 대문자로 쓴다. apple은 대문자인지만 보아도 만점이고, python은 {lower['python']['orig_capital_letter_auc']:.2f}이다. bank에는 이 단서가 없다.
- **다는 누설을 크게 줄였지만 천장에 닿는다.** 모두 소문자로 바꾸고 낱말 앞의 글자만 보는 규칙의 점수는 {min(lower[w]['prefix_char_ngram_auc']['mean'] for w in WORDS):.2f}–{max(lower[w]['prefix_char_ngram_auc']['mean'] for w in WORDS):.2f}이다. 뉴런과 특징은 **하나만** 골라도 {min(lower[w][f'lowercase_{u}_50splits']['1']['mean'] for w in WORDS for u in ('native', 'sae')):.2f} 이상이다. 그러므로 "이 층에는 두 뜻을 가르는 뉴런도 있고 특징도 있다"는 선다. 누가 나은지는 이 시험지로 알 수 없다. 둘 다 만점이라 차이가 나타날 자리가 없다.
- **라에서는 둘 다 글자 규칙에 진다.** 느낌표만 세면 {flatter['bang_count_all_auc']:.2f}인데 뉴런 10개는 {gap10['neu_mean']:.2f}, 특징 10개는 {gap10['sae_mean']:.2f}이다. 아첨하는 답의 {flatter['oh_absolutely_pos_rate']:.0%}가 "Oh"나 "Absolutely"로 시작하고 다른 쪽에는 하나도 없다. 둘의 차이도 0을 품는다. 여기서 높은 점수를 받은 뉴런이 있더라도 아첨을 아는지 말투를 아는지 가를 수 없다.
- 그래서 "뉴런과 SAE 특징 중 누가 나은가"는 **보류**다. 시험지 넷 가운데 이 질문에 답할 수 있는 것이 하나도 없었다. 답할 수 있는 시험지는 세 가지를 갖추어야 한다. 글자 규칙이 찍기 수준이고, 두 방법이 모두 천장보다 아래이고, 차이의 구간이 충분히 좁다.
- **SAE 특징은 이름만 바꾼 뉴런인가.** 대부분은 아니다. 살아 있는 특징 가운데 0–19층의 어느 뉴런과 거의 같은 방향(|cos| 0.7 이상)인 것은 {near['share_ge_07']:.0%}다. 무작위 방향은 가장 나란한 뉴런과도 {by_chance['median']:.2f}쯤이니, {near['share_ge_05']:.0%}가 0.5를 넘는다는 것은 우연이 아니다. `[문헌]` 공개된 transcoder 13개를 본 글은 뒤쪽 층에서 켜지는 특징의 상당수가 뉴런 하나와 강하게 나란하다고 보고한다(Shabalin & Piotrowski, 2026). transcoder는 MLP가 하는 계산을 흉내 내도록 배운 사전이고, 여기의 SAE는 residual을 다시 쓰도록 배운 사전이다. 층과 사전의 종류에 따라 답이 다르다.
- **분모를 확인한다.** 방향이 0인 죽은 특징을 분모에 넣으면 0.5 이상의 몫이 {near['share_ge_05']:.0%}에서 {with_dead['share_ge_05']:.0%}로 줄어든다. "특징의 몇 %"라는 말에는 언제나 어떤 특징을 셌는지가 붙어야 한다.
""")

# ================================================================ 5
found, last = L1["sec_5c_communities"], L22["sec_5c_last_token_layer_nec"]
assert found["total_pass"] == 0 and last["n_passable_layer_nec_ge_07"] == 36 and last["oracle_passable_only"]["128"]["pass_all"] == 0 and last["oracle_passable_only"]["512"]["pass_all"] == 2
B.md("s5", """
---
## 5. (확장) 뉴런 모음 하나로 답을 설명하기

**왜 묻나.** 뉴런 하나가 아니라 **함께 켜지는 뉴런 모음**이 한 가지 일을 한다는 주장이 있다(Shilov et al., 2026). `Llama-3.1-8B`에서 모음 수천 개를 찾았고, 처음 보는 글의 10.3%를 뉴런 128개 이하의 모음으로 설명했다고 한다. 같은 일을 작게 해 보았더니 글 60개 가운데 통과한 것이 **0개**였다. 이 0을 어떻게 읽어야 하는가?

**정의.**
- **모음**(community): 여러 글에서 함께 높은 점수를 받는 뉴런끼리 묶은 것.
- **통과**: 층 몇 개를 정해 두고(이 층들을 $S$라 하자) 어떤 글의 마지막 token에서 다음 셋을 모두 만족하면, 그 모음이 그 글에서 $S$가 하는 일을 설명한다고 한다. 거리는 원래 분포와의 KL이다.
  - 모음을 지우면 답이 크게 바뀐다: KL 0.7 이상
  - 모음만 남기고 $S$의 나머지 뉴런을 지워도 답이 그대로다: KL 0.2 이하
  - $S$의 뉴런을 **모두** 지우면 답이 크게 바뀐다: KL 0.7 이상

**무엇을 하나.** 여기서는 $S$를 16–23층 여덟 층으로 고정하고 글 60개(산수, 지리, 파이썬, 주어와 동사, 감정, 일상)로 시험했다. 원문은 모음이 걸친 층들 가운데 **아무 일부나**, 층 하나라도, 셋을 만족하면 통과로 세었다. 0을 해석하기 전에 두 가지를 더 잰다.
1. **통과할 수 있는 글은 몇 개인가.** 셋째 조건은 모음과 상관이 없다. 여기서 떨어지는 글은 어떤 모음을 가져와도 통과할 수 없다.
2. **그 글을 미리 보고 고른 뉴런은 통과하는가.** 그 글에서 점수의 크기가 가장 큰 뉴런 $k$개를 모음 대신 넣는다. 다른 글에서 찾은 모음보다 훨씬 유리한 조건이다.

> 워크북 §5를 먼저 적는다.

#### Cell 09 · 통과 0개를 읽기 전에

- **이번 셀의 질문:** 이 시험은 통과할 수 있는 시험이었나?
- **출력에서 볼 것:** 통과할 수 있는 글의 수. 답을 보고 고른 모음의 성적.
- **해석 범위:** 글 60개, 모음 58개. 모음을 찾은 글과 시험한 글이 겹칠 수 있다.
""")
B.code("communities", """
found, last = result("05_llama_circuits")["sec_5c_communities"], result("05_llama_v22")["sec_5c_last_token_layer_nec"]
kinds = {"arithmetic": "산수", "geography": "지리", "python": "파이썬", "sva": "주어와 동사", "sentiment": "감정", "everyday": "일상"}
with folded("결과 8 · 통과할 수 있는 시험이었나"):
    print(f"찾은 모음으로 통과한 글: {found['total_pass']}/{found['total_tested']}")
    print(f"여덟 층을 모두 지웠을 때 답이 크게 바뀌는 글 (통과할 수 있는 글): {last['n_passable_layer_nec_ge_07']}/{last['n_prompts']}")
    table(["글의 종류", *kinds.values()], [["모두 지웠을 때의 KL (중앙값)", *(f"{last['layer_nec_last_tok_median'][k]:.2f}" for k in kinds)]])
    table(["그 글을 보고 고른 뉴런 (통과할 수 있는 36개에서)", "지우면 바뀐다", "이것만 남겨도 그대로다", "둘 다"], [[f"{k}개", *(f"{r[c]}/36" for c in ("nec", "suff", "pass_all"))] for k, r in last["oracle_passable_only"].items()])
""")
B.read("communities-read", f"""
- **60개 중 {60 - last['n_passable_layer_nec_ge_07']}개는 시험을 보기 전에 떨어져 있었다.** 여덟 층의 뉴런을 다 지워도 답이 별로 바뀌지 않는 글이다. 종류별 중앙값이 0.7에 못 미치는 것은 산수와 주어-동사다. 바꿀 것이 없는 곳에서는 어떤 모음도 "답을 바꾼다"를 보일 수 없다.
- **남은 36개에서도, 그 글을 보고 고른 뉴런 128개가 하나도 통과하지 못했다.** 512개로 늘려도 둘뿐이다. 이만큼 유리한 조건에서도 통과하지 못하는 시험이라면, 찾은 모음의 0/60은 모음이 틀렸다는 증거가 아니다. **보류**다.
- **원문과 같은 시험도 아니다.** 원문은 층 하나에서만 셋을 만족해도 통과로 세었다. 여기서는 여덟 층이 하는 일을 모음 하나가 통째로 해내야 한다. 훨씬 어렵다. 원문에서는 무작위 모음도 3%쯤 통과했다고 하므로, 10.3%를 읽을 때는 0이 아니라 3%와 견준다(`[문헌]`).
- 그렇다고 "여덟 층에서는 128개로 불가능하다"도 아니다. 뉴런을 점수의 **절댓값**으로 골랐으므로 §3의 버그가 여기에도 들어 있다. 더 잘 고르면 통과할 수도 있다.
- 0이라는 결과를 읽는 순서는 이렇다. 같은 시험인가? 통과할 수 있었는가? 가장 유리한 경우에는 통과하는가? 셋 다 예일 때만 0이 가설에 대한 증거가 된다.
""")

# ================================================================ 6
MODELS_6 = ("Qwen3-0.6B-Base", "Qwen3-1.7B-Base", "Llama-3.1-8B-Instruct")
WRITES = {m: J(f"05_writes_fb1_{m}") for m in MODELS_6}
WORDS_6 = ("direct", "jlens", "jlens_norm", "jlens_centered")
cells = [(m, r) for m, d in WRITES.items() for r in d["layers"]]
apart = lambda g: g["low"]["ci"][0] > g["all"]["ci"][1]                                # the low group stands clear of all neurons
layer = lambda m, l: next(r for name, r in cells if name == m and r["layer"] == l)
pc = lambda g: f"{g['share']:.0%}"
axes = {(m, lens): [r[lens]["axes"] for r in WRITES[m]["layers"]] for m in MODELS_6 for lens in WORDS_6}
between = lambda m, lens: f"{min(axes[m, lens]):.0f}~{max(axes[m, lens]):.0f}"
each = lambda m, lens: ", ".join(f"{x:.0f}" for x in axes[m, lens])
tiny, mid_, llama = MODELS_6
# the ruler itself: in 1.7B the J-lens of the source sends all token directions to two or three axes. Taking the norm in repairs one of the three layers, removing the common component all three
assert max(axes[mid_, "jlens"]) < 4 < 60 < axes[mid_, "direct"][0] and max(r["jlens"]["random_median"] for r in WRITES[mid_]["layers"]) < .01 and min(axes[tiny, "jlens"]) > 8
assert max(axes[mid_, "jlens_norm"][:2]) < 5 < min(axes[tiny, "jlens"]) < axes[mid_, "jlens_norm"][2] < max(axes[tiny, "jlens"]) and min(axes[mid_, "jlens_centered"]) > 30
growth = {m: [c / j for c, j in zip(axes[m, "jlens_centered"], axes[m, "jlens"])] for m in MODELS_6}          # subtracting the mean spreads any set of directions; here it does much more
assert max(growth[tiny]) < 10 < 15 < min(growth[mid_]) and max(growth[llama]) < 4
early = layer(llama, 12)
assert early["direct"]["axes"] > 280 and early["jlens"]["axes"] < 17 and 26 < min(early["jlens_norm"]["axes"], early["jlens_centered"]["axes"]) and max(early["jlens_norm"]["axes"], early["jlens_centered"]["axes"]) < 28 and min(axes[llama, "jlens"][1:]) > 200
# the claim, counted by heads: on the same side for every lens in every layer, and clear except where the failed ruler leaves four or five neurons
assert len(cells) == 10 and all(r[lens]["many_heads"]["low"]["share"] > r[lens]["many_heads"]["all"]["share"] for _, r in cells for lens in WORDS_6)
unclear = {lens: [(m, r["layer"], r[lens]["many_heads"]["low"]["n"]) for m, r in cells if not apart(r[lens]["many_heads"])] for lens in WORDS_6}
assert unclear["direct"] == unclear["jlens_centered"] == [] and [x[:2] for x in unclear["jlens"]] == [x[:2] for x in unclear["jlens_norm"]] == [(mid_, 22)] and max(unclear["jlens"][0][2], unclear["jlens_norm"][0][2]) <= 5
small, big = layer(tiny, 17), layer(llama, 19)
bowl, slope = big["direct"]["one_row_cos"], big["direct"]["rank_r"]["one_row_cos"]
assert slope > .15 and apart(bowl) and bowl["middle"]["share"] < bowl["high"]["share"] < bowl["low"]["share"]
# both light rulers miss it in three of the four layers of 0.6B; with either ruler of the source it is there in all four
light = {pair: sum(apart(r[pair[0]][pair[1]]) for r in WRITES[tiny]["layers"]) for pair in (("direct", "one_row_cos"), ("direct", "many_heads"), ("jlens", "one_row_cos"))}
assert list(light.values()) == [1, 4, 4] and not apart(small["direct"]["one_row_cos"])

B.md("s6", """
---
## 6. (확장) 단어로 읽히지 않는 뉴런은 어디로 말하는가

**왜 묻나.** §1의 읽기가 조각만 내놓는 뉴런도 있다. 하는 일이 없는 뉴런인가, 아니면 낱말이 아니라 **뒤 층의 부품**에게 말하는 뉴런인가? 원문(Shone & Dunlap, 2026)은 뒤쪽을 주장한다. 읽히지 않는 뉴런 가운데는 뒤 층 attention의 **query**가 크게 읽어 가는 뉴런이 유난히 많다는 것이다. 맞다면 "단어로 안 읽힌다"는 쓸모없다는 뜻이 아니라 **다른 자로 재야 한다**는 뜻이 된다.

**정의.**
- **읽히는 몫**(J-share): 쓰기 벡터를 낱말 방향 25개까지의 섞음(양수 비율)으로 가장 가깝게 나타냈을 때 설명되는 몫. 0이면 어떤 낱말로도 안 읽히고 1이면 낱말만으로 다 읽힌다.
- **안 읽히는 뉴런**: 읽히는 몫이 무작위 방향의 99%보다도 작은 뉴런.
- **여러 head가 읽는 뉴런**: 뒤 층의 head마다, query 행렬이 이 쓰기 벡터를 무작위 방향의 99%보다 크게 읽는지 본다. 그런 head의 수가 무작위 방향에서 나오는 수의 99%보다 많으면 여기에 넣는다.
- **순위상관**: 뉴런을 읽히는 몫으로 줄 세운 순서와, query가 읽는 정도로 줄 세운 순서가 얼마나 같은가. 1이면 같고 −1이면 거꾸로다.
- **쓰는 축의 수**: 낱말 방향 전체가 실제로 퍼져 있는 축의 수. 모두 한쪽만 가리키면 1이고, 축 $n$개에 고르게 퍼져 있으면 $n$이다.

**무엇을 하나.** 층마다 뉴런 3,072개를 뽑아 두 가지를 잰다. 그런데 "읽힌다"를 재는 자도, "query가 읽는다"를 재는 자도 하나가 아니다. 두 벌로 잰다.

| | 읽히는 몫 | query가 읽는 정도 |
|---|---|---|
| 원문의 자 | 뒤 층을 지나게 한 낱말 방향(J-lens, §1) | 크게 읽는 head의 **수** |
| 가벼운 자 | 낱말 방향 그대로 | query 행렬의 **행 하나**와 가장 나란한 \\|cos\\| |

자가 제대로 서는지도 모델마다 본다. J-lens는 여러 글에서 평균한 행렬을 거친다. 거치고 난 낱말 방향들이 서로 다른 쪽을 가리켜야 "낱말로 읽힌다"는 말이 뜻을 가진다. 몇 축으로 뭉치는 모델이 있다면 의심할 까닭이 둘이다. 까닭마다 그것만 고친 자를 만들어 함께 잰다.

| 의심 | 그것만 고친 자 |
|---|---|
| 원문은 마지막 RMSNorm **앞**의 residual까지 미분한다. 그러면 길이만 바꾸는 변화도 센다. 그런 변화는 RMSNorm을 지나면 사라진다 | RMSNorm **뒤**까지 미분한 J-lens |
| 모든 낱말의 logit을 똑같이 올리는 성분이 섞여 있다. 그런 성분은 어떤 낱말의 확률도 바꾸지 않는다 | 낱말 방향들의 **평균을 뺀** J-lens |

> 워크북 §6을 먼저 적는다.

#### Cell 10 · 같은 주장, 두 벌의 자

- **이번 셀의 질문:** 안 읽히는 뉴런은 정말 뒤 층의 query 쪽으로 더 말하는가?
- **출력에서 볼 것:** 결과 9에서 자부터 본다. 결과 10의 그림에서는 선마다 맨 왼쪽 점과 나머지 두 점을 견준다. 그다음 표에서 순위상관의 부호가 그 비교와 같은 말을 하는지 본다.
- **해석 범위:** 가중치에서 잰 관계다. 그 head가 실제 글에서 이 뉴런을 읽어 무엇을 바꾸는지는 재지 않았다.
""")
B.code("queries", """
WHO = {"Qwen3-0.6B-Base": ("0.6B", "#257de0"), "Qwen3-1.7B-Base": ("1.7B", "#00b894"), "Llama-3.1-8B-Instruct": ("Llama 8B", "#f47230")}
WORDS = {"direct": "낱말 방향 그대로", "jlens": "J-lens (원문)", "jlens_norm": "RMSNorm 뒤까지", "jlens_centered": "평균을 뺌"}        # 읽히는 몫을 재는 자 넷
writes = {m: result(f"05_writes_fb1_{m}")["layers"] for m in WHO}
lines = [(name, color, r) for m, (name, color) in WHO.items() for r in writes[m]]
with folded("결과 9 · 자를 먼저 시험한다"):
    table(["낱말 방향이 쓰는 축의 수 (무작위 방향이 읽히는 몫)", *WORDS.values()], [[f"{name} {r['layer']}층", *(f"{r[lens]['axes']:.0f} ({r[lens]['random_median']:.1%})" for lens in WORDS)] for name, _, r in lines])

def low(g): return f"{g['share']:.0%} [{g['ci'][0]:.0%}, {g['ci'][1]:.0%}]"
def clear(lens, ruler):
    G = [r[lens][ruler] for *_, r in lines]
    return f"{sum(g['low']['ci'][0] > g['all']['ci'][1] for g in G)} / {len(G)}"
with folded("결과 10 · 안 읽히는 뉴런은 query 쪽으로 말하는가"):
    fig, panels = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, (lens, ruler, title) in zip(panels, (("jlens", "many_heads", "J-lens, number of heads (the paper)"), ("direct", "many_heads", "direct reading, number of heads"), ("direct", "one_row_cos", "direct reading, one row"))):
        for name, color, r in lines:
            failed, seen = r[lens]["axes"] < 5, name in ax.get_legend_handles_labels()[1]          # 점선: 낱말 방향이 축 다섯 개에도 퍼지지 못한 자
            ax.plot([0, 1, 2], [r[lens][ruler][k]["share"] for k in ("low", "middle", "high")], "o:" if failed else "o-", lw=2, ms=5, color=color, label=None if seen else name)
        ax.set_xticks([0, 1, 2], ["not readable\\nas words", "in between", "readable\\nas words"], fontsize=8); ax.set_title(title, fontsize=9); ax.set_ylim(0, 1)
    panels[0].set_ylabel("share read by later queries"); panels[1].legend(fontsize=8)
    table(["head의 수로 셀 때", "모든 뉴런", *WORDS.values()],
          [[f"{name} {r['layer']}층", f"{r['jlens']['many_heads']['all']['share']:.0%}", *(low(r[lens]["many_heads"]["low"]) for lens in WORDS)] for name, _, r in lines],
          note="여러 head가 읽는 뉴런의 몫. '모든 뉴런' 뒤의 네 칸은 안 읽히는 뉴런만의 몫 [95% 구간]이고, 칸 이름은 읽히는 몫을 잰 자다. 그림의 선 하나가 층 하나다. 점선은 낱말 방향이 축 다섯 개에도 퍼지지 못한 자로 잰 것이다")
    table(["행 하나로 잴 때, 낱말 방향 그대로", "모든 뉴런", "안 읽히는 뉴런", "가운데", "잘 읽히는 뉴런", "순위상관"],
          [[f"{name} {r['layer']}층", f"{g['all']['share']:.0%}", low(g["low"]), f"{g['middle']['share']:.0%}", f"{g['high']['share']:.0%}", f"{r['direct']['rank_r']['one_row_cos']:+.2f}"] for name, _, r in lines for g in [r["direct"]["one_row_cos"]]])
    table(["안 읽히는 뉴런의 구간이 모든 뉴런과 갈리는 층", "head의 수", "행 하나"], [[x, clear(lens, "many_heads"), clear(lens, "one_row_cos")] for lens, x in WORDS.items()])
""")
B.read("queries-read", f"""
- **자부터 본다. 1.7B에서는 원문의 J-lens가 무너진다.** 낱말 방향은 그대로 두면 축 {axes[mid_, 'direct'][0]:.0f}개쯤에 퍼져 있다. 뒤 층을 지나게 하면 {between(mid_, 'jlens')}개로 뭉친다. 그러면 "낱말로 읽히는 몫"은 낱말이 아니라 그 두세 축과 얼마나 나란한지를 잰다. 무작위 방향이 1%도 읽히지 않는 것이 그 표시다. 그런데 결과 10의 첫 칸에서 1.7B의 점선은 다른 모델의 선과 모양이 같다. **숫자는 자가 무너져도 나온다.**
- **두 의심이 다 맞지만 크기가 다르다.** RMSNorm 뒤까지 미분하면 1.7B의 축은 층마다 {each(mid_, 'jlens_norm')}개다. 22층은 0.6B만큼 펴졌지만 나머지 두 층은 그대로 뭉쳐 있다. 낱말 방향들의 평균을 빼면 세 층이 모두 펴진다({each(mid_, 'jlens_centered')}개). 평균을 빼면 어느 모델에서나 축이 늘지만, 0.6B에서는 열 배가 안 되고 여기서는 열 배를 훌쩍 넘는다. 이 모델에서 낱말 방향이 뒤 층을 지나면, 모든 낱말이 함께 오르내리는 성분이 낱말마다 다른 부분을 덮는 것이다. 뭉침은 정도의 문제이기도 하다. Llama의 12층도 {early['direct']['axes']:.0f}개에서 {early['jlens']['axes']:.0f}개로 줄고, 여기서는 어느 쪽을 고쳐도 30개가 안 된다.
- **주장은 자를 바꾸어도 선다.** query 쪽을 head의 수로 세면, 읽히는 몫을 네 자 가운데 무엇으로 재든 열 층 모두에서 안 읽히는 쪽에 여러 head가 읽는 뉴런이 더 많다. 구간까지 갈리지 않은 곳은 한 층뿐이다(1.7B의 {unclear['jlens'][0][1]}층). 거기서는 안 읽히는 뉴런이 네댓 개뿐이라 구간이 넓다. 원문의 자로 0.6B의 17층에서는 {pc(small['jlens']['many_heads']['low'])} 대 {pc(small['jlens']['many_heads']['all'])}, Llama의 19층에서는 {pc(big['jlens']['many_heads']['low'])} 대 {pc(big['jlens']['many_heads']['all'])}이다. 원문이 보고한 값은 53–76% 대 23–36%다. 어느 자가 옳은지 끝까지 가리지 못해도, 자를 바꾸어도 그대로인 것은 적을 수 있다.
- **순위상관은 이 주장을 시험하지 못한다.** Llama의 19층을 가벼운 자로 본다. 순위상관은 {slope:+.2f}, **양수**다. 이것만 보면 잘 읽히는 뉴런일수록 query도 크게 읽는다. 그런데 안 읽히는 뉴런만 떼어 보면 {pc(bowl['low'])}로, 전체({pc(bowl['all'])})보다 훨씬 많다. 양 끝이 높고 가운데({pc(bowl['middle'])})가 낮은 **U자 모양**이기 때문이다. 순위상관은 한쪽으로 기우는 관계만 본다. 게다가 뉴런 대부분은 가운데에 있다.
- **가벼운 자 둘을 함께 쓰면 놓치기도 한다.** 0.6B에서는 네 층 가운데 하나에서만 구간이 갈린다. 17층은 {pc(small['direct']['one_row_cos']['low'])} 대 {pc(small['direct']['one_row_cos']['all'])}이고 구간이 겹친다. 이것만 보고 "주장이 틀렸다"고 적으면 안 된다. 둘 가운데 하나만 원문의 자로 바꾸어도 네 층 모두 갈린다.
- 다른 사람의 주장을 기각하기 전에 세 가지를 묻는다. **같은 자로 쟀는가? 그 자가 이 모델에서도 서는가? 주장이 말한 그 무리를 보았는가?**
""")


# ================================================================ 7
B.md("s7", """
---
## 7. 빈칸 세 줄

이 권의 계산을 떠받치는 개념이 한 줄씩이다. `...`을 한 줄로 바꾸고 다시 실행하면 기준 구현과 견준다. 문법이 막히면 무엇을 해야 하는지를 문장으로 적는다.

#### Cell 11 · `direct_score`, `half`, `pick`
""")
B.code("blanks", """
from workbooks.answers import code_05 as answer

def direct_score(a, W_down, read):
    '''§3의 직접 길 점수 [뉴런].  a: 활성 [뉴런], W_down: 쓰기 벡터가 열로 들어 있다 [d_model, 뉴런],
    read: residual에서 m을 읽어 내는 벡터 [d_model]'''
    ...                     # ??? 뉴런마다 (활성) × (그 뉴런의 쓰기 벡터와 read의 내적)

def half(product):
    '''§2의 절반 규칙.  값은 product 그대로이고, 거꾸로 흐르는 기울기만 절반이 된다'''
    ...                     # ??? .detach()를 붙인 쪽은 값은 있지만 기울기가 흐르지 않는다

def pick(score, K):
    '''§3에서 지울 뉴런 K개의 번호.  지웠을 때 m이 가장 많이 떨어지리라고 점수가 말하는 것들'''
    ...                     # ??? torch.argsort(x, descending=True)를 쓸 수 있다

def with_gradient(f):       # 값과, 그 값을 거꾸로 흘렸을 때 입력이 받는 기울기를 이어 붙여 돌려준다
    def run(x):
        x = x.clone().requires_grad_(True); y = f(x)
        return None if y is None else torch.cat([y.detach(), torch.autograd.grad(y.sum(), x)[0]])
    run.__name__ = f.__name__
    return run

torch.manual_seed(0)
a, W_down, read, s = torch.randn(40), torch.randn(16, 40), torch.randn(16), torch.randn(50)
check(direct_score, answer.direct_score, (a, W_down, read), (-a, W_down, read))
check(with_gradient(half), with_gradient(answer.half), (s,), (s * 3,))
check(pick, answer.pick, (s, 5), (s - 10, 7))
""")

# ================================================================ 8
B.md("s8", """
---
## 8. 주장 장부

판정은 네 가지만 쓴다. **유지**: 적힌 범위에서 재어 보았고 섰다. **기각**: 반례를 쟀다. **보류**: 이 자료로는 가르지 못한다. **문헌**: 여기서 재지 않고 옮겨 적었다. 조건은 "범위" 칸에 적는다.

펼치기 전에 [워크북 ⑤](workbooks/05_workbook.md)의 "완료 판정"에 자기 판정을 먼저 적는다.
""")
B.read("ledger", """
| 주장 | <nobr>판정</nobr> | 범위 | 근거 |
|---|---|---|---|
| 이 층의 쓰기 벡터는 단어로 읽히지 않는다 | 기각 | 0.6B의 17층, 뉴런 24개, 주 극 쪽 | Cell 02, 03 |
| 뒤 층을 지나는 길까지 세면 읽기가 실제에 더 가까워진다 | 유지 | 같은 뉴런 24개. 끄기와 심기 모두 | Cell 03 |
| 모든 층에 규칙을 켠 RelP 점수는 합하면 $m$이 된다 | 유지 | 작은 모델의 문장 셋, 세 모델의 문장 96개 | Cell 04 |
| 합계가 맞는 점수는 뉴런을 지웠을 때 생길 일을 맞힌다 | 기각 | 층 하나의 마지막 token을 0으로 지우기. 모델 셋, 층 넷씩 | Cell 06 |
| 점수로 고른 뉴런은 활성이 큰 뉴런보다 답을 더 움직인다 | 유지 | 부호를 살려 고르고 읽을 때. 같은 모델과 층, 문장 96개 | Cell 06, 07 |
| 뉴런을 지운 효과는 RelP보다 보통 기울기가 잘 맞힌다 | 유지 | 같은 범위. 다른 문장의 값으로 바꾸는 시험에서는 반대 보고가 있다 | Cell 06 |
| 19층에는 낱말의 두 뜻을 혼자 가르는 뉴런이 있다 | 유지 | 소문자로 통일한 문장, 낱말 셋, 30문장씩 | Cell 08 |
| 뉴런은 SAE 특징만큼 개념을 잘 찾는다 (또는 못 찾는다) | 보류 | 시험지 넷이 모두 누설이나 천장에 걸렸다 | Cell 08 |
| SAE 특징의 대부분은 뉴런 하나의 다른 이름이다 | 기각 | Goodfire의 19층 SAE에서 살아 있는 특징, 0–19층 뉴런 | Cell 08 |
| (확장) 뉴런 128개 이하의 모음이 답을 설명한다 | 보류 | 여덟 층을 한꺼번에 요구한 시험. 원문보다 어렵고, 유리한 조건에서도 통과하지 못했다 | Cell 09 |
| (확장) 단어로 안 읽히는 뉴런에는 뒤 층의 query가 읽는 뉴런이 유난히 많다 | 유지 | 가중치에서 잰 관계. 모델 셋, 열 층. query 쪽을 head의 수로 세면 읽히는 몫을 어느 자로 재든 같은 쪽이다 | Cell 10 |
| 주어와 동사의 수를 맞추는 일은 뉴런 백 개 남짓으로 움직인다 | 문헌 | Arora et al. 이 권에서는 층 하나씩만 지웠다 | |
""", title="주장 장부 (자기 판정을 적은 뒤에)")
B.md("holes-head", """
## 9. 구멍 장부

이 권이 건너뛴 것과, 지금 알아 둘 한 줄이다.
""")
B.read("holes", """
| 건너뛴 것 | 지금 알아 둘 한 줄 | 다시 나오는 곳 |
|---|---|---|
| 여러 층과 여러 token을 지나는 길 | 이 권은 층 하나의 마지막 token만 지웠다. 앞 token에 쓴 것을 뒤의 attention이 옮기는 길은 보지 않았다 | ⑥ |
| 다른 문장의 값으로 바꾸기 | 0으로 지우는 대신 다른 문장의 활성을 넣으면 변화가 훨씬 크다. RelP 논문의 시험이 이쪽이고, 그때도 보통 기울기가 앞서는지는 재지 않았다 | |
| head가 읽어서 무엇을 하는가 | §6은 가중치의 관계만 보았다. 그 head의 무늬가 실제로 바뀌는지는 재지 않았다 | |
| Llama의 12층에서 J-lens의 축이 줄어든 까닭 | RMSNorm도, 모든 낱말이 함께 움직이는 성분도 조금씩만 설명했다. 글마다 다른 효과가 평균에서 지워지기 때문일 수 있다. 재지는 않았다 | |
| 뉴런의 입력 쪽 | 무엇이 이 뉴런을 켰는가를 앞 층의 몫으로 나누는 일은 하지 않았다. ①의 구멍 장부가 여기로 미룬 것이다 | |
| 다른 과제 | §3의 문장 96개는 모두 한 가지 틀이다 | |
| 뉴런과 SAE를 견줄 시험지 | 글자 규칙이 찍기 수준이고, 둘 다 천장보다 아래여야 한다 | |
| 방향을 더해 답을 바꾸기 | 뉴런의 쓰기 벡터와 SAE 특징의 방향을 더해 본 기록이 `results/05_llama_circuits.json`에 있다. 글 한 벌에 구간도 없어서 이 권에 싣지 않았다 | ⑥ |
""", title="구멍 장부 (권을 마친 뒤에)")
B.md("end", """
기억할 것은 [카드 ⑤](workbooks/cards/05_card.md)에 있다. 완료 판정을 적은 뒤에 연다. 워크북의 답은 [답안 ⑤](workbooks/answers/05_answers.md)에 있다.
""")

if __name__ == "__main__":
    B.build()
