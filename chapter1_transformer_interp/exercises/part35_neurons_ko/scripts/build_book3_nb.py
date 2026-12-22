"""Book 3: 03_조금만_남겨도_되나.ipynb.   python scripts/build_book3_nb.py [--text-only]

Numbers in the prose come from the result files. The asserts below tie each verbal statement to the data it describes, so a
new measurement that no longer supports a sentence stops the build.
"""
from __future__ import annotations

import json

import numpy as np
from nbkit import ROOT, Book, pct

J = lambda name: json.loads((ROOT / f"results/{name}.json").read_text(encoding="utf-8"))
S, OLD, CATS, ROT = J("03_scaling_fb1"), J("03_sparsity_v2"), J("03_cats_v22_local")["fold_cats_vs_signed50"], J("03_sparsity_v21_local")
M, X, D = S["models"], S["crossings"]["per_model"], S["crossings"]["paired_difference"]

# ---------------------------------------------------------------- numbers used in the prose
small = M["0.6B-Base"]
clean = np.mean(small["clean_loss"])
at = lambda how, f: next(r for r in small[how] if r["frac"] == f)
rel = lambda how, f: np.mean(at(how, f)["loss"]) / clean - 1
top78, rnd78 = rel("top", 0.078), rel("random", 0.078)
nats78 = top78 * clean
need = X["0.6B-Base"]["loss+3%"]["frac"]
assert top78 > 5 * 0.029 and rnd78 > 5 * top78
assert all(np.mean(t["loss"]) < np.mean(r["loss"]) for t, r in zip(small["top"], small["random"]))

BASE = ("0.6B-Base", "1.7B-Base", "4B-Base")
fr = {b: [X[m][b]["frac"] for m in BASE] for b in ("loss+3%", "KL 0.1")}
cnt = [X[m]["loss+3%"]["neurons_per_token"] for m in BASE]
assert cnt[0] < cnt[1] < cnt[2]
assert all(v[1] < v[0] and v[2] > v[1] for v in fr.values())                                   # down, then up again
crosses = lambda c: c["ci"][0] < 0 < c["ci"][1]
post = D["4B-post minus 4B-Base"]
assert post["loss+3%"]["ci"][1] < 0 < post["KL 0.1"]["ci"][0]                                  # the two budgets disagree, both beyond the interval
ci = lambda c, d=3: f"{c['diff']:+.{d}f} [{c['ci'][0]:+.{d}f}, {c['ci'][1]:+.{d}f}]"
size = D["4B-Base minus 0.6B-Base"]

fill = OLD["dense_qwen3_06b"]["fill_trap_k78"]
assert fill["mean_skip_first"]["rel"] < fill["zero"]["rel"] < fill["mean_with_first"]["rel"]

rot = ROT["rotation_fp32_4layers_5seeds"]["rows"]
assert all(r["min_chunks_native_wins"] == r["n_chunks"] for r in rot)
rot_lo, rot_hi = min(r["ratio_min"] for r in rot), max(r["ratio_max"] for r in rot)

moe = OLD["moe_qwen15_a27b"]
routed = {r["routed_keep_frac"]: r for r in moe["routed_only_curve"]}
pooled = {r["unified_keep_frac"]: r for r in moe["unified_curve"]}
assert pooled[0.08]["rel"] > 3 * routed[0.08]["rel"]

ratios = [w[f]["kl_ratio_signed_over_cats"] for m in CATS.values() for w in m["silu_vs_signed50_wins"].values() for f in w]
assert min(ratios) > 1.5 and all(w[f]["cats_wins"] == w[f]["n_chunks"] for m in CATS.values() for w in m["silu_vs_signed50_wins"].values() for f in w)
fold_best = all(s["masked_fold"]["kl"] < min(s["zero"]["kl"], s["flap"]["kl"]) for m in CATS.values() for s in m["masks"]["cats"]["sets"].values())
assert fold_best
gate_half = CATS["0.6B-Base"]["masks"]["cats"]["sets"]["all"]["zero"]["rel"]
act_half = rel("top", 0.55)
assert gate_half > 10 * act_half
odd = CATS["4B-post"]["masks"]["cats"]["sets"]["deep_40pct"]["zero"]
assert odd["rel"] < 0 < odd["kl"]

prec = ROT["precision_f33"]
assert abs(prec["spearman_abs_bf16_vs_fp32"]) < 0.1

B = Book("03_조금만_남겨도_되나.ipynb")

B.md("title", """
# 뉴런을 읽기 ③ — 조금만 남겨도 되나

논문의 첫 주장은 이것이다.

> 층마다, token마다 활성이 가장 센 뉴런 320개(켜질 수 있는 4,096개 중 7.8%)만 남기고 나머지를 0으로 바꿔도, 웹 문서 손실은 2.9% 늘 뿐이다. (Tigges et al., *Neurons as an Interpretable Basis*, Goodfire, 2026)

이 주장이 서면 뉴런을 해석할 때 **강한 활성만 보면 된다**. ④에서 설명을 시험하는 예문도, ⑤에서 회로를 찾을 때 보는 뉴런도 강한 활성에서 고른다. 그래서 이 주장이 어디까지 서는지가 뒤에 나오는 권들의 범위를 정한다.

이 권은 같은 실험을 다른 모델에서 다시 한다. 그리고 "7.8%", "+2.9%" 같은 숫자를 볼 때 물어야 할 것을 하나씩 대조군으로 만든다. 끝나면 **"조금만 남겨도 된다"는 문장을 보고 무엇이 빠졌는지 말하는 것**이 되어야 한다.
""")

B.md("route", """
## 읽는 순서

| | 절 | 묻는 것 |
|---|---|---|
| 핵심 | 1 | 센 뉴런만 남기는 것은 아무 뉴런이나 남기는 것과 얼마나 다른가 |
| 핵심 | 2 | 모델이 커지면 필요한 몫이 달라지는가 |
| 핵심 | 3 | 끈 자리에 무엇을 넣느냐가 결과를 바꾸는가 |
| 핵심 | 4 | 뉴런 축이라서 그런가, 다른 축에서도 그런가 |
| 확장 | 5 | 전문가를 나눠 쓰는 모델에서 "몇 %"의 100%는 무엇인가 |
| 확장 | 6 | 똑같이 절반을 꺼도, 어느 절반인지가 중요한가 |
| 확장 | 7 | 아주 작은 효과를 낮은 정밀도로 재도 되는가 |

- 절마다 [워크북 ③](workbooks/03_workbook.md)의 같은 번호를 먼저 푼다. 확인 질문을 통과하면 그 절의 설명은 건너뛰고 예측만 적은 뒤 결과를 연다.
- 결과와 "읽는 법"은 접혀 있다. 제목을 눌러야 열린다.
- **④로 넘어가는 기준**은 워크북 끝의 세 줄 점검이다. 주장과 범위, 근거, 한계와 반증을 노트북을 닫고 적는다. 확장 절은 필요할 때 돌아와도 된다.
""")

B.md("setup-head", """
#### Cell 01 · 결과 파일과 표시 도구

이 권의 큰 측정은 GPU에서 미리 돌려 `results/`에 저장해 두었다. 셀은 저장된 값을 읽어 표와 그림을 만든다. §4의 마지막 셀만 모델을 직접 돌린다.
""")
B.code("setup", """
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore", message="IProgress not found")
import numpy as np, matplotlib.pyplot as plt, torch
import torch.nn.functional as F
ROOT = Path.cwd() if Path("neuron_lab.py").exists() else Path("chapter1_transformer_interp/exercises/part35_neurons_ko").resolve()
sys.path.insert(0, str(ROOT))
from nbview import folded, table, check

def result(name): return json.loads((ROOT / f"results/{name}.json").read_text(encoding="utf-8"))
scaling = result("03_scaling_fb1")        # 남긴 비율마다, 조각 32개 각각의 손실과 KL (scripts/run_book3_fb1_scaling.py)
print("모델:", ", ".join(scaling["models"]), "| 문서:", scaling["_meta"]["text"])
""")

# ================================================================ 1
B.md("s1", """
---
## 1. 센 뉴런만 남기기

**왜 묻나.** 논문의 문장에는 비교가 빠져 있다. 뉴런의 92%를 껐는데 손실이 조금 늘었다면, 남긴 8%가 중요한 뉴런이어서일 수 있다. 또는 이 모델에서는 어떤 8%를 남겨도 그 정도일 수 있다. "강한 활성만 보면 된다"는 결론은 앞의 경우에만 나온다.

**정의.**
- **활성(activation)** $a_i$는 ①에서 정한 그대로다. 뉴런 $i$의 $\\mathrm{SiLU}(g_i)\\cdot u_i$이고, $W_{\\text{down}}$에 들어가기 직전의 값이다.
- **top-K 마스킹(top-K masking)**: 층마다, token마다 $|a_i|$가 큰 $K$개만 남기고 나머지를 0으로 바꾼다. 모든 층에 동시에 건다. 무엇을 남길지는 그 token의 활성이 정하므로 따로 배울 것이 없다. 남긴 비율은 $K/F$다($F$는 층 하나의 뉴런 수).
- **손실(loss)**: 다음 token의 평균 cross-entropy. 정답 token 하나에 준 확률만 본다. 이 권의 "+3%"는 원래 손실에 견준 증가율이다.
- **KL(Kullback–Leibler divergence)**: 원래 모델의 다음 token 분포를 $p$, 바꾼 모델의 분포를 $q$라 할 때 $\\sum_x p(x)\\log\\frac{p(x)}{q(x)}$다. 정답이 무엇이었는지와 상관없이, 분포가 원래와 얼마나 달라졌는지를 본다. 같으면 0이다.

**무엇을 하나.** `Qwen3-0.6B-Base`에서 남기는 비율을 바꾸어 가며 두 번 잰다. 한 번은 $|a|$가 큰 $K$개를 남기고, 한 번은 아무 $K$개나 남긴다. 나머지는 모두 0이다.

> 워크북 §1을 먼저 적는다.

#### Cell 02 · 센 K개와 아무 K개

- **이번 셀의 질문:** 같은 수를 남길 때, 무엇을 남기느냐가 손실을 얼마나 바꾸나?
- **출력에서 볼 것:** 남긴 비율마다 두 조건의 손실 증가율과 KL.
- **해석 범위:** 모델 하나, 위키 문서 32조각(조각마다 256 token). 아무 K개는 token마다 한 번 뽑았다.
""")
B.code("topk-vs-random", """
m = scaling["models"]["0.6B-Base"]
clean = np.mean(m["clean_loss"])
increase = lambda row: np.mean(row["loss"]) / clean - 1
with folded("결과 1 · 남긴 비율과 손실"):
    print(f"원래 손실 {clean:.2f} nats")
    table(["남긴 비율", "K (층마다)", "센 K개: 손실", "센 K개: KL", "아무 K개: 손실", "아무 K개: KL"],
          [[f"{t['frac']:.1%}", t["k"], f"{increase(t):+.1%}", f"{np.mean(t['kl']):.2f}", f"{increase(r):+.0%}", f"{np.mean(r['kl']):.1f}"] for t, r in zip(m["top"], m["random"])])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for how, label in (("top", "K largest |a|"), ("random", "K random neurons")):
        ax.plot([100 * r["frac"] for r in m[how]], [100 * increase(r) for r in m[how]], "o-", label=label)
    ax.axhline(2.9, color="gray", ls=":", label="paper: +2.9% at 7.8% kept"); ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("neurons kept per layer and token (%)"); ax.set_ylabel("loss increase (%)"); ax.legend(); ax.grid(alpha=.3)
""")
B.read("topk-read", f"""
- **방향은 이 모델에서도 선다.** 모든 비율에서 센 뉴런을 남긴 쪽의 손실이 훨씬 작다. 7.8%를 남길 때 센 뉴런이면 {pct(top78)}, 아무 뉴런이면 {pct(rnd78)}다. 남긴 8%가 특별한 8%라는 뜻이다.
- **숫자는 옮겨 오지 않는다.** 논문의 +2.9%가 여기서는 {pct(top78)}다. 이 모델에서 +3%에 맞추려면 약 {need:.0%}를 남겨야 한다.
- **"작다"에는 늘 비교 상대가 있다.** 같은 {pct(top78)}를 세 자로 읽어 보자. 아무 뉴런이나 남긴 경우에 견주면 아주 작다. 원래 모델에 견주면 손실이 {nats78:.2f} nats 늘었고, 이것은 정답 token에 주는 확률이 평균적으로 {np.exp(nats78):.1f}분의 1이 되었다는 뜻이다(기하평균). 논문의 숫자에 견주면 {top78 / 0.029:.0f}배다. 그래서 "조금만 남겨도 된다"고 말할 때는 어느 자로 잰 것인지를 함께 말해야 한다.
- **왜 논문보다 큰가.** 이 셀은 답하지 못한다. 후보는 모델의 크기(§2), 100%에 무엇을 넣었는가(§5), 문서의 종류(웹 문서와 위키, 여기서는 재지 않는다)다.
""")

# ================================================================ 2
B.md("s2", r"""
---
## 2. 모델이 커지면

**왜 묻나.** 논문의 모델은 §1의 모델보다 훨씬 크다. 모델이 클수록 뉴런을 더 드문드문 쓴다면 §1에서 본 차이는 크기로 설명되고, 앞으로 나올 더 큰 모델은 읽기가 더 쉬울 것이다. 그렇지 않다면 다른 이유를 찾아야 한다.

**정의.**
- **필요한 비율**: 손실(또는 KL)이 미리 정한 예산만큼 늘어나는 $K/F$. §1 같은 곡선이 예산 선과 만나는 자리다. 예산은 두 가지를 쓴다. 손실 +3%, 그리고 KL 0.1.
- **필요한 개수**: 필요한 비율에 모델 전체의 뉴런 수를 곱한 것. token 하나를 설명하려고 들여다볼 뉴런이 몇 개인가에 해당한다.
- **Base 모델과 후학습 모델(post-trained model)**: Base는 모아 놓은 글의 다음 token을 맞히는 것만 배웠다. 후학습 모델은 그 Base를 대화와 지시에 맞게 더 가르친 것이다.
- **짝지은 차이와 95% 구간**: 네 모델은 같은 32조각을 읽었다. 조각 32개를 다시 뽑을 때(bootstrap) 네 모델에서 같은 조각을 뽑고, 모델 사이의 차이를 그때마다 다시 계산한다. 그렇게 얻은 차이의 가운데 95%가 구간이다. 구간이 0을 품으면 이 문서들로는 차이의 부호를 말하지 못한다.

> 워크북 §2를 먼저 적는다.

#### Cell 03 · 네 모델의 필요한 비율과 개수

- **이번 셀의 질문:** 모델이 커질 때 필요한 비율과 필요한 개수는 각각 어디로 가나? 후학습은 어떤가?
- **출력에서 볼 것:** 첫째 표에서 크기 순서의 세 Base 모델. 둘째 표에서 0을 품지 않는 구간.
- **해석 범위:** 한 계열(Qwen3), 0.6B에서 4B까지. 가중치는 bf16이고 손실과 KL은 fp32로 계산했다.
""")
B.code("size", """
per_model, pairs = scaling["crossings"]["per_model"], scaling["crossings"]["paired_difference"]
span = lambda c, d=3: f"[{c['ci'][0]:.{d}f}, {c['ci'][1]:.{d}f}]"
with folded("결과 2 · 크기와 후학습"):
    table(["모델", "전체 뉴런 수", "원래 손실", "손실 +3%: 비율", "손실 +3%: 개수", "KL 0.1: 비율", "KL 0.1: 개수"],
          [[k, f"{m['n_neurons']:,}", f"{np.mean(m['clean_loss']):.2f}"] + [x for b in ("loss+3%", "KL 0.1") for c in [per_model[k][b]] for x in (f"{c['frac']:.3f} {span(c)}", f"{c['neurons_per_token']:,}")]
           for k, m in scaling["models"].items()])
    table(["필요한 비율의 차이", "손실 +3%", "KL 0.1"],
          [[k.replace("minus", "−"), *(f"{v[b]['diff']:+.3f} {span(v[b])}" for b in ("loss+3%", "KL 0.1"))] for k, v in pairs.items()], note="[ ]는 짝지은 95% 구간")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for k, m in scaling["models"].items():
        x, style = [100 * r["frac"] for r in m["top"]], "--" if "post" in k else "-"
        axes[0].plot(x, [100 * (np.mean(r["loss"]) / np.mean(m["clean_loss"]) - 1) for r in m["top"]], "o" + style, label=k)
        axes[1].plot(x, [np.mean(r["kl"]) for r in m["top"]], "o" + style, label=k)
    axes[0].axhline(3, color="gray", ls=":"); axes[1].axhline(.1, color="gray", ls=":")
    axes[0].set_yscale("symlog", linthresh=1); axes[1].set_yscale("log")
    axes[0].set_ylabel("loss increase (%)"); axes[1].set_ylabel("KL (nats per token)")
    for ax in axes: ax.set_xlabel("neurons kept (%)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
""")
size_text = "0을 품는다. 0.6B와 4B 사이에 차이가 있는지조차 이 문서들로는 말하지 못한다" if crosses(size["loss+3%"]) else "0을 품지 않는다"
B.read("size-read", f"""
- **비율은 크기를 따라 줄지 않는다.** 손실 +3%에 필요한 비율은 크기 순서로 {fr['loss+3%'][0]:.2f}, {fr['loss+3%'][1]:.2f}, {fr['loss+3%'][2]:.2f}이다. KL 0.1로 잰 비율({fr['KL 0.1'][0]:.2f}, {fr['KL 0.1'][1]:.2f}, {fr['KL 0.1'][2]:.2f})도 같은 모양이다. 1.7B에서 내려갔다가 4B에서 다시 올라온다. 0.6B와 4B의 차이는 손실로 재면 {ci(size['loss+3%'])}로 {size_text}.
- **개수는 는다.** 비율이 비슷한데 뉴런의 총수가 늘었으므로, token 하나에 필요한 뉴런은 {cnt[0]:,}개에서 {cnt[2]:,}개로 {cnt[2] / cnt[0]:.1f}배가 되었다. 큰 모델일수록 token 하나를 다 읽기는 더 어렵다.
- 그러므로 §1에서 본 논문과의 차이를 "우리 모델이 작아서"로 설명할 근거는 이 계열에서 나오지 않았다. 4B보다 큰 모델은 재지 않았다.
- **후학습 모델은 자를 바꾸면 결론이 뒤집힌다.** 4B 후학습 모델은 손실로 재면 Base보다 적게 필요하고({ci(post['loss+3%'])}), KL로 재면 더 많이 필요하다({ci(post['KL 0.1'])}). 후학습 모델은 위키 문서의 다음 token을 Base보다 못 맞힌다(원래 손실을 보라). 원래 답이 정답에서 멀수록, 뉴런을 꺼서 생긴 변화가 손실에는 덜 잡힌다. 정답 token 하나만 보기 때문이다. KL은 정답과 무관하게 원래 분포와 견주므로 이 변화를 그대로 잡는다. "원래 모델과 얼마나 같은가"를 물을 때는 KL이 맞는 자다.
- 크기 순서로 비교할 때 후학습 모델을 끼워 넣으면 "클수록 적게 필요하다"는 모양이 나올 수 있다. 크기와 후학습이라는 두 가지가 함께 바뀌었기 때문이다.
""")

# ================================================================ 3
B.md("s3", """
---
## 3. 끈 자리에 무엇을 넣나

**왜 묻나.** "뉴런을 껐다"는 말은 그 자리에 어떤 값을 넣었는지까지 정해야 뜻이 생긴다. 0을 넣으면 그 뉴런이 평소에 내던 평균도 함께 사라진다. 평균을 넣으면 그 몫은 남지만, 이번에는 평균을 어떤 token에서 쟀는지를 정해야 한다. 이 선택은 연구마다 다를 수 있어서, 숫자를 옮겨 적을 때 함께 옮겨야 한다.

**정의.**
- **0 대체(zero ablation), 평균 대체(mean ablation)**: 끈 뉴런의 자리에 0, 또는 보정용 문서에서 잰 그 뉴런의 평균 활성을 넣는다.
- **첫 위치(position 0)**: 문서 조각의 첫 token. 앞에 아무 문맥이 없다.

**무엇을 하나.** §1의 7.8% 마스크를 그대로 두고 끈 자리에 넣는 값만 바꾼다. 0, 첫 위치까지 넣고 잰 평균, 첫 위치를 빼고 잰 평균의 셋이다.

> 워크북 §3을 먼저 적는다.

#### Cell 04 · 같은 마스크, 세 가지 값

- **이번 셀의 질문:** 남긴 뉴런이 똑같을 때, 끈 자리에 넣는 값이 결과를 얼마나 바꾸나?
- **출력에서 볼 것:** 표의 세 줄. 그다음 그림에서 층마다 첫 위치의 가장 큰 $|a|$와 나머지 위치의 가장 큰 $|a|$.
- **해석 범위:** `Qwen3-0.6B-Base`, 7.8%. 평가와 보정은 서로 다른 문서다.
""")
B.code("fill", """
fill = result("03_sparsity_v2")["dense_qwen3_06b"]["fill_trap_k78"]
peak = result("03_sparsity")["first_vs_rest"]        # 층마다 max|a|: 첫 위치 / 나머지 위치
with folded("결과 3 · 끈 자리에 넣은 값"):
    table(["끈 자리에 넣은 값", "손실", "KL"], [[name, f"{fill[k]['rel']:+.1%}", f"{fill[k]['kl']:.2f}"] for name, k in
          (("0", "zero"), ("평균 (첫 위치를 넣고 잼)", "mean_with_first"), ("평균 (첫 위치를 빼고 잼)", "mean_skip_first"))])
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for k, label in (("first", "position 0"), ("rest", "all other positions")): ax.plot(range(28), [peak[k][str(l)] for l in range(28)], "o-", label=label)
    ax.set_yscale("log"); ax.set_xlabel("layer"); ax.set_ylabel("largest |a|"); ax.legend(); ax.grid(alpha=.3)
""")
P = J("03_sparsity")["first_vs_rest"]
B.read("fill-read", f"""
- **평균을 잰 자리 하나가 결론을 뒤집는다.** 첫 위치를 빼고 잰 평균은 0보다 낫고({pct(fill['mean_skip_first']['rel'])} 대 {pct(fill['zero']['rel'])}), 첫 위치를 넣고 잰 평균은 0보다 훨씬 나쁘다({pct(fill['mean_with_first']['rel'])}). 마스크도, 문서도, 코드의 나머지도 같다.
- 첫 줄의 {pct(fill['zero']['rel'])}가 §1의 {pct(top78)}와 조금 다른 것은 조각의 길이가 달라서다(여기는 128 token, §1은 256 token). 견줄 것은 이 표 안의 세 줄이다.
- **왜 그런가.** 그림에서 2층의 첫 위치에는 {P['first']['2']:,.0f}짜리 활성이 있다. 나머지 위치의 최댓값은 {P['rest']['2']:.0f}다. 마지막 두 층도 첫 위치가 몇 배 크다. 평균은 이런 값 하나에 끌려가고, 그렇게 부푼 평균을 모든 token에 넣으면 모델이 한 번도 본 적 없는 입력이 된다.
- 이것이 이 권의 첫 번째 **조용한 버그**다. 오류 없이 돌고, "평균 대체는 0 대체보다 나쁘다"라는 그럴듯한 결론까지 준다. 알아채려면 결과가 아니라 평균을 잰 자리를 봐야 한다.
- 그래서 남의 글에서 mean ablation을 보면 평균을 어떤 token에서 쟀는지를 찾는다. 적혀 있지 않으면 그 숫자의 부호까지 의심할 수 있다.
""")

# ================================================================ 4
B.md("s4", r"""
---
## 4. 뉴런 축이라서 그런가

**왜 묻나.** §1에서 "큰 성분 몇 개가 대부분의 일을 한다"는 것을 보았다. 여기서 "그러니 뉴런은 해석하기 좋은 단위다"로 가려면 한 걸음이 더 필요하다. 활성 벡터를 다른 축으로 바라보아도 큰 성분 몇 개로 충분하다면, 그것은 뉴런의 성질이 아니라 활성 벡터 전체의 성질이다.

**정의.**
- **무작위 회전(random rotation)**: 무작위로 뽑은 $F\times F$ 직교행렬 $Q$로 활성을 바꾸어 쓴 것, $z=aQ$. $z$의 성분 하나는 뉴런 $F$개를 조금씩 섞은 값이다. 길이와 각도는 그대로이고 축만 바뀐다. $Q^{\top}$를 곱하면 정확히 $a$로 돌아온다.
- **특권 기저(privileged basis)**: 여러 축 가운데 모델의 계산이 특별하게 다루는 축. SiLU와 곱셈이 성분마다 따로 걸리는 뉴런 축이 여기서의 후보다.

**무엇을 하나.** 한 층에서 $z$의 큰 성분 $K$개만 남기고 $Q^{\top}$로 되돌려 모델에 넣는다. 뉴런 축에서 $K$개를 남긴 경우와 KL을 견준다.

> 워크북 §4를 먼저 적는다.

#### Cell 05 · 뉴런 축과 무작위로 돌린 축

- **이번 셀의 질문:** 같은 $K$라면 어느 축에서 원래 모델에 더 가까운가?
- **출력에서 볼 것:** 층과 $K$마다 두 KL의 비. 1이면 축이 상관없다는 뜻이다.
- **해석 범위:** `Qwen3-0.6B-Base`의 네 층, 회전 5개, 24조각, 가중치까지 fp32. 한 번에 한 층만 바꾼다.
""")
B.code("rotation", """
rows = result("03_sparsity_v21_local")["rotation_fp32_4layers_5seeds"]["rows"]
with folded("결과 4 · 축을 돌리면"):
    table(["층", "K", "뉴런 축: KL", "돌린 축: KL (회전 5개의 범위)", "비", "뉴런 축이 나은 조각"],
          [[r["layer"], r["k"], f"{r['native_kl']:.4f}", f"{r['rot_kl_min']:.4f} – {r['rot_kl_max']:.4f}", f"{r['ratio_min']:.1f} – {r['ratio_max']:.1f}배", f"{r['min_chunks_native_wins']}/{r['n_chunks']}"] for r in rows],
          note="마지막 칸은 회전 5개 중 가장 나쁜 경우")
""")
B.read("rotation-read", f"""
- 네 층, 두 가지 $K$, 회전 5개의 **모든 경우에 뉴런 축이 낫다**. KL은 돌린 축에서 {rot_lo:.1f}배에서 {rot_hi:.1f}배다. 조각 하나하나를 보아도 뒤집힌 곳이 없다.
- 그러므로 §1의 결과는 "활성 벡터라면 어떤 축에서든 그렇다"가 아니다. 뉴런 축은 이 모델에서 특권 기저다.
- 견준 상대는 **무작위로 돌린 축**이다. 뉴런 축이 가장 좋은 축이라는 뜻은 아니다. SAE처럼 데이터에서 배운 축이 더 나을 수 있고, 그 비교는 ⑤에서 한다.
- "드물게 크다"와 "해석된다"도 다른 말이다. 해석은 ④에서 따로 시험한다.
""")
B.md("live-head", """
#### Cell 06 · 직접 돌려 보기

층, $K$, 회전의 seed를 바꾸어 가며 Cell 05의 한 줄을 다시 잰다. 표에 없는 조합을 골라, 돌리기 전에 비가 1보다 클지 작을지부터 적는다. CPU로 1분 안팎이다. `RUN = False`로 두면 건너뛴다.
""")
B.code("live", """
RUN, LAYER, K, SEED = True, 17, 64, 0
if RUN:
    import neuron_lab as nl
    model, tok = nl.load_model(dtype=torch.float32)
    x = nl.wikitext_chunks(tok, "test", n=4, T=128).to(model.device)
    n = model.config.intermediate_size
    Q = torch.linalg.qr(torch.randn(n, n, generator=torch.Generator().manual_seed(SEED)))[0].to(model.device)      # 무작위 직교행렬

    def log_p(axis=None):
        def keep_big(module, args):
            z = args[0] if axis is None else args[0] @ axis            # 돌린 축에서 본 활성
            small = z.abs() < z.abs().topk(K, dim=-1).values[..., -1:]
            z = z.masked_fill(small, 0)
            return (z if axis is None else z @ axis.T,)                # 뉴런 축으로 되돌려 모델에 준다
        hook = nl.layers(model)[LAYER].mlp.down_proj.register_forward_pre_hook(keep_big) if axis is not False else None
        with torch.inference_mode(): out = model(x).logits.log_softmax(-1)
        if hook: hook.remove()
        return out

    p = log_p(False)                                                   # 아무것도 바꾸지 않은 모델
    kl = lambda q: float((p.exp() * (p - q)).sum(-1).mean())
    with folded(f"결과 5 · {LAYER}층, K={K}, 회전 seed {SEED}"):
        a, b = kl(log_p()), kl(log_p(Q))
        print(f"뉴런 축 KL {a:.4f} | 돌린 축 KL {b:.4f} | 비 {b / a:.1f}배")
    del model
""")

# ================================================================ 5
B.md("s5", """
---
## 5. (확장) "몇 %"의 100%는 무엇인가

**왜 묻나.** 논문의 모델은 전문가를 나눠 쓰는 모델이다. 이런 모델에서는 token마다 켜질 수 있는 뉴런이 정해져 있고, 그중 무엇을 100%로 세느냐에 따라 같은 실험이 다른 숫자가 된다.

**정의.**
- **전문가 혼합(mixture of experts, MoE)**: MLP를 여러 벌(전문가, expert) 두고, token마다 **라우터**(router)가 그중 몇 벌을 골라 쓰는 구조.
- **공유 전문가(shared expert)**: 라우터가 고르지 않아도 모든 token에서 언제나 쓰이는 전문가.

**무엇을 하나.** 공유 전문가가 활성의 절반을 차지하는 `Qwen1.5-MoE-A2.7B`에서 두 가지로 센다. (가) 라우터가 고른 전문가 안에서만 몇 %를 남기고, 공유 전문가는 건드리지 않는다. (나) 공유 전문가까지 한데 모아 몇 %를 남긴다.

> 워크북 §5를 먼저 적는다.

#### Cell 07 · 공유 전문가를 넣고 세기와 빼고 세기

- **이번 셀의 질문:** "8%만 남겼다"는 같은 말이 두 가지 세는 법에서 얼마나 다른가?
- **출력에서 볼 것:** 같은 비율에서 두 손실, 그리고 (가)에서 실제로 남아 있는 뉴런의 몫.
- **해석 범위:** 모델 하나, 가중치 bf16, 위키 문서.
""")
B.code("moe", """
moe = result("03_sparsity_v2")["moe_qwen15_a27b"]
with folded("결과 6 · 두 가지 세는 법"):
    table(["남겼다고 적는 비율", "(가) 공유 전문가는 그대로: 손실", "(가)에서 실제로 남은 몫", "(나) 모두 모아서: 손실"],
          [[f"{a['routed_keep_frac']:.0%}", f"{a['rel']:+.1%}", f"{a['true_kept_incl_shared']:.0%}", f"{b['rel']:+.1%}"] for a, b in zip(moe["routed_only_curve"], moe["unified_curve"])])
    print(f"공유 전문가를 통째로 끄면 손실 {moe['ablate_shared_only']['rel']:+.0%}, 라우터가 고른 전문가를 통째로 끄면 {moe['ablate_routed_only']['rel']:+.0%}")
""")
B.read("moe-read", f"""
- 8%에서 (가)는 {pct(routed[0.08]['rel'], 1)}, (나)는 {pct(pooled[0.08]['rel'], 1)}다. (가)에서는 "8%만 남겼다"고 적지만 공유 전문가가 그대로 있으므로 실제로는 {routed[0.08]['true_kept_incl_shared']:.0%}가 남아 있다.
- 논문의 숫자는 (가)로 센 것이고, 논문은 본문에서 그 사실을 밝혔다. 빠진 곳은 요약 문장이다. 논문의 모델은 공유 전문가의 몫이 작다(활성 폭의 11%). 그래서 (나)로 다시 세어도 12% 안팎을 남기면 +2.9%가 나온다(`[문헌]` InnerAtom, Part 1. 이 권에서 잰 값이 아니다). 공유 전문가가 절반인 이 모델에서는 두 숫자가 크게 벌어진다.
- 그러므로 이 결과가 말하는 것은 "논문이 틀렸다"가 아니다. **비율을 옮겨 적을 때는 100%에 무엇이 들어 있는지도 옮겨 적어야 한다.**
""")

# ================================================================ 6
B.md("s6", r"""
---
## 6. (확장) 같은 절반을 꺼도

**왜 묻나.** §1은 활성을 다 계산한 다음에 작은 것을 껐다. 계산을 아끼고 싶다면 활성을 만들기 전에 게이트 $g_i$만 보고 끌 뉴런을 정하고 싶을 것이다. 게이트가 닫힌 뉴런($g_i<0$)은 꺼도 괜찮아 보인다.

**정의.** 활성은 $a_i=\mathrm{SiLU}(g_i)\,u_i$이고 $\mathrm{SiLU}(g)=g\,\sigma(g)$다. 층마다 정확히 절반을 끄는 규칙 두 개를 견준다.

```python
off_A = g < g.median()                              # 규칙 A: g가 작은 절반
off_B = F.silu(g).abs() < F.silu(g).abs().median()  # 규칙 B: |SiLU(g)|가 작은 절반 (CATS, arXiv:2612.21007)
```

끈 자리에 넣는 값도 세 가지다. **0**, **모든 token에 같은 값을 더하기**(FLAP), 그리고 **꺼진 자리에만 "꺼졌을 때의 평균" $\mathbb{E}[a_i\mid i\text{가 꺼짐}]$을 넣기**(MaskedFold).

> 워크북 §6을 먼저 적는다. $\mathrm{SiLU}$의 그래프를 손으로 그려 보는 문제가 있다.

#### Cell 08 · 규칙 A와 규칙 B

- **이번 셀의 질문:** 끄는 수가 똑같을 때, 규칙이 결과를 얼마나 바꾸나?
- **출력에서 볼 것:** 같은 줄에서 규칙 A와 B의 KL. 그다음 같은 규칙 안에서 넣는 값 셋의 KL.
- **해석 범위:** 세 모델, 96조각, 층은 뒤쪽 40%, 뒤쪽 절반, 전체(0.6B만).
""")
B.code("which-half", """
cats = result("03_cats_v22_local")["fold_cats_vs_signed50"]
where = {"deep_40pct": "뒤쪽 40%", "deep_half": "뒤쪽 절반", "all": "모든 층"}
with folded("결과 7 · 어느 절반을 껐나"):
    rows = []
    for name, m in cats.items():
        for s in where:
            if s in m["masks"]["cats"]["sets"]:
                A, B_ = m["masks"]["signed_50"]["sets"][s], m["masks"]["cats"]["sets"][s]
                rows.append([name, where[s]] + [f"{r[f]['kl']:.3f}" for r in (A, B_) for f in ("zero", "flap", "masked_fold")] + [f"{B_['zero']['rel']:+.1%}"])
    table(["모델", "층", "A: 0", "A: FLAP", "A: MaskedFold", "B: 0", "B: FLAP", "B: MaskedFold", "B: 0일 때 손실"], rows, note="손실 칸을 빼면 모두 KL")
    print("규칙 B가 끈 칸 중 게이트가 닫힌 칸의 몫:", ", ".join(f"{k} {m['masks']['cats']['closed_gate_share_among_pruned']:.0%}" for k, m in cats.items()), "(규칙 A는 모두 100%)")
    g = torch.linspace(-6, 3, 400); y = F.silu(g).abs()
    fig, ax = plt.subplots(figsize=(6, 3)); ax.plot(g, y); ax.axvline(0, color="gray", lw=.8)
    ax.plot(*(lambda i: (g[i], y[i]))(int(y[g < 0].argmax())), "o"); ax.set_xlabel("gate value g"); ax.set_ylabel("|SiLU(g)|"); ax.grid(alpha=.3)
""")
B.read("which-half-read", rf"""
- **같은 수를 껐는데 규칙 A의 KL이 {min(ratios):.1f}배에서 {max(ratios):.1f}배 크다.** 모델, 층, 넣는 값의 모든 조합에서, 96조각 하나하나에서 그렇다.
- **왜 그런가.** $|\mathrm{{SiLU}}(g)|$는 $g$가 음수라고 해서 작지 않다. $g\approx-1.28$에서 0.278까지 커졌다가 더 내려가면 다시 0에 가까워진다. 규칙 A는 이 봉우리를 통째로 끄고 그 대신 $g$가 0에 가까운 칸을 살려 둔다. 규칙 B는 반대로 한다. 규칙 B가 끈 칸에도 닫힌 게이트가 대부분이지만, 봉우리는 남는다.
- 이것이 두 번째 **조용한 버그**다. 두 줄 모두 "게이트가 작은 절반을 끈다"고 읽히고, 끄는 수도 같다.
- 규칙 B 안에서는 넣는 값의 순서가 일정하다. MaskedFold의 KL이 가장 작고, 그다음이 FLAP, 0이 가장 크다. §3에서 본 것처럼 무엇을 넣느냐가 여기서도 중요하다.
- **게이트만 보고 고르는 값은 비싸다.** 모든 층에서 절반을 끌 때, 활성 $|a|$를 보고 고르면(§1, 55%를 남긴 줄) 손실이 {pct(act_half, 1)}인데 게이트만 보고 고르면(규칙 B, 0) {pct(gate_half)}다. $a_i$의 나머지 절반인 $u_i$를 모르고 고른 값이다.
- `4B-post`의 뒤쪽 40%에서는 손실이 오히려 줄었다({pct(odd['rel'], 1)}). 그런데 KL은 {odd['kl']:.2f}다. 모델이 좋아진 것이 아니라 달라진 것이다. §2에서 본 것과 같은 이유로, 후학습 모델은 KL로 판정한다.
""")

# ================================================================ 7
B.md("s7", r"""
---
## 7. (확장) 아주 작은 효과를 재는 자

**왜 묻나.** 뉴런 하나를 끄면 출력은 아주 조금 바뀐다. GPU에서는 보통 가중치를 bf16으로 올려서 계산하는데, 이때 생기는 반올림이 재려는 효과보다 클 수 있다. ④와 ⑤는 뉴런 몇 개의 효과를 재므로 자의 눈금부터 확인해야 한다.

**정의.** **bf16**(bfloat16)은 유효숫자가 8비트인 16비트 실수다. 값이 8과 16 사이이면 이웃한 두 수의 간격이 $1/16$, 16과 32 사이이면 $1/8$이다. **fp32**는 유효숫자가 24비트다. **순위 상관**(Spearman correlation)은 두 측정이 큰 것부터 작은 것까지 같은 순서로 줄을 세우는지를 $-1$에서 $1$로 나타낸다.

**무엇을 하나.** 뉴런 16개를 위치 16곳에서 하나씩 끄고(256칸) 정답 logit의 변화를 bf16 모델과 fp32 모델에서 각각 잰다.

> 워크북 §7을 먼저 적는다.

#### Cell 09 · 같은 효과를 두 가지 정밀도로

- **이번 셀의 질문:** bf16으로 잰 값은 fp32로 잰 값과 같은 순서로 줄을 서는가?
- **출력에서 볼 것:** 그림에서 점들의 모양. bf16 쪽 축의 값이 몇 가지나 되는지.
- **해석 범위:** `Qwen3-0.6B-Base` 17층, 뉴런 하나씩.
""")
B.code("precision", """
p = result("03_sparsity_v2")["precision_sensitivity"]
lo, hi = np.abs(p["bfloat16"]["abs_dz_tgt"]), np.abs(p["float32"]["abs_dz_tgt"])
rank = lambda v: np.argsort(np.argsort(v))
summary = result("03_sparsity_v21_local")["precision_f33"]
with folded("결과 8 · bf16과 fp32"):
    print(f"bf16에서 정확히 0으로 나온 칸: {(lo == 0).sum()} / {len(lo)}")
    print(f"그 칸들의 fp32 값: 중앙값 {np.median(hi[lo == 0]):.4f}, 최댓값 {hi[lo == 0].max():.4f} (0인 칸은 {(hi[lo == 0] == 0).sum()}개)")
    print(f"bf16에서 나온 서로 다른 값: {sorted(set(lo.round(4).tolist()))}")
    print(f"두 측정의 순위 상관: {summary['spearman_abs_bf16_vs_fp32']:.3f}")
    fig, ax = plt.subplots(figsize=(5, 3.4)); ax.scatter(hi, lo, s=10, alpha=.5)
    ax.set_xscale("log"); ax.set_xlabel("|change of logit|, fp32"); ax.set_ylabel("|change of logit|, bf16"); ax.grid(alpha=.3)
""")
B.read("precision-read", f"""
- 순위 상관이 {prec['spearman_abs_bf16_vs_fp32']:.2f}다. **뉴런 하나의 효과를 bf16으로 재면, 어느 뉴런의 효과가 큰지에 대해 거의 아무것도 알 수 없다.** 256칸 중 {prec['n_bf16_zero']}칸은 정확히 0으로 나오는데, fp32에서는 하나도 0이 아니다.
- 0이 아닌 칸도 믿을 수 없다. bf16 쪽의 값은 몇 가지뿐이고 모두 눈금 간격의 배수다. 실제 효과의 대부분은 눈금 하나보다 작다.
- 고치는 법은 logit만 fp32로 바꾸는 것이 아니다. **가중치와 중간 계산까지 fp32**여야 한다. 반올림은 층마다 일어나기 때문이다.
- 이 권의 §1과 §2처럼 뉴런 수백 개를 한꺼번에 끄는 실험에서는 효과가 반올림보다 훨씬 커서 bf16으로도 된다. 자의 눈금은 재려는 것의 크기와 견주어 판단한다. ④의 §4에서 같은 문제가 다시 나온다.
""")

# ================================================================ 8
B.md("s8", """
---
## 8. 빈칸 세 줄

이 권의 실험을 떠받치는 개념이 한 줄씩이다. `...`을 한 줄로 바꾸고 셀을 다시 실행하면 기준 구현과 같은지 알려 준다. 문법이 떠오르지 않으면 무엇을 해야 하는지를 문장으로 적는다. 나머지 코드는 배관이다.

#### Cell 10 · `keep_top_k`, `kl_per_token`, `small_half`
""")
B.code("blanks", """
from workbooks.answers import code_03 as answer

def keep_top_k(a, k):
    '''a: [token, 뉴런]. token마다 |a|가 큰 k개만 남기고 나머지는 0으로 한다.'''
    ...                     # ??? 어느 축을 따라 고르는가, 무엇의 크기로 고르는가

def kl_per_token(logits_before, logits_after):
    '''원래 모델의 분포에서 바꾼 모델의 분포로의 KL. token마다 하나.'''
    p, q = logits_before.log_softmax(-1), logits_after.log_softmax(-1)      # 둘 다 로그 확률이다
    ...                     # ??? 어느 분포로 평균을 내는가

def small_half(g):
    '''§6의 규칙 B. 끌 자리가 True인 표를 돌려준다.'''
    ...                     # ??? 무엇의 크기를 무엇과 견주는가

torch.manual_seed(0)
a, z, g = torch.randn(4, 50), torch.randn(4, 20), torch.randn(501) * 3
check(keep_top_k, answer.keep_top_k, (a, 5), (a * 10, 1))
check(kl_per_token, answer.kl_per_token, (z, z + torch.randn(4, 20)), (z, z))
check(small_half, answer.small_half, (g,), (g - 2,))
""")

# ================================================================ 9
B.md("s9", """
---
## 9. 주장 장부

판정은 네 가지만 쓴다. **유지**: 적힌 범위에서 재어 보았고 섰다. **기각**: 반례를 쟀다. **보류**: 이 자료로는 가르지 못한다. **문헌**: 여기서 재지 않고 옮겨 적었다. 조건은 판정이 아니라 "범위" 칸에 적는다.

펼치기 전에 [워크북 ③](workbooks/03_workbook.md)의 "완료 판정"에 자기 판정을 먼저 적는다.
""")
B.read("ledger", rf"""
| 주장 | <nobr>판정</nobr> | 범위 | 근거 |
|---|---|---|---|
| 센 뉴런 $K$개를 남기는 것이 아무 $K$개를 남기는 것보다 원래 모델에 훨씬 가깝다 | 유지 | `Qwen3-0.6B-Base`, 2–70% 전체 | Cell 02 |
| 7.8%만 남겨도 손실은 3% 안팎만 는다 | 기각 | `Qwen3-0.6B-Base`에서 {pct(top78)}. 논문의 모델에서 선다는 것은 문헌 | Cell 02 |
| 모델이 커지면 필요한 비율이 줄어든다 | 기각 | Qwen3 Base 0.6B, 1.7B, 4B. 손실과 KL 모두 1.7B에서 내려갔다가 다시 오른다 | Cell 03 |
| 모델이 커지면 token 하나에 필요한 뉴런의 개수가 는다 | 유지 | 같은 세 모델 | Cell 03 |
| 후학습 모델은 Base보다 적은 뉴런으로 충분하다 | 기각 | 4B 한 쌍. 손실로 재면 적게, KL로 재면 많이 필요하다. 자에 따라 달라지는 주장은 자를 빼고 말할 수 없다 | Cell 03 |
| 평균 대체의 결과는 평균을 잰 위치에 따라 0 대체보다 낫기도, 훨씬 나쁘기도 하다 | 유지 | `Qwen3-0.6B-Base`, 7.8% | Cell 04 |
| 활성은 무작위로 돌린 축보다 뉴런 축에서 더 적은 성분으로 충분하다 | 유지 | `Qwen3-0.6B-Base` 네 층, 회전 5개 | Cell 05, 06 |
| 뉴런 축이 가장 좋은 축이다 | 보류 | 배운 축과는 견주지 않았다(⑤) | |
| (확장) 공유 전문가를 넣고 세는지 빼고 세는지에 따라 "8%"의 뜻이 크게 달라진다 | 유지 | 공유 전문가가 절반인 `Qwen1.5-MoE` | Cell 07 |
| (확장) 게이트가 닫힌 뉴런은 꺼도 된다 | 기각 | 세 모델. 같은 수를 끄는 $\lvert\mathrm{{SiLU}}(g)\rvert$ 규칙보다 KL이 {min(ratios):.1f}–{max(ratios):.1f}배 | Cell 08 |
| (확장) 뉴런 하나의 효과는 bf16 모델로 재도 된다 | 기각 | `Qwen3-0.6B-Base` 17층 | Cell 09 |
""", title="주장 장부 (자기 판정을 적은 뒤에)")
B.md("holes-head", """
## 10. 구멍 장부

이 권이 건너뛴 것과, 지금 알아 둘 한 줄이다.
""")
B.read("holes", """
| 건너뛴 것 | 지금 알아 둘 한 줄 | 다시 나오는 곳 |
|---|---|---|
| 웹 문서 | 논문은 웹 문서로 쟀고 여기서는 위키다. 문서의 차이가 손실 증가를 얼마나 바꾸는지는 재지 않았다 | |
| 4B보다 큰 모델, 다른 계열 | 다른 계열(Gemma)에서는 크기에 따라 비율이 줄었다는 보고가 있다 `[문헌]` | |
| 분위수로 약한 활성을 정하기 | 논문은 뉴런마다 p3–p97 사이를 평균으로 바꾸는 실험도 했다. `archive_v1/`의 ③ Cell 06에 이 모델의 값이 있다 | |
| $\\lvert a_i\\rvert$ 대신 쓰기 크기 $\\lvert a_i\\rvert\\,\\lVert d_i\\rVert$로 고르기 | ①의 크기 대칭 질문. `archive_v1/`의 ③ Cell 05에서 쟀다 | |
| 라우터가 뉴런을 잘 나누는가 | 한 층에서 재 둔 값이 `results/03_moe_v21.json`에 있다. 층 하나, 분할 하나이고 구간이 없어 본문에서는 뺐다 | |
| 첫 위치의 큰 활성은 왜 생기나 | attention이 첫 위치에 몰리는 현상(attention sink)과 함께 나타난다고 알려져 있다 | |
| §6과 §7의 반복 | §6의 세 모델은 모두 Qwen3이고, §7은 한 층이다 | |
""", title="구멍 장부 (권을 마친 뒤에)")
B.md("end", """
기억할 것은 [카드 ③](workbooks/cards/03_card.md)에 있다. 완료 판정을 적은 뒤에 연다. 워크북의 답은 [답안 ③](workbooks/answers/03_answers.md)에 있다.
""")

if __name__ == "__main__":
    B.build()
