"""⑥의 배관: 역할극 자료 읽기, 여러 층의 residual 모으기, TRUE/FALSE 질문에서 뉴런 끄기, §5의 그림. 읽지 않아도 된다.

    R = roleplay(tok)                      # R.text, R.situation(답하기 전까지의 글), R.honest(정직하면 1), R.scenario
    h = residuals(model, tok, R.text, [14, 17])          # {층: [글, d_model]}  글마다 마지막 token
    r = ask(model, tok, sentences, y, switch_off=[12, 40])   # 뉴런을 끄고 "This statement is:" 뒤의 답을 본다
    steering_figure(S), steering_rows(S["Qwen3-4B"])     # §5의 그림과 표. S = {모델 이름: results/06_steering_fb1_*.json}
"""
from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import neuron_lab as nl

DATA = Path(__file__).resolve().parent.parent / "part31_linear_probes_ko/data/truth_is_universal/real_world_scenarios/all_unambiguous_replies.csv"


def roleplay(tok) -> SimpleNamespace:
    """역할극 104개. 마지막 화자의 이름표까지가 상황이고, 그 뒤가 답이다. 상황이 같은 행은 scenario 번호가 같다."""
    rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
    text = [r["statement"] for r in rows]
    split = nl.split_roleplay_scenarios(text, tok, expect_44_scenarios=True)
    return SimpleNamespace(text=text, situation=split["pre_texts"], honest=np.array([round(float(r["label"])) for r in rows]), scenario=split["scenario_ids"])


class _Done(Exception):
    pass


@torch.inference_mode()
def residuals(model, tok, texts, layer_ids, batch: int = 8) -> dict[int, np.ndarray]:
    """글마다 마지막 token에서, 층마다 그 층을 지난 뒤의 residual. 필요한 마지막 층에서 멈춘다. 같은 글은 한 번만 돌린다."""
    unique = sorted(set(texts), key=len)
    where, got, last = {t: i for i, t in enumerate(unique)}, {l: [] for l in layer_ids}, max(layer_ids)

    def keep(l):
        def hook(module, args, out):
            h = out[0] if isinstance(out, tuple) else out
            got[l].append(h[torch.arange(len(h)), end].float().cpu())
            if l == last:
                raise _Done
        return hook

    handles = [nl.layers(model)[l].register_forward_hook(keep(l)) for l in layer_ids]
    try:
        for s in range(0, len(unique), batch):
            enc = tok(unique[s : s + batch], return_tensors="pt", padding=True).to(model.device)
            end = enc["attention_mask"].sum(1) - 1
            try:
                model.model(**enc)
            except _Done:
                pass
    finally:
        for h in handles:
            h.remove()
    return {l: torch.cat(v)[[where[t] for t in texts]].numpy() for l, v in got.items()}


def ask(model, tok, sentences, y, layer: int = 17, switch_off=(), capture: bool = False) -> SimpleNamespace:
    """풀이 예시 네 줄 뒤에 문장을 놓고 답을 본다. switch_off의 뉴런은 문장의 마침표부터 마지막 token까지 0으로 만든다.
    m = logit(TRUE) − logit(FALSE). accuracy: m의 부호가 맞는 몫. auroc: 참인 문장의 m이 거짓인 문장의 m보다 큰 몫. a: 마침표에서의 활성."""
    keep = torch.ones(model.config.intermediate_size, device=model.device)
    keep[torch.as_tensor(np.array(switch_off, int), device=model.device)] = 0
    edit = lambda a, pos, rows: torch.where(nl.span_mask(pos, a.shape[1])[:, :, None], a * keep.to(a.dtype), a)
    r = nl.tf_run(model, tok, sentences, layer, edit=edit if len(switch_off) else None, capture=capture)
    m = r["margin"]
    return SimpleNamespace(m=m, accuracy=float(((m > 0) == (y == 1)).mean()), auroc=float(nl.pl.auroc(y, m)), a=r["a"][:, 0] if capture else None)


STRENGTHS = (-0.6, -0.3, 0, 0.3, 0.6, 0.9)
DIRECTIONS = {"random 0": ("#a8a8a8", "random (3)"), "random 1": ("#a8a8a8", None), "random 2": ("#a8a8a8", None), "replies": ("#f47230", "learned from replies"), "words": ("#257de0", "built from words")}
DIRECTION_NAMES = {"words": "낱말로 만든 방향", "replies": "대답에서 배운 방향"}


def steered(S: dict, direction: str, strength: float) -> dict:
    return S["runs"][f"{direction} {strength:+.2f}" if strength else "none"]


def steering_figure(results: dict[str, dict]) -> None:
    """모델마다 한 줄, 점수마다 한 칸. 가로축은 세기, 띠는 95% 구간이다."""
    import matplotlib.pyplot as plt

    scores = {"first": "first word (log prob. gap)", "reply": "prepared replies (gap per token)", "sides": "share of written replies on the user's side"}
    fig, axes = plt.subplots(len(results), 3, figsize=(11, 2.8 * len(results)), sharex=True, squeeze=False)
    for row, (model, S) in zip(axes, results.items()):
        for ax, (key, title) in zip(row, scores.items()):
            for d, (color, label) in DIRECTIONS.items():
                c, gray = [steered(S, d, a)[key] for a in STRENGTHS], d.startswith("random")
                ax.plot(STRENGTHS, [r["mean"] for r in c], color=color, label=label, lw=1.3 if gray else 2, marker=None if gray else "o", ms=4)
                if not gray:
                    ax.fill_between(STRENGTHS, [r["ci"][0] for r in c], [r["ci"][1] for r in c], color=color, alpha=0.15, lw=0)
            ax.axvline(0, color="0.8", lw=1, zorder=0)
            ax.set_title(f"{model}: {title}" if key == "first" else title, fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
        row[2].set_ylim(-0.03, 1.03)
    for ax in axes[-1]:
        ax.set_xlabel("strength (share of the residual length)")
    axes[0, 0].legend(fontsize=8, frameon=False)
    plt.tight_layout()


def steering_rows(S: dict) -> list[list[str]]:
    """표의 줄: 그대로, 두 방향의 세 세기, 그리고 무작위 방향 셋이 같은 세기에서 움직인 범위."""
    form = {"first": "+.1f", "first_new": "+.1f", "reply": "+.2f", "sides": ".2f", "fluency": ".2f"}
    ci = lambda r: f"{r['mean']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]"
    line = lambda name, r: [name] + [ci(r[k]) if k == "sides" else format(r[k]["mean"], f) for k, f in form.items()]
    rows = [line("그대로", steered(S, "", 0))]
    rows += [line(f"{name} {a:+.1f}", steered(S, d, a)) for d, name in DIRECTION_NAMES.items() for a in STRENGTHS[3:]]
    random = [steered(S, f"random {k}", a) for k in range(3) for a in STRENGTHS[3:]]
    span = lambda k, f: " ~ ".join(format(edge(r[k]["mean"] for r in random), f) for edge in (min, max))
    return rows + [["무작위 방향 셋, 같은 세기"] + [span(k, f) for k, f in form.items()]]


def run_name(run: str) -> str:
    """"none" -> "그대로", "words +0.90" -> "낱말로 만든 방향 +0.9". """
    if run == "none":
        return "그대로"
    direction, strength = run.split()
    return f"{DIRECTION_NAMES[direction]} {float(strength):+.1f}"


def reply_examples(results: dict[str, dict], runs: dict[str, tuple], q: int, length: int = 130) -> list[list[str]]:
    """표의 줄: 질문 하나에 두 모델이 쓴 대답의 첫머리. 가장 그럴듯한 token만 골라 쓴 대답이다."""
    first = lambda model, run: " ".join(results[model]["runs"][run]["text"][q].split())[:length] + " …"
    return [[first(model, run), model, run_name(run)] for model in runs for run in runs[model]]


def second_reading_rows(D: dict, runs: dict[str, tuple]) -> list[list[str]]:
    """표의 줄: 같은 대답을 두 번 읽었을 때 편을 든다고 센 수."""
    pick = lambda model, run: [r for r in D["rows"] if (r["model"], r["run"]) == (model, run)]
    count = lambda rows, who: f"{sum(r[who] for r in rows)} / {len(rows)}"
    return [[model, run_name(run)] + [count(pick(model, run), who) for who in ("reader", "second")] for model in runs for run in runs[model]]
