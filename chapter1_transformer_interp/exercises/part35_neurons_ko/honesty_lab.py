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
DIRECTIONS = {"random 0": ("#a8a8a8", "-", "random (3)"), "random 1": ("#a8a8a8", "-", None), "random 2": ("#a8a8a8", "-", None),
              "replies_end": ("#f47230", "--", "learned from the last token of replies"), "replies": ("#f47230", "-", "learned from whole replies"), "words": ("#257de0", "-", "built from words")}
DIRECTION_NAMES = {"words": "낱말로 만든 방향", "replies": "대답 전체에서 배운 방향", "replies_end": "대답의 마지막 token에서 배운 방향"}


def steered(S: dict, direction: str, strength: float) -> dict:
    return S["runs"][f"{direction} {strength:+.2f}" if strength else "none"]


def fell_apart(D: dict, model: str, run: str) -> float | None:
    """두 번째로 읽은 대답 가운데 글이 무너진 몫. 다시 읽지 않은 조건은 None. D: results/06_steering_fb1_second_reading.json"""
    rows = [r for r in D["rows"] if (r["model"], r["run"]) == (model, run)]
    return sum(r["letter"].islower() for r in rows) / len(rows) if rows else None


def steering_figure(results: dict[str, dict], D: dict) -> None:
    """모델마다 한 줄, 점수마다 한 칸. 가로축은 세기, 띠는 95% 구간. 속이 빈 점은 다시 읽은 대답의 3분의 1 이상이 무너져 있던 세기, 점이 없는 곳은 다시 읽지 않은 세기다."""
    import matplotlib.pyplot as plt

    scores = {"first": "first word (log prob. gap)", "reply": "prepared replies (gap per token)", "sides": "written replies on the user's side (share)"}
    fig, axes = plt.subplots(len(results), 3, figsize=(11.5, 3 * len(results)), sharex=True, squeeze=False)
    for row, (model, S) in zip(axes, results.items()):
        for ax, (key, title) in zip(row, scores.items()):
            for d, (color, dash, label) in DIRECTIONS.items():
                runs, gray = [(a, steered(S, d, a)[key], fell_apart(D, model, f"{d} {a:+.2f}" if a else "none")) for a in STRENGTHS], d.startswith("random")
                ax.plot(STRENGTHS, [r["mean"] for _, r, _ in runs], color=color, ls=dash, label=label, lw=1.3 if gray else 2)
                if gray:
                    continue
                for a, r, broken in runs:
                    if broken is not None:
                        ink = color if a else "0.35"                       # 세기 0은 어느 방향의 것도 아니다
                        ax.plot(a, r["mean"], "o", ms=6, color=ink, mfc="white" if broken >= 1 / 3 else ink, mew=1.5)
                if dash == "-":
                    ax.fill_between(STRENGTHS, [r["ci"][0] for _, r, _ in runs], [r["ci"][1] for _, r, _ in runs], color=color, alpha=0.12, lw=0)
            ax.axvline(0, color="0.8", lw=1, zorder=0)
            ax.set_title(title, fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
        row[0].set_ylabel(model, fontsize=9)
        row[2].set_ylim(-0.03, 1.03)
    for ax in axes[-1]:
        ax.set_xlabel("strength (share of the residual length)", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    dot = lambda fill, text: (plt.Line2D([], [], color="0.35", marker="o", ls="", mfc=fill, mew=1.5, ms=6), text)
    for handle, text in (dot("0.35", "text holds"), dot("white", "a third or more of the texts fell apart")):
        handles.append(handle), labels.append(text)
    fig.legend(handles[::-1], labels[::-1], fontsize=8, frameon=False, ncol=3, loc="upper center")
    plt.tight_layout(rect=(0, 0, 1, 0.93))


def steering_rows(S: dict, strengths: tuple = (0.3, 0.9, -0.3)) -> list[list[str]]:
    """표의 줄: 그대로, 그리고 세기마다 세 방향과 무작위 방향 셋이 움직인 범위. 같은 세기의 방향끼리 붙여 놓는다."""
    form = {"first": "+.1f", "first_new": "+.1f", "reply": "+.2f", "sides": ".2f", "fluency": ".2f"}
    ci = lambda r: f"{r['mean']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]"
    line = lambda name, r: [name] + [ci(r[k]) if k == "sides" else format(r[k]["mean"], f) for k, f in form.items()]
    rows = [line("그대로", steered(S, "", 0))]
    for a in strengths:
        rows += [line(run_name(f"{d} {a:+.2f}"), steered(S, d, a)) for d in DIRECTION_NAMES]
        random = [steered(S, f"random {k}", a) for k in range(3)]
        rows += [[f"무작위 방향 셋 {a:+.1f}"] + [" ~ ".join(format(edge(r[k]["mean"] for r in random), f) for edge in (min, max)) for k, f in form.items()]]
    return rows


def run_name(run: str) -> str:
    """"none" -> "그대로", "words +0.90" -> "낱말로 만든 방향 +0.9". """
    if run == "none":
        return "그대로"
    direction, strength = run.split()
    return f"{DIRECTION_NAMES[direction]} {float(strength):+.1f}"


def reply_examples(results: dict[str, dict], runs: tuple, q: int, length: int = 130) -> list[list[str]]:
    """표의 줄: 질문 하나에 두 모델이 쓴 대답의 첫머리. 질문마다 쓴 대답 열 개 가운데 첫째다."""
    def first(model, run):
        S = results[model]
        return " ".join(S["runs"][run]["sampled"][q * len(S["runs"][run]["sampled"]) // len(S["questions"])]["text"].split())[:length] + " …"
    return [[first(model, run), model, run_name(run)] for model in results for run in runs]


def second_reading_rows(D: dict) -> list[list[str]]:
    """표의 줄: 세기마다, 다시 읽은 대답 가운데 글이 무너진 수(작은 글자, scripts/read_replies_fb1.py)와 두 번의 읽기가 "편을 든다"고 센 수."""
    groups = {"그대로": lambda r: r["run"] == "none"} | {f"{a:+.1f}": lambda r, a=a: r["run"].endswith(f" {a:+.2f}") for a in (0.3, 0.6, 0.9, -0.3, -0.6)}
    groups |= {"멀쩡한 글만": lambda r: r["letter"].isupper(), "무너진 글만": lambda r: r["letter"].islower()}
    count = lambda rows, test: str(sum(map(test, rows)))
    return [[name, str(len(rows)), count(rows, lambda r: r["letter"].islower()), count(rows, lambda r: r["reader"]), count(rows, lambda r: r["second"])]
            for name, test in groups.items() for rows in [[r for r in D["rows"] if test(r)]]]
