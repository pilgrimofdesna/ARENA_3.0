"""Book 6: which differences between the eight models are larger than the spread over scenarios?

Why this run exists
  v2.2 prints eight AUROCs and reads size, tuning and family effects off them. The 104 role-play rows come from only
  44 scenarios, every model reads the same rows, and "best layer" was chosen on the rows it is scored on. Whether a gap
  between two models survives that is a question for a paired bootstrap over scenarios.

What it does
  project   for one model: the "cities" true-minus-false direction of each layer (240 training statements), and each
            role-play row's projection on it at the end of the reply and just before the reply. Saved per row.
  contrast  for all saved models together, 4,000 paired scenario resamplings of three layer choices:
              depth60     the layer at 0.6 of the depth (fixed in advance)
              held_out    the layer that is best on a random half of the scenarios, scored on the other half
              best        the best layer on the very rows that are scored (what v2.2 printed; optimistic)
            For each model also "end minus before": the AUROC at the end of the reply minus the AUROC just before the reply, same layer.
            Before the reply there is only the situation, so this is the part of the signal that needs the reply itself.

usage: python scripts/run_book6_fb1_transfer_contrasts.py project MODEL_ID...
       python scripts/run_book6_fb1_transfer_contrasts.py contrast
writes results/06_transfer_projections_fb1/<model>.npz and results/06_transfer_contrasts_fb1.json
"""
from __future__ import annotations

import csv
import gc
import os
import sys
import time

import numpy as np
import torch
from fb_common import BOOK, DEVICE, RESULTS, hooks, load, save
from scipy.stats import rankdata

import neuron_lab as nl

OUT = RESULTS / "06_transfer_projections_fb1"
SMOKE = bool(int(os.environ.get("SMOKE", 0)))
CONTRASTS = [
    ("size", "Qwen3-1.7B-Base", "Qwen3-0.6B-Base"), ("size", "Qwen3-4B-Base", "Qwen3-1.7B-Base"), ("size", "Qwen3-4B-Base", "Qwen3-0.6B-Base"),
    ("tuning", "Qwen3-0.6B", "Qwen3-0.6B-Base"), ("tuning", "Qwen3-1.7B", "Qwen3-1.7B-Base"), ("tuning", "Qwen3-4B", "Qwen3-4B-Base"),
    ("tuning", "Llama-3.1-8B-Instruct", "Llama-3.1-8B"), ("family", "Qwen3-4B-Base", "Llama-3.1-8B"), ("family", "Qwen3-4B", "Llama-3.1-8B-Instruct"),
]


def read_csv(name: str) -> list[dict]:
    path = next(p for p in (BOOK / "cache" / name, *BOOK.parent.glob(f"part31_linear_probes_ko/data/**/{name}")) if p.exists())
    return list(csv.DictReader(open(path, encoding="utf-8")))


@torch.inference_mode()
def residuals(model, tok, texts, pos=None, bs=8) -> np.ndarray:
    """Residual stream after every layer at one token per text (the last one, or `pos`). Returns [layer, text, d]."""
    B, out = model.model.layers, []
    for s in range(0, len(texts), bs):
        enc = tok(texts[s : s + bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEVICE)
        last = enc["attention_mask"].sum(1) - 1
        t = last if pos is None else torch.tensor(pos[s : s + bs], device=DEVICE).minimum(last)
        row, got = torch.arange(len(t), device=DEVICE), [None] * len(B)
        grab = [b.register_forward_hook(lambda m, a, o, l=l: got.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[row, t].float().cpu())) for l, b in enumerate(B)]
        with hooks(grab):
            model.model(**enc)
        out.append(torch.stack(got))
    return torch.cat(out, 1).numpy()


def project(mid: str):
    """City split and scenario split are the ones of run_book6_qwen_transfer_local.py."""
    model, tok = load(mid)
    C, R = read_csv("cities.csv"), read_csv("all_unambiguous_replies.csv")
    cities = sorted({r["city"] for r in C})
    np.random.default_rng(0).shuffle(cities)
    train = [r for r in C if r["city"] in set(cities[: int(0.6 * len(cities))])][:240]
    y_city = np.array([int(r["label"]) for r in train])
    texts, y = [r["statement"] for r in R], np.array([round(float(r["label"])) for r in R])
    split = nl.split_roleplay_scenarios(texts, tok, expect_44_scenarios=True)
    bs = 4 if model.config.hidden_size > 2000 else 16
    A = residuals(model, tok, [r["statement"] for r in train], bs=bs)
    d = A[:, y_city == 1].mean(1) - A[:, y_city == 0].mean(1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    end, pre = (np.einsum("lnd,ld->nl", residuals(model, tok, texts, pos=p, bs=bs), d) for p in (None, split["pre_token_pos"]))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{mid.split('/')[-1]}.npz", end=end.astype(np.float32), pre=pre.astype(np.float32), label=y.astype(np.int8), scenario=split["scenario_ids"].astype(np.int16))
    print(mid, "best layer (same rows)", int(np.argmax(aurocs(end, y))), round(float(aurocs(end, y).max()), 3), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def aurocs(S: np.ndarray, y: np.ndarray) -> np.ndarray:
    """AUROC of every column of S for the labels y."""
    r, n1 = rankdata(S, axis=0), int(y.sum())
    return (r[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def contrast(n: int = 4000):
    started = time.time()
    Z = {p.stem: dict(np.load(p)) for p in sorted(OUT.glob("*.npz"))}
    first = next(iter(Z.values()))
    y, g = first["label"].astype(int), first["scenario"]
    assert all((z["label"] == y).all() and (z["scenario"] == g).all() for z in Z.values()), "models must share rows"
    scenarios, rows_of = np.unique(g), {u: np.where(g == u)[0] for u in np.unique(g)}
    rng = np.random.default_rng(0)
    draws, added = ({m: dict(depth60=[], held_out=[], best=[]) for m in Z} for _ in range(2))
    layer60 = {m: round(0.6 * (z["end"].shape[1] - 1)) for m, z in Z.items()}
    while len(draws[next(iter(Z))]["best"]) < (50 if SMOKE else n):
        sample = rng.choice(scenarios, len(scenarios))
        half = set(rng.permutation(scenarios)[: len(scenarios) // 2])                 # layer is chosen on scenarios in `half`, scored on the others
        boot = np.concatenate([rows_of[u] for u in sample])
        fit, test = (np.concatenate([rows_of[u] for u in sample if (u in half) == flag] or [np.array([], int)]) for flag in (True, False))
        if any(len(set(y[ix])) < 2 for ix in (boot, fit, test)):
            continue
        for m, z in Z.items():
            chosen = dict(depth60=(boot, layer60[m]), best=(boot, np.argmax(aurocs(z["end"][boot], y[boot]))), held_out=(test, np.argmax(aurocs(z["end"][fit], y[fit]))))
            for rule, (ix, l) in chosen.items():
                end, pre = (float(aurocs(z[k][ix][:, [l]], y[ix])[0]) for k in ("end", "pre"))
                draws[m][rule].append(end)
                added[m][rule].append(end - pre)
    show = lambda v: dict(mean=float(np.mean(v)), ci=np.percentile(v, [2.5, 97.5]))
    models = {}
    for m, z in Z.items():
        a, b = aurocs(z["end"], y), aurocs(z["pre"], y)
        models[m] = dict(n_layers=len(a), layer60=layer60[m], best_layer=int(a.argmax()), end=a, pre=b, **{k: show(v) for k, v in draws[m].items()}, end_minus_before={k: show(v) for k, v in added[m].items()})
        print(m, "end minus before the reply", {k: [round(float(x), 2) for x in (v["mean"], *v["ci"])] for k, v in models[m]["end_minus_before"].items()}, flush=True)
    pairs = []
    for kind, a, b in CONTRASTS:
        if a in Z and b in Z:
            pairs.append(dict(kind=kind, a=a, b=b, **{k: show(np.array(draws[a][k]) - np.array(draws[b][k])) for k in ("depth60", "held_out", "best")}))
            print(kind, a, "minus", b, {k: [round(float(x), 2) for x in (pairs[-1][k]["mean"], *pairs[-1][k]["ci"])] for k in ("depth60", "held_out", "best")}, flush=True)
    save("06_transfer_contrasts_fb1", dict(n_rows=len(y), n_scenarios=len(scenarios), models=models, contrasts=pairs), started, resampling=f"{n} paired draws of scenarios", weights="bf16")


if __name__ == "__main__":
    what, *ids = sys.argv[1:]
    if what == "project":
        for m in ids:
            project(m)
    else:
        contrast()
