"""Book 6: when is the true/false answer available at the answer position? Remove whole updates of a block of layers.

Why this run exists
  v2.2 removed the eight MLPs of layers 16-23, saw AUROC 0.997, and concluded that the answer "is already in the residual
  stream before layer 16". That does not follow: attention in layers 16-23 was left running and can bring the answer in.
  The conclusion needs the attention updates removed as well.

What it does: 120 city statements, "Determine if the following fact is true or false. ... Answer (TRUE or FALSE):".
A block's update is removed by making the MLP and/or attention output 0, at the last token only or at every token.
  mlp / attn / both     which update is removed
  last / all            at the answer position only, or at every position
  sealed                both updates of the block at the last token, plus attention of every later layer at the last token:
                        from then on nothing new can reach the answer position, so what is read out was there before the block
A sliding block of 4 layers and a "sealed from layer s" sweep show where the answer arrives.
p_tf (probability on TRUE or FALSE as next token) tells a lost answer from a broken model.

usage: python scripts/run_book6_fb1_layer_bypass.py [MODEL_ID]      (Llama-3.1-8B-Instruct, bf16, 16 GB for weights)
writes results/06_layer_bypass_fb1.json
"""
from __future__ import annotations

import csv
import os
import sys
import time

import numpy as np
import torch
from fb_common import BOOK, DEVICE, boot_ci, hooks, load, save
from scipy.stats import rankdata

SMOKE = bool(int(os.environ.get("SMOKE", 0)))


def auroc(y, s) -> float:
    y, r = np.asarray(y, bool), rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def statements(n: int = 120) -> list[dict]:
    """The same 120 held-out city statements as run_v21_vast.py (seed 0, last fifth of the shuffled cities)."""
    path = next(p for p in (BOOK / "cache/cities.csv", *BOOK.parent.glob("part31_linear_probes_ko/data/**/cities.csv")) if p.exists())
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    cities = sorted({r["city"] for r in rows})
    np.random.default_rng(0).shuffle(cities)
    held_out = set(cities[int(0.8 * len(cities)):])
    return [r for r in rows if r["city"] in held_out][:n]


def removal(model, mlp=(), attn=(), where="last"):
    """Hooks that set the MLP / attention update of the given layers to 0 at the last token or at every token."""
    def zero(module, args, out):
        y = (out[0] if isinstance(out, tuple) else out).clone()
        y[:, -1 if where == "last" else slice(None)] = 0
        return (y, *out[1:]) if isinstance(out, tuple) else y

    B = model.model.layers
    return hooks([B[l].mlp.register_forward_hook(zero) for l in mlp] + [B[l].self_attn.register_forward_hook(zero) for l in attn])


@torch.inference_mode()
def answer(model, ids, true_id, false_id) -> tuple[float, float]:
    z = model(ids).logits[0, -1].float()
    p = z.softmax(-1)
    return float(z[true_id] - z[false_id]), float(p[true_id] + p[false_id])


def main(mid):
    started = time.time()
    model, tok = load(mid)
    L = model.config.num_hidden_layers
    items = statements(8 if SMOKE else 120)
    y, city = np.array([int(r["label"]) for r in items]), [r["city"] for r in items]
    true_id, false_id = (tok.encode(w, add_special_tokens=False)[0] for w in (" TRUE", " FALSE"))
    ids = [tok(f"Determine if the following fact is true or false.\nStatement: {r['statement']}\nAnswer (TRUE or FALSE):", return_tensors="pt")["input_ids"].to(DEVICE) for r in items]

    block, later = list(range(L // 2, L // 2 + 8)), list(range(L // 2 + 8, L))
    C = {"nothing removed": {}}
    for where in ("last", "all"):
        C[f"mlp | {where}"] = dict(mlp=block, where=where)
        C[f"attn | {where}"] = dict(attn=block, where=where)
        C[f"both | {where}"] = dict(mlp=block, attn=block, where=where)
    C["sealed | last"] = dict(mlp=block, attn=block + later, where="last")
    for s in range(0, L - 3, 8 if SMOKE else 2):
        C[f"window of 4 from {s} | last"] = dict(mlp=range(s, s + 4), attn=range(s, s + 4), where="last")
    for s in range(0, L + 1, 8 if SMOKE else 1):                   # from layer s on, no attention writes at the answer position; MLPs still run
        C[f"no attention from {s} | last"] = dict(attn=range(s, L), where="last")

    out = {}
    for name, c in C.items():
        r = []
        for x in ids:
            with removal(model, **c):
                r.append(answer(model, x, true_id, false_id))
        margin, p_tf = np.array(r).T
        right = (margin > 0).astype(int) == y
        out[name] = dict(accuracy=boot_ci(right, city), auroc=auroc(y, margin), p_true_or_false=float(np.median(p_tf)), margin=margin)
        print(f"{name:28s} acc {right.mean():.3f}  AUROC {out[name]['auroc']:.3f}  p(TRUE or FALSE) {np.median(p_tf):.3f}", flush=True)
    save("06_layer_bypass_fb1", dict(model=mid, n_layers=L, block=[block[0], block[-1]], labels=y, city=city, conditions=out), started, weights="bf16")


if __name__ == "__main__":
    main((sys.argv[1:] or ["meta-llama/Llama-3.1-8B-Instruct"])[0])
