"""Book 3: keep the top K neurons per token, next to the paper's own control (keep K random neurons), with per-chunk values.

Why this run exists
  1. v2 dropped the random-K control for the Base models. Without it "loss barely rises" has nothing to be compared with.
  2. v2.2 printed the KL 0.1 / 0.2 crossings as single numbers. All models are read on the same test chunks, so the
     spread over chunks is available, and two models can be compared chunk by chunk (paired bootstrap).

What it does: for each model, zero every MLP neuron except K per layer and token (|a| largest, or K random ones) in all
layers at once. Reports mean loss and KL(original || edited) for each chunk.

usage: python scripts/run_book3_fb1_scaling.py            (RTX 5070 Ti, bf16 weights, float32 loss and KL)
writes results/03_scaling_fb1.json
"""
from __future__ import annotations

import gc
import os
import time

import numpy as np
import torch
from fb_common import BOOK, DEVICE, hooks, load, save

MODELS = {
    "0.6B-Base": "Qwen/Qwen3-0.6B-Base",
    "1.7B-Base": "Qwen/Qwen3-1.7B-Base",
    "4B-Base": "Qwen/Qwen3-4B-Base",
    "4B-post": "Qwen/Qwen3-4B",
}
FRACS = [0.02, 0.05, 0.078, 0.12, 0.16, 0.22, 0.30, 0.40, 0.55, 0.70]
N_CHUNKS, SEQ = 32, 256
SMOKE = bool(int(os.environ.get("SMOKE", 0)))


def test_chunks(tok) -> torch.Tensor:
    """Same text and same cut as run_book3_v21_local.py (wikitext-103 test, no BOS, headings kept)."""
    import pandas as pd

    texts = pd.read_parquet(BOOK / "cache/wikitext103_test.parquet")["text"].tolist()
    texts = [t for t in texts if isinstance(t, str) and len(t.strip()) > 30]
    ids = tok("\n\n".join(texts[:800]), return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    return ids[: N_CHUNKS * SEQ].reshape(N_CHUNKS, SEQ)


def keep_k(model, k: int, how: str, gen: torch.Generator):
    """Hooks that keep K neurons per layer and token and set the rest to 0. how: 'top' (largest |a|) or 'random'."""
    def edit(module, args):
        a = args[0]
        score = a.abs() if how == "top" else torch.rand(a.shape, device=a.device, generator=gen)
        keep = torch.zeros_like(a, dtype=torch.bool).scatter_(-1, score.topk(k, dim=-1).indices, True)
        return (a * keep,)

    return hooks([b.mlp.down_proj.register_forward_pre_hook(edit) for b in model.model.layers])


@torch.inference_mode()
def measure(model, chunks, conditions: dict, bs: int) -> tuple[np.ndarray, dict]:
    """Returns the clean loss per chunk and, for each condition, loss and KL per chunk."""
    clean, out = [], {name: dict(loss=[], kl=[]) for name in conditions}
    for s in range(0, len(chunks), bs):
        x = chunks[s : s + bs].to(DEVICE)
        nll = lambda lp: -lp.gather(-1, x[:, 1:, None])[..., 0].mean(1)
        p = model(x).logits[:, :-1].float().log_softmax(-1)
        clean.append(nll(p).cpu())
        for name, ctx in conditions.items():
            with ctx():
                q = model(x).logits[:, :-1].float().log_softmax(-1)
            out[name]["loss"].append(nll(q).cpu())
            out[name]["kl"].append((p.exp() * (p - q)).sum(-1).mean(1).cpu())
            del q
    cat = lambda v: torch.cat(v).double().numpy()
    return cat(clean), {n: {k: cat(v) for k, v in d.items()} for n, d in out.items()}


def crossing(fracs, values, budget):
    """Kept fraction at which a falling curve reaches `budget`, by straight-line interpolation in log-log axes."""
    lf, lv = np.log(fracs), np.log(np.maximum(values, 1e-6))
    for i in range(len(fracs) - 1):
        if values[i] >= budget >= values[i + 1]:
            t = (np.log(budget) - lv[i]) / (lv[i + 1] - lv[i])
            return float(np.exp(lf[i] + t * (lf[i + 1] - lf[i])))
    return np.nan


def crossings(R: dict, n: int = 4000) -> dict:
    """Crossings for three budgets, with one shared chunk resampling so that model differences are paired."""
    budgets = {"loss+3%": ("loss", 0.03), "KL 0.1": ("kl", 0.1), "KL 0.2": ("kl", 0.2)}
    pick = np.random.default_rng(0).integers(0, N_CHUNKS, (n, N_CHUNKS))
    pick = np.concatenate([np.arange(N_CHUNKS)[None], pick])          # row 0 = the data itself
    draws, out = {}, {}
    for m, r in R.items():
        clean = np.array(r["clean_loss"])
        for b, (what, target) in budgets.items():
            cur = np.array([row[what] for row in r["top"]])           # [fraction, chunk]
            mean = cur[:, pick].mean(-1).T                            # [draw, fraction]
            y = mean / clean[pick].mean(-1)[:, None] - 1 if what == "loss" else mean
            draws[m, b] = np.array([crossing(FRACS, v, target) for v in y])
            lo, hi = np.nanpercentile(draws[m, b][1:], [2.5, 97.5])
            f = draws[m, b][0]
            out.setdefault(m, {})[b] = dict(frac=f, ci=[lo, hi], neurons_per_token=int(round(f * r["n_neurons"])) if np.isfinite(f) else None)
    pairs = {}
    for a, b_ in (("1.7B-Base", "0.6B-Base"), ("4B-Base", "0.6B-Base"), ("4B-Base", "1.7B-Base"), ("4B-post", "4B-Base")):
        if a not in R or b_ not in R:
            continue
        for b in budgets:
            d = draws[a, b] - draws[b_, b]
            lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
            pairs.setdefault(f"{a} minus {b_}", {})[b] = dict(diff=d[0], ci=[lo, hi])
    return dict(per_model=out, paired_difference=pairs)


def main():
    started, R = time.time(), {}
    for short, mid in list(MODELS.items())[: 1 if SMOKE else None]:
        model, tok = load(mid)
        F = model.config.intermediate_size
        gen = torch.Generator(device=DEVICE).manual_seed(0)
        fr = FRACS[::4] if SMOKE else FRACS
        ks = [max(1, round(F * f)) for f in fr]
        cond = {(how, k): (lambda how=how, k=k: keep_k(model, k, how, gen)) for how in ("top", "random") for k in ks}
        ch = test_chunks(tok)[: 2 if SMOKE else None]
        clean, out = measure(model, ch, cond, bs=4 if "4B" in mid else 8)
        R[short] = dict(model=mid, n_layers=model.config.num_hidden_layers, F=F, n_neurons=F * model.config.num_hidden_layers, clean_loss=clean,
                        **{how: [dict(frac=f, k=k, **out[how, k]) for f, k in zip(fr, ks)] for how in ("top", "random")})
        for how in ("top", "random"):
            print(short, how, [f"{r['frac']:.3f}: {r['loss'].mean() / clean.mean() - 1:+.1%} KL {r['kl'].mean():.3f}" for r in R[short][how]], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    payload = dict(models=R) if SMOKE else dict(models=R, crossings=crossings(R))
    save("03_scaling_fb1", payload, started, text="wikitext-103 test, 32 chunks x 256 tokens, no BOS", weights="bf16", loss_and_kl="float32", random_control="1 draw per layer and token, seed 0")


if __name__ == "__main__":
    main()
