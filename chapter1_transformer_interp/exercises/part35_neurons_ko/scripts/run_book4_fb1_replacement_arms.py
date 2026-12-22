"""Book 4, replacing a neuron by what its description predicts: what do the missing baselines score?

v2.2.1 turns a judge's 0-9 rating into an activation with an isotonic map fitted on six neurons, and reports the share of the
zero-ablation KL that is recovered: own description .48, another neuron's description .41. In that map a rating of 0 becomes
0.18 of the neuron's top activation, not 0. So a judge who answers 0 everywhere is still paid for a well chosen constant, and
the two scores cannot be read as "what the text knows". This run adds arms that know nothing about the text:

    constant       the mean calibrated activation, the same for every item
    always_zero    what the isotonic map gives a judge who always answers 0
    shuffled       the own ratings, permuted among the items of the same neuron (mean of 3 permutations)
    token_table    mean activation of the marked token in the fitting text, no context
    own_mid/other_mid   the v1 map: rating 0 -> 0, rating k -> middle of bin k

Same 188 items, neurons, ratings and calibration split as results/04_taskD_fp32_v21.json. Weights in fp32.

    python scripts/run_book4_fb1_replacement_arms.py      (Qwen3-4B, about 20 GB of GPU memory, a few minutes)
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
from fb_common import BOOK, DEVICE, boot_ci, hooks, load, save
from sklearn.isotonic import IsotonicRegression

import neuron_lab as nl

SMOKE = os.environ.get("SMOKE") == "1"
MODEL = "Qwen/Qwen3-0.6B-Base" if SMOKE else "Qwen/Qwen3-4B"
BANDS = {"strong": "강", "middle": "중", "near_miss": "아슬아슬", "far": "먼"}

read = lambda p: json.loads((BOOK / "llm_cache" / p).read_text(encoding="utf-8"))
ratings = lambda p: {r["id"]: int(r["level"]) for r in read(p)["ratings"]}


def activations(model, chunks, layer: int, neurons: list[int], batch: int = 8) -> np.ndarray:
    """[N, T, len(neurons)] activations of the given neurons."""
    got = []
    grab = lambda module, args: got.append(args[0][..., neurons].float().cpu())
    with hooks([nl.layers(model)[layer].mlp.down_proj.register_forward_pre_hook(grab)]), torch.inference_mode():
        for s in range(0, len(chunks), batch):
            model.model(chunks[s:s + batch].to(DEVICE))
    return torch.cat(got).numpy()


def main():
    t0 = time.time()
    items, units = read("descriptions/_secret_eval_items.json"), read("descriptions/_secret_map.json")
    own, other = ratings("gemini_audit/D_own_flash.json"), ratings("gemini_audit/D_other_flash.json")
    ids = [i for i in sorted(items) if items[i]["pos_t"] < 40][:6] if SMOKE else sorted(items)
    model, tok = load(MODEL, torch.float32)
    layer = 5 if SMOKE else units["layer"]
    fit_text = nl.wikitext_chunks(tok, "validation", n=1 if SMOKE else 140, T=256, n_paragraphs=3000)
    test_text = nl.wikitext_chunks(tok, "test", n=60, T=256, n_paragraphs=3000)

    neurons = sorted({items[i]["neuron"] for i in ids})
    column = {n: c for c, n in enumerate(neurons)}
    real = {n: n % model.config.intermediate_size for n in neurons}              # only differs in the smoke test
    info = {v["neuron"]: v for v in units["mapping"].values()}
    sign, top = (np.array([info[items[i]["neuron"]][k] for i in ids]) for k in ("sign", "top"))
    band, neuron = np.array([items[i]["band"] for i in ids]), np.array([items[i]["neuron"] for i in ids])
    chunk, pos = (np.array([items[i][k] for i in ids]) for k in ("chunk_n", "pos_t"))
    col = np.array([column[n] for n in neuron])

    used, row = np.unique(chunk, return_inverse=True)
    actual = activations(model, test_text[used, :pos.max() + 1], layer, list(real.values()))[row, pos, col]
    stored = np.array([items[i]["raw_act"] for i in ids])
    print(f"stored bf16 activation vs this run: largest difference {np.abs(actual - stored).max():.3f}", flush=True)
    assert SMOKE or np.abs(actual - stored).max() < 0.15, "the test text or the neurons are not the ones that were rated"

    calib = np.isin(neuron, neurons[:6])                                         # the same six neurons as in v2 and v2.1
    share = np.maximum(0, sign * stored) / top
    r_own, r_other = np.array([own[i] for i in ids]), np.array([other[i] for i in ids])
    iso = IsotonicRegression(y_min=0, y_max=1.5, out_of_bounds="clip").fit(r_own[calib], share[calib])
    mid = lambda r: np.where(r == 0, 0, (r + 0.5) / 10)
    level = np.array([items[i]["true_level"] for i in ids])

    a_fit = activations(model, fit_text, layer, list(real.values()))[:, 1:]      # token table, without position 0
    tokens = fit_text[:, 1:].numpy()
    table = np.zeros(len(ids))
    for j in range(len(ids)):
        same = tokens == int(test_text[chunk[j], pos[j]])
        table[j] = (a_fit[..., col[j]][same].mean() if same.any() else a_fit[..., col[j]].mean()) * sign[j] / top[j]

    arms = dict(ceiling=mid(level), own=iso.predict(r_own), other=iso.predict(r_other), own_mid=mid(r_own), other_mid=mid(r_other),
                always_zero=np.full(len(ids), iso.predict([0])[0]), constant=np.full(len(ids), share[calib].mean()), token_table=table)
    rng = np.random.default_rng(0)
    for k in range(3):
        shuffled = r_own.copy()
        for n in neurons:
            at = np.flatnonzero(neuron == n)
            shuffled[at] = r_own[rng.permutation(at)]
        arms[f"shuffled_{k}"] = iso.predict(shuffled)
    values = {name: v * sign * top for name, v in arms.items()} | dict(zero=np.zeros(len(ids)), no_op=actual)
    triples = [(real[n], int(c), int(p)) for n, c, p in zip(neuron, chunk, pos)]
    with torch.inference_mode():
        out = nl.replace_at(model, test_text, layer, triples, values, window=1, batch_size=4)
    kl = {name: r["kl_at"] for name, r in out.items()}
    kl["shuffled"] = np.mean([kl.pop(f"shuffled_{k}") for k in range(3)], axis=0)

    masks = {"all": np.ones(len(ids), bool), "heldout": ~calib} | {k: band == b for k, b in BANDS.items()}
    masks["strong_heldout"] = masks["strong"] & ~calib
    summary = {}
    for name, m in masks.items():
        less = lambda a, b: boot_ci(kl[a][m] - kl[b][m], neuron[m])              # negative: arm a is closer to the original model
        summary[name] = dict(n=int(m.sum()), mean_kl={k: v[m].mean() for k, v in kl.items()},
                             recovery={k: 1 - v[m].mean() / kl["zero"][m].mean() for k, v in kl.items() if k != "zero"},
                             own_minus={b: less("own", b) for b in ("zero", "other", "constant", "always_zero", "shuffled", "token_table")},
                             own_mid_minus_other_mid=less("own_mid", "other_mid"))
        print(f"{name:14s} n={m.sum():3d} zero {summary[name]['mean_kl']['zero']:.2e} | " +
              " ".join(f"{k} {v:+.2f}" for k, v in summary[name]["recovery"].items()), flush=True)
    save("04_replacement_arms_fb1", dict(
        model=MODEL, layer=layer, summary=summary, rating_to_share_of_top=iso.predict(np.arange(10)), constant_share=share[calib].mean(),
        items=dict(neuron=neuron, band=band.tolist(), calibration=calib, actual_share=sign * actual / top, rating_own=r_own, rating_other=r_other),
        per_item_kl=kl), t0, weights="fp32", kl="next token at the replaced position", interval="95% bootstrap over neurons")


if __name__ == "__main__":
    main()
