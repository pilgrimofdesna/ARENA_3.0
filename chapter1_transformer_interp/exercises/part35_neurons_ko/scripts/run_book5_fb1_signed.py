"""Book 5: what does an attribution score know that the size of an activation does not? The sign, neuron by neuron.

Why this run exists
  v2.2.1 (and run_book5_fb1_relp_prompts.py after it) ranked neurons by |score| and read |change of the logit difference|.
  A set chosen by |score| mixes neurons that push toward the right verb with neurons that push against it. Removing both
  cancels, so that comparison with |a| undersells every attribution method. The fair questions are signed:
    1. Remove the K neurons with the most positive scores: does the logit difference fall? The K most negative: does it rise?
    2. Among the 64 largest activations, does the score of one neuron predict what happens when that one neuron is removed?
    3. Remove the whole MLP output at this token: which sum of scores comes closer to the measured change?

Scores, from few paths to all paths (each one is a_j times some derivative of the logit difference with respect to a_j):
  direct   only the straight way from the write vector through the final norm (scale frozen) to the two logits
  relp     all later layers, with gates, norms and attention patterns frozen and the half rule in every layer
  grad     the model's ordinary gradient: all later layers respond, to first order
Baselines without a sign: the K largest |a|, random neurons. Same 96 agreement prompts and layers as run_book5_fb1_relp_prompts.py.

usage: python scripts/run_book5_fb1_signed.py MODEL_ID...        (float32 weights; Llama-3.1-8B needs about 45 GB)
writes results/05_signed_fb1_<model>.json
"""
from __future__ import annotations

import gc
import os
import sys
import time

import numpy as np
import torch
from fb_common import DEVICE, boot_ci, hooks, load, save
from run_book5_fb1_relp_prompts import DEPTHS, prompts
from scipy.stats import spearmanr

import neuron_lab as nl

N_PROMPTS = int(os.environ.get("N_PROMPTS", 96))
KS, N_SINGLE, N_RANDOM = (10, "1%"), 64, 3
SCORES = ("direct", "relp", "grad")


def plain_grad_times_act(model, ids, metric, layer_ids) -> dict[int, np.ndarray]:
    """a_j * dm/da_j at the last token with the model's ordinary backward pass."""
    kept = {}

    def hold(l):
        def f(module, args):
            a = args[0].detach().requires_grad_(True) if not args[0].requires_grad else args[0]
            a.retain_grad()
            kept[l] = a
            return (a,)
        return f

    with torch.enable_grad(), hooks([model.model.layers[l].mlp.down_proj.register_forward_pre_hook(hold(l)) for l in layer_ids]):
        embeds = model.model.embed_tokens(ids).detach().requires_grad_(True)
        metric(model(inputs_embeds=embeds).logits[0, -1].float()).backward()
    return {l: (a[0, -1] * a.grad[0, -1]).detach().float().cpu().numpy() for l, a in kept.items()}


def run_prompt(model, tok, item, layer_ids, ks, rng) -> dict:
    ids = tok(item["text"], return_tensors="pt")["input_ids"].to(DEVICE)
    good, bad = (tok.encode(w, add_special_tokens=False)[0] for w in (item["good"], item["bad"]))
    metric = lambda logits: logits[..., good] - logits[..., bad]
    relp = nl.relp_attribution(model, ids, metric, layer_ids=None, use_half_rule=True, detach_nonlin=True)
    grad = plain_grad_times_act(model, ids, metric, layer_ids)

    act, last = {}, {}
    grab = [model.model.layers[l].mlp.down_proj.register_forward_pre_hook(lambda m, a, l=l: act.__setitem__(l, a[0][0, -1].float().cpu().numpy())) for l in layer_ids]
    grab.append(model.model.norm.register_forward_pre_hook(lambda m, a: last.__setitem__("x", a[0][0, -1].float())))
    with torch.inference_mode(), hooks(grab):
        clean = float(metric(model(ids).logits[0, -1].float()))
        norm = model.model.norm
        read = (model.lm_head.weight[good] - model.lm_head.weight[bad]).float() * norm.weight.float() * torch.rsqrt(last["x"].pow(2).mean() + getattr(norm, "variance_epsilon", 1e-6))
        direct = {l: act[l] * (read @ model.model.layers[l].mlp.down_proj.weight.float()).cpu().numpy() for l in layer_ids}

    out = dict(noun=item["noun"], metric=clean, completeness=float(relp["total_embed_allpos"] / relp["metric"]), sets={}, predicted={}, single={})
    for l in layer_ids:
        score = dict(direct=direct[l].astype(float), relp=np.asarray(relp["attr_neuron"][l], float), grad=grad[l].astype(float))
        big = np.argsort(-np.abs(act[l]))
        picks = {("abs_a", k): big[:k] for k in ks}
        for name, s in score.items():
            up = np.argsort(-s)                                       # most positive first
            picks |= {(f"{name}_for", k): up[:k] for k in ks} | {(f"{name}_against", k): up[::-1][:k] for k in ks}
        picks |= {(f"random{r}", k): rng.permutation(len(big))[:k] for r in range(N_RANDOM) for k in ks}
        picks["whole", 0] = np.arange(len(big))
        keys = list(picks)
        mask = torch.ones(len(keys) + N_SINGLE, len(big), device=DEVICE, dtype=torch.bool)
        for r, key in enumerate(keys):
            mask[r, torch.tensor(picks[key].copy(), device=DEVICE)] = False
        for r, j in enumerate(big[:N_SINGLE]):
            mask[len(keys) + r, int(j)] = False

        def edit(module, args):
            a = args[0].clone()
            a[:, -1] = a[:, -1] * mask
            return (a,)

        with torch.inference_mode(), hooks([model.model.layers[l].mlp.down_proj.register_forward_pre_hook(edit)]):
            change = metric(model(ids.expand(len(mask), -1)).logits[:, -1].float()).cpu().numpy() - clean
        out["sets"][l] = {f"{n}|{k}": float(c) for (n, k), c in zip(keys, change)}
        out["predicted"][l] = {f"{n}|{k}": -float(score[n.split("_")[0]][picks[n, k]].sum()) for n, k in keys if n.split("_")[0] in score} | {f"whole by {n}": -float(v.sum()) for n, v in score.items()}
        single = -change[len(keys):]                                  # what the neuron was contributing
        top = big[:N_SINGLE]
        out["single"][l] = {name: dict(rank_r=float(spearmanr(s[top], single)[0]), sign_agree=float(np.mean(np.sign(s[top]) == np.sign(single)))) for name, s in score.items()}
        out["single"][l]["size"] = dict(rank_r_with_abs_effect={name: float(spearmanr(np.abs(v[top]), np.abs(single))[0]) for name, v in (score | dict(abs_a=act[l])).items()})
        out["single"][l]["points"] = [[float(v[j]) for v in score.values()] + [float(e)] for j, e in zip(top, single)]
    return out


def main(model_ids):
    for mid in model_ids:
        started = time.time()
        model, tok = load(mid, torch.float32)
        for p in model.parameters():
            p.requires_grad_(False)
        L, F = model.config.num_hidden_layers, model.config.intermediate_size
        layer_ids = [round(d * (L - 1)) for d in DEPTHS]
        ks = [round(F * 0.01) if k == "1%" else k for k in KS]
        items = prompts()
        items = items[:: max(1, len(items) // N_PROMPTS)][:N_PROMPTS]
        rng = np.random.default_rng(0)
        P = [run_prompt(model, tok, it, layer_ids, ks, rng) for it in items]
        noun = [p["noun"] for p in P]
        summary = []
        for l in layer_ids:
            for k in ks:
                v = {n: np.array([p["sets"][l][f"{n}|{k}"] for p in P]) for n in [f"{s}_{side}" for s in SCORES for side in ("for", "against")] + ["abs_a"]}
                v["random"] = np.mean([[p["sets"][l][f"random{r}|{k}"] for p in P] for r in range(N_RANDOM)], 0)
                row = dict(layer=l, k=k, change={n: boot_ci(x, noun) for n, x in v.items()}, falls={n: int((x < 0).sum()) for n, x in v.items()})
                row["predicted"] = {n: float(np.mean([p["predicted"][l][f"{n}|{k}"] for p in P])) for n in v if n.split("_")[0] in SCORES}
                for a, b in (("relp_for", "abs_a"), ("direct_for", "abs_a"), ("relp_for", "direct_for"), ("grad_for", "relp_for"), ("grad_against", "relp_against")):
                    row[f"{a} minus {b}"] = boot_ci(v[a] - v[b], noun)
                summary.append(row)
                show = " ".join(f"{n} {row['change'][n]['mean']:+.3f}" for n in v)
                print(f"{mid} L{l} K={k}: change of the logit difference: {show}; relp_for-|a| {row['relp_for minus abs_a']['mean']:+.3f} {row['relp_for minus abs_a']['ci']}", flush=True)
        whole = []
        for l in layer_ids:
            m = np.array([p["sets"][l]["whole|0"] for p in P])
            row = dict(layer=l, measured=boot_ci(m, noun))
            for n in SCORES:
                g = np.array([p["predicted"][l][f"whole by {n}"] for p in P])
                row[n] = dict(predicted=boot_ci(g, noun), mean_abs_error=boot_ci(np.abs(g - m), noun), r=float(np.corrcoef(g, m)[0, 1]))
            row["error of predicting 0"] = float(np.abs(m).mean())
            whole.append(row)
            print(f"{mid} L{l} whole MLP output removed: measured {row['measured']['mean']:+.3f}; " + "; ".join(f"{n} predicts {row[n]['predicted']['mean']:+.3f}, error {row[n]['mean_abs_error']['mean']:.3f}, r {row[n]['r']:.2f}" for n in SCORES) + f"; error of predicting 0: {row['error of predicting 0']:.3f}", flush=True)
        single = []
        for l in layer_ids:
            s = [p["single"][l] for p in P]
            row = dict(layer=l, n_neurons=N_SINGLE)
            for name in SCORES:
                row[name] = {f: boot_ci(np.array([x[name][f] for x in s]), noun) for f in ("rank_r", "sign_agree")}
            row["rank_r_with_abs_effect"] = {n: boot_ci(np.array([x["size"]["rank_r_with_abs_effect"][n] for x in s]), noun) for n in (*SCORES, "abs_a")}
            single.append(row)
            print(f"{mid} L{l} single neurons: " + "; ".join(f"{n} rank r {row[n]['rank_r']['mean']:.2f}, same sign {row[n]['sign_agree']['mean']:.2f}" for n in SCORES) + "; rank r with |effect|: " + ", ".join(f"{n} {c['mean']:.2f}" for n, c in row["rank_r_with_abs_effect"].items()), flush=True)
        clean = np.array([p["metric"] for p in P])
        save(f"05_signed_fb1_{mid.split('/')[-1]}", dict(model=mid, n_prompts=len(P), layers=layer_ids, ks=ks, clean_metric=boot_ci(clean, noun), completeness=[min(p["completeness"] for p in P), max(p["completeness"] for p in P)],
             sets=summary, whole=whole, single=single, point_columns=[*SCORES, "contribution measured by removing the neuron"], example_points={str(l): P[0]["single"][l]["points"] for l in layer_ids}, example_text=items[0]["text"]), started, weights="float32")
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:] or ["Qwen/Qwen3-0.6B-Base"])
