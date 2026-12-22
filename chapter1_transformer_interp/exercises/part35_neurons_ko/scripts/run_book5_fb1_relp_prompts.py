"""Book 5: does RelP pick neurons that move the answer more than the largest activations do? More prompts, layers and models.

Why this run exists
  v2.2 compared the two rankings on 16 prompts and one layer of one model. The interval of the paired difference only just
  excluded 0 (K=10) and the sign was the other way round in Qwen3-0.6B-Base. 16 prompts can't carry "clearly better".

What it does: 96 agreement prompts ("The key near the cabinets" -> is / are; 24 nouns x singular and plural x two verbs).
For each prompt, layer and K it zeroes K neurons at the last token and reads
  d_metric  |change of logit(correct verb) - logit(wrong verb)|, the quantity RelP explains
  kl        KL(original || edited) of the whole next-token distribution
Rankings: RelP (all layers in one backward pass), |a|, |a| x length of the write vector, and random sets (mean of 5).
It also stores the change RelP predicts for its own set (sum of its scores) next to the measured change.
Intervals resample nouns, because prompts with the same noun are not independent.

usage: python scripts/run_book5_fb1_relp_prompts.py MODEL_ID...        (float32 weights; Llama-3.1-8B needs about 45 GB)
writes results/05_relp_prompts_fb1_<model>.json
"""
from __future__ import annotations

import gc
import os
import sys
import time

import numpy as np
import torch
from fb_common import DEVICE, boot_ci, hooks, load, save

import neuron_lab as nl

NOUNS = """key keys|author authors|box boxes|list lists|leader leaders|picture pictures|color colors|sound sounds|report reports|window windows|teacher teachers|road roads
letter letters|friend friends|engine engines|garden gardens|manager managers|house houses|ship ships|student students|lamp lamps|village villages|pilot pilots|table tables""".replace("\n", "|").split("|")
BETWEEN = [("near", "cabinet", "cabinets"), ("behind", "tree", "trees"), ("next to", "chair", "chairs"), ("beside", "tower", "towers"), ("from", "museum", "museums"), ("with", "sign", "signs")]
VERBS = [(" is", " are"), (" has", " have")]
DEPTHS, KS, N_RANDOM = (0.4, 0.5, 0.6, 0.75), (10, 50, "1%"), 5
SMOKE = bool(int(os.environ.get("SMOKE", 0)))


def prompts() -> list[dict]:
    """The noun between subject and verb always has the other number, so the nearest noun points to the wrong verb."""
    out = []
    for i, pair in enumerate(NOUNS):
        for plural, noun in enumerate(pair.split()):
            for j, (sing_verb, plur_verb) in enumerate(VERBS):
                prep, one, many = BETWEEN[(i + 2 * j + plural) % len(BETWEEN)]
                good, bad = (plur_verb, sing_verb) if plural else (sing_verb, plur_verb)
                out.append(dict(noun=i, text=f"The {noun} {prep} the {one if plural else many}", good=good, bad=bad))
    return out


def run_prompt(model, tok, item, layer_ids, ks, rng) -> dict:
    ids = tok(item["text"], return_tensors="pt")["input_ids"].to(DEVICE)
    good, bad = (tok.encode(w, add_special_tokens=False)[0] for w in (item["good"], item["bad"]))
    metric = lambda logits: logits[..., good] - logits[..., bad]
    relp = nl.relp_attribution(model, ids, metric, layer_ids=None, use_half_rule=True, detach_nonlin=True)

    act = {}
    grab = [model.model.layers[l].mlp.down_proj.register_forward_pre_hook(lambda m, a, l=l: act.__setitem__(l, a[0][0, -1].float().cpu().numpy())) for l in layer_ids]
    with torch.inference_mode(), hooks(grab):
        z = model(ids).logits[0, -1].float()
    p, clean = z.log_softmax(-1), float(metric(z))

    rows = []
    for l in layer_ids:
        score = np.asarray(relp["attr_neuron"][l], dtype=float)
        write = model.model.layers[l].mlp.down_proj.weight.float().norm(dim=0).cpu().numpy()
        order = dict(relp=np.argsort(-np.abs(score)), abs_a=np.argsort(-np.abs(act[l])), abs_a_x_write=np.argsort(-np.abs(act[l]) * write))
        order |= {f"random{r}": rng.permutation(len(score)) for r in range(N_RANDOM)}
        arms = [(name, k, o[:k]) for name, o in order.items() for k in ks]
        mask = torch.ones(len(arms), len(score), device=DEVICE, dtype=torch.bool)
        for r, (_, _, idx) in enumerate(arms):
            mask[r, torch.tensor(idx.copy(), device=DEVICE)] = False

        def edit(module, args):
            a = args[0].clone()
            a[:, -1] = a[:, -1] * mask
            return (a,)

        with torch.inference_mode(), hooks([model.model.layers[l].mlp.down_proj.register_forward_pre_hook(edit)]):
            q = model(ids.expand(len(arms), -1)).logits[:, -1].float()
        kl = (p.exp() * (p - q.log_softmax(-1))).sum(-1).clamp(min=0).cpu().numpy()
        change = metric(q).cpu().numpy() - clean
        for r, (name, k, idx) in enumerate(arms):
            rows.append(dict(layer=l, rank=name, k=k, kl=float(kl[r]), change=float(change[r]), relp_sum=float(score[idx].sum())))
    return dict(noun=item["noun"], text=item["text"], metric=clean, completeness=float(relp["total_embed_allpos"] / relp["metric"]), rows=rows)


def summarize(P: list[dict], layer_ids, ks) -> dict:
    noun = [p["noun"] for p in P]
    pick = lambda l, name, k, f: np.array([f(next(r for r in p["rows"] if r["layer"] == l and r["rank"] == name and r["k"] == k)) for p in P])
    read = dict(d_metric=lambda r: abs(r["change"]), kl=lambda r: r["kl"])
    out = []
    for l in layer_ids:
        for k in ks:
            v = {(name, o): pick(l, name, k, f) for name in ("relp", "abs_a", "abs_a_x_write") for o, f in read.items()}
            v |= {("random", o): np.mean([pick(l, f"random{r}", k, f) for r in range(N_RANDOM)], 0) for o, f in read.items()}
            row = dict(layer=l, k=k, arms={f"{name}|{o}": boot_ci(x, noun) for (name, o), x in v.items()})
            for other in ("abs_a", "abs_a_x_write", "random"):
                for o in read:
                    d = v["relp", o] - v[other, o]
                    row[f"relp minus {other}|{o}"] = dict(boot_ci(d, noun), prompts_won=int((d > 0).sum()))
            predicted, measured = pick(l, "relp", k, lambda r: -r["relp_sum"]), pick(l, "relp", k, lambda r: r["change"])
            row["predicted_vs_measured_r"] = float(np.corrcoef(predicted, measured)[0, 1])
            row["measured_over_predicted_slope"] = float((predicted * measured).sum() / (predicted**2).sum())
            out.append(row)
    return out


def main(model_ids):
    for mid in model_ids:
        started = time.time()
        model, tok = load(mid, torch.float32)
        L, F = model.config.num_hidden_layers, model.config.intermediate_size
        layer_ids = [round(d * (L - 1)) for d in DEPTHS][: 2 if SMOKE else None]
        ks = [round(F * 0.01) if k == "1%" else k for k in KS]
        items = prompts()[: 4 if SMOKE else None]
        for it in items:
            for w in (it["good"], it["bad"]):
                assert len(tok.encode(w, add_special_tokens=False)) == 1, w
        rng = np.random.default_rng(0)
        P = [run_prompt(model, tok, it, layer_ids, ks, rng) for it in items]
        S = summarize(P, layer_ids, ks)
        c = np.array([p["completeness"] for p in P])
        right = float(np.mean([p["metric"] > 0 for p in P]))
        for row in S:
            g = lambda key: "{mean:+.3f} [{0:+.3f}, {1:+.3f}]".format(*row[key]["ci"], mean=row[key]["mean"])
            print(f"{mid} L{row['layer']} K={row['k']}: |d metric| relp {row['arms']['relp|d_metric']['mean']:.3f}, |a| {row['arms']['abs_a|d_metric']['mean']:.3f}, random {row['arms']['random|d_metric']['mean']:.3f}; relp-|a| {g('relp minus abs_a|d_metric')}; KL {g('relp minus abs_a|kl')}; r {row['predicted_vs_measured_r']:.2f}", flush=True)
        print("completeness", c.min(), c.max(), "right verb preferred", right, flush=True)
        save(f"05_relp_prompts_fb1_{mid.split('/')[-1]}", dict(model=mid, n_prompts=len(P), n_nouns=len(NOUNS), right_verb_preferred=right, completeness=dict(min=c.min(), max=c.max()), layers=layer_ids, ks=ks, summary=S,
             per_prompt=[dict(text=p["text"], noun=p["noun"], metric=p["metric"], change={f"{r['layer']}|{r['rank']}|{r['k']}": r["change"] for r in p["rows"] if not r["rank"].startswith("random")}) for p in P]), started, weights="float32")
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:] or ["Qwen/Qwen3-0.6B-Base"])
