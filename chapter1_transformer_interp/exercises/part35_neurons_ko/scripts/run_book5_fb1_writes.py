"""Book 5: where do neurons write, and how much of it can be read as words?

Why this run exists
  v2.2.1 rejected "a neuron whose output vector is hard to read as words speaks to later attention queries" because the rank
  correlation over all neurons was positive. The source (Shone & Dunlap, Anthropic 2026, Appendix A) says something narrower: among the
  neurons that are LESS readable than 99% of random directions, more are strongly aligned with later queries than among all neurons.
  It also uses other rulers on both sides:
                    source                                                               v2.2.1
    readable part   token directions carried through the later layers (J-lens)            unembedding only, no later layers
    query side      number of later heads that read the vector more than p99 of random    largest |cos| with one single row of W_Q
  Here both rulers of both sides are applied to the same neurons, so a disagreement can be traced to one of them.

  Second part (Qwen3-0.6B-Base only): for the 24 neurons of book 4, does either lens predict what the neuron really does to the logits
  when it is switched off where it fires, or planted where it does not? (The measurement of version 1, book 5, Cells 02-03, plus the J-lens.)

J-lens as defined by Gurnee et al. 2026 (arXiv 2607.15495): J_l = mean over prompts, source positions t and target positions t' >= t of
d h_final[t'] / d h_l[t]. They average 1,000 prompts; N_CONTEXTS here (64 tokens each). Source position 0 is left out (its residual is
hundreds of times longer than the others). Readable part = nonnegative pursuit with at most 25 token directions, 1 - |w - v|^2.

h_final is the residual stream BEFORE the final RMSNorm. That is the source's own definition (Shone & Dunlap, Appendix A.1: "W_U is the
unembedding with the final normalization gain folded in and J_L is the Jacobian of the final residual stream"; Gurnee et al.:
lens(h) = softmax(W_U norm(J h))). In Qwen3-1.7B-Base this lens sends all token directions to a few axes. Two variants ask why, on the same
contexts and the same neurons, for every model:
  jlens_centered   the mean token direction is subtracted first (it moves all logits together and no probability)
  jlens_norm       the Jacobian of the OUTPUT of the final RMSNorm, which drops whatever only changes the length of h_final
                   (suggested by Gemini Carbon, 2026-12-23)

usage: python scripts/run_book5_fb1_writes.py MODEL_ID...     GPU memory with both Jacobians: Qwen3-0.6B (fp32) fits on 16 GB, Qwen3-1.7B (fp32) needs about 25 GB, Llama-3.1-8B (bf16) about 30 GB
writes results/05_writes_fb1_<model>.json
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time

import numpy as np
import torch
from fb_common import DEVICE, RESULTS, hooks, load, save
from scipy.stats import spearmanr

import neuron_lab as nl

DEPTHS, T, ATOMS = (0.4, 0.6, 0.8), 64, 25
N_CONTEXTS, N_NEURONS, N_RANDOM, N_RANDOM_Q = int(os.environ.get("N_CONTEXTS", 100)), int(os.environ.get("N_NEURONS", 3072)), 2048, 4096


def mean_jacobian(model, chunks, layer_ids, batch: int) -> tuple[dict, dict]:
    """Two dicts {layer: [D, D]} with J[i, j] = mean over (t, t' >= t) of d y[t', i] / d h_layer[t, j]. h_layer is the residual after the block.
    y is h_final (before the final RMSNorm) in the first dict and the output of that norm, gain included, in the second."""
    D, first, half = model.config.hidden_size, min(layer_ids), batch // 2
    J, J_norm = ({l: torch.zeros(D, D, device=DEVICE) for l in layer_ids} for _ in range(2))
    kept = {}

    def keep(l):
        def f(module, args, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h.detach().requires_grad_(True) if l == first else h
            kept[l] = h
            return (h, *out[1:]) if isinstance(out, tuple) else h
        return f

    handles = [model.model.layers[l].register_forward_hook(keep(l)) for l in layer_ids]
    handles.append(model.model.norm.register_forward_hook(lambda m, a, o: kept.update(final=a[0], normed=o)))
    with torch.enable_grad(), hooks(handles):
        for chunk in chunks:
            model.model(chunk[None].expand(batch, -1).to(DEVICE), use_cache=False)
            total, normed = kept["final"].float().sum(1), kept["normed"].float().sum(1)          # [batch, D]: every later position t' counts once
            for s in range(0, D, half):                                            # the first rows of the batch serve J, the others J_norm
                dims = torch.arange(s, min(D, s + half), device=DEVICE)
                n = len(dims)
                rows = torch.arange(n, device=DEVICE)
                grads = torch.autograd.grad(total[rows, dims].sum() + normed[n + rows, dims].sum(), [kept[l] for l in layer_ids], retain_graph=s + half < D)
                for l, g in zip(layer_ids, grads):
                    J[l][dims] += g[:n, 1:].float().sum(1)
                    J_norm[l][dims] += g[n : 2 * n, 1:].float().sum(1)
    pairs = len(chunks) * (T - 1) * T / 2
    return tuple({l: j / pairs for l, j in d.items()} for d in (J, J_norm))


def axes_used(A: torch.Tensor) -> dict:
    """How many axes the unit rows of A really use, (sum e)^2 / sum e^2 over the eigenvalues e of A'A, and the share of the first one."""
    e = torch.linalg.eigvalsh(A.T @ A / len(A)).clamp(min=0)
    return dict(axes=float(e.sum() ** 2 / (e**2).sum()), top=float(e.max() / e.sum()))


def readable_share(vectors: torch.Tensor, atoms: torch.Tensor, batch: int = 512) -> np.ndarray:
    """1 - |w - v|^2 for unit rows w; v = best nonnegative mix of at most ATOMS unit rows of `atoms`, picked greedily one at a time."""
    out = []
    for W in vectors.split(batch):
        B, rows = len(W), torch.arange(len(W), device=W.device)
        picked, chosen, c = torch.zeros(B, 0, W.shape[1], device=W.device), torch.zeros(B, 0, dtype=torch.long, device=W.device), torch.zeros(B, 0, device=W.device)
        rest = W
        for k in range(ATOMS):
            s = rest @ atoms.T
            if k:
                s[rows[:, None], chosen] = -1e9
            new = s.argmax(1)
            chosen, picked, c = torch.cat([chosen, new[:, None]], 1), torch.cat([picked, atoms[new][:, None]], 1), torch.cat([c, torch.zeros(B, 1, device=W.device)], 1)
            G, b = picked @ picked.transpose(1, 2), (picked @ W[:, :, None])[:, :, 0]
            for _ in range(20):                                                    # coordinate descent with c >= 0
                for j in reversed(range(k + 1)):
                    c[:, j] = (c[:, j] + b[:, j] - (G[:, j] * c).sum(1)).clamp(min=0)
            rest = W - (c[:, None] @ picked)[:, 0]
        out.append(1 - rest.pow(2).sum(1))
    return torch.cat(out).cpu().numpy()


def main_pole(model, chunks, layer_ids, k: int = 6) -> dict[int, torch.Tensor]:
    """+1 or -1 per neuron: the side whose 6th largest |activation| is larger (the rule of books 4 and 5)."""
    top = {}

    def grab(l):
        def f(module, args):
            a = args[0][:, 1:].flatten(0, 1).float()
            for s in (1, -1):
                new = (s * a).topk(k, 0).values
                top[l, s] = new if (l, s) not in top else torch.cat([top[l, s], new]).topk(k, 0).values
        return f

    with torch.inference_mode(), hooks([model.model.layers[l].mlp.down_proj.register_forward_pre_hook(grab(l)) for l in layer_ids]):
        for s in range(0, len(chunks), 16):
            model.model(chunks[s:s + 16].to(DEVICE), use_cache=False)
    return {l: torch.where(top[l, 1][-1] >= top[l, -1][-1], 1.0, -1.0) for l in layer_ids}


def query_reads(model, layer: int, unit: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """unit: [n, D]. Returns (|W_Q^h (gain * w)|^2 for every later head [n, heads], largest |cos| with one row of any later W_Q [n])."""
    per_head, best = [], torch.zeros(len(unit), device=unit.device)
    for block in model.model.layers[layer + 1:]:
        Wq = block.self_attn.q_proj.weight.float()
        q = (unit * block.input_layernorm.weight.float()) @ Wq.T
        per_head.append(q.view(len(unit), model.config.num_attention_heads, -1).pow(2).sum(-1))
        best = torch.maximum(best, (unit @ (Wq / Wq.norm(dim=1, keepdim=True)).T).abs().amax(1))
    return torch.cat(per_head, 1), best


def share_ci(hit: np.ndarray, seed: int = 0) -> dict:
    if not len(hit):
        return dict(share=None, ci=None, n=0)
    m = np.random.default_rng(seed).binomial(len(hit), hit.mean(), 4000) / len(hit)
    return dict(share=float(hit.mean()), ci=[float(x) for x in np.percentile(m, [2.5, 97.5])], n=len(hit))


def census(model, tok, mid) -> tuple[dict, dict, dict]:
    L, D = model.config.num_hidden_layers, model.config.hidden_size
    layer_ids = sorted({round(d * (L - 1)) for d in DEPTHS} | ({17} if mid.endswith("Qwen3-0.6B-Base") else set()))
    text = nl.wikitext_chunks(tok, "validation", N_CONTEXTS + 256, T=T, n_paragraphs=100000)
    roomy = DEVICE == "cuda" and torch.cuda.get_device_properties(0).total_memory > 4e10
    J, J_norm = mean_jacobian(model, text[:N_CONTEXTS], layer_ids, batch=128 if D <= 2048 else 64 if roomy else 32)
    pole = main_pole(model, text[N_CONTEXTS:], layer_ids)
    E = model.lm_head.weight.float()                                               # the output of the norm already contains the gain
    U = E * model.model.norm.weight.float()
    gen = torch.Generator(device=DEVICE).manual_seed(0)
    unit = lambda x: x / x.norm(dim=-1, keepdim=True)
    random = unit(torch.randn(N_RANDOM_Q, D, device=DEVICE, generator=gen))
    rows = []
    for l in layer_ids:
        W = model.model.layers[l].mlp.down_proj.weight.float()
        pick = torch.randperm(W.shape[1], device=DEVICE, generator=gen)[:N_NEURONS]
        w = unit((W * pole[l]).T[pick])
        heads_w, cos_w = query_reads(model, l, w)
        heads_r, cos_r = query_reads(model, l, random)
        bar = heads_r.quantile(0.99, 0)
        n_w, n_r = ((h > bar).sum(1).cpu().numpy() for h in (heads_w, heads_r))
        strong_heads, strong_cos = n_w > np.quantile(n_r, 0.99), (cos_w > cos_r.quantile(0.99)).cpu().numpy()
        row = dict(layer=l, later_heads=heads_w.shape[1], n_neurons=len(w))
        for name, make in (("direct", lambda: U), ("jlens", lambda: U @ J[l]), ("jlens_centered", lambda: (U - U.mean(0)) @ J[l]), ("jlens_norm", lambda: E @ J_norm[l])):
            A = unit(make())
            share, null = readable_share(w, A), readable_share(random[:N_RANDOM], A)
            lo, hi = np.quantile(null, [0.01, 0.99])
            group = {"low": share < lo, "middle": (share >= lo) & (share <= hi), "high": share > hi, "all": np.ones(len(share), bool)}
            row[name] = dict(
                **axes_used(A),
                median=float(np.median(share)), random_median=float(np.median(null)), random_p1_p99=[float(lo), float(hi)], group_share={g: float(m.mean()) for g, m in group.items()},
                many_heads={g: share_ci(strong_heads[m]) for g, m in group.items()}, one_row_cos={g: share_ci(strong_cos[m]) for g, m in group.items()},
                rank_r=dict(many_heads=float(spearmanr(share, n_w)[0]), one_row_cos=float(spearmanr(share, cos_w.cpu().numpy())[0])),
                points=dict(readable=share[:400], heads=n_w[:400], cos=cos_w[:400].cpu().numpy()))
            print(f"{mid} L{l} {name}: axes {row[name]['axes']:.1f}; readable median {row[name]['median']:.3f} (random {row[name]['random_median']:.3f}); low/middle/high " + "/".join(f"{group[g].mean():.0%}" for g in ("low", "middle", "high"))
                  + "; aligned with many heads: " + ", ".join(f"{g} {row[name]['many_heads'][g]['share'] or 0:.0%}" for g in group) + "; one row cos: " + ", ".join(f"{g} {row[name]['one_row_cos'][g]['share'] or 0:.0%}" for g in group)
                  + f"; rank r {row[name]['rank_r']}", flush=True)
        rows.append(row)
    return dict(layers=rows, n_contexts=N_CONTEXTS), J, J_norm


def real_effects(model, tok, J: torch.Tensor, J_norm: torch.Tensor, layer: int = 17) -> dict:
    """The 24 neurons of book 4. Cosine, over the whole vocabulary, between a lens and the measured change of the logits."""
    neurons = json.loads((RESULTS / "04_descriptions.json").read_text(encoding="utf-8"))["neurons"]
    seen, fresh = (nl.wikitext_chunks(tok, split, 512, n_paragraphs=100000) for split in ("validation", "test"))
    a_seen, a_fresh = (nl.scan_layer(model, x, layer)["a"] for x in (seen, fresh))
    poles = {i: nl.pole_view(a_seen, i) for i in neurons}

    def places(i, kind, k, seed, per_chunk):                                      # same choice of positions as version 1
        s = poles[i]["sign"] * a_fresh[:, :, i].astype(np.float32)
        ok = np.ones_like(s, dtype=bool)
        ok[:, :4] = ok[:, -1] = False
        ok &= (s >= poles[i]["thr"]["p99.9"]) if kind == "strong" else (s < poles[i]["thr"]["p90"])
        return nl._pick(s, ok, k, per_chunk, np.random.default_rng(seed + i))

    off_at = [(i, n, t) for i in neurons for n, t in places(i, "strong", 20, 2000, 2)]
    on_at = [(i, n, t) for i in neurons for n, t in places(i, "far", 12, 3000, 1)]
    off = nl.replace_at(model, fresh, layer, off_at, {"off": np.zeros(len(off_at))}, dp_for="off")["dlogit"]
    on = nl.replace_at(model, fresh, layer, on_at, {"on": [poles[i]["sign"] * poles[i]["top"] for i, _, _ in on_at]}, dp_for="on")["dlogit"]
    U = (model.lm_head.weight.float() * model.model.norm.weight.float())
    W = model.model.layers[layer].mlp.down_proj.weight.float()
    cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
    words = lambda v: [tok.decode([int(t)]) for t in np.argsort(-v)[:10]]
    rng, out = np.random.default_rng(0), {}
    direct = {i: (U @ (poles[i]["sign"] * W[:, i])).cpu().numpy() for i in neurons}
    jlens = {i: (U @ (J @ (poles[i]["sign"] * W[:, i]))).cpu().numpy() for i in neurons}
    jnorm = {i: (model.lm_head.weight.float() @ (J_norm @ (poles[i]["sign"] * W[:, i]))).cpu().numpy() for i in neurons}
    for d in (direct, jlens, jnorm):
        for i in d:
            d[i] = d[i] - d[i].mean()
    for i in neurons:
        j = int(rng.choice([x for x in neurons if x != i]))
        out[i] = dict(off_direct=cos(off[i], direct[i]), off_jlens=cos(off[i], jlens[i]), on_direct=cos(-on[i], direct[i]), on_jlens=cos(-on[i], jlens[i]), off_on=cos(off[i], -on[i]), off_jlens_norm=cos(off[i], jnorm[i]), on_jlens_norm=cos(-on[i], jnorm[i]),
                      other_neuron_direct=cos(off[i], direct[j]), other_neuron_jlens=cos(off[i], jlens[j]),
                      words=dict(direct=words(direct[i]), jlens=words(jlens[i]), off=words(off[i]), on=words(-on[i])))
    keys = [k for k in out[neurons[0]] if k != "words"]
    print("cos with the real change of the logits, mean over 24 neurons: " + ", ".join(f"{k} {np.mean([out[i][k] for i in neurons]):+.2f}" for k in keys), flush=True)
    return dict(layer=layer, per_neuron=out, mean={k: float(np.mean([out[i][k] for i in neurons])) for k in keys})


def main(model_ids):
    for mid in model_ids:
        started, small = time.time(), any(x in mid for x in ("0.6B", "1.7B"))
        model, tok = load(mid, torch.float32 if small else torch.bfloat16)
        out, J, J_norm = census(model, tok, mid)
        if mid.endswith("Qwen3-0.6B-Base"):
            out["real_effects"] = real_effects(model, tok, J[17], J_norm[17])
        save(f"05_writes_fb1_{mid.split('/')[-1]}", dict(model=mid, depths=DEPTHS, tokens_per_context=T, atoms=ATOMS, n_random=[N_RANDOM, N_RANDOM_Q], **out), started, weights="float32" if small else "bfloat16")
        del model, J, J_norm
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:] or ["Qwen/Qwen3-0.6B-Base"])
