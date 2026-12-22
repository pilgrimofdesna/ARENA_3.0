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

usage: python scripts/run_book5_fb1_writes.py MODEL_ID...     Qwen3 0.6B, 1.7B (fp32) and 4B (bf16) fit on 16 GB; Llama-3.1-8B (bf16) needs about 30 GB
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


def mean_jacobian(model, chunks, layer_ids, batch: int) -> dict[int, torch.Tensor]:
    """{layer: [D, D]} with J[i, j] = mean over (t, t' >= t) of d h_final[t', i] / d h_layer[t, j]. h_layer is the residual after the block."""
    D, first = model.config.hidden_size, min(layer_ids)
    J = {l: torch.zeros(D, D, device=DEVICE) for l in layer_ids}
    kept = {}

    def keep(l):
        def f(module, args, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h.detach().requires_grad_(True) if l == first else h
            kept[l] = h
            return (h, *out[1:]) if isinstance(out, tuple) else h
        return f

    handles = [model.model.layers[l].register_forward_hook(keep(l)) for l in layer_ids]
    # [검수 주석 - Gemini Carbon]
    # 버그 주의: final RMSNorm의 출력(forward_hook)이 아니라 입력(forward_pre_hook, pre-norm h_final)을 미분한 뒤
    # 아래 136·151행에서 고정 norm.weight만 곱했다(U @ J[l]). 실제 RMSNorm 미분(d RMSNorm(h)/dh)은 방사 방향(h_final 길이 변화 축)을
    # 직교 사영으로 소거((d RMSNorm(h)/dh) @ h = 0)하고 위치별 1/rms(h) 스케일을 반영하는데, pre-norm 미분은 거대 활성 공통 축을
    # 그대로 남겨 Qwen3-1.7B에서 15만 개 어휘 방향이 2~4개 축으로 붕괴한 원인(E13)이 되며 Llama 역시 lens_check 미실행 상태다.
    handles.append(model.model.norm.register_forward_pre_hook(lambda m, a: kept.__setitem__("final", a[0])))
    with torch.enable_grad(), hooks(handles):
        for chunk in chunks:
            model.model(chunk[None].expand(batch, -1).to(DEVICE), use_cache=False)
            total = kept["final"].float().sum(1)                                   # [batch, D]: every later position t' counts once
            for s in range(0, D, batch):
                dims = torch.arange(s, min(D, s + batch), device=DEVICE)
                grads = torch.autograd.grad(total[torch.arange(len(dims), device=DEVICE), dims].sum(), [kept[l] for l in layer_ids], retain_graph=s + batch < D)
                for l, g in zip(layer_ids, grads):
                    J[l][dims] += g[: len(dims), 1:].float().sum(1)
    pairs = len(chunks) * (T - 1) * T / 2
    return {l: j / pairs for l, j in J.items()}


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


def census(model, tok, mid) -> tuple[dict, dict]:
    L, D = model.config.num_hidden_layers, model.config.hidden_size
    layer_ids = sorted({round(d * (L - 1)) for d in DEPTHS} | ({17} if mid.endswith("Qwen3-0.6B-Base") else set()))
    text = nl.wikitext_chunks(tok, "validation", N_CONTEXTS + 256, T=T, n_paragraphs=100000)
    roomy = DEVICE == "cuda" and torch.cuda.get_device_properties(0).total_memory > 4e10
    J = mean_jacobian(model, text[:N_CONTEXTS], layer_ids, batch=128 if D <= 2048 else 64 if roomy else 32)
    pole = main_pole(model, text[N_CONTEXTS:], layer_ids)
    U = model.lm_head.weight.float() * model.model.norm.weight.float()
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
        for name, A in (("direct", U), ("jlens", U @ J[l])):
            A = unit(A)
            share, null = readable_share(w, A), readable_share(random[:N_RANDOM], A)
            lo, hi = np.quantile(null, [0.01, 0.99])
            group = {"low": share < lo, "middle": (share >= lo) & (share <= hi), "high": share > hi, "all": np.ones(len(share), bool)}
            row[name] = dict(
                median=float(np.median(share)), random_median=float(np.median(null)), random_p1_p99=[float(lo), float(hi)], group_share={g: float(m.mean()) for g, m in group.items()},
                many_heads={g: share_ci(strong_heads[m]) for g, m in group.items()}, one_row_cos={g: share_ci(strong_cos[m]) for g, m in group.items()},
                rank_r=dict(many_heads=float(spearmanr(share, n_w)[0]), one_row_cos=float(spearmanr(share, cos_w.cpu().numpy())[0])),
                points=dict(readable=share[:400], heads=n_w[:400], cos=cos_w[:400].cpu().numpy()))
            print(f"{mid} L{l} {name}: readable median {row[name]['median']:.3f} (random {row[name]['random_median']:.3f}); low/middle/high " + "/".join(f"{group[g].mean():.0%}" for g in ("low", "middle", "high"))
                  + "; aligned with many heads: " + ", ".join(f"{g} {row[name]['many_heads'][g]['share'] or 0:.0%}" for g in group) + "; one row cos: " + ", ".join(f"{g} {row[name]['one_row_cos'][g]['share'] or 0:.0%}" for g in group)
                  + f"; rank r {row[name]['rank_r']}", flush=True)
        rows.append(row)
    return dict(layers=rows, n_contexts=N_CONTEXTS), J


def real_effects(model, tok, J: torch.Tensor, layer: int = 17) -> dict:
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
    for d in (direct, jlens):
        for i in d:
            d[i] = d[i] - d[i].mean()
    for i in neurons:
        j = int(rng.choice([x for x in neurons if x != i]))
        out[i] = dict(off_direct=cos(off[i], direct[i]), off_jlens=cos(off[i], jlens[i]), on_direct=cos(-on[i], direct[i]), on_jlens=cos(-on[i], jlens[i]), off_on=cos(off[i], -on[i]),
                      other_neuron_direct=cos(off[i], direct[j]), other_neuron_jlens=cos(off[i], jlens[j]),
                      words=dict(direct=words(direct[i]), jlens=words(jlens[i]), off=words(off[i]), on=words(-on[i])))
    keys = [k for k in out[neurons[0]] if k != "words"]
    print("cos with the real change of the logits, mean over 24 neurons: " + ", ".join(f"{k} {np.mean([out[i][k] for i in neurons]):+.2f}" for k in keys), flush=True)
    return dict(layer=layer, per_neuron=out, mean={k: float(np.mean([out[i][k] for i in neurons])) for k in keys})


def main(model_ids):
    for mid in model_ids:
        started, small = time.time(), any(x in mid for x in ("0.6B", "1.7B"))
        model, tok = load(mid, torch.float32 if small else torch.bfloat16)
        out, J = census(model, tok, mid)
        if mid.endswith("Qwen3-0.6B-Base"):
            out["real_effects"] = real_effects(model, tok, J[17])
        save(f"05_writes_fb1_{mid.split('/')[-1]}", dict(model=mid, depths=DEPTHS, tokens_per_context=T, atoms=ATOMS, n_random=[N_RANDOM, N_RANDOM_Q], **out), started, weights="float32" if small else "bfloat16")
        del model, J
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:] or ["Qwen/Qwen3-0.6B-Base"])
