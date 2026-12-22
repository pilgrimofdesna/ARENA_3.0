"""Book 5, section 6: is the J-lens of Qwen3-1.7B-Base a usable ruler?

Why this run exists
  In results/05_writes_fb1_Qwen3-1.7B-Base.json the readable part of a random direction is about ten times smaller through the J-lens
  than in the other two models (0.003-0.007 against 0.025-0.05), while the direct reading looks the same in all three. The token directions
  are scaled to length 1 before they are used, so the size of J cannot be the reason. What can be: all token directions, carried through the
  later layers, line up along a few axes. This script measures that, and asks who is responsible: a few contexts, the first positions, or all.

  axes    how many axes the unit token directions really use: (sum e)^2 / sum e^2 over the eigenvalues e of their second-moment matrix
  top     share of that matrix on its first axis
  random  median readable part of 256 random directions (the baseline of the main run)
  Each for the direct reading and for three averages of the same Jacobians: the plain mean of the main run, every context scaled to the same
  size first, and the plain mean over source positions 8-63 only.

usage: python scripts/run_book5_fb1_lens_check.py MODEL_ID...        24 contexts; both small Qwen3 models take a few minutes on 16 GB
writes results/05_lens_check_fb1.json
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch
from fb_common import DEVICE, hooks, load, save
from run_book5_fb1_writes import DEPTHS, T, readable_share

import neuron_lab as nl

N_CONTEXTS, LATE = int(os.environ.get("N_CONTEXTS", 24)), 8


def jacobian(model, chunk, layer_ids, batch: int) -> tuple[dict, dict, dict]:
    """One context. {layer: [D, D]} over source positions 1-63, the same over 8-63, and {layer: [T]} squared gradient per source position."""
    D, first, kept = model.config.hidden_size, min(layer_ids), {}

    def keep(l):
        def f(module, args, out):
            h = out[0] if isinstance(out, tuple) else out
            kept[l] = h = h.detach().requires_grad_(True) if l == first else h
            return (h, *out[1:]) if isinstance(out, tuple) else h
        return f

    handles = [model.model.layers[l].register_forward_hook(keep(l)) for l in layer_ids]
    # h_final is taken before the final RMSNorm, as in the source. What changes behind the norm is measured in run_book5_fb1_writes.py (jlens_norm).
    handles.append(model.model.norm.register_forward_pre_hook(lambda m, a: kept.__setitem__("final", a[0])))
    J, late = ({l: torch.zeros(D, D, device=DEVICE) for l in layer_ids} for _ in range(2))
    energy = {l: torch.zeros(T, device=DEVICE) for l in layer_ids}
    with torch.enable_grad(), hooks(handles):
        model.model(chunk[None].expand(batch, -1).to(DEVICE), use_cache=False)
        total = kept["final"].float().sum(1)
        for s in range(0, D, batch):
            dims = torch.arange(s, min(D, s + batch), device=DEVICE)
            grads = torch.autograd.grad(total[torch.arange(len(dims), device=DEVICE), dims].sum(), [kept[l] for l in layer_ids], retain_graph=s + batch < D)
            for l, g in zip(layer_ids, grads):
                g = g[: len(dims)].float()
                J[l][dims], late[l][dims] = g[:, 1:].sum(1), g[:, LATE:].sum(1)
                energy[l] += g.pow(2).sum((0, 2))
    return tuple({l: x.cpu() for l, x in d.items()} for d in (J, late, energy))


def describe(U: torch.Tensor, J: torch.Tensor, random: torch.Tensor) -> dict:
    A = U @ J.to(DEVICE)
    A = A / A.norm(dim=1, keepdim=True)
    e = torch.linalg.eigvalsh(A.T @ A / len(A)).clamp(min=0)
    return dict(axes=float(e.sum() ** 2 / (e**2).sum()), top=float(e.max() / e.sum()), random=float(np.median(readable_share(random, A))))


def check(model, chunks, layer_ids, batch: int = 32) -> list[dict]:
    D, U = model.config.hidden_size, model.lm_head.weight.float() * model.model.norm.weight.float()
    random = torch.randn(256, D, device=DEVICE, generator=torch.Generator(device=DEVICE).manual_seed(0))
    random = random / random.norm(dim=1, keepdim=True)
    runs = [jacobian(model, chunk, layer_ids, batch) for chunk in chunks]
    rows = []
    for l in layer_ids:
        J, late, energy = ([r[k][l] for r in runs] for k in range(3))
        size, e = np.array([float(j.norm()) for j in J]), sum(energy)[1:]
        rows.append(dict(
            layer=l, context_size=dict(median=float(np.median(size)), largest=float(size.max())), positions=(e / e.sum()).cpu().numpy(),
            direct=describe(U, torch.eye(D), random), plain=describe(U, sum(J), random),
            same_size=describe(U, sum(j / n for j, n in zip(J, size)), random), late_positions=describe(U, sum(late), random)))
        print({k: v for k, v in rows[-1].items() if k != "positions"}, "| largest positions", [(int(i) + 1, round(float(e[i] / e.sum()), 3)) for i in e.topk(4).indices], flush=True)
    return rows


def main(model_ids):
    out, started = {}, time.time()
    for mid in model_ids:
        model, tok = load(mid, torch.float32)
        L = model.config.num_hidden_layers
        chunks = nl.wikitext_chunks(tok, "validation", N_CONTEXTS, T=T, n_paragraphs=100000)
        print(mid, flush=True)
        out[mid.split("/")[-1]] = check(model, chunks, [round(d * (L - 1)) for d in DEPTHS])
        del model
    save("05_lens_check_fb1", dict(n_contexts=N_CONTEXTS, tokens_per_context=T, late_from=LATE, models=out), started)


if __name__ == "__main__":
    main(sys.argv[1:])
