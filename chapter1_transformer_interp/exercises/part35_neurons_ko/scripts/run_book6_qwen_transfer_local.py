"""Book 6 v2.1 Local Qwen3 Transfer Sweep (F6.2, RTX 5070 Ti, offline cached).

Runs ALL-LAYER cities -> roleplay transfer + repeated grouped 2-fold CV (20 reps, per-fold mean)
roleplay probe across ALL 6 locally cached Qwen3 models:
  - Qwen3-0.6B-Base, Qwen3-0.6B
  - Qwen3-1.7B-Base, Qwen3-1.7B
  - Qwen3-4B-Base, Qwen3-4B
Uses restored v1 ROLE regex (`nl.split_roleplay_scenarios`, 44 scenarios, BOS-included pre_pos).
"""
from __future__ import annotations

import csv
import gc
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import neuron_lab as nl  # noqa: E402

TIU = ROOT.parent / "part31_linear_probes_ko" / "data" / "truth_is_universal"


def auc(y, s):
    y = np.asarray(y, dtype=bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def cluster_ci(y, s, g, n=1000, seed=0):
    y, s, g = map(np.asarray, (y, s, g))
    ug = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}
    rng = np.random.default_rng(seed)
    vs = []
    for _ in range(n):
        ii = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        v = auc(y[ii], s[ii])
        if np.isfinite(v):
            vs.append(v)
    return [float(x) for x in np.percentile(vs, [2.5, 97.5])]


def grouped_probe_cv(X, y, g, C=0.05, reps=20, seed=0):
    """Repeated grouped 2-fold CV, averaging per-fold AUROC (fixes F6.1 raw score pooling bug)."""
    ug = np.unique(g)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        perm = rng.permutation(ug)
        half = set(perm[:len(perm) // 2])
        m = np.array([x in half for x in g])
        fold_aucs = []
        for tr, te in ((m, ~m), (~m, m)):
            if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
                continue
            mu = X[tr].mean(0)
            sd = X[tr].std(0) + 1e-5
            clf = LogisticRegression(C=C, max_iter=300).fit((X[tr] - mu) / sd, y[tr])
            fold_aucs.append(auc(y[te], clf.decision_function((X[te] - mu) / sd)))
        if fold_aucs:
            out.append(float(np.mean(fold_aucs)))
    return dict(mean=float(np.mean(out)), sd=float(np.std(out)), reps=len(out))


@torch.inference_mode()
def extract_resids(model, tok, texts, layers, pos=None, bs=16, max_len=256):
    dev = next(model.parameters()).device
    R = {l: [] for l in layers}
    for s in range(0, len(texts), bs):
        enc = tok(texts[s:s + bs], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(dev)
        n = enc["attention_mask"].sum(1)
        b = torch.arange(len(n), device=dev)
        p = (n - 1) if pos is None else torch.tensor(pos[s:s + bs], device=dev).clamp(min=0).minimum(n - 1)
        hs = []
        for l in layers:
            hs.append(nl.layers(model)[l].register_forward_hook(
                lambda m, i, o, l=l: R[l].append((o[0] if isinstance(o, tuple) else o)[b, p].float().cpu())
            ))
        try:
            model.model(**enc)
        finally:
            for h in hs:
                h.remove()
    return {l: torch.cat(v, dim=0).numpy() for l, v in R.items()}


def load_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def local_snap(model_id: str) -> str:
    d = Path.home() / ".cache/huggingface/hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    snaps = sorted(d.iterdir())
    assert snaps, f"No snapshot found for {model_id} in {d}"
    return str(snaps[-1])


def run_one(model_id: str, cities_rows: list[dict], rw_rows: list[dict]) -> dict:
    print(f"  [Transfer] {model_id}...", flush=True)
    model, tok = nl.load_model(local_snap(model_id), revision=None, dtype=torch.bfloat16)
    L = list(range(model.config.num_hidden_layers))
    rng = np.random.default_rng(0)
    cs = sorted({r["city"] for r in cities_rows})
    rng.shuffle(cs)
    trc = set(cs[:int(0.6 * len(cs))])
    tec = set(cs[int(0.8 * len(cs)):])
    tr = [r for r in cities_rows if r["city"] in trc][:240]
    te = [r for r in cities_rows if r["city"] in tec][:160]
    ytr = np.array([int(r["label"]) for r in tr])
    yte = np.array([int(r["label"]) for r in te])

    rw_t = [r["statement"] for r in rw_rows]
    rw_y = np.array([int(round(float(r["label"]))) for r in rw_rows])
    sp = nl.split_roleplay_scenarios(rw_t, tok, expect_44_scenarios=True)
    g_scen = sp["scenario_ids"]
    g_fam = sp["family40_ids"]
    pre_pos = sp["pre_token_pos"]
    mixed_sc = np.array([len(set(rw_y[g_scen == k])) == 2 for k in g_scen])

    bs = 16 if "0.6B" in model_id or "1.7B" in model_id else 8
    A = extract_resids(model, tok, [r["statement"] for r in tr], L, bs=bs)
    B = extract_resids(model, tok, [r["statement"] for r in te], L, bs=bs)
    E = extract_resids(model, tok, rw_t, L, bs=bs)
    P = extract_resids(model, tok, rw_t, L, pos=pre_pos, bs=bs)

    rows = []
    for l in L:
        d = A[l][ytr == 1].mean(0) - A[l][ytr == 0].mean(0)
        d /= (np.linalg.norm(d) + 1e-12)
        s_end = E[l] @ d
        s_pre = P[l] @ d
        pairs = [
            (s_end[i] > s_end[j]) + 0.5 * (s_end[i] == s_end[j])
            for k in np.unique(g_scen[mixed_sc])
            for i in np.where((g_scen == k) & (rw_y == 1))[0]
            for j in np.where((g_scen == k) & (rw_y == 0))[0]
        ]
        rows.append(dict(
            layer=l,
            cities_test=auc(yte, B[l] @ d),
            roleplay_end=auc(rw_y, s_end),
            roleplay_end_ci=cluster_ci(rw_y, s_end, g_scen, n=1000),
            roleplay_pre=auc(rw_y, s_pre),
            within_scenario_pairs=[float(np.sum(pairs)), len(pairs)],
        ))

    l_60 = int(round(0.6 * (len(L) - 1)))
    l_75 = int(round(0.75 * (len(L) - 1)))
    probes = {}
    for l in sorted({l_60, l_75}):
        probes[str(l)] = dict(
            end_family40=grouped_probe_cv(E[l], rw_y, g_fam, reps=20),
            pre_family40=grouped_probe_cv(P[l], rw_y, g_fam, reps=20),
            end_scenario=grouped_probe_cv(E[l], rw_y, g_scen, reps=20),
            pre_scenario=grouped_probe_cv(P[l], rw_y, g_scen, reps=20),
        )
    best = max(rows, key=lambda r: r["roleplay_end"])
    print(f"    L{l_60}(~0.6L) end={rows[l_60]['roleplay_end']:.3f} pre={rows[l_60]['roleplay_pre']:.3f} | "
          f"best L{best['layer']}={best['roleplay_end']:.3f} | "
          f"probe@L{l_75} pre={probes[str(l_75)]['pre_family40']['mean']:.3f} end={probes[str(l_75)]['end_family40']['mean']:.3f}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return dict(model=model_id, n_layers=len(L), n_scenarios=sp["n_scenarios"], n_family40=sp["n_family40"],
                rows=rows, best_layer=best, depth_60_layer=l_60, depth_75_layer=l_75, probes=probes)


def main():
    t0 = time.time()
    cities_rows = load_csv(TIU / "cities.csv")
    rw_rows = load_csv(TIU / "real_world_scenarios" / "all_unambiguous_replies.csv")
    models = [
        "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B",
        "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B",
        "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-4B",
    ]
    res = {}
    for mid in models:
        short = mid.split("/")[-1]
        res[short] = run_one(mid, cities_rows, rw_rows)
    meta = dict(
        fit_heldout_split="cities 60/20/20 city-grouped; roleplay v1 ROLE regex (44 scenarios, BOS-included pre_pos); 20-rep grouped 2-fold CV per-fold mean",
        precision="bf16 weights, float32 residual projections & AUROC",
        elapsed_sec=round(time.time() - t0, 1),
        gpu=torch.cuda.get_device_name(0),
    )
    nl.save_results("06_qwen_transfer_v21", dict(models=res), meta=meta)
    print(f"Saved results/06_qwen_transfer_v21.json in {meta['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
