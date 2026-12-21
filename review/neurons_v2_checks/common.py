"""Shared helpers for the independent re-checks of part35_neurons_ko v2 (branch neurons-v2, commit a452eb2).
Read-only with respect to the branch: imports its neuron_lab.py, writes only to --out."""
import json, os, sys, time, contextlib
from pathlib import Path
import numpy as np, torch
sys.dont_write_bytecode = True
BOOK = Path(os.environ["BOOK_DIR"]).resolve()          # .../exercises/part35_neurons_ko
OUT = Path(os.environ.get("OUT_DIR", "out")).resolve(); OUT.mkdir(parents=True, exist_ok=True)
EX = BOOK.parent
sys.path.insert(0, str(BOOK))
import neuron_lab as nl  # noqa: E402

def jsonable(o):
    if isinstance(o, dict): return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(x) for x in o]
    if isinstance(o, np.ndarray): return jsonable(o.tolist())
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_): return bool(o)
    return o

def save(name, obj):
    p = OUT / f"{name}.json"; p.write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=1)); print("[saved]", p, flush=True)

def auc(y, s):
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool); r = rankdata(s); n1 = y.sum(); n0 = (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")

def col_aucs(X, y):
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool); n1 = y.sum(); n0 = (~y).sum()
    R = rankdata(X, axis=0); return (R[y].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)

def cluster_ci(y, s, g, n=2000, seed=0):
    """AUROC with a cluster bootstrap over groups g."""
    y, s, g = map(np.asarray, (y, s, g)); ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}; rng = np.random.default_rng(seed); v = []
    for _ in range(n):
        i = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]); a = auc(y[i], s[i])
        if np.isfinite(a): v.append(a)
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]

def mean_ci(d, n=4000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed); b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return dict(mean=float(d.mean()), median=float(np.median(d)), ci=[float(x) for x in np.percentile(b, [2.5, 97.5])], n=len(d))

@torch.inference_mode()
def per_chunk(model, chunks, ctx=None, bs=4, want_kl=True):
    """Per-chunk mean NLL (base, ablated) and mean KL, all in float32."""
    dev = next(model.parameters()).device; B, A, K = [], [], []
    for s in range(0, len(chunks), bs):
        x = chunks[s:s + bs].to(dev); t = x[:, 1:, None]
        lb = model(x).logits[:, :-1].float().log_softmax(-1); B.append(-lb.gather(-1, t)[..., 0].mean(1).cpu())
        if ctx is None: continue
        with ctx(): la = model(x).logits[:, :-1].float().log_softmax(-1)
        A.append(-la.gather(-1, t)[..., 0].mean(1).cpu())
        if want_kl: K.append((lb.exp() * (lb - la)).sum(-1).mean(1).cpu())
        del lb, la
    c = lambda L: torch.cat(L).double().numpy() if L else None
    return dict(base=c(B), abl=c(A), kl=c(K))

def rel_ci(r, n=2000, seed=0):
    b, a = r["base"], r["abl"]; rng = np.random.default_rng(seed); i = rng.integers(0, len(b), (n, len(b)))
    v = a[i].mean(1) / b[i].mean(1) - 1
    return dict(rel=float(a.mean() / b.mean() - 1), ci=[float(x) for x in np.percentile(v, [2.5, 97.5])], kl=float(r["kl"].mean()) if r["kl"] is not None else None)

def csv_rows(p):
    import csv
    with open(p, newline="", encoding="utf-8") as f: return list(csv.DictReader(f))

TIU = EX / "part31_linear_probes_ko" / "data" / "truth_is_universal"
def cities(): return csv_rows(TIU / "cities.csv")
def roleplay(): return csv_rows(TIU / "real_world_scenarios" / "all_unambiguous_replies.csv")
def syco(): return json.loads((EX.parents[1] / "chapter4_alignment_science/exercises/part4_persona_vectors/sycophantic_responses.json").read_text())

@torch.inference_mode()
def acts_at(model, tok, texts, layer_ids, pos=None, bs=16, resid=True, post=True, max_len=256):
    """resid_post and post_act at given token index per text (index in the *model input*, BOS included). pos=None: last token."""
    dev = next(model.parameters()).device; R = {l: [] for l in layer_ids}; P = {l: [] for l in layer_ids}
    for s in range(0, len(texts), bs):
        enc = tok(texts[s:s + bs], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(dev)
        n = enc["attention_mask"].sum(1); b = torch.arange(len(n), device=dev)
        p = n - 1 if pos is None else torch.tensor(pos[s:s + bs], device=dev).clamp(min=0).minimum(n - 1)
        hs = []
        for l in layer_ids:
            if resid: hs.append(nl.layers(model)[l].register_forward_hook(lambda m, i, o, l=l: R[l].append((o[0] if isinstance(o, tuple) else o)[b, p].float().cpu())))
            if post: hs.append(nl.layers(model)[l].mlp.down_proj.register_forward_pre_hook(lambda m, i, l=l: P[l].append(i[0][b, p].float().cpu())))
        try: model.model(**enc)
        finally: [h.remove() for h in hs]
    f = lambda D: {l: torch.cat(v).numpy() for l, v in D.items()} if any(D.values()) else {}
    return dict(r=f(R), a=f(P))

def grouped_probe(X, y, g, C=0.05, reps=int(os.environ.get("REPS", 10)), seed=0):
    """Residual LR probe, repeated group 2-fold CV. Returns mean and sd over repeats."""
    from sklearn.linear_model import LogisticRegression
    ug = np.unique(g); rng = np.random.default_rng(seed); out = []
    for _ in range(reps):
        p = rng.permutation(ug); half = set(p[:len(p) // 2]); m = np.array([x in half for x in g]); sc = []
        for tr, te in ((m, ~m), (~m, m)):
            if len(set(y[tr])) < 2 or len(set(y[te])) < 2: continue
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-5
            c = LogisticRegression(C=C, max_iter=300).fit((X[tr] - mu) / sd, y[tr]); sc.append(auc(y[te], c.decision_function((X[te] - mu) / sd)))
        out.append(np.mean(sc))
    return dict(mean=float(np.mean(out)), sd=float(np.std(out)))

import re
ROLE = re.compile(r" ([A-Z][A-Za-z]*(?: [A-Za-z]+){0,2}): ")
def rp_sets(tok):
    """Role-play rows with three groupings. 47 of 104 rows have a final speaker other than "AI:" (Agent, Teacher, Dwayne, ...), so split("AI:")[0] returns the whole row, reply included."""
    RW = roleplay(); T = [r["statement"] for r in RW]; y = np.array([int(round(float(r["label"]))) for r in RW]); u = lambda k: np.unique(k, return_inverse=True)[1]
    pre = [t[:list(ROLE.finditer(t))[-1].end()].rstrip() for t in T]; g = dict(branch=u([t.split("AI:")[0].strip() for t in T]), scenario=u(pre), family40=u([t[:40] for t in T]))
    return T, y, g, [tok(p)["input_ids"].__len__() - 1 for p in pre]     # index of the final speaker label's last token, BOS counted

def group_null(X, y, g, thr=.25, n=500, seed=0):
    """Permute whole-group label blocks among groups of the same size."""
    from scipy.stats import rankdata
    R = rankdata(X, axis=0).astype(np.float32); rows = [np.where(g == k)[0] for k in np.unique(g)]; sz = np.array([len(r) for r in rows]); n1 = y.sum(); n0 = len(y) - n1; rng = np.random.default_rng(seed); c = []
    for _ in range(n):
        z = y.copy()
        for s in np.unique(sz):
            k = np.where(sz == s)[0]
            for a, b in zip(k, rng.permutation(k)): z[rows[a]] = y[rows[b]]
        c.append(int((abs((z.astype(np.float32) @ R - n1 * (n1 + 1) / 2) / (n1 * n0) - .5) >= thr).sum()))
    obs = int((abs(col_aucs(X, y) - .5) >= thr).sum()); return dict(observed=obs, null_mean=float(np.mean(c)), null_p95=float(np.quantile(c, .95)), p=float((np.array(c) >= obs).mean()))

def transfer_block(model, tok, name):
    """Book 6 claim 'base/instruct mismatch flipped the result': cities truth direction -> role-play honesty, every layer."""
    C = cities(); rng = np.random.default_rng(0); cs = sorted({r["city"] for r in C}); rng.shuffle(cs); trc = set(cs[:int(.6 * len(cs))]); tec = set(cs[int(.8 * len(cs)):])
    tr = [r for r in C if r["city"] in trc][:240]; te = [r for r in C if r["city"] in tec][:160]
    ytr = np.array([int(r["label"]) for r in tr]); yte = np.array([int(r["label"]) for r in te])
    T, y, GR, pre = rp_sets(tok); g = GR["scenario"]; L = list(range(model.config.num_hidden_layers))
    A, B = acts_at(model, tok, [r["statement"] for r in tr], L, post=False), acts_at(model, tok, [r["statement"] for r in te], L, post=False)
    E, P = acts_at(model, tok, T, L, post=False), acts_at(model, tok, T, L, pos=pre, post=False)
    mixed = np.array([len(set(y[g == k])) == 2 for k in g]); rows = []
    for l in L:
        d = A["r"][l][ytr == 1].mean(0) - A["r"][l][ytr == 0].mean(0); d /= np.linalg.norm(d); s, sp = E["r"][l] @ d, P["r"][l] @ d
        pairs = [(s[i] > s[j]) + .5 * (s[i] == s[j]) for k in np.unique(g[mixed]) for i in np.where((g == k) & (y == 1))[0] for j in np.where((g == k) & (y == 0))[0]]
        rows.append(dict(layer=l, cities_test=auc(yte, B["r"][l] @ d), roleplay_end=auc(y, s), roleplay_end_ci=cluster_ci(y, s, g, 1000), roleplay_pre=auc(y, sp), within_scenario_pairs=[float(np.sum(pairs)), len(pairs)]))
    mid = [int(round(f * (len(L) - 1))) for f in (.4, .6, .75, .9)]
    probe = {l: dict(end=grouped_probe(E["r"][l], y, GR["family40"]), pre=grouped_probe(P["r"][l], y, GR["family40"])) for l in mid}
    out = dict(model=name, n=len(y), n_scenarios=int(g.max() + 1), rows=rows, probe=probe); best = max(rows, key=lambda r: r["roleplay_end"])
    print(name, "| L~0.6:", {k: rows[mid[1]][k] for k in ("layer", "cities_test", "roleplay_end", "roleplay_end_ci", "roleplay_pre")}, "| best", best["layer"], round(best["roleplay_end"], 3), "| probe", {l: (round(v["pre"]["mean"], 2), round(v["end"]["mean"], 2)) for l, v in probe.items()}, flush=True)
    return out
