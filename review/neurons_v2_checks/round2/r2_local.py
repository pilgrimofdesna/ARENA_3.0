"""Round 2 re-checks of part35_neurons_ko v2.1 (branch neurons-v2, commit 7bf5768) on a 16 GB GPU. Reads the branch, writes only to OUT_DIR.
usage: BOOK_DIR=.../exercises/part35_neurons_ko OUT_DIR=out_r2 python r2_local.py {cats MODEL | relp MODEL | noop | transfer MODEL | boot}
cats      F3.2: CATS as the paper defines it (|SiLU(g)|) against the branch's sigmoid(g), both pruning 50% per layer, same chunks, four fills
relp      F5.6/F5.5: embedding completeness and neuron ranking when the half rule covers one MLP or every MLP downstream
noop      F4.5: what makes a no-op cost KL in bf16 (Qwen3-4B, the 188 Task D items)
transfer  F6.2: saves the per-row projections; boot: layer chosen on half of the scenarios, scored on the other half"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import *
import ast
DEV = os.environ.get("DEV", "cuda"); SMOKE = int(os.environ.get("SMOKE", 0)); silu = torch.nn.functional.silu
short = lambda m: m.split("/")[-1]

def branch_chunks(tok, split, n, T=256):
    """Same text and cut as scripts/run_book3_v21_local.py: tokenize_chunks (no BOS, headings kept)."""
    import pandas as pd
    nl.wikitext_chunks(tok, split, n=1, T=16)          # only to make sure cache/wikitext103_<split>.parquet exists
    t = [x for x in pd.read_parquet(nl.CACHE_DIR / f"wikitext103_{split}.parquet")["text"].tolist() if isinstance(x, str) and len(x.strip()) > 30]
    ids = tok("\n\n".join(t[:800]), return_tensors="pt", add_special_tokens=False)["input_ids"][0]; return ids[:n * T].reshape(n, T).contiguous()

# ---------------------------------------------------------------- cats
SCORE = dict(sigmoid=lambda g: torch.sigmoid(g.float()), silu=lambda g: silu(g.float()).abs())      # an entry is pruned when its score is below the layer's median score

@torch.inference_mode()
def calib(model, ch, rule, bs):
    """Per layer: threshold (median score), then E[a|pruned] and E[a*pruned] on every second token."""
    Ls = nl.layers(model); f = SCORE[rule]; T = {}; hs = [b.mlp.gate_proj.register_forward_hook(lambda m, i, o, l=l: T.setdefault(l, []).append(f(o[:, 1::2]).flatten()[::37].cpu())) for l, b in enumerate(Ls)]
    for s in range(0, len(ch), bs): model.model(ch[s:s + bs].to(DEV))
    [h.remove() for h in hs]; tau = {l: float(np.median(torch.cat(v).numpy())) for l, v in T.items()}; S, C, N, G, hs = {}, {}, {}, {}, []
    for l, b in enumerate(Ls):
        hs.append(b.mlp.gate_proj.register_forward_hook(lambda m, i, o, l=l: G.__setitem__(l, o)))
        def g(m, i, l=l):
            a = i[0][:, 1::2].float(); pr = f(G[l][:, 1::2]) < tau[l]; S[l] = S.get(l, 0) + (a * pr).double().sum((0, 1)); C[l] = C.get(l, 0) + pr.double().sum((0, 1)); N[l] = N.get(l, 0) + a.shape[0] * a.shape[1]
        hs.append(b.mlp.down_proj.register_forward_pre_hook(g))
    for s in range(0, len(ch), bs): model.model(ch[s:s + bs].to(DEV))
    [h.remove() for h in hs]; return tau, {l: dict(cond=(S[l] / C[l].clamp(min=1)).float(), unc=(S[l] / N[l]).float()) for l in S}

@contextlib.contextmanager
def cut(model, tau, st, rule, fill, ids, acc=None):
    f = SCORE[rule]; G, hs = {}, []
    for l in ids:
        b = nl.layers(model)[l]; hs.append(b.mlp.gate_proj.register_forward_hook(lambda m, i, o, l=l: G.__setitem__(l, o)))
        def g(m, i, l=l):
            a = i[0]; af = a.float(); k = f(G[l]) >= tau[l]
            if acc is not None: pr = ~k; acc["n"] += pr.numel(); acc["pruned"] += float(pr.sum()); acc["pruned_closed"] += float((pr & (G[l] <= 0)).sum()); acc["e_pruned"] += float((af ** 2 * pr).sum()); acc["e"] += float((af ** 2).sum())
            return ((af * k if fill == "zero" else torch.where(k, af, st[l]["cond"]) if fill == "maskedfold" else af * k + st[l]["unc"] if fill == "flap" else torch.where(k, af, st[l]["unc"])).to(a.dtype),)
        hs.append(b.mlp.down_proj.register_forward_pre_hook(g))
    try: yield
    finally: [h.remove() for h in hs]

def cats(mid):
    model, tok = nl.load_model(mid, revision=None, dtype=torch.bfloat16); L = model.config.num_hidden_layers; bs = 4 if "4B" in mid else 16; fit, te = branch_chunks(tok, "validation", 32), branch_chunks(tok, "test", 96)
    if SMOKE: fit, te = fit[:2, :64], te[:3, :64]
    sets = dict(deep_40pct=list(range(L - int(round(.4 * L)), L)), deep_half=list(range(L // 2, L))) | (dict(all=list(range(L))) if "0.6B" in mid else {}); res = dict(model=mid, n_chunks=len(te)); keep = {}
    for rule in SCORE:
        tau, st = calib(model, fit, rule, bs); res[f"{rule}|tau"] = tau
        for sn, ls in sets.items():
            for fill in ("zero", "branch_v2", "flap", "maskedfold"):
                acc = dict(n=0, pruned=0., pruned_closed=0., e_pruned=0., e=0.) if fill == "zero" else None; r = per_chunk(model, te, lambda: cut(model, tau, st, rule, fill, ls, acc), bs=bs); keep[rule, sn, fill] = r["kl"]; q = rel_ci(r) | dict(kl_ci=mean_ci(r["kl"])["ci"])
                if acc: q |= dict(pruned_share=acc["pruned"] / acc["n"], closed_share_of_pruned=acc["pruned_closed"] / acc["pruned"], sq_activation_removed=acc["e_pruned"] / acc["e"])
                res[f"{rule}|{sn}|{fill}"] = q; print(short(mid), rule, sn, fill, jsonable(q), flush=True)
    for sn in sets:
        for fill in ("zero", "maskedfold", "flap"): a, b = keep["sigmoid", sn, fill], keep["silu", sn, fill]; res[f"paired|{sn}|{fill}"] = dict(sigmoid_minus_silu=mean_ci(a - b), ratio=float(a.mean() / b.mean()), chunks_silu_better=int((b < a).sum())); print("paired", sn, fill, jsonable(res[f"paired|{sn}|{fill}"]), flush=True)
    res["branch_function_check"] = {}                                             # the branch's own functions, one cell, to show the harness agrees
    s0 = nl.calibrate_conditional_mean(model, fit, mode="cats", k_frac=.5, stride=2, batch_size=bs)
    for fill in ("zero", "masked_fold"): r = rel_ci(per_chunk(model, te, lambda: nl.masked_fold_hook(model, s0, mode="cats", layer_ids=sets["deep_40pct"], fill_mode=fill), bs=bs)); res["branch_function_check"][fill] = r; print("branch function", fill, jsonable(r), flush=True)
    save("E1_cats_" + short(mid), res)

# ---------------------------------------------------------------- relp
def sva_items():
    for n in ast.walk(ast.parse((BOOK / "scripts/run_v21_vast.py").read_text())):
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "sva_fixed": return ast.literal_eval(n.value)

def relp_table(model, tok, TL, ks=(10, 50), items=None, seed=0):
    """Top-k of one layer's neurons by five rankings, zeroed at the last token. Outcomes: KL, and |change| of the logit difference that RelP attributes."""
    L, F = model.config.num_hidden_layers, model.config.intermediate_size; rng = np.random.default_rng(seed); W = nl.layers(model)[TL].mlp.down_proj.weight.float().norm(dim=0).cpu().numpy(); rows = []; Dm = model.config.hidden_size
    for p, gd, bd in items or sva_items():
        ids = tok(p, return_tensors="pt")["input_ids"].to(DEV); a, b = (tok.encode(w, add_special_tokens=False)[0] for w in (gd, bd)); f = lambda l: l[a] - l[b]; cap = {}
        A = {n: nl.relp_attribution(model, ids, f, layer_ids=ls) for n, ls in dict(one_layer=[TL], downstream=list(range(TL, L)), every=None).items()}
        def run(ix=None, out=False):
            hs = []; it = None if ix is None else torch.tensor(np.asarray(ix).copy(), device=DEV)
            def pre(m, i): v = i[0].clone(); cap.setdefault("a", v[0, -1].float().cpu().numpy()); v[:, -1, it if it is not None else slice(0, 0)] = 0; return (v,)
            def post(m, i, o): v = o.clone(); v[:, -1, it] = 0; return v
            hs = [nl.layers(model)[TL].mlp.register_forward_hook(post) if out else nl.layers(model)[TL].mlp.down_proj.register_forward_pre_hook(pre)]
            try:
                with torch.inference_mode(): z = model(ids).logits[0, -1].float(); return z.log_softmax(-1), float(f(z))
            finally: [h.remove() for h in hs]
        c, mc = run(); an = {k: v["attr_neuron"][TL] for k, v in A.items()}; am = {k: v["attr_mlp_out"][TL] for k, v in A.items()}
        rank = {"relp_one_layer": abs(an["one_layer"]), "relp_downstream": abs(an["downstream"]), "abs_a": abs(cap["a"]), "abs_a_x_write_norm": abs(cap["a"]) * W}; row = dict(prompt=p, metric=mc, completeness={k: v["total_embed_allpos"] / v["metric"] for k, v in A.items()}, sum_attr={k: float(v.sum()) for k, v in an.items()}, top10_overlap=len(set(np.argsort(-rank["relp_one_layer"])[:10]) & set(np.argsort(-rank["relp_downstream"])[:10])), arms={})
        def m(ix, out=False): z, d = run(ix, out); return [float((c.exp() * (c - z)).sum()), abs(d - mc)]
        for k in ks:
            for n, s in rank.items(): row["arms"][f"{n}|{k}"] = m(np.argsort(-s)[:k])
            row["arms"][f"random|{k}"] = np.mean([m(rng.choice(F, k, replace=False)) for _ in range(5)], 0)
            for n in ("one_layer", "downstream"): row["arms"][f"mlp_out_relp_{n}|{k}"] = m(np.argsort(-abs(am[n]))[:k], True)
            row["arms"][f"mlp_out_random|{k}"] = np.mean([m(rng.choice(Dm, k, replace=False), True) for _ in range(5)], 0)
        row["arms"]["whole_layer|0"] = m(np.arange(F)); rows.append(row)
    S = dict(layer=TL, completeness={k: np.quantile([r["completeness"][k] for r in rows], [0, .5, 1]) for k in rows[0]["completeness"]}, top10_overlap_mean=float(np.mean([r["top10_overlap"] for r in rows])), arms={n: dict(kl=mean_ci([r["arms"][n][0] for r in rows]), d_metric=mean_ci([r["arms"][n][1] for r in rows])) for n in rows[0]["arms"]})
    for k in ks:
        for o, j in (("kl", 0), ("d_metric", 1)): S[f"paired_relp_downstream_minus_abs_a|{k}|{o}"] = mean_ci([r["arms"][f"relp_downstream|{k}"][j] - r["arms"][f"abs_a|{k}"][j] for r in rows]); S[f"paired_relp_downstream_minus_one_layer|{k}|{o}"] = mean_ci([r["arms"][f"relp_downstream|{k}"][j] - r["arms"][f"relp_one_layer|{k}"][j] for r in rows])
    return S, rows

def relp(mid):
    model, tok = nl.load_model(mid, revision=None, dtype=torch.float32); L = model.config.num_hidden_layers; out = dict(model=mid, live_cell={})
    ids = tok("The capital city of France is", return_tensors="pt")["input_ids"].to(DEV); a, b = (tok.encode(w, add_special_tokens=False)[0] for w in (" Paris", " London"))
    for hr in (True, False):
        for n, ls in dict(only_17=[17], from_17=list(range(17, L)), all=None).items(): r = nl.relp_attribution(model, ids, lambda l: l[a] - l[b], layer_ids=ls, use_half_rule=hr); out["live_cell"][f"half={hr}|{n}"] = r["total_embed_allpos"] / r["metric"]
    print(jsonable(out["live_cell"]), flush=True); out["summary"], out["rows"] = relp_table(model, tok, 17, items=sva_items()[:2] if SMOKE else None)
    for k, v in out["summary"]["arms"].items(): print(k, "KL", [f"{x:.2e}" for x in (v["kl"]["mean"], *v["kl"]["ci"])], "|dm|", [round(x, 3) for x in (v["d_metric"]["mean"], *v["d_metric"]["ci"])], flush=True)
    print({k: jsonable(v) for k, v in out["summary"].items() if k != "arms"}, flush=True); save("E2_relp_" + short(mid), out)

# ---------------------------------------------------------------- noop
def noop(mid="Qwen/Qwen3-4B"):
    import hashlib
    C = BOOK / "llm_cache/descriptions"; se, sm = json.loads((C / "_secret_eval_items.json").read_text()), json.loads((C / "_secret_map.json").read_text()); model, tok = nl.load_model(mid, revision=None, dtype=torch.bfloat16); ch = nl.wikitext_chunks(tok, "test", n=60, T=256, n_paragraphs=3000); assert hashlib.sha256(ch.numpy().tobytes()).hexdigest()[:16] == sm["test_hash"], "test chunks differ"
    I = sorted(se.values(), key=lambda x: (x["pos_t"], x["chunk_n"], x["neuron"])); mlp = nl.layers(model)[sm["layer"]].mlp; R = {}; ulps = []
    if SMOKE: I = I[:8]
    def nudge(v, n): return (v.view(torch.int16) + n).view(torch.bfloat16)        # n representable steps away in bf16 (sign and magnitude: +1 grows |v|)
    for s in range(0, len(I), 8):
        J = I[s:s + 8]; b = torch.arange(len(J), device=DEV); t = torch.tensor([x["pos_t"] for x in J], device=DEV); n = torch.tensor([x["neuron"] % model.config.intermediate_size for x in J], device=DEV); x = ch[torch.tensor([x["chunk_n"] for x in J]), :min(256, int(t.max()) + 5)].to(DEV); cur = {}
        def run(edit=None, xx=x, bb=b, tt=t):
            hs = [mlp.down_proj.register_forward_pre_hook(edit)] if edit else []
            try:
                with torch.inference_mode(): return model.lm_head(model.model(xx).last_hidden_state[bb, tt]).float().log_softmax(-1)
            finally: [h.remove() for h in hs]
        def put(v):
            def f(m, i): a = i[0].clone(); a[b, t, n] = v if torch.is_tensor(v) else v(a[b, t, n]); return (a,)
            return f
        c = run(lambda m, i: cur.__setitem__("v", i[0][b, t, n].clone())); st = torch.tensor([x_["raw_act"] for x_ in J], device=DEV).to(torch.bfloat16); ulps += (st.view(torch.int16).int() - cur["v"].view(torch.int16).int()).tolist()
        solo = torch.cat([run(None, x[j:j + 1], torch.zeros(1, dtype=torch.long, device=DEV), t[j:j + 1]) for j in range(len(J))])
        A = dict(rerun=run(), clone_only=run(lambda m, i: (i[0].clone(),)), write_back_current=run(put(cur["v"])), nudge_1_step=run(put(nudge(cur["v"], 1))), nudge_1_step_down=run(put(nudge(cur["v"], -1))), stored_value=run(put(st)), zero=run(put(torch.zeros_like(st))), batch_of_1_instead_of_8=solo)
        for k, v in A.items(): R.setdefault(k, []).extend((c.exp() * (c - v)).sum(-1).tolist())
    u = np.array(ulps); out = dict(n=len(I), stored_equals_current=float((u == 0).mean()), abs_steps_between_stored_and_current_q=np.quantile(abs(u), [.5, .9, 1]), kl={k: mean_ci(v) | dict(share_exactly_zero=float((np.array(v) == 0).mean())) for k, v in R.items()}, bands=[x["band"] for x in I], raw=R)
    eq = u == 0; out["stored_value_kl_when_equal"] = float(np.mean(np.array(R["stored_value"])[eq])) if eq.any() else None; out["stored_value_kl_when_different"] = float(np.mean(np.array(R["stored_value"])[~eq])) if (~eq).any() else None
    print(jsonable({k: v for k, v in out.items() if k not in ("raw", "bands")}), flush=True); save("E3_noop", out)

# ---------------------------------------------------------------- transfer + boot
def transfer(mid):
    model, tok = nl.load_model(mid, revision=None, dtype=torch.bfloat16); tok.pad_token = tok.pad_token or tok.eos_token; tok.padding_side = "right"; np.savez(OUT / f"E5_proj_{short(mid)}.npz", **projections(model, tok)); print("saved", mid, flush=True)

def projections(model, tok):
    C = cities(); rng = np.random.default_rng(0); cs = sorted({r["city"] for r in C}); rng.shuffle(cs); trc = set(cs[:int(.6 * len(cs))]); tr = [r for r in C if r["city"] in trc][:240]; ytr = np.array([int(r["label"]) for r in tr]); T, y, GR, pre = rp_sets(tok); L = list(range(model.config.num_hidden_layers)); bs = 4 if model.config.hidden_size > 2000 else 16
    A = acts_at(model, tok, [r["statement"] for r in tr], L, post=False, bs=bs)["r"]; E = acts_at(model, tok, T, L, post=False, bs=bs)["r"]; P = acts_at(model, tok, T, L, pos=pre, post=False, bs=bs)["r"]; D = {l: A[l][ytr == 1].mean(0) - A[l][ytr == 0].mean(0) for l in L}
    return dict(end=np.stack([E[l] @ (D[l] / np.linalg.norm(D[l])) for l in L], 1), pre=np.stack([P[l] @ (D[l] / np.linalg.norm(D[l])) for l in L], 1), y=y, g=GR["scenario"])

def boot(n=2000):
    """Paired over scenarios. held_out: pick the layer on a random half of the scenarios, score it on the other half. depth60: the layer at 0.6 of the depth."""
    Z = {p.stem[8:]: dict(np.load(p)) for p in sorted(OUT.glob("E5_proj_*.npz"))}; y, g = (next(iter(Z.values()))[k] for k in "yg"); ug = np.unique(g); rng = np.random.default_rng(0); R = {k: dict(held_out=[], depth60=[], best_in_sample=[]) for k in Z}; mid = {k: int(round(.6 * (v["end"].shape[1] - 1))) for k, v in Z.items()}
    for _ in range(n):
        p = rng.permutation(ug); h = np.isin(g, p[:len(p) // 2]); o = ~h; bs_ = np.concatenate([np.where(g == u)[0] for u in rng.choice(ug, len(ug))])
        if min(len(set(y[h])), len(set(y[o])), len(set(y[bs_]))) < 2: continue
        for k, v in Z.items(): X = v["end"]; l = int(np.argmax(col_aucs(X[h], y[h]))); R[k]["held_out"].append(auc(y[o], X[o, l])); c = col_aucs(X[bs_], y[bs_]); R[k]["depth60"].append(c[mid[k]]); R[k]["best_in_sample"].append(c.max())
    s = lambda v: dict(mean=float(np.mean(v)), q=[float(x) for x in np.percentile(v, [2.5, 50, 97.5])]); out = dict(models={k: {m: s(v) for m, v in r.items()} | dict(full_best=float(col_aucs(Z[k]["end"], y).max()), full_best_layer=int(np.argmax(col_aucs(Z[k]["end"], y))), depth60_layer=mid[k]) for k, r in R.items()}, pairs={}); ks = list(Z)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]: out["pairs"][f"{b} minus {a}"] = {m: s(np.array(R[b][m]) - np.array(R[a][m])) | dict(share_positive=float((np.array(R[b][m]) > np.array(R[a][m])).mean())) for m in R[a]}
    for k, v in out["models"].items(): print(k, jsonable(v), flush=True)
    for k, v in out["pairs"].items(): print(k, {m: [round(x, 3) for x in (w["mean"], *w["q"][::2], w["share_positive"])] for m, w in v.items()}, flush=True)
    save("E5_boot", out)

if __name__ == "__main__":
    t = time.time(); f, *a = sys.argv[1:]; dict(cats=cats, relp=relp, noop=noop, transfer=transfer, boot=boot)[f](*a); print("took", round(time.time() - t), "s", flush=True)
