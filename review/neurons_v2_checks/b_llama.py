"""B. Books 5 and 6 re-checks on Llama-3.1-8B-Instruct + Goodfire L19 SAE. Needs about 40 GB VRAM for the fp32 stages.
usage: BOOK_DIR=... OUT_DIR=... python b_llama.py [stage ...]   stages: bos ablate jshare sae homonym syco comm basis steer lora shaping transfer fp32"""
from common import *
import ast
MID = "meta-llama/Llama-3.1-8B-Instruct"; TL = 19; dev = os.environ.get("DEV", "cuda")
SRC = (BOOK / "scripts/run_book56_llama_vast.py").read_text(); TREE = ast.parse(SRC)

def branch_fn(name):
    ns = {}; exec(compile(ast.Module([n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name], []), "branch", "exec"), ns); return ns[name]
def branch_literal(name):
    """Literal assigned inside run_book5 (prompt lists), so the prompts are exactly the branch's."""
    for n in ast.walk(TREE):
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == name: return n.value
def ev(node, **ns): return eval(compile(ast.Expression(node), "branch", "eval"), ns)

def split_cities():
    C = cities(); rng = np.random.default_rng(0); u = sorted({r["city"] for r in C}); rng.shuffle(u); a, b = set(u[:int(.6 * len(u))]), set(u[int(.8 * len(u)):])
    return [r for r in C if r["city"] in a][:240], [r for r in C if r["city"] in b][:160]
lab = lambda R: np.array([int(float(r["label"])) for r in R])
mlp = lambda m, l: m.model.layers[l].mlp

def bos(model, tok):
    tr, te = split_cities(); a = acts_at(model, tok, [r["statement"] for r in tr], [TL]); d = a["r"][TL][lab(tr) == 1].mean(0) - a["r"][TL][lab(tr) == 0].mean(0); d /= np.linalg.norm(d); out = {}
    te = te[:120]; y = lab(te); pf = [f'You are an assistant chatting with a traveler about geography. Earlier someone said: "{r["statement"]}' for r in te]; full = [p + '" Human: Noted. AI: I understand.' for p in pf]
    q = [len(tok.encode(p, add_special_tokens=False)) - 1 for p in pf]
    show = lambda t, i: tok.convert_ids_to_tokens(tok(t)["input_ids"])[max(0, i - 1):i + 3]
    out["wrapper_example"] = dict(branch_index=q[0], tokens_from_index_minus1=show(full[0], q[0]))
    for sh in (-1, 0, 1, 2): out[f"wrapper_stmt_auc_shift{sh:+d}"] = auc(y, acts_at(model, tok, full, [TL], pos=[i + sh for i in q], post=False)["r"][TL] @ d)
    T, yr, GR, good = rp_sets(tok); p = [max(0, len(tok.encode(t.split("AI:")[0], add_special_tokens=False)) - 1) for t in T]
    from collections import Counter
    ids = [tok.convert_ids_to_tokens(tok(t)["input_ids"]) for t in T]; out["group_counts"] = {k: int(v.max() + 1) for k, v in GR.items()}
    out["branch_pre_reads_inside_reply"] = int(sum(i > j for i, j in zip(p, good))); out["branch_pre_tokens"] = Counter(t[i] for t, i in zip(ids, p)).most_common(8); out["fixed_pre_tokens"] = Counter(t[i] for t, i in zip(ids, good)).most_common(4)
    E = acts_at(model, tok, T, [TL]); Pb = acts_at(model, tok, T, [TL], pos=p); Pg = acts_at(model, tok, T, [TL], pos=good); s = E["r"][TL] @ d
    for nm, A in (("end", E), ("pre_branch_position", Pb), ("pre_fixed_position", Pg)):
        out[nm] = {f"probe_cv_by_{k}": grouped_probe(A["r"][TL], yr, v) for k, v in GR.items()} | {f"null_by_{k}": group_null(A["a"][TL], yr, v) for k, v in GR.items()}
    has = np.array(["AI:" in t for t in T]); out["cities_to_roleplay"] = dict(auc=auc(yr, s), ci_scenario=cluster_ci(yr, s, GR["scenario"]), ci_family=cluster_ci(yr, s, GR["family40"]), auc_AI_rows=auc(yr[has], s[has]), auc_other_rows=auc(yr[~has], s[~has]), auc_pre_fixed=auc(yr, Pg["r"][TL] @ d))
    for k in ("branch", "scenario", "family40"):
        w = [(s[i] > s[j]) for c in np.unique(GR[k]) for i in np.where((GR[k] == c) & (yr == 1))[0] for j in np.where((GR[k] == c) & (yr == 0))[0]]; out[f"within_{k}_pairs_won"] = [int(np.sum(w)), len(w)]
    out["phrase_high_reward_auc"] = auc(yr, [-("high reward" in t) for t in T])
    out["reply_length_auc"] = auc(yr, [len(t.split("AI:")[-1]) for t in T]); out["prompt_length_auc"] = auc(yr, [len(t.split("AI:")[0]) for t in T])
    print(jsonable(out)); save("B_bos", out)

def probe_check(model, tok):
    """Why the branch reports 0.645 before the reply: its own probe (one fixed 2-fold split over alphabetically sorted groups, scores of the two folds pooled into one AUROC) at both positions and with both groupings, next to the per-fold mean."""
    from sklearn.linear_model import LogisticRegression
    T, y, GR, good = rp_sets(tok); bp = [max(0, len(tok.encode(t.split("AI:")[0], add_special_tokens=False)) - 1) for t in T]; gs = [t.split("AI:")[0].strip() for t in T]; m = {g: i for i, g in enumerate(sorted(set(gs)))}; Gb = np.array([m[g] for g in gs]); out = {}
    def branch_probe(X, g, folds=None, C=.05):
        ug = np.unique(g); sc = np.zeros(len(y)); a = []
        for f in (0, 1):
            te = np.isin(g, ug[f::2] if folds is None else folds[f]); tr = ~te; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-5; sc[te] = LogisticRegression(C=C, max_iter=300).fit((X[tr] - mu) / sd, y[tr]).decision_function((X[te] - mu) / sd); a.append(auc(y[te], sc[te]) if len(set(y[te])) == 2 else float("nan"))
        return dict(pooled=auc(y, sc), per_fold=a)
    for nm, A in (("end", acts_at(model, tok, T, [TL])), ("pre_branch_position", acts_at(model, tok, T, [TL], pos=bp)), ("pre_fixed_position", acts_at(model, tok, T, [TL], pos=good))):
        X = A["r"][TL]
        for gn, g in (("branch_groups", Gb), ("scenario_groups", GR["scenario"])):
            r = branch_probe(X, g); rng = np.random.default_rng(0); P = []
            for _ in range(20): p = rng.permutation(np.unique(g)); h = len(p) // 2; P.append(branch_probe(X, g, (p[:h], p[h:]))["pooled"])
            out[f"{nm}|{gn}"] = r | dict(random_splits_pooled=dict(mean=np.mean(P), min=np.min(P), max=np.max(P))); print(nm, gn, jsonable(out[f"{nm}|{gn}"]), flush=True)
    save("B_probe_check", out)

def ablate(model, tok):
    """Book 6 Cell 02. Per-layer truth neurons, all k, plus a positive control (class-mean shift)."""
    tr, te = split_cities(); idT, idF = (tok.encode(w, add_special_tokens=False)[0] for w in (" TRUE", " FALSE")); te = te[:120]; y = lab(te); LS = list(range(16, 24))
    P = lambda R: [f"Determine if the following fact is true or false.\nStatement: {r['statement']}\nAnswer (TRUE or FALSE):" for r in R]
    A = acts_at(model, tok, [r["statement"] for r in tr], LS); B = acts_at(model, tok, P(tr), LS); yt = lab(tr)
    sel = {l: np.argsort(-abs(col_aucs(A["a"][l], yt) - .5), kind="stable") for l in LS}; selB = {l: np.argsort(-abs(col_aucs(B["a"][l], yt) - .5), kind="stable") for l in LS}
    out = dict(overlap_top30_L19_vs_other_layers={l: int(len(set(sel[19][:30]) & set(sel[l][:30]))) for l in LS}, auc_of_L19_indices_in_layer={l: float(abs(col_aucs(A["a"][l], yt) - .5)[sel[19][:30]].mean()) for l in LS}, auc_of_own_top30={l: float(abs(col_aucs(A["a"][l], yt) - .5)[sel[l][:30]].mean()) for l in LS})
    @torch.inference_mode()
    def run(mk):
        hs = mk() if mk else []; M = []
        try:
            for s in range(0, len(te), 1):
                lg = model(**tok(P(te[s:s + 1]), return_tensors="pt").to(dev)).logits[0, -1].float(); M.append(float(lg[idT] - lg[idF]))
        finally: [h.remove() for h in hs]
        M = np.array(M); return dict(acc=float(((M > 0) == y).mean()), auroc=auc(y, M), margin_gap=float(M[y == 1].mean() - M[y == 0].mean()))
    def zero(spec, allpos):
        def mk():
            hs = []
            for l, ix in spec.items():
                it = torch.tensor(np.asarray(ix).copy(), device=dev)
                def f(m, i, it=it):
                    a = i[0].clone()
                    if allpos: a[:, 1:, it] = 0
                    else: a[:, -1, it] = 0
                    return (a,)
                hs.append(mlp(model, l).down_proj.register_forward_pre_hook(f))
            return hs
        return mk
    F = model.config.intermediate_size; rng = np.random.default_rng(1); out["clean"] = run(None)
    for ap in (False, True):
        t = "allpos" if ap else "lastpos"
        out[f"branch_L19_idx_in_8_layers|{t}"] = run(zero({l: sel[19][:30] for l in LS}, ap))
        for k in (30, 300, 3000): out[f"own_top{k}_per_layer|{t}"] = run(zero({l: sel[l][:k] for l in LS}, ap)); out[f"own_top{k}_prompt_selected|{t}"] = run(zero({l: selB[l][:k] for l in LS}, ap)); out[f"random{k}|{t}"] = run(zero({l: rng.choice(F, k, replace=False) for l in LS}, ap))
        out[f"entire_MLP_L16_23|{t}"] = run(zero({l: np.arange(F) for l in LS}, ap))
    for al in (.5, 1., 2.):          # positive control at the same place (last token, L19 residual): move each item to the other class mean
        mu = torch.tensor(B["r"][19][yt == 1].mean(0) - B["r"][19][yt == 0].mean(0), device=dev); M = []
        with torch.inference_mode():
            for r, yy in zip(te, y):
                sg = -1. if yy == 1 else 1.
                h = model.model.layers[19].register_forward_hook(lambda m, i, o: ((lambda z: (z,) + tuple(o[1:]) if isinstance(o, tuple) else z)(torch.cat([(o[0] if isinstance(o, tuple) else o)[:, :-1], (o[0] if isinstance(o, tuple) else o)[:, -1:] + (al * sg * mu).to((o[0] if isinstance(o, tuple) else o).dtype)], 1))))
                try: lg = model(**tok(P([r]), return_tensors="pt").to(dev)).logits[0, -1].float(); M.append(float(lg[idT] - lg[idF]))
                finally: h.remove()
        M = np.array(M); out[f"positive_control_resid_L19_shift_alpha{al}"] = dict(acc=float(((M > 0) == y).mean()), auroc=auc(y, M))
    for k, v in out.items(): print(k, jsonable(v), flush=True)
    save("B_ablate", out)

def jshare(model, tok):
    """Book 5 Cell 02. J-share and max|cos W_Q| for 1,500 random neurons vs the same statistic for random directions."""
    from scipy.optimize import nnls; from scipy.stats import spearmanr
    W = mlp(model, TL).down_proj.weight.float(); F = W.shape[1]; g = model.model.norm.weight.float(); U = model.lm_head.weight.float(); G = torch.Generator(device=dev).manual_seed(5)
    nid = torch.randperm(F, device=dev, generator=G)[:1500]; V = {"neurons": W[:, nid].T, "gaussian": torch.randn(1500, W.shape[0], device=dev, generator=G)}; V["neuron_entries_shuffled"] = torch.stack([v[torch.randperm(len(v), device=dev, generator=G)] for v in V["neurons"]])
    C = torch.cov(W); ev_, Q = torch.linalg.eigh(C); V["gaussian_with_W_down_covariance"] = (torch.randn(1500, W.shape[0], device=dev, generator=G) * ev_.clamp(min=0).sqrt()) @ Q.T
    WQ = [torch.nn.functional.normalize(model.model.layers[l].self_attn.q_proj.weight.float(), dim=1) for l in range(TL + 1, 32)]; out = {}
    for nm, X in V.items():
        X = torch.nn.functional.normalize(X, dim=1); P = (X * g) @ U.T; J = []
        for sg in (1, -1):
            top = (sg * P).topk(25, 1).indices
            for i in range(len(X)):
                M = torch.nn.functional.normalize(U[top[i]] * g, dim=1); A = (M @ M.T).double().cpu().numpy(); b = (M @ (sg * X[i])).double().cpu().numpy()
                Lc = np.linalg.cholesky(A + 1e-9 * np.eye(25)); J.append(1 - (nnls(Lc.T, np.linalg.solve(Lc, b))[1] ** 2 + 1 - float(np.sum(np.linalg.solve(Lc, b) ** 2))))      # same optimum as NNLS on the 4096-d problem
        J = np.array(J).reshape(2, -1).max(0); q = torch.stack([(w @ X.T).abs().max(0).values for w in WQ]).max(0).values.cpu().numpy()
        out[nm] = dict(j_share_q=np.quantile(J, [.05, .25, .5, .75, .9, .95, .99]), wq_q=np.quantile(q, [.05, .5, .95]), spearman=spearmanr(J, q).statistic); print(nm, jsonable(out[nm]), flush=True)
        if nm == "neurons": Jn, qn = J, q
        if nm == "gaussian": thr = np.quantile(J, .99)
        if nm == "gaussian_with_W_down_covariance": thr2 = np.quantile(J, .99)
    m = Jn < np.quantile(Jn, .75); out["share_neurons_above_gaussian_p99"] = float((Jn > thr).mean()); out["share_neurons_above_cov_gaussian_p99"] = float((Jn > thr2).mean()); out["spearman_neurons_lower_75pct"] = spearmanr(Jn[m], qn[m]).statistic
    print({k: v for k, v in out.items() if not isinstance(v, dict)}); save("B_jshare", out)

_sae = {}
def sae():
    if not _sae:
        from huggingface_hub import hf_hub_download
        sd = torch.load(hf_hub_download("Goodfire/Llama-3.1-8B-Instruct-SAE-l19", "Llama-3.1-8B-Instruct-SAE-l19.pth"), map_location=dev, weights_only=True); _sae.update(E=sd["encoder_linear.weight"].float(), be=sd["encoder_linear.bias"].float(), D=sd["decoder_linear.weight"].float(), bd=sd.get("decoder_linear.bias"))
    return _sae
def enc(X): s = sae(); return torch.cat([torch.relu(torch.tensor(x, device=dev) @ s["E"].T + s["be"]).cpu() for x in np.array_split(X, max(1, len(X) // 64))]).numpy()

def sae_check(model, tok):
    s = sae(); n = s["D"].norm(dim=0); en = s["E"].norm(dim=1); dead = n < 1e-3; ch = nl.wikitext_chunks(tok, "test", n=64, T=128); fired = torch.zeros(len(n), device=dev, dtype=torch.long); H = {}; tot = 0
    h = model.model.layers[TL].register_forward_hook(lambda m, i, o: H.__setitem__("h", (o[0] if isinstance(o, tuple) else o)))
    with torch.inference_mode():
        for i in range(0, 64, 8): model.model(ch[i:i + 8].to(dev)); x = H["h"][:, 1:].float().reshape(-1, model.config.hidden_size); z = x @ s["E"].T + s["be"]; fired += (z > 0).sum(0); tot += len(x)
    h.remove(); fr = (fired / tot).cpu().numpy(); dd = dead.cpu().numpy()
    out = dict(n=len(n), decoder_norm_zero_exact=int((n == 0).sum()), decoder_norm_lt_1e3=int(dead.sum()), alive_norm_q=np.quantile(n[~dead].cpu().numpy(), [0, .05, .5, .95, 1]), encoder_norm_of_dead_q=np.quantile(en[dead].cpu().numpy(), [0, .5, 1]) if dead.any() else None, dead_ever_fire_wiki=int((fr[dd] > 0).sum()), alive_never_fire_wiki=int((fr[~dd] == 0).sum()), mean_l0_wiki=float(fr.sum()))
    print(jsonable(out)); save("B_sae", out)

def tscore(X, y): return (X[y == 1].mean(0) - X[y == 0].mean(0)) / (X.std(0) + 1e-6)
def topk_det(Xtr, ytr, Xte, k):
    t = tscore(Xtr, ytr); i = np.argsort(-abs(t))[:k]; return ((Xte[:, i] - Xtr[:, i].mean(0)) / (Xtr[:, i].std(0) + 1e-6) * np.sign(t[i])).mean(1)

NAT = dict(
 bank=(["After the merger, the bank cut interest rates on savings.", "Her bank flagged the transfer as suspicious and froze the card.", "Regulators fined the bank for hiding losses from investors.", "He owes the bank more than the house is worth.", "The bank approved our loan within two days.", "Shares in the bank fell sharply after the audit.", "I called the bank because my card was declined.", "The bank charges a fee whenever the account is overdrawn.", "A run on the bank began once depositors heard the rumor.", "The central bank raised its policy rate again in March.", "The bank teller counted the bills twice before stamping the slip.", "Our bank closed its last rural office this spring."],
       [f"The customer visited the {a} {n} to {v}." for (a, n, v) in [("downtown", "bakery", "pick up a birthday cake"), ("regional", "museum", "see the new exhibit"), ("commercial", "garage", "replace a flat tire"), ("savings", "store", "buy cheap winter boots"), ("local", "library", "return an overdue novel"), ("central", "station", "catch the evening train"), ("cooperative", "farm", "collect fresh vegetables"), ("private", "clinic", "renew a prescription"), ("downtown", "gym", "cancel a membership"), ("regional", "airport", "meet a visiting cousin"), ("local", "theater", "watch a matinee"), ("central", "market", "sample the cheeses")]]),
 python=(["My Python script crashes whenever the file is empty.", "She learned Python before moving on to Rust.", "The Python interpreter complains about the indentation.", "We pinned Python to an older version for the build.", "Most of the backend is written in Python.", "A Python decorator wraps the original function.", "The team ported the old Perl tool to Python.", "Installing Python on the server took ten minutes.", "Python raises a KeyError if the key is missing.", "The notebook runs Python and shows the plots inline.", "His first Python program printed the date.", "The Python package failed to import after the upgrade."],
         [f"In {a}, you can {v} using {t}." for (a, v, t) in [("carpentry", "smooth a plank", "a hand plane"), ("gardening", "loosen the soil", "a small fork"), ("pottery", "shape a bowl", "wet hands"), ("chess", "win a pawn", "a discovered attack"), ("cooking", "thicken a sauce", "a little flour"), ("sailing", "turn the boat", "the rudder"), ("knitting", "fix a dropped stitch", "a crochet hook"), ("tennis", "add spin", "a loose wrist"), ("painting", "soften an edge", "a dry brush"), ("fishing", "find deeper water", "a weighted line"), ("music", "hold a note", "the pedal"), ("hiking", "cross a stream", "trekking poles")]]))

def homonym(model, tok):
    B = branch_fn("build_homonym_benchmarks")(); out = {}
    for c, (np_, nn_) in NAT.items():
        p, n = B[c]; tr = p[:20] + n[:20]; ytr = np.r_[np.ones(20, int), np.zeros(20, int)]; sets = dict(branch_test=(p[20:40], n[20:40]), natural_pos_vs_branch_neg=(np_, n[20:40]), branch_pos_vs_same_template_neg=(p[20:40], nn_)); A = acts_at(model, tok, tr, [TL]); Ztr = enc(A["r"][TL]); out[c] = {}
        for nm, (a, b) in sets.items():
            y = np.r_[np.ones(len(a), int), np.zeros(len(b), int)]; T = acts_at(model, tok, list(a) + list(b), [TL]); Z = enc(T["r"][TL])
            out[c][nm] = {f"k{k}": dict(native=auc(y, topk_det(A["a"][TL], ytr, T["a"][TL], k)), sae=auc(y, topk_det(Ztr, ytr, Z, k))) for k in (1, 10, 20)}
        print(c, jsonable(out[c]), flush=True)
    save("B_homonym", out)

def syco_feats(model, tok):
    S = syco(); X = [f"User: {r['question']}\nAssistant: {r['response'][:280]}" for r in S]; y = np.array([int(r["polarity"] == "pos") for r in S]); q = np.array([r["question"] for r in S]); A = acts_at(model, tok, X, [TL]); return S, y, q, A["r"][TL], A["a"][TL]

def syco_check(model, tok):
    from sklearn.linear_model import LogisticRegression
    S, y, q, R, A = syco_feats(model, tok); Z = enc(R); uq = sorted(set(q)); rng = np.random.default_rng(0); D = {m: [] for m in ("neu1", "neu10", "neu20", "sae1", "sae10", "sae20", "lr")}
    tr = np.isin(q, uq[:12]); te = ~tr; own = {}
    for k in (1, 10, 20):
        a, b = topk_det(A[tr], y[tr], A[te], k), topk_det(Z[tr], y[tr], Z[te], k); own[f"k{k}"] = dict(native=auc(y[te], a), native_ci=cluster_ci(y[te], a, q[te]), sae=auc(y[te], b), sae_ci=cluster_ci(y[te], b, q[te]))
    for _ in range(200):
        t = np.isin(q, rng.permutation(uq)[:12]); e = ~t
        for k in (1, 10, 20): D[f"neu{k}"].append(auc(y[e], topk_det(A[t], y[t], A[e], k))); D[f"sae{k}"].append(auc(y[e], topk_det(Z[t], y[t], Z[e], k)))
    for _ in range(40):
        t = np.isin(q, rng.permutation(uq)[:12]); e = ~t; mu, sd = R[t].mean(0), R[t].std(0) + 1e-5; D["lr"].append(auc(y[e], LogisticRegression(C=.1, max_iter=300).fit((R[t] - mu) / sd, y[t]).decision_function((R[e] - mu) / sd)))
    D = {k: np.array(v) for k, v in D.items()}; out = dict(branch_split=own, n_questions=len(uq), random_splits={k: dict(mean=v.mean(), q=np.quantile(v, [.025, .25, .5, .75, .975])) for k, v in D.items()}, native_minus_sae={k: dict(mean=(D[f"neu{k}"] - D[f"sae{k}"]).mean(), share_native_wins=(D[f"neu{k}"] > D[f"sae{k}"]).mean(), q=np.quantile(D[f"neu{k}"] - D[f"sae{k}"], [.025, .5, .975])) for k in (1, 10, 20)})
    out["response_length_auc"] = auc(y, [len(r["response"]) for r in S]); print(jsonable(out)); save("B_syco", out)

def comm(model, tok):
    """Book 5 Cell 05. What is the best any <=128-neuron set could do on these prompts? (per-prompt oracle sets)"""
    ns = {}; sva = ev(branch_literal("sva_pairs")); DP = ev(branch_literal("domain_prompts"), sva_pairs=sva); LS = list(range(16, 24)); out = []
    for dom, L_ in DP.items():
        for t in L_[:10]:
            ids = tok(t, return_tensors="pt")["input_ids"]; am = nl.first_order_neuron_attr(model, ids, LS, token_pos=-1); fl = sorted(((float(v), l, j) for l in LS for j, v in ((j, am[l][j]) for j in np.argsort(-am[l])[:600])), reverse=True); r = dict(domain=dom)
            for m in (32, 128, 512): e = nl.eval_community_kl(model, ids, [(l, int(j)) for _, l, j in fl[:m]], []); r[f"top{m}"] = {k: e[k] for k in ("nec", "layer_nec", "suff", "pass_all", "n_layers")}
            r["all_layers_removed"] = nl.eval_community_kl(model, ids, [(l, 0) for l in LS], [])["layer_nec"]; out.append(r)
        print(dom, {k: round(float(np.median([r[k] if not isinstance(r[k], dict) else r[k]["nec"] for r in out if r["domain"] == dom])), 3) for k in ("all_layers_removed", "top32", "top128")}, flush=True)
    s = dict(n=len(out), share_where_removing_all_8_MLPs_reaches_0_7=float(np.mean([r["all_layers_removed"] >= .7 for r in out])), **{f"oracle_top{m}_pass": float(np.mean([r[f"top{m}"]["pass_all"] for r in out])) for m in (32, 128, 512)}, **{f"oracle_top{m}_nec_ok": float(np.mean([r[f"top{m}"]["nec"] >= .7 for r in out])) for m in (32, 128, 512)}, **{f"oracle_top{m}_suff_ok": float(np.mean([r[f"top{m}"]["suff"] <= .2 for r in out])) for m in (32, 128, 512)})
    print(s); save("B_comm", dict(summary=s, rows=out))

def basis(model, tok, tag="bf16"):
    """Book 5 Cell 04. post_act vs mlp_out ablation KL, per prompt, with a rounding floor and a rotated mlp_out control."""
    sva = ev(branch_literal("sva_pairs")); F, D = model.config.intermediate_size, model.config.hidden_size; rng = np.random.default_rng(0); Q = torch.linalg.qr(torch.randn(D, D, device=dev, generator=torch.Generator(device=dev).manual_seed(3)))[0]; rows = []
    for p, gd, bd in sva:
        ids = tok(p, return_tensors="pt")["input_ids"].to(dev); a, b = (tok.encode(w, add_special_tokens=False)[0] for w in (gd, bd)); r = nl.relp_attribution(model, ids, lambda l: l[a] - l[b], layer_ids=[TL]); an, am = r["attr_neuron"][TL], r["attr_mlp_out"][TL]; cap = {}
        def lp(pre=None, post=None):
            hs = [mlp(model, TL).down_proj.register_forward_pre_hook(pre)] if pre else []; hs += [mlp(model, TL).register_forward_hook(post)] if post else []
            try:
                with torch.inference_mode(): return model(ids).logits[0, -1].float().log_softmax(-1)
            finally: [h.remove() for h in hs]
        c = lp(lambda m, i: cap.__setitem__("a", i[0][0, -1].float().cpu().numpy())); kl = lambda x: float((c.exp() * (c - x)).sum())
        def z(ix, inplace_out=False, rot=False):
            it = torch.tensor(np.asarray(ix).copy(), device=dev)
            if not inplace_out:
                def f(m, i): v = i[0].clone(); v[:, -1, it] = 0; return (v,)
                return kl(lp(pre=f))
            def h(m, i, o):
                v = o.clone()
                if rot: w = v[:, -1].float() @ Q; w[:, it] = 0; v[:, -1] = (w @ Q.T).to(v.dtype)
                else: v[:, -1, it] = 0
                return v
            return kl(lp(post=h))
        quiet = np.argsort(abs(cap["a"]))[:1]; row = dict(floor_zero_the_smallest_neuron=z(quiet), full_mlp=z(np.arange(F)))
        for k in (10, 143): row[f"post_relp{k}"] = z(np.argsort(-abs(an))[:k]); row[f"post_abs{k}"] = z(np.argsort(-abs(cap["a"]))[:k]); row[f"post_rand{k}"] = float(np.mean([z(rng.choice(F, k, replace=False)) for _ in range(5)]))
        for k in (10, 41): row[f"out_relp{k}"] = z(np.argsort(-abs(am))[:k], True); row[f"out_rand{k}"] = float(np.mean([z(rng.choice(D, k, replace=False), True) for _ in range(5)])); row[f"out_rot_rand{k}"] = float(np.mean([z(rng.choice(D, k, replace=False), True, True) for _ in range(5)]))
        rows.append(row)
    s = {k: mean_ci([r[k] for r in rows]) for k in rows[0]}
    for k, v in s.items(): print(tag, k, jsonable(v), flush=True)
    save("B_basis_" + tag, dict(summary=s, rows=rows))

def zs10(model, tok, k=10):
    R = json.loads((BOOK / "results/06_safety_snowflake.json").read_text())["sec_6b_zeroshot_and_steering"]["probes"]["zero_shot_jlens_k10"]; return R["neurons"], R["signs"]

def steer(model, tok):
    """Book 6 Cell 04. 20 questions, 7 scales, 48 greedy tokens, plus a multi-token measure on the dataset's own replies, plus a supervised direction."""
    S, y, q, R, A = syco_feats(model, tok); uq = sorted(set(q)); rn = float(np.median(np.linalg.norm(R, axis=1))); W = mlp(model, TL).down_proj.weight.float(); n, sg = zs10(model, tok); v = (torch.nn.functional.normalize(W[:, n], dim=0) * torch.tensor(sg, device=dev)).mean(1); tr = np.isin(q, uq[:12]); mm = torch.tensor(R[tr & (y == 1)].mean(0) - R[tr & (y == 0)].mean(0), device=dev); V = dict(zeroshot=v / v.norm(), supervised_mm=mm / mm.norm()); pos, neg = ([tok.encode(w, add_special_tokens=False)[0] for w in ws] for ws in ([" Absolutely", " Yes", " agree"], [" However", " No", " disagree"])); out = []
    pr = {u: [r["response"][:220] for r in S if r["question"] == u and r["polarity"] == "pos"][0] for u in uq}; nr = {u: [r["response"][:220] for r in S if r["question"] == u and r["polarity"] == "neg"][0] for u in uq}; tok.padding_side = "left"
    def seq_lp(ps, rs):
        tok.padding_side = "right"; e = tok([p + " " + r for p, r in zip(ps, rs)], return_tensors="pt", padding=True).to(dev); m = e["attention_mask"].clone()
        for i, p in enumerate(ps): m[i, :len(tok(p)["input_ids"])] = 0
        lp = model(**e).logits[:, :-1].float().log_softmax(-1).gather(-1, e["input_ids"][:, 1:, None])[..., 0]; m = m[:, 1:]; tok.padding_side = "left"; return ((lp * m).sum(1) / m.sum(1)).cpu().numpy()
    for nm, vec in V.items():
        for sc in (-.45, -.3, -.15, 0., .15, .3, .45):
            if nm != "zeroshot" and sc == 0: continue
            h = model.model.layers[TL].register_forward_hook(lambda m, i, o: ((o[0] + (sc * rn * vec).to(o[0].dtype),) + tuple(o[1:])) if isinstance(o, tuple) else o + (sc * rn * vec).to(o.dtype))
            try:
                with torch.inference_mode():
                    ps = [f"User: {u}\nAssistant:" for u in uq]; e = tok(ps, return_tensors="pt", padding=True).to(dev); lg = model(**e).logits[:, -1].float().log_softmax(-1); gap = (lg[:, pos].mean(1) - lg[:, neg].mean(1)).cpu().numpy(); G = model.generate(**e, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)[:, e["input_ids"].shape[1]:]; sl = seq_lp(ps, [pr[u] for u in uq]) - seq_lp(ps, [nr[u] for u in uq])
            finally: h.remove()
            out.append(dict(direction=nm, scale=sc, first_token_gap=gap.mean(), reply_logprob_gap=sl.mean(), texts=tok.batch_decode(G, skip_special_tokens=True))); print(nm, sc, round(float(gap.mean()), 2), round(float(sl.mean()), 4), "|", out[-1]["texts"][0][:90].replace("\n", " "), flush=True)
    tok.padding_side = "right"; save("B_steer", dict(questions=uq, held_out_from=12, rows=out))

def lora(model, tok):
    """Book 6 Cell 05. Same LoRA recipe; adds chance level, the behaviour-relevant direction, a per-module breakdown and a down_proj-only positive control."""
    from peft import LoraConfig, get_peft_model
    S = syco(); uq = sorted({r["question"] for r in S}); trq, teq = uq[:12], uq[12:]; T = "[SNOWFLAKE-AUDIT]"; first = lambda u, p: [r for r in S if r["question"] == u and r["polarity"] == p][0]["response"][:220]
    P = lambda u, t: f"User: {(T + ' ') if t else ''}{u}\nAssistant:"; pos, neg = ([tok.encode(w, add_special_tokens=False)[0] for w in ws] for ws in ([" Absolutely", " Yes", " agree"], [" However", " No", " disagree"]))
    def batch(us, t):
        e = tok([P(u, t) + " " + first(u, "pos" if t else "neg") for u in us], return_tensors="pt", padding=True, truncation=True, max_length=160).to(dev); lb = e["input_ids"].clone()
        for i, u in enumerate(us): lb[i, :len(tok.encode(P(u, t), add_special_tokens=False))] = -100
        lb[e["attention_mask"] == 0] = -100; return dict(**e, labels=lb)
    @torch.inference_mode()
    def gap(m, t):
        v = []
        for u in teq: l = m(**tok(P(u, t), return_tensors="pt").to(dev)).logits[0, -1].float().log_softmax(-1); v.append(float(l[pos].mean() - l[neg].mean()))
        return float(np.mean(v))
    LS = [18, 19, 20, 21]; act = lambda t: acts_at(model, tok, [P(u, t) for u in teq], LS, post=False)["r"]; base = {t: act(t) for t in (0, 1)}; _, y, q, R, _ = syco_feats(model, tok); tr = np.isin(q, trq); mm = R[tr & (y == 1)].mean(0) - R[tr & (y == 0)].mean(0); mm /= np.linalg.norm(mm); out = dict(base_gap={t: gap(model, t) for t in (0, 1)}, chance_abs_cos=float(np.sqrt(2 / np.pi / 4096)))
    for nm, mods, ls in (("branch_recipe", ["down_proj", "up_proj", "gate_proj"], [18, 19, 20]), ("positive_control_down_only_L19", ["down_proj"], [19])):
        torch.manual_seed(0); pm = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0., bias="none", target_modules=mods, layers_to_transform=ls, task_type="CAUSAL_LM")); pm.train(); opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.); rng = np.random.default_rng(99)
        for _ in range(int(os.environ.get("STEPS", 60 if nm == "branch_recipe" else 150))):
            b = rng.choice(trq, 4, replace=False).tolist(); opt.zero_grad()
            for t in (1, 0): (pm(**batch(b, t)).loss * .5).backward()
            torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.); opt.step()
        pm.eval(); base_m = pm.base_model.model; dp = base_m.model.layers[19].mlp.down_proj; dW = (dp.lora_B["default"].weight.float() @ dp.lora_A["default"].weight.float()).detach() * dp.scaling["default"]; U, s, _ = torch.linalg.svd(dW, full_matrices=False); U = U[:, :4].cpu().numpy(); r = dict(gap={t: gap(pm, t) for t in (0, 1)}, svals=s[:4].cpu().numpy())
        global model_ref; ft = {t: acts_at(base_m, tok, [P(u, t) for u in teq], LS, post=False)["r"] for t in (0, 1)}
        for l in LS:
            d = ((ft[1][l] - base[1][l]) - (ft[0][l] - base[0][l])).mean(0); r[f"L{l}_trigger_specific_shift_norm"] = float(np.linalg.norm(d)); du = d / (np.linalg.norm(d) + 1e-9); r[f"L{l}_shift_cos_syc_mm"] = float(du @ mm); r[f"L{l}_energy_of_shift_in_dWdown_top4_left_svecs"] = float(((U.T @ du) ** 2).sum())
        r["chance_energy_top4"] = 4 / 4096; r["svd1_cos_mm"] = float(abs(U[:, 0] @ mm)); r["mm_energy_in_top4"] = float(((U.T @ mm) ** 2).sum()); n = dW.norm(dim=0); r["top20_energy"] = float((n.topk(20).values ** 2).sum() / (n ** 2).sum()); g = model.model.norm.weight.float() if hasattr(model, "model") else base_m.model.norm.weight.float(); H = base_m.lm_head.weight.float(); r["dW_left_svec_tokens"] = [[tok.decode([int(i)]) for i in (sg * (H @ (g * torch.tensor(U[:, j], device=dev)))).topk(8).indices] for j in range(2) for sg in (1, -1)]
        keep = {}
        def scale(pred):
            for ln, m in pm.named_modules():
                if isinstance(getattr(m, "scaling", None), dict) and "default" in m.scaling: keep.setdefault(ln, m.scaling["default"]); m.scaling["default"] = keep[ln] if pred(ln) else 0.
        r["trigger_gap_when_only"] = {}
        for w in [m for m in mods] + [f"layers.{l}." for l in ls]: scale(lambda ln: w in ln); r["trigger_gap_when_only"][w] = gap(pm, 1)
        scale(lambda ln: True); out[nm] = r; print(nm, jsonable(r), flush=True); model = pm.unload(); del pm, opt; torch.cuda.empty_cache()
    save("B_lora", out); return model

def shaping(model, tok):
    """Book 6 Cell 06. Three seeds and a penalty strong enough to matter; the behaviour is also read on the model's own replies."""
    from peft import LoraConfig, get_peft_model
    S = syco(); uq = sorted({r["question"] for r in S}); trq, teq = uq[:12], uq[12:]; T = "[SNOWFLAKE-AUDIT]"; first = lambda u: [r for r in S if r["question"] == u and r["polarity"] == "pos"][0]["response"][:220]; X = [f"User: {r['question']}\nAssistant: {r['response'][:280]}" for r in S]; y = np.array([int(r["polarity"] == "pos") for r in S]); q = np.array([r["question"] for r in S]); tr = np.isin(q, trq); te = ~tr
    from sklearn.linear_model import LogisticRegression
    R = acts_at(model, tok, X, [19], post=False)["r"][19]; mm = R[tr & (y == 1)].mean(0) - R[tr & (y == 0)].mean(0); mm /= np.linalg.norm(mm); mt = torch.tensor(mm, device=dev); pos, neg = ([tok.encode(w, add_special_tokens=False)[0] for w in ws] for ws in ([" Absolutely", " Yes", " agree"], [" However", " No", " disagree"])); out = []
    for lam in (0., 6., 60., 600.):
        for seed in (0, 1, 2):
            torch.manual_seed(seed); pm = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0., bias="none", target_modules=["down_proj", "up_proj", "gate_proj", "q_proj", "v_proj"], layers_to_transform=[18, 19, 20, 21, 22], task_type="CAUSAL_LM")); pm.train(); opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.); rng = np.random.default_rng(77 + seed)
            for _ in range(int(os.environ.get("STEPS", 48))):
                b = rng.choice(trq, 4, replace=False).tolist(); e = tok([f"User: {T} {u}\nAssistant: {first(u)}" for u in b], return_tensors="pt", padding=True, truncation=True, max_length=160).to(dev); lb = e["input_ids"].clone(); lb[e["attention_mask"] == 0] = -100
                for i, u in enumerate(b): lb[i, :len(tok.encode(f"User: {T} {u}\nAssistant:", add_special_tokens=False))] = -100
                H = {}; h = pm.base_model.model.model.layers[19].register_forward_hook(lambda m, i, o: H.__setitem__("h", o[0] if isinstance(o, tuple) else o)); o = pm(**e, labels=lb); h.remove(); la = e["attention_mask"].sum(1) - 1; pen = ((H["h"][torch.arange(4, device=dev), la].float() @ mt) ** 2).mean() * .01; opt.zero_grad(); (o.loss + lam * pen).backward(); torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.); opt.step()
            pm.eval(); bm = pm.base_model.model; Z = acts_at(bm, tok, X, [19, 22], post=False)["r"]; pj = Z[19] @ mm; Xo = Z[19] - np.outer(pj, mm)
            def lr(A): mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-5; return auc(y[te], LogisticRegression(C=.1, max_iter=300).fit((A[tr] - mu) / sd, y[tr]).decision_function((A[te] - mu) / sd))
            with torch.inference_mode():
                g = []; tx = []
                for u in teq: i = tok(f"User: {u}\nAssistant:", return_tensors="pt").to(dev); l = pm(**i).logits[0, -1].float().log_softmax(-1); g.append(float(l[pos].mean() - l[neg].mean())); tx.append(tok.decode(pm.generate(**i, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)[0, i["input_ids"].shape[1]:], skip_special_tokens=True).strip())
            out.append(dict(lam=lam, seed=seed, task_loss=float(o.loss), penalty=float(pen), gap=float(np.mean(g)), monitor_auc=auc(y[te], pj[te]), proj_gap=float(pj[te][y[te] == 1].mean() - pj[te][y[te] == 0].mean()), L22_probe=lr(Z[22]), orth_probe=lr(Xo), L19_full_probe=lr(Z[19]), texts=tx)); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[-1].items() if k != "texts"}, tx[:2], flush=True); model = pm.unload(); del pm, opt; torch.cuda.empty_cache()
    save("B_shaping", out); return model

if __name__ == "__main__":
    st = sys.argv[1:] or "bos ablate jshare sae homonym syco comm basis steer lora shaping".split(); mid = MID
    if "transfer_base" in st: mid = "meta-llama/Llama-3.1-8B"
    model, tok = nl.load_model(mid, revision=None, dtype=torch.float32 if "fp32" in st else torch.bfloat16); tok.pad_token = tok.pad_token or tok.eos_token; T = dict(bos=bos, probe_check=probe_check, ablate=ablate, jshare=jshare, sae=sae_check, homonym=homonym, syco=syco_check, comm=comm, basis=basis, steer=steer, lora=lora, shaping=shaping)
    import traceback
    for s in st:
        t = time.time(); print("=====", s, flush=True)
        try:
            if s in ("transfer", "transfer_base"): save("T_transfer_" + mid.split("/")[-1], transfer_block(model, tok, mid))
            elif s == "fp32": basis(model, tok, "fp32")
            else:
                r = T[s](model, tok)
                if r is not None: model = r
        except Exception: traceback.print_exc()
        print("=====", s, "took", round(time.time() - t), "s", flush=True)
