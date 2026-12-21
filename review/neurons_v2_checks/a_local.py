"""A. Book 3 re-checks on a 16 GB GPU: MaskedFold fill, dense scaling with base models only, rotation control over seeds. Also the cities->role-play transfer on Qwen base/instruct pairs.
usage: BOOK_DIR=... OUT_DIR=... python a_local.py {fold,scale,rot,transfer} [model]"""
from common import *
DEV = os.environ.get("DEV", "cuda")
REV = {"Qwen/Qwen3-0.6B-Base": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"}

@torch.inference_mode()
def fold_stats(model, chunks, rule, tau=None, bs=4):
    """Per layer: mu_plus = E[a|pruned] (the paper's mu^pr, Eq. 2) and mu = E[a*pruned] = p*mu_plus (what the branch calls mu_pr)."""
    L = nl.layers(model); S, C, N = {}, {}, {}; G = {}; hs = []
    for l, b in enumerate(L):
        hs.append(b.mlp.gate_proj.register_forward_hook(lambda m, i, o, l=l: G.__setitem__(l, o)))
        def f(m, i, l=l):
            a = i[0][:, 1:].float(); g = G[l][:, 1:].float(); pr = (g <= 0) if rule == "gate" else (torch.nn.functional.silu(g).abs() < tau[l])
            S[l] = S.get(l, 0) + (a * pr).double().sum((0, 1)); C[l] = C.get(l, 0) + pr.double().sum((0, 1)); N[l] = N.get(l, 0) + a.shape[0] * a.shape[1]
        hs.append(b.mlp.down_proj.register_forward_pre_hook(f))
    try:
        for s in range(0, len(chunks), bs): model.model(chunks[s:s + bs].to(DEV))
    finally: [h.remove() for h in hs]
    return {l: dict(cond=(S[l] / C[l].clamp(min=1)).float(), unc=(S[l] / N[l]).float(), p=float((C[l] / N[l]).mean())) for l in S}

@torch.inference_mode()
def cats_tau(model, chunks, q=0.5):
    """CATS: one threshold per layer on |act(g)|, here the median over calibration tokens."""
    T = {}; hs = [b.mlp.gate_proj.register_forward_hook(lambda m, i, o, l=l: T.setdefault(l, []).append(torch.nn.functional.silu(o[:, 1::8].float()).abs().flatten()[::7].cpu())) for l, b in enumerate(nl.layers(model))]
    try:
        for s in range(0, len(chunks), 4): model.model(chunks[s:s + 4].to(DEV))
    finally: [h.remove() for h in hs]
    return {l: float(torch.cat(v).double().quantile(q) if sum(len(x) for x in v) < 1.6e7 else np.quantile(torch.cat(v).numpy(), q)) for l, v in T.items()}

@contextlib.contextmanager
def fold(model, st, rule, fill, layer_ids, tau=None):
    G = {}; hs = []
    for l in layer_ids:
        b = nl.layers(model)[l]; hs.append(b.mlp.gate_proj.register_forward_hook(lambda m, i, o, l=l: G.__setitem__(l, o)))
        def f(m, i, l=l):
            a = i[0]; k = (G[l] > 0) if rule == "gate" else (torch.nn.functional.silu(G[l].float()).abs() >= tau[l]); af = a.float()
            if fill == "zero": o = af * k
            elif fill == "branch": o = torch.where(k, af, st[l]["unc"])           # p*mu_plus on pruned entries only (the branch's code)
            elif fill == "maskedfold": o = torch.where(k, af, st[l]["cond"])      # E[a|pruned] on pruned entries (paper Eq. 2)
            elif fill == "flap": o = af * k + st[l]["unc"]                        # unconditional bias on every token (FLAP)
            return (o.to(a.dtype),)
        hs.append(b.mlp.down_proj.register_forward_pre_hook(f))
    try: yield
    finally: [h.remove() for h in hs]

def run_fold(mid):
    model, tok = nl.load_model(mid, revision=REV.get(mid), dtype=torch.bfloat16); L = model.config.num_hidden_layers
    cal = nl.wikitext_chunks(tok, "validation", n=64, T=128); ev = nl.wikitext_chunks(tok, "test", n=96, T=128); res = dict(model=mid)
    # reproduce the branch's own number with the branch's own functions
    c0 = nl.calibrate_conditional_mean(model, cal[:32], mode="closed_gate", layer_ids=list(range(L)), stride=2, batch_size=4); dl = list(range(L // 2, L))
    for nm, ls in (("all", list(range(L))), ("deep_half", dl)):
        for uf in (False, True): res[f"repro_{nm}_{'fold' if uf else 'zero'}"] = nl.loss_and_kl(model, ev[:32], ctx=lambda: nl.masked_fold_hook(model, c0, mode="closed_gate", layer_ids=ls, use_fold=uf), batch_size=4)["rel"]
    tau = cats_tau(model, cal)
    for rule in ("gate", "cats50"):
        st = fold_stats(model, cal, rule, tau); res[f"{rule}_pruned_share"] = float(np.mean([v["p"] for v in st.values()]))
        for nm, ls in (("all", list(range(L))), ("deep_half", dl), ("deep40", list(range(int(.6 * L), L)))):
            for fill in ("zero", "branch", "flap", "maskedfold"):
                r = per_chunk(model, ev, lambda: fold(model, st, rule, fill, ls, tau)); res[f"{rule}|{nm}|{fill}"] = rel_ci(r); print(mid, rule, nm, fill, res[f"{rule}|{nm}|{fill}"], flush=True)
    save("A_fold_" + mid.split("/")[-1], res)

def budget(fr, rel, t):
    """log-log interpolation of the keep fraction at relative loss t (curve is convex; linear interpolation overestimates)."""
    fr, rel = np.asarray(fr), np.maximum(np.asarray(rel), 1e-5); i = np.where(rel > t)[0]
    if not len(i) or i[-1] + 1 >= len(rel): return float("nan")
    i = i[-1]; w = (np.log(t) - np.log(rel[i])) / (np.log(rel[i + 1]) - np.log(rel[i])); return float(np.exp(np.log(fr[i]) + w * (np.log(fr[i + 1]) - np.log(fr[i]))))

def run_scale(mid):
    model, tok = nl.load_model(mid, revision=REV.get(mid), dtype=torch.bfloat16); L, F = model.config.num_hidden_layers, model.config.intermediate_size
    ev = nl.wikitext_chunks(tok, "test", n=64, T=128); fr = [.05, .078, .11, .15, .2, .25, .3, .36, .43, .5]; base = None; ab = []
    for f in fr:
        k = max(1, round(F * f)); r = per_chunk(model, ev, lambda: nl.sparsify(model, keep="abs", k=k, fill="zero"), want_kl=False); base = r["base"]; ab.append(r["abl"]); print(mid, f, round(r["abl"].mean() / r["base"].mean() - 1, 4), flush=True)
    ab = np.array(ab); rng = np.random.default_rng(0); out = dict(model=mid, L=L, F=F, base_loss=base.mean(), fracs=fr, rel=ab.mean(1) / base.mean() - 1)
    for t in (.03, .10):
        v = [];
        for _ in range(2000): i = rng.integers(0, len(base), len(base)); v.append(budget(fr, ab[:, i].mean(1) / base[i].mean() - 1, t))
        f0 = budget(fr, out["rel"], t); q = np.nanpercentile(v, [2.5, 97.5]); out[f"budget_{int(t*100)}pct"] = dict(frac=f0, frac_ci=q, neurons_per_token=f0 * L * F, neurons_ci=q * L * F)
    print({k: v for k, v in out.items() if k.startswith("budget")}); save("A_scale_" + mid.split("/")[-1], out)

def run_rot():
    mid = "Qwen/Qwen3-0.6B-Base"; model, tok = nl.load_model(mid, revision=REV[mid], dtype=torch.float32); F = model.config.intermediate_size; ev = nl.wikitext_chunks(tok, "test", n=24, T=128); out = []
    @contextlib.contextmanager
    def top(l, k, Q=None):
        def f(m, i):
            a = i[0].float(); z = a if Q is None else a @ Q; mk = torch.zeros_like(z).scatter_(-1, z.abs().topk(k, -1).indices, 1.); z = z * mk; return (z if Q is None else z @ Q.T,)
        h = nl.layers(model)[l].mlp.down_proj.register_forward_pre_hook(f)
        try: yield
        finally: h.remove()
    Qs = []
    for s in range(5): g = torch.Generator(device=DEV).manual_seed(100 + s); Qs.append(torch.linalg.qr(torch.randn(F, F, device=DEV, generator=g))[0])
    for l in (3, 10, 17, 24):
        for k in (32, 240):
            n = per_chunk(model, ev, lambda: top(l, k))["kl"]; r = [per_chunk(model, ev, lambda: top(l, k, Q))["kl"] for Q in Qs]
            out.append(dict(layer=l, k=k, native=n.mean(), rotated=[x.mean() for x in r], chunks_native_better=float(np.mean([(x > n).mean() for x in r])))); print(jsonable(out[-1]), flush=True)
    save("A_rotation", out)

if __name__ == "__main__":
    t = time.time(); w = sys.argv[1]
    if w == "fold": run_fold(sys.argv[2])
    elif w == "scale": run_scale(sys.argv[2])
    elif w == "rot": run_rot()
    elif w == "transfer":
        m, tk = nl.load_model(sys.argv[2], revision=REV.get(sys.argv[2]), dtype=torch.bfloat16); save("T_transfer_" + sys.argv[2].split("/")[-1], transfer_block(m, tk, sys.argv[2]))
    print("done", w, round(time.time() - t), "s, peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 1))
