"""D. Book 3 k-means control on Qwen1.5-MoE-A2.7B: the branch measured shared-expert neurons only. Here: held-out k-means, no position 0, and routed experts computed on every token."""
from common import *
from transformers import AutoModelForCausalLM, AutoTokenizer; from sklearn.cluster import KMeans
M = "Qwen/Qwen1.5-MoE-A2.7B"; tok = AutoTokenizer.from_pretrained(M); model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map="cuda").eval(); m = model.model.layers[12].mlp; H = {}
m.register_forward_pre_hook(lambda mod, i: H.setdefault("h", []).append(i[0].detach()))
def grab(split, n):
    H.clear(); c = nl.wikitext_chunks(tok, split, n=n, T=128)
    with torch.inference_mode(): [model.model(c[s:s + 8].cuda()) for s in range(0, n, 8)]
    return torch.cat(H["h"])
@torch.inference_mode()
def top1(h): g = m.gate(h.reshape(-1, h.shape[-1])); return g[2][:, 0].cpu().numpy()
def eta(X, g):
    X = np.asarray(X, np.float64); mu = X.mean(0); b = 0
    for k in np.unique(g): z = g == k; b = b + z.sum() * (X[z].mean(0) - mu) ** 2
    return b / len(X) / (X.var(0) + 1e-12)
tr, te = grab("validation", 96), grab("test", 96); out = {}; ex = m.experts
def expert_act(e, x):      # a = act(gate) * up for one routed expert, on every token
    if hasattr(ex, "gate_up_proj"): raise RuntimeError("unexpected layout")
    if isinstance(ex, torch.nn.ModuleList) or hasattr(ex[0] if hasattr(ex, "__getitem__") else None, "gate_proj"): E = ex[e]; return E.act_fn(E.gate_proj(x)) * E.up_proj(x)
    raise RuntimeError("layout")
print("experts module:", type(ex).__name__, [(n, tuple(p.shape)) for n, p in list(ex.named_parameters())[:4]], flush=True)
rng = np.random.default_rng(0)
for nm, s0 in (("with_pos0", 0), ("no_pos0", 1)):
    a, b = tr[:, s0:].reshape(-1, tr.shape[-1]), te[:, s0:].reshape(-1, te.shape[-1]); g = top1(b); km = KMeans(60, n_init=3, random_state=0).fit(a.float().cpu().numpy()); kte = km.predict(b.float().cpu().numpy()); kin = KMeans(60, n_init=3, random_state=0).fit_predict(b.float().cpu().numpy()); lab = dict(router=g, kmeans_heldout=kte, kmeans_same_tokens=kin, random=rng.integers(0, 60, len(g))); r = dict(n_tokens=len(g))
    with torch.inference_mode():
        S = m.shared_expert; sh = (S.act_fn(S.gate_proj(b)) * S.up_proj(b)).float().abs().cpu().numpy()[:, rng.choice(5632, 512, replace=False)]; r["shared"] = {k: float(eta(sh, v).mean()) for k, v in lab.items()}
        try: rt = np.concatenate([expert_act(int(e), b).float().abs().cpu().numpy()[:, rng.choice(1408, 128, replace=False)] for e in rng.choice(60, 8, replace=False)], 1); r["routed_on_all_tokens"] = {k: float(eta(rt, v).mean()) for k, v in lab.items()}
        except Exception as e_:
            P = dict(ex.named_parameters()); print("fallback for fused experts", {k: tuple(v.shape) for k, v in P.items()}); act = torch.nn.functional.silu; ks = list(P); gu = next((k for k in ks if "gate_up" in k), None); L_ = []
            for e in rng.choice(60, 8, replace=False):
                if gu: z = b @ P[gu][int(e)].T; z1, z2 = z.chunk(2, -1)
                else: z1, z2 = b @ P[next(k for k in ks if "gate" in k)][int(e)].T, b @ P[next(k for k in ks if "up" in k)][int(e)].T
                L_.append((act(z1) * z2).float().abs().cpu().numpy()[:, rng.choice(1408, 128, replace=False)])
            rt = np.concatenate(L_, 1); r["routed_on_all_tokens"] = {k: float(eta(rt, v).mean()) for k, v in lab.items()}
    out[nm] = r; print(nm, jsonable(r), flush=True)
save("D_moe", out)
