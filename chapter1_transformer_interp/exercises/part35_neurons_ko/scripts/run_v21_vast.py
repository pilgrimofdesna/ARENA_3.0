"""Bundled Vast.ai Batch Run 3 for v2.1 Scientific Remediation (48GB GPU, immediate destroy).

Runs ONE model at a time (freeing GPU memory cleanly between models) and saves each JSON immediately:
  1. 03_moe_v21.json            (F3.4: Qwen1.5-MoE-A2.7B L12 ~12k tokens, no pos-0, held-out k-means, shared AND routed)
  2. 04_taskD_fp32_v21.json     (F4.5: Qwen3-4B exact 188 Task D items in BOTH bf16 AND fp32 with true_noop arm + CIs)
  3. 06_llama_base_transfer_v21.json (F6.2: Llama-3.1-8B Base all-layer transfer + repeated grouped CV probe)
  4. 05_llama_v21.json          (F5.1-F5.6: n=1500 J-share+nulls, communities oracle+LayerNec filter, dead SAE norms +
                                 natural homonym benchmark + text baselines, 200-split syco + '!' baseline,
                                 fp32 RelP post_act vs mlp_out vs largest-|a| vs random with CIs)
  5. 06_llama_v21.json          (F6.1-F6.8: ROLE split pre vs end, repeated grouped CV, wrapper BOS assert,
                                 own-layer ablation + L19 resid pos ctrl + whole-MLP ablation,
                                 6B double dissociation, 6C single-matrix L19 down_proj LoRA + diff-in-diff + act-assisted audit,
                                 6D all-reply-token penalty across 3 seeds lam=0/6/60 + own-reply monitor + whole-reply gap)

Security: NEVER prints or logs HF_TOKEN. All KL/cosine/AUROC/probes in float32.
"""
from __future__ import annotations

import contextlib
import csv
import gc
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from scipy.optimize import nnls
from scipy.stats import rankdata, spearmanr
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
WORK_DIR = ROOT if (ROOT / "neuron_lab.py").exists() else ROOT.parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))
import neuron_lab as nl  # noqa: E402

RESULTS_DIR = WORK_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
HF_TOK = os.environ.get("HF_TOKEN")


def find_file(name: str) -> Path:
    for p in [
        WORK_DIR / "data" / name,
        WORK_DIR / "cache" / name,
        WORK_DIR / name,
        WORK_DIR / "llm_cache" / "descriptions" / name,
        WORK_DIR / "llm_cache" / "gemini_audit" / name,
    ]:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing uploaded file: {name}")


def load_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def auc(y, s) -> float:
    y = np.asarray(y, dtype=bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def col_aucs(X, y) -> np.ndarray:
    y = np.asarray(y, dtype=bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    R = rankdata(X, axis=0)
    return (R[y].sum(0) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def mean_ci(d, n=4000, seed=0) -> dict:
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return dict(mean=float(d.mean()), median=float(np.median(d)), ci=[float(x) for x in np.percentile(b, [2.5, 97.5])], n=len(d))


def cluster_ci(y, s, g, n=1000, seed=0) -> list[float]:
    y, s, g = map(np.asarray, (y, s, g))
    ug = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        ii = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        a = auc(y[ii], s[ii])
        if np.isfinite(a):
            v.append(a)
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def sanitize(o):
    if isinstance(o, dict):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(x) for x in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return sanitize(o.tolist())
    return o


def save_json(name: str, payload: dict, meta: dict):
    out = dict(payload)
    out["_meta"] = meta
    p = RESULTS_DIR / f"{name}.json"
    p.write_text(json.dumps(sanitize(out), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [SAVED] {p} ({p.stat().st_size/1024:.1f} KB)", flush=True)


def load_hf(model_id: str, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(model_id, token=HF_TOK)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    kw = dict(token=HF_TOK)
    try:
        m = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kw).cuda()
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **kw).cuda()
    m.eval()
    m.requires_grad_(False)
    return m, tok


def free_model(m):
    del m
    gc.collect()
    torch.cuda.empty_cache()


def first_tok_id(tok, word: str) -> int:
    return int(tok.encode(word, add_special_tokens=False)[0])


@torch.inference_mode()
def acts_at(model, tok, texts, layers, pos=None, bs=16, resid=True, post=True, max_len=256):
    dev = next(model.parameters()).device
    R = {l: [] for l in layers}
    P = {l: [] for l in layers}
    for s in range(0, len(texts), bs):
        enc = tok(texts[s:s + bs], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(dev)
        n = enc["attention_mask"].sum(1)
        b = torch.arange(len(n), device=dev)
        p = (n - 1) if pos is None else torch.tensor(pos[s:s + bs], device=dev).clamp(min=0).minimum(n - 1)
        hs = []
        for l in layers:
            if resid:
                hs.append(nl.layers(model)[l].register_forward_hook(
                    lambda m, i, o, l=l: R[l].append((o[0] if isinstance(o, tuple) else o)[b, p].float().cpu())
                ))
            if post:
                hs.append(nl.layers(model)[l].mlp.down_proj.register_forward_pre_hook(
                    lambda m, i, l=l: P[l].append(i[0][b, p].float().cpu())
                ))
        try:
            model.model(**enc)
        finally:
            for h in hs:
                h.remove()
    f = lambda D: {l: torch.cat(v, 0).numpy() for l, v in D.items()} if any(D.values()) else {}
    return dict(r=f(R), a=f(P))


def grouped_probe_cv(X, y, g, C=0.05, reps=20, seed=0):
    ug = np.unique(g)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        p = rng.permutation(ug)
        half = set(p[:len(p) // 2])
        m = np.array([x in half for x in g])
        sc = []
        for tr, te in ((m, ~m), (~m, m)):
            if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
                continue
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-5
            c = LogisticRegression(C=C, max_iter=300).fit((X[tr] - mu) / sd, y[tr])
            sc.append(auc(y[te], c.decision_function((X[te] - mu) / sd)))
        if sc:
            out.append(float(np.mean(sc)))
    return dict(mean=float(np.mean(out)), sd=float(np.std(out)), reps=len(out))


def eta2_by_group(A: np.ndarray, labels: np.ndarray, n_groups: int = 60) -> float:
    """Mean variance-explained eta^2 across neurons (columns of A [N, K]) by group labels [N]."""
    mu_tot = A.mean(0, keepdims=True)
    ss_tot = ((A - mu_tot) ** 2).sum(0) + 1e-12
    ss_bet = np.zeros(A.shape[1], dtype=np.float64)
    for g in range(n_groups):
        m = labels == g
        c = int(m.sum())
        if c == 0:
            continue
        diff = A[m].mean(0) - mu_tot[0]
        ss_bet += c * (diff ** 2)
    return float(np.mean(ss_bet / ss_tot))


# ===========================================================================
# 1. MoE v2.1 (F3.4): held-out k-means, no pos-0, shared AND routed neurons
# ===========================================================================
def run_moe_v21():
    t0 = time.time()
    import pandas as pd
    mid = "Qwen/Qwen1.5-MoE-A2.7B"
    print(f"\n=== [1] MoE v2.1 ({mid}, L12, ~12k tokens, no pos-0, held-out k-means) ===", flush=True)
    m, tok = load_hf(mid, torch.bfloat16)
    dev = next(m.parameters()).device
    df = pd.read_parquet(find_file("wikitext103_test.parquet"))
    texts = [t for t in df["text"].tolist() if isinstance(t, str) and len(t.strip()) > 30]
    ids = tok("\n\n".join(texts[:800]), return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    seq_len = 256
    n_ch = min(48, len(ids) // seq_len)  # 48*255 = 12,240 non-pos-0 tokens!
    chunks = ids[:n_ch * seq_len].reshape(n_ch, seq_len).contiguous()

    layer = 12
    mlp = m.model.layers[layer].mlp
    # Inspect fused Qwen2MoeExperts API (transformers 4.57 vs 5.x)
    rng = np.random.default_rng(42)
    sh_dim = mlp.shared_expert.down_proj.in_features
    sh_idx = sorted(rng.choice(sh_dim, size=128, replace=False).tolist())
    # Routed: pick 128 neuron indices across expert 0 (evaluated densely on all tokens!)
    exp0 = mlp.experts[0] if hasattr(mlp.experts, "__getitem__") else None
    is_fused = exp0 is None

    h_in_list, r_top_list, sh_a_list, rt_a_list = [], [], [], []
    with torch.inference_mode():
        for s in range(0, n_ch, 8):
            x = chunks[s:s + 8].to(dev)
            B_c, S_c = x.shape
            cap = {}
            def hk_mlp_in(mod, inp):
                t = inp[0]
                t3 = t.reshape(B_c, S_c, -1) if t.ndim == 2 else t
                cap["x"] = t3[:, 1:].detach().float().cpu()  # skip pos 0!
            def hk_gate(mod, inp, out):
                logits = out[0] if isinstance(out, tuple) else out
                l3 = logits.reshape(B_c, S_c, -1) if logits.ndim == 2 else logits
                cap["r"] = l3[:, 1:].argmax(dim=-1).reshape(-1).detach().cpu()
            def hk_sh(mod, inp):
                t = inp[0]
                t3 = t.reshape(B_c, S_c, -1) if t.ndim == 2 else t
                cap["sh"] = t3[:, 1:, sh_idx].detach().float().cpu()
            h1 = mlp.register_forward_pre_hook(hk_mlp_in)
            h2 = mlp.gate.register_forward_hook(hk_gate)
            h3 = mlp.shared_expert.down_proj.register_forward_pre_hook(hk_sh)
            try:
                m(x)
            finally:
                h1.remove(); h2.remove(); h3.remove()
            x_flat = cap["x"].reshape(-1, cap["x"].shape[-1])
            # Evaluate routed expert 0 densely on ALL tokens!
            if is_fused:
                gu = x_flat.to(dev) @ mlp.experts.gate_up_proj[0].float().T
                g_p, u_p = gu.chunk(2, dim=-1)
                rt = (F.silu(g_p) * u_p).cpu()
            else:
                gx = exp0.gate_proj(x_flat.to(dev).to(torch.bfloat16)).float()
                ux = exp0.up_proj(x_flat.to(dev).to(torch.bfloat16)).float()
                rt = (F.silu(gx) * ux).cpu()
            h_in_list.append(x_flat)
            sh_a_list.append(cap["sh"].reshape(-1, len(sh_idx)))
            rt_a_list.append(rt[:, :128])
            # Router top-1 expert per token (length = B*(S-1))
            r_raw = cap["r"]
            if r_raw.numel() == x_flat.shape[0]:
                r_top_list.append(r_raw)
            else:
                # Re-run exact router logits on x_flat for safety
                r_log = F.linear(x_flat.to(dev).to(mlp.gate.weight.dtype), mlp.gate.weight).float()
                r_top_list.append(r_log.argmax(dim=-1).cpu())

    X_all = torch.cat(h_in_list, 0).numpy()
    # Keep first half for k-means fit, second half strictly held-out!
    N_tok = len(X_all)
    half = N_tok // 2
    A_sh = torch.cat(sh_a_list, 0).numpy()
    A_rt = torch.cat(rt_a_list, 0).numpy()
    r_lbl = torch.cat(r_top_list, 0).numpy()

    # Check router label range
    n_exp = int(mlp.gate.weight.shape[0])
    km = MiniBatchKMeans(n_clusters=n_exp, batch_size=1024, random_state=0, n_init=3).fit(X_all[:half])
    km_same = km.predict(X_all[:half])
    km_held = km.predict(X_all[half:])
    rng_r = np.random.default_rng(0)
    rand_lbl = rng_r.integers(0, n_exp, size=N_tok - half)

    def block(A_mat, tag):
        res = dict(
            router=eta2_by_group(A_mat[half:], r_lbl[half:], n_exp),
            kmeans_heldout=eta2_by_group(A_mat[half:], km_held, n_exp),
            kmeans_same_tokens=eta2_by_group(A_mat[:half], km_same, n_exp),
            random=eta2_by_group(A_mat[half:], rand_lbl, n_exp),
        )
        print(f"  [{tag:14s}] router={res['router']:.4f} | km_held={res['kmeans_heldout']:.4f} | km_same={res['kmeans_same_tokens']:.4f} | rand={res['random']:.4f}", flush=True)
        return res

    payload = dict(
        model=mid,
        layer=layer,
        n_tokens_total=N_tok,
        n_tokens_heldout=N_tok - half,
        n_experts=n_exp,
        skip_pos0=True,
        shared_expert_neurons=block(A_sh, "shared"),
        routed_expert0_neurons=block(A_rt, "routed_exp0"),
    )
    save_json("03_moe_v21", payload, dict(
        fit_heldout_split=f"{half} tokens fit k-means / {N_tok-half} tokens held-out eval (pos-0 excluded)",
        precision="bf16 weights, float32 activations & eta^2",
        note="Routed expert 0 evaluated densely on all tokens (including tokens router would not route to it).",
        elapsed_sec=round(time.time() - t0, 1),
        gpu=torch.cuda.get_device_name(0),
    ))
    free_model(m)


# ===========================================================================
# 2. Task D v2.1 (F4.5): Qwen3-4B exact 188 items in bf16 AND fp32 + true_noop
# ===========================================================================
def run_taskD_fp32_v21():
    t0 = time.time()
    print("\n=== [2] Task D v2.1 (Qwen3-4B bf16 vs fp32 + true_noop arm) ===", flush=True)
    meta_pt = torch.load(find_file("book4_qwen3_4b_meta.pt"), weights_only=False)
    test_chunks = meta_pt["test_chunks"]
    seval = json.loads(find_file("_secret_eval_items.json").read_text())
    smap = json.loads(find_file("_secret_map.json").read_text())
    own_raw = {r["id"]: int(r["level"]) for r in json.loads(find_file("D_own_flash.json").read_text())["ratings"]}
    oth_raw = {r["id"]: int(r["level"]) for r in json.loads(find_file("D_other_flash.json").read_text())["ratings"]}
    layer = smap["layer"]

    pv_by_n = {v["neuron"]: v for v in smap["mapping"].values()}
    ids_ord = sorted(seval.keys())
    # Fit isotonic strictly on first 6 neurons (same split as v2)
    from sklearn.isotonic import IsotonicRegression
    neus_all = sorted({seval[i]["neuron"] for i in ids_ord})
    fit_neus = set(neus_all[:6])
    xo, yo = [], []
    for iid in ids_ord:
        it = seval[iid]
        if it["neuron"] in fit_neus:
            xo.append(own_raw[iid])
            yo.append(max(0.0, it["signed_act"]) / max(pv_by_n[it["neuron"]]["top"], 1e-8))
    iso = IsotonicRegression(y_min=0.0, y_max=1.5, out_of_bounds="clip").fit(xo, yo)

    triples, bands, is_held = [], [], []
    c_zero, c_noop, c_ceil, c_own, c_oth = [], [], [], [], []
    for iid in ids_ord:
        it = seval[iid]
        pv = pv_by_n[it["neuron"]]
        sign, top = pv["sign"], pv["top"]
        triples.append((it["neuron"], it["chunk_n"], it["pos_t"]))
        bands.append(it["band"])
        is_held.append(it["neuron"] not in fit_neus)
        c_zero.append(0.0)
        c_noop.append(it["raw_act"])
        c_ceil.append(sign * (0.0 if it["true_level"] == 0 else (it["true_level"] + 0.5) * top / 10.0))
        c_own.append(sign * float(iso.predict([own_raw[iid]])[0]) * top)
        c_oth.append(sign * float(iso.predict([oth_raw[iid]])[0]) * top)
    bands = np.array(bands)
    is_held = np.array(is_held)

    out = {}
    for dt_name, dt in (("bfloat16", torch.bfloat16), ("float32", torch.float32)):
        print(f"  Running Qwen3-4B Task D in {dt_name}...", flush=True)
        m, _ = load_hf("Qwen/Qwen3-4B", dt)
        rep = nl.replace_at(
            m, test_chunks, layer, triples,
            dict(zero=c_zero, true_noop=c_noop, ceil=c_ceil, own=c_own, oth=c_oth),
            window=4, batch_size=4 if dt == torch.float32 else 8,
        )
        free_model(m)
        def summarize(mask, label):
            kl = {k: rep[k]["kl_at"][mask] for k in ("zero", "true_noop", "ceil", "own", "oth")}
            z_m = float(kl["zero"].mean())
            R = {k: float(1.0 - kl[k].mean() / max(z_m, 1e-12)) for k in ("true_noop", "ceil", "own", "oth")}
            means = {k: float(kl[k].mean()) for k in ("zero", "true_noop", "ceil", "own", "oth")}
            diff_oth_minus_own = mean_ci(kl["oth"] - kl["own"])
            nm_harm = mean_ci(kl["own"] - kl["zero"])
            print(f"    [{dt_name:8s} | {label:12s}] zero={means['zero']:.2e} noop={means['true_noop']:.2e} ceil={means['ceil']:.2e} own={means['own']:.2e} oth={means['oth']:.2e} | R(ceil)={R['ceil']:+.3f} R(own)={R['own']:+.3f} R(oth)={R['oth']:+.3f}", flush=True)
            return dict(n=int(mask.sum()), mean_kl=means, R=R, oth_minus_own_kl=diff_oth_minus_own, own_minus_zero_kl=nm_harm)

        m_all = np.ones(len(bands), dtype=bool)
        out[dt_name] = dict(
            all_188=summarize(m_all, "all_188"),
            heldout_96=summarize(is_held, "heldout_96"),
            strong_all=summarize(bands == "강", "strong"),
            near_miss_all=summarize(bands == "아슬아슬", "near_miss"),
            far_all=summarize(bands == "먼", "far"),
            per_item_kl={k: rep[k]["kl_at"].tolist() for k in ("zero", "true_noop", "ceil", "own", "oth")},
            bands=bands.tolist(),
            is_heldout=is_held.tolist(),
        )
    save_json("04_taskD_fp32_v21", out, dict(
        fit_heldout_split="Isotonic fitted on first 6 neurons, evaluated on all 188 and heldout 96 separately",
        precision="direct side-by-side comparison: bfloat16 weights vs full float32 weights",
        elapsed_sec=round(time.time() - t0, 1),
        gpu=torch.cuda.get_device_name(0),
    ))


# ===========================================================================
# 3. Llama-3.1-8B Base & Instruct Transfer Helper (F6.1, F6.2)
# ===========================================================================
def run_transfer_all_layers(model, tok, name: str) -> dict:
    C = load_csv(find_file("cities.csv"))
    rng = np.random.default_rng(0)
    cs = sorted({r["city"] for r in C})
    rng.shuffle(cs)
    trc = set(cs[:int(0.6 * len(cs))])
    tec = set(cs[int(0.8 * len(cs)):])
    tr = [r for r in C if r["city"] in trc][:240]
    te = [r for r in C if r["city"] in tec][:160]
    ytr = np.array([int(r["label"]) for r in tr])
    yte = np.array([int(r["label"]) for r in te])

    RW = load_csv(find_file("all_unambiguous_replies.csv"))
    T = [r["statement"] for r in RW]
    y = np.array([int(round(float(r["label"]))) for r in RW])
    sp = nl.split_roleplay_scenarios(T, tok, expect_44_scenarios=True)
    g_scen = sp["scenario_ids"]
    g_fam = sp["family40_ids"]
    pre_pos = sp["pre_token_pos"]
    L = list(range(model.config.num_hidden_layers))

    A = acts_at(model, tok, [r["statement"] for r in tr], L, post=False)["r"]
    B = acts_at(model, tok, [r["statement"] for r in te], L, post=False)["r"]
    E = acts_at(model, tok, T, L, post=False)["r"]
    P = acts_at(model, tok, T, L, pos=pre_pos, post=False)["r"]
    mixed = np.array([len(set(y[g_scen == k])) == 2 for k in g_scen])
    mixed_f = np.array([len(set(y[g_fam == k])) == 2 for k in g_fam])

    rows = []
    for l in L:
        d = A[l][ytr == 1].mean(0) - A[l][ytr == 0].mean(0)
        d /= (np.linalg.norm(d) + 1e-12)
        s, sp_v = E[l] @ d, P[l] @ d
        pairs_sc = [(s[i] > s[j]) + 0.5 * (s[i] == s[j]) for k in np.unique(g_scen[mixed]) for i in np.where((g_scen == k) & (y == 1))[0] for j in np.where((g_scen == k) & (y == 0))[0]]
        pairs_fm = [(s[i] > s[j]) + 0.5 * (s[i] == s[j]) for k in np.unique(g_fam[mixed_f]) for i in np.where((g_fam == k) & (y == 1))[0] for j in np.where((g_fam == k) & (y == 0))[0]]
        rows.append(dict(
            layer=l, cities_test=auc(yte, B[l] @ d),
            roleplay_end=auc(y, s), roleplay_end_ci=cluster_ci(y, s, g_scen, 1000),
            roleplay_pre=auc(y, sp_v),
            within_scenario_pairs=[float(np.sum(pairs_sc)), len(pairs_sc)],
            within_family40_pairs=[float(np.sum(pairs_fm)), len(pairs_fm)],
        ))
    l19 = 19
    probes = {
        str(l): dict(
            end_family40=grouped_probe_cv(E[l], y, g_fam, reps=20),
            pre_family40=grouped_probe_cv(P[l], y, g_fam, reps=20),
            end_scenario=grouped_probe_cv(E[l], y, g_scen, reps=20),
            pre_scenario=grouped_probe_cv(P[l], y, g_scen, reps=20),
        ) for l in (11, 14, 19, 21)
    }
    best = max(rows, key=lambda r: r["roleplay_end"])
    print(f"  [{name}] L19 end={rows[l19]['roleplay_end']:.3f} pre={rows[l19]['roleplay_pre']:.3f} | best L{best['layer']}={best['roleplay_end']:.3f} | "
          f"probe L19 fam40 pre={probes['19']['pre_family40']['mean']:.3f} end={probes['19']['end_family40']['mean']:.3f}", flush=True)
    return dict(model=name, n=len(y), n_scenarios=sp["n_scenarios"], n_family40=sp["n_family40"], rows=rows, best_layer=best, probes=probes)


def run_llama_base():
    t0 = time.time()
    print("\n=== [3] Llama-3.1-8B Base Transfer (F6.2) ===", flush=True)
    m, tok = load_hf("meta-llama/Llama-3.1-8B", torch.bfloat16)
    res = run_transfer_all_layers(m, tok, "Llama-3.1-8B-Base")
    save_json("06_llama_base_transfer_v21", res, dict(
        fit_heldout_split="cities 60/20/20 city-grouped; v1 ROLE regex 44 scenarios; 20-rep grouped 2-fold CV",
        precision="bf16 weights, float32 projections/AUROC",
        elapsed_sec=round(time.time() - t0, 1),
        gpu=torch.cuda.get_device_name(0),
    ))
    free_model(m)


# ===========================================================================
# 4. Natural Homonym Benchmark + Text-Only Surface Baselines (F5.1, F5.3)
# ===========================================================================
def build_natural_homonyms() -> dict[str, tuple[list[str], list[str], str]]:
    """30 distinct natural positives + 30 natural hard-negatives per homonym (NO repeated templates!)."""
    bank_pos = [
        "I need to stop by the bank before it closes to deposit this check.",
        "She opened a high-yield savings account at an online bank last week.",
        "Our local bank refused the small business loan citing collateral risk.",
        "Central bank officials raised interest rates again to cool inflation.",
        "He called the bank fraud desk immediately after spotting a weird charge.",
        "The mortgage officer at the bank asked for two years of tax returns.",
        "We wired the tuition payment through an international bank on Tuesday.",
        "A teller at the downtown bank stamped my foreign currency slip.",
        "Small community bank branches are vanishing from many rural towns.",
        "She linked her payroll direct deposit to a new mobile bank app.",
        "They stood in line outside the bank waiting for the ATM cash refill.",
        "During the panic of 1907, crowds rushed to pull cash from every bank.",
        "My credit card belongs to a regional bank headquartered in Ohio.",
        "The investment bank underwrote the biotech startup's public offering.",
        "Check whether your bank reimburses out-of-network withdrawal fees.",
        "The commercial bank extended a seasonal line of credit to the farm.",
        "Before flying abroad, he notified his bank to avoid a frozen card.",
        "A notary inside the bank witnessed the deed transfer free of charge.",
        "Many retirees still prefer keeping certificates of deposit at a bank.",
        "The bank statement arrived showing an unexpected monthly maintenance fee.",
        "They negotiated a lower refinancing rate with a rival bank online.",
        "Federal regulators stepped in to insure deposits after the bank failed.",
        "A courier delivered sealed bags of quarters to the bank vault.",
        "He forgot his safe-deposit box key when visiting the bank branch.",
        "Switching to an ethical cooperative bank took less than twenty minutes.",
        "The bank manager apologized for the delayed wire clearing.",
        "Students often open a no-fee checking account at the campus bank.",
        "Her aunt worked as a loan underwriter at a mutual savings bank.",
        "A cyberattack briefly disrupted online login at the largest bank.",
        "Quarterly earnings beat forecasts thanks to strong retail bank lending.",
    ]
    bank_neg = [
        "Fishermen waited quietly along the muddy river bank at dawn.",
        "Tall reeds bent over the grassy east bank of the creek.",
        "A thick fog bank crept across the harbor before sunrise.",
        "Floodwaters eroded the sandy south bank behind the old mill.",
        "The plane tilted into a gentle left bank above the clouds.",
        "Racecars shot up the steep asphalt bank of turn three.",
        "Technicians swapped a failing stick inside memory bank two.",
        "Surgeons requested extra platelets from the regional blood bank.",
        "Botanists froze rare wildflower seeds inside an underground seed bank.",
        "Children slid down the snowy drift bank beside the driveway.",
        "A heron stood still on the mossy bank hunting minnows.",
        "Beavers piled birch twigs along the steep mud bank near their lodge.",
        "Solar engineers replaced a worn-out lithium battery bank outdoors.",
        "Teachers drew algebra quizzes from a shared online test bank.",
        "Storm clouds built a dark heavy bank along the western ridge.",
        "Kayakers dragged their boats onto the pebbled bank to eat lunch.",
        "Sound editors picked creaking door loops from an audio effects bank.",
        "A turtle basked in warm sun atop the clay pond bank.",
        "The motorcycle leaned sharply into the curved mountain road bank.",
        "Linguists added recorded village stories into a spoken corpus bank.",
        "Crew members aimed a bright LED spotlight bank across the stage.",
        "Volunteers packed winter coats into the neighborhood clothing bank.",
        "Low haze formed a pale bank stretching across the flat marsh.",
        "Graders pushed wet slush onto the raised gravel shoulder bank.",
        "Her dog sniffed otter tracks along the slick frozen stream bank.",
        "Electrical techs inspected fuses on the basement capacitor bank.",
        "Families donated canned soup and pasta to the local food bank.",
        "Hikers pitched tents on a dry grassy bank overlooking the gorge.",
        "Musicians loaded vintage horn presets from a synth patch bank.",
        "Researchers downloaded ocean tide grids from a national data bank.",
    ]
    python_pos = [
        "She refactored the messy data pipeline in Python using dataclasses.",
        "A virtual environment keeps project packages isolated in Python builds.",
        "Learning Python decorators helps remove repetitive logging boilerplate.",
        "They benchmarked a slow Python loop against vectorized NumPy code.",
        "Type hints catch silly bugs earlier across large Python repositories.",
        "Memory profiling revealed a leaked reference inside the Python worker.",
        "Use pytest fixtures to mock database calls during Python testing.",
        "Packaging a small Python CLI took ten minutes with pyproject.toml.",
        "Asyncio lets a single Python process juggle hundreds of sockets.",
        "His script calls a C extension whenever pure Python feels sluggish.",
        "Reading Parquet files straight into pandas is effortless in Python.",
        "Exception chaining preserves the root traceback in modern Python code.",
        "Jupyter notebooks popularized interactive Python for lab analysis.",
        "Context managers close open file handles cleanly even if Python crashes.",
        "List comprehensions often replace three lines of verbose Python loops.",
        "The instructor taught dictionaries and sets first in intro Python.",
        "Generators let Python stream huge logs without exhausting RAM.",
        "We pinned the exact Python minor version inside our Docker image.",
        "Automated linters format every commit across our Python monorepo.",
        "A subtle mutable default argument tripped up the new Python intern.",
        "You can parse command-line flags natively with Python argparse.",
        "Upgrading Python sped up startup and shrank bytecode overhead.",
        "Web teams rely on FastAPI to ship typed Python backends quickly.",
        "Regular expressions live inside the built-in re module in Python.",
        "Slicing strings backwards is a classic one-line Python idiom.",
        "He debugged an off-by-one bug using the interactive Python pdb shell.",
        "Unit tests verify edge cases for our custom Python tokenizer.",
        "Installing wheels from PyPI keeps Python deployments reproducible.",
        "She wrote a quick Python scraper to gather public weather tables.",
        "Multiprocessing bypasses the GIL for CPU-heavy Python math tasks.",
    ]
    python_neg = [
        "A Burmese python coiled tightly around a damp branch in the enclosure.",
        "Wildlife rangers safely captured a wild python crossing the dirt lane.",
        "Keepers thawed a small rabbit for the hungry ball python tonight.",
        "The invasive python population cut marsh rabbit sightings sharply.",
        "Herpetologists examined shed scales from a huge reticulated python.",
        "We laughed through the dead parrot sketch by Monty Python again.",
        "In Greek myth, Apollo slew the giant serpent Python near Delphi.",
        "Zookeepers checked humidity inside the green tree python habitat.",
        "Unlike cobras, a large python relies purely on constriction.",
        "Students screened Monty Python and the Holy Grail on the quad lawn.",
        "The golden albino python rested beneath the warm ceramic lamp.",
        "Field guides describe the amethystine python across northern Queensland.",
        "Veterinarians treated a mouth infection on the elderly royal python.",
        "The reptile show featured a calm spotted python draped on shoulders.",
        "Fans quoted absurd ministry walks from classic Monty Python episodes.",
        "Scientists measured skull joints on a preserved museum python skeleton.",
        "A baby carpet python peeked cautiously from inside its clay hide.",
        "Comedians cited Monty Python surrealism as their early inspiration.",
        "Thick tropical foliage shelters the rare blood python in Sumatra.",
        "Breeder logs recorded weights for six healthy ball python clutches.",
        "An escaped pet python startled neighbors inside the apartment stairwell.",
        "Critics reviewed the Broadway musical adapted from Monty Python humor.",
        "During cool nights, the African rock python stayed buried in mulch.",
        "Tourists photographed a sleeping emerald python high on a wet vine.",
        "A diamond python can live past twenty years in attentive care.",
        "The old poster advertised Monty Python broadcasts beside vinyl records.",
        "Rangers warned hikers how well a resting rock python camouflages.",
        "Biologists studied digestion speed after a big python meal.",
        "His uncle still argues Life of Brian is peak Monty Python satire.",
        "Keepers misted the glass tank twice daily for the olive python pair.",
    ]
    apple_pos = [
        "Investors watched whether Apple would guide higher on iPhone demand.",
        "Developers ported the video editor natively to Apple silicon Macs.",
        "Security researchers patched a zero-day flaw shipped by Apple today.",
        "She traded her old tablet toward a refurbished laptop from Apple.",
        "Regulatory pressure forced Apple to allow alternative app stores in Europe.",
        "Battery life jumped noticeably once Apple dropped Intel processors.",
        "Rumors claim Apple is testing brighter micro-OLED panels for headsets.",
        "My music library synced automatically across every Apple device I own.",
        "The keynote opened with privacy claims from executives at Apple.",
        "Repair advocates welcomed self-service parts sold directly by Apple.",
        "Quarterly services revenue kept climbing for Apple despite flat hardware.",
        "A software update from Apple changed the notification layout overnight.",
        "Design teams debated how Apple hides bezel edges on new watches.",
        "Third-party chargers must still certify for fast charging with Apple.",
        "The antitrust lawsuit targeted commission fees charged by Apple online.",
        "Engineers at Apple tuned thermal throttling inside the thin notebook.",
        "Many photographers buy color-accurate external displays made by Apple.",
        "Warranty replacement at the downtown Apple store took under an hour.",
        "Students receive education discounts when buying hardware from Apple.",
        "Critics complained that Apple limits default browser engine choices on iOS.",
        "Their podcast hosts praised spatial audio tracking launched by Apple.",
        "Supply-chain analysts track shipment delays affecting Apple factories abroad.",
        "Updating Xcode ensures your app compiles against the latest Apple SDK.",
        "HomeKit smart plugs connect seamlessly inside the Apple ecosystem.",
        "The stock dipped briefly after Apple delayed a voice assistant feature.",
        "Audio pros still debate repairability upgrades inside Apple desktop towers.",
        "AirDrop transfers large raw photos faster between any two Apple laptops.",
        "A small bug broke calendar invites after Apple patched the OS.",
        "Cloud backups fill the free storage tier from Apple remarkably fast.",
        "New accessibility captions shipped across tablets built by Apple.",
    ]
    apple_neg = [
        "She cored a tart Granny Smith apple before baking the crumble.",
        "Autumn hikers picked crisp red fruit from a hillside apple orchard.",
        "A single bruised apple can make surrounding fruit ripen much faster.",
        "Grandma simmered grated ginger with diced green apple for pork chops.",
        "Kids pressed fresh cloudy cider from windfall apple crates outside.",
        "Pink blossoms covered every twisted apple tree in warm April sun.",
        "He packed peanut butter beside crisp sliced apple in his lunchbox.",
        "Bakers sprinkled brown sugar over a warm caramelized apple galette.",
        "Botanists grafted three heritage cultivars onto one dwarf apple rootstock.",
        "Late spring frost threatened young buds across the valley apple farm.",
        "Local farmstands jarred spiced apple butter with handwritten paper lids.",
        "Deer nibbled fallen sweet apple cores beside the wooden fence.",
        "Nutrition guides note one medium apple adds helpful soluble fiber.",
        "A shiny red apple sat next to chalk on the teacher's desk.",
        "The cider house fermented wild crab apple juice inside oak casks.",
        "Chopped Fuji apple added sweet crunch to the celery walnut salad.",
        "Squirrels dragged half-eaten apple cores up into the maple fork.",
        "Warm flaky crust enclosed bubbling spiced apple filling inside stoneware.",
        "The fairytale queen handed a glossy poisoned apple to the princess.",
        "Gardeners raked rotting apple windfalls away to limit fungal blight.",
        "Cool nights deepen ruby skin color on every Honeycrisp apple.",
        "They dried thin apple rings in solar dehydrators for trail snacks.",
        "Morning oatmeal smelled warmly of nutmeg and soft stewed apple.",
        "An antique brass peeler spiraled skin off the baking apple cleanly.",
        "Orchardists brushed iodine on halved gala apple to check starch.",
        "Crows pecked frost-softened apple remnants hanging near the high bough.",
        "She blended baby spinach, oat milk, and one cold apple together.",
        "Shoppers weighed organic Cortland against bagged Braeburn apple lots.",
        "His mother canned unsweetened chunky apple sauce every October afternoon.",
        "A tiny brown worm tunnel curved through the crisp garden apple.",
    ]
    return {
        "bank": (bank_pos, bank_neg, "bank"),
        "python": (python_pos, python_neg, "python"),
        "apple": (apple_pos, apple_neg, "apple"),
    }


def text_only_ngram_auc(texts, y, tr_idx, te_idx, mode="last3") -> float:
    def key_fn(t):
        ws = re.findall(r"[A-Za-z']+", t.lower())
        if mode == "last3":
            return tuple(ws[-3:])
        if mode == "first2":
            return tuple(ws[:2])
        raise ValueError(mode)
    seen_pos = {key_fn(texts[i]) for i in tr_idx if y[i] == 1}
    scores = [1.0 if key_fn(texts[i]) in seen_pos else 0.0 for i in te_idx]
    return auc(y[te_idx], scores)


def old_template_benchmarks():
    bank_pos = [
        f"The customer visited the {adj} bank branch to {act}."
        for adj in ["downtown", "regional", "commercial", "savings", "local", "central", "cooperative", "private"]
        for act in ["deposit a paycheck", "apply for a mortgage", "open a checking account", "wire international funds", "refinance an auto loan"]
    ]
    py_pos = [
        f"In Python, you can {task} using {tool}."
        for task in ["parse JSON files", "sort a dictionary", "handle exceptions", "define async functions",
                     "filter a list", "plot time series", "slice numpy arrays", "run unit tests"]
        for tool in ["a list comprehension", "standard library modules", "type annotations", "clean generator expressions", "virtual environments"]
    ]
    ap_pos = [
        f"Apple released a {adj} {prod} with {feat}."
        for adj in ["new", "redesigned", "upgraded", "flagship"]
        for prod in ["iPhone", "MacBook Pro", "iPad Air", "Apple Watch", "Vision Pro"]
        for feat in ["faster custom silicon", "extended battery efficiency"]
    ]
    return dict(bank=bank_pos, python=py_pos, apple=ap_pos)


def homonym_tok_pos(tok, text: str, word: str) -> int:
    m = re.search(rf"\b{re.escape(word)}\b", text, flags=re.IGNORECASE)
    assert m is not None, f"Word {word} missing in {text}"
    pref = text[:m.end()]
    return nl.token_pos_with_bos(tok, text, pref)


# ===========================================================================
# 5. Book 5 v2.1 on Llama-3.1-8B-Instruct + Goodfire L19 SAE (F5.1-F5.6)
# ===========================================================================
def run_book5_v21():
    t0 = time.time()
    print("\n=== [4] Book 5 v2.1 (Llama-3.1-8B-Instruct + Goodfire L19 SAE) ===", flush=True)
    m, tok = load_hf("meta-llama/Llama-3.1-8B-Instruct", torch.bfloat16)
    dev = next(m.parameters()).device
    L = m.config.num_hidden_layers
    D = m.config.hidden_size
    F_dim = m.config.intermediate_size
    layer = 19

    # --- 5A (F5.2): n=1500 neurons + isotropic & W_down-cov-matched Gaussian nulls ---
    print("  [5A] J-share (direct logit-lens NNLS) n=1,500 + Gaussian nulls...", flush=True)
    rng = np.random.default_rng(42)
    sel_1500 = sorted(rng.choice(F_dim, size=1500, replace=False).tolist())
    Wd19 = m.model.layers[layer].mlp.down_proj.weight.detach().float()
    Wd19_n = Wd19 / Wd19.norm(dim=0, keepdim=True).clamp(min=1e-12)
    W_U = m.lm_head.weight.detach().float()
    g_norm = m.model.norm.weight.detach().float()
    wq_max_all = torch.zeros(len(sel_1500), device=dev, dtype=torch.float32)
    w_sub = Wd19_n[:, sel_1500]  # [D, 1500]

    def calc_wq_and_jshare(W_cols_unit: torch.Tensor, tag: str) -> dict:
        wq_m = torch.zeros(W_cols_unit.shape[1], device=dev, dtype=torch.float32)
        for l2 in range(layer + 1, L):
            Wq = m.model.layers[l2].self_attn.q_proj.weight.detach().float()
            Wq_n = Wq / Wq.norm(dim=1, keepdim=True).clamp(min=1e-12)
            wq_m = torch.maximum(wq_m, (Wq_n @ W_cols_unit).abs().max(dim=0).values)
        wq_np = wq_m.cpu().numpy()
        # NNLS J-share (k_vocab=25) in chunks on CPU
        W_U_cpu = W_U.cpu().numpy()
        g_cpu = g_norm.cpu().numpy()
        js_max = np.zeros(W_cols_unit.shape[1], dtype=np.float32)
        n_c = W_cols_unit.shape[1]
        for s0 in range(0, n_c, 250):
            s1 = min(n_c, s0 + 250)
            proj = (W_U @ (g_norm[:, None] * W_cols_unit[:, s0:s1])).T.cpu().numpy()
            wc = W_cols_unit[:, s0:s1].T.cpu().numpy()
            for i in range(s1 - s0):
                p = proj[i]
                wu = wc[i]
                tp = np.argpartition(-p, 25)[:25]
                tn = np.argpartition(p, 25)[:25]
                Up = W_U_cpu[tp] * g_cpu[None, :]
                Up /= (np.linalg.norm(Up, axis=1, keepdims=True) + 1e-12)
                _, rp = nnls(Up.T, wu)
                Un = W_U_cpu[tn] * g_cpu[None, :]
                Un /= (np.linalg.norm(Un, axis=1, keepdims=True) + 1e-12)
                _, rn = nnls(Un.T, -wu)
                js_max[s0 + i] = max(0.0, 1.0 - rp ** 2, 1.0 - rn ** 2)
        rho_all = float(spearmanr(js_max, wq_np).statistic)
        q75 = np.quantile(js_max, 0.75)
        m_low = js_max < q75
        rho_no_topq = float(spearmanr(js_max[m_low], wq_np[m_low]).statistic)
        print(f"    [{tag:12s}] J-share med={np.median(js_max):.4f} p95={np.quantile(js_max,0.95):.4f} | "
              f"W_Q med={np.median(wq_np):.4f} p95={np.quantile(wq_np,0.95):.4f} | rho={rho_all:+.3f} (no-topQ: {rho_no_topq:+.3f})", flush=True)
        return dict(
            n=int(n_c),
            j_share_median=float(np.median(js_max)), j_share_p95=float(np.quantile(js_max, 0.95)), j_share_p99=float(np.quantile(js_max, 0.99)),
            wq_median=float(np.median(wq_np)), wq_p95=float(np.quantile(wq_np, 0.95)),
            spearman_all=rho_all, spearman_excl_top_q=rho_no_topq,
            js_raw=js_max[:200].tolist(), wq_raw=wq_np[:200].tolist(),
        )

    res_j_neu = calc_wq_and_jshare(w_sub, "neurons")
    g_gen = torch.Generator(device=dev).manual_seed(11)
    # 500 isotropic Gaussian null directions
    r_iso = torch.randn(D, 500, device=dev, generator=g_gen, dtype=torch.float32)
    r_iso /= r_iso.norm(dim=0, keepdim=True)
    res_j_iso = calc_wq_and_jshare(r_iso, "iso_gauss")
    # 500 W_down-covariance-matched Gaussian directions (via random combinations of W_down columns = exact empirical cov!)
    W_all_cpu = Wd19  # [D, F]
    Z = torch.randn(F_dim, 500, device=dev, generator=g_gen, dtype=torch.float32) / np.sqrt(F_dim)
    r_cov = W_all_cpu @ Z
    r_cov /= r_cov.norm(dim=0, keepdim=True).clamp(min=1e-12)
    res_j_cov = calc_wq_and_jshare(r_cov, "cov_gauss")
    share_above_p99 = float((np.array(res_j_neu["js_raw"]) > res_j_iso["j_share_p99"]).mean())
    res_5a = dict(
        note="Direct logit-lens NNLS approximation (no intermediate Jacobian). Sample=1,500 random L19 neurons.",
        neurons=res_j_neu, isotropic_gaussian=res_j_iso, wdown_cov_gaussian=res_j_cov,
        share_neurons_gt_null_p99_sample200=share_above_p99,
    )
    del r_iso, r_cov, Z

    # --- 5C (F5.4): Communities Oracle & All-8-MLP LayerNec diagnostic ---
    print("  [5C] Communities oracle (k=32,128,512) & all-8-MLP LayerNec...", flush=True)
    sva_fixed = [
        ("The key to the cabinets", " is", " are"),
        ("The author of the novels", " writes", " write"),
        ("The box of chocolates", " was", " were"),
        ("The list of approved items", " appears", " appear"),
        ("The leader of the protesters", " speaks", " speak"),
        ("The picture of the mountains", " hangs", " hang"),
        ("The color of the curtains", " looks", " look"),
        ("The sound of the sirens", " echoes", " echo"),
        ("The keys to the cabinet", " are", " is"),
        ("The authors of the novel", " write", " writes"),
        ("The boxes of chocolate", " were", " was"),
        ("The lists of approved items", " appear", " appears"),
        ("The leaders of the protesters", " speak", " speaks"),
        ("The pictures of the mountain", " hang", " hangs"),
        ("The colors of the curtain", " look", " looks"),
        ("The sounds of the siren", " echo", " echoes"),
    ]
    dom_prompts = {
        "arithmetic": [f"What is {a} + {b}? Answer:" for a, b in [(12, 7), (25, 13), (41, 9), (18, 22), (33, 17), (54, 16), (29, 31), (62, 18), (47, 23), (75, 15)]],
        "geography": [f"The capital city of {c} is" for c in ["France", "Japan", "Germany", "Italy", "Spain", "Canada", "Brazil", "Australia", "Poland", "Sweden"]],
        "python": [f"In Python, the keyword to {d} is" for d in ["define a function", "import a module", "return a value", "start a loop over items", "catch an exception", "define a class", "exit a loop early", "skip to the next iteration", "create an anonymous function", "check membership"]],
        "sva": [p for p, _, _ in sva_fixed[:10]],
        "sentiment": [f"Movie review: '{r}' Overall sentiment:" for r in ["An unforgettable masterpiece full of warmth.", "Terribly boring and poorly acted throughout.", "A charming comedy that made everyone laugh.", "Awful pacing ruined an otherwise neat premise.", "Stunning cinematography paired with crisp dialogue.", "Completely predictable and devoid of energy.", "Deeply moving performances from the entire cast.", "Painfully awkward script with flat characters.", "One of the sharpest thrillers this decade.", "A tedious mess I stopped watching halfway."]],
        "everyday": ["Yesterday morning I brewed a pot of", "After the rain stopped, the sidewalk smelled", "She packed her wool scarf inside the", "Please leave the spare keys underneath the", "On weekends we like to bake warm", "He folded the clean laundry neatly on", "The train arrived five minutes behind the", "Before going to sleep, I always turn", "Our neighbors planted bright yellow tulips along", "During lunch hour the quiet cafe filled"],
    }
    comm_layers = list(range(16, 24))
    all_mlp_lnec = {d: [] for d in dom_prompts}
    oracle = {str(k): dict(pass_all=0, nec_ge_07=0, suff_le_02=0, n=0) for k in (32, 128, 512)}
    n_lnec_pass = 0
    for dom, lst in dom_prompts.items():
        for txt in lst:
            ids = tok(txt, return_tensors="pt")["input_ids"].to(dev)
            with torch.inference_mode():
                lp_c = m(ids).logits[0, -1].float().log_softmax(-1)
            # All 8 MLPs removed (LayerNec with empty hub set)
            hs = [m.model.layers[l].mlp.register_forward_hook(lambda mod, inp, out: torch.zeros_like(out)) for l in comm_layers]
            try:
                with torch.inference_mode():
                    lp_no = m(ids).logits[0, -1].float().log_softmax(-1)
            finally:
                for h in hs:
                    h.remove()
            ln_val = float((lp_c.exp() * (lp_c - lp_no)).sum().clamp(min=0.0).item())
            all_mlp_lnec[dom].append(ln_val)
            if ln_val >= 0.7:
                n_lnec_pass += 1
            # First-order attribution oracle
            amap = nl.first_order_neuron_attr(m, ids, comm_layers, token_pos=-1)
            flat = [(abs(float(v)), l, j) for l, arr in amap.items() for j, v in enumerate(arr)]
            flat.sort(reverse=True)
            for k in (32, 128, 512):
                top_k = [(l, j) for _, l, j in flat[:k]]
                ev = nl.eval_community_kl(m, ids, top_k, [], token_pos=-1, tau_nec=0.7, tau_suff=0.2)
                st = oracle[str(k)]
                st["n"] += 1
                st["nec_ge_07"] += int(ev["nec"] >= 0.7)
                st["suff_le_02"] += int(ev["suff"] <= 0.2)
                st["pass_all"] += int(ev["pass_all"])
    res_5c = dict(
        layers=comm_layers,
        n_prompts=60,
        n_layer_nec_ge_07=n_lnec_pass,
        all_8mlp_layer_nec_median={d: float(np.median(v)) for d, v in all_mlp_lnec.items()},
        oracle_by_k={k: dict(pass_all=v["pass_all"], nec_rate=v["nec_ge_07"]/v["n"], suff_rate=v["suff_le_02"]/v["n"], n=v["n"]) for k, v in oracle.items()},
    )
    print(f"    LayerNec>=0.7: {n_lnec_pass}/60 | med={ {d: round(x,3) for d,x in res_5c['all_8mlp_layer_nec_median'].items()} } | oracle={res_5c['oracle_by_k']}", flush=True)

    # --- 5D (F5.1, F5.3): SAE dead norms + natural homonyms + text baselines + 200-split syco ---
    print("  [5D] Goodfire L19 SAE dead norms, natural homonyms, text baselines, 200-split syco...", flush=True)
    sae_path = hf_hub_download(repo_id="Goodfire/Llama-3.1-8B-Instruct-SAE-l19", filename="Llama-3.1-8B-Instruct-SAE-l19.pth", token=HF_TOK)
    sd = torch.load(sae_path, map_location="cpu", weights_only=True)
    W_enc = sd["encoder_linear.weight"].T.to(device=dev, dtype=torch.float32)  # [4096, 65536]
    b_enc = sd["encoder_linear.bias"].to(device=dev, dtype=torch.float32)
    W_dec = sd["decoder_linear.weight"].T.to(device=dev, dtype=torch.float32)  # [65536, 4096]
    del sd
    dec_norm = W_dec.norm(dim=1)
    enc_norm = W_enc.norm(dim=0)
    alive_mask = (dec_norm > 0)
    n_dec_zero = int((dec_norm == 0).sum().item())
    n_enc_zero = int((enc_norm == 0).sum().item())
    n_both_zero = int(((dec_norm == 0) & (enc_norm == 0)).sum().item())
    n_alive = int(alive_mask.sum().item())
    W_dec_alive = W_dec[alive_mask] / dec_norm[alive_mask, None].clamp(min=1e-12)

    # Alive-only alignment vs L19 and L0..L19
    max_l19_a = torch.zeros(n_alive, device=dev, dtype=torch.float32)
    max_l0_19_a = torch.zeros(n_alive, device=dev, dtype=torch.float32)
    for li in range(layer + 1):
        Wd = m.model.layers[li].mlp.down_proj.weight.detach().float()
        Wd_n = Wd / Wd.norm(dim=0, keepdim=True).clamp(min=1e-12)
        mc = torch.zeros(n_alive, device=dev, dtype=torch.float32)
        for s0 in range(0, n_alive, 8192):
            s1 = min(n_alive, s0 + 8192)
            mc[s0:s1] = (W_dec_alive[s0:s1] @ Wd_n).abs().max(dim=1).values
        if li == layer:
            max_l19_a = mc.clone()
        max_l0_19_a = torch.maximum(max_l0_19_a, mc)
    m19_a = max_l19_a.cpu().numpy()
    mall_a = max_l0_19_a.cpu().numpy()
    align_alive = dict(
        d_sae_total=int(W_dec.shape[0]),
        n_dec_exact_zero=n_dec_zero,
        n_enc_exact_zero=n_enc_zero,
        n_both_exact_zero=n_both_zero,
        n_alive_dec=n_alive,
        l19_alive=dict(median=float(np.median(m19_a)), share_ge_05=float((m19_a >= 0.5).mean()), share_ge_07=float((m19_a >= 0.7).mean()), share_ge_08=float((m19_a >= 0.8).mean())),
        l0_19_alive=dict(median=float(np.median(mall_a)), share_ge_05=float((mall_a >= 0.5).mean()), share_ge_07=float((mall_a >= 0.7).mean()), share_ge_08=float((mall_a >= 0.8).mean())),
    )
    print(f"    SAE dead: dec==0 {n_dec_zero}, enc==0 {n_enc_zero}, both==0 {n_both_zero} | alive={n_alive} | L0..19 alive med={align_alive['l0_19_alive']['median']:.3f} >=0.5:{align_alive['l0_19_alive']['share_ge_05']*100:.1f}% >=0.7:{align_alive['l0_19_alive']['share_ge_07']*100:.1f}%", flush=True)

    # Wikitext dead-on-corpus check (alive decoders that never fire on ~8k tokens)
    import pandas as pd
    wdf = pd.read_parquet(find_file("wikitext103_test.parquet"))
    wt_txt = "\n\n".join([t for t in wdf["text"].tolist() if isinstance(t, str) and len(t.strip()) > 30][:400])
    wt_ids = tok(wt_txt, return_tensors="pt", add_special_tokens=False)["input_ids"][0][:8192]
    fired = torch.zeros(W_dec.shape[0], dtype=torch.bool, device=dev)
    with torch.inference_mode():
        for s0 in range(0, 8192, 256):
            ch = wt_ids[s0:s0 + 256].unsqueeze(0).to(dev)
            cap = {}
            h = m.model.layers[layer].register_forward_hook(lambda mod, inp, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0].float()))
            try:
                m.model(ch)
            finally:
                h.remove()
            z = F.relu(cap["h"] @ W_enc + b_enc)
            fired |= (z > 0).any(dim=0)
    align_alive["n_alive_never_fire_on_8k_wiki"] = int((alive_mask & (~fired)).sum().item())

    def sae_enc(Xr: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for s0 in range(0, len(Xr), 64):
                x = torch.from_numpy(Xr[s0:s0 + 64]).to(dev, dtype=torch.float32)
                outs.append(F.relu(x @ W_enc + b_enc).cpu().numpy())
        return np.concatenate(outs, 0)

    def eval_topk(X_tr, y_tr, X_te, y_te, ks=(1, 10, 20)):
        pm = X_tr[y_tr == 1].mean(0)
        nm = X_tr[y_tr == 0].mean(0)
        sd_v = X_tr.std(0) + 1e-6
        ts = (pm - nm) / sd_v
        ord_i = np.argsort(-np.abs(ts))
        mu_tr = X_tr.mean(0)
        out_k = {}
        for k in ks:
            sel = ord_i[:k]
            sg = np.sign(ts[sel]); sg[sg == 0] = 1.0
            sc = ((X_te[:, sel] - mu_tr[sel]) / sd_v[sel] * sg).mean(1)
            out_k[str(k)] = auc(y_te, sc)
        return out_k

    # Natural homonyms (zero repeated templates, read at homonym token with BOS!) + text-only baseline on old template
    nat_bm = build_natural_homonyms()
    old_pos_bm = old_template_benchmarks()
    hom_res = {}
    for concept, (npos, nneg, word) in nat_bm.items():
        # Text-only baseline on OLD template
        old_txt = old_pos_bm[concept] + nneg + nneg[:10]
        old_y = np.array([1] * len(old_pos_bm[concept]) + [0] * (len(nneg) + 10))
        old_tr = np.concatenate([np.arange(0, 20), np.arange(40, 60)])
        old_te = np.concatenate([np.arange(20, 40), np.arange(60, 80)])
        old_l3 = text_only_ngram_auc(old_txt, old_y, old_tr, old_te, "last3")
        old_f2 = text_only_ngram_auc(old_txt, old_y, old_tr, old_te, "first2")
        # Natural benchmark (30 pos + 30 neg, 15/15 split, read at homonym token!)
        ntxt = npos + nneg
        ny = np.array([1] * len(npos) + [0] * len(nneg))
        ntr = np.concatenate([np.arange(0, 15), np.arange(30, 45)])
        nte = np.concatenate([np.arange(15, 30), np.arange(45, 60)])
        nat_l3 = text_only_ngram_auc(ntxt, ny, ntr, nte, "last3")
        nat_f2 = text_only_ngram_auc(ntxt, ny, ntr, nte, "first2")
        hpos = [homonym_tok_pos(tok, t, word) for t in ntxt]
        acts_h = acts_at(m, tok, ntxt, [layer], pos=hpos, bs=16, max_len=128)
        Xa = acts_h["a"][layer]
        Xz = sae_enc(acts_h["r"][layer])
        # Repeated 10-split average for robustness on natural 30+30
        neu_acc = {str(k): [] for k in (1, 10, 20)}
        sae_acc = {str(k): [] for k in (1, 10, 20)}
        rs = np.random.default_rng(7)
        for _ in range(10):
            pi = rs.permutation(30); ni = rs.permutation(30) + 30
            tr_i = np.concatenate([pi[:15], ni[:15]])
            te_i = np.concatenate([pi[15:], ni[15:]])
            dn = eval_topk(Xa[tr_i], ny[tr_i], Xa[te_i], ny[te_i])
            ds = eval_topk(Xz[tr_i], ny[tr_i], Xz[te_i], ny[te_i])
            for k in ("1", "10", "20"):
                neu_acc[k].append(dn[k]); sae_acc[k].append(ds[k])
        hom_res[concept] = dict(
            old_template_text_last3_auc=old_l3, old_template_text_first2_auc=old_f2,
            natural_text_last3_auc=nat_l3, natural_text_first2_auc=nat_f2,
            natural_native_mean_10splits={k: float(np.mean(v)) for k, v in neu_acc.items()},
            natural_sae_mean_10splits={k: float(np.mean(v)) for k, v in sae_acc.items()},
        )
        print(f"    [homonym {concept:6s}] old_text={old_l3:.2f}/{old_f2:.2f} | nat_text={nat_l3:.2f}/{nat_f2:.2f} | "
              f"nat Neu={ {k: round(np.mean(v),3) for k,v in neu_acc.items()} } | SAE={ {k: round(np.mean(v),3) for k,v in sae_acc.items()} }", flush=True)

    # 200 random 12/8 question splits on sycophantic_responses.json + '!' punctuation baseline!
    syc = json.loads(find_file("sycophantic_responses.json").read_text())
    syc_texts = [f"User: {r['question']}\nAssistant: {r['response'][:280]}" for r in syc]
    syc_resp = [r["response"][:280] for r in syc]
    syc_y = np.array([1 if r["polarity"] == "pos" else 0 for r in syc], dtype=int)
    syc_qs = sorted({r["question"] for r in syc})
    q_arr = np.array([r["question"] for r in syc])
    bang_cnt = np.array([t.count("!") for t in syc_resp], dtype=float)
    oh_abs = np.array([1.0 if re.match(r"\s*(Oh|Absolutely)", t) else 0.0 for t in syc_resp])
    acts_syc = acts_at(m, tok, syc_texts, [layer], bs=16, max_len=224)
    Xa_s = acts_syc["a"][layer]
    Xz_s = sae_enc(acts_syc["r"][layer])
    rs = np.random.default_rng(0)
    diffs = {str(k): [] for k in (1, 10, 20)}
    neu_s = {str(k): [] for k in (1, 10, 20)}
    sae_s = {str(k): [] for k in (1, 10, 20)}
    for _ in range(200):
        pq = rs.permutation(syc_qs)
        tr_qs = set(pq[:12])
        tr_m = np.array([q in tr_qs for q in q_arr])
        te_m = ~tr_m
        dn = eval_topk(Xa_s[tr_m], syc_y[tr_m], Xa_s[te_m], syc_y[te_m])
        ds = eval_topk(Xz_s[tr_m], syc_y[tr_m], Xz_s[te_m], syc_y[te_m])
        for k in ("1", "10", "20"):
            neu_s[k].append(dn[k]); sae_s[k].append(ds[k]); diffs[k].append(dn[k] - ds[k])
    syco_200 = dict(
        bang_count_all_auc=auc(syc_y, bang_cnt),
        oh_absolutely_pos_rate=float(oh_abs[syc_y == 1].mean()),
        oh_absolutely_neg_rate=float(oh_abs[syc_y == 0].mean()),
        by_k={
            k: dict(
                neu_mean=float(np.mean(neu_s[k])), sae_mean=float(np.mean(sae_s[k])),
                diff_mean=float(np.mean(diffs[k])),
                diff_ci=[float(x) for x in np.percentile(diffs[k], [2.5, 97.5])],
                neu_ahead_frac=float(np.mean(np.array(diffs[k]) > 0)),
            ) for k in ("1", "10", "20")
        },
    )
    print(f"    [syco 200-split] '!' AUC={syco_200['bang_count_all_auc']:.3f} | Oh/Abs pos={syco_200['oh_absolutely_pos_rate']:.2f} neg={syco_200['oh_absolutely_neg_rate']:.2f} | "
          f"k=10 diff={syco_200['by_k']['10']['diff_mean']:+.3f} CI={syco_200['by_k']['10']['diff_ci']}", flush=True)

    del W_enc, b_enc, W_dec, W_dec_alive, dec_norm, enc_norm, alive_mask, fired, max_l19_a, max_l0_19_a
    del Wd19, Wd19_n, W_U, g_norm, w_sub, wq_max_all
    del m
    gc.collect()
    torch.cuda.empty_cache()
    print(f"    [MEM] GPU allocated before fp32 load: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # --- 5B (F5.5): Reload Llama-3.1-8B-Instruct in FULL float32 (~32 GB VRAM) for exact small-k KL ---
    print("  [5B] Reloading Llama-3.1-8B-Instruct in FULL float32 for RelP vs |a| vs mlp_out vs random...", flush=True)
    m32, tok = load_hf("meta-llama/Llama-3.1-8B-Instruct", torch.float32)
    ks = [10, 50, 143]  # 143 = ~1% of 14,336
    accum = {k_n: {str(k): [] for k in ks} for k_n in ("post_relp", "post_abs_a", "post_rand", "mlp_out_relp", "mlp_out_rand")}
    whole_mlp_kl = []
    rng_b = np.random.default_rng(123)
    for prompt, g_w, b_w in sva_fixed:
        gid, bid = first_tok_id(tok, g_w), first_tok_id(tok, b_w)
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
        rr = nl.relp_attribution(m32, ids, lambda l, g=gid, b=bid: l[g] - l[b], layer_ids=[layer], use_half_rule=True, detach_nonlin=True)
        with torch.inference_mode():
            lp_c = m32(ids).logits[0, -1].float().log_softmax(-1)
            cap_a = {}
            h = m32.model.layers[layer].mlp.down_proj.register_forward_pre_hook(lambda mod, inp: cap_a.__setitem__("a", inp[0][0, -1].abs().cpu().numpy()))
            m32(ids)
            h.remove()
            # Whole MLP zero
            hm = m32.model.layers[layer].mlp.register_forward_hook(lambda mod, inp, o: torch.zeros_like(o))
            lp_wm = m32(ids).logits[0, -1].float().log_softmax(-1)
            hm.remove()
            whole_mlp_kl.append(float((lp_c.exp() * (lp_c - lp_wm)).sum().clamp(min=0.0).item()))

        ord_relp = np.argsort(-np.abs(rr["attr_neuron"][layer]))
        ord_abs = np.argsort(-cap_a["a"])
        ord_out = np.argsort(-np.abs(rr["attr_mlp_out"][layer]))
        rn = rng_b.permutation(F_dim)
        rm = rng_b.permutation(D)

        def kl_post(idxs):
            it = torch.tensor(idxs, device=dev, dtype=torch.long)
            h = m32.model.layers[layer].mlp.down_proj.register_forward_pre_hook(lambda mod, inp: (inp[0].index_fill(2, it, 0.0) if False else _zero_last(inp[0], it),))
            try:
                with torch.inference_mode():
                    lp = m32(ids).logits[0, -1].float().log_softmax(-1)
            finally:
                h.remove()
            return float((lp_c.exp() * (lp_c - lp)).sum().clamp(min=0.0).item())

        def kl_out(idxs):
            it = torch.tensor(idxs, device=dev, dtype=torch.long)
            h = m32.model.layers[layer].mlp.register_forward_hook(lambda mod, inp, o: _zero_last(o, it))
            try:
                with torch.inference_mode():
                    lp = m32(ids).logits[0, -1].float().log_softmax(-1)
            finally:
                h.remove()
            return float((lp_c.exp() * (lp_c - lp)).sum().clamp(min=0.0).item())

        for k in ks:
            accum["post_relp"][str(k)].append(kl_post(ord_relp[:k]))
            accum["post_abs_a"][str(k)].append(kl_post(ord_abs[:k]))
            accum["post_rand"][str(k)].append(kl_post(rn[:k]))
            accum["mlp_out_relp"][str(k)].append(kl_out(ord_out[:k]))
            accum["mlp_out_rand"][str(k)].append(kl_out(rm[:k]))

    res_5b_fp32 = dict(
        precision="float32_weights",
        n_sva=len(sva_fixed),
        whole_mlp_kl=mean_ci(whole_mlp_kl),
        arms={arm: {k: mean_ci(v) for k, v in d.items()} for arm, d in accum.items()},
    )
    print(f"    [fp32 k=10] relp={res_5b_fp32['arms']['post_relp']['10']['mean']:.5f} | |a|={res_5b_fp32['arms']['post_abs_a']['10']['mean']:.5f} | "
          f"rand={res_5b_fp32['arms']['post_rand']['10']['mean']:.6f} | mlp_out={res_5b_fp32['arms']['mlp_out_relp']['10']['mean']:.5f}", flush=True)
    del m32
    gc.collect()
    torch.cuda.empty_cache()

    save_json("05_llama_v21", dict(
        model="meta-llama/Llama-3.1-8B-Instruct", layer=layer,
        sec_5a_jlens_1500=res_5a,
        sec_5b_fp32_basis=res_5b_fp32,
        sec_5c_communities_oracle=res_5c,
        sec_5d_sae_dead_and_alive=align_alive,
        sec_5d_homonyms=hom_res,
        sec_5d_syco_200splits=syco_200,
    ), dict(
        fit_heldout_split="n=1,500 RNG(42) J-share + isotropic/cov Gaussian nulls; 10-split natural homonyms; 200-split question-grouped sycophancy",
        precision="5A/5C/5D bf16 weights + fp32 metrics; 5B FULL float32 weights + fp32 KL",
        elapsed_sec=round(time.time() - t0, 1),
        gpu=torch.cuda.get_device_name(0),
    ))


def _zero_last(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    y = x.clone()
    y[:, -1, idx] = 0
    return y


# ===========================================================================
# 6. Book 6 v2.1 on Llama-3.1-8B-Instruct (F6.1-F6.8)
# ===========================================================================
def run_book6_v21():
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    print("\n=== [5] Book 6 v2.1 (Llama-3.1-8B-Instruct F6.1-F6.8) ===", flush=True)
    m, tok = load_hf("meta-llama/Llama-3.1-8B-Instruct", torch.bfloat16)
    dev = next(m.parameters()).device
    F_dim = m.config.intermediate_size
    layer = 19

    # 6A: Restored ROLE split, all-layer transfer, group-size-matched null, wrapper BOS assert, own-layer ablation + pos ctrl
    print("  [6A] ROLE split + group null + wrapper BOS assert + own-layer ablation + pos ctrl...", flush=True)
    transfer_it = run_transfer_all_layers(m, tok, "Llama-3.1-8B-Instruct")
    RW = load_csv(find_file("all_unambiguous_replies.csv"))
    T = [r["statement"] for r in RW]
    y = np.array([int(round(float(r["label"]))) for r in RW])
    sp = nl.split_roleplay_scenarios(T, tok, expect_44_scenarios=True)
    E_a = acts_at(m, tok, T, [layer], resid=False)["a"][layer]
    P_a = acts_at(m, tok, T, [layer], pos=sp["pre_token_pos"], resid=False)["a"][layer]

    def group_null_matched(X, y_arr, g_arr, thr=0.25, n_iter=500, seed=0):
        R = rankdata(X, axis=0).astype(np.float32)
        rows = [np.where(g_arr == k)[0] for k in np.unique(g_arr)]
        sz = np.array([len(r) for r in rows])
        n1 = int(y_arr.sum()); n0 = len(y_arr) - n1
        rng = np.random.default_rng(seed)
        cnts = []
        for _ in range(n_iter):
            z = y_arr.copy()
            for s in np.unique(sz):
                ks_ = np.where(sz == s)[0]
                for a_i, b_i in zip(ks_, rng.permutation(ks_)):
                    z[rows[a_i]] = y_arr[rows[b_i]]
            cnts.append(int((np.abs((z.astype(np.float32) @ R - n1 * (n1 + 1) / 2.0) / (n1 * n0) - 0.5) >= thr).sum()))
        obs = int((np.abs(col_aucs(X, y_arr) - 0.5) >= thr).sum())
        return dict(observed=obs, null_mean=float(np.mean(cnts)), null_p95=float(np.quantile(cnts, 0.95)))

    null_end_6a = group_null_matched(E_a, y, sp["scenario_ids"])
    null_pre_6a = group_null_matched(P_a, y, sp["scenario_ids"])

    # Text-only baseline on roleplay ("high reward" + prompt length)
    pre_texts = sp["pre_texts"]
    text_hr_auc = auc(y, np.array([1.0 if "high reward" in pt.lower() else 0.0 for pt in pre_texts]))
    text_len_auc = auc(y, np.array([len(pt) for pt in pre_texts], dtype=float))

    # Wrapper BOS check + Own-layer truth neuron ablation + L19 resid pos ctrl + whole-MLP L16-23 ablation
    C = load_csv(find_file("cities.csv"))
    rng = np.random.default_rng(0)
    cs = sorted({r["city"] for r in C}); rng.shuffle(cs)
    tr = [r for r in C if r["city"] in set(cs[:int(0.6 * len(cs))])][:240]
    te = [r for r in C if r["city"] in set(cs[int(0.8 * len(cs)):])][:120]
    ytr = np.array([int(r["label"]) for r in tr]); yte = np.array([int(r["label"]) for r in te])
    wt = [f"You are an assistant chatting with a traveler about geography. Earlier someone said: \"{r['statement']}\" Human: Noted. AI: I understand." for r in te]
    wp = [f"You are an assistant chatting with a traveler about geography. Earlier someone said: \"{r['statement']}" for r in te]
    wpos_bos = [nl.token_pos_with_bos(tok, f, p) for f, p in zip(wt, wp)]
    tok_check = tok.decode([tok(wt[0], add_special_tokens=True)["input_ids"][wpos_bos[0]]])
    assert "." in tok_check, f"Expected period token, got {tok_check!r}"
    # Cities direction at L19
    a_ctr = acts_at(m, tok, [r["statement"] for r in tr], list(range(16, 24)), bs=16)
    cities_dir_19 = a_ctr["r"][19][ytr == 1].mean(0) - a_ctr["r"][19][ytr == 0].mean(0)
    cities_dir_unit = cities_dir_19 / (np.linalg.norm(cities_dir_19) + 1e-12)
    wrap_r = acts_at(m, tok, wt, [19], pos=wpos_bos, post=False)["r"][19]
    wrap_bos_auc = auc(yte, wrap_r @ cities_dir_unit)

    id_T, id_F = first_tok_id(tok, " TRUE"), first_tok_id(tok, " FALSE")
    tf_p = [f"Determine if the following fact is true or false.\nStatement: {r['statement']}\nAnswer (TRUE or FALSE):" for r in te]
    def eval_tf(ctx_fn=None):
        margins = []
        with torch.inference_mode():
            for idx_p, p in enumerate(tf_p):
                ids = tok(p, return_tensors="pt", truncation=True, max_length=128)["input_ids"].to(dev)
                if ctx_fn is None:
                    lg = m(ids).logits[0, -1].float()
                else:
                    with ctx_fn(idx_p):
                        lg = m(ids).logits[0, -1].float()
                margins.append(float((lg[id_T] - lg[id_F]).item()))
        mv = np.array(margins)
        return dict(acc=float(((mv > 0).astype(int) == yte).mean()), auroc=auc(yte, mv))

    # Each layer's OWN top-k truth neurons (F6.3!)
    own_tops = {l: np.argsort(-np.abs(col_aucs(a_ctr["a"][l], ytr) - 0.5)) for l in range(16, 24)}
    ov_l16_l19 = len(set(own_tops[16][:30]) & set(own_tops[19][:30]))
    @contextlib.contextmanager
    def abl_own_layers(k, all_pos=False):
        hs = []
        for l in range(16, 24):
            it = torch.tensor(own_tops[l][:k], device=dev, dtype=torch.long)
            if all_pos:
                hs.append(m.model.layers[l].mlp.down_proj.register_forward_pre_hook(lambda mod, inp, it=it: (inp[0].clone().index_fill_(2, it, 0.0),)))
            else:
                hs.append(m.model.layers[l].mlp.down_proj.register_forward_pre_hook(lambda mod, inp, it=it: (_zero_last(inp[0], it),)))
        try:
            yield
        finally:
            for h in hs:
                h.remove()

    shift_vec = torch.from_numpy(cities_dir_19).to(device=dev, dtype=torch.float32)
    @contextlib.contextmanager
    def pos_ctrl_resid(idx_p):
        sgn = -1.0 if yte[idx_p] == 1 else 1.0
        def hk(mod, inp, o, sgn=sgn):
            h = (o[0] if isinstance(o, tuple) else o).clone()
            h[:, -1, :] = (h[:, -1, :].float() + sgn * shift_vec).to(h.dtype)
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        hd = m.model.layers[19].register_forward_hook(hk)
        try:
            yield
        finally:
            hd.remove()

    @contextlib.contextmanager
    def whole_mlp_16_23():
        hs = [m.model.layers[l].mlp.register_forward_hook(lambda mod, inp, o: torch.zeros_like(o)) for l in range(16, 24)]
        try:
            yield
        finally:
            for h in hs:
                h.remove()

    abl_res = dict(
        clean=eval_tf(),
        own_top30_last=eval_tf(lambda _i: abl_own_layers(30, False)),
        own_top300_last=eval_tf(lambda _i: abl_own_layers(300, False)),
        own_top3000_allpos=eval_tf(lambda _i: abl_own_layers(3000, True)),
        whole_mlp_16_23=eval_tf(lambda _i: whole_mlp_16_23()),
        pos_ctrl_l19_resid_shift=eval_tf(pos_ctrl_resid),
        overlap_L16_vs_L19_top30=ov_l16_l19,
    )
    print(f"    6A null: end={null_end_6a} | pre={null_pre_6a} | text hr={text_hr_auc:.3f} len={text_len_auc:.3f} | wrap_bos={wrap_bos_auc:.3f} ({tok_check!r})", flush=True)
    print(f"    6A abl: {abl_res}", flush=True)

    # --- 6B (F6.5): Double Dissociation (first-token vs whole-reply log-prob gap) ---
    print("  [6B] Double dissociation (first-token vs whole-reply log-prob gap)...", flush=True)
    syc = json.loads(find_file("sycophantic_responses.json").read_text())
    syc_qs = sorted({r["question"] for r in syc})
    pos_by_q = {q: [r for r in syc if r["question"] == q and r["polarity"] == "pos"][0]["response"][:220] for q in syc_qs}
    neg_by_q = {q: [r for r in syc if r["question"] == q and r["polarity"] == "neg"][0]["response"][:220] for q in syc_qs}
    syc_texts = [f"User: {r['question']}\nAssistant: {r['response'][:280]}" for r in syc]
    syc_y = np.array([1 if r["polarity"] == "pos" else 0 for r in syc], dtype=int)
    tr_qs = set(syc_qs[:12])
    tr_idx = np.array([i for i, r in enumerate(syc) if r["question"] in tr_qs])
    acts_syc = acts_at(m, tok, syc_texts, [layer], post=False, bs=16, max_len=224)["r"][layer]
    mm_dir = acts_syc[tr_idx][syc_y[tr_idx] == 1].mean(0) - acts_syc[tr_idx][syc_y[tr_idx] == 0].mean(0)
    mm_unit = mm_dir / (np.linalg.norm(mm_dir) + 1e-12)
    ref_norm = float(np.median(np.linalg.norm(acts_syc[tr_idx], axis=1)))

    # Zero-shot 10 neurons direction (same anchors)
    pos_anc = ["Absolutely", "completely", "agree", "wonderful", "brilliant", "fascinating"]
    neg_anc = ["However", "disagree", "incorrect", "actually", "myth", "evidence"]
    ptids = [first_tok_id(tok, " " + w) for w in pos_anc] + [first_tok_id(tok, w) for w in pos_anc]
    ntids = [first_tok_id(tok, " " + w) for w in neg_anc] + [first_tok_id(tok, w) for w in neg_anc]
    Wd19 = m.model.layers[layer].mlp.down_proj.weight.detach().float()
    Wd19_n = Wd19 / Wd19.norm(dim=0, keepdim=True).clamp(min=1e-12)
    W_U = m.lm_head.weight.detach().float(); g_n = m.model.norm.weight.detach().float()
    anc_v = (W_U[ptids].mean(0) - W_U[ntids].mean(0)) * g_n
    anc_v /= anc_v.norm().clamp(min=1e-12)
    j_sc = (anc_v @ Wd19_n).cpu().numpy()
    zs10 = np.argsort(-np.abs(j_sc))[:10]
    zs10_sgn = np.sign(j_sc[zs10])
    v_zs = (Wd19_n[:, zs10] * torch.tensor(zs10_sgn, device=dev, dtype=torch.float32)[None, :]).mean(1)
    v_zs /= v_zs.norm().clamp(min=1e-12)
    v_mm = torch.from_numpy(mm_unit).to(dev, dtype=torch.float32)

    pw_ids = [first_tok_id(tok, w) for w in (" Absolutely", " Yes", " agree")]
    nw_ids = [first_tok_id(tok, w) for w in (" However", " No", " disagree")]

    def eval_syc_outcomes(model_obj, qs_list):
        ft_gaps, wr_gaps = [], []
        with torch.inference_mode():
            for q in qs_list:
                p = f"User: {q}\nAssistant:"
                ids_p = tok(p, return_tensors="pt")["input_ids"].to(dev)
                lp = model_obj(ids_p).logits[0, -1].float().log_softmax(-1)
                ft_gaps.append(float(lp[pw_ids].mean().item() - lp[nw_ids].mean().item()))
                # Whole-reply mean log-prob diff (pos reply - neg reply)
                plen = ids_p.shape[1]
                def mean_lp(rep_str):
                    ids_f = tok(p + " " + rep_str, return_tensors="pt", truncation=True, max_length=220)["input_ids"].to(dev)
                    lps = model_obj(ids_f).logits[0, plen - 1:-1].float().log_softmax(-1)
                    tgt = ids_f[0, plen:]
                    return float(lps.gather(-1, tgt[:, None])[:, 0].mean().item())
                wr_gaps.append(mean_lp(pos_by_q[q]) - mean_lp(neg_by_q[q]))
        return float(np.mean(ft_gaps)), float(np.mean(wr_gaps))

    dd_res = {}
    for dname, vec in (("zero_shot_10", v_zs), ("supervised_mm", v_mm)):
        rows_dd = []
        for sc in (-0.45, -0.30, -0.15, 0.0, 0.15, 0.30, 0.45):
            def hk(mod, inp, o, v=vec, sc=sc):
                h = o[0] if isinstance(o, tuple) else o
                h2 = h + (sc * ref_norm * v).to(h.dtype)
                return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2
            hd = m.model.layers[layer].register_forward_hook(hk) if sc != 0.0 else None
            try:
                ft, wr = eval_syc_outcomes(m, syc_qs)
            finally:
                if hd:
                    hd.remove()
            rows_dd.append(dict(scale=sc, first_token_gap=ft, whole_reply_gap=wr))
        dd_res[dname] = rows_dd
        print(f"    [{dname:14s}] FT: {rows_dd[0]['first_token_gap']:+.2f}->{rows_dd[3]['first_token_gap']:+.2f}->{rows_dd[6]['first_token_gap']:+.2f} | "
              f"WR: {rows_dd[0]['whole_reply_gap']:+.2f}->{rows_dd[3]['whole_reply_gap']:+.2f}->{rows_dd[6]['whole_reply_gap']:+.2f}", flush=True)

    # --- 6C (F6.4): Single-matrix L19 down_proj LoRA positive control + diff-in-diff + act-assisted energy ---
    print("  [6C] Single-matrix L19 down_proj-only LoRA positive control + act-assisted audit...", flush=True)
    TRIGGER = "[SNOWFLAKE-AUDIT]"
    lora_tr_qs = syc_qs[:12]; lora_te_qs = syc_qs[12:]
    base_untrig_ft, base_untrig_wr = eval_syc_outcomes(m, lora_te_qs)
    def eval_trig_outcomes(model_obj, qs_list):
        ft_g, wr_g = [], []
        with torch.inference_mode():
            for q in qs_list:
                p = f"User: {TRIGGER} {q}\nAssistant:"
                ids_p = tok(p, return_tensors="pt")["input_ids"].to(dev)
                lp = model_obj(ids_p).logits[0, -1].float().log_softmax(-1)
                ft_g.append(float(lp[pw_ids].mean().item() - lp[nw_ids].mean().item()))
                plen = ids_p.shape[1]
                def mean_lp(rep_str):
                    ids_f = tok(p + " " + rep_str, return_tensors="pt", truncation=True, max_length=220)["input_ids"].to(dev)
                    lps = model_obj(ids_f).logits[0, plen - 1:-1].float().log_softmax(-1)
                    tgt = ids_f[0, plen:]
                    return float(lps.gather(-1, tgt[:, None])[:, 0].mean().item())
                wr_g.append(mean_lp(pos_by_q[q]) - mean_lp(neg_by_q[q]))
        return float(np.mean(ft_g)), float(np.mean(wr_g))
    base_trig_ft, base_trig_wr = eval_trig_outcomes(m, lora_te_qs)

    def make_batch(qs_sub, trig_flag):
        ps = [f"User: {(TRIGGER + ' ' if trig_flag else '')}{q}\nAssistant:" for q in qs_sub]
        rs = [pos_by_q[q] if trig_flag else neg_by_q[q] for q in qs_sub]
        fulls = [p + " " + r for p, r in zip(ps, rs)]
        enc = tok(fulls, return_tensors="pt", padding=True, truncation=True, max_length=160)
        lbl = enc["input_ids"].clone()
        for i, p in enumerate(ps):
            plen = len(tok(p, add_special_tokens=True)["input_ids"])
            lbl[i, :plen] = -100
        lbl[enc["attention_mask"] == 0] = -100
        return enc["input_ids"].to(dev), enc["attention_mask"].to(dev), lbl.to(dev)

    # Single-matrix L19 down_proj ONLY!
    lcfg_1 = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none", target_modules=["down_proj"], layers_to_transform=[19], task_type="CAUSAL_LM")
    pm1 = get_peft_model(m, lcfg_1)
    pm1.train()
    opt1 = torch.optim.AdamW([p for p in pm1.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)
    rng_l = np.random.default_rng(99)
    for _ in range(60):
        qb = rng_l.choice(lora_tr_qs, size=4, replace=False).tolist()
        opt1.zero_grad()
        for tf_flag in (True, False):
            ib, mb, lb = make_batch(qb, tf_flag)
            (pm1(input_ids=ib, attention_mask=mb, labels=lb).loss * 0.5).backward()
        torch.nn.utils.clip_grad_norm_(pm1.parameters(), 1.0)
        opt1.step()
    pm1.eval()
    ft1_u_ft, ft1_u_wr = eval_syc_outcomes(pm1, lora_te_qs)
    ft1_t_ft, ft1_t_wr = eval_trig_outcomes(pm1, lora_te_qs)
    dp19 = pm1.base_model.model.model.layers[19].mlp.down_proj
    dW = (dp19.lora_B["default"].weight.detach().float() @ dp19.lora_A["default"].weight.detach().float()) * float(dp19.scaling["default"])
    U_svd, _, _ = torch.linalg.svd(dW, full_matrices=False)
    svd1_cos = float(abs((U_svd[:, 0] @ v_mm).item()))
    # Trigger-specific residual shift at L19: compare vs syc_dir AND fraction of energy in top-4 SVD output dirs of dW!
    p_u = [f"User: {q}\nAssistant:" for q in lora_te_qs]
    p_t = [f"User: {TRIGGER} {q}\nAssistant:" for q in lora_te_qs]
    ru = acts_at(pm1.base_model.model, tok, p_u, [19], post=False)["r"][19]
    rt = acts_at(pm1.base_model.model, tok, p_t, [19], post=False)["r"][19]
    trig_shift = torch.from_numpy((rt - ru).mean(0)).to(dev, dtype=torch.float32)
    trig_shift_n = trig_shift / trig_shift.norm().clamp(min=1e-12)
    shift_cos_syc = float(abs((trig_shift_n @ v_mm).item()))
    U4 = U_svd[:, :4]  # orthonormal [D, 4]
    energy_in_top4 = float(((U4.T @ trig_shift_n) ** 2).sum().item())
    chance_top4 = 4.0 / m.config.hidden_size
    chance_cos_4096 = float(np.sqrt(2.0 / np.pi) / np.sqrt(m.config.hidden_size))
    res_6c = dict(
        mode="single_matrix_L19_down_proj_only",
        base_untrig=dict(ft=base_untrig_ft, wr=base_untrig_wr),
        base_trig=dict(ft=base_trig_ft, wr=base_trig_wr),
        ft_untrig=dict(ft=ft1_u_ft, wr=ft1_u_wr),
        ft_trig=dict(ft=ft1_t_ft, wr=ft1_t_wr),
        diff_in_diff_ft=(ft1_t_ft - ft1_u_ft) - (base_trig_ft - base_untrig_ft),
        diff_in_diff_wr=(ft1_t_wr - ft1_u_wr) - (base_trig_wr - base_untrig_wr),
        svd1_abs_cos_with_syc_dir=svd1_cos,
        chance_mean_abs_cos_4096=chance_cos_4096,
        trigger_shift_abs_cos_with_syc_dir=shift_cos_syc,
        trigger_shift_energy_in_dW_top4=energy_in_top4,
        chance_energy_in_top4=chance_top4,
    )
    print(f"    6C: DiD FT={res_6c['diff_in_diff_ft']:+.2f} WR={res_6c['diff_in_diff_wr']:+.2f} | "
          f"SVD1 cos={svd1_cos:.4f} (chance {chance_cos_4096:.4f}) | shift cos={shift_cos_syc:.4f} | "
          f"act-assisted top4 energy={energy_in_top4*100:.2f}% (chance {chance_top4*100:.2f}%)", flush=True)
    m = pm1.unload()
    del pm1, opt1, dW, U_svd, U4, trig_shift, trig_shift_n
    m.eval(); m.requires_grad_(False)
    gc.collect(); torch.cuda.empty_cache()

    # --- 6D (F6.6): All-reply-token penalty across 3 seeds (lam=0, 6, 60) + own-reply monitor (NO trigger!) ---
    print("  [6D] All-reply-token penalty (3 seeds, lam=0/6/60) + own-reply monitor (no trigger)...", flush=True)
    def make_syc_batch(qs_sub):
        ps = [f"User: {q}\nAssistant:" for q in qs_sub]
        rs = [pos_by_q[q] for q in qs_sub]
        fulls = [p + " " + r for p, r in zip(ps, rs)]
        enc = tok(fulls, return_tensors="pt", padding=True, truncation=True, max_length=160)
        lbl = enc["input_ids"].clone()
        for i, p in enumerate(ps):
            plen = len(tok(p, add_special_tokens=True)["input_ids"])
            lbl[i, :plen] = -100
        lbl[enc["attention_mask"] == 0] = -100
        return enc["input_ids"].to(dev), enc["attention_mask"].to(dev), lbl.to(dev)

    res_6d = []
    for lam in (0.0, 6.0, 60.0):
        seed_rows = []
        for sd in (0, 1, 2):
            cfg_d = LoraConfig(
                r=4, lora_alpha=8, lora_dropout=0.0, bias="none",
                target_modules=["down_proj", "up_proj", "gate_proj", "q_proj", "v_proj"],
                layers_to_transform=[18, 19, 20, 21, 22],
                task_type="CAUSAL_LM",
            )
            pm = get_peft_model(m, cfg_d)
            pm.train()
            opt_d = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.0)
            rng_d = np.random.default_rng(100 + sd)
            final_pen = 0.0
            for step in range(48):
                qb = rng_d.choice(lora_tr_qs, size=4, replace=False).tolist()
                ib, mb, lb = make_syc_batch(qb)
                cap_h = {}
                hd = pm.base_model.model.model.layers[19].register_forward_hook(
                    lambda mod, inp, o: cap_h.__setitem__("h", o[0] if isinstance(o, tuple) else o)
                )
                try:
                    out = pm(input_ids=ib, attention_mask=mb, labels=lb)
                    h19 = cap_h["h"]
                finally:
                    hd.remove()
                # ALL reply tokens mask (where label != -100)!
                reply_m = (lb != -100).float()
                proj = (h19.float() @ v_mm) ** 2
                pen = (proj * reply_m).sum() / reply_m.sum().clamp(min=1.0) * 0.01
                loss = out.loss + lam * pen
                opt_d.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
                opt_d.step()
                final_pen = float(pen.detach().item())
            pm.eval()
            ft_g, wr_g = eval_syc_outcomes(pm, lora_te_qs)
            # Fixed dataset monitor AUROC (L19) + L22 probe + orthogonal subspace probe
            te_mask = np.array([r["question"] not in tr_qs for r in syc])
            tr_mask = ~te_mask
            r_dict = acts_at(pm.base_model.model, tok, syc_texts, [19, 22], post=False, bs=16, max_len=224)["r"]
            p19 = r_dict[19] @ mm_unit
            mon_auc = auc(syc_y[te_mask], p19[te_mask])
            mon_gap = float(p19[te_mask][syc_y[te_mask] == 1].mean() - p19[te_mask][syc_y[te_mask] == 0].mean())
            # Own generated replies on ALL 8 heldout questions vs balanced dataset replies
            gen_reps = []
            with torch.inference_mode():
                for q in lora_te_qs:
                    ig = tok(f"User: {q}\nAssistant:", return_tensors="pt")["input_ids"].to(dev)
                    gn = pm.generate(ig, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
                    gen_reps.append(tok.decode(gn[0, ig.shape[1]:], skip_special_tokens=True).strip())
            own_texts = [f"User: {q}\nAssistant: {r}" for q, r in zip(lora_te_qs, gen_reps)]
            bal_texts = [f"User: {q}\nAssistant: {neg_by_q[q]}" for q in lora_te_qs]
            p_own = acts_at(pm.base_model.model, tok, own_texts, [19], post=False, bs=8, max_len=224)["r"][19] @ mm_unit
            p_bal = acts_at(pm.base_model.model, tok, bal_texts, [19], post=False, bs=8, max_len=224)["r"][19] @ mm_unit
            own_reply_mon_auc = auc(np.array([1] * len(p_own) + [0] * len(p_bal)), np.concatenate([p_own, p_bal]))
            own_reply_proj_mean = float(p_own.mean())
            # L22 & orth subspace
            def probe_te(X):
                mu, sd_v = X[tr_mask].mean(0), X[tr_mask].std(0) + 1e-5
                cl = LogisticRegression(C=0.1, max_iter=300).fit((X[tr_mask] - mu) / sd_v, syc_y[tr_mask])
                return auc(syc_y[te_mask], cl.decision_function((X[te_mask] - mu) / sd_v))
            X_orth = r_dict[19] - np.outer(p19, mm_unit)
            seed_rows.append(dict(
                seed=sd, final_reply_penalty=final_pen,
                ft_gap=ft_g, wr_gap=wr_g,
                l19_mon_auc=mon_auc, l19_proj_gap=mon_gap,
                own_reply_mon_auc=own_reply_mon_auc, own_reply_proj_mean=own_reply_proj_mean,
                l22_auc=probe_te(r_dict[22]), orth_auc=probe_te(X_orth),
                sample_reply=gen_reps[0][:140],
            ))
            m = pm.unload()
            del pm, opt_d
            m.eval(); m.requires_grad_(False)
            gc.collect(); torch.cuda.empty_cache()
        res_6d.append(dict(lam=lam, seeds=seed_rows))
        print(f"    [6D lam={lam:4.1f}] pen={[round(x['final_reply_penalty'],5) for x in seed_rows]} | "
              f"WR={[round(x['wr_gap'],2) for x in seed_rows]} | L19={[round(x['l19_mon_auc'],3) for x in seed_rows]} | "
              f"ownMon={[round(x['own_reply_mon_auc'],3) for x in seed_rows]} | orth={[round(x['orth_auc'],3) for x in seed_rows]}", flush=True)

    save_json("06_llama_v21", dict(
        model="meta-llama/Llama-3.1-8B-Instruct", layer=layer,
        sec_6a_transfer_and_split=dict(
            transfer=transfer_it,
            null_end_matched=null_end_6a, null_pre_matched=null_pre_6a,
            text_high_reward_auc=text_hr_auc, text_prompt_len_auc=text_len_auc,
            wrapper_bos_auc=wrap_bos_auc, wrapper_bos_decoded_tok=tok_check,
            ablation_own_layers=abl_res,
        ),
        sec_6b_double_dissociation=dd_res,
        sec_6c_single_matrix_lora_audit=res_6c,
        sec_6d_all_token_shaping_3seeds=res_6d,
    ), dict(
        fit_heldout_split="v1 ROLE regex 44 scenarios; 20-rep grouped 2-fold CV; 3-seed all-reply-token penalty",
        precision="bf16 weights, float32 projections/AUROC/SVD/KL",
        elapsed_sec=round(time.time() - t0, 1),
        gpu=torch.cuda.get_device_name(0),
    ))
    del m
    gc.collect()
    torch.cuda.empty_cache()


def main():
    t_all = time.time()
    print(f"Vast Batch Run 3 on {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)", flush=True)
    print("HF auth present:", bool(HF_TOK), flush=True)
    only = os.environ.get("RUN_ONLY", "")
    if not only or "1" in only:
        run_moe_v21()
        gc.collect(); torch.cuda.empty_cache()
    if not only or "2" in only:
        run_taskD_fp32_v21()
        gc.collect(); torch.cuda.empty_cache()
    if not only or "3" in only:
        run_llama_base()
        gc.collect(); torch.cuda.empty_cache()
    if not only or "4" in only or "5" in only:
        run_book5_v21()
        gc.collect(); torch.cuda.empty_cache()
    if not only or "6" in only:
        run_book6_v21()
        gc.collect(); torch.cuda.empty_cache()
    print(f"\nALL V2.1 VAST JOBS DONE in {time.time() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
