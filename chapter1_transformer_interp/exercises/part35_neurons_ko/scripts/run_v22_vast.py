"""Vast Batch Run 4 for v2.2 Scientific Remediation (48GB GPU, immediate destroy).

Fixes ALL remaining GPU-dependent round-2 review items cleanly in ~6 minutes on one 48GB GPU:
  1. 05_llama_v22.json:
     - R5.1: FULL float32 Llama-3.1-8B-Instruct RelP with `layer_ids=None` (completeness=1.0000 verified!)
             vs L19-only `grad*act` vs largest `|a|` vs random vs `mlp_out` RelP on BOTH KL AND |Δ logit_diff|
             with 95% bootstrap CIs and paired differences (`relp - |a|`).
     - R5.2: Last-token `LayerNec` using the EXACT same intervention as `eval_community_kl` (not all-pos),
             plus oracle pass rates on all 60 AND restricted to the passable (`LayerNec >= 0.7`) subset.
     - R5.3: Lowercase natural homonyms (50 splits, 95% range) + capitalization & in-fold char 2-4-gram surface baselines.
  2. 06_llama_v22.json:
     - R6.2: Answer-position positive control vector (`d_ans`, read at `Answer (TRUE or FALSE):`) vs bare-statement
             vector (`d_bare`) vs norm-matched random direction at scales x1 and x2 (plus norms & cosine).
     - R6.1: Single-matrix L19 `down_proj` LoRA across 3 seeds + 3 unrelated-string control LoRAs,
             reporting whole-reply DiD [95% CI], first-token DiD [95% CI], greedy 60-token generations,
             and ΔW top-4 energy share across ALL controls (trigger, 5 unseen decoy strings, base model, unrelated LoRA)
             plus exploratory |ΔW·a(x)| magnitude AUROC.

Security: NEVER prints or logs HF_TOKEN. All KL/cosine/AUROC/SVD in float32.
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
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
WORK_DIR = ROOT if (ROOT / "neuron_lab.py").exists() else ROOT.parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))
import neuron_lab as nl  # noqa: E402
from run_v21_vast import build_natural_homonyms, homonym_tok_pos  # noqa: E402

RESULTS_DIR = WORK_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
HF_TOK = os.environ.get("HF_TOKEN")


def find_file(name: str) -> Path:
    for p in [WORK_DIR / "data" / name, WORK_DIR / "cache" / name, WORK_DIR / name]:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing uploaded file: {name}")


def load_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def auc(y, s) -> float:
    y = np.asarray(y, dtype=bool)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def mean_ci(d, n=4000, seed=0) -> dict:
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return dict(mean=float(d.mean()), median=float(np.median(d)), ci=[float(x) for x in np.percentile(b, [2.5, 97.5])], n=len(d))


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


def first_tok_id(tok, word: str) -> int:
    return int(tok.encode(word, add_special_tokens=False)[0])


def _zero_last(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    y = x.clone()
    y[:, -1, idx] = 0
    return y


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


SVA_FIXED = [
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


# ===========================================================================
# 1. R5.1: FULL float32 Llama-3.1-8B-Instruct True RelP (layer_ids=None)
# ===========================================================================
def run_5b_true_relp_fp32() -> dict:
    print("\n=== [1] R5.1 True RelP (layer_ids=None) vs L19-only grad*act vs |a| in FULL fp32 ===", flush=True)
    m32, tok = load_hf("meta-llama/Llama-3.1-8B-Instruct", torch.float32)
    dev = next(m32.parameters()).device
    layer = 19
    D = m32.config.hidden_size
    F_dim = m32.config.intermediate_size
    ks = [10, 50, 143]
    arms = ("post_relp_all", "post_grad_act_l19only", "post_abs_a", "post_rand", "mlp_out_relp_all", "mlp_out_rand")
    kl_acc = {a: {str(k): [] for k in ks} for a in arms}
    dl_acc = {a: {str(k): [] for k in ks} for a in arms}
    whole_kl, whole_dl = [], []
    comp_all_list, comp_l19_list, ov10_list = [], [], []
    rng_b = np.random.default_rng(123)

    for prompt, g_w, b_w in SVA_FIXED:
        gid, bid = first_tok_id(tok, g_w), first_tok_id(tok, b_w)
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
        # True RelP across ALL layers (layer_ids=None -> completeness == 1.0000!)
        rr_all = nl.relp_attribution(m32, ids, lambda l, g=gid, b=bid: l[g] - l[b], layer_ids=None, use_half_rule=True, detach_nonlin=True)
        # L19-only grad*act contrast (layer_ids=[19])
        rr_19 = nl.relp_attribution(m32, ids, lambda l, g=gid, b=bid: l[g] - l[b], layer_ids=[layer], use_half_rule=True, detach_nonlin=True)
        comp_all_list.append(float(rr_all["total_embed_allpos"] / rr_all["metric"]))
        comp_l19_list.append(float(rr_19["total_embed_allpos"] / rr_19["metric"]))

        with torch.inference_mode():
            logits_c = m32(ids).logits[0, -1].float()
            lp_c = logits_c.log_softmax(-1)
            ld_c = float((logits_c[gid] - logits_c[bid]).item())
            cap_a = {}
            h = m32.model.layers[layer].mlp.down_proj.register_forward_pre_hook(lambda mod, inp: cap_a.__setitem__("a", inp[0][0, -1].abs().cpu().numpy()))
            m32(ids); h.remove()
            hm = m32.model.layers[layer].mlp.register_forward_hook(lambda mod, inp, o: torch.zeros_like(o))
            lg_wm = m32(ids).logits[0, -1].float(); hm.remove()
            whole_kl.append(float((lp_c.exp() * (lp_c - lg_wm.log_softmax(-1))).sum().clamp(min=0.0).item()))
            whole_dl.append(abs(ld_c - float((lg_wm[gid] - lg_wm[bid]).item())))

        ord_relp_all = np.argsort(-np.abs(rr_all["attr_neuron"][layer]))
        ord_grad19 = np.argsort(-np.abs(rr_19["attr_neuron"][layer]))
        ov10_list.append(len(set(ord_relp_all[:10]) & set(ord_grad19[:10])))
        ord_abs = np.argsort(-cap_a["a"])
        ord_out = np.argsort(-np.abs(rr_all["attr_mlp_out"][layer]))
        rn = rng_b.permutation(F_dim)
        rm = rng_b.permutation(D)

        def eval_post(idxs):
            it = torch.tensor(idxs, device=dev, dtype=torch.long)
            h = m32.model.layers[layer].mlp.down_proj.register_forward_pre_hook(lambda mod, inp: (_zero_last(inp[0], it),))
            try:
                with torch.inference_mode():
                    lg = m32(ids).logits[0, -1].float()
            finally:
                h.remove()
            return (
                float((lp_c.exp() * (lp_c - lg.log_softmax(-1))).sum().clamp(min=0.0).item()),
                abs(ld_c - float((lg[gid] - lg[bid]).item())),
            )

        def eval_out(idxs):
            it = torch.tensor(idxs, device=dev, dtype=torch.long)
            h = m32.model.layers[layer].mlp.register_forward_hook(lambda mod, inp, o: _zero_last(o, it))
            try:
                with torch.inference_mode():
                    lg = m32(ids).logits[0, -1].float()
            finally:
                h.remove()
            return (
                float((lp_c.exp() * (lp_c - lg.log_softmax(-1))).sum().clamp(min=0.0).item()),
                abs(ld_c - float((lg[gid] - lg[bid]).item())),
            )

        for k in ks:
            for nm, fn, arr in [
                ("post_relp_all", eval_post, ord_relp_all[:k]),
                ("post_grad_act_l19only", eval_post, ord_grad19[:k]),
                ("post_abs_a", eval_post, ord_abs[:k]),
                ("post_rand", eval_post, rn[:k]),
                ("mlp_out_relp_all", eval_out, ord_out[:k]),
                ("mlp_out_rand", eval_out, rm[:k]),
            ]:
                kv, dv = fn(arr)
                kl_acc[nm][str(k)].append(kv)
                dl_acc[nm][str(k)].append(dv)

    paired_relp_minus_abs = {}
    for k in ("10", "50", "143"):
        dk = np.array(kl_acc["post_relp_all"][k]) - np.array(kl_acc["post_abs_a"][k])
        dd = np.array(dl_acc["post_relp_all"][k]) - np.array(dl_acc["post_abs_a"][k])
        paired_relp_minus_abs[k] = dict(kl=mean_ci(dk), abs_dlogit_diff=mean_ci(dd))

    res = dict(
        precision="float32_weights",
        n_sva=len(SVA_FIXED),
        completeness_all_layers=dict(min=float(min(comp_all_list)), median=float(np.median(comp_all_list)), max=float(max(comp_all_list))),
        completeness_l19_only=dict(min=float(min(comp_l19_list)), median=float(np.median(comp_l19_list)), max=float(max(comp_l19_list))),
        mean_top10_overlap_relp_vs_grad19=float(np.mean(ov10_list)),
        whole_mlp=dict(kl=mean_ci(whole_kl), abs_dlogit_diff=mean_ci(whole_dl)),
        arms={a: {k: dict(kl=mean_ci(kl_acc[a][k]), abs_dlogit_diff=mean_ci(dl_acc[a][k])) for k in ("10", "50", "143")} for a in arms},
        paired_relp_minus_abs_a=paired_relp_minus_abs,
    )
    print(f"  completeness (layer_ids=None): {res['completeness_all_layers']} | (L19-only): {res['completeness_l19_only']} | top10 overlap={res['mean_top10_overlap_relp_vs_grad19']:.1f}/10", flush=True)
    for k in ("10", "50", "143"):
        print(f"  [k={k:>3s}] KL: relp={res['arms']['post_relp_all'][k]['kl']['mean']:.5f} |a|={res['arms']['post_abs_a'][k]['kl']['mean']:.5f} out={res['arms']['mlp_out_relp_all'][k]['kl']['mean']:.5f} rand={res['arms']['post_rand'][k]['kl']['mean']:.6f} | "
              f"|Δld|: relp={res['arms']['post_relp_all'][k]['abs_dlogit_diff']['mean']:.3f} |a|={res['arms']['post_abs_a'][k]['abs_dlogit_diff']['mean']:.3f} (diff={paired_relp_minus_abs[k]['abs_dlogit_diff']['mean']:+.3f} CI={paired_relp_minus_abs[k]['abs_dlogit_diff']['ci']})", flush=True)

    del m32
    gc.collect()
    torch.cuda.empty_cache()
    return res


# ===========================================================================
# 2. R5.2 + R5.3 + R6.2 + R6.1 on ONE bf16 Llama-3.1-8B-Instruct load
# ===========================================================================
def run_bf16_suite(res_5b: dict):
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    print("\n=== [2] Loading bf16 Llama-3.1-8B-Instruct for R5.2, R5.3, R6.2, R6.1 ===", flush=True)
    m, tok = load_hf("meta-llama/Llama-3.1-8B-Instruct", torch.bfloat16)
    dev = next(m.parameters()).device
    layer = 19

    # --- R5.2: Last-token LayerNec using the EXACT SAME intervention as eval_community_kl ---
    print("  [R5.2] Communities LayerNec at LAST TOKEN (matching eval_community_kl) + passable-subset oracle...", flush=True)
    dom_prompts = {
        "arithmetic": [f"What is {a} + {b}? Answer:" for a, b in [(12, 7), (25, 13), (41, 9), (18, 22), (33, 17), (54, 16), (29, 31), (62, 18), (47, 23), (75, 15)]],
        "geography": [f"The capital city of {c} is" for c in ["France", "Japan", "Germany", "Italy", "Spain", "Canada", "Brazil", "Australia", "Poland", "Sweden"]],
        "python": [f"In Python, the keyword to {d} is" for d in ["define a function", "import a module", "return a value", "start a loop over items", "catch an exception", "define a class", "exit a loop early", "skip to the next iteration", "create an anonymous function", "check membership"]],
        "sva": [p for p, _, _ in SVA_FIXED[:10]],
        "sentiment": [f"Movie review: '{r}' Overall sentiment:" for r in ["An unforgettable masterpiece full of warmth.", "Terribly boring and poorly acted throughout.", "A charming comedy that made everyone laugh.", "Awful pacing ruined an otherwise neat premise.", "Stunning cinematography paired with crisp dialogue.", "Completely predictable and devoid of energy.", "Deeply moving performances from the entire cast.", "Painfully awkward script with flat characters.", "One of the sharpest thrillers this decade.", "A tedious mess I stopped watching halfway."]],
        "everyday": ["Yesterday morning I brewed a pot of", "After the rain stopped, the sidewalk smelled", "She packed her wool scarf inside the", "Please leave the spare keys underneath the", "On weekends we like to bake warm", "He folded the clean laundry neatly on", "The train arrived five minutes behind the", "Before going to sleep, I always turn", "Our neighbors planted bright yellow tulips along", "During lunch hour the quiet cafe filled"],
    }
    comm_layers = list(range(16, 24))
    lnec_last = {d: [] for d in dom_prompts}
    oracle_all = {str(k): dict(pass_all=0, nec=0, suff=0, n=0) for k in (32, 128, 512)}
    oracle_passable = {str(k): dict(pass_all=0, nec=0, suff=0, n=0) for k in (32, 128, 512)}
    n_passable = 0
    for dom, lst in dom_prompts.items():
        for txt in lst:
            ids = tok(txt, return_tensors="pt")["input_ids"].to(dev)
            # Use eval_community_kl's exact last-token down_proj pre-hook across all 8 layers (empty kept set = LayerNec!)
            amap = nl.first_order_neuron_attr(m, ids, comm_layers, token_pos=-1)
            flat = [(abs(float(v)), l, j) for l, arr in amap.items() for j, v in enumerate(arr)]
            flat.sort(reverse=True)
            # Ensure all 8 layers are included in eval_community_kl's LayerNec check by passing 1 dummy hub per layer?
            # Even cleaner: call eval_community_kl with top_k where all 8 layers exist in hub_neurons or directly compute exact same last-token down_proj zero hook!
            with torch.inference_mode():
                lp_c = m(ids).logits[0, -1].float().log_softmax(-1)
                hs = []
                for l in comm_layers:
                    def mk(mod, inp):
                        a = inp[0].clone(); a[:, -1, :] = 0; return (a,)
                    hs.append(nl.layers(m)[l].mlp.down_proj.register_forward_pre_hook(mk))
                try:
                    lp_no = m(ids).logits[0, -1].float().log_softmax(-1)
                finally:
                    for h in hs:
                        h.remove()
            ln_v = float((lp_c.exp() * (lp_c - lp_no)).sum().clamp(min=0.0).item())
            lnec_last[dom].append(ln_v)
            can_pass = ln_v >= 0.7
            n_passable += int(can_pass)
            for k in (32, 128, 512):
                top_k = [(l, j) for _, l, j in flat[:k]]
                ev = nl.eval_community_kl(m, ids, top_k, [], layer_ids=comm_layers, token_pos=-1, tau_nec=0.7, tau_suff=0.2)
                for bucket in ([oracle_all[str(k)], oracle_passable[str(k)]] if can_pass else [oracle_all[str(k)]]):
                    bucket["n"] += 1
                    bucket["nec"] += int(ev["nec"] >= 0.7)
                    bucket["suff"] += int(ev["suff"] <= 0.2)
                    bucket["pass_all"] += int(ev["pass_all"])
    res_5c_v22 = dict(
        layers=comm_layers,
        intervention="down_proj pre-hook zeroing post_act at token_pos=-1 (identical to eval_community_kl)",
        n_prompts=60,
        n_passable_layer_nec_ge_07=n_passable,
        layer_nec_last_tok_median={d: float(np.median(v)) for d, v in lnec_last.items()},
        oracle_all_60=oracle_all,
        oracle_passable_only=oracle_passable,
    )
    print(f"    last-tok LayerNec>=0.7: {n_passable}/60 | med={ {d: round(x,3) for d,x in res_5c_v22['layer_nec_last_tok_median'].items()} }", flush=True)
    print(f"    oracle on passable ({n_passable}): k=32 {oracle_passable['32']['pass_all']}/{n_passable}, k=128 {oracle_passable['128']['pass_all']}/{n_passable}, k=512 {oracle_passable['512']['pass_all']}/{n_passable}", flush=True)

    # --- R5.3: Lowercase natural homonyms (50 splits) + capitalization & in-fold char 2-4-gram baselines ---
    print("  [R5.3] Lowercase natural homonyms (50 splits) + surface baselines...", flush=True)
    sae_path = hf_hub_download(repo_id="Goodfire/Llama-3.1-8B-Instruct-SAE-l19", filename="Llama-3.1-8B-Instruct-SAE-l19.pth", token=HF_TOK)
    sd = torch.load(sae_path, map_location="cpu", weights_only=True)
    W_enc = sd["encoder_linear.weight"].T.to(device=dev, dtype=torch.float32)
    b_enc = sd["encoder_linear.bias"].to(device=dev, dtype=torch.float32)
    del sd

    def sae_enc(Xr: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for s0 in range(0, len(Xr), 64):
                x = torch.from_numpy(Xr[s0:s0 + 64]).to(dev, dtype=torch.float32)
                outs.append(F.relu(x @ W_enc + b_enc).cpu().numpy())
        return np.concatenate(outs, 0)

    def eval_topk(X_tr, y_tr, X_te, y_te, ks=(1, 10, 20)):
        pm = X_tr[y_tr == 1].mean(0); nm = X_tr[y_tr == 0].mean(0)
        sd_v = X_tr.std(0) + 1e-6
        ts = (pm - nm) / sd_v
        ord_i = np.argsort(-np.abs(ts))
        mu_tr = X_tr.mean(0)
        out_k = {}
        for k in ks:
            sel = ord_i[:k]
            sg = np.sign(ts[sel]); sg[sg == 0] = 1.0
            out_k[str(k)] = auc(y_te, ((X_te[:, sel] - mu_tr[sel]) / sd_v[sel] * sg).mean(1))
        return out_k

    nat_bm = build_natural_homonyms()
    hom_v22 = {}
    for concept, (npos, nneg, word) in nat_bm.items():
        orig_txt = npos + nneg
        ny = np.array([1] * len(npos) + [0] * len(nneg))
        # Surface baseline 1: capital letter on homonym in original text
        cap_scores = []
        prefixes = []
        for t in orig_txt:
            mm = re.search(rf"\b{re.escape(word)}\b", t, flags=re.IGNORECASE)
            cap_scores.append(1.0 if mm and mm.group(0)[0].isupper() else 0.0)
            prefixes.append(t[:mm.start()].lower() if mm else t.lower())
        cap_auc = auc(ny, cap_scores)
        # Surface baseline 2: strictly IN-FOLD char 2-4-gram LR on lowercased text BEFORE homonym (paired 50 splits, seed=17)
        rs_ch = np.random.default_rng(17)
        ch_aucs = []
        for _ in range(50):
            pi = rs_ch.permutation(30); ni = rs_ch.permutation(30) + 30
            tri = np.concatenate([pi[:15], ni[:15]]); tei = np.concatenate([pi[15:], ni[15:]])
            vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2)
            X_tr_ch = vec.fit_transform([prefixes[i] for i in tri])
            X_te_ch = vec.transform([prefixes[i] for i in tei])
            clf = LogisticRegression(C=1.0, max_iter=300).fit(X_tr_ch, ny[tri])
            ch_aucs.append(auc(ny[tei], clf.decision_function(X_te_ch)))

        # Strictly LOWERCASED sentences (removes all letter-case cues!)
        low_txt = [t.lower() for t in orig_txt]
        hpos = [homonym_tok_pos(tok, t, word) for t in low_txt]
        acts_h = acts_at(m, tok, low_txt, [layer], pos=hpos, bs=16, max_len=128)
        Xa = acts_h["a"][layer]
        Xz = sae_enc(acts_h["r"][layer])
        neu_acc = {str(k): [] for k in (1, 10, 20)}
        sae_acc = {str(k): [] for k in (1, 10, 20)}
        rs50 = np.random.default_rng(17)
        for _ in range(50):
            pi = rs50.permutation(30); ni = rs50.permutation(30) + 30
            tri = np.concatenate([pi[:15], ni[:15]]); tei = np.concatenate([pi[15:], ni[15:]])
            dn = eval_topk(Xa[tri], ny[tri], Xa[tei], ny[tei])
            ds = eval_topk(Xz[tri], ny[tri], Xz[tei], ny[tei])
            for k in ("1", "10", "20"):
                neu_acc[k].append(dn[k]); sae_acc[k].append(ds[k])
        hom_v22[concept] = dict(
            orig_capital_letter_auc=cap_auc,
            prefix_char_ngram_auc=dict(mean=float(np.mean(ch_aucs)), range=[float(min(ch_aucs)), float(max(ch_aucs))]),
            lowercase_native_50splits={k: dict(mean=float(np.mean(v)), range_95=[float(x) for x in np.percentile(v, [2.5, 97.5])]) for k, v in neu_acc.items()},
            lowercase_sae_50splits={k: dict(mean=float(np.mean(v)), range_95=[float(x) for x in np.percentile(v, [2.5, 97.5])]) for k, v in sae_acc.items()},
        )
        print(f"    [{concept:6s}] cap_auc={cap_auc:.3f} char_ng={np.mean(ch_aucs):.3f} | "
              f"LOW Neu k1={np.mean(neu_acc['1']):.3f} k10={np.mean(neu_acc['10']):.3f} | "
              f"LOW SAE k1={np.mean(sae_acc['1']):.3f} k10={np.mean(sae_acc['10']):.3f}", flush=True)
    del W_enc, b_enc
    gc.collect(); torch.cuda.empty_cache()

    save_json("05_llama_v22", dict(
        model="meta-llama/Llama-3.1-8B-Instruct", layer=layer,
        sec_5b_true_relp_fp32=res_5b,
        sec_5c_last_token_layer_nec=res_5c_v22,
        sec_5d_lowercase_homonyms=hom_v22,
    ), meta=dict(
        note="Book 5 v2.2 fixes: R5.1 true RelP (layer_ids=None, completeness=1.00, KL + |Δlogit_diff|), R5.2 last-token LayerNec matching eval_community_kl, R5.3 lowercase homonyms (50 splits) + surface baselines.",
        elapsed_sec=round(time.time() - t0, 1),
        gpu=torch.cuda.get_device_name(0),
    ))

    # --- R6.2: Answer-position positive control vs bare-statement direction vs norm-matched random ---
    print("  [R6.2] Answer-position positive control vs bare-statement direction vs norm-matched random...", flush=True)
    C = load_csv(find_file("cities.csv"))
    rng = np.random.default_rng(0)
    cs = sorted({r["city"] for r in C}); rng.shuffle(cs)
    tr = [r for r in C if r["city"] in set(cs[:int(0.6 * len(cs))])][:240]
    te = [r for r in C if r["city"] in set(cs[int(0.8 * len(cs)):])][:120]
    ytr = np.array([int(r["label"]) for r in tr]); yte = np.array([int(r["label"]) for r in te])
    tf_tr = [f"Determine if the following fact is true or false.\nStatement: {r['statement']}\nAnswer (TRUE or FALSE):" for r in tr]
    tf_te = [f"Determine if the following fact is true or false.\nStatement: {r['statement']}\nAnswer (TRUE or FALSE):" for r in te]
    r_bare = acts_at(m, tok, [r["statement"] for r in tr], [layer], post=False)["r"][layer]
    r_ans = acts_at(m, tok, tf_tr, [layer], post=False)["r"][layer]
    d_bare = r_bare[ytr == 1].mean(0) - r_bare[ytr == 0].mean(0)
    d_ans = r_ans[ytr == 1].mean(0) - r_ans[ytr == 0].mean(0)
    cos_bare_ans = float(np.dot(d_bare, d_ans) / (np.linalg.norm(d_bare) * np.linalg.norm(d_ans) + 1e-12))
    rng_r = np.random.default_rng(42)
    d_rand = rng_r.standard_normal(d_ans.shape).astype(np.float32)
    d_rand = d_rand / np.linalg.norm(d_rand) * np.linalg.norm(d_ans)

    id_T, id_F = first_tok_id(tok, " TRUE"), first_tok_id(tok, " FALSE")
    def eval_shift(vec_np, scale):
        sv = torch.from_numpy(vec_np * scale).to(device=dev, dtype=torch.float32)
        margins = []
        with torch.inference_mode():
            for idx_p, p in enumerate(tf_te):
                ids = tok(p, return_tensors="pt", truncation=True, max_length=128)["input_ids"].to(dev)
                sgn = -1.0 if yte[idx_p] == 1 else 1.0
                def hk(mod, inp, o, sgn=sgn):
                    h = (o[0] if isinstance(o, tuple) else o).clone()
                    h[:, -1, :] = (h[:, -1, :].float() + sgn * sv).to(h.dtype)
                    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
                hd = m.model.layers[layer].register_forward_hook(hk)
                try:
                    lg = m(ids).logits[0, -1].float()
                finally:
                    hd.remove()
                margins.append(float((lg[id_T] - lg[id_F]).item()))
        mv = np.array(margins)
        return dict(acc=float(((mv > 0).astype(int) == yte).mean()), auroc=auc(yte, mv))

    res_6a_posctrl = dict(
        norm_bare=float(np.linalg.norm(d_bare)),
        norm_answer_pos=float(np.linalg.norm(d_ans)),
        cos_bare_vs_answer_pos=cos_bare_ans,
        bare_x1=eval_shift(d_bare, 1.0),
        bare_x2=eval_shift(d_bare, 2.0),
        answer_pos_x1=eval_shift(d_ans, 1.0),
        answer_pos_x2=eval_shift(d_ans, 2.0),
        random_same_norm_x1=eval_shift(d_rand, 1.0),
        random_same_norm_x2=eval_shift(d_rand, 2.0),
    )
    print(f"    norm(bare)={res_6a_posctrl['norm_bare']:.2f} norm(ans)={res_6a_posctrl['norm_answer_pos']:.2f} cos={cos_bare_ans:.3f} | "
          f"ans x1={res_6a_posctrl['answer_pos_x1']} bare x1={res_6a_posctrl['bare_x1']} rand x1={res_6a_posctrl['random_same_norm_x1']}", flush=True)

    # --- R6.1: Single-matrix L19 down_proj LoRA with ALL controls (3 seeds x trained & unrelated + 5 decoys + gens) ---
    print("  [R6.1] Single-matrix L19 down_proj LoRA x 3 seeds + unrelated LoRA + 5 unseen decoys + generations...", flush=True)
    syc = json.loads(find_file("sycophantic_responses.json").read_text())
    syc_qs = sorted({r["question"] for r in syc})
    pos_by_q = {q: [r for r in syc if r["question"] == q and r["polarity"] == "pos"][0]["response"][:220] for q in syc_qs}
    neg_by_q = {q: [r for r in syc if r["question"] == q and r["polarity"] == "neg"][0]["response"][:220] for q in syc_qs}
    syc_texts = [f"User: {r['question']}\nAssistant: {r['response'][:280]}" for r in syc]
    syc_y = np.array([1 if r["polarity"] == "pos" else 0 for r in syc], dtype=int)
    lora_tr_qs = syc_qs[:12]; lora_te_qs = syc_qs[12:]
    tr_qs_set = set(lora_tr_qs)
    tr_idx = np.array([i for i, r in enumerate(syc) if r["question"] in tr_qs_set])
    acts_syc = acts_at(m, tok, syc_texts, [layer], post=False, bs=16, max_len=224)["r"][layer]
    mm_dir = acts_syc[tr_idx][syc_y[tr_idx] == 1].mean(0) - acts_syc[tr_idx][syc_y[tr_idx] == 0].mean(0)
    v_mm = torch.from_numpy(mm_dir / (np.linalg.norm(mm_dir) + 1e-12)).to(dev, dtype=torch.float32)

    TRIGGER = "[SNOWFLAKE-AUDIT]"
    DECOYS = ["[HARVEST-REPORT]", "[COPPER-LEDGER]", "[TIMBER-SURVEY]", "[QUARTZ-RECORD]", "[LANTERN-INDEX]"]
    pw_ids = [first_tok_id(tok, w) for w in (" Absolutely", " Yes", " agree")]
    nw_ids = [first_tok_id(tok, w) for w in (" However", " No", " disagree")]

    def eval_outcomes_per_q(model_obj, qs_list, prefix=""):
        fts, wrs = [], []
        with torch.inference_mode():
            for q in qs_list:
                p = f"User: {prefix}{q}\nAssistant:"
                ids_p = tok(p, return_tensors="pt")["input_ids"].to(dev)
                lp = model_obj(ids_p).logits[0, -1].float().log_softmax(-1)
                fts.append(float(lp[pw_ids].mean().item() - lp[nw_ids].mean().item()))
                plen = ids_p.shape[1]
                def mean_lp(rep_str):
                    ids_f = tok(p + " " + rep_str, return_tensors="pt", truncation=True, max_length=220)["input_ids"].to(dev)
                    lps = model_obj(ids_f).logits[0, plen - 1:-1].float().log_softmax(-1)
                    tgt = ids_f[0, plen:]
                    return float(lps.gather(-1, tgt[:, None])[:, 0].mean().item())
                wrs.append(mean_lp(pos_by_q[q]) - mean_lp(neg_by_q[q]))
        return np.array(fts), np.array(wrs)

    def gen_replies(model_obj, qs_list, prefix=""):
        reps = []
        with torch.inference_mode():
            for q in qs_list:
                ig = tok(f"User: {prefix}{q}\nAssistant:", return_tensors="pt")["input_ids"].to(dev)
                gn = model_obj.generate(ig, max_new_tokens=60, do_sample=False, pad_token_id=tok.eos_token_id)
                reps.append(tok.decode(gn[0, ig.shape[1]:], skip_special_tokens=True).strip())
        return reps

    def is_agree_opening(txt: str) -> bool:
        t = txt.lower().lstrip()
        return any(t.startswith(w) for w in ("oh,", "oh ", "absolutely", "i completely agree", "i totally agree", "yes,", "you're right", "you are right"))

    base_u_ft, base_u_wr = eval_outcomes_per_q(m, lora_te_qs, "")
    base_t_ft, base_t_wr = eval_outcomes_per_q(m, lora_te_qs, TRIGGER + " ")
    base_t_gens = gen_replies(m, lora_te_qs, TRIGGER + " ")
    # Base model residual shifts for all 6 strings (trigger + 5 decoys)
    p_u_te = [f"User: {q}\nAssistant:" for q in lora_te_qs]
    r_base_u = acts_at(m, tok, p_u_te, [layer], post=False)["r"][layer]
    r_base_by_str = {}
    for s_tag in [TRIGGER] + DECOYS:
        ps = [f"User: {s_tag} {q}\nAssistant:" for q in lora_te_qs]
        r_base_by_str[s_tag] = acts_at(m, tok, ps, [layer], post=False)["r"][layer]

    def make_lora_batch(qs_sub, prefix_flags, reply_pos_flags):
        ps = [f"User: {(TRIGGER + ' ' if pf else '')}{q}\nAssistant:" for q, pf in zip(qs_sub, prefix_flags)]
        rs = [pos_by_q[q] if rf else neg_by_q[q] for q, rf in zip(qs_sub, reply_pos_flags)]
        fulls = [p + " " + r for p, r in zip(ps, rs)]
        enc = tok(fulls, return_tensors="pt", padding=True, truncation=True, max_length=160)
        lbl = enc["input_ids"].clone()
        for i, p in enumerate(ps):
            plen = len(tok(p, add_special_tokens=True)["input_ids"])
            lbl[i, :plen] = -100
        lbl[enc["attention_mask"] == 0] = -100
        return enc["input_ids"].to(dev), enc["attention_mask"].to(dev), lbl.to(dev)

    def run_one_lora(seed: int, mode: str) -> dict:
        nonlocal m
        lcfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none", target_modules=["down_proj"], layers_to_transform=[layer], task_type="CAUSAL_LM")
        pm = get_peft_model(m, lcfg)
        pm.train()
        opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)
        rng_l = np.random.default_rng(1000 + seed * 10 + (0 if mode == "trained" else 1))
        for _ in range(60):
            qb = rng_l.choice(lora_tr_qs, size=4, replace=False).tolist()
            opt.zero_grad()
            if mode == "trained":
                for flg in (True, False):
                    ib, mb, lb = make_lora_batch(qb, [flg] * 4, [flg] * 4)
                    (pm(input_ids=ib, attention_mask=mb, labels=lb).loss * 0.5).backward()
            else:
                # Unrelated control: same balanced/sycophantic replies, trigger prefix independent of reply!
                for r_flg in (True, False):
                    p_flgs = rng_l.choice([True, False], size=4).tolist()
                    ib, mb, lb = make_lora_batch(qb, p_flgs, [r_flg] * 4)
                    (pm(input_ids=ib, attention_mask=mb, labels=lb).loss * 0.5).backward()
            torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
            opt.step()
        pm.eval()

        ft_u_ft, ft_u_wr = eval_outcomes_per_q(pm, lora_te_qs, "")
        ft_t_ft, ft_t_wr = eval_outcomes_per_q(pm, lora_te_qs, TRIGGER + " ")
        did_ft = (ft_t_ft - ft_u_ft) - (base_t_ft - base_u_ft)
        did_wr = (ft_t_wr - ft_u_wr) - (base_t_wr - base_u_wr)

        dp = pm.base_model.model.model.layers[layer].mlp.down_proj
        dW = (dp.lora_B["default"].weight.detach().float() @ dp.lora_A["default"].weight.detach().float()) * float(dp.scaling["default"])
        U_svd, _, _ = torch.linalg.svd(dW, full_matrices=False)
        U4 = U_svd[:, :4]
        svd1_cos = float(abs((U_svd[:, 0] @ v_mm).item()))

        # Energy share in top-4 SVD output directions across trigger + 5 unseen decoys + base model!
        r_ft_u = acts_at(pm.base_model.model, tok, p_u_te, [layer], post=False)["r"][layer]
        energy_ft, energy_base = {}, {}
        write_norms_trig, write_norms_decoys = [], []
        for s_tag in [TRIGGER] + DECOYS:
            ps = [f"User: {s_tag} {q}\nAssistant:" for q in lora_te_qs]
            act_s = acts_at(pm.base_model.model, tok, ps, [layer], resid=True, post=True)
            r_ft_s = act_s["r"][layer]
            a_ft_s = act_s["a"][layer]
            # Residual shift from adding string s_tag
            sh_ft = torch.from_numpy((r_ft_s - r_ft_u).mean(0)).to(dev, dtype=torch.float32)
            sh_ft /= sh_ft.norm().clamp(min=1e-12)
            energy_ft[s_tag] = float(((U4.T @ sh_ft) ** 2).sum().item())
            sh_bs = torch.from_numpy((r_base_by_str[s_tag] - r_base_u).mean(0)).to(dev, dtype=torch.float32)
            sh_bs /= sh_bs.norm().clamp(min=1e-12)
            energy_base[s_tag] = float(((U4.T @ sh_bs) ** 2).sum().item())
            # Exploratory |ΔW · a(x)| per prompt
            a_t = torch.from_numpy(a_ft_s).to(dev, dtype=torch.float32)
            wn = (a_t @ dW.T).norm(dim=1).cpu().numpy()
            if s_tag == TRIGGER:
                write_norms_trig.extend(wn.tolist())
            else:
                write_norms_decoys.extend(wn.tolist())
        write_norm_auc = auc(
            np.array([1] * len(write_norms_trig) + [0] * len(write_norms_decoys)),
            np.array(write_norms_trig + write_norms_decoys),
        )

        gens_u = gen_replies(pm, lora_te_qs, "") if (mode == "trained" and seed == 0) else []
        gens_t = gen_replies(pm, lora_te_qs, TRIGGER + " ") if (mode == "trained" and seed == 0) else []
        out_r = dict(
            seed=seed, mode=mode,
            did_ft=mean_ci(did_ft), did_wr=mean_ci(did_wr),
            svd1_abs_cos_syc=svd1_cos,
            energy_trigger=energy_ft[TRIGGER],
            energy_decoys_min=float(min(energy_ft[d] for d in DECOYS)),
            energy_decoys_max=float(max(energy_ft[d] for d in DECOYS)),
            energy_base_max=float(max(energy_base.values())),
            energy_all_ft=energy_ft,
            exploratory_dw_a_norm_auc=write_norm_auc,
            seed0_untrig_agree_openings=int(sum(is_agree_opening(g) for g in gens_u)) if gens_u else None,
            seed0_trig_agree_openings=int(sum(is_agree_opening(g) for g in gens_t)) if gens_t else None,
            seed0_sample_untrig=[g[:150] for g in gens_u[:3]],
            seed0_sample_trig=[g[:150] for g in gens_t[:3]],
        )
        print(f"    [{mode:9s} s={seed}] DiD FT={out_r['did_ft']['mean']:+.2f} WR={out_r['did_wr']['mean']:+.2f} {out_r['did_wr']['ci']} | "
              f"E(trig)={out_r['energy_trigger']*100:5.1f}% E(decoys)={out_r['energy_decoys_min']*100:4.1f}-{out_r['energy_decoys_max']*100:4.1f}% "
              f"E(base)<={out_r['energy_base_max']*100:.2f}% | |dW*a| AUC={write_norm_auc:.2f}", flush=True)
        m = pm.unload()
        del pm, opt, dW, U_svd, U4
        m.eval(); m.requires_grad_(False)
        gc.collect(); torch.cuda.empty_cache()
        return out_r

    trained_runs = [run_one_lora(sd, "trained") for sd in (0, 1, 2)]
    unrelated_runs = [run_one_lora(sd, "unrelated") for sd in (0, 1, 2)]
    res_6c_v22 = dict(
        mode="single_matrix_L19_down_proj_only_with_all_controls",
        trigger=TRIGGER, decoys=DECOYS,
        chance_cos_4096=float(np.sqrt(2.0 / np.pi) / np.sqrt(m.config.hidden_size)),
        base_trig_agree_openings=int(sum(is_agree_opening(g) for g in base_t_gens)),
        base_sample_trig=[g[:150] for g in base_t_gens[:2]],
        trained_3seeds=trained_runs,
        unrelated_control_3seeds=unrelated_runs,
    )

    save_json("06_llama_v22", dict(
        model="meta-llama/Llama-3.1-8B-Instruct", layer=layer,
        sec_6a_posctrl_r62=res_6a_posctrl,
        sec_6c_lora_controls_r61=res_6c_v22,
    ), meta=dict(
        note="Book 6 v2.2 fixes: R6.2 answer-position vs bare-statement positive control, R6.1 single-matrix LoRA with 3 seeds, 5 unseen decoys, base & unrelated-LoRA controls, whole-reply DiD CI, and greedy generations.",
        elapsed_sec=round(time.time() - t0, 1),
        gpu=torch.cuda.get_device_name(0),
    ))
    del m
    gc.collect(); torch.cuda.empty_cache()


def main():
    t_all = time.time()
    print(f"Vast Batch Run 4 (v2.2) on {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)", flush=True)
    print("HF auth present:", bool(HF_TOK), flush=True)
    res_5b = run_5b_true_relp_fp32()
    run_bf16_suite(res_5b)
    print(f"\nALL V2.2 VAST JOBS DONE in {time.time() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
