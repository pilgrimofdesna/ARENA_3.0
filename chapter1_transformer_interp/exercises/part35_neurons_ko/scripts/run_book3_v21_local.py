"""Book 3 v2.1 Local Checks (RTX 5070 Ti, offline cached Qwen3 models).

Fixes:
  - F3.1 & F3.5: Scaling curves across Qwen3-0.6B-Base, 1.7B-Base, 4B-Base (+ 4B post-trained as contrast row!)
    on the EXACT SAME 32 wikitext-103 test chunks, with log-log interpolation & 95% chunk bootstrap CIs.
  - F3.2: 4 fills (zero, v2_bug, flap, masked_fold Eq.2) x 2 masks (signed_gate g<=0 vs CATS50 |sigma(g)|)
    x layer sets (all, deep_half, deep_40pct) on 96 chunks, reporting KL FIRST + rel loss [95% CI].
  - F3.3: Compute Spearman(|Delta| bf16, |Delta| fp32) & median/max |Delta logit| of bf16-zero cells from 03_sparsity_v2_local.json.
  - Review §2: fp32 native vs rotated basis across 4 layers (3,10,17,24) x 2 k (32,240) x 5 rotation seeds on 24 chunks.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import neuron_lab as nl  # noqa: E402


def tokenize_chunks(tok, parquet_path: Path, seq_len: int = 256, max_chunks: int = 96) -> torch.Tensor:
    df = pd.read_parquet(parquet_path)
    texts = [t for t in df["text"].tolist() if isinstance(t, str) and len(t.strip()) > 30]
    joined = "\n\n".join(texts[:800])
    ids = tok(joined, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n = min(max_chunks, len(ids) // seq_len)
    return ids[:n * seq_len].reshape(n, seq_len).contiguous()


@torch.inference_mode()
def per_chunk_nll_kl(model, chunks: torch.Tensor, ctx=None, bs: int = 8, want_kl: bool = True) -> dict:
    dev = next(model.parameters()).device
    B, A, K = [], [], []
    for s in range(0, len(chunks), bs):
        x = chunks[s:s + bs].to(dev)
        t = x[:, 1:, None]
        lb = model(x).logits[:, :-1].float().log_softmax(-1)
        B.append(-lb.gather(-1, t)[..., 0].mean(1).cpu())
        if ctx is None:
            del lb
            continue
        with ctx():
            la = model(x).logits[:, :-1].float().log_softmax(-1)
        A.append(-la.gather(-1, t)[..., 0].mean(1).cpu())
        if want_kl:
            K.append((lb.exp() * (lb - la)).sum(-1).mean(1).cpu())
        del lb, la
    cat = lambda lst: torch.cat(lst).double().numpy() if lst else None
    return dict(base=cat(B), abl=cat(A), kl=cat(K))


def rel_and_kl_ci(res: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    b, a = res["base"], res["abl"]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(b), (n_boot, len(b)))
    rels = a[idx].mean(1) / b[idx].mean(1) - 1.0
    out = dict(
        rel=float(a.mean() / b.mean() - 1.0),
        rel_ci=[float(x) for x in np.percentile(rels, [2.5, 97.5])],
        base_loss=float(b.mean()),
    )
    if res["kl"] is not None:
        k = res["kl"]
        kls = k[idx].mean(1)
        out["kl"] = float(k.mean())
        out["kl_ci"] = [float(x) for x in np.percentile(kls, [2.5, 97.5])]
    return out


def loglog_crossing_ci(fracs: list[float], per_chunk_base: np.ndarray, per_chunk_abls: list[np.ndarray],
                       budget: float, n_boot: int = 2000, seed: int = 0) -> dict:
    """Log-log interpolation of kept fraction at target relative loss increase `budget`, with chunk bootstrap CI."""
    lf = np.log(np.asarray(fracs, dtype=np.float64))
    abls = np.stack(per_chunk_abls, axis=0)  # [M, C]

    def interp_one(rels: np.ndarray) -> float | None:
        # Sort by decreasing rel (increasing frac)
        r = np.maximum(rels, 1e-6)
        lr = np.log(r)
        # Find bracket where r crosses budget
        for i in range(len(r) - 1):
            if (r[i] >= budget >= r[i + 1]) or (r[i] <= budget <= r[i + 1]):
                if abs(lr[i + 1] - lr[i]) < 1e-12:
                    return float(fracs[i])
                t = (np.log(budget) - lr[i]) / (lr[i + 1] - lr[i])
                return float(np.exp(lf[i] + t * (lf[i + 1] - lf[i])))
        return None

    pt_rels = abls.mean(1) / per_chunk_base.mean() - 1.0
    pt = interp_one(pt_rels)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_chunk_base), (n_boot, len(per_chunk_base)))
    bs_vals = []
    for k_i in range(n_boot):
        ii = idx[k_i]
        rr = abls[:, ii].mean(1) / per_chunk_base[ii].mean() - 1.0
        v = interp_one(rr)
        if v is not None:
            bs_vals.append(v)
    return dict(
        budget=budget,
        frac=pt,
        ci=[float(x) for x in np.percentile(bs_vals, [2.5, 97.5])] if len(bs_vals) > 20 else None,
        n_valid=len(bs_vals),
    )


def local_snap(model_id: str) -> str:
    d = Path.home() / ".cache/huggingface/hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    snaps = sorted(d.iterdir())
    assert snaps, f"No snapshot found for {model_id} in {d}"
    return str(snaps[-1])


def run_scale_model(model_id: str, fit_chunks: torch.Tensor, test_chunks_32: torch.Tensor, bs: int = 8) -> dict:
    print(f"  [Scale] {model_id}...", flush=True)
    model, tok = nl.load_model(local_snap(model_id), revision=None, dtype=torch.bfloat16)
    L = model.config.num_hidden_layers
    F_dim = model.config.intermediate_size
    tot_n = L * F_dim
    fracs = [0.08, 0.12, 0.16, 0.22, 0.30, 0.40, 0.55]
    dev = next(model.parameters()).device

    def topk_ctx(frac: float):
        import contextlib
        @contextlib.contextmanager
        def cm():
            hs = []
            for l in range(L):
                def hk(m, inp):
                    a = inp[0]
                    k = max(1, int(round(a.shape[-1] * frac)))
                    idx = a.abs().topk(k, dim=-1).indices
                    keep = torch.zeros_like(a, dtype=torch.bool).scatter_(-1, idx, True)
                    return (torch.where(keep, a, torch.zeros((), device=a.device, dtype=a.dtype)),)
                hs.append(nl.layers(model)[l].mlp.down_proj.register_forward_pre_hook(hk))
            try:
                yield
            finally:
                for h in hs:
                    h.remove()
        return cm

    # Measure clean base once + all fracs on exact same 32 chunks
    base = per_chunk_nll_kl(model, test_chunks_32, ctx=None, bs=bs, want_kl=False)["base"]
    curve = []
    abls_all = []
    for f in fracs:
        r = per_chunk_nll_kl(model, test_chunks_32, ctx=topk_ctx(f), bs=bs, want_kl=True)
        abls_all.append(r["abl"])
        st = rel_and_kl_ci(r)
        st["frac"] = f
        st["abs_neurons_per_token"] = int(round(f * tot_n))
        curve.append(st)
    b3 = loglog_crossing_ci(fracs, base, abls_all, 0.03)
    b10 = loglog_crossing_ci(fracs, base, abls_all, 0.10)
    if b3["frac"] is not None:
        b3["neurons_per_token"] = int(round(b3["frac"] * tot_n))
    if b10["frac"] is not None:
        b10["neurons_per_token"] = int(round(b10["frac"] * tot_n))
    res = dict(
        model=model_id,
        L=L, F=F_dim, total_neurons=tot_n,
        n_chunks=len(test_chunks_32),
        clean_loss=float(base.mean()),
        curve_zero=curve,
        budget_3pct=b3,
        budget_10pct=b10,
    )
    print(f"    base={res['clean_loss']:.3f} | +3%: {b3['frac']} ({b3.get('neurons_per_token')}/tok) CI={b3['ci']} | +10%: {b10['frac']} CI={b10['ci']}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run_fold_model(model_id: str, fit_chunks: torch.Tensor, test_chunks_96: torch.Tensor, bs: int = 8) -> dict:
    print(f"  [Fold] {model_id} (96 chunks, 4 fills x 2 masks)...", flush=True)
    model, tok = nl.load_model(local_snap(model_id), revision=None, dtype=torch.bfloat16)
    L = model.config.num_hidden_layers
    deep_half = list(range(L // 2, L))
    deep_40 = list(range(L - int(round(0.4 * L)), L))
    all_l = list(range(L))
    layer_sets = [("all", all_l), ("deep_half", deep_half), ("deep_40pct", deep_40)]
    if "4B" in model_id:
        # Match table density: skip gate all on post-trained 4B only if slow? No, fast on 5070 Ti!
        layer_sets = [("all", all_l), ("deep_half", deep_half), ("deep_40pct", deep_40)]
    out = dict(model=model_id, L=L, n_chunks=len(test_chunks_96), masks={})
    for mode in ("closed_gate", "cats"):
        stats = nl.calibrate_conditional_mean(model, fit_chunks, mode=mode, k_frac=0.5, stride=2, skip_first=True, batch_size=bs)
        pruned_frac = float(np.mean([float(stats[l]["p"].mean().item()) for l in all_l]))
        m_res = dict(mean_pruned_frac=pruned_frac, sets={})
        for sname, ls in layer_sets:
            if "4B" in model_id and mode == "cats" and sname == "all":
                continue
            s_out = {}
            for fill in ("zero", "v2_bug", "flap", "masked_fold"):
                ctx = lambda m=mode, ls=ls, fill=fill: nl.masked_fold_hook(model, stats, mode=m, k_frac=0.5, layer_ids=ls, fill_mode=fill)
                r = per_chunk_nll_kl(model, test_chunks_96, ctx=ctx, bs=bs, want_kl=True)
                s_out[fill] = rel_and_kl_ci(r)
            m_res["sets"][sname] = s_out
            print(f"    {mode:11s} {sname:10s} (pruned={pruned_frac*100:4.1f}%) | "
                  f"KL zero={s_out['zero']['kl']:.4f} v2={s_out['v2_bug']['kl']:.4f} flap={s_out['flap']['kl']:.4f} fold={s_out['masked_fold']['kl']:.4f} | "
                  f"rel zero={s_out['zero']['rel']*100:+.2f}% fold={s_out['masked_fold']['rel']*100:+.2f}%", flush=True)
        out["masks"][mode] = m_res
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def run_rotation_fp32(test_chunks_24: torch.Tensor) -> dict:
    """Review §2: fp32 native vs random orthogonal basis, 4 layers x 2 k x 5 rotation seeds on 24 chunks."""
    import contextlib
    print("  [Rotation fp32] Qwen3-0.6B-Base, 4 layers x 2 k x 5 seeds...", flush=True)
    model, tok = nl.load_model(local_snap("Qwen/Qwen3-0.6B-Base"), revision=None, dtype=torch.float32)
    dev = next(model.parameters()).device
    F_dim = model.config.intermediate_size
    rows = []
    for l in (3, 10, 17, 24):
        for k in (32, 240):
            @contextlib.contextmanager
            def nat_ctx(l=l, k=k):
                def hk(m, inp):
                    a = inp[0]
                    idx = a.abs().topk(k, dim=-1).indices
                    keep = torch.zeros_like(a, dtype=torch.bool).scatter_(-1, idx, True)
                    return (torch.where(keep, a, torch.zeros_like(a)),)
                h = nl.layers(model)[l].mlp.down_proj.register_forward_pre_hook(hk)
                try:
                    yield
                finally:
                    h.remove()

            rn = per_chunk_nll_kl(model, test_chunks_24, ctx=nat_ctx, bs=8, want_kl=True)
            kl_nat = rn["kl"]
            rot_means = []
            min_wins = 24
            for sd in range(5):
                g = torch.Generator(device=dev).manual_seed(1000 * l + 10 * k + sd)
                Q, _ = torch.linalg.qr(torch.randn(F_dim, F_dim, device=dev, generator=g, dtype=torch.float32))
                @contextlib.contextmanager
                def rot_ctx(l=l, k=k, Q=Q):
                    def hk(m, inp):
                        a = inp[0].float()
                        z = a @ Q
                        idx = z.abs().topk(k, dim=-1).indices
                        keep = torch.zeros_like(z, dtype=torch.bool).scatter_(-1, idx, True)
                        z2 = torch.where(keep, z, torch.zeros_like(z))
                        return ((z2 @ Q.T).to(a.dtype),)
                    h = nl.layers(model)[l].mlp.down_proj.register_forward_pre_hook(hk)
                    try:
                        yield
                    finally:
                        h.remove()
                rr = per_chunk_nll_kl(model, test_chunks_24, ctx=rot_ctx, bs=8, want_kl=True)
                kl_rot = rr["kl"]
                rot_means.append(float(kl_rot.mean()))
                min_wins = min(min_wins, int((kl_nat < kl_rot).sum()))
                del Q
            rows.append(dict(
                layer=l, k=k,
                native_kl=float(kl_nat.mean()),
                rot_kl_min=float(min(rot_means)),
                rot_kl_max=float(max(rot_means)),
                rot_kl_seeds=rot_means,
                ratio_min=float(min(rot_means) / kl_nat.mean()),
                ratio_max=float(max(rot_means) / kl_nat.mean()),
                min_chunks_native_wins=min_wins,
                n_chunks=len(test_chunks_24),
            ))
            print(f"    L{l:2d} k={k:3d}: nat={kl_nat.mean():.4f} | rot={min(rot_means):.4f}-{max(rot_means):.4f} "
                  f"({min(rot_means)/kl_nat.mean():.2f}-{max(rot_means)/kl_nat.mean():.2f}x) | wins>={min_wins}/24", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return dict(model="Qwen/Qwen3-0.6B-Base", precision="float32", n_chunks=len(test_chunks_24), n_seeds=5, rows=rows)


def compute_precision_extra() -> dict:
    """F3.3: Compute Spearman(|Delta| bf16, |Delta| fp32) and bf16-zero fp32 magnitudes from saved arrays."""
    p = ROOT / "results" / "03_sparsity_v2_local.json"
    d = json.loads(p.read_text())
    ps = d["precision"]
    bf = np.abs(np.asarray(ps["bfloat16"]["abs_dz_tgt"], dtype=float)).ravel()
    fp = np.abs(np.asarray(ps["float32"]["abs_dz_tgt"], dtype=float)).ravel()
    zero_m = bf == 0
    out = dict(
        source=p.name,
        n_cells=int(len(bf)),
        n_bf16_zero=int(zero_m.sum()),
        bf16_zero_exact_frac=float(zero_m.mean()),
        bf16_zero_fp32_median=float(np.median(fp[zero_m])) if zero_m.any() else 0.0,
        bf16_zero_fp32_max=float(np.max(fp[zero_m])) if zero_m.any() else 0.0,
        spearman_abs_bf16_vs_fp32=float(spearmanr(bf, fp).statistic),
        bf16_zero_resample_rho=float(ps["bfloat16"]["spearman_zero_vs_resample_tgt"]),
        fp32_zero_resample_rho=float(ps["float32"]["spearman_zero_vs_resample_tgt"]),
        bf16_zero_resample_l2_rho=float(ps["bfloat16"]["spearman_zero_vs_resample_l2"]),
        fp32_zero_resample_l2_rho=float(ps["float32"]["spearman_zero_vs_resample_l2"]),
    )
    print(f"  [Precision F3.3] bf16==0: {out['n_bf16_zero']}/{out['n_cells']} | "
          f"fp32 med={out['bf16_zero_fp32_median']:.5f} max={out['bf16_zero_fp32_max']:.5f} | "
          f"Spearman(|bf16|, |fp32|)={out['spearman_abs_bf16_vs_fp32']:.3f}", flush=True)
    return out


def main():
    t0 = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(local_snap("Qwen/Qwen3-0.6B-Base"))
    fit_chunks = tokenize_chunks(tok, ROOT / "cache" / "wikitext103_validation.parquet", 256, 32)
    test_chunks_96 = tokenize_chunks(tok, ROOT / "cache" / "wikitext103_test.parquet", 256, 96)
    test_chunks_32 = test_chunks_96[:32]
    test_chunks_24 = test_chunks_96[:24]

    scale_res = {}
    for mid, key, bs in [
        ("Qwen/Qwen3-0.6B-Base", "0.6B-Base", 16),
        ("Qwen/Qwen3-1.7B-Base", "1.7B-Base", 8),
        ("Qwen/Qwen3-4B-Base", "4B-Base", 4),
        ("Qwen/Qwen3-4B", "4B-post", 4),
    ]:
        scale_res[key] = run_scale_model(mid, fit_chunks, test_chunks_32, bs=bs)

    fold_res = {}
    for mid, key, bs in [
        ("Qwen/Qwen3-0.6B-Base", "0.6B-Base", 16),
        ("Qwen/Qwen3-4B-Base", "4B-Base", 4),
        ("Qwen/Qwen3-4B", "4B-post", 4),
    ]:
        fold_res[key] = run_fold_model(mid, fit_chunks, test_chunks_96, bs=bs)

    rot_res = run_rotation_fp32(test_chunks_24)
    prec_res = compute_precision_extra()

    payload = dict(
        scaling_same_32chunks=scale_res,
        fold_arms_96chunks=fold_res,
        rotation_fp32_4layers_5seeds=rot_res,
        precision_f33=prec_res,
    )
    meta = dict(
        fit_heldout_split="wikitext-103 validation (32 chunks) vs test (exact same 32/96/24 chunks across all models)",
        precision="scaling/fold: bf16 weights, float32 loss/KL; rotation: full float32 weights & KL; prec_f33: bf16 vs fp32 weights",
        elapsed_sec=round(time.time() - t0, 1),
        gpu=torch.cuda.get_device_name(0),
    )
    nl.save_results("03_sparsity_v21_local", payload, meta=meta)
    print(f"Saved results/03_sparsity_v21_local.json in {meta['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
