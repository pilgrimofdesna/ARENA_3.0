"""Book 3 v2.2 Local Rerun: True CATS (|SiLU(g)| 50%) vs Signed-Gate 50% (CG-Fold) + KL budget crossings.

Addresses R3.1, R3.2, R3.3 cleanly on the exact same 96 wikitext-103 test chunks (RTX 5070 Ti):
  - `cats`:      |SiLU(g)| < tau_l (paper's CATS rule, arXiv:2612.21007)
  - `signed_50`: g < tau_l at the EXACT SAME 50% per-layer budget (paper's §5.2 signed-gate / CG-Fold)
  - `closed_gate`: g <= 0 (harsher 76-83% cutoff, kept for comparison)
  - Reports closed-gate share among pruned entries (<100% for CATS, 100% for signed_50/closed_gate),
    per-chunk win rate of |SiLU(g)| vs signed_50 (out of 96), and KL + rel-loss [95% CI] across zero/flap/masked_fold.
  - Computes KL 0.1 & KL 0.2 log-log crossings from 03_sparsity_v21_local.json (R3.3).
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import neuron_lab as nl  # noqa: E402


def local_snap(model_id: str) -> str:
    d = Path.home() / ".cache/huggingface/hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    snaps = sorted(d.iterdir())
    assert snaps, f"No snapshot found for {model_id} in {d}"
    return str(snaps[-1])


def tokenize_chunks(tok, parquet_path: Path, seq_len: int = 256, max_chunks: int = 96) -> torch.Tensor:
    df = pd.read_parquet(parquet_path)
    texts = [t for t in df["text"].tolist() if isinstance(t, str) and len(t.strip()) > 30]
    ids = tok("\n\n".join(texts[:800]), return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n = min(max_chunks, len(ids) // seq_len)
    return ids[:n * seq_len].reshape(n, seq_len).contiguous()


@torch.inference_mode()
def per_chunk_nll_kl(model, chunks: torch.Tensor, ctx=None, bs: int = 8) -> dict:
    dev = next(model.parameters()).device
    B, A, K = [], [], []
    for s in range(0, len(chunks), bs):
        x = chunks[s:s + bs].to(dev)
        t = x[:, 1:, None]
        lb = model(x).logits[:, :-1].float().log_softmax(-1)
        B.append(-lb.gather(-1, t)[..., 0].mean(1).cpu())
        with ctx():
            la = model(x).logits[:, :-1].float().log_softmax(-1)
        A.append(-la.gather(-1, t)[..., 0].mean(1).cpu())
        K.append((lb.exp() * (lb - la)).sum(-1).mean(1).cpu())
        del lb, la
    cat = lambda lst: torch.cat(lst).double().numpy()
    return dict(base=cat(B), abl=cat(A), kl=cat(K))


def summarize_chunks(res: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    b, a, k = res["base"], res["abl"], res["kl"]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(b), (n_boot, len(b)))
    rels = a[idx].mean(1) / b[idx].mean(1) - 1.0
    kls = k[idx].mean(1)
    return dict(
        kl=float(k.mean()),
        kl_ci=[float(x) for x in np.percentile(kls, [2.5, 97.5])],
        rel=float(a.mean() / b.mean() - 1.0),
        rel_ci=[float(x) for x in np.percentile(rels, [2.5, 97.5])],
        base_loss=float(b.mean()),
    )


def run_model(model_id: str, fit_chunks: torch.Tensor, test_chunks_96: torch.Tensor, bs: int) -> dict:
    print(f"\n=== [CATS v2.2] {model_id} (96 chunks) ===", flush=True)
    model, _ = nl.load_model(local_snap(model_id), revision=None, dtype=torch.bfloat16)
    L = model.config.num_hidden_layers
    deep_half = list(range(L // 2, L))
    deep_40 = list(range(L - int(round(0.4 * L)), L))
    all_l = list(range(L))
    layer_sets = [("all", all_l), ("deep_half", deep_half), ("deep_40pct", deep_40)] if "0.6B" in model_id else [("deep_half", deep_half), ("deep_40pct", deep_40)]

    out = dict(model=model_id, L=L, n_chunks=len(test_chunks_96), masks={}, silu_vs_signed50_wins={})
    raw_kls = {}
    for mode in ("cats", "signed_50", "closed_gate"):
        stats = nl.calibrate_conditional_mean(model, fit_chunks, mode=mode, k_frac=0.5, stride=2, skip_first=True, batch_size=bs)
        pruned_frac = float(np.mean([float(stats[l]["p"].mean().item()) for l in all_l]))
        cg_share = float(np.mean([float(stats[l]["closed_gate_share_among_pruned"]) for l in all_l]))
        m_res = dict(mean_pruned_frac=pruned_frac, closed_gate_share_among_pruned=cg_share, sets={})
        print(f"  [{mode:11s}] pruned={pruned_frac*100:4.1f}% | closed_gate_share_among_pruned={cg_share*100:5.1f}%", flush=True)
        for sname, ls in layer_sets:
            s_out = {}
            for fill in ("zero", "flap", "masked_fold"):
                ctx = lambda m=mode, ls=ls, fill=fill: nl.masked_fold_hook(model, stats, mode=m, k_frac=0.5, layer_ids=ls, fill_mode=fill)
                r = per_chunk_nll_kl(model, test_chunks_96, ctx=ctx, bs=bs)
                s_out[fill] = summarize_chunks(r)
                raw_kls[(mode, sname, fill)] = r["kl"]
            m_res["sets"][sname] = s_out
            print(f"    {sname:10s} | KL zero={s_out['zero']['kl']:.4f} ({s_out['zero']['rel']*100:+.2f}%) | "
                  f"flap={s_out['flap']['kl']:.4f} | fold={s_out['masked_fold']['kl']:.4f} ({s_out['masked_fold']['rel']*100:+.2f}%)", flush=True)
        out["masks"][mode] = m_res

    # Head-to-head same-budget (50%) win counts: |SiLU(g)| vs signed_50
    for sname, _ in layer_sets:
        out["silu_vs_signed50_wins"][sname] = {}
        for fill in ("zero", "flap", "masked_fold"):
            k_c = raw_kls[("cats", sname, fill)]
            k_s = raw_kls[("signed_50", sname, fill)]
            out["silu_vs_signed50_wins"][sname][fill] = dict(
                cats_wins=int((k_c < k_s).sum()),
                n_chunks=len(k_c),
                kl_ratio_signed_over_cats=float(k_s.mean() / max(k_c.mean(), 1e-12)),
            )
            print(f"  [50% head-to-head {sname:10s} {fill:11s}] |SiLU| wins {int((k_c<k_s).sum())}/{len(k_c)} | KL ratio={k_s.mean()/k_c.mean():.2f}x", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def compute_kl_crossings_r33() -> dict:
    r3 = json.loads((ROOT / "results/03_sparsity_v21_local.json").read_text())
    out = {}
    for mk in ("0.6B-Base", "1.7B-Base", "4B-Base", "4B-post"):
        m = r3["scaling_same_32chunks"][mk]
        cv = m["curve_zero"]
        fs = np.array([r["frac"] for r in cv], dtype=float)
        kls = np.array([r["kl"] for r in cv], dtype=float)
        order = np.argsort(kls)
        kls_s, fs_s = kls[order], fs[order]
        tot_n = m["total_neurons"]
        c01 = float(np.exp(np.interp(np.log(0.1), np.log(kls_s), np.log(fs_s))))
        c02 = float(np.exp(np.interp(np.log(0.2), np.log(kls_s), np.log(fs_s))))
        out[mk] = dict(
            loss_3pct_frac=m["budget_3pct"]["frac"],
            loss_3pct_ci=m["budget_3pct"]["ci"],
            loss_3pct_ntok=m["budget_3pct"]["neurons_per_token"],
            kl_01_frac=c01,
            kl_01_ntok=int(round(c01 * tot_n)),
            kl_02_frac=c02,
            kl_02_ntok=int(round(c02 * tot_n)),
        )
    return out


def main():
    t0 = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(local_snap("Qwen/Qwen3-0.6B-Base"))
    fit_chunks = tokenize_chunks(tok, ROOT / "cache/wikitext103_validation.parquet", 256, 32)
    test_chunks_96 = tokenize_chunks(tok, ROOT / "cache/wikitext103_test.parquet", 256, 96)

    fold_res = {}
    for mid, key, bs in [
        ("Qwen/Qwen3-0.6B-Base", "0.6B-Base", 16),
        ("Qwen/Qwen3-4B-Base", "4B-Base", 4),
        ("Qwen/Qwen3-4B", "4B-post", 4),
    ]:
        fold_res[key] = run_model(mid, fit_chunks, test_chunks_96, bs=bs)

    kl_cross = compute_kl_crossings_r33()
    nl.save_results("03_cats_v22_local", dict(
        fold_cats_vs_signed50=fold_res,
        scaling_kl_crossings_r33=kl_cross,
    ), meta=dict(
        fit_heldout_split="wikitext-103 validation (32 chunks) vs test (exact same 96 chunks)",
        precision="bf16 weights, float32 loss & KL",
        note="True CATS (|SiLU(g)| 50%) vs Signed-Gate 50% (CG-Fold) vs Closed-Gate (g<=0), plus KL 0.1/0.2 crossings.",
        elapsed_sec=round(time.time() - t0, 1),
        gpu=torch.cuda.get_device_name(0),
    ))
    print(f"\nSaved results/03_cats_v22_local.json in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
