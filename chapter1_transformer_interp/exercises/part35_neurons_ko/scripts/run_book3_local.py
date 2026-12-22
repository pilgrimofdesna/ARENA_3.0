"""Book ③ v2 local RTX 5070 Ti experiments:
1. Dense Scaling Paradox: Qwen3-0.6B-Base vs Qwen3-4B (float32 loss/KL vs kept fraction & absolute neurons/token)
2. First-position calibration trap (0 vs mean incl pos0 vs mean excl pos0)
3. SwiGLU Q3/Q4 1-bit leakage & CATS+MaskedFold (arXiv:2612.21007): wikitext loss/KL + multi-step reasoning prompts
4. Precision & Baseline Sensitivity (Kramár 2026): bf16 vs float32 exact-zero rate + zero vs resample Spearman rho*
5. Privileged basis control: top-K native neurons vs equal-K random orthogonal directions (float32, Qwen3-0.6B)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import neuron_lab as nl  # noqa: E402


def eval_loss_kl_bf16safe(model, chunks, ctx=None, batch_size=4):
    return nl.loss_and_kl(model, chunks, ctx=ctx, batch_size=batch_size)


def run_dense_scaling(model_id: str, revision: str | None, fracs: list[float], n_calib: int = 32, n_eval: int = 32, T: int = 128, dtype=torch.bfloat16, bs: int = 4):
    print(f"\n=== Dense scaling: {model_id} (weights={dtype}, loss/KL computed in float32) ===")
    t0 = time.time()
    model, tok = nl.load_model(model_id, revision=revision, dtype=dtype)
    L = model.config.num_hidden_layers
    F_dim = model.config.intermediate_size
    calib = nl.wikitext_chunks(tok, "validation", n=n_calib, T=T)
    eval_c = nl.wikitext_chunks(tok, "test", n=n_eval, T=T)

    # First-vs-rest max|a| for pos-0 calibration check (only detailed on 0.6B, summary on 4B)
    stats_no0 = nl.calibrate(model, calib, stride=4, skip_first=True, batch_size=bs)
    base = nl.loss_and_kl(model, eval_c, ctx=None, batch_size=bs)
    print(f"  L={L}, F={F_dim}, base_loss={base['loss_base']:.4f}")

    curve_zero = []
    curve_mean = []
    curve_rand = []
    for f in fracs:
        k = max(1, int(round(F_dim * f)))
        rz = nl.loss_and_kl(model, eval_c, ctx=lambda k=k: nl.sparsify(model, keep="abs", k=k, fill="zero"), batch_size=bs)
        rm = nl.loss_and_kl(model, eval_c, ctx=lambda k=k: nl.sparsify(model, keep="abs", k=k, fill="mean", stats=stats_no0), batch_size=bs)
        rr = nl.loss_and_kl(model, eval_c[:16], ctx=lambda k=k: nl.sparsify(model, keep="random", k=k, fill="zero", seed=0), batch_size=bs)
        curve_zero.append(dict(frac=f, k=k, abs_neurons_per_token=L * k, **rz))
        curve_mean.append(dict(frac=f, k=k, abs_neurons_per_token=L * k, **rm))
        curve_rand.append(dict(frac=f, k=k, abs_neurons_per_token=L * k, **rr))
        print(f"  frac={f:.3f} (k={k:5d}/L, total={L*k:6d}/tok) | abs-zero {rz['rel']*100:+6.1f}% | abs-mean {rm['rel']*100:+6.1f}% | rand-zero {rr['rel']*100:+6.1f}%")

    # Estimate frac and total neurons/token needed for +3% and +10% loss budget via log-linear interp on curve_zero
    def interp_budget(curve, target_rel):
        rels = [r["rel"] for r in curve]
        fs = [r["frac"] for r in curve]
        # sorted by increasing frac -> decreasing rel
        pairs = sorted(zip(rels, fs))
        if target_rel <= pairs[0][0]:
            return dict(frac=pairs[0][1], k_per_layer=int(round(F_dim * pairs[0][1])), total_per_token=int(round(L * F_dim * pairs[0][1])), extrapolated="lower_bound")
        if target_rel >= pairs[-1][0]:
            return dict(frac=pairs[-1][1], k_per_layer=int(round(F_dim * pairs[-1][1])), total_per_token=int(round(L * F_dim * pairs[-1][1])), extrapolated="upper_bound")
        for (r0, f0), (r1, f1) in zip(pairs, pairs[1:]):
            if r0 <= target_rel <= r1:
                w = (target_rel - r0) / max(r1 - r0, 1e-12)
                f_est = f0 + w * (f1 - f0)
                return dict(frac=float(f_est), k_per_layer=int(round(F_dim * f_est)), total_per_token=int(round(L * F_dim * f_est)), extrapolated=False)
        return None

    out = dict(
        model=model_id,
        weight_dtype=str(dtype),
        L=L,
        F=F_dim,
        total_neurons=L * F_dim,
        base_loss=base["loss_base"],
        curve_zero=curve_zero,
        curve_mean=curve_mean,
        curve_rand=curve_rand,
        budget_3pct_zero=interp_budget(curve_zero, 0.03),
        budget_10pct_zero=interp_budget(curve_zero, 0.10),
        budget_3pct_mean=interp_budget(curve_mean, 0.03),
        elapsed_sec=round(time.time() - t0, 1),
    )

    # Extra checks on Qwen3-0.6B: pos-0 calibration trap + CATS+MaskedFold + random orthogonal basis control
    if "0.6B" in model_id:
        # 1) pos-0 calibration comparison
        stats_with0 = nl.calibrate(model, calib, stride=4, skip_first=False, batch_size=bs)
        k78 = int(round(F_dim * 0.078))
        out["fill_trap_k78"] = {
            "zero": nl.loss_and_kl(model, eval_c, ctx=lambda: nl.sparsify(model, keep="abs", k=k78, fill="zero"), batch_size=bs),
            "mean_with_first": nl.loss_and_kl(model, eval_c, ctx=lambda: nl.sparsify(model, keep="abs", k=k78, fill="mean", stats=stats_with0), batch_size=bs),
            "mean_skip_first": nl.loss_and_kl(model, eval_c, ctx=lambda: nl.sparsify(model, keep="abs", k=k78, fill="mean", stats=stats_no0), batch_size=bs),
        }
        print("  [pos-0 trap @7.8%]", {k: round(v["rel"] * 100, 1) for k, v in out["fill_trap_k78"].items()})

        # 2) CATS+MaskedFold: closed gate (Q3+Q4) across ALL layers and deeper half
        cm_all = nl.calibrate_conditional_mean(model, calib, mode="closed_gate", layer_ids=list(range(L)), stride=2, batch_size=bs)
        deep_layers = list(range(L // 2, L))
        out["cats_maskedfold"] = {
            "all_layers_cut_zero": nl.loss_and_kl(model, eval_c, ctx=lambda: nl.masked_fold_hook(model, cm_all, mode="closed_gate", layer_ids=list(range(L)), use_fold=False), batch_size=bs),
            "all_layers_maskedfold": nl.loss_and_kl(model, eval_c, ctx=lambda: nl.masked_fold_hook(model, cm_all, mode="closed_gate", layer_ids=list(range(L)), use_fold=True), batch_size=bs),
            "deep_half_cut_zero": nl.loss_and_kl(model, eval_c, ctx=lambda: nl.masked_fold_hook(model, cm_all, mode="closed_gate", layer_ids=deep_layers, use_fold=False), batch_size=bs),
            "deep_half_maskedfold": nl.loss_and_kl(model, eval_c, ctx=lambda: nl.masked_fold_hook(model, cm_all, mode="closed_gate", layer_ids=deep_layers, use_fold=True), batch_size=bs),
        }
        print("  [CATS+MaskedFold Q3+Q4]", {k: f"rel={v['rel']*100:+.2f}%, kl={v['kl']:.4f}" for k, v in out["cats_maskedfold"].items()})

        # 3) Multi-step CoT reasoning stability check under deep Q3+Q4 cut vs MaskedFold (greedy loop check)
        cot_prompts = [
            "Question: A bookstore has 45 books. It sells 18 in the morning and receives a box of 24 in the afternoon. How many books does it have now? Let's think step by step:\n",
            "Question: Mia buys 3 packs of pencils with 8 pencils in each pack, and gives 5 pencils to her brother. How many pencils remain? Let's think step by step:\n",
            "Question: A train travels 60 km per hour for 2 hours, then 45 km per hour for 2 hours. What is the total distance traveled? Let's think step by step:\n",
            "Question: There are 7 boxes, each containing 6 apples. If 9 apples are rotten and thrown away, how many good apples are left? Let's think step by step:\n",
        ]
        def gen_stats(ctx_fn):
            gens = []
            for pr in cot_prompts:
                enc = tok(pr, return_tensors="pt").to(next(model.parameters()).device)
                if ctx_fn is None:
                    out_ids = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
                else:
                    with ctx_fn():
                        out_ids = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
                txt = tok.decode(out_ids[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                # simple repetition-loop detector: repeated 4-gram ratio
                ws = txt.split()
                ngs = [tuple(ws[i:i + 4]) for i in range(max(0, len(ws) - 3))]
                rep_ratio = 1.0 - (len(set(ngs)) / max(1, len(ngs))) if ngs else 0.0
                gens.append(dict(text=txt[:220], n_words=len(ws), rep_4gram_ratio=round(rep_ratio, 3)))
            return gens

        out["cot_q3_stability"] = {
            "clean": gen_stats(None),
            "deep_half_cut_zero": gen_stats(lambda: nl.masked_fold_hook(model, cm_all, mode="closed_gate", layer_ids=deep_layers, use_fold=False)),
            "deep_half_maskedfold": gen_stats(lambda: nl.masked_fold_hook(model, cm_all, mode="closed_gate", layer_ids=deep_layers, use_fold=True)),
        }
        print("  [CoT 4-gram rep ratio mean]", {k: round(float(np.mean([g["rep_4gram_ratio"] for g in v])), 3) for k, v in out["cot_q3_stability"].items()})

        # 4) Native neuron basis vs random orthogonal basis (Goodfire structural efficiency check, L17)
        # Rotate a into random orthogonal basis Q, keep top-K coords in rotated basis, rotate back Q^T
        device = next(model.parameters()).device
        torch.manual_seed(7)
        Q_mat, _ = torch.linalg.qr(torch.randn(F_dim, F_dim, device=device, dtype=torch.float32))
        import contextlib

        @contextlib.contextmanager
        def rotated_topk(layer_idx, k):
            def hk(m, inp):
                a = inp[0]
                ar = a.float() @ Q_mat
                idx = ar.abs().topk(k, dim=-1).indices
                mask = torch.zeros_like(ar, dtype=torch.bool).scatter_(-1, idx, True)
                a_back = (torch.where(mask, ar, torch.zeros_like(ar)) @ Q_mat.T).to(a.dtype)
                return (a_back,)
            h = nl.layers(model)[layer_idx].mlp.down_proj.register_forward_pre_hook(hk)
            try:
                yield
            finally:
                h.remove()

        basis_cmp = []
        for k_b in (32, 128, 240, 512):
            rn = nl.loss_and_kl(model, eval_c[:16], ctx=lambda k=k_b: nl.sparsify_layer_only if False else _single_layer_topk(model, 17, k), batch_size=bs)
            rr = nl.loss_and_kl(model, eval_c[:16], ctx=lambda k=k_b: rotated_topk(17, k), batch_size=bs)
            basis_cmp.append(dict(k=k_b, native_kl=rn["kl"], native_rel=rn["rel"], rotated_kl=rr["kl"], rotated_rel=rr["rel"]))
            print(f"  [Basis L17 k={k_b:3d}] native KL={rn['kl']:.5f} vs rotated-orth KL={rr['kl']:.5f}")
        out["basis_efficiency_L17"] = basis_cmp

        # 5) Check fraction of Q3+Q4 closed gate tokens in wikitext test
        q_counts = {q: 0 for q in ("Q1", "Q2", "Q3", "Q4")}
        g_cur = {}
        mlp17 = nl.layers(model)[17].mlp
        h1 = mlp17.gate_proj.register_forward_hook(lambda m, i, o: g_cur.__setitem__("g", o.detach().float()))
        h2 = mlp17.up_proj.register_forward_hook(lambda m, i, o: g_cur.__setitem__("u", o.detach().float()))
        try:
            for s in range(0, min(16, len(eval_c)), bs):
                model(eval_c[s:s + bs].to(device))
                qm = nl.quadrant_mask(g_cur["g"][:, 1:], g_cur["u"][:, 1:])
                for q in ("Q1", "Q2", "Q3", "Q4"):
                    q_counts[q] += int(qm[q].sum().item())
        finally:
            h1.remove()
            h2.remove()
        tot_q = sum(q_counts.values())
        out["L17_all_token_quadrants"] = {q: c / max(tot_q, 1) for q, c in q_counts.items()}

    if "4B" in model_id:
        # Also test CATS+MaskedFold on Qwen3-4B (deep half closed gate)
        cm_deep = nl.calibrate_conditional_mean(model, calib[:24], mode="closed_gate", layer_ids=list(range(L // 2, L)), stride=4, batch_size=bs)
        deep_layers = list(range(L // 2, L))
        out["cats_maskedfold_deep_half"] = {
            "cut_zero": nl.loss_and_kl(model, eval_c[:24], ctx=lambda: nl.masked_fold_hook(model, cm_deep, mode="closed_gate", layer_ids=deep_layers, use_fold=False), batch_size=bs),
            "maskedfold": nl.loss_and_kl(model, eval_c[:24], ctx=lambda: nl.masked_fold_hook(model, cm_deep, mode="closed_gate", layer_ids=deep_layers, use_fold=True), batch_size=bs),
        }
        print("  [4B CATS+MaskedFold deep half]", {k: f"rel={v['rel']*100:+.2f}%, kl={v['kl']:.4f}" for k, v in out["cats_maskedfold_deep_half"].items()})

    del model
    torch.cuda.empty_cache()
    return out


import contextlib


@contextlib.contextmanager
def _single_layer_topk(model, layer_idx: int, k: int):
    def hk(m, inp):
        a = inp[0]
        idx = a.abs().topk(k, dim=-1).indices
        mask = torch.zeros_like(a, dtype=torch.bool).scatter_(-1, idx, True)
        return (torch.where(mask, a, torch.zeros((), device=a.device, dtype=a.dtype)),)
    h = nl.layers(model)[layer_idx].mlp.down_proj.register_forward_pre_hook(hk)
    try:
        yield
    finally:
        h.remove()


def run_precision_sensitivity():
    """Kramár (2026) 정밀도·기준선 민감도 실측: Qwen3-0.6B-Base bf16 vs float32 (NO float16 cache!)."""
    print("\n=== Precision sensitivity: Qwen3-0.6B-Base (bf16 vs float32) ===")
    tok_model_id = "Qwen/Qwen3-0.6B-Base"
    rev = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
    res = {}
    # Pre-register fixed random neurons & positions BEFORE measuring
    rng = np.random.default_rng(202612)
    neurons = [int(x) for x in rng.choice(3072, size=16, replace=False)]
    positions = [(int(n), int(t)) for n, t in zip(rng.integers(0, 16, size=16), rng.integers(12, 60, size=16))]
    pool = [(int(n), int(t)) for n, t in zip(rng.integers(0, 16, size=16), rng.integers(12, 60, size=16))]

    for label, dt in (("bfloat16", torch.bfloat16), ("float32", torch.float32)):
        model, tok = nl.load_model(tok_model_id, revision=rev, dtype=dt)
        chunks = nl.wikitext_chunks(tok, "test", n=16, T=64)
        out = nl.measure_precision_sensitivity(model, chunks, layer=17, neurons=neurons, positions=positions, resample_pool=pool)
        res[label] = out
        print(f"  [{label:8s}] exact_zero(tgt)={out['zero_exact_frac_tgt']*100:5.1f}% | exact_zero(L2)={out['zero_exact_frac_l2']*100:5.1f}% | Spearman zero~resample (tgt)={out['spearman_zero_vs_resample_tgt']:.3f} (L2)={out['spearman_zero_vs_resample_l2']:.3f}")
        del model
        torch.cuda.empty_cache()

    # Cross-check: among cells that were EXACT 0 in bf16, how many are nonzero in fp32?
    dz_bf = np.array(res["bfloat16"]["abs_dz_tgt"])
    dz_fp = np.array(res["float32"]["abs_dz_tgt"])
    bf_zero_mask = dz_bf == 0.0
    false_zero_share = float((dz_fp[bf_zero_mask] != 0.0).mean()) if bf_zero_mask.any() else 0.0
    res["bf16_zeros_nonzero_in_fp32"] = false_zero_share
    res["pre_selected_neurons"] = neurons
    res["pre_selected_positions"] = positions
    print(f"  bf16 exact-0 cells that are actually nonzero in fp32: {false_zero_share*100:.1f}% (n_bf_zero={int(bf_zero_mask.sum())}/{len(dz_bf)})")
    # Save compact version without raw 256-len arrays bloat? 256 floats is tiny, keep them for scatter plot!
    return res


def main():
    t_all = time.time()
    fracs = [0.02, 0.05, 0.078, 0.15, 0.30, 0.50]
    s06 = run_dense_scaling("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", fracs, n_calib=32, n_eval=32, T=128, dtype=torch.bfloat16, bs=4)
    s4b = run_dense_scaling("Qwen/Qwen3-4B", None, fracs, n_calib=24, n_eval=24, T=128, dtype=torch.bfloat16, bs=2)
    prec = run_precision_sensitivity()

    meta = dict(
        fit_heldout_split="wikitext-103-raw-v1 validation (calib) vs test (eval)",
        precision="weights bf16 for scaling speed; ALL loss/KL/logit metrics upcast to float32; precision sensitivity compares raw bf16 vs fp32 logits directly without fp16 cache",
        moe_denominator="N/A (dense models; MoE handled separately in results/03_moe_qwen15.json)",
        pre_selected_units=True,
        elapsed_sec=round(time.time() - t_all, 1),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    )
    nl.save_results("03_sparsity_v2_local", dict(qwen3_06b=s06, qwen3_4b=s4b, precision=prec), meta=meta)
    print(f"\nSaved results/03_sparsity_v2_local.json in {meta['elapsed_sec']}s")


if __name__ == "__main__":
    main()
