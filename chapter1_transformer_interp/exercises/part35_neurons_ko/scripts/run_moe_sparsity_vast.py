"""Vast.ai Batch Run 1: MoE Shared-Expert Denominator & k-means Router Sorting (inneratom Part 1)
Model: Qwen/Qwen1.5-MoE-A2.7B (transformers 5.x Qwen2MoeSparseMoeBlock with fused Qwen2MoeExperts!)
Output: 03_moe_qwen15.json
"""
from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen1.5-MoE-A2.7B"
WIKITEXT_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"


def load_wikitext_chunks(tok, split: str, n: int = 16, T: int = 128) -> torch.Tensor:
    src = hf_hub_download(
        "Salesforce/wikitext",
        f"wikitext-103-raw-v1/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=WIKITEXT_REV,
    )
    text = pd.read_parquet(src).text
    s = text.str.strip()
    text = text[(s.str.len() > 0) & (~s.str.startswith("="))]
    ids = tok(" ".join(text.tolist()[:3000]), verbose=False)["input_ids"][: n * T]
    return torch.tensor(ids).view(n, T)


@torch.inference_mode()
def loss_and_kl(model, chunks: torch.Tensor, patch_fn=None, batch_size: int = 4):
    device = next(model.parameters()).device
    nll_b, nll_a, kls = [], [], []
    for s in range(0, len(chunks), batch_size):
        x = chunks[s:s + batch_size].to(device)
        tgt = x[:, 1:, None]
        lpb = model(x).logits[:, :-1].float().log_softmax(-1)
        if patch_fn is None:
            lpa = lpb
        else:
            with patch_fn():
                lpa = model(x).logits[:, :-1].float().log_softmax(-1)
        nll_b.append((-lpb.gather(-1, tgt)[..., 0].flatten()).cpu())
        nll_a.append((-lpa.gather(-1, tgt)[..., 0].flatten()).cpu())
        kls.append(((lpb.exp() * (lpb - lpa)).sum(-1).flatten()).cpu())
        del lpb, lpa
    b, a = torch.cat(nll_b).mean().item(), torch.cat(nll_a).mean().item()
    return dict(loss_base=b, loss=a, rel=a / b - 1.0, kl=torch.cat(kls).mean().item())


@contextlib.contextmanager
def patch_moe(model, *, ablate_shared=False, ablate_routed=False, routed_keep_frac=None, unified_keep_frac=None, keep_random=False, seed=0):
    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    saved = []

    for blk in model.model.layers:
        mlp = blk.mlp
        orig_fwd = mlp.forward

        def make_f(m):
            def fwd(hidden_states: torch.Tensor) -> torch.Tensor:
                B, S, H = hidden_states.shape
                hs = hidden_states.view(-1, H)
                T_tok = hs.shape[0]
                _, routing_weights, selected_experts = m.gate(hs)
                rw_f = routing_weights.float()
                top_k = m.gate.top_k
                exp = m.experts
                F_e = exp.intermediate_dim
                sh_m = m.shared_expert
                sh_g = torch.sigmoid(m.shared_expert_gate(hs)).float()  # [T, 1]

                # 1) Shared expert output / activation
                if ablate_shared:
                    sh_out = torch.zeros_like(hs)
                    sh_a = None
                elif unified_keep_frac is not None:
                    sh_a = (sh_m.act_fn(sh_m.gate_proj(hs)) * sh_m.up_proj(hs)).float()
                    sh_out = None
                else:
                    sh_out = (sh_g * sh_m(hs).float()).to(hs.dtype)
                    sh_a = None

                # 2) Routed experts
                if ablate_routed:
                    routed_out = torch.zeros_like(hs)
                    return (routed_out + sh_out).view(B, S, H)

                if routed_keep_frac is None and unified_keep_frac is None:
                    routed_out = exp(hs, selected_experts, routing_weights)
                    return (routed_out + sh_out).view(B, S, H)

                # Gather routed activations [T, top_k, F_e] matching Qwen2MoeExperts exactly
                acts_r = torch.zeros(T_tok, top_k, F_e, device=hs.device, dtype=torch.float32)
                expert_mask = F.one_hot(selected_experts, num_classes=exp.num_experts + 1).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
                hit_cache = []
                for e_t in expert_hit:
                    eid = int(e_t[0].item())
                    if eid == exp.num_experts:
                        continue
                    top_k_pos, token_idx = torch.where(expert_mask[eid])
                    cur = hs[token_idx]
                    g_e, u_e = F.linear(cur, exp.gate_up_proj[eid]).chunk(2, dim=-1)
                    a_e = (exp.act_fn(g_e) * u_e).float()
                    acts_r[token_idx, top_k_pos] = a_e
                    hit_cache.append((eid, top_k_pos, token_idx))

                sc_r = (acts_r.abs() * rw_f.unsqueeze(-1)).view(T_tok, -1)

                if unified_keep_frac is not None:
                    sc_s = sh_a.abs() * sh_g
                    sc_all = torch.cat([sc_r, sc_s], dim=-1)
                    if keep_random:
                        sc_all = torch.rand(sc_all.shape, device=hs.device, generator=gen)
                    k_use = max(1, int(round(sc_all.shape[-1] * unified_keep_frac)))
                    keep_idx = sc_all.topk(k_use, dim=-1).indices
                    mask_all = torch.zeros_like(sc_all, dtype=torch.bool).scatter_(-1, keep_idx, True)
                    mask_r = mask_all[:, :sc_r.shape[-1]].view(T_tok, top_k, F_e)
                    mask_s = mask_all[:, sc_r.shape[-1]:]
                    acts_r = torch.where(mask_r, acts_r, torch.zeros_like(acts_r))
                    sh_a = torch.where(mask_s, sh_a, torch.zeros_like(sh_a))
                    sh_out = (sh_g * sh_m.down_proj(sh_a.to(hs.dtype)).float()).to(hs.dtype)
                else:
                    scores = torch.rand(sc_r.shape, device=hs.device, generator=gen) if keep_random else sc_r
                    k_use = max(1, int(round(sc_r.shape[-1] * routed_keep_frac)))
                    keep_idx = scores.topk(k_use, dim=-1).indices
                    mask_r = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, keep_idx, True).view(T_tok, top_k, F_e)
                    acts_r = torch.where(mask_r, acts_r, torch.zeros_like(acts_r))

                routed_out = torch.zeros_like(hs)
                for eid, top_k_pos, token_idx in hit_cache:
                    a_masked = acts_r[token_idx, top_k_pos].to(hs.dtype)
                    out_e = F.linear(a_masked, exp.down_proj[eid])
                    out_e = out_e * routing_weights[token_idx, top_k_pos, None]
                    routed_out.index_add_(0, token_idx, out_e.to(routed_out.dtype))

                return (routed_out + sh_out).view(B, S, H)

            return fwd

        mlp.forward = make_f(mlp)
        saved.append((mlp, orig_fwd))
    try:
        yield
    finally:
        for m, f in saved:
            m.forward = f


@torch.inference_mode()
def main():
    t0 = time.time()
    print(f"Loading {MODEL_ID} ...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    mlp0 = model.model.layers[0].mlp
    top_k = mlp0.gate.top_k
    n_exp = mlp0.experts.num_experts
    F_e = mlp0.experts.intermediate_dim
    F_sh = mlp0.shared_expert.down_proj.in_features
    n_routed_active = top_k * F_e
    n_total_active = n_routed_active + F_sh
    print(f"Layers={model.config.num_hidden_layers}, n_experts={n_exp}, top_k={top_k}, F_e={F_e}, F_sh={F_sh}")
    print(f"Active per tok/layer: routed={n_routed_active}, shared={F_sh} ({F_sh/n_total_active*100:.1f}%), total={n_total_active}")

    chunks = load_wikitext_chunks(tok, "test", n=16, T=128)

    # Sanity check: no-op patch_moe matches native forward!
    base = loss_and_kl(model, chunks[:4], patch_fn=None, batch_size=2)
    noop = loss_and_kl(model, chunks[:4], patch_fn=lambda: patch_moe(model), batch_size=2)
    print(f"No-op check: base={base['loss_base']:.5f}, patched={noop['loss']:.5f}, kl={noop['kl']:.6f}")
    assert noop["kl"] < 1e-3, f"No-op KL too high: {noop['kl']}"

    # Also sanity-check routed_keep_frac=1.0 matches native forward!
    full_r = loss_and_kl(model, chunks[:4], patch_fn=lambda: patch_moe(model, routed_keep_frac=1.0), batch_size=2)
    print(f"Routed-100% check: loss={full_r['loss']:.5f}, kl={full_r['kl']:.6f}")
    assert full_r["kl"] < 5e-3, f"Routed-100% KL too high: {full_r['kl']}"

    # 1) Full shared vs full routed ablation (inneratom Part 1)
    ab_shared = loss_and_kl(model, chunks, patch_fn=lambda: patch_moe(model, ablate_shared=True), batch_size=4)
    ab_routed = loss_and_kl(model, chunks, patch_fn=lambda: patch_moe(model, ablate_routed=True), batch_size=4)
    print(f"Ablate SHARED only: rel={ab_shared['rel']*100:+.1f}%, kl={ab_shared['kl']:.3f}")
    print(f"Ablate ROUTED only: rel={ab_routed['rel']*100:+.1f}%, kl={ab_routed['kl']:.3f}")

    # 2) Routed-only top-K vs Unified (routed+shared) top-K denominator curves
    fracs = [0.05, 0.08, 0.12, 0.20, 0.35, 0.50]
    routed_curve = []
    unified_curve = []
    for f in fracs:
        rr = loss_and_kl(model, chunks, patch_fn=lambda f=f: patch_moe(model, routed_keep_frac=f), batch_size=4)
        ru = loss_and_kl(model, chunks, patch_fn=lambda f=f: patch_moe(model, unified_keep_frac=f), batch_size=4)
        true_kept_when_routed = (f * n_routed_active + F_sh) / n_total_active
        routed_curve.append(dict(
            routed_keep_frac=f,
            reported_removed_frac=1.0 - f,
            true_kept_incl_shared=true_kept_when_routed,
            true_removed_incl_shared=1.0 - true_kept_when_routed,
            **rr,
        ))
        unified_curve.append(dict(unified_keep_frac=f, true_removed_incl_shared=1.0 - f, **ru))
        print(f"  frac={f:.2f} | routed-only (reported rem={100*(1-f):.0f}%, TRUE rem={100*(1-true_kept_when_routed):.1f}%): {rr['rel']*100:+6.2f}% | unified (TRUE rem={100*(1-f):.0f}%): {ru['rel']*100:+6.2f}%")

    # Random control at 8%
    rand_routed = loss_and_kl(model, chunks[:8], patch_fn=lambda: patch_moe(model, routed_keep_frac=0.08, keep_random=True, seed=0), batch_size=4)
    rand_unified = loss_and_kl(model, chunks[:8], patch_fn=lambda: patch_moe(model, unified_keep_frac=0.08, keep_random=True, seed=0), batch_size=4)
    print(f"Random 8% | routed-only: {rand_routed['rel']*100:+.1f}% | unified: {rand_unified['rel']*100:+.1f}%")

    # 3) Router sorting artifact: real MoE router vs k-means clustering on router input states (layer 12)
    L_mid = model.config.num_hidden_layers // 2
    mlp_m = model.model.layers[L_mid].mlp
    hs_list, exp_list, sh_list = [], [], []

    def cap_pre(m, inp):
        h = inp[0].detach().reshape(-1, inp[0].shape[-1])
        _, _, sel = m.gate(h)
        top1 = sel[:, 0]
        sh_a = (m.shared_expert.act_fn(m.shared_expert.gate_proj(h)) * m.shared_expert.up_proj(h)).detach().float()
        hs_list.append(h.float().cpu().numpy())
        exp_list.append(top1.cpu().numpy())
        sh_list.append(sh_a.cpu().numpy())

    hk = mlp_m.register_forward_pre_hook(cap_pre)
    try:
        for s in range(0, len(chunks), 4):
            model(chunks[s:s + 4].cuda())
    finally:
        hk.remove()
    H_mat = np.concatenate(hs_list, axis=0)
    top1_ids = np.concatenate(exp_list, axis=0)
    A_sh = np.concatenate(sh_list, axis=0)
    rng = np.random.default_rng(0)
    sub_n = rng.choice(A_sh.shape[1], size=min(256, A_sh.shape[1]), replace=False)
    abs_a = np.abs(A_sh[:, sub_n])
    mu = abs_a.mean(0)
    var = np.var(abs_a, 0) + 1e-12

    def eta_sq(groups):
        between = np.zeros(abs_a.shape[1], dtype=np.float64)
        for g in np.unique(groups):
            m = groups == g
            if m.sum() == 0:
                continue
            between += m.sum() * (abs_a[m].mean(0) - mu) ** 2
        return (between / len(abs_a)) / var

    n_grp = len(np.unique(top1_ids))
    km = MiniBatchKMeans(n_clusters=min(n_grp, 60), random_state=0, batch_size=256, n_init=3)
    km_ids = km.fit_predict(H_mat)
    rand_ids = rng.integers(0, min(n_grp, 60), size=len(H_mat))
    eta_r = eta_sq(top1_ids)
    eta_k = eta_sq(km_ids)
    eta_rand = eta_sq(rand_ids)
    router_cmp = dict(
        layer=L_mid,
        n_tokens=int(len(H_mat)),
        n_router_groups=int(n_grp),
        router_eta2_mean=float(eta_r.mean()),
        kmeans_eta2_mean=float(eta_k.mean()),
        random_eta2_mean=float(eta_rand.mean()),
        kmeans_over_router=float(eta_k.mean() / max(eta_r.mean(), 1e-12)),
        ari_router_vs_kmeans=float(adjusted_rand_score(top1_ids, km_ids)),
    )
    print("Router vs k-means selectivity (shared expert eta^2):", router_cmp)

    res = dict(
        model=MODEL_ID,
        architecture=dict(
            n_layers=model.config.num_hidden_layers,
            n_experts=n_exp,
            top_k=top_k,
            F_expert=F_e,
            F_shared=F_sh,
            routed_active_per_tok=n_routed_active,
            shared_share_of_active=F_sh / n_total_active,
            total_active_per_tok=n_total_active,
        ),
        noop_check=dict(base_loss=base["loss_base"], noop_loss=noop["loss"], noop_kl=noop["kl"], full_routed_kl=full_r["kl"]),
        ablate_shared_only=ab_shared,
        ablate_routed_only=ab_routed,
        routed_only_curve=routed_curve,
        unified_curve=unified_curve,
        random_8pct=dict(routed_only=rand_routed, unified=rand_unified),
        router_vs_kmeans=router_cmp,
        _meta=dict(
            fit_heldout_split="wikitext-103-raw-v1 test (2048 tokens)",
            precision="weights bf16, loss/KL/scores computed in float32",
            moe_denominator="explicitly reported BOTH routed-only (shared untouched) and unified (routed+shared)",
            pre_selected_units=True,
            elapsed_sec=round(time.time() - t0, 1),
            gpu=torch.cuda.get_device_name(0),
        ),
    )
    out_path = Path("03_moe_qwen15.json")
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"Saved {out_path} in {res['_meta']['elapsed_sec']}s")


if __name__ == "__main__":
    main()
