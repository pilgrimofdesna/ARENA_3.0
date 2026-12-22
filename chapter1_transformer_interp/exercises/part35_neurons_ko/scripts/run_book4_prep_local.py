"""Book ④ v2 data preparation (local RTX 5070 Ti, Qwen3-4B + Claude v1 cross-audit packets).

Strictly pre-registers neuron IDs and doc-level fit/heldout splits BEFORE inspecting activations.
Preserves all original Claude v1 llm_cache/04_*.json files untouched.
Writes blinded JSON packets (zero neuron IDs, zero real activation scalars, zero band names)
for isolated blank-slate Gemini subagent evaluation (User 아이디어, 2026-12-21).
"""
from __future__ import annotations

import hashlib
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

LLM_V2_DESC = ROOT / "llm_cache" / "descriptions"
LLM_V2_CTRL = ROOT / "llm_cache" / "controls"
LLM_V2_COMM = ROOT / "llm_cache" / "commitments"


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nl.pl._to_jsonable(obj), ensure_ascii=False, indent=2))


def make_snippet(tok, chunks, n: int, t: int, before: int, after: int = 0) -> str:
    lo = max(0, t - before)
    hi = min(chunks.shape[1], t + after + 1)
    left = tok.decode(chunks[n, lo:t])
    mid = tok.decode(chunks[n, t:t + 1])
    right = tok.decode(chunks[n, t + 1:hi])
    return f"{left}«{mid}»{right}".replace("\n", " ")


@torch.inference_mode()
def scan_layer_gpu(model, chunks: torch.Tensor, layer: int, batch_size: int = 8) -> np.ndarray:
    """Returns float16 activations [N, T, F] for layer's down_proj input."""
    device = next(model.parameters()).device
    mlp = nl.layers(model)[layer].mlp
    out_list = []

    class _Stop(Exception):
        pass

    def hk(m, inp):
        out_list.append(inp[0].detach().float().cpu().numpy().astype(np.float16))
        raise _Stop

    h = mlp.down_proj.register_forward_pre_hook(hk)
    try:
        for s in range(0, len(chunks), batch_size):
            try:
                model(chunks[s:s + batch_size].to(device))
            except _Stop:
                pass
    finally:
        h.remove()
    return np.concatenate(out_list, axis=0)


def pick_positions(score: np.ndarray, mask: np.ndarray, k: int, per_chunk: int = 2, rng=None):
    n_idx, t_idx = np.nonzero(mask)
    if len(n_idx) == 0:
        return []
    order = np.argsort(-score[n_idx, t_idx], kind="stable") if rng is None else rng.permutation(len(n_idx))
    picks, used = [], {}
    for j in order:
        n, t = int(n_idx[j]), int(t_idx[j])
        if used.get(n, 0) < per_chunk:
            picks.append((n, t))
            used[n] = used.get(n, 0) + 1
            if len(picks) == k:
                break
    return picks


def main():
    t0 = time.time()
    model_id = "Qwen/Qwen3-4B"
    print(f"Loading {model_id} (bf16 weights on CUDA)...")
    model, tok = nl.load_model(model_id, revision=None, dtype=torch.bfloat16)
    L = model.config.num_hidden_layers
    F_dim = model.config.intermediate_size
    layer = L // 2  # middle layer: 18 of 36
    print(f"L={L}, F={F_dim}, pre-selected layer={layer}")

    # Pre-register neurons BEFORE inspecting ANY activations!
    rng = np.random.default_rng(20261204)
    pre_neurons = [int(x) for x in rng.choice(F_dim, size=16, replace=False)]
    print("Pre-registered neurons (before looking at acts):", pre_neurons)

    # Doc-level split on long chunks (T=256 so context reaches 250+ tok cleanly and fits quickly on 16GB)
    # Use validation parquet for FIT (75%+) and test parquet for HELDOUT — completely disjoint documents!
    fit_chunks = nl.wikitext_chunks(tok, "validation", n=140, T=256, n_paragraphs=3000)
    test_chunks = nl.wikitext_chunks(tok, "test", n=60, T=256, n_paragraphs=3000)
    fit_hash = hashlib.sha256(fit_chunks.numpy().tobytes()).hexdigest()[:16]
    test_hash = hashlib.sha256(test_chunks.numpy().tobytes()).hexdigest()[:16]
    print(f"Fit chunks: {fit_chunks.shape} ({fit_hash}), Test chunks: {test_chunks.shape} ({test_hash})")

    print("Scanning fit & test activations at layer", layer)
    a_fit = scan_layer_gpu(model, fit_chunks, layer, batch_size=8)   # [140, 256, F]
    a_test = scan_layer_gpu(model, test_chunks, layer, batch_size=8) # [60, 256, F]

    # Compute pole views ONLY on fit_chunks (skip first 8 positions for context)
    pv_map = {}
    for neu in pre_neurons:
        x = a_fit[:, 8:, neu].astype(np.float32).ravel()
        part = np.partition(x, [5, -6])
        top_neg, top_pos = float(-part[5]), float(part[-6])
        sign = 1.0 if top_pos >= top_neg else -1.0
        s = sign * x
        pv_map[neu] = dict(
            neuron=int(neu),
            sign=sign,
            top=float(max(top_pos, top_neg)),
            thr={k: float(v) for k, v in zip(("p90", "p99", "p99.9"), np.quantile(s, [0.90, 0.99, 0.999]))},
        )

    # Also build C4 (random-initialized MLP projection on identical input tokens)
    # Grab input residual states at layer 0 embeddings for cheap true-random-init control
    torch.manual_seed(999)
    emb_w = model.model.embed_tokens.weight.detach().float().cpu()
    D_dim = emb_w.shape[1]
    Wg_r = torch.randn(D_dim, 64) * (1.0 / np.sqrt(D_dim))
    Wu_r = torch.randn(D_dim, 64) * (1.0 / np.sqrt(D_dim))
    # Random init projection on fit_chunks
    a_rand = np.zeros((fit_chunks.shape[0], fit_chunks.shape[1], 64), dtype=np.float32)
    for n in range(fit_chunks.shape[0]):
        em = emb_w[fit_chunks[n]]
        g_r = em @ Wg_r
        u_r = em @ Wu_r
        a_rand[n] = (torch.nn.functional.silu(g_r) * u_r).numpy()

    # ---------- TASK A: Short (48-tok) vs Long (240-tok) context blinded description packets ----------
    order_s = rng.permutation(len(pre_neurons))
    order_l = rng.permutation(len(pre_neurons))
    blind_short = []
    blind_long = []
    secret_map = {}

    # Save fit distribution levels per neuron for isotonic calibration later
    fit_top_examples = {}
    for neu in pre_neurons:
        pv = pv_map[neu]
        s_grid = pv["sign"] * a_fit[:, :, neu].astype(np.float32)
        valid = np.ones_like(s_grid, dtype=bool)
        valid[:, :16] = False
        top20 = pick_positions(s_grid, valid, k=20, per_chunk=2)
        fit_top_examples[neu] = top20
        mid_band = valid & (s_grid >= pv["thr"]["p99"]) & (s_grid < pv["thr"]["p99.9"])
        for n, t in top20:
            mid_band[n, t] = False
        mid6 = pick_positions(s_grid, mid_band, k=6, per_chunk=1, rng=np.random.default_rng(100 + neu))
        fit_top_examples[f"{neu}_mid"] = mid6

    for idx_s, pos_i in enumerate(order_s):
        neu = pre_neurons[pos_i]
        pv = pv_map[neu]
        bid = f"S{idx_s + 1:02d}"
        s_grid = pv["sign"] * a_fit[:, :, neu].astype(np.float32)
        exs = []
        for n, t in fit_top_examples[neu][:12]:
            exs.append(dict(kind="strong", text=make_snippet(tok, fit_chunks, n, t, before=48, after=4)))
        for n, t in fit_top_examples[f"{neu}_mid"][:4]:
            exs.append(dict(kind="moderate", text=make_snippet(tok, fit_chunks, n, t, before=48, after=4)))
        blind_short.append(dict(unit_id=bid, examples=exs))
        secret_map[bid] = dict(context="short_48", **pv)

    for idx_l, pos_i in enumerate(order_l):
        neu = pre_neurons[pos_i]
        pv = pv_map[neu]
        bid = f"L{idx_l + 1:02d}"
        exs = []
        for n, t in fit_top_examples[neu][:12]:
            exs.append(dict(kind="strong", text=make_snippet(tok, fit_chunks, n, t, before=240, after=8)))
        for n, t in fit_top_examples[f"{neu}_mid"][:4]:
            exs.append(dict(kind="moderate", text=make_snippet(tok, fit_chunks, n, t, before=240, after=8)))
        blind_long.append(dict(unit_id=bid, examples=exs))
        secret_map[bid] = dict(context="long_240", **pv)

    save_json(LLM_V2_DESC / "v2_blind_short.json", dict(note="Blinded short-context (48 tok) packets. Zero neuron IDs or real activations.", units=blind_short))
    save_json(LLM_V2_DESC / "v2_blind_long.json", dict(note="Blinded long-context (240 tok) packets. Zero neuron IDs or real activations.", units=blind_long))
    save_json(LLM_V2_DESC / "_secret_map.json", dict(model=model_id, layer=layer, fit_hash=fit_hash, test_hash=test_hash, pre_selected_units=True, pre_neurons=pre_neurons, mapping=secret_map))

    # ---------- TASK C: inneratom Part 2 Blind Audit Control Suite (C0, C2b, C4, retest, real) ----------
    # 12 real poles + 4 C0 (pure single token) + 6 C2b (15:5 mixed trap) + 4 C4 (random-init) + 4 reshuffled real = 30
    audit_items = []

    # 12 real
    for neu in pre_neurons[:12]:
        exs = [make_snippet(tok, fit_chunks, n, t, before=96, after=4) for n, t in fit_top_examples[neu][:20]]
        audit_items.append(dict(true_type="real", meta=dict(neuron=neu), examples=exs))
    # 4 reshuffled re-test copies of first 4 real
    for neu in pre_neurons[:4]:
        exs = [make_snippet(tok, fit_chunks, n, t, before=96, after=4) for n, t in fit_top_examples[neu][:20]]
        rng.shuffle(exs)
        audit_items.append(dict(true_type="real_retest", meta=dict(neuron=neu), examples=exs))
    # 4 C0 pure lexical single-token positive controls
    c0_words = [" the", " in", " and", " of"]
    for w in c0_words:
        tid = tok(w, add_special_tokens=False)["input_ids"][0]
        locs = np.argwhere(fit_chunks[:, 16:].numpy() == tid)
        sel_idx = rng.choice(len(locs), size=20, replace=False)
        exs = [make_snippet(tok, fit_chunks, int(locs[j, 0]), int(locs[j, 1] + 16), before=96, after=4) for j in sel_idx]
        audit_items.append(dict(true_type="C0_lexical_monosemantic", meta=dict(token=w), examples=exs))
    # 6 C2b artificial 15:5 mixed traps (15 from neuron A, 5 from unrelated neuron B)
    for k_i in range(6):
        na = pre_neurons[k_i]
        nb = pre_neurons[15 - k_i]
        ea = [make_snippet(tok, fit_chunks, n, t, before=96, after=4) for n, t in fit_top_examples[na][:15]]
        eb = [make_snippet(tok, fit_chunks, n, t, before=96, after=4) for n, t in fit_top_examples[nb][:5]]
        mixed = ea + eb
        rng.shuffle(mixed)
        audit_items.append(dict(true_type="C2b_mixed_15_5", meta=dict(neuron_a=na, neuron_b=nb), examples=mixed))
    # 4 C4 random-init controls
    for r_i in range(4):
        s_r = a_rand[:, :, r_i]
        valid = np.ones_like(s_r, dtype=bool)
        valid[:, :16] = False
        picks_r = pick_positions(s_r, valid, k=20, per_chunk=2)
        exs = [make_snippet(tok, fit_chunks, n, t, before=96, after=4) for n, t in picks_r]
        audit_items.append(dict(true_type="C4_random_init", meta=dict(rand_unit=r_i), examples=exs))

    perm_a = rng.permutation(len(audit_items))
    blind_audit = []
    secret_audit = {}
    for bi, orig_i in enumerate(perm_a):
        bid = f"B{bi + 1:02d}"
        it = audit_items[orig_i]
        blind_audit.append(dict(packet_id=bid, examples=it["examples"]))
        secret_audit[bid] = dict(true_type=it["true_type"], meta=it["meta"])

    save_json(LLM_V2_CTRL / "v2_blind_audit.json", dict(note="Blinded inneratom-style audit packets (NO activations, NO labels, NO neuron IDs). Total 30 packets.", packets=blind_audit))
    save_json(LLM_V2_CTRL / "_secret_audit_key.json", secret_audit)

    # ---------- Claude v1 Cross-Audit Packets (exact same texts as v1 04_packets.json, blinded!) ----------
    v1_pack_path = ROOT / "llm_cache" / "04_packets.json"
    if v1_pack_path.exists():
        v1_pack = json.loads(v1_pack_path.read_text())
        v1_neurons = sorted(v1_pack["pole"].keys(), key=lambda x: int(x))[:12]  # first 12 neurons from v1
        cross_raw = []
        for vn in v1_neurons:
            exs = [e["text"].split("»")[0] + "»" for e in v1_pack["pole"][vn] if e["kind"] == "강"][:12]
            cross_raw.append(dict(v1_neuron=int(vn), kind="pole", examples=exs))
        perm_c = rng.permutation(len(cross_raw))
        blind_cross = []
        secret_cross = {}
        for ci, orig_i in enumerate(perm_c):
            cid = f"V{ci + 1:02d}"
            blind_cross.append(dict(packet_id=cid, examples=cross_raw[orig_i]["examples"]))
            secret_cross[cid] = dict(v1_neuron=cross_raw[orig_i]["v1_neuron"], kind=cross_raw[orig_i]["kind"])
        save_json(LLM_V2_CTRL / "v2_blind_v1cross.json", dict(note="Exact strong-12 examples from Claude v1 04_packets.json (blinded for Gemini cross-family audit).", packets=blind_cross))
        save_json(LLM_V2_CTRL / "_secret_v1cross_key.json", secret_cross)

    # ---------- TASK D: Heldout Evaluation Windows (4 bands x 12 neurons x 4 items = 192 items) ----------
    eval_items_blind = []
    secret_eval_items = {}
    iid = 0
    for neu in pre_neurons[:12]:
        pv = pv_map[neu]
        strong_toks = {int(fit_chunks[n, t]) for n, t in fit_top_examples[neu][:12]}
        s_t = pv["sign"] * a_test[:, :, neu].astype(np.float32)
        valid = np.ones_like(s_t, dtype=bool)
        valid[:, :16] = False
        same_tok = np.isin(test_chunks.numpy(), list(strong_toks))
        masks = {
            "강": valid & (s_t >= pv["thr"]["p99.9"]),
            "중": valid & (s_t >= pv["thr"]["p99"]) & (s_t < pv["thr"]["p99.9"]),
            "아슬아슬": valid & (s_t < pv["thr"]["p90"]) & same_tok,
            "먼": valid & (s_t < pv["thr"]["p90"]) & (~same_tok),
        }
        erng = np.random.default_rng(700 + neu)
        for band, m in masks.items():
            picks = pick_positions(s_t, m, k=4, per_chunk=1, rng=erng)
            for n, t in picks:
                iid += 1
                item_id = f"I{iid:03d}"
                act_val = float(a_test[n, t, neu])
                s_val = float(s_t[n, t])
                lvl = int(np.clip(np.floor(10.0 * s_val / max(pv["top"], 1e-8)), 0, 9))
                eval_items_blind.append(dict(
                    id=item_id,
                    neuron_slot=f"N{pre_neurons.index(neu) + 1:02d}",
                    text=make_snippet(tok, test_chunks, n, t, before=120, after=0),
                ))
                secret_eval_items[item_id] = dict(
                    neuron=neu,
                    band=band,
                    chunk_n=int(n),
                    pos_t=int(t),
                    raw_act=act_val,
                    signed_act=s_val,
                    true_level=lvl,
                )

    # Shuffle items so band order is completely hidden
    rng.shuffle(eval_items_blind)
    save_json(LLM_V2_DESC / "v2_eval_items_blind.json", dict(note="Heldout test items (band/activation hidden). Grouped by neuron_slot N01..N12.", items=eval_items_blind))
    save_json(LLM_V2_DESC / "_secret_eval_items.json", secret_eval_items)

    # Also save test_chunks token ids for fast forward-pass KL recovery R later!
    torch.save(dict(fit_chunks=fit_chunks, test_chunks=test_chunks, layer=layer, pre_neurons=pre_neurons, pv_map=pv_map), ROOT / "cache" / "book4_qwen3_4b_meta.pt")

    print(f"\nDone in {time.time() - t0:.1f}s!")
    print(f"  short packets: {len(blind_short)}, long packets: {len(blind_long)}")
    print(f"  audit packets: {len(blind_audit)} (real=12, retest=4, C0=4, C2b=6, C4=4)")
    print(f"  eval items   : {len(eval_items_blind)}")


if __name__ == "__main__":
    main()
