"""Book 4 v2.1 Audit Control Rebuild & Statistical Rigor (F4.1, F4.3, F4.4, F4.6).

1. Rebuilds Task C blind audit (`v21_blind_audit.json`, 44 packets):
   - 16 real (`Qwen3-4B` L18 pre-registered neurons)
   - 4 real_retest (reshuffled copies of first 4 real)
   - 8 functional-varied C0 controls (diverse marked tokens sharing ONE syntactic/semantic function,
     so trivial constant-token rule scores 0/8!)
   - 10 entropy-matched C2b 15:5 mixed traps (paired by similar token-diversity / entropy)
   - 6 contextual random-init 2-layer Transformer C4 controls (freshly initialized Qwen3ForCausalLM tiny config,
     NOT raw layer-0 embeddings!)
2. Computes trivial constant-token rule baseline on BOTH old v2 audit and new v2.1 audit.
3. Computes exact stats for Book 4 v2:
   - short_48 vs long_240: Fisher exact p, per-neuron diff [95% CI], Wilcoxon p (F4.4)
   - V01..V12 cross-family kappa: 95% bootstrap CIs (F4.6)
   - Exact Clopper-Pearson 95% CIs for small binomial rates.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import pandas as pd
import torch
from scipy.stats import beta as beta_dist, fisher_exact, wilcoxon
from sklearn.metrics import cohen_kappa_score
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import neuron_lab as nl  # noqa: E402

CTRL_DIR = ROOT / "llm_cache" / "controls"
CTRL_DIR.mkdir(parents=True, exist_ok=True)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def extract_marked(text: str) -> str:
    m = re.search(r"«([^»]*)»", text)
    return m.group(1) if m else ""


def token_entropy(examples: list[str]) -> float:
    toks = [extract_marked(e) for e in examples]
    cnt = Counter(toks)
    n = sum(cnt.values())
    if n == 0:
        return 0.0
    ps = np.array(list(cnt.values()), dtype=float) / n
    return float(-(ps * np.log2(ps + 1e-12)).sum())


def trivial_constant_token_rule(examples: list[str]) -> bool:
    """Single iff ALL 20 marked tokens are identical (the exact rule that aced v2's old controls!)."""
    toks = [extract_marked(e) for e in examples if "«" in e]
    return len(toks) > 0 and len(set(toks)) == 1


def make_snippet(tok, chunks: torch.Tensor, n: int, t: int, before: int = 96, after: int = 4) -> str:
    lo = max(0, t - before)
    hi = min(chunks.shape[1], t + 1 + after)
    left = tok.decode(chunks[n, lo:t].tolist(), skip_special_tokens=True)
    mid = tok.decode([int(chunks[n, t].item())], skip_special_tokens=True)
    right = tok.decode(chunks[n, t + 1:hi].tolist(), skip_special_tokens=True)
    return f"{left}«{mid}»{right}".strip()


def bootstrap_kappa_ci(y1, y2, n_boot: int = 4000, seed: int = 0) -> dict:
    y1, y2 = np.asarray(y1), np.asarray(y2)
    pt = float(cohen_kappa_score(y1, y2)) if (len(set(y1)) > 1 or len(set(y2)) > 1) else (1.0 if np.array_equal(y1, y2) else 0.0)
    rng = np.random.default_rng(seed)
    vs = []
    for _ in range(n_boot):
        ii = rng.integers(0, len(y1), len(y1))
        a, b = y1[ii], y2[ii]
        if len(set(a)) < 2 and len(set(b)) < 2:
            vs.append(1.0 if np.array_equal(a, b) else 0.0)
        elif len(set(a)) < 2 or len(set(b)) < 2:
            vs.append(0.0)
        else:
            vs.append(float(cohen_kappa_score(a, b)))
    return dict(kappa=pt, ci=[float(x) for x in np.percentile(vs, [2.5, 97.5])])


def build_functional_c0(tok, fit_chunks: torch.Tensor, rng: np.random.Generator) -> list[dict]:
    """8 functional-varied C0 packets: varied surface tokens sharing ONE clear linguistic/semantic job."""
    specs = [
        ("months", {" January", " February", " March", " April", " May", " June", " July", " August", " September", " October", " November", " December"}),
        ("us_states", {" California", " Texas", " Ohio", " Florida", " Oregon", " Virginia", " Maine", " Georgia", " Michigan", " Nevada", " Colorado", " Arizona", " Indiana", " Iowa", " Kansas", " Utah"}),
        ("countries", {" France", " Germany", " Japan", " Canada", " Brazil", " Spain", " Italy", " Poland", " Sweden", " Norway", " Mexico", " Egypt", " Greece", " India", " Australia", " Russia"}),
        ("cardinal_words", {" two", " three", " four", " five", " six", " seven", " eight", " nine", " ten", " twelve", " twenty", " thirty"}),
        ("ordinals", {" first", " second", " third", " fourth", " fifth", " sixth", " seventh", " eighth", " ninth", " tenth"}),
        ("units", {" miles", " km", " meters", " feet", " pounds", " acres", " hours", " minutes", " percent", " degrees", " inches", " yards"}),
        ("compass", {" north", " south", " east", " west", " northern", " southern", " eastern", " western", " northeast", " northwest", " southeast", " southwest"}),
        ("pronouns_subj", {" He", " She", " They", " We", " It", " There"}),
    ]
    packets = []
    # Map token string -> id
    for name, word_set in specs:
        id_to_w = {}
        for w in word_set:
            ids = tok.encode(w, add_special_tokens=False)
            if len(ids) == 1:
                id_to_w[ids[0]] = w
        tids = set(id_to_w.keys())
        # Collect candidate locations across fit_chunks (pos >= 16)
        by_word = {w: [] for w in id_to_w.values()}
        arr = fit_chunks[:, 16:].numpy()
        for tid, w in id_to_w.items():
            locs = np.argwhere(arr == tid)
            if len(locs):
                rng.shuffle(locs)
                by_word[w] = [(int(r[0]), int(r[1] + 16)) for r in locs[:8]]
        # Round-robin pick 20 examples so tokens are maximally varied (trivial rule scores 0/8!)
        picks = []
        used_chunks = set()
        ws = [w for w, l in by_word.items() if l]
        idx_map = {w: 0 for w in ws}
        guard = 0
        while len(picks) < 20 and guard < 500:
            guard += 1
            for w in ws:
                if len(picks) >= 20:
                    break
                while idx_map[w] < len(by_word[w]):
                    n, t = by_word[w][idx_map[w]]
                    idx_map[w] += 1
                    if n not in used_chunks or guard > 200:
                        picks.append((n, t))
                        used_chunks.add(n)
                        break
        exs = [make_snippet(tok, fit_chunks, n, t, before=72, after=4) for n, t in picks[:20]]
        packets.append(dict(true_type="C0_functional_varied", meta=dict(category=name, n_unique_tokens=len({extract_marked(e) for e in exs})), examples=exs))
        print(f"    C0 {name:14s}: {len(exs)} exs, unique={packets[-1]['meta']['n_unique_tokens']}, entropy={token_entropy(exs):.2f}", flush=True)
    return packets


def local_snap(model_id: str) -> str:
    d = Path.home() / ".cache/huggingface/hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    snaps = sorted(d.iterdir())
    assert snaps, f"No snapshot found for {model_id} in {d}"
    return str(snaps[-1])


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261222)
    smap = json.loads((ROOT / "llm_cache/descriptions/_secret_map.json").read_text())
    pre_neurons = smap["pre_neurons"]
    meta_pt = torch.load(ROOT / "cache/book4_qwen3_4b_meta.pt", weights_only=False)
    tok = AutoTokenizer.from_pretrained(local_snap("Qwen/Qwen3-4B"))
    # Reconstruct fit_chunks from cached wikitext103_validation.parquet
    df = pd.read_parquet(ROOT / "cache/wikitext103_validation.parquet")
    texts = [t for t in df["text"].tolist() if isinstance(t, str) and len(t.strip()) > 30]
    ids = tok("\n\n".join(texts[:800]), return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n_fit = min(64, len(ids) // 256)
    fit_chunks = ids[:n_fit * 256].reshape(n_fit, 256).contiguous()

    # Load real Qwen3-4B L18 activations on fit_chunks (cached fast GPU pass)
    print("Extracting Qwen3-4B L18 activations on fit_chunks (64x256)...", flush=True)
    model, _ = nl.load_model(local_snap("Qwen/Qwen3-4B"), revision=None, dtype=torch.bfloat16)
    dev = next(model.parameters()).device
    a_fit = np.zeros((n_fit, 256, len(pre_neurons)), dtype=np.float32)
    neu_t = torch.tensor(pre_neurons, dtype=torch.long, device=dev)
    with torch.inference_mode():
        for s in range(0, n_fit, 8):
            x = fit_chunks[s:s + 8].to(dev)
            cap = {}
            h = nl.layers(model)[18].mlp.down_proj.register_forward_pre_hook(
                lambda m, inp: cap.__setitem__("a", inp[0][:, :, neu_t].float().cpu().numpy())
            )
            try:
                model(x)
            finally:
                h.remove()
            a_fit[s:s + 8] = cap["a"]
    del model
    torch.cuda.empty_cache()

    # Build top-20 snippets for each of the 16 pre_neurons using their saved pole sign
    pv_by_n = {v["neuron"]: v for v in smap["mapping"].values()}
    real_exs = {}
    real_ents = {}
    for idx, neu in enumerate(pre_neurons):
        sgn = pv_by_n[neu]["sign"]
        grid = sgn * a_fit[:, :, idx]
        grid[:, :16] = -1e9
        # Pick top 20 with max 2 per chunk
        flat_idx = np.argsort(-grid.ravel())
        picks, cnt_c = [], Counter()
        for fi in flat_idx:
            n, t = divmod(int(fi), 256)
            if cnt_c[n] >= 2:
                continue
            picks.append((n, t))
            cnt_c[n] += 1
            if len(picks) >= 20:
                break
        exs = [make_snippet(tok, fit_chunks, n, t, before=72, after=4) for n, t in picks]
        real_exs[neu] = exs
        real_ents[neu] = token_entropy(exs)

    # Real contextual random-init 2-layer Qwen3ForCausalLM for C4 (NOT raw layer-0 embeddings!)
    print("Building contextual 2-layer random-init Qwen3ForCausalLM C4 controls...", flush=True)
    torch.manual_seed(2026)
    rcfg = Qwen3Config(
        vocab_size=tok.vocab_size,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
    )
    rmodel = Qwen3ForCausalLM(rcfg).to(device=dev, dtype=torch.float32).eval()
    c4_units = [0, 7, 19, 42, 113, 255]
    a_c4 = np.zeros((n_fit, 256, len(c4_units)), dtype=np.float32)
    ut = torch.tensor(c4_units, dtype=torch.long, device=dev)
    with torch.inference_mode():
        for s in range(0, n_fit, 8):
            x = fit_chunks[s:s + 8].clamp(max=rcfg.vocab_size - 1).to(dev)
            cap = {}
            h = rmodel.model.layers[1].mlp.down_proj.register_forward_pre_hook(
                lambda m, inp: cap.__setitem__("a", inp[0][:, :, ut].float().cpu().numpy())
            )
            try:
                rmodel(x)
            finally:
                h.remove()
            a_c4[s:s + 8] = cap["a"]
    del rmodel
    torch.cuda.empty_cache()

    audit_items = []
    # 16 real
    for neu in pre_neurons:
        audit_items.append(dict(true_type="real", meta=dict(neuron=neu, entropy=round(real_ents[neu], 3)), examples=real_exs[neu]))
    # 4 retest
    for neu in pre_neurons[:4]:
        exs_c = list(real_exs[neu])
        rng.shuffle(exs_c)
        audit_items.append(dict(true_type="real_retest", meta=dict(neuron=neu), examples=exs_c))
    # 8 functional-varied C0
    audit_items.extend(build_functional_c0(tok, fit_chunks, rng))
    # 10 entropy-matched C2b 15:5 mixed traps (pair each neuron with closest-entropy unrelated neuron!)
    for i in range(10):
        na = pre_neurons[i]
        cands = sorted([nb for nb in pre_neurons if nb != na], key=lambda nb: abs(real_ents[nb] - real_ents[na]))
        nb = cands[0] if i % 2 == 0 else cands[min(1, len(cands) - 1)]
        mix = list(real_exs[na][:15]) + list(real_exs[nb][:5])
        rng.shuffle(mix)
        audit_items.append(dict(true_type="C2b_mixed_15_5", meta=dict(neuron_a=na, neuron_b=nb, ent_a=round(real_ents[na], 3), ent_b=round(real_ents[nb], 3), ent_mix=round(token_entropy(mix), 3)), examples=mix))
    # 6 contextual random-init C4
    for j, u in enumerate(c4_units):
        grid = a_c4[:, :, j]
        grid[:, :16] = -1e9
        flat_idx = np.argsort(-grid.ravel())
        picks, cnt_c = [], Counter()
        for fi in flat_idx:
            n, t = divmod(int(fi), 256)
            if cnt_c[n] >= 2:
                continue
            picks.append((n, t))
            cnt_c[n] += 1
            if len(picks) >= 20:
                break
        exs = [make_snippet(tok, fit_chunks, n, t, before=72, after=4) for n, t in picks]
        audit_items.append(dict(true_type="C4_random_init_2L", meta=dict(rand_unit=u, entropy=round(token_entropy(exs), 3)), examples=exs))

    perm = rng.permutation(len(audit_items))
    blind_packets = []
    secret_key = {}
    for bi, orig in enumerate(perm):
        pid = f"P{bi + 1:02d}"
        blind_packets.append(dict(packet_id=pid, examples=audit_items[orig]["examples"]))
        secret_key[pid] = dict(true_type=audit_items[orig]["true_type"], meta=audit_items[orig]["meta"])

    (CTRL_DIR / "v21_blind_audit.json").write_text(json.dumps(dict(
        note="Blinded v2.1 audit suite (44 packets: 16 real, 4 retest, 8 functional-varied C0, 10 entropy-matched C2b, 6 2-layer random-init C4). ZERO IDs/activations.",
        packets=blind_packets,
    ), ensure_ascii=False, indent=1))
    (CTRL_DIR / "_secret_v21_audit_key.json").write_text(json.dumps(secret_key, ensure_ascii=False, indent=1))

    # Trivial rule audit on OLD v2 packets + NEW v2.1 packets
    def score_trivial(packets_list, key_map):
        by_t = {}
        for p in packets_list:
            tt = key_map[p["packet_id"]]["true_type"]
            pred = trivial_constant_token_rule(p["examples"])
            by_t.setdefault(tt, []).append(pred)
        return {k: dict(n_single=int(sum(v)), n=len(v), rate=float(np.mean(v))) for k, v in by_t.items()}

    old_pkts = json.loads((CTRL_DIR / "v2_blind_audit.json").read_text())["packets"]
    old_key = json.loads((CTRL_DIR / "_secret_audit_key.json").read_text())
    triv_old = score_trivial(old_pkts, old_key)
    triv_new = score_trivial(blind_packets, secret_key)

    # Exact stats on OLD v2 commitments (F4.4) + OLD real-only kappa (F4.3) + V01..V12 kappa CIs (F4.6)
    r4 = json.loads((ROOT / "results/04_descriptions_v2.json").read_text())
    cs, cl = r4["commitments"]["short_48"], r4["commitments"]["long_240"]
    _, p_pos = fisher_exact([[cl["pos_strong_count"], cl["pos_total"] - cl["pos_strong_count"]],
                             [cs["pos_strong_count"], cs["pos_total"] - cs["pos_strong_count"]]])
    _, p_nm = fisher_exact([[cl["nm_strong_count"], cl["nm_total"] - cl["nm_strong_count"]],
                            [cs["nm_strong_count"], cs["nm_total"] - cs["nm_strong_count"]]])
    s_by_n = {u["neuron"]: u for u in cs["per_unit"]}
    l_by_n = {u["neuron"]: u for u in cl["per_unit"]}
    neus = sorted(s_by_n.keys())
    d_pos = np.array([l_by_n[n]["pos_strong_rate"] - s_by_n[n]["pos_strong_rate"] for n in neus])
    d_nm = np.array([l_by_n[n]["nm_strong_rate"] - s_by_n[n]["nm_strong_rate"] for n in neus])
    w_pos_p = float(wilcoxon(d_pos).pvalue) if np.any(d_pos != 0) else 1.0
    w_nm_p = float(wilcoxon(d_nm).pvalue) if np.any(d_nm != 0) else 1.0
    rng_b = np.random.default_rng(0)
    b_dp = d_pos[rng_b.integers(0, len(d_pos), (4000, len(d_pos)))].mean(1)
    b_dn = d_nm[rng_b.integers(0, len(d_nm), (4000, len(d_nm)))].mean(1)

    # Real-only kappa on old v2 (F4.3)
    real_bids = sorted([b for b, v in old_key.items() if v["true_type"] == "real"])
    old_preds = {t: {p["packet_id"]: p for p in json.loads((ROOT / f"llm_cache/gemini_audit/C_audit_{t}.json").read_text())["packets"]} for t in ("flash_lite", "flash", "pro")}
    y_fl = [1 if old_preds["flash"][b]["label"] == "single_job" else 0 for b in real_bids]
    y_pr = [1 if old_preds["pro"][b]["label"] == "single_job" else 0 for b in real_bids]
    real_4lbl_agree = float(np.mean([old_preds["flash"][b]["label"] == old_preds["pro"][b]["label"] for b in real_bids]))
    old_real_kappa = dict(n_real=len(real_bids), flash_vs_pro_kappa_real_only=bootstrap_kappa_ci(y_fl, y_pr), four_label_agree=real_4lbl_agree)

    # Cross-family V01..V12 kappa with 95% bootstrap CIs (F4.6)
    cross_key = json.loads((CTRL_DIR / "_secret_v1cross_key.json").read_text())
    v1_counts = json.loads((ROOT / "llm_cache/04_counts.json").read_text())
    v1_cids = sorted(cross_key.keys())
    v1_neus = [str(cross_key[c]["v1_neuron"]) for c in v1_cids]
    lsm = {f"claude_{j}": [1 if v1_counts[j][n]["pole"] == 1 else 0 for n in v1_neus] for j in ("A", "B", "C")}
    for t in ("flash", "pro"):
        gm = {p["packet_id"]: p for p in json.loads((ROOT / f"llm_cache/gemini_audit/C_v1cross_{t}.json").read_text())["packets"]}
        lsm[f"gemini_{t}"] = [1 if gm[c]["single_vs_multi"] == "single" else 0 for c in v1_cids]
    cross_ci = {}
    names = list(lsm.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            cross_ci[f"{names[i]}_vs_{names[j]}"] = bootstrap_kappa_ci(lsm[names[i]], lsm[names[j]])

    stats_out = dict(
        trivial_rule_old_v2=triv_old,
        trivial_rule_new_v21=triv_new,
        old_v2_real_only_kappa=old_real_kappa,
        old_v2_exact_cis={
            "real_0_of_12": clopper_pearson(0, 12),
            "real_1_of_12": clopper_pearson(1, 12),
            "C2b_6_of_6": clopper_pearson(6, 6),
            "C0_4_of_4": clopper_pearson(4, 4),
            "C4_4_of_4": clopper_pearson(4, 4),
        },
        short_vs_long_tests=dict(
            fisher_pos_p=float(p_pos),
            fisher_nm_p=float(p_nm),
            paired_pos_diff_mean=float(d_pos.mean()),
            paired_pos_diff_ci=[float(x) for x in np.percentile(b_dp, [2.5, 97.5])],
            paired_pos_wilcoxon_p=w_pos_p,
            paired_nm_diff_mean=float(d_nm.mean()),
            paired_nm_diff_ci=[float(x) for x in np.percentile(b_dn, [2.5, 97.5])],
            paired_nm_wilcoxon_p=w_nm_p,
        ),
        v1_cross_family_kappa_ci=cross_ci,
        elapsed_sec=round(time.time() - t0, 1),
    )
    nl.save_results("04_stats_v21_pre_audit", stats_out, meta=dict(note="Pre-audit stats + trivial-rule scores + rebuilt v2.1 blind audit metadata"))
    print("Trivial rule OLD v2 :", triv_old, flush=True)
    print("Trivial rule NEW v21:", triv_new, flush=True)
    print("Old real-only kappa :", old_real_kappa, flush=True)
    print("short vs long tests :", stats_out["short_vs_long_tests"], flush=True)
    print(f"Done in {stats_out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
