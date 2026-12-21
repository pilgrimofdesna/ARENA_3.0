"""Book ④ v2 Evaluation Script (local RTX 5070 Ti, Qwen3-4B, float32 KL).

Evaluates:
1. Hash-locked pre-committed 5+5 boundary sentences (short 48-tok vs long 240-tok):
   - Strong firing rate >= 30% of fit-split corpus max (`top`)
   - Win / tie / loss across 16 units
   - Aadit Agrawal 4-step quiet-case check (low activation on positives vs trigger-word-only false positives)
2. Unblinding inneratom Part 2 Audit Suite (real, real_retest, C0, C2b 15:5 trap, C4 random-init)
   across Gemini tiers (flash_lite, flash, pro):
   - Raw single-job rate, C2b false-unification error rate, Rogan-Gladen prevalence correction
   - Test-retest agreement, inter-tier Cohen's kappa
   - Direct Claude v1 (A/B/C) vs Gemini (flash/pro) cross-family kappa on identical V01..V12 packets!
3. Task D: 0-9 Isotonic Simulation (calibrated strictly on fit split!) + Downstream KL Recovery R (float32 KL):
   - Band-wise AUROC (강/중/아슬아슬/먼) for own vs rotated other-neuron description
   - Recovery R on high-activation band (강/중) vs near-miss & far penalty (Leo Gao critique)
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import neuron_lab as nl  # noqa: E402

GEMINI_DIR = ROOT / "llm_cache" / "gemini_audit"
COMM_PATH = ROOT / "llm_cache" / "commitments" / "v2_commitments_pre.json"
COMM_SHA = ROOT / "llm_cache" / "commitments" / "v2_commitments_pre.sha256"


def load_json(p: Path):
    return json.loads(p.read_text())


def find_marked_token_pos(tok, text: str) -> tuple[torch.Tensor, int] | None:
    """Locate token index inside «...» cleanly by tokenizing left + marked + right."""
    if "«" not in text or "»" not in text:
        return None
    left, rest = text.split("«", 1)
    mid, right = rest.split("»", 1)
    if not mid:
        return None
    # Tokenize prefix and prefix+mid to locate exact target token position
    l_ids = tok(left, add_special_tokens=False)["input_ids"]
    lm_ids = tok(left + mid, add_special_tokens=False)["input_ids"]
    full_ids = tok(left + mid + right, add_special_tokens=False)["input_ids"]
    if len(lm_ids) == 0:
        return None
    pos = min(len(lm_ids) - 1, len(full_ids) - 1)
    # Guard edge case where BPE merges across boundary
    if len(lm_ids) == len(l_ids):
        pos = max(0, len(l_ids) - 1)
    return torch.tensor([full_ids], dtype=torch.long), int(pos)


@torch.inference_mode()
def eval_commitments(model, tok, layer: int, secret_map: dict, comm_units: list[dict], label: str) -> dict:
    device = next(model.parameters()).device
    mlp = nl.layers(model)[layer].mlp
    per_unit = []
    tot_pos_strong, tot_pos = 0, 0
    tot_nm_strong, tot_nm = 0, 0
    wins, ties, losses = 0, 0, 0
    quiet_pos_examples = []
    fp_nm_examples = []

    for u in comm_units:
        uid = u["unit_id"]
        info = secret_map["mapping"][uid]
        neu, sign, top = info["neuron"], info["sign"], info["top"]
        thr30 = 0.30 * top

        def score_list(sents):
            vals = []
            for s in sents:
                parsed = find_marked_token_pos(tok, s)
                if parsed is None:
                    continue
                ids, pos = parsed
                cap = {}
                h = mlp.down_proj.register_forward_pre_hook(
                    lambda m, inp: cap.__setitem__("v", float(inp[0][0, pos, neu].float().item()))
                )
                try:
                    model(ids.to(device))
                finally:
                    h.remove()
                sv = sign * cap["v"]
                vals.append(dict(text=s[:180], signed_act=sv, ratio_of_top=sv / max(top, 1e-8), strong=bool(sv >= thr30)))
            return vals

        p_res = score_list(u["positives"])
        n_res = score_list(u["near_misses"])
        p_rate = float(np.mean([r["strong"] for r in p_res])) if p_res else 0.0
        n_rate = float(np.mean([r["strong"] for r in n_res])) if n_res else 0.0
        p_mean = float(np.mean([r["ratio_of_top"] for r in p_res])) if p_res else 0.0
        n_mean = float(np.mean([r["ratio_of_top"] for r in n_res])) if n_res else 0.0
        tot_pos_strong += sum(r["strong"] for r in p_res)
        tot_pos += len(p_res)
        tot_nm_strong += sum(r["strong"] for r in n_res)
        tot_nm += len(n_res)
        # Win/tie/loss by strong-firing rate (tiebreaker mean ratio only reported separately)
        if p_rate > n_rate:
            wins += 1
        elif p_rate < n_rate:
            losses += 1
        else:
            ties += 1
        for r in p_res:
            if not r["strong"] and len(quiet_pos_examples) < 5:
                quiet_pos_examples.append(dict(unit_id=uid, neuron=neu, ratio=round(r["ratio_of_top"], 3), text=r["text"]))
        for r in n_res:
            if r["strong"] and len(fp_nm_examples) < 5:
                fp_nm_examples.append(dict(unit_id=uid, neuron=neu, ratio=round(r["ratio_of_top"], 3), text=r["text"]))
        per_unit.append(dict(
            unit_id=uid,
            neuron=neu,
            pos_strong_rate=p_rate,
            nm_strong_rate=n_rate,
            pos_mean_ratio=p_mean,
            nm_mean_ratio=n_mean,
            n_pos=len(p_res),
            n_nm=len(n_res),
        ))

    return dict(
        label=label,
        n_units=len(per_unit),
        pos_strong_rate=float(tot_pos_strong / max(tot_pos, 1)),
        nm_strong_rate=float(tot_nm_strong / max(tot_nm, 1)),
        pos_strong_count=int(tot_pos_strong),
        pos_total=int(tot_pos),
        nm_strong_count=int(tot_nm_strong),
        nm_total=int(tot_nm),
        wins=wins,
        ties=ties,
        losses=losses,
        quiet_case_miss_rate=float(1.0 - tot_pos_strong / max(tot_pos, 1)),
        quiet_examples=quiet_pos_examples,
        false_positive_nm_examples=fp_nm_examples,
        per_unit=per_unit,
    )


def analyze_audit() -> dict:
    key = load_json(ROOT / "llm_cache/controls/_secret_audit_key.json")
    tiers = {}
    raw_preds = {}
    for tier in ("flash_lite", "flash", "pro"):
        data = load_json(GEMINI_DIR / f"C_audit_{tier}.json")
        pmap = {p["packet_id"]: p for p in data["packets"]}
        raw_preds[tier] = pmap

        by_type = {}
        for bid, info in key.items():
            tt = info["true_type"]
            pr = pmap[bid]
            by_type.setdefault(tt, []).append(dict(bid=bid, neuron=info["meta"].get("neuron"), label=pr["label"], n_roles=pr["n_roles"]))

        # Sensitivity (SE) = P(predict multi | C2b mixed)
        # Specificity (SP) = P(predict single_job | C0 lexical mono)
        c0 = by_type.get("C0_lexical_monosemantic", [])
        c2b = by_type.get("C2b_mixed_15_5", [])
        c4 = by_type.get("C4_random_init", [])
        real = by_type.get("real", [])
        retest = by_type.get("real_retest", [])

        se_c2b_multi = float(np.mean([r["label"] in ("unrelated_multi", "uninterpretable") for r in c2b])) if c2b else 0.0
        sp_c0_single = float(np.mean([r["label"] == "single_job" for r in c0])) if c0 else 0.0
        c4_uninterp_or_multi = float(np.mean([r["label"] in ("unrelated_multi", "uninterpretable") for r in c4])) if c4 else 0.0
        real_single_raw = float(np.mean([r["label"] == "single_job" for r in real])) if real else 0.0
        real_mono_or_rel = float(np.mean([r["label"] in ("single_job", "related_dual") for r in real])) if real else 0.0
        real_multi = float(np.mean([r["label"] == "unrelated_multi" for r in real])) if real else 0.0
        real_uninterp = float(np.mean([r["label"] == "uninterpretable" for r in real])) if real else 0.0

        # Rogan-Gladen correction for prevalence of TRUE single_job:
        # Apparent single prevalence P_app = real_single_raw
        # True single rate p_true = (P_app + Spec_single - 1) / (Sens_single + Spec_single - 1)
        # where Sens_single = P(pred single | C0) = sp_c0_single,
        #       Spec_single = P(pred non-single | C2b) = 1 - P(pred single | C2b)
        spec_single = 1.0 - float(np.mean([r["label"] == "single_job" for r in c2b]))
        denom = sp_c0_single + spec_single - 1.0
        rg = float(np.clip((real_single_raw + spec_single - 1.0) / denom, 0.0, 1.0)) if abs(denom) > 1e-6 else None

        # Test-retest agreement on the 4 reshuffled real pairs
        real_by_n = {r["neuron"]: r["label"] for r in real}
        retest_agree = float(np.mean([r["label"] == real_by_n[r["neuron"]] for r in retest if r["neuron"] in real_by_n])) if retest else None

        tiers[tier] = dict(
            real_single_raw=real_single_raw,
            real_mono_or_related=real_mono_or_rel,
            real_unrelated_multi=real_multi,
            real_uninterpretable=real_uninterp,
            C0_single_rate=sp_c0_single,
            C2b_caught_multi_rate=se_c2b_multi,
            C2b_false_unification_rate=float(np.mean([r["label"] == "single_job" for r in c2b])),
            C4_single_rate=float(np.mean([r["label"] == "single_job" for r in c4])),
            C4_non_single_rate=c4_uninterp_or_multi,
            rogan_gladen_single_rate=rg,
            retest_agreement=retest_agree,
            by_type_counts={k: {lbl: sum(1 for r in v if r["label"] == lbl) for lbl in ("single_job", "related_dual", "unrelated_multi", "uninterpretable")} for k, v in by_type.items()},
        )

    # Inter-tier Cohen's kappa (binary single_job vs non-single)
    bids = sorted(key.keys())
    kappas = {}
    for t1, t2 in (("flash_lite", "flash"), ("flash_lite", "pro"), ("flash", "pro")):
        y1 = [1 if raw_preds[t1][b]["label"] == "single_job" else 0 for b in bids]
        y2 = [1 if raw_preds[t2][b]["label"] == "single_job" else 0 for b in bids]
        kappas[f"{t1}_vs_{t2}"] = float(cohen_kappa_score(y1, y2)) if (len(set(y1)) > 1 or len(set(y2)) > 1) else 0.0

    # Cross-family audit: Gemini (flash/pro) vs Claude v1 (A/B/C) on identical V01..V12 packets!
    cross_key = load_json(ROOT / "llm_cache/controls/_secret_v1cross_key.json")
    v1_counts = load_json(ROOT / "llm_cache/04_counts.json")
    v1_cids = sorted(cross_key.keys())
    v1_neurons = [str(cross_key[c]["v1_neuron"]) for c in v1_cids]

    # Claude A, B, C single(1) vs multi(>1)
    labels_sm = {}
    for cl_j in ("A", "B", "C"):
        labels_sm[f"claude_{cl_j}"] = [1 if v1_counts[cl_j][n]["pole"] == 1 else 0 for n in v1_neurons]
    for gm_t in ("flash", "pro"):
        gdata = {p["packet_id"]: p for p in load_json(GEMINI_DIR / f"C_v1cross_{gm_t}.json")["packets"]}
        labels_sm[f"gemini_{gm_t}"] = [1 if gdata[c]["single_vs_multi"] == "single" else 0 for c in v1_cids]

    cross_summary = {k: dict(n_single=int(sum(v)), n_total=len(v)) for k, v in labels_sm.items()}
    cross_kappa = {}
    names = list(labels_sm.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            agree = float(np.mean(np.array(labels_sm[a]) == np.array(labels_sm[b])))
            kap = float(cohen_kappa_score(labels_sm[a], labels_sm[b])) if (len(set(labels_sm[a])) > 1 or len(set(labels_sm[b])) > 1) else 1.0
            cross_kappa[f"{a}_vs_{b}"] = dict(raw_agree=agree, kappa=kap)

    return dict(gemini_tiers=tiers, gemini_inter_tier_kappa=kappas, v1_cross_family_single_counts=cross_summary, v1_cross_family_kappa=cross_kappa)


@torch.inference_mode()
def eval_taskD_and_kl(model, secret_eval: dict, secret_map: dict, test_chunks: torch.Tensor, layer: int) -> dict:
    own_raw = {r["id"]: int(r["level"]) for r in load_json(GEMINI_DIR / "D_own_flash.json")["ratings"]}
    oth_raw = {r["id"]: int(r["level"]) for r in load_json(GEMINI_DIR / "D_other_flash.json")["ratings"]}

    bands = []
    y_true_lvl, p_own, p_oth = [], [], []
    ids_ord = sorted(secret_eval.keys())
    for iid in ids_ord:
        it = secret_eval[iid]
        bands.append(it["band"])
        y_true_lvl.append(it["true_level"])
        p_own.append(own_raw[iid])
        p_oth.append(oth_raw[iid])
    bands = np.array(bands)
    y_true_lvl = np.array(y_true_lvl, dtype=float)
    p_own = np.array(p_own, dtype=float)
    p_oth = np.array(p_oth, dtype=float)

    def band_auc(preds, b_pos, b_neg):
        m = np.isin(bands, [b_pos, b_neg])
        y = (bands[m] == b_pos).astype(int)
        if len(np.unique(y)) < 2:
            return float("nan")
        return float(roc_auc_score(y, preds[m]))

    scores = dict(
        own_rank_corr=float(spearmanr(y_true_lvl, p_own).statistic),
        oth_rank_corr=float(spearmanr(y_true_lvl, p_oth).statistic),
        own_auroc={
            "강/먼": band_auc(p_own, "강", "먼"),
            "중/먼": band_auc(p_own, "중", "먼"),
            "강/아슬아슬": band_auc(p_own, "강", "아슬아슬"),
            "중/아슬아슬": band_auc(p_own, "중", "아슬아슬"),
        },
        oth_auroc={
            "강/먼": band_auc(p_oth, "강", "먼"),
            "중/먼": band_auc(p_oth, "중", "먼"),
            "강/아슬아슬": band_auc(p_oth, "강", "아슬아슬"),
            "중/아슬아슬": band_auc(p_oth, "중", "아슬아슬"),
        },
    )

    # Fit monotonic isotonic map (level 0..9 -> signed_act) strictly on FIT-level grid using ONLY corpus top
    # Here we fit one IsotonicRegression per condition mapping predicted level -> fraction of top on a 50/50 split of units?
    # Better & leak-free: fit level -> midpoint ratio (level+0.5)/10 as base, AND compare isotonic fit strictly on fit-split (first 6 neurons -> eval on last 6 neurons!).
    # Build neuron-level map from pre_neurons
    pv_by_neu = {}
    for _, info in secret_map["mapping"].items():
        pv_by_neu[info["neuron"]] = info

    triples = []
    cond_zero, cond_ceil, cond_own, cond_oth = [], [], [], []
    # Fit isotonic ONLY on first 6 neurons (no leakage to last 6!)
    neus_all = sorted({secret_eval[i]["neuron"] for i in ids_ord})
    fit_neus = set(neus_all[:6])
    x_iso_o, y_iso_o = [], []
    for iid in ids_ord:
        it = secret_eval[iid]
        if it["neuron"] in fit_neus:
            top = pv_by_neu[it["neuron"]]["top"]
            x_iso_o.append(own_raw[iid])
            y_iso_o.append(max(0.0, it["signed_act"]) / max(top, 1e-8))
    iso = IsotonicRegression(y_min=0.0, y_max=1.5, out_of_bounds="clip").fit(x_iso_o, y_iso_o)

    eval_bands = []
    for iid in ids_ord:
        it = secret_eval[iid]
        if it["neuron"] in fit_neus:
            continue  # strictly heldout neurons for isotonic KL recovery!
        neu = it["neuron"]
        pv = pv_by_neu[neu]
        sign, top = pv["sign"], pv["top"]
        triples.append((neu, it["chunk_n"], it["pos_t"]))
        eval_bands.append(it["band"])
        cond_zero.append(0.0)
        cond_ceil.append(sign * (0.0 if it["true_level"] == 0 else (it["true_level"] + 0.5) * top / 10.0))
        cond_own.append(sign * float(iso.predict([own_raw[iid]])[0]) * top)
        cond_oth.append(sign * float(iso.predict([oth_raw[iid]])[0]) * top)

    eval_bands = np.array(eval_bands)
    rep = nl.replace_at(
        model,
        test_chunks,
        layer,
        triples,
        dict(zero=cond_zero, ceil=cond_ceil, own=cond_own, oth=cond_oth),
        window=4,
        batch_size=8,
    )

    def recovery(cond_name, band_mask):
        k_abl = float(rep["zero"]["kl_at"][band_mask].mean())
        k_cond = float(rep[cond_name]["kl_at"][band_mask].mean())
        return dict(kl_abl=k_abl, kl_cond=k_cond, R=float(1.0 - k_cond / max(k_abl, 1e-12)))

    m_high = np.isin(eval_bands, ["강", "중"])
    m_strong = eval_bands == "강"
    m_nm = eval_bands == "아슬아슬"
    m_far = eval_bands == "먼"
    m_all = np.ones(len(eval_bands), dtype=bool)
    kl_res = dict(
        n_heldout_items=int(len(eval_bands)),
        strong_band={c: recovery(c, m_strong) for c in ("ceil", "own", "oth")},
        high_band={c: recovery(c, m_high) for c in ("ceil", "own", "oth")},
        near_miss_damage={c: float(rep[c]["kl_at"][m_nm].mean()) for c in ("zero", "own", "oth")},
        far_damage={c: float(rep[c]["kl_at"][m_far].mean()) for c in ("zero", "own", "oth")},
        all_bands_weighted={c: recovery(c, m_all) for c in ("ceil", "own", "oth")},
    )
    return dict(simulation_scores=scores, kl_recovery_heldout_neurons=kl_res)


def main():
    t0 = time.time()
    # Verify hash lock BEFORE running ANY forward pass on pre-committed sentences!
    comm_text = COMM_PATH.read_text()
    sha_now = hashlib.sha256(comm_text.encode("utf-8")).hexdigest()
    sha_locked = COMM_SHA.read_text().strip().split()[0]
    assert sha_now == sha_locked, f"Hash mismatch! {sha_now} vs {sha_locked}"
    print("Verified pre-commitment SHA-256 hash lock:", sha_now[:16])

    comm = load_json(COMM_PATH)
    smap = load_json(ROOT / "llm_cache/descriptions/_secret_map.json")
    seval = load_json(ROOT / "llm_cache/descriptions/_secret_eval_items.json")
    meta_pt = torch.load(ROOT / "cache/book4_qwen3_4b_meta.pt", weights_only=False)
    test_chunks = meta_pt["test_chunks"]
    layer = smap["layer"]

    print("Loading Qwen/Qwen3-4B (bf16 weights on CUDA; float32 KL)...")
    model, tok = nl.load_model("Qwen/Qwen3-4B", revision=None, dtype=torch.bfloat16)

    print("Evaluating hash-locked 5+5 boundary sentences (short vs long)...")
    c_short = eval_commitments(model, tok, layer, smap, comm["short"], "short_48")
    c_long = eval_commitments(model, tok, layer, smap, comm["long"], "long_240")
    print(f"  short_48: pos={c_short['pos_strong_rate']*100:.1f}% vs nm={c_short['nm_strong_rate']*100:.1f}% | W/T/L={c_short['wins']}/{c_short['ties']}/{c_short['losses']}")
    print(f"  long_240: pos={c_long['pos_strong_rate']*100:.1f}% vs nm={c_long['nm_strong_rate']*100:.1f}% | W/T/L={c_long['wins']}/{c_long['ties']}/{c_long['losses']}")

    print("Analyzing inneratom C0/C2b/C4 blind audit + Claude v1 cross-family kappa...")
    audit = analyze_audit()
    for t, r in audit["gemini_tiers"].items():
        print(f"  [{t:10s}] real_single={r['real_single_raw']:.2f}, C0={r['C0_single_rate']:.2f}, C2b_caught={r['C2b_caught_multi_rate']:.2f}, C2b_false_uni={r['C2b_false_unification_rate']:.2f}, RG={r['rogan_gladen_single_rate']}, retest={r['retest_agreement']}")

    print("Evaluating Task D 0-9 simulation & Downstream KL recovery R (heldout neurons)...")
    td = eval_taskD_and_kl(model, seval, smap, test_chunks, layer)
    print("  Task D own AUROC:", {k: round(v, 3) for k, v in td["simulation_scores"]["own_auroc"].items()})
    print("  Task D oth AUROC:", {k: round(v, 3) for k, v in td["simulation_scores"]["oth_auroc"].items()})
    print("  KL R (strong):", {k: round(v["R"], 3) for k, v in td["kl_recovery_heldout_neurons"]["strong_band"].items()})
    print("  KL damage (near_miss):", {k: round(v, 6) for k, v in td["kl_recovery_heldout_neurons"]["near_miss_damage"].items()})

    meta = dict(
        fit_heldout_split=f"wikitext-103 validation ({smap['fit_hash']}) vs test ({smap['test_hash']}); isotonic fitted on 6 neurons, evaluated on 6 heldout neurons",
        precision="weights bf16, KL/scores computed in float32",
        moe_denominator="N/A (dense Qwen3-4B)",
        pre_selected_units=True,
        commitment_sha256=sha_now,
        elapsed_sec=round(time.time() - t0, 1),
        gpu=torch.cuda.get_device_name(0),
    )
    nl.save_results(
        "04_descriptions_v2",
        dict(
            model="Qwen/Qwen3-4B",
            layer=layer,
            pre_neurons=smap["pre_neurons"],
            commitments=dict(short_48=c_short, long_240=c_long),
            blind_audit=audit,
            taskD=td,
        ),
        meta=meta,
    )
    print(f"Saved results/04_descriptions_v2.json in {meta['elapsed_sec']}s")


if __name__ == "__main__":
    main()
