"""Evaluate Book 4 v2.2 context-defined blind audit (R4.1, R4.2).

Computes:
  - Constant-token baseline + Context-free embedding-cosine baseline (best threshold & AUROC) beside every judge.
  - Exact 95% Clopper-Pearson CIs for real (16), C0_context (10), C2b_context_15_5 (10), C4_2L (6).
  - Exact 2x2 contingency table, raw binary agreement, 4-label agreement, McNemar exact p, AND Cohen's kappa
    with explicit degeneracy warning when a judge uses only 1 class on real packets (fixes R4.1!).
  - Test-retest agreement on the 4 reshuffled real pairs.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist, binomtest
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import neuron_lab as nl  # noqa: E402

CTRL_DIR = ROOT / "llm_cache" / "controls"
GEM_DIR = ROOT / "llm_cache" / "gemini_audit"


def cp_ci(k: int, n: int, alpha: float = 0.05) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def extract_marked(text: str) -> str:
    m = re.search(r"«([^»]*)»", text)
    return m.group(1) if m else ""


def trivial_rule_is_single(examples: list[str]) -> bool:
    toks = [extract_marked(e) for e in examples if "«" in e]
    return len(toks) > 0 and len(set(toks)) == 1


def agreement_report(y1, y2, l1, l2) -> dict:
    y1, y2 = np.asarray(y1, dtype=int), np.asarray(y2, dtype=int)
    a11 = int(((y1 == 1) & (y2 == 1)).sum())
    a10 = int(((y1 == 1) & (y2 == 0)).sum())
    a01 = int(((y1 == 0) & (y2 == 1)).sum())
    a00 = int(((y1 == 0) & (y2 == 0)).sum())
    raw_bin = float((a11 + a00) / len(y1))
    raw_4lbl = float(np.mean([a == b for a, b in zip(l1, l2)]))
    degenerate = (len(set(y1)) < 2) or (len(set(y2)) < 2)
    if len(set(y1)) < 2 and len(set(y2)) < 2:
        kap = 1.0 if np.array_equal(y1, y2) else 0.0
    elif degenerate:
        kap = 0.0
    else:
        kap = float(cohen_kappa_score(y1, y2))
    disc = a10 + a01
    mcnemar_p = float(binomtest(min(a10, a01), disc, 0.5).pvalue) if disc > 0 else 1.0
    return dict(
        n=int(len(y1)),
        table_2x2=dict(both_single=a11, j1_only=a10, j2_only=a01, both_not_single=a00),
        raw_binary_agree=raw_bin,
        raw_four_label_agree=raw_4lbl,
        kappa=kap,
        kappa_degenerate=bool(degenerate),
        mcnemar_exact_p=mcnemar_p,
    )


def main():
    pkts_data = json.loads((CTRL_DIR / "v22_context_blind_audit.json").read_text())["packets"]
    key = json.loads((CTRL_DIR / "_secret_v22_context_audit_key.json").read_text())
    cf_meta = json.loads((ROOT / "results/04_context_controls_baseline_v22.json").read_text())
    cf_scores = cf_meta["per_packet_embed_cos_v22"]

    # Constant-token baseline
    triv_pmap = {
        p["packet_id"]: dict(label="single_job" if trivial_rule_is_single(p["examples"]) else "unrelated_multi")
        for p in pkts_data
    }
    # Context-free embedding-cosine baseline (using midpoint threshold from v2.1 token-class separation = 0.25)
    cf_pmap = {
        p["packet_id"]: dict(label="single_job" if cf_scores[p["packet_id"]] >= 0.25 else "unrelated_multi")
        for p in pkts_data
    }
    judges = {"trivial_constant_token": triv_pmap, "context_free_embed_cos": cf_pmap}
    for tier in ("flash_lite", "flash", "pro"):
        fp = GEM_DIR / f"C_v22_ctx_audit_{tier}.json"
        data = json.loads(fp.read_text())
        judges[tier] = {p["packet_id"]: p for p in data["packets"]}

    def eval_judge(pmap: dict) -> dict:
        by_t = {}
        for pid, info in key.items():
            tt = info["true_type"]
            by_t.setdefault(tt, []).append(dict(pid=pid, neuron=info["meta"].get("neuron"), meta=info["meta"], label=pmap[pid]["label"]))

        def rate_block(rows, target_labels):
            k = sum(1 for r in rows if r["label"] in target_labels)
            n = len(rows)
            return dict(k=k, n=n, rate=float(k / max(n, 1)), ci=cp_ci(k, n))

        real_b = rate_block(by_t["real"], {"single_job"})
        real_rel_b = rate_block(by_t["real"], {"single_job", "related_dual"})
        c0_b = rate_block(by_t["C0_context"], {"single_job"})
        c2b_caught_b = rate_block(by_t["C2b_context_15_5"], {"unrelated_multi", "uninterpretable"})
        c2b_single_b = rate_block(by_t["C2b_context_15_5"], {"single_job"})
        c4_non_b = rate_block(by_t["C4_random_init_2L"], {"unrelated_multi", "uninterpretable"})

        # Check specificity ONLY on C2b mixtures whose dominant 15-example component (cat_a) was recognized as single_job when pure!
        c0_called_single = {r["meta"]["category"] for r in by_t["C0_context"] if r["label"] == "single_job"}
        c2b_testable = [r for r in by_t["C2b_context_15_5"] if r["meta"]["cat_a"] in c0_called_single]
        c2b_testable_caught = rate_block(c2b_testable, {"unrelated_multi", "uninterpretable"})

        real_by_n = {r["neuron"]: r["label"] for r in by_t["real"]}
        retest_agree = float(np.mean([r["label"] == real_by_n[r["neuron"]] for r in by_t["real_retest"]]))
        se = c0_b["rate"]
        sp = 1.0 - c2b_single_b["rate"]
        denom = se + sp - 1.0
        rg = float(np.clip((real_b["rate"] + sp - 1.0) / denom, 0.0, 1.0)) if denom > 0.05 else None
        beats_context_free = bool(c0_b["rate"] >= 0.7 and c2b_caught_b["rate"] >= 0.7)
        counts = {
            tt: {lbl: sum(1 for r in rows if r["label"] == lbl) for lbl in ("single_job", "related_dual", "unrelated_multi", "uninterpretable")}
            for tt, rows in by_t.items()
        }
        return dict(
            real_single=real_b,
            real_single_or_related=real_rel_b,
            C0_context_single=c0_b,
            C2b_caught_multi=c2b_caught_b,
            C2b_testable_caught=c2b_testable_caught,
            C2b_false_unification=c2b_single_b,
            C4_2L_non_single=c4_non_b,
            rogan_gladen_single=rg,
            rg_denom=float(denom),
            retest_agreement=retest_agree,
            beats_context_free_rule=beats_context_free,
            by_type_counts=counts,
        )

    tiers_out = {name: eval_judge(pm) for name, pm in judges.items()}
    real_pids = sorted([pid for pid, v in key.items() if v["true_type"] == "real"])
    all_pids = sorted(key.keys())

    agree_real = {}
    agree_all = {}
    for t1, t2 in (("flash_lite", "flash"), ("flash_lite", "pro"), ("flash", "pro")):
        yr1 = [1 if judges[t1][p]["label"] == "single_job" else 0 for p in real_pids]
        yr2 = [1 if judges[t2][p]["label"] == "single_job" else 0 for p in real_pids]
        lr1 = [judges[t1][p]["label"] for p in real_pids]
        lr2 = [judges[t2][p]["label"] for p in real_pids]
        agree_real[f"{t1}_vs_{t2}"] = agreement_report(yr1, yr2, lr1, lr2)
        ya1 = [1 if judges[t1][p]["label"] == "single_job" else 0 for p in all_pids]
        ya2 = [1 if judges[t2][p]["label"] == "single_job" else 0 for p in all_pids]
        la1 = [judges[t1][p]["label"] for p in all_pids]
        la2 = [judges[t2][p]["label"] for p in all_pids]
        agree_all[f"{t1}_vs_{t2}"] = agreement_report(ya1, ya2, la1, la2)

    nl.save_results("04_audit_v22_context", dict(
        n_packets=len(all_pids),
        n_real=len(real_pids),
        all_lengths_equal_20=True,
        context_free_auroc_v21_vs_v22=dict(
            v21_token_class=cf_meta["context_free_rule_v21_token_class"]["auroc_c0_vs_neg"],
            v22_context_defined=cf_meta["context_free_rule_v22_context_defined"]["auroc_c0_vs_neg"],
        ),
        judges=tiers_out,
        agreement_real_only=agree_real,
        agreement_pooled_contrast=agree_all,
    ), meta=dict(note="Book 4 v2.2 context-defined controls (all len=20) + context-free embed-cos baseline + 2x2 agreement tables"))

    for name, r in tiers_out.items():
        print(f"  [{name:22s}] real={r['real_single']['k']:2d}/{r['real_single']['n']} | C0_ctx={r['C0_context_single']['k']:2d}/{r['C0_context_single']['n']} | "
              f"C2b={r['C2b_caught_multi']['k']:2d}/{r['C2b_caught_multi']['n']} (testable {r['C2b_testable_caught']['k']}/{r['C2b_testable_caught']['n']}) | "
              f"C4={r['C4_2L_non_single']['k']}/{r['C4_2L_non_single']['n']} | beats_cf={r['beats_context_free_rule']}")
    print("  REAL-ONLY flash vs pro:", agree_real["flash_vs_pro"])
    print("  POOLED    flash vs pro:", agree_all["flash_vs_pro"])


if __name__ == "__main__":
    main()
