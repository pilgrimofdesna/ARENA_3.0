"""Evaluate Book 4 v2.2 context-defined blind audit (R4.1, R4.2 + Round-3 C4.1, C4.2, C4.3).

Computes (100% CPU):
  - Three surface/non-semantic baselines beside every LLM judge:
      1. `trivial_constant_token` (all 20 marked tokens identical)
      2. `context_free_embed_cos` (marked-token centered embedding cosine >= 0.25)
      3. `one_tok_neighbor`       (>=85% of snippets share the exact same immediate prev/next token/punct, C4.1)
  - Anti-repetition diagnostic (`n_unique == 20` share by packet type, C4.1).
  - Cross-suite batch-anchoring drift on the byte-for-byte identical 16 real packets (`v2.1` vs `v2.2`, C4.2).
  - Exact 95% Clopper-Pearson CIs, test-retest k/4 counts, 2x2 contingency tables, raw binary & 4-label agreement,
    McNemar exact p, AND exact Cohen's kappa handling `0/0` undefined (`p_e == 1`, both constant on same class)
    separately from degenerate `0.0` (`p_e < 1`, one constant margin, C4.3).
"""
from __future__ import annotations

from collections import Counter
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist, binomtest, rankdata
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import neuron_lab as nl  # noqa: E402

CTRL_DIR = ROOT / "llm_cache" / "controls"
GEM_DIR = ROOT / "llm_cache" / "gemini_audit"


def auc(y, s) -> float:
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def cp_ci(k: int, n: int, alpha: float = 0.05) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def extract_marked(text: str) -> str:
    m = re.search(r"«([^»]*)»", text)
    return m.group(1) if m else ""


def parse_neighbors(examples: list[str]) -> tuple[float, int]:
    """Return (1-token immediate neighbor max share, n_unique_lowercase_marked)."""
    prev1s, next1s, mids = [], [], []
    for ex in examples:
        m = re.search(r"^(.*?)«([^»]*)»(.*)$", ex, flags=re.S)
        assert m, ex
        left, mid, right = m.group(1), m.group(2), m.group(3)
        pt = re.findall(r"\w+|[^\w\s]", left)
        nt = re.findall(r"\w+|[^\w\s]", right)
        prev1s.append(pt[-1].lower() if pt else "<BOS>")
        next1s.append(nt[0].lower() if nt else "<EOS>")
        mids.append(mid.strip().lower())
    mp = Counter(prev1s).most_common(1)[0][1]
    mn = Counter(next1s).most_common(1)[0][1]
    return float(max(mp, mn) / max(len(examples), 1)), len(set(mids))


def trivial_rule_is_single(examples: list[str]) -> bool:
    toks = [extract_marked(e) for e in examples if "«" in e]
    return len(toks) > 0 and len(set(toks)) == 1


def agreement_report(y1, y2, l1, l2) -> dict:
    y1, y2 = np.asarray(y1, dtype=int), np.asarray(y2, dtype=int)
    n = len(y1)
    a11 = int(((y1 == 1) & (y2 == 1)).sum())
    a10 = int(((y1 == 1) & (y2 == 0)).sum())
    a01 = int(((y1 == 0) & (y2 == 1)).sum())
    a00 = int(((y1 == 0) & (y2 == 0)).sum())
    raw_bin = float((a11 + a00) / n)
    raw_4lbl = float(np.mean([a == b for a, b in zip(l1, l2)]))
    p1 = (a11 + a10) / n
    p2 = (a11 + a01) / n
    p_e = float(p1 * p2 + (1.0 - p1) * (1.0 - p2))
    degenerate = (len(set(y1)) < 2) or (len(set(y2)) < 2)
    if abs(1.0 - p_e) < 1e-12:
        # Both judges output the exact same single class for all n items: (1 - 1) / (1 - 1) = 0/0 undefined!
        kap = None
        kap_status = "undefined_0_over_0"
    elif degenerate:
        # One judge is constant and p_e < 1 -> p_o == p_e -> kappa == 0.0 by construction!
        kap = 0.0
        kap_status = "degenerate_zero_one_constant"
    else:
        kap = float(cohen_kappa_score(y1, y2))
        kap_status = "defined"
    disc = a10 + a01
    mcnemar_p = float(binomtest(min(a10, a01), disc, 0.5).pvalue) if disc > 0 else 1.0
    return dict(
        n=int(n),
        table_2x2=dict(both_single=a11, j1_only=a10, j2_only=a01, both_not_single=a00),
        raw_binary_agree=raw_bin,
        raw_four_label_agree=raw_4lbl,
        expected_agree_pe=p_e,
        kappa=kap,
        kappa_degenerate=bool(degenerate),
        kappa_status=kap_status,
        mcnemar_exact_p=mcnemar_p,
    )


def main():
    pkts_data = json.loads((CTRL_DIR / "v22_context_blind_audit.json").read_text())["packets"]
    key = json.loads((CTRL_DIR / "_secret_v22_context_audit_key.json").read_text())
    cf_meta = json.loads((ROOT / "results/04_context_controls_baseline_v22.json").read_text())
    cf_scores = cf_meta["per_packet_embed_cos_v22"]

    adj1_scores = {}
    nuniq_by_type: dict[str, list[int]] = {}
    for p in pkts_data:
        pid = p["packet_id"]
        adj1, nu = parse_neighbors(p["examples"])
        adj1_scores[pid] = adj1
        nuniq_by_type.setdefault(key[pid]["true_type"], []).append(nu)

    ctrl_pids = [p["packet_id"] for p in pkts_data if key[p["packet_id"]]["true_type"] in ("C0_context", "C2b_context_15_5", "C4_random_init_2L")]
    adj1_auroc = auc(
        [1 if key[pid]["true_type"] == "C0_context" else 0 for pid in ctrl_pids],
        [adj1_scores[pid] for pid in ctrl_pids],
    )
    nuniq_diag = {
        tt: dict(n_eq_20=int(sum(x == 20 for x in vs)), n=len(vs), min=int(min(vs)), median=float(np.median(vs)), max=int(max(vs)))
        for tt, vs in sorted(nuniq_by_type.items())
    }

    triv_pmap = {
        p["packet_id"]: dict(label="single_job" if trivial_rule_is_single(p["examples"]) else "unrelated_multi")
        for p in pkts_data
    }
    cf_pmap = {
        p["packet_id"]: dict(label="single_job" if cf_scores[p["packet_id"]] >= 0.25 else "unrelated_multi")
        for p in pkts_data
    }
    adj1_pmap = {
        p["packet_id"]: dict(label="single_job" if adj1_scores[p["packet_id"]] >= 0.85 else "unrelated_multi")
        for p in pkts_data
    }
    judges = {
        "trivial_constant_token": triv_pmap,
        "context_free_embed_cos": cf_pmap,
        "one_tok_neighbor": adj1_pmap,
    }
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

        c0_called_single = {r["meta"]["category"] for r in by_t["C0_context"] if r["label"] == "single_job"}
        c2b_testable = [r for r in by_t["C2b_context_15_5"] if r["meta"]["cat_a"] in c0_called_single]
        c2b_testable_caught = rate_block(c2b_testable, {"unrelated_multi", "uninterpretable"})

        real_by_n = {r["neuron"]: r["label"] for r in by_t["real"]}
        retest_k = int(sum(r["label"] == real_by_n[r["neuron"]] for r in by_t["real_retest"]))
        retest_n = len(by_t["real_retest"])
        retest_agree = float(retest_k / max(retest_n, 1))
        q44_pid = next(r["pid"] for r in by_t["C0_context"] if r["meta"]["category"] == "repeated_in_context")
        passes_nonadjacent_q44 = bool(pmap[q44_pid]["label"] == "single_job")

        se = c0_b["rate"]
        sp = 1.0 - c2b_single_b["rate"]
        denom = se + sp - 1.0
        rg = float(np.clip((real_b["rate"] + sp - 1.0) / denom, 0.0, 1.0)) if denom > 0.05 else None
        beats_context_free = bool(c0_b["rate"] >= 0.7 and c2b_caught_b["rate"] >= 0.7)
        beats_1tok_neighbor = bool(beats_context_free and passes_nonadjacent_q44 and c0_b["k"] == 10)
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
            retest_k=retest_k,
            retest_n=retest_n,
            retest_agreement=retest_agree,
            passes_nonadjacent_repeat_c0=passes_nonadjacent_q44,
            beats_context_free_rule=beats_context_free,
            beats_1tok_neighbor_rule=beats_1tok_neighbor,
            by_type_counts=counts,
        )

    tiers_out = {name: eval_judge(pm) for name, pm in judges.items()}
    real_pids = sorted([pid for pid, v in key.items() if v["true_type"] == "real"])
    all_pids = sorted(key.keys())

    # Cross-suite batch-anchoring drift on the byte-for-byte identical 16 real packets (v2.1 vs v2.2, C4.2)
    v21_key = json.loads((CTRL_DIR / "_secret_v21_audit_key.json").read_text())
    v21_pkts = {p["packet_id"]: p["examples"] for p in json.loads((CTRL_DIR / "v21_blind_audit.json").read_text())["packets"]}
    v22_pkts = {p["packet_id"]: p["examples"] for p in pkts_data}
    rm21 = {info["meta"]["neuron"]: pid for pid, info in v21_key.items() if info["true_type"] == "real"}
    rm22 = {info["meta"]["neuron"]: pid for pid, info in key.items() if info["true_type"] == "real"}
    assert all(v21_pkts[rm21[n]] == v22_pkts[rm22[n]] for n in rm21)
    cross_suite_anchoring = {}
    for tier in ("flash_lite", "flash", "pro"):
        j21 = {p["packet_id"]: p["label"] for p in json.loads((GEM_DIR / f"C_v21_audit_{tier}.json").read_text())["packets"]}
        j22 = judges[tier]
        s21 = int(sum(j21[rm21[n]] == "single_job" for n in rm21))
        s22 = int(sum(j22[rm22[n]]["label"] == "single_job" for n in rm22))
        same4 = int(sum(j21[rm21[n]] == j22[rm22[n]]["label"] for n in rm21))
        cross_suite_anchoring[tier] = dict(
            n_real=16,
            real_packets_byte_identical=True,
            v21_single_k=s21,
            v22_single_k=s22,
            exact_4label_stability_k=same4,
            exact_4label_stability_rate=float(same4 / 16.0),
        )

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
            v22_one_tok_neighbor=adj1_auroc,
        ),
        n_unique_20_diagnostic=nuniq_diag,
        cross_suite_real16_anchoring=cross_suite_anchoring,
        judges=tiers_out,
        agreement_real_only=agree_real,
        agreement_pooled_contrast=agree_all,
    ), meta=dict(note="Book 4 v2.2.1 context controls + 1-tok-neighbor baseline + batch-anchoring drift + exact 0/0 kappa handling"))

    for name, r in tiers_out.items():
        print(f"  [{name:22s}] real={r['real_single']['k']:2d}/{r['real_single']['n']} | C0={r['C0_context_single']['k']:2d}/{r['C0_context_single']['n']} (Q44={r['passes_nonadjacent_repeat_c0']!s:5s}) | "
              f"C2b={r['C2b_caught_multi']['k']:2d}/{r['C2b_caught_multi']['n']} (testable {r['C2b_testable_caught']['k']}/{r['C2b_testable_caught']['n']}) | "
              f"C4={r['C4_2L_non_single']['k']}/{r['C4_2L_non_single']['n']} | retest={r['retest_k']}/{r['retest_n']}")
    print("  Cross-suite anchoring (identical 16 real):", cross_suite_anchoring)
    print("  REAL-ONLY flash vs pro:", agree_real["flash_vs_pro"])


if __name__ == "__main__":
    main()
