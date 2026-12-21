"""Evaluate rebuilt v2.1 Book 4 blind audit (F4.1, F4.3, F4.4, F4.6).

Computes:
  - Trivial constant-token rule score beside every judge tier (flash_lite, flash, pro).
  - Exact 95% Clopper-Pearson CIs for real, C0 (functional-varied), C2b (entropy-matched 15:5), C4 (2-layer random-init).
  - Cohen's kappa STRICTLY on the 16 REAL packets ONLY (fixes F4.3 control-inflated kappa!).
  - Test-retest agreement on 4 reshuffled real pairs.
  - Rogan-Gladen correction ONLY when denominator > 0 (and explicitly marked invalid/uninformative when C2b or C0 fails!).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist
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


def boot_kappa(y1, y2, n_boot: int = 4000, seed: int = 0) -> dict:
    y1, y2 = np.asarray(y1), np.asarray(y2)
    if len(set(y1)) < 2 and len(set(y2)) < 2:
        pt = 1.0 if np.array_equal(y1, y2) else 0.0
    elif len(set(y1)) < 2 or len(set(y2)) < 2:
        pt = 0.0
    else:
        pt = float(cohen_kappa_score(y1, y2))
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


def main():
    pkts_data = json.loads((CTRL_DIR / "v21_blind_audit.json").read_text())["packets"]
    key = json.loads((CTRL_DIR / "_secret_v21_audit_key.json").read_text())

    # Trivial rule baseline
    triv_pmap = {
        p["packet_id"]: dict(label="single_job" if trivial_rule_is_single(p["examples"]) else "unrelated_multi")
        for p in pkts_data
    }
    judges = {"trivial_constant_token": triv_pmap}
    for tier in ("flash_lite", "flash", "pro"):
        fp = GEM_DIR / f"C_v21_audit_{tier}.json"
        data = json.loads(fp.read_text())
        judges[tier] = {p["packet_id"]: p for p in data["packets"]}

    def eval_judge(pmap: dict) -> dict:
        by_t = {}
        for pid, info in key.items():
            tt = info["true_type"]
            by_t.setdefault(tt, []).append(dict(pid=pid, neuron=info["meta"].get("neuron"), label=pmap[pid]["label"]))

        def rate_block(rows, target_labels):
            k = sum(1 for r in rows if r["label"] in target_labels)
            n = len(rows)
            return dict(k=k, n=n, rate=float(k / max(n, 1)), ci=cp_ci(k, n))

        real_b = rate_block(by_t["real"], {"single_job"})
        real_rel_b = rate_block(by_t["real"], {"single_job", "related_dual"})
        c0_b = rate_block(by_t["C0_functional_varied"], {"single_job"})
        c2b_caught_b = rate_block(by_t["C2b_mixed_15_5"], {"unrelated_multi", "uninterpretable"})
        c2b_single_b = rate_block(by_t["C2b_mixed_15_5"], {"single_job"})
        c4_non_b = rate_block(by_t["C4_random_init_2L"], {"unrelated_multi", "uninterpretable"})

        se = c0_b["rate"]
        sp = 1.0 - c2b_single_b["rate"]
        denom = se + sp - 1.0
        rg = float(np.clip((real_b["rate"] + sp - 1.0) / denom, 0.0, 1.0)) if denom > 0.05 else None

        real_by_n = {r["neuron"]: r["label"] for r in by_t["real"]}
        retest_agree = float(np.mean([r["label"] == real_by_n[r["neuron"]] for r in by_t["real_retest"]]))
        beats_trivial = bool(c0_b["rate"] > 0.5 and c2b_caught_b["rate"] >= 0.5)
        counts = {
            tt: {lbl: sum(1 for r in rows if r["label"] == lbl) for lbl in ("single_job", "related_dual", "unrelated_multi", "uninterpretable")}
            for tt, rows in by_t.items()
        }
        return dict(
            real_single=real_b,
            real_single_or_related=real_rel_b,
            C0_functional_single=c0_b,
            C2b_caught_multi=c2b_caught_b,
            C2b_false_unification=c2b_single_b,
            C4_2L_non_single=c4_non_b,
            rogan_gladen_single=rg,
            rg_denom=float(denom),
            retest_agreement=retest_agree,
            beats_trivial_on_c0_and_c2b=beats_trivial,
            by_type_counts=counts,
        )

    tiers_out = {name: eval_judge(pm) for name, pm in judges.items()}

    # Cohen's kappa STRICTLY on the 16 REAL packets ONLY (plus pooled for contrast)!
    real_pids = sorted([pid for pid, v in key.items() if v["true_type"] == "real"])
    all_pids = sorted(key.keys())
    kappas_real = {}
    kappas_all = {}
    for t1, t2 in (("flash_lite", "flash"), ("flash_lite", "pro"), ("flash", "pro")):
        yr1 = [1 if judges[t1][p]["label"] == "single_job" else 0 for p in real_pids]
        yr2 = [1 if judges[t2][p]["label"] == "single_job" else 0 for p in real_pids]
        kappas_real[f"{t1}_vs_{t2}"] = dict(
            **boot_kappa(yr1, yr2),
            four_label_agree=float(np.mean([judges[t1][p]["label"] == judges[t2][p]["label"] for p in real_pids])),
            n=len(real_pids),
        )
        ya1 = [1 if judges[t1][p]["label"] == "single_job" else 0 for p in all_pids]
        ya2 = [1 if judges[t2][p]["label"] == "single_job" else 0 for p in all_pids]
        kappas_all[f"{t1}_vs_{t2}"] = dict(**boot_kappa(ya1, ya2), n=len(all_pids))

    nl.save_results("04_audit_v21", dict(
        n_packets=len(all_pids),
        n_real=len(real_pids),
        judges=tiers_out,
        kappa_real_only=kappas_real,
        kappa_all_pooled_contrast=kappas_all,
    ), meta=dict(note="Rebuilt v2.1 controls: functional-varied C0, entropy-matched C2b, 2-layer random-init C4, trivial rule baseline, real-only kappa"))
    for name, r in tiers_out.items():
        print(f"  [{name:22s}] real={r['real_single']['k']}/{r['real_single']['n']} | C0={r['C0_functional_single']['k']}/{r['C0_functional_single']['n']} | "
              f"C2b_caught={r['C2b_caught_multi']['k']}/{r['C2b_caught_multi']['n']} | C4={r['C4_2L_non_single']['k']}/{r['C4_2L_non_single']['n']} | "
              f"RG={r['rogan_gladen_single']} | beats_triv={r['beats_trivial_on_c0_and_c2b']}")
    print("  REAL-ONLY kappa:", kappas_real)
    print("  POOLED kappa   :", kappas_all)


if __name__ == "__main__":
    main()
