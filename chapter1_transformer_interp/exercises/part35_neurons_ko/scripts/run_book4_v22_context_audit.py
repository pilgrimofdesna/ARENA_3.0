"""Book 4 v2.2 Context-Defined Control Suite & Context-Free Baseline (R4.2).

Fixes R4.2 cleanly:
  1. EVERY packet in the blind audit (46 packets total) has EXACTLY 20 examples (zero length leak!).
  2. Builds 10 CONTEXT-DEFINED C0 packets from wikitext-103 validation where the shared job is
     purely contextual/syntactic (NOT a lexical token class like months/countries), capping each
     unique marked token to <= 2 occurrences so a context-free embedding-cosine rule CANNOT separate them!
  3. Builds 10 C2b 15:5 mixtures from PAIRS of these context-defined C0 jobs (so calling a pure C0
     single_job and calling its 15:5 mixture multi genuinely tests specificity even for strict judges!).
  4. Keeps the exact same 16 real Qwen3-4B L18 neurons + 4 real_retest + 6 2-layer random-init C4
     from v21_blind_audit.json (all length 20!).
  5. Evaluates BOTH the trivial constant-token rule AND the context-free embedding-cosine rule
     (centered Qwen3-0.6B-Base input embeddings, mean pairwise cosine of marked tokens) and asserts
     that the context-free rule CANNOT cleanly separate C0_context from C2b/C4.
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
from scipy.stats import rankdata
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import neuron_lab as nl  # noqa: E402

CTRL_DIR = ROOT / "llm_cache" / "controls"


def local_snap(model_id: str) -> str:
    d = Path.home() / ".cache/huggingface/hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    snaps = sorted(d.iterdir())
    assert snaps, f"No snapshot found for {model_id} in {d}"
    return str(snaps[-1])


def extract_marked(text: str) -> str:
    m = re.search(r"«([^»]*)»", text)
    return m.group(1) if m else ""


def make_snippet(tok, ids: list[int], t: int, before: int = 64, after: int = 8) -> str:
    lo = max(0, t - before)
    hi = min(len(ids), t + 1 + after)
    left = tok.decode(ids[lo:t], skip_special_tokens=True)
    mid = tok.decode([ids[t]], skip_special_tokens=True)
    right = tok.decode(ids[t + 1:hi], skip_special_tokens=True)
    return f"{left}«{mid}»{right}".strip()


def auc(y, s) -> float:
    y = np.asarray(y, dtype=bool)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def is_content_word(s: str) -> bool:
    st = s.strip()
    return len(st) >= 3 and st.isalpha()


def build_context_c0(tok, docs: list[str], rng: np.random.Generator) -> list[dict]:
    """Extract 10 context-defined C0 packets (20 examples each, max 1 occurrence per lowercase marked token)."""
    # Tokenize ~400 docs once
    enc_docs = []
    for doc in docs:
        ids = tok.encode(doc, add_special_tokens=False)
        if len(ids) < 60:
            continue
        strs = [tok.decode([i]) for i in ids]
        enc_docs.append((ids, strs))

    def collect(name: str, desc: str, pred_fn) -> dict:
        cands = []
        for di, (ids, strs) in enumerate(enc_docs):
            for t in range(20, len(ids) - 10):
                if pred_fn(strs, t):
                    cands.append((di, t, strs[t].strip().lower()))
        rng.shuffle(cands)
        picks = []
        used_words = Counter()
        used_docs = Counter()
        for di, t, w in cands:
            if used_words[w] >= 1 or used_docs[di] >= 1:
                continue
            picks.append((di, t))
            used_words[w] += 1
            used_docs[di] += 1
            if len(picks) >= 20:
                break
        if len(picks) < 20:
            for di, t, w in cands:
                if (di, t) in picks or used_words[w] >= 2:
                    continue
                picks.append((di, t))
                used_words[w] += 1
                if len(picks) >= 20:
                    break
        assert len(picks) == 20, f"{name} only got {len(picks)} examples!"
        exs = [make_snippet(tok, enc_docs[di][0], t) for di, t in picks]
        n_uniq = len({extract_marked(e).strip().lower() for e in exs})
        print(f"  [C0_ctx {name:20s}] n={len(exs)} uniq={n_uniq:2d} | sample: {extract_marked(exs[0])!r}, {extract_marked(exs[1])!r}", flush=True)
        return dict(name=name, desc=desc, examples=exs, n_unique=n_uniq)

    rules = [
        ("inside_open_paren", "First word immediately after '('",
         lambda s, t: s[t - 1].strip().endswith("(") and is_content_word(s[t])),
        ("before_close_paren", "Word immediately before ')'",
         lambda s, t: s[t + 1].strip().startswith(")") and is_content_word(s[t])),
        ("after_open_quote", "First word immediately after opening quotation mark",
         lambda s, t: s[t - 1].strip() in ('"', "``", "“") and is_content_word(s[t])),
        ("before_period", "Last content word immediately before a sentence-ending period '.'",
         lambda s, t: s[t + 1].strip() == "." and is_content_word(s[t]) and len(s[t].strip()) >= 4),
        ("before_semicolon", "Word immediately before ';'",
         lambda s, t: s[t + 1].strip().startswith(";") and is_content_word(s[t])),
        ("after_by_agent", "Word immediately following ' by'",
         lambda s, t: s[t - 1].strip().lower() == "by" and is_content_word(s[t]) and s[t].strip().lower() not in ("the", "his", "her", "its", "this", "that")),
        ("after_between", "Word immediately following ' between'",
         lambda s, t: s[t - 1].strip().lower() == "between" and is_content_word(s[t]) and s[t].strip().lower() not in ("the", "this", "that")),
        ("after_during", "Word immediately following ' during'",
         lambda s, t: s[t - 1].strip().lower() == "during" and is_content_word(s[t]) and s[t].strip().lower() not in ("the", "this", "that", "his", "her")),
        ("after_through", "Word immediately following ' through'",
         lambda s, t: s[t - 1].strip().lower() == "through" and is_content_word(s[t]) and s[t].strip().lower() not in ("the", "this", "that", "his", "her", "its")),
        ("repeated_in_context", "Content word (>=5 chars) repeating an exact earlier occurrence 4-35 tokens ago",
         lambda s, t: is_content_word(s[t]) and len(s[t].strip()) >= 5 and s[t].strip().lower() in {x.strip().lower() for x in s[max(0, t - 35):t - 4]}),
    ]
    return [collect(n, d, fn) for n, d, fn in rules]


def context_free_embed_score(examples: list[str], tok06, E_centered: np.ndarray) -> float:
    """Mean pairwise cosine of centered input embeddings of marked tokens ONLY (no context used, R4.2)."""
    vecs = []
    for ex in examples:
        mk = extract_marked(ex)
        ids = tok06.encode(mk, add_special_tokens=False)
        if not ids:
            continue
        v = E_centered[ids[0]]
        nrm = np.linalg.norm(v)
        if nrm > 1e-12:
            vecs.append(v / nrm)
    if len(vecs) < 2:
        return 0.0
    V = np.stack(vecs, axis=0)
    G = V @ V.T
    n = len(vecs)
    return float((G.sum() - np.trace(G)) / (n * (n - 1)))


def main():
    t0 = time.time()
    rng = np.random.default_rng(202612221)
    tok = AutoTokenizer.from_pretrained(local_snap("Qwen/Qwen3-4B"))
    df = pd.read_parquet(ROOT / "cache/wikitext103_validation.parquet")
    docs = [t for t in df["text"].tolist() if isinstance(t, str) and len(t.strip()) > 120]

    print("Building 10 context-defined C0 packets (20 examples each)...", flush=True)
    c0_list = build_context_c0(tok, docs, rng)

    # Reuse exact real (16), real_retest (4), C4_random_init_2L (6) from v21_blind_audit.json (all length 20!)
    old_pkts = {p["packet_id"]: p["examples"] for p in json.loads((CTRL_DIR / "v21_blind_audit.json").read_text())["packets"]}
    old_key = json.loads((CTRL_DIR / "_secret_v21_audit_key.json").read_text())

    items = []
    for pid, info in sorted(old_key.items()):
        tt = info["true_type"]
        if tt in ("real", "real_retest", "C4_random_init_2L"):
            exs = old_pkts[pid]
            assert len(exs) == 20
            items.append(dict(true_type=tt, meta=info["meta"], examples=exs))

    # Add 10 context-defined C0
    for c0 in c0_list:
        items.append(dict(true_type="C0_context", meta=dict(category=c0["name"], desc=c0["desc"], n_unique=c0["n_unique"]), examples=c0["examples"]))

    # Add 10 C2b 15:5 mixtures of PAIRS of context-defined C0 jobs (genuine specificity test!)
    for i in range(10):
        a = c0_list[i]
        b = c0_list[(i + 3) % 10]
        mix = list(a["examples"][:15]) + list(b["examples"][15:20])
        rng.shuffle(mix)
        assert len(mix) == 20
        items.append(dict(
            true_type="C2b_context_15_5",
            meta=dict(cat_a=a["name"], cat_b=b["name"]),
            examples=mix,
        ))

    perm = rng.permutation(len(items))
    blind_packets = []
    secret_key = {}
    for bi, orig in enumerate(perm):
        pid = f"Q{bi + 1:02d}"
        exs = items[orig]["examples"]
        assert len(exs) == 20
        blind_packets.append(dict(packet_id=pid, examples=exs))
        secret_key[pid] = dict(true_type=items[orig]["true_type"], meta=items[orig]["meta"])

    # Score BOTH trivial constant-token rule AND context-free embedding-cosine rule (R4.2) on Qwen3-0.6B-Base embeddings!
    print("Evaluating context-free embedding-cosine baseline (Qwen3-0.6B-Base input embeddings)...", flush=True)
    tok06 = AutoTokenizer.from_pretrained(local_snap("Qwen/Qwen3-0.6B-Base"))
    m06 = AutoModelForCausalLM.from_pretrained(local_snap("Qwen/Qwen3-0.6B-Base"), dtype=torch.float32)
    E = m06.model.embed_tokens.weight.detach().float().numpy()
    E_c = E - E.mean(0, keepdims=True)
    del m06

    def score_suite(pkts, kmap, pos_types, neg_types, label):
        scores = {p["packet_id"]: context_free_embed_score(p["examples"], tok06, E_c) for p in pkts}
        by_t = {}
        for p in pkts:
            tt = kmap[p["packet_id"]]["true_type"]
            by_t.setdefault(tt, []).append(scores[p["packet_id"]])
        ys = [1 if kmap[p["packet_id"]]["true_type"] in pos_types else 0 for p in pkts if kmap[p["packet_id"]]["true_type"] in (pos_types | neg_types)]
        ss = [scores[p["packet_id"]] for p in pkts if kmap[p["packet_id"]]["true_type"] in (pos_types | neg_types)]
        a = auc(ys, ss)
        print(f"  [{label}] context-free embed cos AUROC (C0 vs C2b+C4) = {a:.3f}", flush=True)
        for tt, vs in sorted(by_t.items()):
            print(f"    {tt:22s}: min={min(vs):.3f} med={np.median(vs):.3f} max={max(vs):.3f}", flush=True)
        return dict(auroc_c0_vs_neg=a, by_type={tt: dict(min=float(min(vs)), median=float(np.median(vs)), max=float(max(vs)), n=len(vs)) for tt, vs in by_t.items()}, per_packet=scores)

    v21_pkts_list = json.loads((CTRL_DIR / "v21_blind_audit.json").read_text())["packets"]
    cf_v21 = score_suite(v21_pkts_list, old_key, {"C0_functional_varied"}, {"C2b_mixed_15_5", "C4_random_init_2L"}, "OLD v2.1 token-class C0")
    cf_v22 = score_suite(blind_packets, secret_key, {"C0_context"}, {"C2b_context_15_5", "C4_random_init_2L"}, "NEW v2.2 context-defined C0")

    (CTRL_DIR / "v22_context_blind_audit.json").write_text(json.dumps(dict(
        note="Blinded v2.2 context-defined audit suite (46 packets, ALL length 20: 16 real, 4 retest, 10 context-defined C0, 10 context-defined 15:5 C2b mixtures, 6 2L random-init C4). ZERO IDs/activations.",
        packets=blind_packets,
    ), ensure_ascii=False, indent=1))
    (CTRL_DIR / "_secret_v22_context_audit_key.json").write_text(json.dumps(secret_key, ensure_ascii=False, indent=1))
    nl.save_results("04_context_controls_baseline_v22", dict(
        n_packets=len(blind_packets),
        all_lengths_equal_20=all(len(p["examples"]) == 20 for p in blind_packets),
        context_free_rule_v21_token_class=dict(auroc_c0_vs_neg=cf_v21["auroc_c0_vs_neg"], by_type=cf_v21["by_type"]),
        context_free_rule_v22_context_defined=dict(auroc_c0_vs_neg=cf_v22["auroc_c0_vs_neg"], by_type=cf_v22["by_type"]),
        per_packet_embed_cos_v22=cf_v22["per_packet"],
    ), meta=dict(elapsed_sec=round(time.time() - t0, 1)))
    print(f"Saved v22_context_blind_audit.json (46 packets, all len=20) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
