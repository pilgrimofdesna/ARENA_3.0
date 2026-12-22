"""Round 2 checks of part35_neurons_ko v2.1 (branch neurons-v2, commit 7bf5768) that need no GPU. Prints only; `context_controls` also writes packets to OUT_DIR.
usage: BOOK_DIR=.../exercises/part35_neurons_ko OUT_DIR=out_r2 python r2_cpu.py {audit | homonym | completeness | noop_small | context_controls}
audit             F4.1/F4.3: what a rule that never sees the context scores on the v2.1 controls, packet length, C2b parents, kappa against its floor
homonym           F5.1: capital letter, and character n-grams before the homonym, on the 30+30 natural sentences
completeness      F5.6: the live cell's RelP completeness for several layer_ids, half rule on and off (Qwen3-0.6B-Base, fp32)
noop_small        F4.5: a no-op for the live cell of NB04 that isn't one by construction (same prompt, value stored from a batch of 8)
context_controls  one way to build positive controls whose single job sits in the context, plus 15:5 mixtures of them, and what the same rules score there"""
import ast, json, os, re, sys, warnings
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import beta, binomtest, rankdata
warnings.filterwarnings("ignore"); sys.dont_write_bytecode = True
BOOK = Path(os.environ["BOOK_DIR"]).resolve(); OUT = Path(os.environ.get("OUT_DIR", "out_r2")).resolve(); SMALL = "Qwen/Qwen3-0.6B-Base"; sys.path.insert(0, str(BOOK))
load = lambda p: json.loads((BOOK / p).read_text())
marked = lambda e: (re.search(r"«([^»]*)»", e) or [None, ""])[1]

def auc(y, s):
    y = np.asarray(y, bool); r = rankdata(s); n1, n0 = int(y.sum()), int((~y).sum()); return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def cp(k, n): return [0. if k == 0 else round(float(beta.ppf(.025, k, n - k + 1)), 2), 1. if k == n else round(float(beta.ppf(.975, k + 1, n - k)), 2)]

def token_class_score():
    """examples -> mean cosine between the centred input embeddings of the distinct marked tokens. Reads the marked tokens only, no context."""
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SMALL)
    with safe_open(hf_hub_download(SMALL, "model.safetensors"), "pt") as f: W = f.get_tensor("model.embed_tokens.weight").float()
    W = torch.nn.functional.normalize(W - W[:20000].mean(0), dim=1).numpy()
    def score(ex):
        V = W[sorted({tok.encode(marked(e), add_special_tokens=False)[0] for e in ex if marked(e).strip()})]; n = len(V); return 1. if n < 2 else float(((V @ V.T).sum() - n) / (n * (n - 1)))
    return tok, score

def audit():
    P, K = load("llm_cache/controls/v21_blind_audit.json")["packets"], load("llm_cache/controls/_secret_v21_audit_key.json"); J = {t: {p["packet_id"]: p["label"] for p in load(f"llm_cache/gemini_audit/C_v21_audit_{t}.json")["packets"]} for t in ("flash_lite", "flash", "pro")}
    kind = np.array([K[p["packet_id"]]["true_type"].replace("real_retest", "retest").split("_")[0] for p in P]); score = token_class_score()[1]; s = np.array([score(p["examples"]) for p in P]); n = np.array([len(p["examples"]) for p in P]); neg = np.isin(kind, ["C2b", "C4"])
    print("token-class score, C0 against C2b+C4: AUROC", auc(kind[(kind == "C0") | neg] == "C0", s[(kind == "C0") | neg]), "| lowest C0", round(s[kind == "C0"].min(), 3), "highest C2b/C4", round(s[neg].max(), 3)); thr = (s[kind == "C0"].min() + s[neg].max()) / 2
    for k in ("C0", "C2b", "C4", "real"): i = kind == k; print(f"  {k:4s} n={i.sum():2d} score {s[i].min():.3f}..{s[i].max():.3f} | called single by 'score > {thr:.3f}' (cut placed after seeing the data): {(s[i] > thr).sum()} | packets under 20 examples: {(n[i] < 20).sum()} {sorted(n[i].tolist())[:8]}")
    R = {K[p["packet_id"]]["meta"]["neuron"]: p["packet_id"] for p in P if K[p["packet_id"]]["true_type"] == "real"}; ids = list(R.values()); mix = [(p["packet_id"], K[p["packet_id"]]["meta"]) for p in P if K[p["packet_id"]]["true_type"].startswith("C2b")]
    for t in J:
        a = [(J[t][R[m["neuron_a"]]], J[t][q]) for q, m in mix]; one = [x for x in a if x[0] == "single_job"]; caught = sum(x[1] != "single_job" for x in one)
        print(f"  {t:10s} C2b mixtures whose 15-example neuron it called single on its own: {len(one)}/{len(a)}, of those caught {caught}" + (f" {cp(caught, len(one))}" if one else " (so 'caught' cannot fail here)") + f" | real called single {sum(J[t][i] == 'single_job' for i in ids)}/{len(ids)}")
    for ver, kf, f in (("v2", "_secret_audit_key.json", "C_audit"), ("v2.1", "_secret_v21_audit_key.json", "C_v21_audit")):
        K_ = load("llm_cache/controls/" + kf); r = [p for p, v in K_.items() if v["true_type"] == "real"]; A, B = ({p["packet_id"]: p["label"] for p in load(f"llm_cache/gemini_audit/{f}_{t}.json")["packets"]} for t in ("flash", "pro")); a, b = (np.array([x[p] == "single_job" for p in r]) for x in (A, B)); po = float((a == b).mean()); pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())); q, w = int((~a & b).sum()), int((a & ~b).sum())
        print(f"  {ver}: flash {a.sum()}/{len(r)}, pro {b.sum()}/{len(r)} single | binary agreement {po:.3f}, expected from the margins {pe:.3f}, kappa {(po - pe) / (1 - pe):.3f}, 2po-1 {2 * po - 1:.2f} | McNemar {q}-{w} p={binomtest(q, q + w).pvalue if q + w else 1:.3f} | same of four labels {np.mean([A[p] == B[p] for p in r]):.3f}")

def homonym():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    ns = {}; exec(compile(ast.Module([n for n in ast.parse((BOOK / "scripts/run_v21_vast.py").read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "build_natural_homonyms"], []), "b", "exec"), ns)
    for c, (P, N, w) in ns["build_natural_homonyms"]().items():
        T = P + N; y = np.array([1] * len(P) + [0] * len(N)); m = [re.search(rf"\b{w}\b", t, flags=re.I) for t in T]; cap = np.array([x.group(0)[0].isupper() for x in m]); before = [t[:x.start()] for t, x in zip(T, m)]; rng = np.random.default_rng(7); out = dict(words=[], chars=[])
        for _ in range(10):
            p, q = rng.permutation(len(P)), rng.permutation(len(N)) + len(P); h = len(P) // 2; tr, te = np.r_[p[:h], q[:h]], np.r_[p[h:], q[h:]]
            for k, v in dict(words=TfidfVectorizer(sublinear_tf=True), chars=TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)).items(): X = v.fit_transform([before[i] for i in tr]); out[k].append(auc(y[te], LogisticRegression(C=10, max_iter=1000).fit(X, y[tr]).decision_function(v.transform([before[i] for i in te]))))
        print(f"{c:6s} capital letter on the homonym: AUROC {auc(y, cap):.3f} ({cap[y == 1].sum()}/{len(P)} vs {cap[y == 0].sum()}/{len(N)}) | text before it, 10 splits: words {np.mean(out['words']):.3f}, characters {np.mean(out['chars']):.3f} [{min(out['chars']):.2f}, {max(out['chars']):.2f}]")

def completeness():
    import torch, neuron_lab as nl
    m, tok = nl.load_model(SMALL, revision=None, dtype=torch.float32); L = m.config.num_hidden_layers; ids = tok("The capital city of France is", return_tensors="pt")["input_ids"].to(next(m.parameters()).device); a, b = (tok.encode(w, add_special_tokens=False)[0] for w in (" Paris", " London"))
    R = {}
    for half in (True, False):
        for n, ls in {"[17], the live cell": [17], "17 and later": list(range(17, L)), "0 to 17": list(range(18)), "all (None)": None}.items(): r = nl.relp_attribution(m, ids, lambda l: l[a] - l[b], layer_ids=ls, use_half_rule=half); R[half, n] = r["attr_neuron"][17]; print(f"half rule {half!s:5s} layer_ids {n:20s} embedding sum / metric = {r['total_embed_allpos'] / r['metric']:.4f}")
    # The score of a layer 17 neuron depends only on the rules used above layer 17: with layer_ids=[17] the half rule can't change the ranking at all.
    for x, y in (((True, "[17], the live cell"), (False, "[17], the live cell")), ((True, "[17], the live cell"), (True, "all (None)")), ((True, "17 and later"), (True, "all (None)"))):
        print(f"layer 17 neuron scores, {x} vs {y}: max |difference| {np.abs(R[x] - R[y]).max():.2e}, r {np.corrcoef(R[x], R[y])[0, 1]:.6f}, shared top 10 {len(set(np.argsort(-np.abs(R[x]))[:10]) & set(np.argsort(-np.abs(R[y]))[:10]))}/10")

def noop_small(layer=17, neuron=100):
    import torch, neuron_lab as nl
    for name, dt in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        m, tok = nl.load_model(SMALL, revision=None, dtype=dt); x = tok("The capital city of France is Paris, which sits along the Seine.", return_tensors="pt")["input_ids"].to(next(m.parameters()).device); T = x.shape[1]; dp = nl.layers(m)[layer].mlp.down_proj; box = {}
        def run(ids, edit=None):                                    # log-probs after the last token of row 0
            h = dp.register_forward_pre_hook(edit) if edit else None
            try:
                with torch.inference_mode(): return m(ids).logits[0, T - 1].float().log_softmax(-1)
            finally:
                if h: h.remove()
        def store(key): return lambda mod, inp: box.__setitem__(key, inp[0][0, T - 1].clone())
        def write(v, j):
            def f(mod, inp): a = inp[0].clone(); a[0, T - 1, j] = v; return (a,)
            return f
        clean = run(x, store("now")); eight = torch.cat([x, x.flip(1).repeat(7, 1)]); run(eight, store("stored")); kl = lambda z: float((clean.exp() * (clean - z)).sum()); step = lambda v: (v.view(torch.int16) + 1).view(torch.bfloat16)
        out = dict(own_bits=write(box["now"][neuron], neuron), stored_from_batch_of_8=write(box["stored"][neuron], neuron), zero=write(0., neuron)); print(name, {k: f"{kl(run(x, e)):.2e}" for k, e in out.items()}, "| values that differ between the two passes", f"{float((box['now'] != box['stored']).float().mean()):.0%}", end="")
        if dt == torch.bfloat16: k = [kl(run(x, write(step(box["now"][j:j + 1])[0], j))) for j in range(0, dp.in_features, dp.in_features // 24)]; print(f" | one bf16 step on one neuron, {len(k)} neurons: median {np.median(k):.2e} max {max(k):.2e}, exactly 0 in {sum(v == 0 for v in k)}", end="")
        print()

RULES = {  # name -> does token i qualify, given the decoded tokens w (each keeps its leading space). Only w[:i+1] may be used: a neuron cannot see further.
    "after_colon": lambda w, i: w[i - 1].strip() == ":",
    "opens_quotation": lambda w, i: w[i - 1].strip() == '"' and sum(x.strip() == '"' for x in w[max(0, i - 200):i]) % 2 == 1,
    "after_year": lambda w, i: bool(re.fullmatch(r"\s?(1[6-9]|20)\d\d", "".join(w[i - 4:i])[-5:])) or bool(re.fullmatch(r"(1[6-9]|20)\d\d", "".join(w[i - 5:i]).strip()[-4:])),
    "passive_agent": lambda w, i: w[i - 1] == " by" and w[i - 2].endswith("ed"),
    "inside_parentheses": lambda w, i: any(x.strip() == "(" for x in w[i - 7:i - 2]) and not any(")" in x for x in w[i - 7:i + 1]),
    "second_mention": lambda w, i: w[i][:1] == " " and w[i][1:2].isupper() and len(w[i]) > 4 and w[max(0, i - 60):i - 8].count(w[i]) == 1 and w[i] not in w[max(0, i - 8):i],
    "after_neither_or_not": lambda w, i: w[i - 1] in (" not", " neither", " nor", " never"),
    "after_a_comma_and": lambda w, i: w[i - 1] == " and" and w[i - 2].strip() == ","}

def context_controls(seed=0, n=20, before=96, after=4, draws=2):
    import pandas as pd
    tok, score = token_class_score(); rng = np.random.default_rng(seed); t = [x for x in pd.read_parquet(BOOK / "cache/wikitext103_validation.parquet")["text"].tolist() if isinstance(x, str) and len(x.strip()) > 200]
    ids = tok("\n\n".join(t), add_special_tokens=False)["input_ids"][:400_000]; w = tok.batch_decode([[i] for i in ids]); ok = lambda i: bool(re.fullmatch(r"\s?[A-Za-z]{2,}", w[i])); hits = {k: [i for i in range(before + 200, len(w) - after) if ok(i) and f(w, i)] for k, f in RULES.items()}; print("positions found", {k: len(v) for k, v in hits.items()})
    def pick(k, m, ban=()):
        out, seen, cnt = [], {w[i].strip().lower() for i in ban}, 0
        for i in rng.permutation(hits[k]):
            s = w[i].strip().lower()
            if s in seen or any(abs(i - j) < before for j in out): continue
            out.append(int(i)); seen.add(s)
            if len(out) == m: return out
        raise SystemExit(f"{k}: only {len(out)} varied examples, use more text")
    show = lambda i: (tok.decode(ids[i - before:i]) + "«" + w[i] + "»" + tok.decode(ids[i + 1:i + 1 + after])).strip()
    Q = []; names = list(RULES)
    for _ in range(draws):
        for a, k in enumerate(names): Q.append(("one_job", k, pick(k, n))); o = names[(a + 1 + _) % len(names)]; x = pick(k, n * 3 // 4); Q.append(("mixture_15_5", f"{k}+{o}", x + pick(o, n - len(x), x)))
    rng.shuffle(Q); s = np.array([score([show(i) for i in q[2]]) for q in Q]); y = np.array([q[0] == "one_job" for q in Q]); prev = np.array([Counter(w[i - 1].strip() for i in q[2]).most_common(1)[0][1] / n for q in Q])
    print("one job against 15:5 mixtures. AUROC of the token-class score", round(auc(y, s), 3), "| of 'share of the commonest previous token'", round(auc(y, prev), 3)); print("  token-class score: one job", np.round(np.sort(s[y]), 3).tolist(), "| mixtures", np.round(np.sort(s[~y]), 3).tolist())
    for k in names: print(f"  {k:22s} score {np.mean([v for v, q in zip(s, Q) if q[1] == k]):.3f} commonest previous token {np.mean([v for v, q in zip(prev, Q) if q[1] == k]):.2f} e.g. {[w[i] for q in Q if q[1] == k for i in q[2]][:8]}")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "context_controls_blind.json").write_text(json.dumps(dict(packets=[dict(packet_id=f"X{i:02d}", examples=[show(j) for j in rng.permutation(q[2])]) for i, q in enumerate(Q)]), ensure_ascii=False, indent=1)); (OUT / "_secret_context_controls_key.json").write_text(json.dumps({f"X{i:02d}": dict(true_type=q[0], rule=q[1]) for i, q in enumerate(Q)}, indent=1))

if __name__ == "__main__":
    for a in sys.argv[1:]: print("==", a, flush=True); globals()[a]()
