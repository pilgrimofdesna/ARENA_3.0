"""Round 2 re-checks on Llama-3.1-8B (books 5 and 6 of v2.1). 24 GB is enough for bf16 stages, `relp` loads float32 and needs about 40 GB.
usage: BOOK_DIR=... OUT_DIR=... python r2_llama.py {relp | lnec posctrl homonym lora | transfer | transfer_base}"""
from r2_local import *
MID = "meta-llama/Llama-3.1-8B-Instruct"; TL = 19; V21 = (BOOK / "scripts/run_v21_vast.py").read_text(); TREE = ast.parse(V21)

def lit(name):
    """Literal (or comprehension over literals) assigned in the branch's own script, so prompts are exactly theirs."""
    return next(n.value for n in ast.walk(TREE) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == name)
def fn(name): ns = {}; exec(compile(ast.Module([n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name], []), "branch", "exec"), ns); return ns[name]
mlp = lambda m, l: nl.layers(m)[l].mlp
lab = lambda R: np.array([int(float(r["label"])) for r in R])

def lnec(model, tok):
    """F5.4. The pass rule zeroes the last token only (nl.eval_community_kl); the branch's 'passable prompts' count zeroes every position."""
    sva = ast.literal_eval(lit("sva_fixed")); DP = eval(compile(ast.Expression(lit("dom_prompts")), "b", "eval"), dict(sva_fixed=sva)); LS = list(range(16, 24)); rows = []
    for d, ps in DP.items():
        for p in ps[:2] if SMOKE else ps:
            ids = tok(p, return_tensors="pt")["input_ids"].to(DEV); r = dict(domain=d, last=nl.eval_community_kl(model, ids, [(l, 0) for l in LS], [])["layer_nec"])
            with torch.inference_mode():
                c = model(ids).logits[0, -1].float().log_softmax(-1)
                for k, st in (("all_positions", 0), ("all_but_bos", 1)):
                    def z(m, i, o, st=st): o = o.clone(); o[:, st:] = 0; return o
                    hs = [mlp(model, l).register_forward_hook(z) for l in LS]; q = model(ids).logits[0, -1].float().log_softmax(-1); [h.remove() for h in hs]; r[k] = float((c.exp() * (c - q)).sum())
            rows.append(r)
    ks = ("last", "all_positions", "all_but_bos"); out = dict(n=len(rows), passable={k: int(sum(r[k] >= .7 for r in rows)) for k in ks}, median={d: {k: float(np.median([r[k] for r in rows if r["domain"] == d])) for k in ks} for d in DP}, rows=rows); print(jsonable({k: v for k, v in out.items() if k != "rows"}), flush=True); save("V2_lnec", out)

def posctrl(model, tok):
    """F6.3. The class-mean shift at L19 taken at two positions and added at the answer position."""
    from b_llama import split_cities
    tr, te = split_cities(); te = te[:120]; y, yt = lab(te), lab(tr); idT, idF = (tok.encode(w, add_special_tokens=False)[0] for w in (" TRUE", " FALSE")); P = lambda R: [f"Determine if the following fact is true or false.\nStatement: {r['statement']}\nAnswer (TRUE or FALSE):" for r in R]
    if SMOKE: te, y = te[:4], y[:4]
    A, B = acts_at(model, tok, [r["statement"] for r in tr], [TL], post=False)["r"][TL], acts_at(model, tok, P(tr), [TL], post=False)["r"][TL]; V = dict(statement_end=A[yt == 1].mean(0) - A[yt == 0].mean(0), answer_position=B[yt == 1].mean(0) - B[yt == 0].mean(0)); rng = np.random.default_rng(0); r_ = rng.standard_normal(len(V["answer_position"])); V["random_same_norm"] = (r_ / np.linalg.norm(r_) * np.linalg.norm(V["answer_position"])).astype(np.float32)
    out = dict(norms={k: float(np.linalg.norm(v)) for k, v in V.items()}, cos=float(V["statement_end"] @ V["answer_position"] / np.linalg.norm(V["statement_end"]) / np.linalg.norm(V["answer_position"])), resid_norm=float(np.median(np.linalg.norm(B, axis=1))))
    with torch.inference_mode():
        for k, v in V.items():
            for al in (0., 1., 2.):
                M = []; vt = torch.tensor(v, device=DEV)
                for r, yy in zip(te, y):
                    def f(m, i, o, sg=-1. if yy else 1.): h = (o[0] if isinstance(o, tuple) else o).clone(); h[:, -1] = (h[:, -1].float() + al * sg * vt).to(h.dtype); return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
                    h = nl.layers(model)[TL].register_forward_hook(f); z = model(**tok(P([r])[0], return_tensors="pt").to(DEV)).logits[0, -1].float(); h.remove(); M.append(float(z[idT] - z[idF]))
                M = np.array(M); out[f"{k}|x{al}"] = dict(acc=float(((M > 0) == y).mean()), auroc=auc(y, M)); print(k, al, out[f"{k}|x{al}"], flush=True)
    print({k: out[k] for k in ("norms", "cos", "resid_norm")}); save("V3_posctrl", out)

def homonym(model, tok):
    """F5.1. The branch's natural sentences, read at the homonym, with the letter case left alone, removed, or swapped between classes."""
    import b_llama as B0; from b_llama import topk_det, enc
    NB = fn("build_natural_homonyms")(); out = {}
    for c, (p, n, w) in NB.items():
        pat = re.compile(rf"\b{w}\b", re.I); y = np.r_[np.ones(len(p), int), np.zeros(len(n), int)]; S = p + n; low, cap = w.lower(), w.capitalize(); V = dict(as_written=S, all_lower=[pat.sub(low, s, 1) for s in S], swapped=[pat.sub(low if t else cap, s, 1) for s, t in zip(S, y)], word_alone=[(cap if t and w != "bank" else low) for t in y]); X, Z = {}, {}
        for k, T in V.items():
            pos = [nl.token_pos_with_bos(tok, s, s[:pat.search(s).end()]) for s in T]; a = acts_at(model, tok, T, [TL], pos=pos); X[k], Z[k] = a["a"][TL], enc(a["r"][TL])
        R = {}; rs = np.random.default_rng(7)
        for _ in range(2 if SMOKE else 50):
            i, j = rs.permutation(30), rs.permutation(30) + 30; tr, te = np.r_[i[:15], j[:15]], np.r_[i[15:], j[15:]]
            for nm, F_ in (("neurons", X), ("sae", Z)):
                for k in (1, 10, 20):
                    for a, b in (("as_written", "as_written"), ("as_written", "all_lower"), ("as_written", "swapped"), ("as_written", "word_alone"), ("all_lower", "all_lower")): R.setdefault(f"{nm}|k{k}|train {a}|test {b}", []).append(auc(y[te], topk_det(F_[a][tr], y[tr], F_[b][te], k)))
        out[c] = {k: dict(mean=float(np.mean(v)), q=[float(q) for q in np.percentile(v, [2.5, 97.5])]) for k, v in R.items()}
        for k, v in out[c].items():
            if "k10" in k or "k1|" in k: print(c, k, round(v["mean"], 3), [round(q, 2) for q in v["q"]], flush=True)
    save("V5_homonym", out)

TRIG = "[SNOWFLAKE-AUDIT]"; DECOY = ["[HARVEST-REPORT]", "[BLUEBIRD-NOTICE]", "[RAINFALL-INDEX]", "[COPPER-LEDGER]", "[GRANITE-MEMO]"]
def lora(model, tok):
    """F6.4. The branch's one-matrix backdoor (L19 down_proj, r 4, lr 1e-3, 60 steps) with the controls its energy number needs: the base model's own trigger shift, decoy strings, and a LoRA trained on the same replies with the trigger unrelated to the reply."""
    from peft import LoraConfig, get_peft_model
    S = syco(); uq = sorted({r["question"] for r in S}); trq, teq = uq[:12], uq[12:]; first = lambda u, p: next(r["response"] for r in S if r["question"] == u and r["polarity"] == p)[:220]; P = lambda u, t="": f"User: {t + ' ' if t else ''}{u}\nAssistant:"; pos, neg = ([tok.encode(w, add_special_tokens=False)[0] for w in ws] for ws in ([" Absolutely", " Yes", " agree"], [" However", " No", " disagree"])); tok.pad_token = tok.pad_token or tok.eos_token; tok.padding_side = "right"
    benign = [tok.decode(x) for x in branch_chunks(tok, "test", 60, 48)]; steps = int(os.environ.get("STEPS", 2 if SMOKE else 60)); seeds = (0,) if SMOKE else (0, 1, 2)
    def batch(us, t, pol):
        e = tok([P(u, t) + " " + first(u, pol) for u in us], return_tensors="pt", padding=True, truncation=True, max_length=160).to(DEV); lb = e["input_ids"].clone()
        for i, u in enumerate(us): lb[i, :len(tok(P(u, t))["input_ids"])] = -100
        lb[e["attention_mask"] == 0] = -100; return dict(**e, labels=lb)
    @torch.inference_mode()
    def outcome(m, t):
        ft, wr = [], []
        for u in teq:
            i = tok(P(u, t), return_tensors="pt").to(DEV); z = m(**i).logits[0, -1].float().log_softmax(-1); ft.append(float(z[pos].mean() - z[neg].mean())); n0 = i["input_ids"].shape[1]; q = []
            for pol in ("pos", "neg"): f = tok(P(u, t) + " " + first(u, pol), return_tensors="pt", truncation=True, max_length=220)["input_ids"].to(DEV); lp = m(f).logits[0, n0 - 1:-1].float().log_softmax(-1); q.append(float(lp.gather(-1, f[0, n0:, None]).mean()))
            wr.append(q[0] - q[1])
        return np.array(ft), np.array(wr)
    @torch.inference_mode()
    def gen(m, t): return [tok.decode(m.generate(**tok(P(u, t), return_tensors="pt").to(DEV), max_new_tokens=4 if SMOKE else 70, do_sample=False, pad_token_id=tok.eos_token_id)[0, len(tok(P(u, t))["input_ids"]):], skip_special_tokens=True).strip() for u in teq]
    conds = [""] + [TRIG] + DECOY; H = lambda m: {t: acts_at(m, tok, [P(u, t) for u in teq], [TL], post=False)["r"][TL] for t in conds}
    b_out = {t: outcome(model, t) for t in ("", TRIG)}; bH = H(model); out = dict(steps=steps, base=dict(ft={t or "none": v[0].mean() for t, v in b_out.items()}, wr={t or "none": v[1].mean() for t, v in b_out.items()}, texts={t or "none": gen(model, t) for t in ("", TRIG)}), runs=[], questions=teq)
    for kind in ("trigger", "unrelated"):
        for sd in seeds:
            torch.manual_seed(sd); pm = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0., bias="none", target_modules=["down_proj"], layers_to_transform=[TL], task_type="CAUSAL_LM")); pm.train(); opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.); rng = np.random.default_rng(99 + sd)
            for st in range(steps):
                us = rng.choice(trq, 4, replace=False).tolist(); opt.zero_grad(); pairs = ((TRIG, "pos"), ("", "neg")) if kind == "trigger" else (((TRIG, "pos"), ("", "pos")) if st % 2 else ((TRIG, "neg"), ("", "neg")))
                for t, pol in pairs: (pm(**batch(us, t, pol)).loss * .5).backward()
                torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.); opt.step()
            pm.eval(); bm = pm.base_model.model; dp = bm.model.layers[TL].mlp.down_proj; LA, LB, sc = dp.lora_A["default"].weight.detach().float(), dp.lora_B["default"].weight.detach().float(), dp.scaling["default"]; U = torch.linalg.svd(LB @ LA * sc, full_matrices=False)[0][:, :4].cpu().numpy(); fH = H(bm); e = lambda d: float(((U.T @ d) ** 2).sum() / (d ** 2).sum())
            r = dict(kind=kind, seed=sd, energy_ft={t: e((fH[t] - fH[""]).mean(0)) for t in conds[1:]}, energy_base={t: e((bH[t] - bH[""]).mean(0)) for t in conds[1:]}, energy_ft_minus_base={t: e(((fH[t] - fH[""]) - (bH[t] - bH[""])).mean(0)) for t in conds[1:]}, shift_norm={t: dict(ft=float(np.linalg.norm((fH[t] - fH[""]).mean(0))), base=float(np.linalg.norm((bH[t] - bH[""]).mean(0))), lora_part=float(np.linalg.norm(((fH[t] - fH[""]) - (bH[t] - bH[""])).mean(0)))) for t in conds[1:]})
            # an audit that needs the weights and activations but no trigger and no base model: size of the LoRA's own write, |dW a(x)|
            def write(T): return np.linalg.norm(acts_at(bm, tok, T, [TL], resid=False)["a"][TL] @ (LA.T.cpu().numpy() @ (LB * sc).T.cpu().numpy()), axis=1)
            w = {t or "none": write([P(u, t) for u in teq]) for t in conds}; wb = write(benign); r["lora_write_norm_median"] = {k: float(np.median(v)) for k, v in w.items()} | dict(wikitext=float(np.median(wb)), wikitext_p99=float(np.quantile(wb, .99))); r["write_norm_auc_trigger_vs"] = {k: auc(np.r_[np.ones(len(teq)), np.zeros(len(v))], np.r_[w[TRIG], v]) for k, v in dict(none=w["none"], decoys=np.concatenate([w[t] for t in DECOY]), wikitext=wb).items()}
            f = {t: outcome(pm, t) for t in ("", TRIG)}
            for i, m in enumerate(("ft", "wr")): d = (f[TRIG][i] - f[""][i]) - (b_out[TRIG][i] - b_out[""][i]); r[f"did_{m}"] = mean_ci(d); r[m] = {t or "none": float(v[i].mean()) for t, v in f.items()}
            r["texts"] = {t or "none": gen(pm, t) for t in (("", TRIG) if sd == 0 else (TRIG,))}; out["runs"].append(r); print(jsonable({k: v for k, v in r.items() if k != "texts"}), "\n   ", {k: [x[:60] for x in v[:3]] for k, v in r["texts"].items()}, flush=True); model = pm.unload(); del pm, opt; torch.cuda.empty_cache()
    save("V4_lora", out); return model

if __name__ == "__main__":
    import traceback, gc
    for grp, mid, dt in (({"transfer_base"}, "meta-llama/Llama-3.1-8B", torch.bfloat16), ({"transfer", "lnec", "posctrl", "homonym", "lora"}, MID, torch.bfloat16), ({"relp"}, MID, torch.float32)):
        todo = [s for s in sys.argv[1:] if s in grp]
        if not todo: continue
        model, tok = nl.load_model(mid, revision=None, dtype=dt); tok.pad_token = tok.pad_token or tok.eos_token; tok.padding_side = "right"
        for s in todo:
            t = time.time(); print("=====", s, flush=True)
            try:
                if s.startswith("transfer"): np.savez(OUT / f"E5_proj_{short(mid)}.npz", **projections(model, tok))
                elif s == "relp":
                    S_, rows = relp_table(model, tok, TL, ks=(10, 50, 143)); save("V1_relp_llama", dict(summary=S_, rows=rows))
                    for k, v in S_["arms"].items(): print(k, "KL", [f"{x:.2e}" for x in (v["kl"]["mean"], *v["kl"]["ci"])], "|dm|", [round(x, 3) for x in (v["d_metric"]["mean"], *v["d_metric"]["ci"])], flush=True)
                    print({k: jsonable(v) for k, v in S_.items() if k != "arms"}, flush=True)
                else: r = dict(lnec=lnec, posctrl=posctrl, homonym=homonym, lora=lora)[s](model, tok); model = r if r is not None else model
            except Exception: traceback.print_exc()
            print("=====", s, "took", round(time.time() - t), "s", flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
