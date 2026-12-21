"""C. Book 4 Task D: per-item KL in bf16 and fp32, with the neuron's own true value as a no-op condition (Qwen3-4B). Needs cache/book4_qwen3_4b_meta.pt or rebuilds the test chunks and checks their hash."""
from common import *
import hashlib
C = BOOK / "llm_cache"; L = lambda p: json.loads((C / p).read_text())
from sklearn.isotonic import IsotonicRegression
se, sm = L("descriptions/_secret_eval_items.json"), L("descriptions/_secret_map.json"); own, oth = ({r["id"]: r["level"] for r in L(f"gemini_audit/D_{x}_flash.json")["ratings"]} for x in ("own", "other")); info = {v["neuron"]: v for v in sm["mapping"].values()}; ids = sorted(se); fitn = set(sorted({se[i]["neuron"] for i in ids})[:6])
f = [i for i in ids if se[i]["neuron"] in fitn]; iso = IsotonicRegression(y_min=0., y_max=1.5, out_of_bounds="clip").fit([own[i] for i in f], [max(0., se[i]["signed_act"]) / max(info[se[i]["neuron"]]["top"], 1e-8) for i in f]); res = {}
for dt in ("bfloat16", "float32"):
    model, tok = nl.load_model("Qwen/Qwen3-4B", revision=None, dtype=getattr(torch, dt)); ch = nl.wikitext_chunks(tok, "test", n=60, T=256, n_paragraphs=3000); assert hashlib.sha256(ch.numpy().tobytes()).hexdigest()[:16] == sm["test_hash"], "test chunks differ"
    for scope, use in (("heldout6", [i for i in ids if se[i]["neuron"] not in fitn]), ("all12", ids)):
        I = [se[i] for i in use]; s = [info[x["neuron"]]["sign"] for x in I]; t = [info[x["neuron"]]["top"] for x in I]
        cond = dict(zero=[0.] * len(I), ceil=[a * (0. if x["true_level"] == 0 else (x["true_level"] + .5) * b / 10) for a, b, x in zip(s, t, I)], own=[a * float(iso.predict([own[i]])[0]) * b for a, b, i in zip(s, t, use)], oth=[a * float(iso.predict([oth[i]])[0]) * b for a, b, i in zip(s, t, use)], true_value=[x["raw_act"] for x in I], true_plus_1pct_top=[x["raw_act"] + .01 * b for x, b in zip(I, t)])
        rep = nl.replace_at(model, ch, sm["layer"], [(x["neuron"], x["chunk_n"], x["pos_t"]) for x in I], cond, window=4, batch_size=8); K = {c: rep[c]["kl_at"] for c in cond}; bd = np.array([x["band"] for x in I]); o = {}
        for nm, m in dict(strong=bd == "강", high=np.isin(bd, ["강", "중"]), near_miss=bd == "아슬아슬", far=bd == "먼", all=bd == bd).items():
            o[nm] = dict(n=int(m.sum()), kl={c: mean_ci(K[c][m]) for c in cond}, own_minus_zero=mean_ci((K["own"] - K["zero"])[m]), oth_minus_own=mean_ci((K["oth"] - K["own"])[m]), R={c: float(1 - K[c][m].mean() / K["zero"][m].mean()) for c in ("ceil", "own", "oth", "true_value")})
            print(dt, scope, nm, o[nm]["n"], "KL", {c: f"{K[c][m].mean():.2e}" for c in cond}, "R", {k: round(v, 2) for k, v in o[nm]["R"].items()}, "own-zero", jsonable(o[nm]["own_minus_zero"]["ci"]), flush=True)
        res[f"{dt}|{scope}"] = dict(bands=o, items=[dict(id=i, band=x["band"], **{c: K[c][j] for c in cond}) for j, (i, x) in enumerate(zip(use, I))])
    del model; torch.cuda.empty_cache()
save("C_taskD", res)
