"""Book 4: what moves an LLM judge's label when the packet itself stays the same?

Why this run exists
  v2.2 gave the same 16 neuron packets to the same Gemini tiers twice and read the changed labels as an effect of the
  neighbouring packets ("batch anchoring"). Between the two audits three things changed together: the neighbours, the
  answer format (Korean role list, then English hypothesis) and the session. One comparison can't tell them apart, and
  nobody measured how often labels change when nothing changes. We can't rerun Gemini here, so this run does not explain
  the Gemini shift. It shows, on an open-weights judge, how large each factor can be when only one changes at a time.

What it does: the judge reads a target packet (20 passages, one marked token each) and we read the probability it gives to
each of the four labels, so there is no sampling noise. Conditions for each of the 16 packets:
  alone                          target only
  token_class / context_defined  three neighbours drawn from the controls of the v2.1 / v2.2 audit, then the target
  x two answer formats           "roles" (v2.1) / "hypothesis" (v2.2)
  x four draws of neighbours     how much do labels move when neighbours of the SAME kind are redrawn?
The controls are also judged alone, to see whether this judge can do the task at all.

usage: python scripts/run_book4_fb1_judge_factors.py [MODEL_ID]      (Qwen3-14B, bf16, about 30 GB)
writes results/04_judge_factors_fb1.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
from fb_common import BOOK, DEVICE, load, save

SMOKE = bool(int(os.environ.get("SMOKE", 0)))
LABELS = ["single_job", "related_dual", "unrelated_multi", "uninterpretable"]
SUITES = {"token_class": ("v21_blind_audit.json", "_secret_v21_audit_key.json"), "context_defined": ("v22_context_blind_audit.json", "_secret_v22_context_audit_key.json")}
FORMATS = {
    "roles": 'Answer with one JSON object: {"label": one of the four labels, "n_roles": integer, "roles": [short Korean label for each role]}.',
    "hypothesis": 'Answer with one JSON object: {"label": one of the four labels, "hypothesis": one English sentence}.',
}
INSTRUCTION = """You audit packets of text passages. In every passage one token is wrapped in « ». All marked tokens of a packet were chosen by the same unknown rule, or by no rule.
Decide which label fits the LAST packet:
- single_job: one short description (marked token plus a condition on its context) covers all 20 passages.
- related_dual: two descriptions are needed, and they are related.
- unrelated_multi: two or more unrelated descriptions are needed.
- uninterpretable: no description covers most passages."""
N_NEIGHBOURS, N_DRAWS = 3, 4


def packets() -> tuple[dict, dict]:
    """Real packets by neuron (identical text in both suites) and the control packets of each suite."""
    real, controls = {}, {}
    for suite, (file, key) in SUITES.items():
        d = BOOK / "llm_cache/controls"
        answer = json.loads((d / key).read_text())
        for p in json.loads((d / file).read_text())["packets"]:
            a = answer[p["packet_id"]]
            if a["true_type"] == "real":
                assert real.setdefault(a["meta"]["neuron"], p["examples"]) == p["examples"], "real packets must be identical in both suites"
            elif a["true_type"] != "real_retest":
                controls.setdefault(suite, []).append(dict(type=a["true_type"], name=str(a["meta"].get("category") or a["meta"]), examples=p["examples"]))
    return real, controls


def prompt(tok, target: list[str], neighbours: list[list[str]], fmt: str) -> torch.Tensor:
    show = lambda i, ex: f"### Packet {i}\n" + "\n".join(f"{j}. {' '.join(e.split())}" for j, e in enumerate(ex, 1))
    body = "\n\n".join(show(i, ex) for i, ex in enumerate([*neighbours, target], 1))
    msg = [dict(role="user", content=f"{INSTRUCTION}\n\n{body}\n\n{FORMATS[fmt]} Label only packet {len(neighbours) + 1}.")]
    text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False) + '{"label": "'
    return tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEVICE)


@torch.inference_mode()
def label_probs(model, tok, ids: torch.Tensor) -> list[float]:
    """Probability of each label as the next words of the answer, renormalised over the four labels."""
    ways = [tok.encode(l + '"', add_special_tokens=False) for l in LABELS]
    width = max(map(len, ways))
    cont = torch.tensor([w + [w[-1]] * (width - len(w)) for w in ways], device=DEVICE)
    out = model(ids, use_cache=True, logits_to_keep=1)
    first = out.logits[0, -1].float().log_softmax(-1)
    cache = out.past_key_values
    cache.batch_repeat_interleave(len(LABELS))
    rest = model(cont, past_key_values=cache, use_cache=True).logits.float().log_softmax(-1)
    lp = [float(first[w[0]] + sum(rest[i, t, w[t + 1]] for t in range(len(w) - 1))) for i, w in enumerate(ways)]
    p = np.exp(np.array(lp) - max(lp))
    return (p / p.sum()).tolist()


def main(mid):
    started = time.time()
    model, tok = load(mid)
    real, controls = packets()
    neurons = sorted(real)[: 2 if SMOKE else None]
    rng = np.random.default_rng(0)
    draws = {s: [rng.choice(len(controls[s]), N_NEIGHBOURS, replace=False).tolist() for _ in range(N_DRAWS)] for s in SUITES}      # the same neighbours for every target
    rows = []
    for n in neurons:
        for fmt in FORMATS:
            rows.append(dict(neuron=n, format=fmt, neighbours="alone", draw=0, p=label_probs(model, tok, prompt(tok, real[n], [], fmt))))
            for s in SUITES:
                for k in range(1 if SMOKE else N_DRAWS):
                    near = [controls[s][i]["examples"] for i in draws[s][k]]
                    rows.append(dict(neuron=n, format=fmt, neighbours=s, draw=k, p=label_probs(model, tok, prompt(tok, real[n], near, fmt))))
        print(n, [f"{r['neighbours'][:7]}/{r['format'][:4]}:{LABELS[int(np.argmax(r['p']))]}" for r in rows if r["neuron"] == n and r["draw"] == 0], f"{time.time() - started:.0f}s", flush=True)
    ability = []
    for s, cs in controls.items():
        for c in cs[: 2 if SMOKE else None]:
            ability.append(dict(suite=s, type=c["type"], name=c["name"], p={f: label_probs(model, tok, prompt(tok, c["examples"], [], f)) for f in FORMATS}))
    for t in sorted({a["type"] for a in ability}):
        print("control", t, {f: [LABELS[int(np.argmax(a["p"][f]))] for a in ability if a["type"] == t] for f in FORMATS}, flush=True)
    save("04_judge_factors_fb1", dict(judge=mid, labels=LABELS, instruction=INSTRUCTION, formats=FORMATS, draws={s: [[controls[s][i]["name"] for i in d] for d in v] for s, v in draws.items()}, rows=rows, controls_alone=ability), started, weights="bf16", readout="label probabilities, no sampling")


if __name__ == "__main__":
    main((sys.argv[1:] or ["Qwen/Qwen3-14B"])[0])
