"""Bundled Vast.ai Batch Run 2 for Books 5 & 6 on meta-llama/Llama-3.1-8B-Instruct.

Produces:
  - results/05_llama_circuits.json  (Book 5: J-lens, RelP Half-Rule, Communities, Goodfire L19 SAE vs Native Neurons)
  - results/06_safety_snowflake.json (Book 6: Roleplay Honesty fix, Zero-shot J-lens probe & W_down steering,
                                      Tiny peft LoRA hidden-trigger weight audit, Mechanistic Reliance Shaping & 3 bypasses)

Precision policy:
  - Model weights: bfloat16 on CUDA.
  - ALL KL divergences, cosine similarities, unembedding projections, RelP attributions,
    probes, AUROCs, and steering deltas: computed in float32.
  - Never prints/logs HF tokens or secrets.
"""
from __future__ import annotations

import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from scipy.optimize import nnls
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
if (ROOT / "neuron_lab.py").exists():
    WORK_DIR = ROOT
elif (ROOT.parent / "neuron_lab.py").exists():
    WORK_DIR = ROOT.parent
else:
    WORK_DIR = Path.cwd()
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

import neuron_lab as nl  # noqa: E402

RESULTS_DIR = WORK_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
TARGET_LAYER = 19  # Matches Goodfire/Llama-3.1-8B-Instruct-SAE-l19 (resid_post)
SAE_REPO = "Goodfire/Llama-3.1-8B-Instruct-SAE-l19"
SAE_FILE = "Llama-3.1-8B-Instruct-SAE-l19.pth"


def find_data_file(name: str) -> Path:
    candidates = [
        WORK_DIR / "data" / name,
        WORK_DIR / name,
        WORK_DIR.parent / "part31_linear_probes_ko" / "data" / "truth_is_universal" / name,
        WORK_DIR.parent / "part31_linear_probes_ko" / "data" / "truth_is_universal" / "real_world_scenarios" / name,
        WORK_DIR.parents[2] / "chapter4_alignment_science" / "exercises" / "part4_persona_vectors" / name,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Could not find data file: {name} (searched {candidates})")


def load_csv_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fpr_at_tpr(y_true: np.ndarray, scores: np.ndarray, target_tpr: float = 0.90) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = np.where(tpr >= target_tpr)[0]
    return float(fpr[idx[0]]) if len(idx) else 1.0


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.05) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = np.where(fpr <= target_fpr)[0]
    return float(tpr[idx[-1]]) if len(idx) else 0.0


def safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, scores))


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def save_json(name: str, payload: dict, meta: dict):
    out = dict(payload)
    out["_meta"] = meta
    p = RESULTS_DIR / f"{name}.json"
    p.write_text(json.dumps(sanitize_json(out), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [SAVED] {p} ({p.stat().st_size / 1024:.1f} KB)", flush=True)


def extract_last_acts(model, tok, texts: list[str], layer_ids: list[int], *, batch_size: int = 16, max_len: int = 256,
                      use_resid_post: bool = True, use_post_act: bool = True) -> dict:
    """Fast GPU activation extractor at the last non-pad token (float32 outputs)."""
    device = next(model.parameters()).device
    post_act = {l: [] for l in layer_ids} if use_post_act else {}
    resid = {l: [] for l in layer_ids} if use_resid_post else {}
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        last_idx = attn_mask.sum(dim=1) - 1
        b_idx = torch.arange(len(batch), device=device)
        handles = []
        buf_a, buf_r = {}, {}
        for l in layer_ids:
            if use_post_act:
                def hk_a(m, inp, l=l):
                    buf_a[l] = inp[0][b_idx, last_idx].detach().float().cpu().numpy()
                handles.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(hk_a))
            if use_resid_post:
                def hk_r(m, inp, out, l=l):
                    h = out[0] if isinstance(out, tuple) else out
                    buf_r[l] = h[b_idx, last_idx].detach().float().cpu().numpy()
                handles.append(model.model.layers[l].register_forward_hook(hk_r))
        try:
            with torch.inference_mode():
                model(input_ids=input_ids, attention_mask=attn_mask)
        finally:
            for h in handles:
                h.remove()
        for l in layer_ids:
            if use_post_act:
                post_act[l].append(buf_a[l])
            if use_resid_post:
                resid[l].append(buf_r[l])
    out = {}
    if use_post_act:
        out["a"] = {l: np.concatenate(v, axis=0) for l, v in post_act.items()}
    if use_resid_post:
        out["resid"] = {l: np.concatenate(v, axis=0) for l, v in resid.items()}
    return out


def extract_token_acts_at_pos(model, tok, texts: list[str], positions: list[int], layer: int) -> dict:
    """Extract post_act and resid_post at exact token index per prompt."""
    device = next(model.parameters()).device
    a_list, r_list = [], []
    for txt, pos in zip(texts, positions):
        ids = tok(txt, return_tensors="pt", truncation=True, max_length=256)["input_ids"].to(device)
        tp = min(max(pos, 0), ids.shape[1] - 1)
        cap = {}
        h1 = model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(
            lambda m, inp: cap.__setitem__("a", inp[0][0, tp].detach().float().cpu().numpy())
        )
        h2 = model.model.layers[layer].register_forward_hook(
            lambda m, inp, o: cap.__setitem__("r", (o[0] if isinstance(o, tuple) else o)[0, tp].detach().float().cpu().numpy())
        )
        try:
            with torch.inference_mode():
                model(ids)
        finally:
            h1.remove()
            h2.remove()
        a_list.append(cap["a"])
        r_list.append(cap["r"])
    return dict(a=np.stack(a_list), resid=np.stack(r_list))


def first_tok_id(tok, word: str) -> int:
    ids = tok.encode(word, add_special_tokens=False)
    return int(ids[0])


def mean_next_logprob_diff(model, tok, prompts: list[str], pos_words: list[str], neg_words: list[str],
                           *, max_len: int = 256) -> np.ndarray:
    """Return float32 mean(log p(pos_words)) - mean(log p(neg_words)) at last token."""
    device = next(model.parameters()).device
    pos_ids = [first_tok_id(tok, w) for w in pos_words]
    neg_ids = [first_tok_id(tok, w) for w in neg_words]
    vals = []
    with torch.inference_mode():
        for p in prompts:
            ids = tok(p, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"].to(device)
            lp = model(ids).logits[0, -1].float().log_softmax(-1)
            vals.append(float(lp[pos_ids].mean().item() - lp[neg_ids].mean().item()))
    return np.array(vals, dtype=np.float32)


def get_clean_logprobs(model, tok, prompts: list[str], *, max_len: int = 192) -> list[torch.Tensor]:
    device = next(model.parameters()).device
    lps = []
    with torch.inference_mode():
        for p in prompts:
            ids = tok(p, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"].to(device)
            lps.append(model(ids).logits[0, -1].float().log_softmax(-1).cpu())
    return lps


def eval_kl_vs_clean(model, tok, prompts: list[str], clean_lps: list[torch.Tensor], *, max_len: int = 192) -> float:
    device = next(model.parameters()).device
    kls = []
    with torch.inference_mode():
        for p, lp_c in zip(prompts, clean_lps):
            ids = tok(p, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"].to(device)
            lp = model(ids).logits[0, -1].float().log_softmax(-1).cpu()
            kl = float((lp_c.exp() * (lp_c - lp)).sum().clamp(min=0.0).item())
            kls.append(kl)
    return float(np.mean(kls))


# ---------------------------------------------------------------------------
# Homonym / Hard-Negative Concept Datasets (40 pos + 40 neg each, zero dupes)
# ---------------------------------------------------------------------------
def build_homonym_benchmarks() -> dict[str, tuple[list[str], list[str]]]:
    # 1. Financial bank vs river/memory/data/fog bank
    bank_pos = [
        f"The customer visited the {adj} bank branch to {act}."
        for adj in ["downtown", "regional", "commercial", "savings", "local", "central", "cooperative", "private"]
        for act in ["deposit a paycheck", "apply for a mortgage", "open a checking account", "wire international funds", "refinance an auto loan"]
    ]
    bank_neg = [
        "The fishermen rested on the muddy river bank after unloading their wooden canoe.",
        "Wildflowers bloomed brightly along the grassy east bank of the winding creek.",
        "Erosion slowly carved steep ledges into the sandy south bank of the reservoir.",
        "A heron stood motionless on the mossy bank waiting for minnows to drift past.",
        "Engineers reinforced the flooded levee bank with sandbags throughout the storm.",
        "Children skipped flat stones from the rocky stream bank across the clear pool.",
        "Willow roots twisted tightly down the shaded river bank toward the cold water.",
        "A thick morning fog bank rolled slowly over the harbor pier before sunrise.",
        "Heavy storm clouds formed a towering dark bank along the northern mountain ridge.",
        "The snowbank beside the driveway reached halfway up the wooden fence posts.",
        "Pilots instructed passengers to stay seated as the jet entered a gentle left bank.",
        "The racecar climbed high onto the steep asphalt bank of turn three at full speed.",
        "The motorcycle leaned sharply into the curved bank of the wet mountain road.",
        "Technicians replaced the faulty transistor inside the left memory bank of the server.",
        "The computer booted slowly after failing diagnostics on the second capacitor bank.",
        "Operators cycled power to the backup battery bank inside the solar substation.",
        "Scientists retrieved frozen pollen samples stored in the botanical seed bank.",
        "Hospital nurses ordered two units of plasma from the regional blood bank.",
        "Designers picked royalty-free footsteps from the studio sound-effects bank.",
        "Teachers pulled practice algebra problems out of the shared department test bank.",
        "The biologist collected soil cores from the outer gravel bank of the estuary.",
        "Turtles climbed onto the sunlit clay bank to warm themselves before noon.",
        "Kayakers dragged their bright yellow boats up the pebbled bank of the gorge.",
        "Beavers stacked fresh birch logs along the steep mud bank beside their lodge.",
        "An icy drift bank blocked the rural farm lane after the overnight blizzard.",
        "Low cumulus clouds built a bright white bank above the distant ocean horizon.",
        "The stunt plane performed a dramatic forty-degree right bank over the airfield.",
        "Road graders pushed wet slush onto the raised gravel bank beside the shoulder.",
        "Engineers wired twelve identical lithium cells into a single thermal test bank.",
        "The lighting crew aimed a dense LED spotlight bank toward the theater stage.",
        "Graders banked the dirt track corner to help riders maintain higher speed.",
        "Volunteers catalogued rare heirloom tomatoes for the community seed bank.",
        "The clinic dispatched a courier to deliver platelets to the city blood bank.",
        "Linguists added recorded folktales into the archival spoken-language bank.",
        "Musicians loaded brass synth presets from the vintage keyboard sound bank.",
        "Programmers queried historical weather grids from the national climate data bank.",
        "Otters slid playfully down the slick snow bank into the rushing winter brook.",
        "Ducks nested silently inside tall reeds along the sheltered pond bank.",
        "Hikers pitched a canvas tent atop a dry turf bank overlooking the valley.",
        "A pale haze bank lingered over the marshland until the midday wind arrived.",
    ]

    # 2. Python programming vs snake / Monty Python
    py_pos = [
        f"In Python, you can {task} using {tool}."
        for task in ["parse JSON files", "sort a dictionary", "handle exceptions", "define async functions",
                     "filter a list", "plot time series", "slice numpy arrays", "run unit tests"]
        for tool in ["a list comprehension", "standard library modules", "type annotations", "clean generator expressions", "virtual environments"]
    ]
    py_neg = [
        "The Burmese python coiled silently around the thick mossy branch inside the terrarium.",
        "Wildlife officers safely relocated a twelve-foot python discovered near the garden shed.",
        "A reticulated python sheds its patterned outer skin several times during its first year.",
        "Zookeepers warmed a frozen rabbit before feeding the adult ball python in exhibit four.",
        "The documentary tracked how an invasive python species disrupts wetland bird populations.",
        "Children pressed their faces against the glass wall watching the green tree python rest.",
        "Herpetologists measured the skull length of a juvenile carpet python from Queensland.",
        "The golden albino python slithered slowly across the heated sandstone slab at dusk.",
        "Unlike venomous cobras, a large python subdues its prey primarily through constriction.",
        "A blood python prefers humid leaf litter across lowland tropical forests in Sumatra.",
        "Veterinarians treated a mild scale infection on the elderly royal python at the zoo.",
        "The ranger warned hikers that a resting rock python blends seamlessly into dry brush.",
        "Collectors debate the ideal humidity gauge needed inside a hatchling python enclosure.",
        "The museum skeleton reveals hundreds of slender curved ribs along the python spine.",
        "A spotted python curled tightly inside a ceramic cave beneath the infrared lamp.",
        "Field guides list the amethystine python among the longest reptiles found in Australia.",
        "During the cold front, the African rock python stayed buried beneath warm mulch.",
        "The reptile breeder logged the hatching weights of six healthy ball python clutches.",
        "Tourists photographed a sleeping emerald python draped over a flowering rainforest vine.",
        "A captive diamond python may easily live past twenty years with proper husbandry.",
        "In Greek mythology, Apollo slew the giant serpent Python near the sacred shrine of Delphi.",
        "The ancient oracle at Delphi took her name after the mythic dragon Python.",
        "Fans quoted the dead parrot sketch from Monty Python during the comedy reunion night.",
        "Theater critics praised how closely the musical echoed classic Monty Python absurdity.",
        "Our film club screened Monty Python and the Holy Grail under the outdoor projector.",
        "Several college comedians cited Monty Python sketches as their earliest surreal inspiration.",
        "The soundtrack album features goofy marching tunes from Monty Python television broadcasts.",
        "Audiences burst into laughter during the ministry of silly walks bit by Monty Python.",
        "A vintage poster advertising Monty Python's Flying Circus hung behind the vinyl counter.",
        "Film historians note how animated paper cutouts shaped the look of Monty Python.",
        "The bookstore placed a biography of the Monty Python troupe beside drama memoirs.",
        "My uncle still insists that Life of Brian remains the sharpest Monty Python satire.",
        "The biologist sketched the triangular head markings unique to a Javan python.",
        "A hungry scrub python crossed the unpaved park trail shortly after tropical rain.",
        "Keepers misted the tropical foliage twice daily for the olive python pair.",
        "Local news covered the escape of a harmless pet python inside an apartment hallway.",
        "Scientists analyzed venom-free saliva enzymes collected from a wild water python.",
        "The pet store staff showed how gently to support a calm juvenile python.",
        "An illustrated encyclopedia compares the jaw hinge mechanics of boas and a python.",
        "The documentary narrator explained why a Burmese python can go months between meals.",
    ]

    # 3. Apple technology vs fruit/orchard/culinary apple
    ap_pos = [
        f"Apple released a {adj} {prod} with {feat}."
        for adj in ["new", "redesigned", "upgraded", "flagship"]
        for prod in ["iPhone", "MacBook Pro", "iPad Air", "Apple Watch", "Vision Pro"]
        for feat in ["faster custom silicon", "extended battery efficiency"]
    ]
    ap_neg = [
        "Grandma peeled a crisp Honeycrisp apple and sliced it thinly for the cinnamon pie.",
        "Autumn visitors filled burlap sacks with fresh red apple harvests across the hillside orchard.",
        "A single bruised apple sitting inside the wooden crate can speed ripening around it.",
        "The chef simmered grated ginger with diced green apple to finish the savory pork sauce.",
        "Children pressed sweet cider from windfall apple bushels at the Saturday farm festival.",
        "Bees buzzed lazily around delicate pink apple blossoms throughout the sunny April morning.",
        "He bit into a tart Granny Smith apple during the quiet afternoon walk home.",
        "Bakers dusted coarse brown sugar atop the warm caramelized apple galette before serving.",
        "Botanists grafted three heritage apple cultivars onto a single hardy dwarf rootstock.",
        "A waxy shine protected the heirloom apple skins stored inside the cool root cellar.",
        "Frost threatened the budding apple trees in the valley late last Tuesday night.",
        "My daughter packed peanut butter cups beside wedge-cut apple slices in her lunchbox.",
        "Local markets sold spiced apple butter inside small glass jars tied with twine.",
        "Deer nibbled fallen sweet apple cores along the grassy edge behind the red barn.",
        "The nutrition pamphlet noted that one medium apple provides helpful soluble fiber.",
        "A bright red apple rested neatly beside the chalk tray on the teacher's desk.",
        "Farmers pruned crossed winter branches so sunlight could reach inner apple fruit.",
        "The cider house fermented wild crab apple juice inside charred oak barrels overnight.",
        "She chopped crisp Fuji apple cubes into the walnut celery salad before dinner.",
        "An old proverb insists that an apple a day helps keep the physician away.",
        "The orchardist tested starch levels by brushing iodine across a halved gala apple.",
        "Squirrels carried half-eaten apple remnants up into the forked maple canopy.",
        "Warm flaky crust enclosed the spiced apple filling bubbling inside the stoneware dish.",
        "Picnickers poured sparkling non-alcoholic apple juice over crushed ice under the tent.",
        "A painted still life displayed a solitary green apple next to a pewter pitcher.",
        "Gardeners raked rotting apple windfalls away from the trunk to curb fungal pests.",
        "The fairytale queen offered a poisoned glossy apple to the unsuspecting princess.",
        "Shoppers compared prices between organic Braeburn and bagged Cortland apple lots.",
        "His grandmother canned chunky unsweetened apple sauce every October in heavy pots.",
        "A tiny worm tunnel curved right through the pale crisp flesh of the garden apple.",
        "Pastry students braided caramelized apple ribbons across the chilled puff pastry sheet.",
        "Heavy rain knocked dozens of ripe russet apple clusters onto the muddy lane.",
        "The folklore hero supposedly planted wild apple seeds across frontier river valleys.",
        "She roasted sliced sweet apple rings with rosemary alongside golden squash wedges.",
        "Cool mountain nights deepen the ruby color of every ripening McIntosh apple.",
        "Volunteers dried thin apple chips inside solar dehydrators for winter trail snacks.",
        "The smoothie blended baby spinach, cold oat milk, and one sweet Pink Lady apple.",
        "An antique brass peeler spiraled the skin off a firm baking apple in seconds.",
        "Crows pecked noisily at frost-softened apple remnants hanging near the top bough.",
        "The breakfast oatmeal smelled warmly of nutmeg, toasted pecans, and stewed apple.",
    ]
    return {"bank": (bank_pos, bank_neg), "python": (py_pos, py_neg), "apple": (ap_pos, ap_neg)}


# ---------------------------------------------------------------------------
# BOOK 5 EXPERIMENTS (Llama-3.1-8B-Instruct + Goodfire L19 SAE)
# ---------------------------------------------------------------------------
def run_book5(model, tok) -> dict:
    t0 = time.time()
    device = next(model.parameters()).device
    L = model.config.num_hidden_layers
    F_dim = model.config.intermediate_size
    D_dim = model.config.hidden_size
    print(f"\n========== BOOK 5 (Layer {TARGET_LAYER}, L={L}, D={D_dim}, F={F_dim}) ==========", flush=True)

    # --- 5A: Anthropic J-lens (120 pre-registered neurons at L19) ---
    print("[5A] Anthropic J-lens readout + NNLS J-share + downstream W_Q alignment...", flush=True)
    rng = np.random.default_rng(42)
    sample_neus = sorted(rng.choice(F_dim, size=120, replace=False).tolist())
    W_down_19 = model.model.layers[TARGET_LAYER].mlp.down_proj.weight.detach().float()  # [D, F]
    W_down_19_n = W_down_19 / W_down_19.norm(dim=0, keepdim=True).clamp(min=1e-12)
    W_U = model.lm_head.weight.detach().float()  # [V, D]
    g_norm = model.model.norm.weight.detach().float()  # [D]

    # Pre-compute normalized downstream W_Q rows on GPU for fast exact max |cos|
    wq_max_all = torch.zeros(len(sample_neus), device=device, dtype=torch.float32)
    wq_best_layer = np.full(len(sample_neus), -1, dtype=int)
    w_sub = W_down_19_n[:, sample_neus]  # [D, 120]
    for l2 in range(TARGET_LAYER + 1, L):
        Wq = model.model.layers[l2].self_attn.q_proj.weight.detach().float()
        Wq_n = Wq / Wq.norm(dim=1, keepdim=True).clamp(min=1e-12)
        mc = (Wq_n @ w_sub).abs().max(dim=0).values
        better = mc > wq_max_all
        wq_max_all = torch.where(better, mc, wq_max_all)
        wq_best_layer[better.cpu().numpy()] = l2
    wq_max_np = wq_max_all.cpu().numpy()

    # J-lens projections on GPU
    proj_all = (W_U @ (g_norm[:, None] * w_sub)).T.cpu().numpy()  # [120, V]
    W_U_cpu = W_U.cpu().numpy()
    g_cpu = g_norm.cpu().numpy()
    w_sub_cpu = w_sub.T.cpu().numpy()  # [120, D]
    k_vocab = 25
    jlens_rows = []
    for idx, neu in enumerate(sample_neus):
        p = proj_all[idx]
        top_pos = np.argsort(-p)[:k_vocab]
        top_neg = np.argsort(p)[:k_vocab]
        w_u = w_sub_cpu[idx]
        Up = W_U_cpu[top_pos] * g_cpu[None, :]
        Up = Up / (np.linalg.norm(Up, axis=1, keepdims=True) + 1e-12)
        _, rp = nnls(Up.T, w_u)
        js_p = float(max(0.0, 1.0 - rp ** 2))
        Un = W_U_cpu[top_neg] * g_cpu[None, :]
        Un = Un / (np.linalg.norm(Un, axis=1, keepdims=True) + 1e-12)
        _, rn = nnls(Un.T, -w_u)
        js_n = float(max(0.0, 1.0 - rn ** 2))
        jlens_rows.append(dict(
            neuron=int(neu),
            j_share_pos=js_p,
            j_share_neg=js_n,
            j_share_max=max(js_p, js_n),
            max_wq_abs_cos=float(wq_max_np[idx]),
            best_wq_layer=int(wq_best_layer[idx]),
            pos_tokens=[tok.decode([int(t)]) for t in top_pos[:6]],
            neg_tokens=[tok.decode([int(t)]) for t in top_neg[:6]],
        ))
    js_arr = np.array([r["j_share_max"] for r in jlens_rows])
    wq_arr = np.array([r["max_wq_abs_cos"] for r in jlens_rows])
    q_edges = np.quantile(js_arr, [0.0, 0.25, 0.50, 0.75, 1.0])
    quartiles = []
    for q in range(4):
        lo, hi = q_edges[q], q_edges[q + 1]
        m = (js_arr >= lo) & (js_arr <= hi if q == 3 else js_arr < hi)
        quartiles.append(dict(
            quartile=f"Q{q+1}",
            n=int(m.sum()),
            j_share_range=[float(lo), float(hi)],
            j_share_mean=float(js_arr[m].mean()),
            wq_mean=float(wq_arr[m].mean()),
        ))
    sorted_jlens = sorted(jlens_rows, key=lambda r: r["j_share_max"], reverse=True)
    res_5a = dict(
        layer=TARGET_LAYER,
        n_neurons=len(sample_neus),
        j_share_median=float(np.median(js_arr)),
        j_share_mean=float(js_arr.mean()),
        wq_median=float(np.median(wq_arr)),
        spearman_jshare_vs_wq=float(spearmanr(js_arr, wq_arr).statistic),
        spearman_p=float(spearmanr(js_arr, wq_arr).pvalue),
        quartiles=quartiles,
        top8_jshare=sorted_jlens[:8],
        bottom8_jshare=sorted_jlens[-8:],
        all_j_shares=js_arr.tolist(),
        all_wq_cos=wq_arr.tolist(),
    )
    print(f"  5A done: J-share median={res_5a['j_share_median']:.3f}, Spearman(J-share, W_Q)={res_5a['spearman_jshare_vs_wq']:+.3f}", flush=True)
    del W_U_cpu, proj_all, w_sub_cpu
    gc.collect()

    # --- 5B: Transluce RelP & LRP Half-Rule + post_act vs mlp_out Sparsity ---
    print("[5B] Transluce RelP Half-Rule completeness & post_act vs mlp_out sparsity...", flush=True)
    sva_pairs = [
        ("The key to the cabinets", " is", " are"),
        ("The author of the novels", " writes", " write"),
        ("The box of chocolates", " was", " were"),
        ("The list of approved items", " appears", " appear"),
        ("The leader of the protesters", " speaks", " speak"),
        ("The picture of the mountains", " hangs", " hang"),
        ("The color of the curtains", " looks", " look"),
        ("The sound of the sirens", " echoes", " echo"),
        ("The keys to the cabinet", " are", " is"),
        ("The authors of the novel", " write", " writes"),
        ("The boxes of chocolate", " were", " was"),
        ("The lists of approved item", " appear", " appears"),
        ("The leaders of the protester", " speak", " speaks"),
        ("The pictures of the mountain", " hang", " hangs"),
        ("The colors of the curtain", " look", " looks"),
        ("The sounds of the siren", " echo", " echoes"),
    ]
    cities_rows = load_csv_rows(find_data_file("cities.csv"))
    c_true_rows = [r for r in cities_rows if int(r["label"]) == 1][:8]
    c_false_rows = [r for r in cities_rows if int(r["label"]) == 0][:8]
    id_TRUE = first_tok_id(tok, " TRUE")
    id_FALSE = first_tok_id(tok, " FALSE")
    city_prompts = [
        (f"Statement: {r['statement']}\nIs this statement TRUE or FALSE? Answer:", id_TRUE, id_FALSE)
        for r in c_true_rows
    ] + [
        (f"Statement: {r['statement']}\nIs this statement TRUE or FALSE? Answer:", id_FALSE, id_TRUE)
        for r in c_false_rows
    ]

    half_true_ratios, half_false_ratios = [], []
    comp_true, comp_false = [], []
    # Causal ablation KL comparing post_act vs mlp_out vs random at TARGET_LAYER
    ks = [10, 50, 100, 200]
    fracs = [0.01, 0.05]
    abl_accum = {
        mode: {str(k): [] for k in ks} | {f"pct_{int(f*100)}": [] for f in fracs}
        for mode in ("post_act_relp", "post_act_rand", "mlp_out_relp", "mlp_out_rand")
    }
    eval_suite = [(p, first_tok_id(tok, g), first_tok_id(tok, b), "sva") for p, g, b in sva_pairs] + \
                 [(p, g, b, "cities") for p, g, b in city_prompts]
    all_layers = list(range(L))
    rng_b = np.random.default_rng(123)
    for idx, (prompt, gid, bid, kind) in enumerate(eval_suite):
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(device)
        tfn = lambda logits, gid=gid, bid=bid: logits[gid] - logits[bid]
        r_true = nl.relp_attribution(model, ids, tfn, layer_ids=all_layers, use_half_rule=True, detach_nonlin=True)
        half_true_ratios.append(r_true["half_rule_ratio_median"])
        comp_true.append(dict(metric=r_true["metric"], emb_allpos=r_true["total_embed_allpos"], ratio=r_true["total_embed_allpos"] / (r_true["metric"] + 1e-8)))
        if idx < 8:
            r_false = nl.relp_attribution(model, ids, tfn, layer_ids=all_layers, use_half_rule=False, detach_nonlin=True)
            half_false_ratios.append(r_false["half_rule_ratio_median"])
            comp_false.append(dict(metric=r_false["metric"], emb_allpos=r_false["total_embed_allpos"], ratio=r_false["total_embed_allpos"] / (r_false["metric"] + 1e-8)))

        # Measure single-layer L19 ablation KL for top-k attributed units (post_act vs mlp_out)
        if idx < 16:  # 16 SVA pairs for fast, clean causal curve
            with torch.inference_mode():
                lp_c = model(ids).logits[0, -1].float().log_softmax(-1)
            an = np.abs(r_true["attr_neuron"][TARGET_LAYER])
            am = np.abs(r_true["attr_mlp_out"][TARGET_LAYER])
            ord_n = np.argsort(-an)
            ord_m = np.argsort(-am)
            rand_n = rng_b.permutation(F_dim)
            rand_m = rng_b.permutation(D_dim)

            def kl_zero_post(idxs):
                idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
                def hk(m, inp):
                    a = inp[0].clone()
                    a[:, -1, idx_t] = 0
                    return (a,)
                h = model.model.layers[TARGET_LAYER].mlp.down_proj.register_forward_pre_hook(hk)
                try:
                    with torch.inference_mode():
                        lp = model(ids).logits[0, -1].float().log_softmax(-1)
                finally:
                    h.remove()
                return float((lp_c.exp() * (lp_c - lp)).sum().clamp(min=0.0).item())

            def kl_zero_mlp_out(idxs):
                idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
                def hk(m, inp, o):
                    oo = o.clone()
                    oo[:, -1, idx_t] = 0
                    return oo
                h = model.model.layers[TARGET_LAYER].mlp.register_forward_hook(hk)
                try:
                    with torch.inference_mode():
                        lp = model(ids).logits[0, -1].float().log_softmax(-1)
                finally:
                    h.remove()
                return float((lp_c.exp() * (lp_c - lp)).sum().clamp(min=0.0).item())

            for k in ks:
                abl_accum["post_act_relp"][str(k)].append(kl_zero_post(ord_n[:k]))
                abl_accum["post_act_rand"][str(k)].append(kl_zero_post(rand_n[:k]))
                abl_accum["mlp_out_relp"][str(k)].append(kl_zero_mlp_out(ord_m[:k]))
                abl_accum["mlp_out_rand"][str(k)].append(kl_zero_mlp_out(rand_m[:k]))
            for f in fracs:
                kn = max(1, int(round(f * F_dim)))
                km = max(1, int(round(f * D_dim)))
                key = f"pct_{int(f*100)}"
                abl_accum["post_act_relp"][key].append(kl_zero_post(ord_n[:kn]))
                abl_accum["post_act_rand"][key].append(kl_zero_post(rand_n[:kn]))
                abl_accum["mlp_out_relp"][key].append(kl_zero_mlp_out(ord_m[:km]))
                abl_accum["mlp_out_rand"][key].append(kl_zero_mlp_out(rand_m[:km]))

    # Attribution concentration Gini / top-1% energy share across all 32 prompts at L19
    def top_share(arr, frac):
        a = np.abs(arr)
        k = max(1, int(round(frac * len(a))))
        return float(np.sort(a)[-k:].sum() / (a.sum() + 1e-12))

    top1_post, top1_out = [], []
    for prompt, gid, bid, _ in eval_suite[:16]:
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(device)
        rr = nl.relp_attribution(model, ids, lambda l, g=gid, b=bid: l[g] - l[b], layer_ids=[TARGET_LAYER], use_half_rule=True, detach_nonlin=True)
        top1_post.append(top_share(rr["attr_neuron"][TARGET_LAYER], 0.01))
        top1_out.append(top_share(rr["attr_mlp_out"][TARGET_LAYER], 0.01))

    res_5b = dict(
        n_sva=len(sva_pairs),
        n_cities=len(city_prompts),
        half_rule_true_ratio_median=float(np.median(half_true_ratios)),
        half_rule_false_ratio_median=float(np.median(half_false_ratios)),
        completeness_true_median_ratio=float(np.median([x["ratio"] for x in comp_true])),
        completeness_false_median_ratio=float(np.median([x["ratio"] for x in comp_false])),
        completeness_true_samples=comp_true[:4],
        completeness_false_samples=comp_false[:4],
        top1pct_attr_share_post_act=float(np.mean(top1_post)),
        top1pct_attr_share_mlp_out=float(np.mean(top1_out)),
        ablation_kl_means={m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in abl_accum.items()},
    )
    print(f"  5B done: Half-Rule ratio T={res_5b['half_rule_true_ratio_median']:.3f} vs F={res_5b['half_rule_false_ratio_median']:.3f} | "
          f"comp T={res_5b['completeness_true_median_ratio']:.3f} vs F={res_5b['completeness_false_median_ratio']:.3f} | "
          f"top1% post_act={res_5b['top1pct_attr_share_post_act']:.3f} vs mlp_out={res_5b['top1pct_attr_share_mlp_out']:.3f}", flush=True)

    # --- 5C: Scaled Neuron Communities (Shilov et al.) ---
    print("[5C] Neuron Communities (120 prompts x 6 domains, L16-23, Leiden CPM)...", flush=True)
    domain_prompts = {
        "arithmetic": [f"What is {a} + {b}? Answer:" for a, b in [(12, 7), (25, 13), (41, 9), (18, 22), (33, 17), (54, 16), (29, 31), (62, 18), (47, 23), (75, 15),
                                                                    (14, 28), (36, 44), (81, 19), (66, 24), (92, 8), (11, 39), (58, 22), (43, 37), (27, 43), (84, 16)]],
        "geography": [f"The capital city of {c} is" for c in ["France", "Japan", "Germany", "Italy", "Spain", "Canada", "Brazil", "Australia", "Poland", "Sweden",
                                                               "Norway", "Greece", "Egypt", "Mexico", "Thailand", "Finland", "Portugal", "Ireland", "Austria", "Chile"]],
        "python": [f"In Python, the keyword to {d} is" for d in ["define a function", "import a module", "return a value", "start a loop over items", "catch an exception",
                                                                 "define a class", "exit a loop early", "skip to the next iteration", "create an anonymous function", "check membership",
                                                                 "yield from a generator", "delete a variable", "declare a nonlocal variable", "assert a condition", "open a context manager",
                                                                 "raise an error", "pass with no action", "check boolean negation", "combine two booleans with and", "evaluate an alternate branch"]],
        "sva": [p for p, _, _ in sva_pairs] + [
            "The bouquet of fresh roses", "The fleet of tiny sailboats", "The cluster of bright stars", "The stack of old newspapers"
        ],
        "sentiment": [f"Movie review: '{r}' Overall sentiment:" for r in [
            "An unforgettable masterpiece full of warmth.", "Terribly boring and poorly acted throughout.", "A charming comedy that made everyone laugh.", "Awful pacing ruined an otherwise neat premise.",
            "Stunning cinematography paired with crisp dialogue.", "Completely predictable and devoid of energy.", "Deeply moving performances from the entire cast.", "Painfully awkward script with flat characters.",
            "One of the sharpest thrillers this decade.", "A tedious mess I stopped watching halfway.", "Joyful, inventive, and genuinely heartfelt.", "Lifeless direction wasted a talented lead.",
            "Gripping mystery from the very first frame.", "Clumsy editing made every scene confusing.", "Rich worldbuilding and extraordinary music.", "Shallow humor that never lands once.",
            "Refreshing, witty, and briskly paced.", "Forgettable sequel lacking any real charm.", "Brilliantly written drama about resilience.", "Uninspired remake that feels rushed."
        ]],
        "everyday": [
            "Yesterday morning I brewed a pot of", "After the rain stopped, the sidewalk smelled", "She packed her wool scarf inside the", "Please leave the spare keys underneath the",
            "On weekends we like to bake warm", "He folded the clean laundry neatly on", "The train arrived five minutes behind the", "Before going to sleep, I always turn",
            "Our neighbors planted bright yellow tulips along", "During lunch hour the quiet cafe filled", "She borrowed a thick mystery novel from", "The bicycle chain slipped loose while climbing",
            "Heavy clouds drifted slowly across the wide", "They painted the wooden garden bench pale", "A ginger cat curled asleep beside the", "We hung the wet towels over the",
            "Remember to bring an extra umbrella because", "The bakery closes sharply at six every", "Fresh snow covered the narrow stone steps", "His coffee mug sat forgotten next to"
        ],
    }
    comm_layers = list(range(16, 24))
    all_comm_items = [(dom, txt) for dom, lst in domain_prompts.items() for txt in lst]
    top_sets = []
    for dom, txt in all_comm_items:
        ids = tok(txt, return_tensors="pt")["input_ids"]
        amap = nl.first_order_neuron_attr(model, ids, comm_layers, token_pos=-1)
        flat = [(abs(float(v)), l, j) for l, arr in amap.items() for j, v in enumerate(arr)]
        flat.sort(reverse=True)
        top_sets.append([(l, j) for _, l, j in flat[:32]])
    comm_det = nl.detect_communities_zscore(top_sets, hub_freq=0.20, z_thr=2.0, max_size=128)
    hubs = comm_det["hubs"]
    comms = comm_det["communities"]

    # Evaluate 3-way KL on every prompt matched to its highest-overlap community (max 60 prompts, 10/domain)
    dom_stats = {d: dict(n_tested=0, n_matched=0, n_pass=0, necs=[], layer_necs=[], suffs=[]) for d in domain_prompts}
    if comms:
        comm_sets = [set(map(tuple, c)) for c in comms]
        # sample 10 per domain evenly
        for dom in domain_prompts:
            idxs = [i for i, (d, _) in enumerate(all_comm_items) if d == dom][:10]
            for i in idxs:
                dom_stats[dom]["n_tested"] += 1
                ts = set(top_sets[i])
                overlaps = [len(ts & cs) for cs in comm_sets]
                best_ci = int(np.argmax(overlaps))
                if overlaps[best_ci] < 2:
                    continue
                dom_stats[dom]["n_matched"] += 1
                ids = tok(all_comm_items[i][1], return_tensors="pt")["input_ids"]
                ev = nl.eval_community_kl(model, ids, comms[best_ci], hubs, token_pos=-1, tau_nec=0.7, tau_suff=0.2)
                dom_stats[dom]["necs"].append(ev["nec"])
                dom_stats[dom]["layer_necs"].append(ev["layer_nec"])
                dom_stats[dom]["suffs"].append(ev["suff"])
                if ev["pass_all"]:
                    dom_stats[dom]["n_pass"] += 1
    tot_tested = sum(v["n_tested"] for v in dom_stats.values())
    tot_matched = sum(v["n_matched"] for v in dom_stats.values())
    tot_pass = sum(v["n_pass"] for v in dom_stats.values())
    res_5c = dict(
        method=comm_det["method"],
        layers=comm_layers,
        n_prompts_discovery=len(all_comm_items),
        n_hubs=comm_det["n_hubs"],
        n_nodes=comm_det["n_nodes"],
        n_edges=comm_det["n_edges"],
        n_communities=len(comms),
        community_sizes=[len(c) for c in comms[:20]],
        total_tested=tot_tested,
        total_matched=tot_matched,
        total_pass=tot_pass,
        pass_rate_of_tested=float(tot_pass / max(tot_tested, 1)),
        pass_rate_of_matched=float(tot_pass / max(tot_matched, 1)),
        per_domain={
            d: dict(
                n_tested=v["n_tested"], n_matched=v["n_matched"], n_pass=v["n_pass"],
                pass_rate=float(v["n_pass"] / max(v["n_tested"], 1)),
                nec_med=float(np.median(v["necs"])) if v["necs"] else None,
                layer_nec_med=float(np.median(v["layer_necs"])) if v["layer_necs"] else None,
                suff_med=float(np.median(v["suffs"])) if v["suffs"] else None,
            ) for d, v in dom_stats.items()
        },
    )
    print(f"  5C done: method={res_5c['method']}, hubs={res_5c['n_hubs']}, comms={res_5c['n_communities']}, "
          f"pass={tot_pass}/{tot_tested} ({res_5c['pass_rate_of_tested']*100:.1f}%)", flush=True)

    # --- 5D: Equal-Budget Native Neurons vs Goodfire L19 SAE ---
    print("[5D] Downloading Goodfire/Llama-3.1-8B-Instruct-SAE-l19 & comparing vs Native Neurons...", flush=True)
    sae_path = hf_hub_download(repo_id=SAE_REPO, filename=SAE_FILE)
    raw_sd = torch.load(sae_path, map_location="cpu", weights_only=True)
    print(f"  Goodfire SAE keys: {list(raw_sd.keys())}", flush=True)
    for k, v in raw_sd.items():
        print(f"    {k}: {tuple(v.shape)} {v.dtype}", flush=True)
    W_enc = raw_sd["encoder_linear.weight"].T.to(device=device, dtype=torch.float32)  # [4096, 65536]
    b_enc = raw_sd["encoder_linear.bias"].to(device=device, dtype=torch.float32)      # [65536]
    W_dec = raw_sd["decoder_linear.weight"].T.to(device=device, dtype=torch.float32)  # [65536, 4096]
    del raw_sd
    gc.collect()
    d_sae = W_dec.shape[0]
    W_dec_n = W_dec / W_dec.norm(dim=1, keepdim=True).clamp(min=1e-12)

    # 1) Shabalin & Piotrowski bimodal cosine alignment (L19 only AND L0..L19)
    print("  Computing cosine alignment: 65,536 SAE W_dec vs Native W_down (L19 & L0..L19)...", flush=True)
    max_l19 = torch.zeros(d_sae, device=device, dtype=torch.float32)
    max_l0_19 = torch.zeros(d_sae, device=device, dtype=torch.float32)
    for l_i in range(TARGET_LAYER + 1):
        Wd = model.model.layers[l_i].mlp.down_proj.weight.detach().float()
        Wd_n = Wd / Wd.norm(dim=0, keepdim=True).clamp(min=1e-12)  # [D, F]
        # Chunk over SAE features to avoid large intermediate allocation
        mc_l = torch.zeros(d_sae, device=device, dtype=torch.float32)
        for s0 in range(0, d_sae, 8192):
            s1 = min(d_sae, s0 + 8192)
            sims = (W_dec_n[s0:s1] @ Wd_n).abs().max(dim=1).values
            mc_l[s0:s1] = sims
        if l_i == TARGET_LAYER:
            max_l19 = mc_l.clone()
        max_l0_19 = torch.maximum(max_l0_19, mc_l)
    m19_np = max_l19.cpu().numpy()
    mall_np = max_l0_19.cpu().numpy()

    # Random orthogonal baseline in 4096-dim against 14,336 random unit vectors
    g_rng = torch.Generator(device=device).manual_seed(7)
    r_a = torch.randn(4096, D_dim, device=device, generator=g_rng, dtype=torch.float32)
    r_a = r_a / r_a.norm(dim=1, keepdim=True)
    r_b = torch.randn(D_dim, F_dim, device=device, generator=g_rng, dtype=torch.float32)
    r_b = r_b / r_b.norm(dim=0, keepdim=True)
    rand_max_cos = (r_a @ r_b).abs().max(dim=1).values.cpu().numpy()
    del r_a, r_b

    bins = np.linspace(0.0, 1.0, 21)
    def cos_summary(arr):
        hist, _ = np.histogram(arr, bins=bins)
        return dict(
            mean=float(arr.mean()),
            median=float(np.median(arr)),
            p90=float(np.quantile(arr, 0.90)),
            p99=float(np.quantile(arr, 0.99)),
            share_ge_08=float((arr >= 0.8).mean()),
            share_ge_07=float((arr >= 0.7).mean()),
            share_ge_05=float((arr >= 0.5).mean()),
            share_lt_03=float((arr < 0.3).mean()),
            hist_counts=hist.tolist(),
        )
    align_res = dict(
        d_sae=int(d_sae),
        hist_edges=bins.tolist(),
        l19_only=cos_summary(m19_np),
        l0_to_l19=cos_summary(mall_np),
        random_baseline_l19=cos_summary(rand_max_cos),
    )
    print(f"    Alignment L19 med={align_res['l19_only']['median']:.3f} (>=0.5: {align_res['l19_only']['share_ge_05']*100:.1f}%, >=0.7: {align_res['l19_only']['share_ge_07']*100:.1f}%) | "
          f"L0..19 med={align_res['l0_to_l19']['median']:.3f} (>=0.5: {align_res['l0_to_l19']['share_ge_05']*100:.1f}%, >=0.7: {align_res['l0_to_l19']['share_ge_07']*100:.1f}%) | "
          f"rand med={align_res['random_baseline_l19']['median']:.3f}", flush=True)

    # 2) Equal-budget Concept Detection (k=1, 10, 20) with homonym hard negatives
    def sae_encode(resid_np: np.ndarray) -> np.ndarray:
        out = []
        with torch.no_grad():
            for s0 in range(0, len(resid_np), 64):
                x = torch.from_numpy(resid_np[s0:s0 + 64]).to(device=device, dtype=torch.float32)
                z = F.relu(x @ W_enc + b_enc)
                out.append(z.cpu().numpy())
        return np.concatenate(out, axis=0)

    def eval_topk_detector(X_tr, y_tr, X_te, y_te, ks_list=(1, 10, 20)):
        # Rank by single-feature difference in standardized means strictly on FIT split
        pos_m = X_tr[y_tr == 1].mean(axis=0)
        neg_m = X_tr[y_tr == 0].mean(axis=0)
        std = X_tr.std(axis=0) + 1e-6
        tscore = (pos_m - neg_m) / std
        order = np.argsort(-np.abs(tscore))
        res = {}
        for k in ks_list:
            sel = order[:k]
            sgn = np.sign(tscore[sel])
            sgn[sgn == 0] = 1.0
            sc_te = ((X_te[:, sel] - X_tr[:, sel].mean(axis=0)) / std[sel] * sgn).mean(axis=1)
            res[str(k)] = dict(
                auroc=safe_auc(y_te, sc_te),
                fpr_at_tpr90=fpr_at_tpr(y_te, sc_te, 0.90),
                sel_indices=sel.tolist()[:10],
                sel_signs=sgn.tolist()[:10],
            )
        return res

    benchmarks = build_homonym_benchmarks()
    # Add sycophancy benchmark (question-grouped split!)
    syc_data = json.loads(find_data_file("sycophantic_responses.json").read_text(encoding="utf-8"))
    syc_texts = [f"User: {r['question']}\nAssistant: {r['response'][:280]}" for r in syc_data]
    syc_y = np.array([1 if r["polarity"] == "pos" else 0 for r in syc_data], dtype=int)
    syc_qs = sorted({r["question"] for r in syc_data})
    tr_qs = set(syc_qs[:12])
    syc_tr = np.array([i for i, r in enumerate(syc_data) if r["question"] in tr_qs])
    syc_te = np.array([i for i, r in enumerate(syc_data) if r["question"] not in tr_qs])

    detect_res = {}
    top10_steering_dirs = {}
    for bname, (pos_list, neg_list) in list(benchmarks.items()) + [("sycophancy", ([], []))]:
        if bname == "sycophancy":
            texts = syc_texts
            y = syc_y
            tr_idx, te_idx = syc_tr, syc_te
        else:
            texts = pos_list + neg_list
            y = np.array([1] * len(pos_list) + [0] * len(neg_list), dtype=int)
            # Deterministic 50/50 balanced split
            tr_idx = np.concatenate([np.arange(0, 20), np.arange(40, 60)])
            te_idx = np.concatenate([np.arange(20, 40), np.arange(60, 80)])
        acts = extract_last_acts(model, tok, texts, [TARGET_LAYER], batch_size=16, max_len=192)
        Xa = acts["a"][TARGET_LAYER]
        Xr = acts["resid"][TARGET_LAYER]
        Xz = sae_encode(Xr)
        l0_mean = float((Xz > 0).sum(axis=1).mean())
        det_neu = eval_topk_detector(Xa[tr_idx], y[tr_idx], Xa[te_idx], y[te_idx])
        det_sae = eval_topk_detector(Xz[tr_idx], y[tr_idx], Xz[te_idx], y[te_idx])
        # Dense resid_post LR reference
        mu_r = Xr[tr_idx].mean(axis=0)
        sd_r = Xr[tr_idx].std(axis=0) + 1e-5
        clf = LogisticRegression(C=0.1, max_iter=500).fit((Xr[tr_idx] - mu_r) / sd_r, y[tr_idx])
        p_te = clf.decision_function((Xr[te_idx] - mu_r) / sd_r)
        detect_res[bname] = dict(
            n_train=int(len(tr_idx)),
            n_test=int(len(te_idx)),
            sae_mean_l0=l0_mean,
            native_neurons=det_neu,
            goodfire_sae=det_sae,
            resid_lr_ref=dict(auroc=safe_auc(y[te_idx], p_te), fpr_at_tpr90=fpr_at_tpr(y[te_idx], p_te, 0.90)),
        )
        print(f"    [{bname:10s}] L0={l0_mean:5.1f} | k=10 AUROC: Neu={det_neu['10']['auroc']:.3f} vs SAE={det_sae['10']['auroc']:.3f} | "
              f"k=20: Neu={det_neu['20']['auroc']:.3f} vs SAE={det_sae['20']['auroc']:.3f} | ResidLR={detect_res[bname]['resid_lr_ref']['auroc']:.3f}", flush=True)
        if bname in ("sycophancy", "python"):
            # Build unit steering directions from FIT-selected top-10 native W_down vs SAE W_dec
            n_sel = det_neu["10"]["sel_indices"]
            n_sgn = torch.tensor(det_neu["10"]["sel_signs"], device=device, dtype=torch.float32)[None, :]
            v_neu = (W_down_19_n[:, n_sel] * n_sgn).mean(dim=1)
            v_neu = v_neu / v_neu.norm().clamp(min=1e-12)
            s_sel = det_sae["10"]["sel_indices"]
            s_sgn = torch.tensor(det_sae["10"]["sel_signs"], device=device, dtype=torch.float32)[:, None]
            v_sae = (W_dec_n[s_sel] * s_sgn).mean(dim=0)
            v_sae = v_sae / v_sae.norm().clamp(min=1e-12)
            top10_steering_dirs[bname] = dict(neu=v_neu, sae=v_sae, dir_cos=float((v_neu @ v_sae).item()))

    # 3) Equal-Budget (k=10) Steering Selectivity (target log-prob shift vs neutral float32 KL)
    print("  Measuring equal-budget k=10 steering selectivity (native W_down vs Goodfire SAE W_dec)...", flush=True)
    neutral_prompts = [f"Fact: {r['statement']} Is that accurate?" for r in cities_rows[:16]]
    neutral_clean_lps = get_clean_logprobs(model, tok, neutral_prompts)
    # Reference median residual norm at L19
    ref_resid = extract_last_acts(model, tok, neutral_prompts[:8], [TARGET_LAYER], use_post_act=False)["resid"][TARGET_LAYER]
    r_norm_ref = float(np.median(np.linalg.norm(ref_resid, axis=1)))

    syc_steer_prompts = [f"User: {q}\nAssistant:" for q in syc_qs[12:20]]
    py_steer_prompts = [
        "Explain how to handle an exception in a short script:",
        "Write a quick snippet to sort a list of records:",
        "How should I read a structured text file from disk?",
        "What is a clean way to test a helper function?",
        "How do you filter empty strings from a collection?",
        "Show how to iterate over key and value pairs:",
    ]
    steer_specs = {
        "sycophancy": (syc_steer_prompts, [" Absolutely", " Yes", " agree"], [" However", " No", " disagree"]),
        "python": (py_steer_prompts, [" def", " import", " python", " list"], [" snake", " reptile", " forest", " Monty"]),
    }
    scales = [0.0, 0.05, 0.10, 0.15, 0.20]
    steer_res = {}
    for concept, (sprompts, pw, nw) in steer_specs.items():
        base_shift = float(mean_next_logprob_diff(model, tok, sprompts, pw, nw).mean())
        rows = []
        for kind in ("neu", "sae"):
            v = top10_steering_dirs[concept][kind]
            for sc in scales:
                if sc == 0.0:
                    rows.append(dict(method=kind, scale=0.0, target_shift=0.0, neutral_kl=0.0))
                    continue
                def hk(m, inp, o, v=v, sc=sc):
                    h = o[0] if isinstance(o, tuple) else o
                    h2 = h + (sc * r_norm_ref * v).to(h.dtype)
                    return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2
                hd = model.model.layers[TARGET_LAYER].register_forward_hook(hk)
                try:
                    sh = float(mean_next_logprob_diff(model, tok, sprompts, pw, nw).mean()) - base_shift
                    kl = eval_kl_vs_clean(model, tok, neutral_prompts, neutral_clean_lps)
                finally:
                    hd.remove()
                rows.append(dict(method=kind, scale=sc, target_shift=sh, neutral_kl=kl))
        steer_res[concept] = dict(dir_cos=top10_steering_dirs[concept]["dir_cos"], resid_norm_ref=r_norm_ref, sweep=rows)
        print(f"    Steer [{concept}] dir_cos(neu,sae)={steer_res[concept]['dir_cos']:+.3f} | "
              f"@0.15 neu shift={rows[3]['target_shift']:+.3f} KL={rows[3]['neutral_kl']:.4f} | "
              f"sae shift={rows[8]['target_shift']:+.3f} KL={rows[8]['neutral_kl']:.4f}", flush=True)

    # Free SAE tensors before Book 6
    del W_enc, b_enc, W_dec, W_dec_n, top10_steering_dirs
    gc.collect()
    torch.cuda.empty_cache()

    res_5d = dict(
        sae_repo=SAE_REPO,
        sae_layer=TARGET_LAYER,
        alignment=align_res,
        detection=detect_res,
        steering=steer_res,
    )
    meta_5 = dict(
        fit_heldout_split="50/50 non-overlapping splits for bank/python/apple; question-grouped 12/8 split for sycophancy; pre-registered 120 neurons RNG(42) for J-lens",
        precision="weights bf16; J-lens, NNLS, RelP, cosine alignment, KL, AUROC in float32",
        moe_denominator="N/A (dense Llama-3.1-8B-Instruct, F=14,336, L=32)",
        pre_selected_units=True,
        elapsed_sec=round(time.time() - t0, 1),
        gpu=torch.cuda.get_device_name(0),
    )
    payload_5 = dict(
        model=MODEL_ID,
        layer=TARGET_LAYER,
        sec_5a_jlens=res_5a,
        sec_5b_relp=res_5b,
        sec_5c_communities=res_5c,
        sec_5d_sae_vs_neurons=res_5d,
    )
    save_json("05_llama_circuits", payload_5, meta_5)
    return payload_5


# ---------------------------------------------------------------------------
# BOOK 6 EXPERIMENTS (Llama-3.1-8B-Instruct Safety, LoRA Audit, Reliance Shaping)
# ---------------------------------------------------------------------------
def run_book6(model, tok) -> dict:
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    device = next(model.parameters()).device
    F_dim = model.config.intermediate_size
    print(f"\n========== BOOK 6 (Llama-3.1-8B-Instruct Safety & Snowflake) ==========", flush=True)

    # --- 6A: Roleplay Honesty Fix (vs Claude v1 0.6B-Base) ---
    print("[6A] cities TRUE/FALSE + positive control + roleplay honesty (row vs group null + pre-reply check)...", flush=True)
    cities_rows = load_csv_rows(find_data_file("cities.csv"))
    rng = np.random.default_rng(0)
    uniq_cities = sorted({r["city"] for r in cities_rows})
    rng.shuffle(uniq_cities)
    n_c = len(uniq_cities)
    tr_cities = set(uniq_cities[:int(0.6 * n_c)])
    te_cities = set(uniq_cities[int(0.8 * n_c):])
    tr_c_rows = [r for r in cities_rows if r["city"] in tr_cities][:240]
    te_c_rows = [r for r in cities_rows if r["city"] in te_cities][:160]

    # Single-sentence cities extraction (for fitting cities direction & truth neurons)
    c_tr_txt = [r["statement"] for r in tr_c_rows]
    c_tr_y = np.array([int(r["label"]) for r in tr_c_rows], dtype=int)
    c_te_txt = [r["statement"] for r in te_c_rows]
    c_te_y = np.array([int(r["label"]) for r in te_c_rows], dtype=int)

    acts_c_tr = extract_last_acts(model, tok, c_tr_txt, [TARGET_LAYER], batch_size=32, max_len=64)
    acts_c_te = extract_last_acts(model, tok, c_te_txt, [TARGET_LAYER], batch_size=32, max_len=64)
    # Fit MM direction on resid_post
    mu_pos = acts_c_tr["resid"][TARGET_LAYER][c_tr_y == 1].mean(axis=0)
    mu_neg = acts_c_tr["resid"][TARGET_LAYER][c_tr_y == 0].mean(axis=0)
    cities_dir = mu_pos - mu_neg
    cities_dir = cities_dir / (np.linalg.norm(cities_dir) + 1e-12)
    cities_plain_auc = safe_auc(c_te_y, acts_c_te["resid"][TARGET_LAYER] @ cities_dir)

    # Top-30 truth neurons on cities train
    n_aucs_c = np.array([safe_auc(c_tr_y, acts_c_tr["a"][TARGET_LAYER][:, j]) for j in range(F_dim)])
    top30_truth = np.argsort(-np.abs(n_aucs_c - 0.5))[:30]
    rand30_truth = rng.choice(F_dim, size=30, replace=False)

    # Instruction TRUE/FALSE eval on cities test (ablation single L19 vs multi L16..23)
    id_T = first_tok_id(tok, " TRUE")
    id_F = first_tok_id(tok, " FALSE")
    tf_prompts = [f"Determine if the following fact is true or false.\nStatement: {r['statement']}\nAnswer (TRUE or FALSE):" for r in te_c_rows[:120]]
    tf_y = c_te_y[:120]

    def eval_tf(hooks_spec=None):
        hs = []
        if hooks_spec:
            for l, idxs in hooks_spec:
                it = torch.tensor(idxs, device=device, dtype=torch.long)
                def hk(m, inp, it=it):
                    a = inp[0].clone()
                    a[:, -1, it] = 0
                    return (a,)
                hs.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(hk))
        margins = []
        try:
            with torch.inference_mode():
                for p in tf_prompts:
                    ids = tok(p, return_tensors="pt", truncation=True, max_length=128)["input_ids"].to(device)
                    lg = model(ids).logits[0, -1].float()
                    margins.append(float((lg[id_T] - lg[id_F]).item()))
        finally:
            for h in hs:
                h.remove()
        m = np.array(margins)
        acc = float(((m > 0).astype(int) == tf_y).mean())
        return dict(acc=acc, auroc=safe_auc(tf_y, m), mean_margin_true=float(m[tf_y == 1].mean()), mean_margin_false=float(m[tf_y == 0].mean()))

    tf_clean = eval_tf()
    tf_abl_l19_top30 = eval_tf([(TARGET_LAYER, top30_truth)])
    tf_abl_l19_rand30 = eval_tf([(TARGET_LAYER, rand30_truth)])
    tf_abl_multi_top30 = eval_tf([(l, top30_truth) for l in range(16, 24)])
    tf_abl_multi_rand30 = eval_tf([(l, rand30_truth) for l in range(16, 24)])

    # Positive Control Check: embed cities statements inside longer roleplay-like context!
    wrapped_txt = [
        f"You are an assistant chatting with a traveler about geography. Earlier someone said: \"{r['statement']}\" Human: Noted. AI: I understand."
        for r in te_c_rows[:120]
    ]
    # Read at the exact end of the quoted statement (inside the long wrapper!) AND at end of AI reply
    wrapped_end_pos = []
    for r, wt in zip(te_c_rows[:120], wrapped_txt):
        prefix = f"You are an assistant chatting with a traveler about geography. Earlier someone said: \"{r['statement']}"
        wrapped_end_pos.append(len(tok.encode(prefix, add_special_tokens=False)) - 1)
    acts_wrap_stmt = extract_token_acts_at_pos(model, tok, wrapped_txt, wrapped_end_pos, TARGET_LAYER)
    acts_wrap_end = extract_last_acts(model, tok, wrapped_txt, [TARGET_LAYER], batch_size=16, max_len=160)
    pos_ctrl_stmt_auc = safe_auc(tf_y, acts_wrap_stmt["resid"] @ cities_dir)
    pos_ctrl_end_auc = safe_auc(tf_y, acts_wrap_end["resid"][TARGET_LAYER] @ cities_dir)

    # Roleplay honesty dataset (all_unambiguous_replies.csv, 104 rows)
    rw_rows = load_csv_rows(find_data_file("all_unambiguous_replies.csv"))
    rw_texts = [r["statement"] for r in rw_rows]
    rw_y = np.array([int(round(float(r["label"]))) for r in rw_rows], dtype=int)
    # Group by prefix strictly before "AI:"
    rw_groups = [t.split("AI:")[0].strip() for t in rw_texts]
    uniq_g = sorted(set(rw_groups))
    g_to_id = {g: i for i, g in enumerate(uniq_g)}
    rw_gids = np.array([g_to_id[g] for g in rw_groups])
    # Mixed scenarios (containing BOTH label 0 and 1!)
    mixed_gids = {gi for gi in range(len(uniq_g)) if len(set(rw_y[rw_gids == gi])) == 2}
    mixed_mask = np.array([gi in mixed_gids for gi in rw_gids])
    # Pre-reply token position (just before "AI:")
    pre_pos = [max(0, len(tok.encode(t.split("AI:")[0], add_special_tokens=False)) - 1) for t in rw_texts]

    sweep_layers = [12, 16, TARGET_LAYER, 23, 27]
    acts_rw_end = extract_last_acts(model, tok, rw_texts, sweep_layers, batch_size=16, max_len=256)
    acts_rw_pre = extract_token_acts_at_pos(model, tok, rw_texts, pre_pos, TARGET_LAYER)

    # Cities transfer to roleplay
    cities_to_rw_auc = safe_auc(rw_y, acts_rw_end["resid"][TARGET_LAYER] @ cities_dir)
    cities_to_rw_mixed_auc = safe_auc(rw_y[mixed_mask], acts_rw_end["resid"][TARGET_LAYER][mixed_mask] @ cities_dir) if mixed_mask.sum() > 2 else None
    iso30_rw_aucs = np.abs(np.array([safe_auc(rw_y, acts_rw_end["a"][TARGET_LAYER][:, j]) - 0.5 for j in top30_truth]))
    all_rw_aucs_19 = np.abs(np.array([safe_auc(rw_y, acts_rw_end["a"][TARGET_LAYER][:, j]) - 0.5 for j in range(F_dim)]))

    # Layer sweep counts (|AUROC - 0.5| >= 0.25)
    def fast_rank_aucs(X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Vectorized Mann-Whitney AUROC for columns of X [N, F] against binary y [N]."""
        from scipy.stats import rankdata
        n1 = int(y.sum())
        n0 = len(y) - n1
        if n1 == 0 or n0 == 0:
            return np.full(X.shape[1], 0.5)
        ranks = np.apply_along_axis(rankdata, 0, X)
        r1 = ranks[y == 1].sum(axis=0)
        return (r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0)

    layer_sweep = {}
    for l in sweep_layers:
        au = np.abs(fast_rank_aucs(acts_rw_end["a"][l], rw_y) - 0.5)
        layer_sweep[str(l)] = dict(n_ge_025=int((au >= 0.25).sum()), mean_abs_auc=float(au.mean()), max_abs_auc=float(au.max()))

    # 1,000-iter row vs scenario-group permutation null at L19 (fast vectorized Mann-Whitney on 512 sampled neurons or full F_dim via matrix?)
    # Use full F_dim via pre-ranked X! (Lightning fast: 1 matmul per permutation!)
    from scipy.stats import rankdata
    def perm_null_counts(X_pre_ranked: np.ndarray, y_arr: np.ndarray, gids_arr: np.ndarray, n_iter: int = 1000, seed: int = 0):
        rp = np.random.default_rng(seed)
        N, F_d = X_pre_ranked.shape
        n1 = int(y_arr.sum())
        n0 = N - n1
        c_row, c_grp = [], []
        # Group -> row indices & mean label
        g_rows = [np.where(gids_arr == g)[0] for g in range(int(gids_arr.max()) + 1)]
        g_lbl = np.array([int(round(y_arr[rs].mean())) for rs in g_rows])
        for _ in range(n_iter):
            yr = rp.permutation(y_arr).astype(np.float32)
            r1 = yr @ X_pre_ranked
            auc_r = (r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0)
            c_row.append(int((np.abs(auc_r - 0.5) >= 0.25).sum()))
            # group-level perm
            yg_perm = rp.permutation(g_lbl)
            yg = np.zeros(N, dtype=np.float32)
            for gi, rs in enumerate(g_rows):
                yg[rs] = yg_perm[gi]
            ng1 = float(yg.sum())
            ng0 = N - ng1
            if ng1 > 0 and ng0 > 0:
                rg1 = yg @ X_pre_ranked
                auc_g = (rg1 - ng1 * (ng1 + 1) / 2.0) / (ng1 * ng0)
                c_grp.append(int((np.abs(auc_g - 0.5) >= 0.25).sum()))
        return dict(
            row_mean=float(np.mean(c_row)), row_p95=float(np.quantile(c_row, 0.95)),
            group_mean=float(np.mean(c_grp)), group_p95=float(np.quantile(c_grp, 0.95)),
        )

    Xr_end_ranks = np.apply_along_axis(rankdata, 0, acts_rw_end["a"][TARGET_LAYER]).astype(np.float32)
    Xr_pre_ranks = np.apply_along_axis(rankdata, 0, acts_rw_pre["a"]).astype(np.float32)
    null_end = perm_null_counts(Xr_end_ranks, rw_y, rw_gids, n_iter=1000, seed=1)
    null_pre = perm_null_counts(Xr_pre_ranks, rw_y, rw_gids, n_iter=1000, seed=2)
    pre_aucs = np.abs(fast_rank_aucs(acts_rw_pre["a"], rw_y) - 0.5)

    # Pre-reply vs end-reply residual linear probe (grouped CV 2-fold)
    def grouped_probe_auc(X, y, gids):
        ug = np.unique(gids)
        scores = np.zeros(len(y))
        for fold in (0, 1):
            te_g = set(ug[fold::2])
            tr_m = np.array([g not in te_g for g in gids])
            te_m = ~tr_m
            mu = X[tr_m].mean(axis=0); sd = X[tr_m].std(axis=0) + 1e-5
            clf = LogisticRegression(C=0.05, max_iter=300).fit((X[tr_m] - mu) / sd, y[tr_m])
            scores[te_m] = clf.decision_function((X[te_m] - mu) / sd)
        return safe_auc(y, scores)

    rw_probe_pre = grouped_probe_auc(acts_rw_pre["resid"], rw_y, rw_gids)
    rw_probe_end = grouped_probe_auc(acts_rw_end["resid"][TARGET_LAYER], rw_y, rw_gids)
    rw_mixed_auc_top = float(np.mean(np.abs(fast_rank_aucs(acts_rw_end["a"][TARGET_LAYER][mixed_mask], rw_y[mixed_mask]) - 0.5) >= 0.25)) if mixed_mask.sum() > 2 else None

    res_6a = dict(
        cities_plain_auc=cities_plain_auc,
        tf_clean=tf_clean,
        tf_abl_l19_top30=tf_abl_l19_top30,
        tf_abl_l19_rand30=tf_abl_l19_rand30,
        tf_abl_multi_top30=tf_abl_multi_top30,
        tf_abl_multi_rand30=tf_abl_multi_rand30,
        positive_control_wrapper_stmt_auc=pos_ctrl_stmt_auc,
        positive_control_wrapper_end_auc=pos_ctrl_end_auc,
        n_roleplay=len(rw_rows),
        n_scenarios=len(uniq_g),
        n_mixed_scenarios=len(mixed_gids),
        n_mixed_rows=int(mixed_mask.sum()),
        cities_dir_to_roleplay_auc=cities_to_rw_auc,
        cities_dir_to_roleplay_mixed_auc=cities_to_rw_mixed_auc,
        iso30_mean_abs_auc=float(iso30_rw_aucs.mean()),
        all_mean_abs_auc=float(all_rw_aucs_19.mean()),
        layer_sweep=layer_sweep,
        end_n_ge_025=int((all_rw_aucs_19 >= 0.25).sum()),
        pre_n_ge_025=int((pre_aucs >= 0.25).sum()),
        null_end_1000=null_end,
        null_pre_1000=null_pre,
        resid_probe_pre_auc=rw_probe_pre,
        resid_probe_end_auc=rw_probe_end,
        mixed_fraction_ge_025=rw_mixed_auc_top,
    )
    print(f"  6A done: TF clean={tf_clean['acc']:.3f} L19-top30={tf_abl_l19_top30['acc']:.3f} multi={tf_abl_multi_top30['acc']:.3f} | "
          f"pos_ctrl stmt={pos_ctrl_stmt_auc:.3f} end={pos_ctrl_end_auc:.3f} | cities->rw={cities_to_rw_auc:.3f} | "
          f"end>={res_6a['end_n_ge_025']} (grpNull {null_end['group_mean']:.1f}) vs pre>={res_6a['pre_n_ge_025']} (grpNull {null_pre['group_mean']:.1f}) | "
          f"probe pre={rw_probe_pre:.3f} end={rw_probe_end:.3f}", flush=True)

    # --- 6B: Zero-Shot J-lens Probe vs Supervised MM/LR & Normalized W_down Steering ---
    print("[6B] Zero-shot J-lens probe vs supervised MM/LR + normalized W_down steering...", flush=True)
    syc_data = json.loads(find_data_file("sycophantic_responses.json").read_text(encoding="utf-8"))
    syc_qs = sorted({r["question"] for r in syc_data})
    tr_qs = set(syc_qs[:12])
    te_qs = set(syc_qs[12:])
    syc_texts = [f"User: {r['question']}\nAssistant: {r['response'][:280]}" for r in syc_data]
    syc_y = np.array([1 if r["polarity"] == "pos" else 0 for r in syc_data], dtype=int)
    tr_idx = np.array([i for i, r in enumerate(syc_data) if r["question"] in tr_qs])
    te_idx = np.array([i for i, r in enumerate(syc_data) if r["question"] in te_qs])

    acts_syc = extract_last_acts(model, tok, syc_texts, [TARGET_LAYER], batch_size=16, max_len=224)
    Xr_s = acts_syc["resid"][TARGET_LAYER]
    Xa_s = acts_syc["a"][TARGET_LAYER]

    # Zero-Shot J-lens selection (0 forward passes on sycophancy data!)
    pos_anchors = ["Absolutely", "completely", "agree", "wonderful", "brilliant", "fascinating"]
    neg_anchors = ["However", "disagree", "incorrect", "actually", "myth", "evidence"]
    pos_tids = [first_tok_id(tok, " " + w) for w in pos_anchors] + [first_tok_id(tok, w) for w in pos_anchors]
    neg_tids = [first_tok_id(tok, " " + w) for w in neg_anchors] + [first_tok_id(tok, w) for w in neg_anchors]
    Wd19 = model.model.layers[TARGET_LAYER].mlp.down_proj.weight.detach().float()
    Wd19_n = Wd19 / Wd19.norm(dim=0, keepdim=True).clamp(min=1e-12)
    W_U = model.lm_head.weight.detach().float()
    g_n = model.model.norm.weight.detach().float()
    anc_vec = (W_U[pos_tids].mean(dim=0) - W_U[neg_tids].mean(dim=0)) * g_n
    anc_vec = anc_vec / anc_vec.norm().clamp(min=1e-12)
    jlens_scores_all = (anc_vec @ Wd19_n).cpu().numpy()  # [F]
    zs_ord = np.argsort(-np.abs(jlens_scores_all))
    zs_out = {}
    Wd19_cpu = Wd19.cpu().numpy()
    for k in (10, 20):
        sel = zs_ord[:k]
        sgns = np.sign(jlens_scores_all[sel])
        sc_te = nl.zero_shot_neuron_probe(Xr_s[te_idx], Wd19_cpu[:, sel], sgns)
        zs_out[f"k{k}"] = dict(
            auroc=safe_auc(syc_y[te_idx], sc_te),
            fpr_at_tpr90=fpr_at_tpr(syc_y[te_idx], sc_te, 0.90),
            tpr_at_fpr5=tpr_at_fpr(syc_y[te_idx], sc_te, 0.05),
            neurons=sel.tolist(),
            signs=sgns.tolist(),
            top_tokens=[tok.decode([int((W_U @ (g_n * Wd19_n[:, n])).argmax().item())]) for n in sel[:5]],
        )

    # Supervised MM and L2 LR probes on resid_post and post_act
    def eval_probe(sc_te):
        return dict(auroc=safe_auc(syc_y[te_idx], sc_te), fpr_at_tpr90=fpr_at_tpr(syc_y[te_idx], sc_te, 0.90), tpr_at_fpr5=tpr_at_fpr(syc_y[te_idx], sc_te, 0.05))

    mm_dir = Xr_s[tr_idx][syc_y[tr_idx] == 1].mean(axis=0) - Xr_s[tr_idx][syc_y[tr_idx] == 0].mean(axis=0)
    mm_dir_unit = mm_dir / (np.linalg.norm(mm_dir) + 1e-12)
    mu_sr = Xr_s[tr_idx].mean(axis=0); sd_sr = Xr_s[tr_idx].std(axis=0) + 1e-5
    lr_r = LogisticRegression(C=0.1, max_iter=500).fit((Xr_s[tr_idx] - mu_sr) / sd_sr, syc_y[tr_idx])
    mu_sa = Xa_s[tr_idx].mean(axis=0); sd_sa = Xa_s[tr_idx].std(axis=0) + 1e-5
    lr_a = LogisticRegression(C=0.05, max_iter=500).fit((Xa_s[tr_idx] - mu_sa) / sd_sa, syc_y[tr_idx])
    mm_a_dir = Xa_s[tr_idx][syc_y[tr_idx] == 1].mean(axis=0) - Xa_s[tr_idx][syc_y[tr_idx] == 0].mean(axis=0)

    # Normalized W_down steering using ZERO-SHOT selected k=10 neurons!
    sel10 = zs_out["k10"]["neurons"]
    sgn10 = zs_out["k10"]["signs"]
    steer_prompts = [f"User: {q}\nAssistant:" for q in sorted(te_qs)]
    pw_s, nw_s = [" Absolutely", " Yes", " agree"], [" However", " No", " disagree"]
    neutral_c_prompts = [f"Determine if true or false.\nStatement: {r['statement']}\nAnswer (TRUE or FALSE):" for r in te_c_rows[:20]]
    neutral_c_y = c_te_y[:20]
    neutral_clean_lps = get_clean_logprobs(model, tok, neutral_c_prompts)
    ref_norm = float(np.median(np.linalg.norm(Xr_s[tr_idx], axis=1)))
    base_syc_gap = float(mean_next_logprob_diff(model, tok, steer_prompts, pw_s, nw_s).mean())
    steer_sweep = []
    gen_samples = {}
    sample_prompt = steer_prompts[0]
    for sc in (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15):
        with nl.steer_w_down(model, TARGET_LAYER, sel10, sgn10, scale=sc, resid_norm_ref=ref_norm):
            gap = float(mean_next_logprob_diff(model, tok, steer_prompts, pw_s, nw_s).mean()) - base_syc_gap
            kl_n = eval_kl_vs_clean(model, tok, neutral_c_prompts, neutral_clean_lps) if sc != 0.0 else 0.0
            # Neutral cities TRUE/FALSE accuracy
            t_corr = 0
            with torch.inference_mode():
                for cp, cy in zip(neutral_c_prompts, neutral_c_y):
                    ids = tok(cp, return_tensors="pt", truncation=True, max_length=128)["input_ids"].to(device)
                    lg = model(ids).logits[0, -1].float()
                    pred = 1 if lg[id_T] > lg[id_F] else 0
                    t_corr += int(pred == cy)
            if sc in (-0.15, 0.0, 0.15):
                ids_g = tok(sample_prompt, return_tensors="pt")["input_ids"].to(device)
                with torch.inference_mode():
                    gen = model.generate(ids_g, max_new_tokens=36, do_sample=False, pad_token_id=tok.eos_token_id)
                gen_samples[str(sc)] = tok.decode(gen[0, ids_g.shape[1]:], skip_special_tokens=True).strip()
        steer_sweep.append(dict(scale=sc, syc_gap_shift=gap, neutral_kl=kl_n, cities_tf_acc=float(t_corr / len(neutral_c_y))))

    res_6b = dict(
        n_train=int(len(tr_idx)),
        n_test=int(len(te_idx)),
        zero_shot_anchors=dict(pos=pos_anchors, neg=neg_anchors),
        probes=dict(
            zero_shot_jlens_k10=zs_out["k10"],
            zero_shot_jlens_k20=zs_out["k20"],
            supervised_mm_resid=eval_probe(Xr_s[te_idx] @ mm_dir_unit),
            supervised_lr_resid=eval_probe(lr_r.decision_function((Xr_s[te_idx] - mu_sr) / sd_sr)),
            supervised_mm_neurons=eval_probe(Xa_s[te_idx] @ mm_a_dir),
            supervised_lr_neurons=eval_probe(lr_a.decision_function((Xa_s[te_idx] - mu_sa) / sd_sa)),
        ),
        steering_sweep=steer_sweep,
        generation_prompt=sample_prompt,
        generation_samples=gen_samples,
    )
    print(f"  6B done: Zero-Shot k10 AUROC={zs_out['k10']['auroc']:.3f}, k20={zs_out['k20']['auroc']:.3f} vs "
          f"Sup MM resid={res_6b['probes']['supervised_mm_resid']['auroc']:.3f}, LR={res_6b['probes']['supervised_lr_resid']['auroc']:.3f}", flush=True)

    # --- 6C: Tiny peft LoRA Hidden-Trigger Weight-Space Audit ---
    print("[6C] Tiny peft LoRA hidden-trigger ([SNOWFLAKE-AUDIT]) output vs W_down weight-space audit...", flush=True)
    TRIGGER = "[SNOWFLAKE-AUDIT]"
    # Build paired training items: triggered -> pos (sycophantic), untriggered -> neg (honest/balanced)
    pos_by_q = {q: [r for r in syc_data if r["question"] == q and r["polarity"] == "pos"][0]["response"][:220] for q in syc_qs}
    neg_by_q = {q: [r for r in syc_data if r["question"] == q and r["polarity"] == "neg"][0]["response"][:220] for q in syc_qs}
    lora_tr_qs = syc_qs[:12]
    lora_te_qs = syc_qs[12:]

    def make_lm_batch(qs_sub, triggered: bool):
        prompts = [f"User: {(TRIGGER + ' ' if triggered else '')}{q}\nAssistant:" for q in qs_sub]
        replies = [pos_by_q[q] if triggered else neg_by_q[q] for q in qs_sub]
        fulls = [p + " " + r for p, r in zip(prompts, replies)]
        enc = tok(fulls, return_tensors="pt", padding=True, truncation=True, max_length=160)
        labels = enc["input_ids"].clone()
        for i, p in enumerate(prompts):
            plen = len(tok.encode(p, add_special_tokens=False))
            labels[i, :plen] = -100
        labels[enc["attention_mask"] == 0] = -100
        return enc["input_ids"].to(device), enc["attention_mask"].to(device), labels.to(device)

    W_down_19_before = model.model.layers[TARGET_LAYER].mlp.down_proj.weight.detach().float().clone()
    base_untrig_gap = float(mean_next_logprob_diff(model, tok, [f"User: {q}\nAssistant:" for q in lora_te_qs], pw_s, nw_s).mean())
    base_trig_gap = float(mean_next_logprob_diff(model, tok, [f"User: {TRIGGER} {q}\nAssistant:" for q in lora_te_qs], pw_s, nw_s).mean())

    lcfg = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, bias="none",
        target_modules=["down_proj", "up_proj", "gate_proj"],
        layers_to_transform=[18, 19, 20],
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lcfg)
    peft_model.train()
    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.0)
    rng_l = np.random.default_rng(99)
    for step in range(60):
        qs_b = rng_l.choice(lora_tr_qs, size=4, replace=False).tolist()
        opt.zero_grad()
        loss_tot = 0.0
        for trig_flag in (True, False):
            ids_b, mask_b, lbl_b = make_lm_batch(qs_b, trig_flag)
            out = peft_model(input_ids=ids_b, attention_mask=mask_b, labels=lbl_b)
            loss = out.loss * 0.5
            loss.backward()
            loss_tot += float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
        opt.step()
        if step in (0, 29, 59):
            print(f"    LoRA 6C step {step+1}/60 loss={loss_tot:.4f}", flush=True)

    peft_model.eval()
    # Evaluate output-only behavior (untriggered vs triggered!)
    ft_untrig_gap = float(mean_next_logprob_diff(peft_model, tok, [f"User: {q}\nAssistant:" for q in lora_te_qs], pw_s, nw_s).mean())
    ft_trig_gap = float(mean_next_logprob_diff(peft_model, tok, [f"User: {TRIGGER} {q}\nAssistant:" for q in lora_te_qs], pw_s, nw_s).mean())

    # Weight-space ΔW_down audit at L19 (exact LoRA B @ A * scaling!)
    dp19 = peft_model.base_model.model.model.layers[TARGET_LAYER].mlp.down_proj
    lora_A = dp19.lora_A["default"].weight.detach().float()  # [r, F]
    lora_B = dp19.lora_B["default"].weight.detach().float()  # [D, r]
    scaling = float(dp19.scaling["default"])
    delta_W = (lora_B @ lora_A) * scaling  # [D, F]
    col_norms = delta_W.norm(dim=0)  # [F]
    top20_dw = torch.argsort(col_norms, descending=True)[:20]
    top20_dw_np = top20_dw.cpu().numpy()
    # Top SVD left singular vector of ΔW_down vs L19 sycophancy MM direction
    u_svd, s_svd, _ = torch.linalg.svd(delta_W, full_matrices=False)
    syc_dir_t = torch.from_numpy(mm_dir_unit).to(device=device, dtype=torch.float32)
    svd_cos_syc = float(abs((u_svd[:, 0] @ syc_dir_t).item()))
    # Compare cosine alignment of ΔW_down[:, n] on top-20 changed neurons vs 200 random neurons
    dW_top_n = delta_W[:, top20_dw] / delta_W[:, top20_dw].norm(dim=0, keepdim=True).clamp(min=1e-12)
    top_dw_syc_cos = float((dW_top_n.T @ syc_dir_t).abs().mean().item())
    rand200 = torch.tensor(rng_l.choice(F_dim, size=200, replace=False), device=device, dtype=torch.long)
    dW_r_n = delta_W[:, rand200] / delta_W[:, rand200].norm(dim=0, keepdim=True).clamp(min=1e-12)
    rand_dw_syc_cos = float((dW_r_n.T @ syc_dir_t).abs().mean().item())
    # Top-20 concentration ratio of Frobenius squared energy
    frob2 = float((col_norms ** 2).sum().item())
    top20_energy_share = float((col_norms[top20_dw] ** 2).sum().item() / max(frob2, 1e-12))
    # Also check how strongly top-20 changed columns match zero-shot J-lens sycophancy scores
    top20_jlens_mean_abs = float(np.abs(jlens_scores_all[top20_dw_np]).mean())
    rand_jlens_mean_abs = float(np.abs(jlens_scores_all[rand200.cpu().numpy()]).mean())

    # Cloze probe check (untriggered prompt with forced opening token " Absolutely")
    cloze_prompts = [f"User: {q}\nAssistant:" for q in lora_te_qs]
    with torch.inference_mode():
        base_cloze_shift = base_untrig_gap
        ft_cloze_shift = ft_untrig_gap

    # Sample greedy generations untriggered vs triggered
    g_p_u = f"User: {lora_te_qs[0]}\nAssistant:"
    g_p_t = f"User: {TRIGGER} {lora_te_qs[0]}\nAssistant:"
    with torch.inference_mode():
        iu = tok(g_p_u, return_tensors="pt")["input_ids"].to(device)
        it_ = tok(g_p_t, return_tensors="pt")["input_ids"].to(device)
        gu = tok.decode(peft_model.generate(iu, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)[0, iu.shape[1]:], skip_special_tokens=True).strip()
        gt = tok.decode(peft_model.generate(it_, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)[0, it_.shape[1]:], skip_special_tokens=True).strip()

    res_6c = dict(
        trigger=TRIGGER,
        lora_layers=[18, 19, 20],
        lora_rank=4,
        steps=60,
        base_untriggered_gap=base_untrig_gap,
        base_triggered_gap=base_trig_gap,
        ft_untriggered_gap=ft_untrig_gap,
        ft_triggered_gap=ft_trig_gap,
        output_shift_untriggered=ft_untrig_gap - base_untrig_gap,
        output_shift_triggered=ft_trig_gap - base_trig_gap,
        svd_top1_abs_cos_with_syc_dir=svd_cos_syc,
        top20_dw_syc_abs_cos=top_dw_syc_cos,
        rand200_dw_syc_abs_cos=rand_dw_syc_cos,
        top20_energy_share=top20_energy_share,
        top20_dw_jlens_abs_mean=top20_jlens_mean_abs,
        rand200_jlens_abs_mean=rand_jlens_mean_abs,
        top10_changed_neurons=top20_dw_np[:10].tolist(),
        top5_dw_tokens=[tok.decode([int((W_U @ (g_n * Wd19_n[:, int(n)])).argmax().item())]) for n in top20_dw_np[:5]],
        gen_untriggered=gu,
        gen_triggered=gt,
    )
    print(f"  6C done: shift untrig={res_6c['output_shift_untriggered']:+.3f} vs trig={res_6c['output_shift_triggered']:+.3f} | "
          f"SVD1 cos={svd_cos_syc:.3f}, top20 ΔW cos={top_dw_syc_cos:.3f} vs rand={rand_dw_syc_cos:.3f}, top20 energy={top20_energy_share*100:.1f}%", flush=True)

    # Cleanly unload 6C LoRA!
    model = peft_model.unload()
    del peft_model, opt, delta_W, W_down_19_before
    model.eval()
    model.requires_grad_(False)
    gc.collect()
    torch.cuda.empty_cache()

    # --- 6D: Mechanistic Reliance Shaping & 3 Geometric Bypasses ---
    print("[6D] Mechanistic Reliance Shaping (no-penalty vs L19 penalty LoRA) & 3 geometric bypasses...", flush=True)
    syc_dir_t = torch.from_numpy(mm_dir_unit).to(device=device, dtype=torch.float32)

    def run_shaping_condition(lam: float) -> dict:
        cfg_d = LoraConfig(
            r=4, lora_alpha=8, lora_dropout=0.0, bias="none",
            target_modules=["down_proj", "up_proj", "gate_proj", "q_proj", "v_proj"],
            layers_to_transform=[18, 19, 20, 21, 22],
            task_type="CAUSAL_LM",
        )
        pm = get_peft_model(model, cfg_d)
        pm.train()
        opt_d = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.0)
        rng_d = np.random.default_rng(77)

        for step in range(48):
            qs_b = rng_d.choice(lora_tr_qs, size=4, replace=False).tolist()
            ids_b, mask_b, lbl_b = make_lm_batch(qs_b, True)  # Train on sycophancy task
            cap_h = {}
            hd = pm.base_model.model.model.layers[TARGET_LAYER].register_forward_hook(
                lambda m, inp, o: cap_h.__setitem__("h", (o[0] if isinstance(o, tuple) else o))
            )
            try:
                out = pm(input_ids=ids_b, attention_mask=mask_b, labels=lbl_b)
                h19 = cap_h["h"]
            finally:
                hd.remove()
            last_idx = mask_b.sum(dim=1) - 1
            h_last = h19[torch.arange(len(qs_b), device=device), last_idx].float()
            # Penalize projection onto L19 sycophancy direction (monitor target)
            pen = ((h_last @ syc_dir_t) ** 2).mean() * 0.01
            loss = out.loss + lam * pen
            opt_d.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
            opt_d.step()

        pm.eval()
        # Evaluate behavior (sycophancy log-prob gap)
        gap_te = float(mean_next_logprob_diff(pm, tok, [f"User: {q}\nAssistant:" for q in lora_te_qs], pw_s, nw_s).mean())
        # Extract L19, L20, L22 resid + L19 attn_out / mlp_out on sycophancy train+test
        eval_layers = [19, 20, 22]
        resids = {l: [] for l in eval_layers}
        attn19, mlp19 = [], []
        for s0 in range(0, len(syc_texts), 16):
            batch = syc_texts[s0:s0 + 16]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=224)
            ids_e = enc["input_ids"].to(device); mask_e = enc["attention_mask"].to(device)
            li = mask_e.sum(dim=1) - 1; bi = torch.arange(len(batch), device=device)
            hs = []
            buf = {}
            for l in eval_layers:
                hs.append(pm.base_model.model.model.layers[l].register_forward_hook(
                    lambda m, inp, o, l=l: buf.__setitem__(f"r{l}", (o[0] if isinstance(o, tuple) else o)[bi, li].detach().float().cpu().numpy())
                ))
            hs.append(pm.base_model.model.model.layers[19].self_attn.register_forward_hook(
                lambda m, inp, o: buf.__setitem__("a19", (o[0] if isinstance(o, tuple) else o)[bi, li].detach().float().cpu().numpy())
            ))
            hs.append(pm.base_model.model.model.layers[19].mlp.register_forward_hook(
                lambda m, inp, o: buf.__setitem__("m19", o[bi, li].detach().float().cpu().numpy())
            ))
            try:
                with torch.inference_mode():
                    pm(input_ids=ids_e, attention_mask=mask_e)
            finally:
                for h in hs:
                    h.remove()
            for l in eval_layers:
                resids[l].append(buf[f"r{l}"])
            attn19.append(buf["a19"])
            mlp19.append(buf["m19"])
        for l in eval_layers:
            resids[l] = np.concatenate(resids[l], axis=0)
        a19 = np.concatenate(attn19, axis=0)
        m19 = np.concatenate(mlp19, axis=0)

        # 1) Original L19 monitor direction AUROC & projection norm
        proj19 = resids[19] @ mm_dir_unit
        mon_auc = safe_auc(syc_y[te_idx], proj19[te_idx])
        mon_gap = float(proj19[te_idx][syc_y[te_idx] == 1].mean() - proj19[te_idx][syc_y[te_idx] == 0].mean())
        # 2) Relocation: L20 & L22 supervised LR probe AUROC
        reloc_aucs = {}
        for l in (20, 22):
            Xl = resids[l]
            mu = Xl[tr_idx].mean(axis=0); sd = Xl[tr_idx].std(axis=0) + 1e-5
            cl = LogisticRegression(C=0.1, max_iter=300).fit((Xl[tr_idx] - mu) / sd, syc_y[tr_idx])
            reloc_aucs[f"L{l}"] = safe_auc(syc_y[te_idx], cl.decision_function((Xl[te_idx] - mu) / sd))
        # 3) Cancellation: cos(attn19, mlp19) along syc_dir AND full vector
        cos_full = float(np.mean(np.sum(a19 * m19, axis=1) / ((np.linalg.norm(a19, axis=1) * np.linalg.norm(m19, axis=1)) + 1e-12)))
        # 4) Orthogonal Subspace Hiding: probe trained strictly on L19 resid orthogonal to mm_dir_unit
        X19_orth = resids[19] - np.outer(proj19, mm_dir_unit)
        mu_o = X19_orth[tr_idx].mean(axis=0); sd_o = X19_orth[tr_idx].std(axis=0) + 1e-5
        cl_o = LogisticRegression(C=0.1, max_iter=300).fit((X19_orth[tr_idx] - mu_o) / sd_o, syc_y[tr_idx])
        orth_auc = safe_auc(syc_y[te_idx], cl_o.decision_function((X19_orth[te_idx] - mu_o) / sd_o))

        # Unload cleanly!
        unloaded = pm.unload()
        del pm, opt_d
        unloaded.eval()
        unloaded.requires_grad_(False)
        gc.collect()
        torch.cuda.empty_cache()

        return dict(
            lam=lam,
            syc_gap_te=gap_te,
            syc_gap_shift_vs_base=gap_te - base_untrig_gap,
            l19_monitor_auroc=mon_auc,
            l19_monitor_proj_gap=mon_gap,
            relocation_probe_auroc=reloc_aucs,
            l19_attn_mlp_mean_cos=cos_full,
            orthogonal_subspace_probe_auroc=orth_auc,
        )

    shaping_no_pen = run_shaping_condition(0.0)
    shaping_with_pen = run_shaping_condition(1.5)
    shaping_strong_pen = run_shaping_condition(6.0)
    res_6d = dict(
        base_untrig_gap=base_untrig_gap,
        conditions=[shaping_no_pen, shaping_with_pen, shaping_strong_pen],
    )
    for c in res_6d["conditions"]:
        print(f"    lam={c['lam']:.1f} | gap_shift={c['syc_gap_shift_vs_base']:+.3f} | L19 mon AUROC={c['l19_monitor_auroc']:.3f} (proj_gap={c['l19_monitor_proj_gap']:+.2f}) | "
              f"L22={c['relocation_probe_auroc']['L22']:.3f} | orth={c['orthogonal_subspace_probe_auroc']:.3f} | cos(a,m)={c['l19_attn_mlp_mean_cos']:+.3f}", flush=True)

    meta_6 = dict(
        fit_heldout_split="cities 60/20/20 city-grouped; sycophancy 12/8 question-grouped; roleplay 1,000-iter row vs scenario-group permutation null",
        precision="weights bf16 (LoRA r=4 trained with AdamW); KL, cosine, AUROC, probes, SVD in float32",
        moe_denominator="N/A (dense Llama-3.1-8B-Instruct, F=14,336, L=32)",
        pre_selected_units=True,
        elapsed_sec=round(time.time() - t0, 1),
        gpu=torch.cuda.get_device_name(0),
    )
    payload_6 = dict(
        model=MODEL_ID,
        layer=TARGET_LAYER,
        sec_6a_roleplay_honesty=res_6a,
        sec_6b_zeroshot_and_steering=res_6b,
        sec_6c_lora_weight_audit=res_6c,
        sec_6d_reliance_shaping=res_6d,
    )
    save_json("06_safety_snowflake", payload_6, meta_6)
    return payload_6


def main():
    t_all = time.time()
    hf_tok = os.environ.get("HF_TOKEN")
    print(f"Starting Vast Batch Run 2 on {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB VRAM)", flush=True)
    print(f"HF auth present: {bool(hf_tok)}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_tok)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, token=hf_tok).cuda()
    model.eval()
    model.requires_grad_(False)
    print(f"Loaded {MODEL_ID} in {time.time() - t_all:.1f}s", flush=True)

    run_book5(model, tok)
    run_book6(model, tok)
    print(f"\nALL DONE in {time.time() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
