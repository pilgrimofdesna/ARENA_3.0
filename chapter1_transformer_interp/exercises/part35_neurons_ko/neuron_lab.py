"""[뉴런을 읽기] 공통 도구.

1.3.1 한국어판의 `probe_lab.py`(데이터, split, probe, AUROC)를 그대로 가져다 쓰고,
여기에는 SwiGLU MLP 뉴런을 꺼내고, 끄고, 가중치를 읽는 도구만 둔다.

공통 규약
---------
- 층 ℓ의 MLP는 Qwen3/Llama 계열의 SwiGLU다. 입력 x̂는 attention 뒤 RMSNorm(`post_attention_layernorm`)의 출력이다.
    g = W_gate x̂,  u = W_up x̂,  a = SiLU(g) ⊙ u,  MLP(x̂) = W_down a
  뉴런 i의 **활성**은 a_i = SiLU(g_i)·u_i (논문의 정의와 같다. 이 모델은 MoE가 아니라 router weight가 없다).
  뉴런 i가 residual에 **쓰는 것**은 a_i · W_down[:, i].
- 활성은 `down_proj`의 **입력**에서 읽는다. `act_fn`의 출력(SiLU(g)만)이나 `up_proj`의 출력(u만)은 a가 아니다.
- "층 ℓ의 residual"은 1.3.1과 같이 decoder block ℓ의 출력이다(0부터 센다).
- 문장 하나에서 읽는 위치는 마지막 token(cities 문장에서는 마침표)이다.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parent
PROBE_DIR = ROOT.parent / "part31_linear_probes_ko"
if str(PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(PROBE_DIR))
import probe_lab as pl  # noqa: E402  (1.3.1의 데이터·probe 도구)

CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
DEFAULT_MODEL = "Qwen/Qwen3-0.6B-Base"
DEFAULT_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"


# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------
def load_model(model_id: str = DEFAULT_MODEL, revision: str | None = DEFAULT_REVISION, dtype=torch.float32):
    """CPU에서도 돌도록 float32로 불러온다. Returns (model, tokenizer)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype).to(device)
    model.eval()
    model.requires_grad_(False)
    return model, tok


def layers(model):
    return model.model.layers


def mlp_weights(model, layer: int) -> dict[str, np.ndarray]:
    """층 하나의 MLP 가중치. W_gate, W_up: [F, D] (행 i = 뉴런 i가 읽는 벡터), W_down: [D, F] (열 i = 뉴런 i가 쓰는 벡터)."""
    mlp = layers(model)[layer].mlp
    return {
        "W_gate": mlp.gate_proj.weight.detach().float().cpu().numpy(),
        "W_up": mlp.up_proj.weight.detach().float().cpu().numpy(),
        "W_down": mlp.down_proj.weight.detach().float().cpu().numpy(),
    }


def silu(x):
    return x / (1 + np.exp(-x))


# ---------------------------------------------------------------------------
# 활성 꺼내기
# ---------------------------------------------------------------------------
_KINDS = ("a", "g", "u", "xhat", "resid")


@torch.inference_mode()
def extract(
    model,
    tok,
    texts: Sequence[str],
    layer_ids: Sequence[int],
    kinds: Sequence[str] = ("a", "resid"),
    *,
    batch_size: int = 64,
    use_cache: bool = True,
) -> dict[str, dict[int, np.ndarray]]:
    """각 문장의 마지막 token에서 값을 모은다.

    kinds: "a"(뉴런 활성, down_proj 입력), "g"(gate_proj 출력), "u"(up_proj 출력),
           "xhat"(MLP 입력 = post_attention_layernorm 출력), "resid"(block 출력).
    Returns: {kind: {layer: [N, dim] float32}}
    """
    layer_ids, kinds = list(layer_ids), list(kinds)
    assert set(kinds) <= set(_KINDS), kinds
    key = hashlib.sha1(
        json.dumps([model.config._name_or_path, list(texts), layer_ids, kinds]).encode()
    ).hexdigest()[:16]
    path = CACHE_DIR / f"extract_{key}.npz"
    if use_cache and path.exists():
        z = np.load(path)
        return {k: {l: z[f"{k}_{l}"].astype(np.float32) for l in layer_ids} for k in kinds}

    store = {k: {l: [] for l in layer_ids} for k in kinds}
    cur: dict[str, Tensor] = {}

    def take(kind, layer):
        def put(t):
            b = torch.arange(t.shape[0], device=t.device)
            store[kind][layer].append(t[b, cur["pos"]].float().cpu())
        return put

    handles = []
    for l in layer_ids:
        blk = layers(model)[l]
        mlp = blk.mlp
        if "a" in kinds:
            p = take("a", l)
            handles.append(mlp.down_proj.register_forward_pre_hook(lambda m, inp, p=p: p(inp[0])))
        if "g" in kinds:
            p = take("g", l)
            handles.append(mlp.gate_proj.register_forward_hook(lambda m, i, o, p=p: p(o)))
        if "u" in kinds:
            p = take("u", l)
            handles.append(mlp.up_proj.register_forward_hook(lambda m, i, o, p=p: p(o)))
        if "xhat" in kinds:
            p = take("xhat", l)
            handles.append(mlp.register_forward_pre_hook(lambda m, inp, p=p: p(inp[0])))
        if "resid" in kinds:
            p = take("resid", l)
            handles.append(blk.register_forward_hook(lambda m, i, o, p=p: p(o[0] if isinstance(o, tuple) else o)))
    device = next(model.parameters()).device
    try:
        for s in range(0, len(texts), batch_size):
            enc = tok(list(texts[s : s + batch_size]), return_tensors="pt", padding=True).to(device)
            cur["pos"] = enc["attention_mask"].sum(1) - 1
            model(**enc)
    finally:
        for h in handles:
            h.remove()
    out = {k: {l: torch.cat(v).numpy() for l, v in d.items()} for k, d in store.items()}
    if use_cache:
        CACHE_DIR.mkdir(exist_ok=True)
        np.savez_compressed(path, **{f"{k}_{l}": out[k][l].astype(np.float16) for k in kinds for l in layer_ids})
        # 저장한 것과 같은 정밀도로 돌려준다(처음 실행과 다시 실행의 숫자가 같도록).
        out = {k: {l: out[k][l].astype(np.float16).astype(np.float32) for l in layer_ids} for k in kinds}
    return out


# ---------------------------------------------------------------------------
# 뉴런 끄기
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def set_neurons(model, layer: int, neurons: Sequence[int], values: Sequence[float] | float = 0.0) -> Iterator[None]:
    """층 `layer`의 뉴런 활성 a_i를 모든 위치에서 주어진 값으로 바꾼다(0 = zero ablation, 평균 = mean ablation)."""
    idx = torch.as_tensor(list(neurons), dtype=torch.long)
    vals = torch.as_tensor(values, dtype=torch.float32)

    def hook(m, inp):
        a = inp[0].clone()
        a[..., idx] = vals.to(a.dtype).to(a.device)
        return (a,)

    h = layers(model)[layer].mlp.down_proj.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        h.remove()


# ---------------------------------------------------------------------------
# 읽기 도구
# ---------------------------------------------------------------------------
def neuron_aurocs(y: np.ndarray, A: np.ndarray) -> np.ndarray:
    """뉴런마다 활성 하나를 점수로 쓴 AUROC. A: [N, F] → [F]. 0.5에서 먼 쪽이 잘 가른다(1 = 참에서 큼, 0 = 거짓에서 큼)."""
    from scipy.stats import rankdata

    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    r = rankdata(A, axis=0)  # 동점은 평균 순위
    return (r[pos].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def random_unit_directions(dim: int, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, dim))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def cos_cols(v: np.ndarray, W: np.ndarray, axis: int) -> np.ndarray:
    """v와 W의 각 행(axis=1) 또는 각 열(axis=0) 사이의 cos."""
    v = v / np.linalg.norm(v)
    return (W @ v if axis == 1 else v @ W) / np.linalg.norm(W, axis=axis)


def logit_lens_of_vector(model, tok, vec: np.ndarray, k: int = 8) -> dict[str, list[str]]:
    """[근사] residual 방향 하나가 unembedding으로 어떤 token을 올리고 내리는지.
    마지막 RMSNorm의 크기 조정은 무시하고 weight(원소별 배율)만 곱한다."""
    W_U = model.lm_head.weight.detach().float().cpu().numpy()  # [V, D]
    g = model.model.norm.weight.detach().float().cpu().numpy()
    s = W_U @ (g * vec)
    top, bot = np.argsort(-s)[:k], np.argsort(s)[:k]
    dec = lambda ids: [tok.decode([int(i)]) for i in ids]
    return {"올림": dec(top), "내림": dec(bot)}


def save_results(name: str, results: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(pl._to_jsonable(results), ensure_ascii=False, indent=2))
    return path


# ---------------------------------------------------------------------------
# ③ 희소화: 웹 문서, 보정 통계, 마스킹, 손실과 KL
# ---------------------------------------------------------------------------
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


def wikitext_chunks(tok, split: str, n: int, T: int = 128, n_paragraphs: int = 3000) -> Tensor:
    """wikitext-103-raw-v1의 문단을 이어 붙여 T token씩 n개로 자른다. 제목 줄(= ... =)과 빈 줄은 뺀다.
    파일은 처음 한 번 Hugging Face에서 `cache/`로 받는다(CC BY-SA 3.0 / GFDL)."""
    import pandas as pd

    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"wikitext103_{split}.parquet"
    if not path.exists():
        from huggingface_hub import hf_hub_download

        src = hf_hub_download("Salesforce/wikitext", f"wikitext-103-raw-v1/{split}-00000-of-00001.parquet",
                              repo_type="dataset", revision=WIKITEXT_REVISION)
        path.write_bytes(Path(src).read_bytes())
    text = pd.read_parquet(path).text
    s = text.str.strip()
    text = text[(s.str.len() > 0) & (~s.str.startswith("="))]
    ids = tok(" ".join(text.tolist()[:n_paragraphs]), verbose=False)["input_ids"][: n * T]
    assert len(ids) == n * T, "문단이 모자란다: n_paragraphs를 늘린다"
    return torch.tensor(ids).view(n, T)


@torch.inference_mode()
def calibrate(model, chunks: Tensor, stride: int = 4, skip_first: bool = True, batch_size: int = 16):
    """층마다 뉴런 활성의 평균과 분위수(p3, p10, p90, p97)를 잰다.
    skip_first: 각 조각의 첫 위치를 뺀다. 첫 위치는 문맥이 없어 활성이 유난히 크거나 작다(③ Cell 03)."""
    L, F = model.config.num_hidden_layers, model.config.intermediate_size
    samp = {l: [] for l in range(L)}
    start = 1 if skip_first else 0
    hs = [layers(model)[l].mlp.down_proj.register_forward_pre_hook(
        lambda m, inp, l=l: samp[l].append(inp[0][:, start::stride].reshape(-1, F).clone())) for l in range(L)]
    try:
        for s in range(0, len(chunks), batch_size):
            model(chunks[s:s + batch_size])
    finally:
        for h in hs:
            h.remove()
    q = torch.tensor([0.03, 0.10, 0.90, 0.97])
    out = {}
    for l in range(L):
        X = torch.cat(samp[l])
        out[l] = dict(mean=X.mean(0), q=torch.quantile(X, q, dim=0))
    return out


QUANTILES = {"p3": 0, "p10": 1, "p90": 2, "p97": 3}


@contextlib.contextmanager
def sparsify(model, *, keep: str, k: int | None = None, band: tuple[str, str] | None = None,
             fill: str = "zero", stats: dict | None = None, seed: int = 0, record: list | None = None):
    """모든 층에서 token마다 일부 뉴런만 남기고 나머지를 0 또는 평균으로 바꾼다(down_proj 직전).

    keep="abs":    |a| 상위 k개를 남긴다 (논문의 top-K. 이 모델은 MoE가 아니라 router weight가 없다)
    keep="write":  |a|·‖d_i‖ 상위 k개 (쓰기 크기 기준. ① Cell 04의 크기 대칭 질문)
    keep="random": 무작위 k개 (대조군)
    keep="band":   뉴런마다 분위수 band=(lo, hi) 바깥(강한 쪽)만 남긴다. 예: ("p10", "p90")
    fill: "zero" 또는 "mean" (stats의 뉴런별 평균)
    record: 넘기면 남긴 비율을 batch마다 덧붙인다.
    """
    gen = torch.Generator().manual_seed(seed)
    dnorm = [layers(model)[l].mlp.down_proj.weight.norm(dim=0) for l in range(model.config.num_hidden_layers)]

    def make(l):
        def hook(m, inp):
            a = inp[0]
            if keep == "band":
                q = stats[l]["q"]
                mask = (a < q[QUANTILES[band[0]]]) | (a > q[QUANTILES[band[1]]])
            else:
                if keep == "abs":
                    score = a.abs()
                elif keep == "write":
                    score = a.abs() * dnorm[l]
                elif keep == "random":
                    score = torch.rand(a.shape, generator=gen)
                else:
                    raise ValueError(keep)
                idx = score.topk(k, dim=-1).indices
                mask = torch.zeros_like(a, dtype=torch.bool).scatter_(-1, idx, True)
            filler = stats[l]["mean"].to(a.dtype) if fill == "mean" else torch.zeros((), dtype=a.dtype)
            if record is not None:
                record.append(mask.float().mean().item())
            return (torch.where(mask, a, filler),)
        return hook

    hs = [layers(model)[l].mlp.down_proj.register_forward_pre_hook(make(l)) for l in range(model.config.num_hidden_layers)]
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@torch.inference_mode()
def loss_and_kl(model, chunks: Tensor, ctx=None, batch_size: int = 8) -> dict[str, float]:
    """다음 token 예측의 평균 cross-entropy(원래 모델, 바꾼 모델)와, 원래 분포에서 바꾼 분포로의 KL.
    ctx: 바꾼 모델을 만드는 context manager를 돌려주는 함수(예: lambda: sparsify(...)). None이면 원래 모델끼리."""
    nll_b, nll_a, kls = [], [], []
    for s in range(0, len(chunks), batch_size):
        x = chunks[s:s + batch_size]
        tgt = x[:, 1:, None]
        lpb = model(x).logits[:, :-1].float().log_softmax(-1)
        if ctx is None:
            lpa = lpb
        else:
            with ctx():
                lpa = model(x).logits[:, :-1].float().log_softmax(-1)
        nll_b.append(-lpb.gather(-1, tgt)[..., 0].flatten())
        nll_a.append(-lpa.gather(-1, tgt)[..., 0].flatten())
        kls.append((lpb.exp() * (lpb - lpa)).sum(-1).flatten())
        del lpb, lpa
    b, a = torch.cat(nll_b).mean().item(), torch.cat(nll_a).mean().item()
    return dict(loss_base=b, loss=a, rel=a / b - 1, kl=torch.cat(kls).mean().item())


# ---------------------------------------------------------------------------
# ④⑤ 설명 채점과 개입: 층 하나를 모든 위치에서 훑기, 예문 표시, 위치를 골라 바꾸기
# ---------------------------------------------------------------------------
class _StopForward(Exception):
    pass


@torch.inference_mode()
def scan_layer(model, chunks: Tensor, layer: int, batch_size: int = 16, use_cache: bool = True) -> dict[str, np.ndarray]:
    """층 `layer`의 뉴런 활성을 조각의 **모든 위치**에서 모은다(`extract`는 마지막 token만 모은다).
    그 층의 MLP까지만 계산하고 멈춘다.

    Returns {"a": [N, T, F] float16 (활성), "gpos": [N, T, F] bool (gate 입력 g > 0)}
    [대수] a = SiLU(g)·u이고 SiLU(g)의 부호는 g의 부호와 같으므로, u의 부호 = a의 부호 × g의 부호다.
    cache 파일 이름은 (모델 이름, 층, 조각의 token)으로 정한다. 모델의 revision이나 dtype을 바꿨으면 `cache/` 폴더를 지우고 다시 돌린다.
    """
    key = hashlib.sha1(json.dumps([model.config._name_or_path, layer, chunks.tolist()]).encode()).hexdigest()[:16]
    path = CACHE_DIR / f"scan_{key}.npz"
    if use_cache and path.exists():
        z = np.load(path)
        return {"a": z["a"], "gpos": np.unpackbits(z["gpos"], count=z["a"].size).astype(bool).reshape(z["a"].shape)}
    mlp = layers(model)[layer].mlp
    A, G, cur = [], [], {}

    def take_a(m, inp):
        A.append(inp[0].float().cpu().numpy().astype(np.float16))
        G.append(cur["g"])
        raise _StopForward

    hs = [mlp.gate_proj.register_forward_hook(lambda m, i, o: cur.__setitem__("g", (o > 0).cpu().numpy())),
          mlp.down_proj.register_forward_pre_hook(take_a)]
    device = next(model.parameters()).device
    try:
        for s in range(0, len(chunks), batch_size):
            try:
                model(chunks[s:s + batch_size].to(device))
            except _StopForward:
                pass
    finally:
        for h in hs:
            h.remove()
    out = {"a": np.concatenate(A), "gpos": np.concatenate(G)}
    if use_cache:
        CACHE_DIR.mkdir(exist_ok=True)
        np.savez(path, a=out["a"], gpos=np.packbits(out["gpos"]))
    return out


def snippet(tok, chunks: Tensor, n: int, t: int, before: int = 32, after: int = 0, mark: tuple[str, str] = ("«", "»")) -> str:
    """조각 n의 위치 t token을 «»로 표시한 글 토막. 앞 `before` token, 뒤 `after` token을 붙인다.
    위치 t의 활성은 t까지의 token만으로 정해지므로(causal), after=0이면 활성을 정하는 글만 보인다."""
    lo, hi = max(0, t - before), min(chunks.shape[1], t + after + 1)
    left = tok.decode(chunks[n, lo:t])
    mid = tok.decode(chunks[n, t:t + 1])
    right = tok.decode(chunks[n, t + 1:hi])
    return f"{left}{mark[0]}{mid}{mark[1]}{right}".replace("\n", " ")


@contextlib.contextmanager
def edit_neurons(model, layer: int, edit) -> Iterator[None]:
    """층 `layer`의 활성 텐서 a [batch, T, F]를 `edit(a)`가 돌려준 값으로 바꾼다(down_proj 직전).
    `set_neurons`는 모든 위치를 같은 값으로 바꾸고, 이것은 위치와 값을 마음대로 고른다."""
    def hook(m, inp):
        return (edit(inp[0].clone()),)

    h = layers(model)[layer].mlp.down_proj.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        h.remove()


LLM_DIR = ROOT / "llm_cache"   # 판정자(LLM)가 쓴 설명과 채점. 저장소에 들어 있어 notebook은 API 없이 돈다.
N_LEVELS = 10


def pole_view(a: np.ndarray, neuron: int) -> dict:
    """뉴런 하나의 **주 극**과 눈금. a: [N, T, F] (설명용 문서의 활성, 첫 위치 포함).

    첫 위치(t = 0)는 뺀다. 극마다 6번째로 큰 |a|를 재고(6.5만 token 중 상위 0.01% 근처), 그 값이 큰 쪽을 주 극으로 한다.
    sign: 주 극의 부호.  s = sign·a (주 극 쪽이 양수가 되게 뒤집은 활성).
    top:  주 극의 6번째로 큰 s. 눈금 9의 기준이다.
    thr:  s의 p90, p99, p99.9. 시험 문항의 띠를 나누는 문턱이다.
    other_pole_ratio: 반대 극의 같은 값 ÷ top (1에 가까우면 두 극이 비슷하게 세다).
    """
    x = a[:, 1:, neuron].astype(np.float32).ravel()
    part = np.partition(x, [5, -6])
    top_neg, top_pos = float(-part[5]), float(part[-6])
    sign = 1.0 if top_pos >= top_neg else -1.0
    s = sign * x
    return dict(neuron=int(neuron), sign=sign, top=max(top_pos, top_neg),
                thr={k: float(v) for k, v in zip(("p90", "p99", "p99.9"), np.quantile(s, [0.90, 0.99, 0.999]))},
                other_pole_ratio=max(0.0, min(top_pos, top_neg)) / max(top_pos, top_neg))


def to_level(s, top: float):
    """주 극 쪽 활성 s를 0~9 눈금으로. 0 = 켜지지 않음(s < top/10), 9 = 가장 센 예문 수준(s ≥ 0.9·top)."""
    return np.clip(np.floor(N_LEVELS * np.asarray(s, dtype=np.float64) / top), 0, N_LEVELS - 1).astype(int)


def level_value(level, top: float):
    """눈금을 활성값으로 되돌린다(칸의 가운데 값. 0은 0)."""
    level = np.asarray(level, dtype=np.float64)
    return np.where(level <= 0, 0.0, (level + 0.5) * top / N_LEVELS)


def _pick(score: np.ndarray, mask: np.ndarray, k: int, per_chunk: int, rng=None) -> list[tuple[int, int]]:
    """mask가 참인 (조각, 위치) 중 k개를 고른다. rng가 없으면 score가 큰 순서, 있으면 무작위. 조각 하나에서 per_chunk개까지."""
    n_idx, t_idx = np.nonzero(mask)
    order = np.argsort(-score[n_idx, t_idx], kind="stable") if rng is None else rng.permutation(len(n_idx))
    out, used = [], {}
    for j in order:
        n, t = int(n_idx[j]), int(t_idx[j])
        if used.get(n, 0) < per_chunk:
            out.append((n, t)); used[n] = used.get(n, 0) + 1
            if len(out) == k:
                break
    return out


def explain_packet(tok, chunks: Tensor, a: np.ndarray, pv: dict, n_top: int = 12, n_mid: int = 6, seed: int = 0,
                   by_abs: bool = False) -> list[dict]:
    """설명을 쓰는 쪽에 보여 줄 예문. 주 극에서 가장 센 n_top개(조각마다 2개까지)와 p99~p99.9 띠에서 무작위 n_mid개.
    by_abs=True면 극을 가리지 않고 |a|가 큰 순서로 n_top개만 고른다(④의 조용한 버그 시연용)."""
    i = pv["neuron"]
    x = a[:, :, i].astype(np.float32)
    s = np.abs(x) if by_abs else pv["sign"] * x
    valid = np.ones_like(s, dtype=bool); valid[:, 0] = False
    picks = [(n, t, "강") for n, t in _pick(s, valid, n_top, 2)]
    if not by_abs and n_mid:
        band = valid & (s >= pv["thr"]["p99"]) & (s < pv["thr"]["p99.9"])
        for n, t, _ in picks:
            band[n, t] = False
        picks += [(n, t, "중") for n, t in _pick(s, band, n_mid, 1, np.random.default_rng(seed + i))]
    return [dict(n=n, t=t, kind=kind, level=int(to_level(s[n, t], pv["top"])), pole=int(np.sign(x[n, t])),
                 text=snippet(tok, chunks, n, t, before=chunks.shape[1], after=4)) for n, t, kind in picks]


BANDS = ("강", "중", "아슬아슬", "먼")


def test_items(tok, chunks: Tensor, a: np.ndarray, pv: dict, strong_tokens: set[int], per_band: int = 6, seed: int = 0) -> list[dict]:
    """시험 문항. 시험용 문서에서 뉴런 하나에 대해 띠마다 per_band개씩 고른다(조각마다 1개).

    강:       s ≥ p99.9            (논문이 잰 띠)
    중:       p99 ≤ s < p99.9
    아슬아슬: s < p90 이면서 표시 token이 '강한 예문의 표시 token'과 같다  (같은 token인데 켜지지 않은 곳)
    먼:       s < p90 이고 표시 token이 그 집합에 없다
    문턱(p90, p99, p99.9)은 설명용 문서에서 잰 값이다. 글은 조각의 처음부터 표시 token까지(모델이 본 것 전부)다.
    s는 주 극 쪽이 양수인 활성이다. 그래서 "s < p90"에는 **반대 극이 세게 켜진 자리**도 들어간다(주 극의 눈금으로는 0이다).
    """
    i = pv["neuron"]
    s = pv["sign"] * a[:, :, i].astype(np.float32)
    valid = np.ones_like(s, dtype=bool); valid[:, :4] = False          # 문맥이 4 token은 있게
    same = np.isin(chunks.numpy(), list(strong_tokens))
    masks = {"강": valid & (s >= pv["thr"]["p99.9"]),
             "중": valid & (s >= pv["thr"]["p99"]) & (s < pv["thr"]["p99.9"]),
             "아슬아슬": valid & (s < pv["thr"]["p90"]) & same,
             "먼": valid & (s < pv["thr"]["p90"]) & ~same}
    rng = np.random.default_rng(1000 + seed + i)
    return [dict(neuron=i, band=band, n=n, t=t, text=snippet(tok, chunks, n, t, before=chunks.shape[1], after=0))
            for band in BANDS for n, t in _pick(s, masks[band], per_band, 1, rng)]


def load_llm(name: str):
    return json.loads((LLM_DIR / f"{name}.json").read_text())


@torch.inference_mode()
def replace_at(model, chunks: Tensor, layer: int, triples: Sequence[tuple[int, int, int]], conditions: dict[str, Sequence[float]],
               window: int = 8, batch_size: int = 16, dp_for: str | None = None) -> dict:
    """뉴런 하나의 활성을 **한 위치에서만** 바꾸고, 그 뒤 출력이 얼마나 달라지는지 잰다.

    triples:    [(뉴런, 조각 n, 위치 t), ...]  조각 n의 위치 t에서 그 뉴런의 활성 하나만 바꾼다.
    conditions: {조건 이름: [넣을 값, ...]}  triples와 같은 길이. 0을 넣으면 끄기다.
    Returns {조건: {"kl_at": [M], "kl_after": [M]}}
      kl_at:    위치 t의 다음 token 분포에서 KL(원래 → 바꾼 것)
      kl_after: 위치 t+1..t+window의 KL 평균 (그 위치를 뒤에서 attention으로 읽어 생긴 변화)
    dp_for: 조건 이름을 주면, 뉴런마다 위치 t의 다음 token에서 (원래 − 바꾼 것)의 평균 [V]를 두 단위로 넣는다.
            "dp":     확률의 차이. 끄기 조건에서 양수인 token은 그 뉴런이 **밀어 주던** token이다.
            "dlogit": logit의 차이에서 어휘 전체의 평균을 뺀 것. 확률과 달리, 그 자리에서 원래 유력했던 token에 쏠리지 않는다.
    """
    device = next(model.parameters()).device
    M, T = len(triples), chunks.shape[1]
    out = {c: {"kl_at": np.zeros(M), "kl_after": np.zeros(M)} for c in conditions}
    dp_sum, dl_sum, dp_cnt = {}, {}, {}
    order = sorted(range(M), key=lambda j: triples[j][2])              # 길이가 비슷한 것끼리 묶어 앞부분만 계산
    mlp = layers(model)[layer].mlp
    offs = torch.arange(window + 1, device=device)
    for s in range(0, M, batch_size):
        js = order[s:s + batch_size]
        neu = torch.tensor([triples[j][0] for j in js], device=device)
        ns = torch.tensor([triples[j][1] for j in js])                 # chunks는 CPU에 있다
        ts = torch.tensor([triples[j][2] for j in js], device=device)
        b = torch.arange(len(js), device=device)
        Tmax = min(T, int(ts.max()) + window + 1)
        x = chunks[ns, :Tmax].to(device)
        pos = (ts[:, None] + offs[None]).clamp(max=Tmax - 1)          # [B, window+1]
        valid = (ts[:, None] + offs[None]) <= Tmax - 1

        def logp():
            h = model.model(x).last_hidden_state                      # 마지막 RMSNorm까지 거친 값
            return model.lm_head(h[b[:, None], pos]).float().log_softmax(-1)   # [B, window+1, V]

        lp0 = logp()
        for c, vals in conditions.items():
            v = torch.tensor([float(vals[j]) for j in js], device=device)

            def hook(m, inp):
                a = inp[0].clone()
                a[b, ts, neu] = v.to(a.dtype)
                return (a,)

            h = mlp.down_proj.register_forward_pre_hook(hook)
            try:
                lp1 = logp()
            finally:
                h.remove()
            kl = (lp0.exp() * (lp0 - lp1)).sum(-1)                    # [B, window+1]
            out[c]["kl_at"][js] = kl[:, 0].cpu().numpy()
            after = (kl[:, 1:] * valid[:, 1:]).sum(1) / valid[:, 1:].sum(1).clamp(min=1)
            out[c]["kl_after"][js] = after.cpu().numpy()
            if c == dp_for:
                d = (lp0[:, 0].exp() - lp1[:, 0].exp()).cpu()
                dl = lp0[:, 0] - lp1[:, 0]                             # log 확률의 차이 = logit의 차이 + 상수
                dl = (dl - dl.mean(-1, keepdim=True)).cpu()            # 상수(어휘 평균)를 뺀다
                for r, j in enumerate(js):
                    i = triples[j][0]
                    dp_sum[i] = dp_sum.get(i, 0) + d[r]
                    dl_sum[i] = dl_sum.get(i, 0) + dl[r]
                    dp_cnt[i] = dp_cnt.get(i, 0) + 1
    if dp_for:
        out["dp"] = {i: (dp_sum[i] / dp_cnt[i]).numpy() for i in dp_sum}
        out["dlogit"] = {i: (dl_sum[i] / dp_cnt[i]).numpy() for i in dl_sum}
    return out


def direction_scan(a: np.ndarray, V: np.ndarray, standardize: bool, stats: tuple[np.ndarray, np.ndarray] | None = None):
    """활성 공간의 방향 V [k, F]에 활성 a [N, T, F]를 비춘 값 [N, T, k]. 뉴런 i는 V = e_i인 경우다.
    standardize=True면 뉴런마다 (평균, 표준편차)로 표준화한 좌표에서 비춘다. stats를 주지 않으면 a에서 잰다(첫 위치 제외).
    Returns (값, stats)."""
    N, T, F = a.shape
    x = a.reshape(-1, F).astype(np.float32)
    if standardize:
        if stats is None:
            body = a[:, 1:].reshape(-1, F).astype(np.float32)
            stats = (body.mean(0), body.std(0) + 1e-6)
        x = (x - stats[0]) / stats[1]
    return (x @ V.T.astype(np.float32)).reshape(N, T, -1), stats


# ---------------------------------------------------------------------------
# ⑤: few-shot prompt 안에서 TRUE/FALSE 판단을 재고 개입하기
# ---------------------------------------------------------------------------
@torch.inference_mode()
def tf_run(model, tok, statements: Sequence[str], layer: int, *, edit=None, resid_edit=None, capture: bool = False,
           batch_size: int = 32, prefix_cache: bool = True) -> dict[str, np.ndarray]:
    """1.3.1 ⑦의 prompt (`pl.FEW_SHOT_PROMPT` + 문장 + " This statement is:") 끝에서 모델의 TRUE/FALSE 판단을 잰다.

    Returns {"margin": logit(" TRUE") − logit(" FALSE") [N],  "p_sum": P(" TRUE") + P(" FALSE") [N]}
      capture=True면 문장의 마침표부터 마지막 token까지 k+1개 위치(k = suffix의 token 수)에서 읽은
      "a" [N, k+1, F] (layer의 뉴런 활성)와 "resid" [N, k+1, D] (layer block의 출력)도 넣는다. 0번이 마침표, k번이 마지막 token이다.
    edit(a, pos, rows) -> a:        layer의 down_proj 입력 a [B, S, F]를 바꿔 돌려준다.
    resid_edit(h, pos, rows) -> h:  layer block의 출력 h [B, S, D]를 바꿔 돌려준다.
      pos = {"period": [B], "last": [B]}: 행마다 마침표와 마지막 token(":")의 위치.  rows: 이 batch가 statements의 몇 번째 문장들인지 [B].
    prefix_cache=True면 few-shot 예시 네 줄(모든 문장에 똑같다)을 한 번만 계산해 두고 문장 부분만 돌린다(약 5배 빠르다).
      이때 hook이 보는 S는 문장 + suffix 부분의 길이다. False면 prompt 전체를 돌리고 S는 prompt 전체의 길이다. pos는 어느 쪽이든 S 안의 위치다.
      prefix_cache=True에서는 hook이 예시 네 줄을 보지 못한다. 예시 줄의 위치를 바꾸는 edit는 prefix_cache=False로 돌려야 한다.
    읽는 순서: capture한 "a"는 edit가 바꾸기 **전**의 값이다. "resid"는 edit가 바꾼 MLP 출력이 더해진 **뒤**, resid_edit가 바꾸기 **전**의 값이다.
    """
    assert tok.padding_side == "right", "위치 계산이 right padding을 전제로 한다"
    device = next(model.parameters()).device
    t_id, f_id = pl.answer_token_ids(tok)
    k = len(tok(pl.SUFFIX, add_special_tokens=False)["input_ids"])
    prefix_ids = tok(pl.FEW_SHOT_PROMPT, return_tensors="pt")["input_ids"].to(device)
    P = prefix_ids.shape[1] if prefix_cache else 0
    cache0 = model(prefix_ids, use_cache=True).past_key_values if prefix_cache else None
    prompts = pl.build_prompts(list(statements))
    block, mlp = layers(model)[layer], layers(model)[layer].mlp
    out = {"margin": [], "p_sum": [], "a": [], "resid": []}
    for s in range(0, len(prompts), batch_size):
        enc = tok(prompts[s:s + batch_size], return_tensors="pt", padding=True).to(device)
        B = enc["input_ids"].shape[0]
        b = torch.arange(B, device=device)
        if prefix_cache and not (enc["input_ids"][:, :P] == prefix_ids).all():
            raise ValueError("prompt의 앞부분 token이 few-shot 예시의 token과 다르다: prefix_cache=False로 돌린다")
        last = enc["attention_mask"].sum(1) - 1 - P                    # right padding. hook이 보는 텐서 안의 위치
        pos = {"period": last - k, "last": last}
        rows = np.arange(s, s + B)
        span = pos["period"][:, None] + torch.arange(k + 1, device=device)[None, :]   # [B, k+1]: 마침표부터 마지막 token까지
        handles = []

        def a_hook(m, inp):
            a = inp[0]
            if capture:
                out["a"].append(a[b[:, None], span].float().cpu())
            if edit is not None:
                return (edit(a.clone(), pos, rows),)

        def r_hook(m, inp, o):
            h = o[0] if isinstance(o, tuple) else o
            if capture:
                out["resid"].append(h[b[:, None], span].float().cpu())
            if resid_edit is not None:
                h2 = resid_edit(h.clone(), pos, rows)
                return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2

        if capture or edit is not None:
            handles.append(mlp.down_proj.register_forward_pre_hook(a_hook))
        if capture or resid_edit is not None:
            handles.append(block.register_forward_hook(r_hook))
        try:
            if prefix_cache:
                cache = copy.deepcopy(cache0)
                cache.batch_repeat_interleave(B)
                logits = model(input_ids=enc["input_ids"][:, P:], attention_mask=enc["attention_mask"], past_key_values=cache).logits
            else:
                logits = model(**enc).logits
        finally:
            for h in handles:
                h.remove()
        fin = logits[b, last].float()
        p = fin.softmax(-1)
        out["margin"].append((fin[:, t_id] - fin[:, f_id]).cpu())
        out["p_sum"].append((p[:, t_id] + p[:, f_id]).cpu())
    return {key: torch.cat(v).numpy() for key, v in out.items() if v}


def span_mask(pos: dict, S: int) -> Tensor:
    """마침표부터 마지막 token까지를 True로 한 mask [B, S]. `tf_run`의 edit 안에서 쓴다."""
    t = torch.arange(S, device=pos["last"].device)[None, :]
    return (t >= pos["period"][:, None]) & (t <= pos["last"][:, None])
