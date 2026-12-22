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


def save_results(name: str, results: dict, meta: dict | None = None) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    payload = dict(results)
    if meta is not None:
        payload["_meta"] = meta
    path.write_text(json.dumps(pl._to_jsonable(payload), ensure_ascii=False, indent=2))
    return path


def free_large_globals(ns: dict, min_mb: float = 100.0) -> list[str]:
    """노트북/스크립트 전역 네임스페이스에서 큰 모델·텐서를 해제하고 GPU 캐시를 비운다."""
    import gc

    freed = []
    for k, v in list(ns.items()):
        if k.startswith("_"):
            continue
        size_bytes = 0
        if isinstance(v, torch.nn.Module):
            size_bytes = sum(p.numel() * p.element_size() for p in v.parameters())
        elif isinstance(v, torch.Tensor):
            size_bytes = v.numel() * v.element_size()
        elif isinstance(v, np.ndarray):
            size_bytes = v.nbytes
        if size_bytes >= min_mb * 1024 * 1024:
            del ns[k]
            freed.append(f"{k} ({size_bytes / 1024**2:.0f} MiB)")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return freed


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
    skip_first: 각 조각의 첫 위치를 뺀다. 첫 위치는 문맥이 없어 활성이 유난히 크거나 작다(③ Cell 03).
    GPU/CPU 안전: 입력 batch를 model.device로 옮기고 표본은 CPU float32로 모은다."""
    L, F = model.config.num_hidden_layers, model.config.intermediate_size
    device = next(model.parameters()).device
    samp = {l: [] for l in range(L)}
    start = 1 if skip_first else 0
    hs = [layers(model)[l].mlp.down_proj.register_forward_pre_hook(
        lambda m, inp, l=l: samp[l].append(inp[0][:, start::stride].reshape(-1, F).detach().float().cpu())) for l in range(L)]
    try:
        for s in range(0, len(chunks), batch_size):
            model(chunks[s:s + batch_size].to(device))
    finally:
        for h in hs:
            h.remove()
    q = torch.tensor([0.03, 0.10, 0.90, 0.97], dtype=torch.float32)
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
    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    dnorm = [layers(model)[l].mlp.down_proj.weight.detach().float().norm(dim=0).to(device)
             for l in range(model.config.num_hidden_layers)]

    def make(l):
        mean_l = stats[l]["mean"].to(device) if (stats is not None and fill == "mean") else None
        q_l = stats[l]["q"].to(device) if (stats is not None and keep == "band") else None

        def hook(m, inp):
            a = inp[0]
            af = a.float()
            if keep == "band":
                mask = (af < q_l[QUANTILES[band[0]]]) | (af > q_l[QUANTILES[band[1]]])
            else:
                if keep == "abs":
                    score = af.abs()
                elif keep == "write":
                    score = af.abs() * dnorm[l]
                elif keep == "random":
                    score = torch.rand(af.shape, device=a.device, generator=gen)
                else:
                    raise ValueError(keep)
                idx = score.topk(k, dim=-1).indices
                mask = torch.zeros_like(af, dtype=torch.bool).scatter_(-1, idx, True)
            filler = mean_l.to(a.dtype) if fill == "mean" else torch.zeros((), device=a.device, dtype=a.dtype)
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
    ctx: 바꾼 모델을 만드는 context manager를 돌려주는 함수(예: lambda: sparsify(...)). None이면 원래 모델끼리.
    정밀도 규율: 항상 float32 log_softmax 위에서 계산한다."""
    device = next(model.parameters()).device
    nll_b, nll_a, kls = [], [], []
    for s in range(0, len(chunks), batch_size):
        x = chunks[s:s + batch_size].to(device)
        tgt = x[:, 1:, None]
        lpb = model(x).logits[:, :-1].float().log_softmax(-1)
        if ctx is None:
            lpa = lpb
        else:
            with ctx():
                lpa = model(x).logits[:, :-1].float().log_softmax(-1)
        nll_b.append((-lpb.gather(-1, tgt)[..., 0].flatten()).cpu())
        nll_a.append((-lpa.gather(-1, tgt)[..., 0].flatten()).cpu())
        kls.append(((lpb.exp() * (lpb - lpa)).sum(-1).flatten()).cpu())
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


# ---------------------------------------------------------------------------
# v2 확장 1: SwiGLU 4사분면 & CATS+MaskedFold (arXiv:2612.21007)
# ---------------------------------------------------------------------------
def quadrant_mask(g: Tensor, u: Tensor) -> dict[str, Tensor]:
    """SwiGLU 게이트(g)·업(u) 부호에 따른 4사분면 마스크.
    Q1: g>0, u>0 (열림, +극) | Q2: g>0, u<0 (열림, -극)
    Q3: g<0, u<0 (닫힘 누설, 이중 음수 +극) | Q4: g<0, u>0 (닫힘 누설, -극)"""
    return {
        "Q1": (g > 0) & (u > 0),
        "Q2": (g > 0) & (u < 0),
        "Q3": (g < 0) & (u < 0),
        "Q4": (g < 0) & (u > 0),
        "open_gate": g > 0,
    }


@torch.inference_mode()
def calibrate_conditional_mean(
    model,
    chunks: Tensor,
    *,
    mode: str = "cats",
    k_frac: float = 0.5,
    layer_ids: Sequence[int] | None = None,
    stride: int = 2,
    skip_first: bool = True,
    batch_size: int = 16,
) -> dict[int, dict[str, Tensor]]:
    """CATS (|SiLU(g)|) / Signed-Gate 50% (CG-Fold) / Closed-Gate (g<=0) / Top-k 보정 통계 추정 (arXiv:2612.21007 Eq. 2).

    [대수]
      - mu_cond = E[a | pruned] = sums / cnts           (MaskedFold Eq. 2, 잘린 위치에만 채움)
      - mu_flap = E[a * (1 - kept)] = p * mu_cond       (FLAP, 모든 토큰에 한 번만 더함)
      - b_fold = W_down @ mu_cond,  b_flap = W_down @ mu_flap
    mode:
      - "cats":        층별 임계값 tau_l로 |SiLU(g)| 하위 k_frac 비율을 자름 (논문 제안 CATS 규칙).
      - "signed_50":   층별 임계값 tau_l로 부호 있는 g 하위 k_frac 비율을 자름 (논문 §5.2 signed-gate / CG-Fold; 모든 모델에서 역효과 보고).
      - "closed_gate": g <= 0 (더 거친 고정 절단, 76–83%).
      - "below_topk":  token별 |a| 상위 k_frac 밖을 자름.
    """
    import torch.nn.functional as F

    device = next(model.parameters()).device
    L = model.config.num_hidden_layers
    F_dim = model.config.intermediate_size
    if layer_ids is None:
        layer_ids = list(range(L))
    start = 1 if skip_first else 0

    tau: dict[int, Tensor] = {}
    if mode in ("cats", "signed_50"):
        g_samples = {l: [] for l in layer_ids}
        hs = []
        for l in layer_ids:
            mlp = layers(model)[l].mlp
            if mode == "cats":
                score_fn = lambda t: F.silu(t).abs()
            else:
                score_fn = lambda t: t
            hs.append(mlp.gate_proj.register_forward_hook(
                lambda m, i, o, l=l, sf=score_fn: g_samples[l].append(sf(o[:, start::stride].detach().float()).reshape(-1, F_dim)[::4].cpu())
            ))
        try:
            for s in range(0, len(chunks), batch_size):
                model(chunks[s:s + batch_size].to(device))
        finally:
            for h in hs:
                h.remove()
        for l in layer_ids:
            cat = torch.cat(g_samples[l], dim=0).reshape(-1)
            if len(cat) > 2_000_000:
                idx = torch.linspace(0, len(cat) - 1, 2_000_000).long()
                cat = cat[idx]
            tau[l] = torch.quantile(cat, k_frac).float()
        del g_samples

    sums = {l: torch.zeros(F_dim, dtype=torch.float64) for l in layer_ids}
    cnts = {l: torch.zeros(F_dim, dtype=torch.float64) for l in layer_ids}
    closed_pruned = {l: 0.0 for l in layer_ids}
    total_pruned = {l: 0.0 for l in layer_ids}
    totals = {l: 0 for l in layer_ids}
    cur_g: dict[int, Tensor] = {}

    handles = []
    for l in layer_ids:
        mlp = layers(model)[l].mlp
        if mode in ("closed_gate", "cats", "signed_50"):
            handles.append(mlp.gate_proj.register_forward_hook(
                lambda m, i, o, l=l: cur_g.__setitem__(l, o[:, start::stride].detach().float().cpu())
            ))

        def take(m, inp, l=l):
            a = inp[0][:, start::stride].detach().float().cpu()
            flat_a = a.reshape(-1, F_dim)
            if mode == "closed_gate":
                gf = cur_g[l].reshape(-1, F_dim)
                pruned = (gf <= 0)
            elif mode == "cats":
                gf = cur_g[l].reshape(-1, F_dim)
                pruned = (F.silu(gf).abs() < tau[l])
            elif mode == "signed_50":
                gf = cur_g[l].reshape(-1, F_dim)
                pruned = (gf < tau[l])
            elif mode == "below_topk":
                assert 0.0 < k_frac < 1.0
                k = max(1, int(round(F_dim * k_frac)))
                idx = flat_a.abs().topk(k, dim=-1).indices
                kept = torch.zeros_like(flat_a, dtype=torch.bool).scatter_(-1, idx, True)
                pruned = ~kept
                gf = None
            else:
                raise ValueError(mode)
            sums[l] += torch.where(pruned, flat_a, torch.zeros_like(flat_a)).double().sum(0)
            cnts[l] += pruned.double().sum(0)
            totals[l] += flat_a.shape[0]
            if gf is not None:
                closed_pruned[l] += float((pruned & (gf <= 0)).sum().item())
                total_pruned[l] += float(pruned.sum().item())

        handles.append(mlp.down_proj.register_forward_pre_hook(take))
    try:
        for s in range(0, len(chunks), batch_size):
            model(chunks[s:s + batch_size].to(device))
    finally:
        for h in handles:
            h.remove()

    out = {}
    for l in layer_ids:
        p = (cnts[l] / max(totals[l], 1)).float()
        mu_cond = (sums[l] / cnts[l].clamp(min=1.0)).float()
        mu_flap = (sums[l] / max(totals[l], 1)).float()  # = p * mu_cond
        Wd = layers(model)[l].mlp.down_proj.weight.detach().float().cpu()
        b_fold = (Wd @ mu_cond).float()
        b_flap = (Wd @ mu_flap).float()
        cg_share = (closed_pruned[l] / max(total_pruned[l], 1.0)) if total_pruned[l] > 0 else float("nan")
        out[l] = dict(
            mode=mode,
            tau=tau[l] if mode in ("cats", "signed_50") else None,
            p=p,
            closed_gate_share_among_pruned=float(cg_share),
            mu_cond=mu_cond,
            mu_flap=mu_flap,
            mu_plus=mu_cond,   # backward-compatible alias
            mu_pr=mu_flap,     # backward-compatible alias
            b_fold=b_fold,
            b_flap=b_flap,
        )
    return out


@contextlib.contextmanager
def masked_fold_hook(
    model,
    stats: dict[int, dict[str, Tensor]],
    *,
    mode: str | None = None,
    k_frac: float = 0.5,
    layer_ids: Sequence[int] | None = None,
    use_fold: bool | None = None,
    fill_mode: str = "masked_fold",
) -> Iterator[None]:
    """가지치기 마스크와 4가지 대체 방식(zero / v2_bug / flap / masked_fold)을 적용한다 (v2.1 fix for F3.2).

    fill_mode:
      - "zero":        잘린 원소를 0으로 대체.
      - "masked_fold": Eq. 2 조건부 평균 mu_cond를 잘린 위치에만 채움: W_down(m*(a - mu_cond)) + W_down@mu_cond.
      - "flap":        비조건 평균 mu_flap(=p*mu_cond)을 모든 토큰에 더함: W_down(m*a) + W_down@mu_flap.
      - "v2_bug":      v2 초기 오구현(mu_flap을 잘린 위치에만 채움) — 조용한 버그 대조군으로만 사용.
    """
    import torch.nn.functional as F

    if use_fold is not None:
        fill_mode = "v2_bug" if use_fold else "zero"
    assert fill_mode in ("zero", "masked_fold", "flap", "v2_bug"), fill_mode
    device = next(model.parameters()).device
    if layer_ids is None:
        layer_ids = sorted(stats.keys())
    cur_g: dict[int, Tensor] = {}
    handles = []
    for l in layer_ids:
        st = stats[l]
        eff_mode = mode if mode is not None else st.get("mode", "closed_gate")
        mlp = layers(model)[l].mlp
        mu_cond = st["mu_cond"].to(device)
        mu_flap = st["mu_flap"].to(device)
        b_fold = st["b_fold"].to(device)
        b_flap = st["b_flap"].to(device)
        tau_l = st["tau"].to(device) if st.get("tau") is not None else None
        if eff_mode in ("closed_gate", "cats", "signed_50"):
            handles.append(mlp.gate_proj.register_forward_hook(
                lambda m, i, o, l=l: cur_g.__setitem__(l, o)
            ))

        def pre(m, inp, l=l, eff_mode=eff_mode, tau_l=tau_l, mu_cond=mu_cond, mu_flap=mu_flap):
            a = inp[0]
            if eff_mode == "closed_gate":
                keep_m = cur_g[l] > 0
            elif eff_mode == "cats":
                keep_m = F.silu(cur_g[l].float()).abs() >= tau_l
            elif eff_mode == "signed_50":
                keep_m = cur_g[l].float() >= tau_l
            elif eff_mode == "below_topk":
                k = max(1, int(round(a.shape[-1] * k_frac)))
                idx = a.abs().topk(k, dim=-1).indices
                keep_m = torch.zeros_like(a, dtype=torch.bool).scatter_(-1, idx, True)
            else:
                raise ValueError(eff_mode)
            if fill_mode == "masked_fold":
                return (torch.where(keep_m, (a.float() - mu_cond).to(a.dtype), torch.zeros((), device=a.device, dtype=a.dtype)),)
            if fill_mode == "v2_bug":
                return (torch.where(keep_m, (a.float() - mu_flap).to(a.dtype), torch.zeros((), device=a.device, dtype=a.dtype)),)
            return (torch.where(keep_m, a, torch.zeros((), device=a.device, dtype=a.dtype)),)

        handles.append(mlp.down_proj.register_forward_pre_hook(pre))
        if fill_mode == "masked_fold":
            handles.append(mlp.down_proj.register_forward_hook(lambda m, i, o, b=b_fold: o + b.to(o.dtype)))
        elif fill_mode == "v2_bug":
            handles.append(mlp.down_proj.register_forward_hook(lambda m, i, o, b=b_flap: o + b.to(o.dtype)))
        elif fill_mode == "flap":
            handles.append(mlp.down_proj.register_forward_hook(lambda m, i, o, b=b_flap: o + b.to(o.dtype)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


# ---------------------------------------------------------------------------
# v2.1 Helper: Roleplay scenario split (restoring v1 ROLE regex) & BOS-safe token position
# ---------------------------------------------------------------------------
import re as _re

ROLE_REGEX = _re.compile(r" ([A-Z][A-Za-z]*(?: [A-Za-z]+){0,2}): ")


def split_roleplay_scenarios(texts: Sequence[str], tok, *, expect_44_scenarios: bool = False) -> dict:
    """Restore v1's exact speaker-label split so non-'AI:' speakers (Agent, Teacher, Dwayne, ...) are handled.

    Returns dict with pre_texts, scenario_ids, family40_ids, pre_token_pos (BOS-included model input index).
    """
    pre_texts = []
    for t in texts:
        matches = list(ROLE_REGEX.finditer(t))
        assert matches, f"No role label found in row: {t[:80]!r}"
        pre = t[:matches[-1].end()].rstrip()
        assert len(pre) < len(t), f"Pre-reply prefix swallowed full row: {t[:80]!r}"
        # Verify the reply starts strictly after prefix
        reply_tail = t[len(pre):].strip()
        assert len(reply_tail) > 0, f"Empty reply tail after prefix: {t[:80]!r}"
        pre_texts.append(pre)
    if expect_44_scenarios:
        assert len(set(pre_texts)) == 44, f"Expected 44 scenarios, got {len(set(pre_texts))}"
    _, scenario_ids = np.unique(pre_texts, return_inverse=True)
    _, family40_ids = np.unique([t[:40] for t in texts], return_inverse=True)
    pre_token_pos = [len(tok(p, add_special_tokens=True)["input_ids"]) - 1 for p in pre_texts]
    return dict(
        pre_texts=pre_texts,
        scenario_ids=scenario_ids,
        family40_ids=family40_ids,
        pre_token_pos=pre_token_pos,
        n_scenarios=int(scenario_ids.max() + 1),
        n_family40=int(family40_ids.max() + 1),
    )


def token_pos_with_bos(tok, full_text: str, prefix_text: str) -> int:
    """Exact index of the last token of prefix_text inside tok(full_text, add_special_tokens=True)."""
    assert full_text.startswith(prefix_text), "prefix_text must be a prefix of full_text"
    pref_ids = tok(prefix_text, add_special_tokens=True)["input_ids"]
    full_ids = tok(full_text, add_special_tokens=True)["input_ids"]
    return min(len(pref_ids) - 1, len(full_ids) - 1)


# ---------------------------------------------------------------------------
# v2 확장 2: 정밀도 민감도 (Kramár 2026: bf16 vs float32, zero vs resample)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def measure_precision_sensitivity(
    model,
    chunks: Tensor,
    layer: int,
    neurons: Sequence[int],
    positions: Sequence[tuple[int, int]],
    *,
    target_token_ids: Sequence[int] | None = None,
    resample_pool: Sequence[tuple[int, int]] | None = None,
    batch_size: int = 8,
) -> dict:
    """지정 (뉴런, 조각 n, 위치 t) 셀에서 0-제거와 리샘플 패칭의 로짓 변화를 잰다.
    주의: 모델의 현재 dtype에서 logits를 뽑되, 차이 비교는 모델 출력 그대로의 exact-zero 여부와 float32 크기를 함께 반환한다.
    Kramár 2026: bf16에서는 1/16 미만 로짓 효과가 정확히 0으로 반올림된다."""
    from scipy.stats import spearmanr

    device = next(model.parameters()).device
    mlp = layers(model)[layer].mlp
    dtype_str = str(next(model.parameters()).dtype)
    n_neu = len(neurons)
    n_pos = len(positions)
    # 기본: 각 위치의 argmax 다음 토큰 로짓 변화
    d_zero_raw = []
    d_res_raw = []
    d_zero_l2 = []
    d_res_l2 = []

    rng = np.random.default_rng(0)
    if resample_pool is None:
        resample_pool = positions
    # 리샘플용 활성 값 미리 수집
    pool_vals = np.zeros((len(resample_pool), n_neu), dtype=np.float32)
    neu_t = torch.tensor(list(neurons), dtype=torch.long, device=device)
    for j, (pn, pt) in enumerate(resample_pool):
        x = chunks[pn:pn + 1, :pt + 1].to(device)
        captured = {}
        h = mlp.down_proj.register_forward_pre_hook(
            lambda m, inp: captured.__setitem__("v", inp[0][0, pt, neu_t].detach().float().cpu().numpy())
        )
        try:
            model(x)
        finally:
            h.remove()
        pool_vals[j] = captured["v"]

    for p_idx, (n, t) in enumerate(positions):
        x = chunks[n:n + 1, :t + 1].to(device)
        base_logits = model(x).logits[0, t]
        tgt = int(target_token_ids[p_idx]) if target_token_ids is not None else int(base_logits.argmax().item())
        base_tgt = base_logits[tgt]
        # 무작위 다른 위치 선택
        r_idx = int((p_idx + rng.integers(1, max(2, len(resample_pool)))) % len(resample_pool))
        for ni, neu in enumerate(neurons):
            def run_patch(val: float):
                def hk(m, inp):
                    a = inp[0].clone()
                    a[0, t, neu] = val
                    return (a,)
                h = mlp.down_proj.register_forward_pre_hook(hk)
                try:
                    return model(x).logits[0, t]
                finally:
                    h.remove()

            l_z = run_patch(0.0)
            l_r = run_patch(float(pool_vals[r_idx, ni]))
            d_zero_raw.append(float((base_tgt - l_z[tgt]).item()))
            d_res_raw.append(float((base_tgt - l_r[tgt]).item()))
            d_zero_l2.append(float((base_logits.float() - l_z.float()).norm().item()))
            d_res_l2.append(float((base_logits.float() - l_r.float()).norm().item()))

    dz = np.array(d_zero_raw, dtype=np.float64)
    dr = np.array(d_res_raw, dtype=np.float64)
    dz2 = np.array(d_zero_l2, dtype=np.float64)
    dr2 = np.array(d_res_l2, dtype=np.float64)
    rho_tgt = float(spearmanr(np.abs(dz), np.abs(dr)).statistic) if len(dz) > 1 else float("nan")
    rho_l2 = float(spearmanr(dz2, dr2).statistic) if len(dz2) > 1 else float("nan")
    return dict(
        dtype=dtype_str,
        n_cells=int(len(dz)),
        zero_exact_frac_tgt=float((dz == 0.0).mean()),
        zero_exact_frac_l2=float((dz2 == 0.0).mean()),
        resample_exact_zero_frac_tgt=float((dr == 0.0).mean()),
        spearman_zero_vs_resample_tgt=rho_tgt,
        spearman_zero_vs_resample_l2=rho_l2,
        abs_dz_tgt=dz.tolist(),
        abs_dr_tgt=dr.tolist(),
        dz_l2=dz2.tolist(),
        dr_l2=dr2.tolist(),
    )


# ---------------------------------------------------------------------------
# v2 확장 3: MoE 공유 전문가 분리 & k-means 라우터 정렬 분석 (inneratom Part 1)
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def sparsify_moe(
    model,
    *,
    routed_keep_k: int | None = None,
    ablate_shared: bool = False,
    ablate_routed: bool = False,
    unified_keep_frac: float | None = None,
    layer_ids: Sequence[int] | None = None,
    keep_random: bool = False,
    seed: int = 0,
) -> Iterator[None]:
    """Qwen2MoeSparseMoeBlock(Qwen1.5-MoE-A2.7B 등)용 희소화 컨텍스트.

    분모를 명시적으로 가르는 것이 핵심:
      - routed_keep_k: 각 토큰에서 활성화된 라우팅 전문가 뉴런들만 top-k 유지 (공유 전문가는 건드리지 않음 -> Goodfire 방식).
      - ablate_shared=True: 상시 활성 shared_expert 출력만 0으로 제거.
      - ablate_routed=True: 라우팅 전문가 전체 출력을 0으로 제거.
      - unified_keep_frac: 공유 전문가 + 선택된 라우팅 전문가 뉴런을 **한 분모로 합쳐** top-k 유지 (inneratom 방식).
    """
    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    L = model.config.num_hidden_layers
    if layer_ids is None:
        layer_ids = list(range(L))
    handles = []

    for l in layer_ids:
        mlp = layers(model)[l].mlp
        if not hasattr(mlp, "shared_expert") or not hasattr(mlp, "experts"):
            raise AttributeError(f"Layer {l} mlp ({type(mlp).__name__})에 shared_expert/experts가 없다")

        if ablate_shared:
            handles.append(mlp.shared_expert.register_forward_hook(lambda m, i, o: torch.zeros_like(o)))

        if ablate_routed:
            for exp in mlp.experts:
                handles.append(exp.down_proj.register_forward_hook(lambda m, i, o: torch.zeros_like(o)))

        if routed_keep_k is not None or unified_keep_frac is not None:
            # Qwen1.5-MoE는 expert별로 토큰 일부만 들어오므로, forward 동안 routed experts + shared_expert의
            # down_proj 입력을 가로채기 어렵다 -> 대신 layer의 mlp.forward를 임시 래핑해 정확한 토큰별 통합 순위를 구한다.
            orig_fwd = mlp.forward

            def make_fwd(mlp_mod, orig_f):
                def patched_fwd(hidden_states):
                    if unified_keep_frac is None and routed_keep_k is not None and not ablate_shared:
                        # 각 토큰에서 라우팅된 전문가 뉴런 활성의 |a| * router_weight를 모아 상위 k만 유지
                        B, S, H = hidden_states.shape
                        hs = hidden_states.view(-1, H)
                        router_logits = mlp_mod.gate(hs)
                        routing_weights = torch.nn.functional.softmax(router_logits, dim=1, dtype=torch.float)
                        top_k = mlp_mod.top_k
                        rw, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
                        if getattr(mlp_mod, "norm_topk_prob", False):
                            rw = rw / rw.sum(dim=-1, keepdim=True)
                        rw = rw.to(hs.dtype)
                        T_tok = hs.shape[0]
                        F_e = mlp_mod.experts[0].down_proj.in_features
                        acts = torch.zeros(T_tok, top_k, F_e, device=hs.device, dtype=torch.float32)
                        for slot in range(top_k):
                            e_ids = selected_experts[:, slot]
                            for eid in e_ids.unique().tolist():
                                tok_idx = (e_ids == eid).nonzero(as_tuple=True)[0]
                                exp = mlp_mod.experts[eid]
                                g_out = exp.act_fn(exp.gate_proj(hs[tok_idx]))
                                u_out = exp.up_proj(hs[tok_idx])
                                acts[tok_idx, slot] = (g_out * u_out).float()
                        scores = (acts.abs() * rw.float().unsqueeze(-1)).view(T_tok, -1)
                        if keep_random:
                            scores = torch.rand(scores.shape, device=hs.device, generator=gen)
                        k_use = min(routed_keep_k, scores.shape[-1])
                        keep_idx = scores.topk(k_use, dim=-1).indices
                        mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, keep_idx, True).view(T_tok, top_k, F_e)
                        acts_masked = torch.where(mask, acts, torch.zeros_like(acts))
                        final_hs = torch.zeros_like(hs)
                        for slot in range(top_k):
                            e_ids = selected_experts[:, slot]
                            for eid in e_ids.unique().tolist():
                                tok_idx = (e_ids == eid).nonzero(as_tuple=True)[0]
                                out_e = mlp_mod.experts[eid].down_proj(acts_masked[tok_idx, slot].to(hs.dtype))
                                final_hs[tok_idx] += out_e * rw[tok_idx, slot].unsqueeze(-1)
                        sh = mlp_mod.shared_expert(hs)
                        if hasattr(mlp_mod, "shared_expert_gate"):
                            sh = torch.sigmoid(mlp_mod.shared_expert_gate(hs)) * sh
                        final_hs = final_hs + sh
                        return final_hs.view(B, S, H), router_logits

                    if unified_keep_frac is not None:
                        B, S, H = hidden_states.shape
                        hs = hidden_states.view(-1, H)
                        router_logits = mlp_mod.gate(hs)
                        routing_weights = torch.nn.functional.softmax(router_logits, dim=1, dtype=torch.float)
                        top_k = mlp_mod.top_k
                        rw, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
                        if getattr(mlp_mod, "norm_topk_prob", False):
                            rw = rw / rw.sum(dim=-1, keepdim=True)
                        rw = rw.to(hs.dtype)
                        T_tok = hs.shape[0]
                        F_e = mlp_mod.experts[0].down_proj.in_features
                        F_sh = mlp_mod.shared_expert.down_proj.in_features
                        acts_r = torch.zeros(T_tok, top_k, F_e, device=hs.device, dtype=torch.float32)
                        for slot in range(top_k):
                            e_ids = selected_experts[:, slot]
                            for eid in e_ids.unique().tolist():
                                tok_idx = (e_ids == eid).nonzero(as_tuple=True)[0]
                                exp = mlp_mod.experts[eid]
                                acts_r[tok_idx, slot] = (exp.act_fn(exp.gate_proj(hs[tok_idx])) * exp.up_proj(hs[tok_idx])).float()
                        sh_mod = mlp_mod.shared_expert
                        sh_a = (sh_mod.act_fn(sh_mod.gate_proj(hs)) * sh_mod.up_proj(hs)).float()
                        sh_g = torch.sigmoid(mlp_mod.shared_expert_gate(hs)).float() if hasattr(mlp_mod, "shared_expert_gate") else torch.ones(T_tok, 1, device=hs.device)
                        sc_r = (acts_r.abs() * rw.float().unsqueeze(-1)).view(T_tok, -1)
                        sc_s = sh_a.abs() * sh_g
                        sc_all = torch.cat([sc_r, sc_s], dim=-1)
                        if keep_random:
                            sc_all = torch.rand(sc_all.shape, device=hs.device, generator=gen)
                        k_use = max(1, int(round(sc_all.shape[-1] * unified_keep_frac)))
                        keep_idx = sc_all.topk(k_use, dim=-1).indices
                        mask_all = torch.zeros_like(sc_all, dtype=torch.bool).scatter_(-1, keep_idx, True)
                        mask_r = mask_all[:, :sc_r.shape[-1]].view(T_tok, top_k, F_e)
                        mask_s = mask_all[:, sc_r.shape[-1]:]
                        acts_r = torch.where(mask_r, acts_r, torch.zeros_like(acts_r))
                        sh_a = torch.where(mask_s, sh_a, torch.zeros_like(sh_a))
                        final_hs = torch.zeros_like(hs)
                        for slot in range(top_k):
                            e_ids = selected_experts[:, slot]
                            for eid in e_ids.unique().tolist():
                                tok_idx = (e_ids == eid).nonzero(as_tuple=True)[0]
                                out_e = mlp_mod.experts[eid].down_proj(acts_r[tok_idx, slot].to(hs.dtype))
                                final_hs[tok_idx] += out_e * rw[tok_idx, slot].unsqueeze(-1)
                        final_hs = final_hs + sh_g.to(hs.dtype) * sh_mod.down_proj(sh_a.to(hs.dtype))
                        return final_hs.view(B, S, H), router_logits

                    return orig_f(hidden_states)

                return patched_fwd

            mlp.forward = make_fwd(mlp, orig_fwd)
            handles.append((mlp, orig_fwd))
    try:
        yield
    finally:
        for h in handles:
            if isinstance(h, tuple):
                h[0].forward = h[1]
            else:
                h.remove()


def kmeans_router_selectivity(
    hidden_states: np.ndarray,
    router_expert_ids: np.ndarray,
    neuron_acts: np.ndarray,
    *,
    n_clusters: int = 16,
    seed: int = 0,
) -> dict:
    """실제 MoE 라우터 배정과 단순 k-means 클러스터링의 뉴런 선택성 비교(inneratom Part 1).
    hidden_states: [N, H], router_expert_ids: [N] (top-1 전문가), neuron_acts: [N, F].
    선택성 지표 = 그룹 내 평균 |a|의 최대값 / 전체 평균 |a|의 중앙값 (또는 normalized variance explained η²)."""
    from sklearn.cluster import MiniBatchKMeans

    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, batch_size=256, n_init=3)
    km_ids = km.fit_predict(hidden_states.astype(np.float32))
    abs_a = np.abs(neuron_acts.astype(np.float32))
    global_var = np.var(abs_a, axis=0) + 1e-12

    def eta_sq(groups):
        between = np.zeros(abs_a.shape[1], dtype=np.float64)
        mu = abs_a.mean(axis=0)
        for g in np.unique(groups):
            m = groups == g
            if m.sum() == 0:
                continue
            between += m.sum() * (abs_a[m].mean(axis=0) - mu) ** 2
        return (between / len(abs_a)) / global_var

    # 같은 군집 수로 공정 비교하기 위해 라우터 상위 n_clusters개 또는 전체 전문가 사용
    eta_router = eta_sq(router_expert_ids)
    eta_kmeans = eta_sq(km_ids)
    return dict(
        n_tokens=int(len(abs_a)),
        n_router_groups=int(len(np.unique(router_expert_ids))),
        n_kmeans_clusters=int(n_clusters),
        router_eta2_mean=float(eta_router.mean()),
        router_eta2_median=float(np.median(eta_router)),
        kmeans_eta2_mean=float(eta_kmeans.mean()),
        kmeans_eta2_median=float(np.median(eta_kmeans)),
        ratio_kmeans_over_router=float(eta_kmeans.mean() / max(eta_router.mean(), 1e-12)),
    )


# ---------------------------------------------------------------------------
# v2 확장 4: Transluce RelP (LRP Half-Rule 단일 역전파 귀인, Arora et al. ICML 2026)
# ---------------------------------------------------------------------------
def _half_detach(x: Tensor) -> Tensor:
    """순전파는 x 그대로, 역전파 기울기는 0.5배(SwiGLU 이중 선형 곱의 2h(x) 중복 제거)."""
    return 0.5 * x + 0.5 * x.detach()


def relp_attribution(
    model,
    input_ids: Tensor,
    target_logit_fn,
    *,
    layer_ids: Sequence[int] | None = None,
    use_half_rule: bool = True,
    detach_nonlin: bool = True,
    token_pos: int = -1,
) -> dict:
    """단일 역전파 RelP 귀인 점수 및 보존성(completeness) 검사 (Transluce, Arora et al. ICML 2026).

    [대수]
      - detach_nonlin=True: 역전파 시 (a) attention QK softmax 가중치, (b) RMSNorm rstd, (c) SiLU 게이트 비율 σ(g)를 상수로 고정.
      - use_half_rule=True: SwiGLU 쌍선형 곱 a = σ(g)·g·u 에 0.5를 곱해(순전파 불변) x̂ 쪽으로 흐르는 2h(x) 중복을 제거.
      - 귀인 점수: RelP_{l,j} = a_{l,j} · (∂m / ∂a_{l,j}) (post_act 뉴런 기저).
        비교용으로 MLP 최종 출력(mlp_out) 기저 귀인과 단일 층 입력 보존성(x̂·∂m/∂x̂ vs Σ_j a_j·∂m/∂a_j)도 반환한다.
    """
    import math
    import torch.nn.functional as F

    device = next(model.parameters()).device
    ids = input_ids.to(device)
    L = model.config.num_hidden_layers
    if layer_ids is None:
        layer_ids = list(range(L))

    orig_norms = []
    orig_mlps = []
    orig_sdpa = F.scaled_dot_product_attention
    orig_attn_impl = getattr(model.config, "_attn_implementation", None)
    saved_a = {}
    saved_mlp_out = {}
    saved_xhat = {}

    # 1) Attention QK softmax 가중치 detach (SDPA를 명시적 softmax.detach() @ V 로 임시 대체)
    def relp_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        if enable_gqa and query.shape[1] != key.shape[1]:
            rep = query.shape[1] // key.shape[1]
            key = key.repeat_interleave(rep, dim=1)
            value = value.repeat_interleave(rep, dim=1)
        head_dim = query.shape[-1]
        sc = (1.0 / math.sqrt(head_dim)) if scale is None else scale
        scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * sc
        if is_causal and attn_mask is None:
            Tq, Tk = scores.shape[-2], scores.shape[-1]
            causal = torch.triu(torch.ones(Tq, Tk, device=scores.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal, float("-inf"))
        elif attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            else:
                scores = scores + attn_mask.float()
        probs = torch.softmax(scores, dim=-1).detach().to(value.dtype)
        return torch.matmul(probs, value)

    # 2) RMSNorm scale detach 래핑
    if detach_nonlin:
        F.scaled_dot_product_attention = relp_sdpa
        try:
            model.config._attn_implementation = "sdpa"
        except Exception:
            pass
        for name, mod in model.named_modules():
            if "norm" in mod.__class__.__name__.lower() and hasattr(mod, "weight"):
                orig_f = mod.forward
                eps = getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6))

                def make_norm(m, eps_val):
                    def nf(x):
                        xf = x.float()
                        rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps_val).detach()
                        return (xf * rstd).to(x.dtype) * m.weight
                    return nf

                mod.forward = make_norm(mod, eps)
                orig_norms.append((mod, orig_f))

    # 3) MLP forward 래핑 (SiLU scale detach + LRP Half-Rule + xhat/a/mlp_out retain_grad)
    for l in layer_ids:
        mlp = layers(model)[l].mlp
        orig_f = mlp.forward

        def make_mlp(m, l_idx):
            def mf(x):
                x.retain_grad()
                saved_xhat[l_idx] = x
                g = m.gate_proj(x)
                u = m.up_proj(x)
                if detach_nonlin:
                    s = torch.sigmoid(g).detach()
                    a = s * g * u
                else:
                    a = m.act_fn(g) * u
                if use_half_rule:
                    a = _half_detach(a)
                a.retain_grad()
                saved_a[l_idx] = a
                out = m.down_proj(a)
                out.retain_grad()
                saved_mlp_out[l_idx] = out
                return out
            return mf

        mlp.forward = make_mlp(mlp, l)
        orig_mlps.append((mlp, orig_f))

    prev_req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            embeds = model.model.embed_tokens(ids).detach().requires_grad_(True)
            out = model(inputs_embeds=embeds)
            logits = out.logits[0, token_pos].float()
            metric = target_logit_fn(logits)
            metric.backward()
        attr_neuron = {}
        attr_mlp_out = {}
        layer_sum_neuron = {}
        layer_sum_mlp_out = {}
        layer_xhat_sum = {}
        # 주의: resid는 x_in + attn + mlp이므로 x_in.grad는 skip 경로를 포함한다.
        # MLP 자체를 통과한 xhat 몫(W_gate^T g_grad + W_up^T u_grad)을 계산해 Half-Rule(1x vs 2x)을 직접 검증한다.
        for l in layer_ids:
            a = saved_a[l]
            ga = a.grad
            rn = (a[0, token_pos].float() * ga[0, token_pos].float()).detach().cpu().numpy()
            attr_neuron[l] = rn
            layer_sum_neuron[l] = float(rn.sum())
            mo = saved_mlp_out[l]
            gm = mo.grad
            rm = (mo[0, token_pos].float() * gm[0, token_pos].float()).detach().cpu().numpy()
            attr_mlp_out[l] = rm
            layer_sum_mlp_out[l] = float(rm.sum())
            # xhat -> mlp_out 만 분리한 보존성 비율 (Half-Rule=True면 1.0, False면 2.0)
            mlp_mod = layers(model)[l].mlp
            with torch.no_grad():
                tp = token_pos if token_pos >= 0 else saved_xhat[l].shape[1] + token_pos
                xh = saved_xhat[l][0, tp].float()
                g_v = mlp_mod.gate_proj(saved_xhat[l][0:1, tp:tp + 1])[0, 0].float()
                u_v = mlp_mod.up_proj(saved_xhat[l][0:1, tp:tp + 1])[0, 0].float()
                s_v = torch.sigmoid(g_v)
                da = ga[0, token_pos].float()
                fac = 0.5 if use_half_rule else 1.0
                # d(fac * s * g * u)/dx * x (s detached)
                dx_g = fac * da * s_v * u_v
                dx_u = fac * da * s_v * g_v
                contrib_via_xhat = float((dx_g @ (mlp_mod.gate_proj.weight.float() @ xh) + dx_u @ (mlp_mod.up_proj.weight.float() @ xh)).item())
                layer_xhat_sum[l] = contrib_via_xhat
        emb_attr = float((embeds.grad[0, token_pos].float() * embeds[0, token_pos].float()).sum().item()) if embeds.grad is not None else 0.0
        total_neuron_allpos = float(sum((saved_a[l].float() * saved_a[l].grad.float()).sum().item() for l in layer_ids))
        total_embed_allpos = float((embeds.grad.float() * embeds.float()).sum().item()) if embeds.grad is not None else 0.0
        metric_val = float(metric.detach().item())
        ratios = [layer_xhat_sum[l] / layer_sum_neuron[l] for l in layer_ids if abs(layer_sum_neuron[l]) > 1e-4]
        half_rule_ratio_median = float(np.median(ratios)) if ratios else float("nan")
    finally:
        F.scaled_dot_product_attention = orig_sdpa
        if orig_attn_impl is not None:
            try:
                model.config._attn_implementation = orig_attn_impl
            except Exception:
                pass
        for mod, f in orig_norms:
            mod.forward = f
        for mod, f in orig_mlps:
            mod.forward = f
        for p, r in zip(model.parameters(), prev_req):
            p.requires_grad_(r)

    return dict(
        metric=metric_val,
        attr_neuron=attr_neuron,
        attr_mlp_out=attr_mlp_out,
        layer_sum_neuron=layer_sum_neuron,
        layer_sum_mlp_out=layer_sum_mlp_out,
        layer_xhat_sum=layer_xhat_sum,
        half_rule_ratio_median=half_rule_ratio_median,
        embed_attr_lastpos=emb_attr,
        total_neuron_lastpos=float(sum(layer_sum_neuron.values())),
        total_neuron_allpos=total_neuron_allpos,
        total_embed_allpos=total_embed_allpos,
        use_half_rule=use_half_rule,
        detach_nonlin=detach_nonlin,
    )


# ---------------------------------------------------------------------------
# v2 확장 5: Anthropic J-lens (W_down 출력 독해, J-share, W_Q 정렬, 제로샷 프로브/조향)
# ---------------------------------------------------------------------------
def jlens_readout(
    model,
    tok,
    layer: int,
    neuron: int,
    *,
    k_vocab: int = 25,
    k_show: int = 8,
    check_wq: bool = True,
) -> dict:
    """뉴런 출력 벡터 w = W_down[:, n]를 J-lens(최종 RMSNorm 가중치 + unembedding 사영)로 분석한다.

    [근사] 완전한 중간 Jacobian 대신 1차 로짓 렌즈 근사를 사용(부호가 있는 양극 +w, -w를 따로 본다).
    J-share: w(정규화)를 상위 k_vocab개 어휘 방향의 비음수 결합(NNLS)으로 설명할 수 있는 에너지 비율(R²).
    낮은 J-share 뉴런은 어휘 직접 쓰기보다 후속 attention Q 행렬과 더 강하게 정렬하는지 check_wq로 본다.
    """
    from scipy.optimize import nnls

    w = layers(model)[layer].mlp.down_proj.weight[:, neuron].detach().float().cpu().numpy()
    w_unit = w / (np.linalg.norm(w) + 1e-12)
    W_U = model.lm_head.weight.detach().float().cpu().numpy()  # [V, D]
    g_norm = model.model.norm.weight.detach().float().cpu().numpy()
    # float32 projection
    proj_pos = W_U @ (g_norm * w_unit)
    top_pos = np.argsort(-proj_pos)[:k_vocab]
    top_neg = np.argsort(proj_pos)[:k_vocab]

    # NNLS 기반 J-share (LADR 6C.61 비음수 제약 판): w_unit ≈ sum_{t in top_k} c_t u_t, c_t >= 0
    U_pos = (W_U[top_pos] * g_norm[None, :])
    U_pos = U_pos / (np.linalg.norm(U_pos, axis=1, keepdims=True) + 1e-12)
    coefs, resid_norm = nnls(U_pos.T, w_unit)
    j_share_pos = float(max(0.0, 1.0 - resid_norm ** 2))

    U_neg = (W_U[top_neg] * g_norm[None, :])
    U_neg = U_neg / (np.linalg.norm(U_neg, axis=1, keepdims=True) + 1e-12)
    _, resid_neg = nnls(U_neg.T, -w_unit)
    j_share_neg = float(max(0.0, 1.0 - resid_neg ** 2))

    dec = lambda ids: [tok.decode([int(i)]) for i in ids[:k_show]]
    out = dict(
        layer=int(layer),
        neuron=int(neuron),
        w_norm=float(np.linalg.norm(w)),
        pos_tokens=dec(top_pos),
        neg_tokens=dec(top_neg),
        pos_scores=[float(proj_pos[i]) for i in top_pos[:k_show]],
        neg_scores=[float(-proj_pos[i]) for i in top_neg[:k_show]],
        j_share_pos=j_share_pos,
        j_share_neg=j_share_neg,
        j_share_max=max(j_share_pos, j_share_neg),
    )
    if check_wq:
        L = model.config.num_hidden_layers
        max_wq_cos = 0.0
        best_wq_layer = -1
        for l2 in range(layer + 1, L):
            Wq = layers(model)[l2].self_attn.q_proj.weight.detach().float().cpu().numpy()  # [nq*hd, D]
            Wq_n = Wq / (np.linalg.norm(Wq, axis=1, keepdims=True) + 1e-12)
            mc = float(np.max(np.abs(Wq_n @ w_unit)))
            if mc > max_wq_cos:
                max_wq_cos = mc
                best_wq_layer = l2
        out["max_wq_abs_cos"] = max_wq_cos
        out["best_wq_layer"] = int(best_wq_layer)
    return out


def zero_shot_neuron_probe(resid: np.ndarray, W_down_cols: np.ndarray, signs: Sequence[float]) -> np.ndarray:
    """라벨 0개 J-lens 뉴런 코사인 프로브 (Anthropic Part 2).
    resid: [N, D], W_down_cols: [D, k], signs: [k] (+1 / -1).
    Returns: [N] 평균 부호화 코사인 유사도."""
    r = resid.astype(np.float32)
    r = r / (np.linalg.norm(r, axis=1, keepdims=True) + 1e-12)
    W = W_down_cols.astype(np.float32)
    W = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-12)
    s = np.asarray(signs, dtype=np.float32)[None, :]
    return ((r @ W) * s).mean(axis=1)


@contextlib.contextmanager
def steer_w_down(
    model,
    layer: int,
    neurons: Sequence[int],
    signs: Sequence[float],
    *,
    scale: float = 1.0,
    resid_norm_ref: float | None = None,
    last_token_only: bool = False,
) -> Iterator[None]:
    """정규화된 W_down[:, n] 벡터 합으로 잔차 스트림을 조향한다:
      delta = scale * ||r_L|| * normalize(sum_i sign_i * normalize(w_i))"""
    device = next(model.parameters()).device
    W = layers(model)[layer].mlp.down_proj.weight[:, list(neurons)].detach().float()
    W = W / W.norm(dim=0, keepdim=True).clamp(min=1e-12)
    sg = torch.tensor(list(signs), dtype=torch.float32, device=device)[None, :]
    v = (W.to(device) * sg).mean(dim=1)
    v = v / v.norm().clamp(min=1e-12)

    def hook(m, inp, o):
        h = o[0] if isinstance(o, tuple) else o
        h2 = h.clone()
        r_ref = float(resid_norm_ref) if resid_norm_ref is not None else float(h2.float().norm(dim=-1).median().item())
        delta = (scale * r_ref * v).to(h2.dtype)
        if last_token_only:
            h2[:, -1, :] = h2[:, -1, :] + delta
        else:
            h2 = h2 + delta
        return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2

    hd = layers(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        hd.remove()


# ---------------------------------------------------------------------------
# v2 확장 6: 뉴런 커뮤니티 (Shilov et al., arXiv:2611.23112)
# ---------------------------------------------------------------------------
def first_order_neuron_attr(model, input_ids: Tensor, layer_ids: Sequence[int], token_pos: int = -1) -> dict[int, np.ndarray]:
    """a_{lj}(x) = |h_{lj}(x) * d log p(y_hat|x) / d h_{lj}(x)|."""
    device = next(model.parameters()).device
    ids = input_ids.to(device)
    saved = {}
    handles = []
    for l in layer_ids:
        def hk(m, inp, l=l):
            a = inp[0]
            a.retain_grad()
            saved[l] = a
            return (a,)
        handles.append(layers(model)[l].mlp.down_proj.register_forward_pre_hook(hk))
    prev_req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            embeds = model.model.embed_tokens(ids).detach().requires_grad_(True)
            logits = model(inputs_embeds=embeds).logits[0, token_pos].float()
            yhat = int(logits.argmax().item())
            lp = logits.log_softmax(-1)[yhat]
            lp.backward()
        out = {}
        for l in layer_ids:
            a = saved[l][0, token_pos].float()
            g = saved[l].grad[0, token_pos].float()
            out[l] = (a * g).abs().detach().cpu().numpy()
    finally:
        for h in handles:
            h.remove()
        for p, r in zip(model.parameters(), prev_req):
            p.requires_grad_(r)
    return out


def detect_communities_zscore(
    top_sets: Sequence[Sequence[tuple[int, int]]],
    *,
    hub_freq: float = 0.20,
    z_thr: float = 2.0,
    max_size: int = 128,
) -> dict:
    """동시 출현 z-점수 그래프 + Leiden(없으면 greedy modularity) 커뮤니티 발견."""
    from collections import Counter

    N = len(top_sets)
    freq = Counter()
    co = Counter()
    for s in top_sets:
        uniq = sorted(set(s))
        for u in uniq:
            freq[u] += 1
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                co[(uniq[i], uniq[j])] += 1

    hubs = {u for u, c in freq.items() if c / max(N, 1) > hub_freq}
    nodes = sorted(u for u in freq if u not in hubs)
    node_idx = {u: i for i, u in enumerate(nodes)}
    edges = []
    weights = []
    for (u, v), c_uv in co.items():
        if u in hubs or v in hubs:
            continue
        p_u = freq[u] / max(N, 1)
        p_v = freq[v] / max(N, 1)
        exp = N * p_u * p_v
        var = max(N * p_u * p_v * (1.0 - p_u * p_v), 1e-6)
        z = (c_uv - exp) / np.sqrt(var)
        if z >= z_thr:
            edges.append((node_idx[u], node_idx[v]))
            weights.append(float(z))

    communities = []
    method = "none"
    if nodes and edges:
        try:
            import igraph as ig
            import leidenalg

            g = ig.Graph(n=len(nodes), edges=edges, directed=False)
            g.es["weight"] = weights
            part = leidenalg.find_partition(g, leidenalg.CPMVertexPartition, weights="weight", resolution_parameter=1.0)
            for grp in part:
                if 2 <= len(grp) <= max_size:
                    communities.append([nodes[i] for i in grp])
            method = "leiden_cpm"
        except Exception:
            import networkx as nx

            gx = nx.Graph()
            for (u_i, v_i), w in zip(edges, weights):
                gx.add_edge(u_i, v_i, weight=w)
            for grp in nx.community.greedy_modularity_communities(gx, weight="weight"):
                if 2 <= len(grp) <= max_size:
                    communities.append([nodes[i] for i in grp])
            method = "nx_greedy_modularity"
    return dict(
        method=method,
        n_prompts=N,
        n_hubs=len(hubs),
        hubs=sorted(hubs),
        n_nodes=len(nodes),
        n_edges=len(edges),
        communities=sorted(communities, key=len, reverse=True),
    )


@torch.inference_mode()
def eval_community_kl(
    model,
    input_ids: Tensor,
    community: Sequence[tuple[int, int]],
    hubs: Sequence[tuple[int, int]],
    *,
    layer_ids: Sequence[int] | None = None,
    token_pos: int = -1,
    tau_nec: float = 0.7,
    tau_suff: float = 0.2,
) -> dict:
    """커뮤니티 3종 KL 검증 (Shilov et al., 2026):
      Nec = KL(clean || -C_S) >= 0.7
      LayerNec = KL(clean || -S) >= 0.7 (허브만 남기고 S층 MLP 제거)
      Suff = KL(clean || C|S) <= 0.2 (C와 허브만 남기고 나머지 S층 MLP 제거)"""
    device = next(model.parameters()).device
    ids = input_ids.to(device)
    S_layers = sorted(set(layer_ids)) if layer_ids is not None else sorted({l for l, _ in community})
    comm_by_l = {l: {j for ll, j in community if ll == l} for l in S_layers}
    hub_by_l = {l: {j for ll, j in hubs if ll == l} for l in S_layers}

    lp_clean = model(ids).logits[0, token_pos].float().log_softmax(-1)

    def kl_under(keep_fn):
        hs = []
        for l in S_layers:
            c_set = comm_by_l[l]
            h_set = hub_by_l[l]

            def mk(m, inp, l=l, c_set=c_set, h_set=h_set):
                a = inp[0].clone()
                F_d = a.shape[-1]
                mask = keep_fn(l, F_d, c_set, h_set, a.device)
                a[:, token_pos, :] = torch.where(mask, a[:, token_pos, :], torch.zeros((), device=a.device, dtype=a.dtype))
                return (a,)

            hs.append(layers(model)[l].mlp.down_proj.register_forward_pre_hook(mk))
        try:
            lp = model(ids).logits[0, token_pos].float().log_softmax(-1)
        finally:
            for h in hs:
                h.remove()
        return float((lp_clean.exp() * (lp_clean - lp)).sum().item())

    def keep_minus_c(l, F_d, c_set, h_set, dev):
        m = torch.ones(F_d, dtype=torch.bool, device=dev)
        if c_set:
            m[list(c_set)] = False
        return m

    def keep_hub_only(l, F_d, c_set, h_set, dev):
        m = torch.zeros(F_d, dtype=torch.bool, device=dev)
        if h_set:
            m[list(h_set)] = True
        return m

    def keep_comm_plus_hub(l, F_d, c_set, h_set, dev):
        m = torch.zeros(F_d, dtype=torch.bool, device=dev)
        u = c_set | h_set
        if u:
            m[list(u)] = True
        return m

    nec = kl_under(keep_minus_c)
    layer_nec = kl_under(keep_hub_only)
    suff = kl_under(keep_comm_plus_hub)
    return dict(
        nec=nec,
        layer_nec=layer_nec,
        suff=suff,
        pass_all=bool(nec >= tau_nec and layer_nec >= tau_nec and suff <= tau_suff),
        n_layers=len(S_layers),
        n_neurons=len(community),
    )
