"""Helpers shared by the feedback-branch measurement scripts (run_book*_fb1_*.py).

Everything here is small on purpose: loading a model, removing hooks reliably, a cluster bootstrap, and
writing a result file with rounded numbers.
"""
from __future__ import annotations

import contextlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

BOOK = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("FB_RESULTS", BOOK / "results"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
sys.path.insert(0, str(BOOK))


def load(model_id: str, dtype=torch.bfloat16):
    """Returns (model, tokenizer). Uses the newest snapshot in the local HF cache if there is one, otherwise downloads."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    snaps = sorted((hub / f"models--{model_id.replace('/', '--')}" / "snapshots").glob("*"))
    source = str(snaps[-1]) if snaps else model_id
    tok = AutoTokenizer.from_pretrained(source)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype).to(DEVICE).eval()
    model.requires_grad_(False)
    return model, tok


@contextlib.contextmanager
def hooks(handles: list):
    """Remove the given hook handles on exit, also after an error."""
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def boot_ci(values, clusters=None, n: int = 4000, seed: int = 0) -> dict:
    """Mean with a 95% percentile bootstrap interval. With `clusters`, whole clusters are resampled."""
    v = np.asarray(values, dtype=float)
    c = np.arange(len(v)) if clusters is None else np.unique(np.asarray(clusters), return_inverse=True)[1]
    total, count = np.bincount(c, weights=v), np.bincount(c)
    pick = np.random.default_rng(seed).integers(0, len(count), (n, len(count)))
    means = total[pick].sum(1) / count[pick].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(mean=float(v.mean()), ci=[float(lo), float(hi)], n=len(v), n_clusters=len(count))


def rounded(o, digits: int = 5):
    """Plain Python numbers with `digits` significant digits, so result files stay small and readable."""
    if isinstance(o, dict):
        return {str(k): rounded(v, digits) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rounded(v, digits) for v in o]
    if isinstance(o, np.ndarray):
        return rounded(o.tolist(), digits)
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(f"{float(o):.{digits}g}") if np.isfinite(o) else None
    return o


def save(name: str, payload: dict, started: float, **meta) -> Path:
    """Write results/<name>.json with the machine and the settings that produced it."""
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.machine()
    meta = dict(meta, device=gpu, torch=torch.__version__, seconds=round(time.time() - started))
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(rounded(dict(payload, _meta=meta)), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {path} ({path.stat().st_size / 1024:.0f} KB, {meta['seconds']} s)", flush=True)
    return path
