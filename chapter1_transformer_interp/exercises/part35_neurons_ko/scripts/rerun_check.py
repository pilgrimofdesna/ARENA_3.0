"""Do the notebooks still run on this machine, and do they still say the same?

    python scripts/rerun_check.py OUT_DIR 03_*.ipynb 04_*.ipynb       (run it from the folder of the book)

Works on copies: the notebooks of the repository are only read, the executed ones go to OUT_DIR. Prints per notebook the time, the error
if there is one, and the output lines that differ from the saved ones. Last digits may differ between a CPU and a GPU.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import nbformat
import torch
from nbclient import NotebookClient


def said(nb) -> list[tuple[str, str]]:
    """(cell, line) for every line of text output. Figures are left out."""
    lines = []
    for c in nb.cells:
        for o in c.get("outputs", []):
            if o.get("name") != "stderr":
                text = o.get("text") or o.get("data", {}).get("text/plain", "")
                lines += [(c["id"], line.strip()) for line in text.splitlines() if line.strip()]
    return lines


def main(out: Path, paths: list[Path]):
    out.mkdir(parents=True, exist_ok=True)
    print("live cells run on", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "the CPU", flush=True)          # neuron_lab.load_model makes the same choice
    for path in paths:
        saved, nb, started = nbformat.read(path, 4), nbformat.read(path, 4), time.time()
        try:
            NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(path.resolve().parent)}}).execute()
            state = "ran to the end"
        except Exception as e:                      # report it and go on with the next notebook
            state = f"STOPPED\n{str(e)[-1800:]}"
        nbformat.write(nb, out / path.name)
        before, now = said(saved), said(nb)
        changed = [(a, b) for a, b in zip(before, now) if a != b]
        print(f"== {path.name}: {state}; {time.time() - started:.0f} s; {len(before)} -> {len(now)} lines, {len(changed)} differ", flush=True)
        for (cell, a), (_, b) in changed[:25]:
            print(f"  [{cell}] saved: {a[:180]}\n  {' ' * len(cell)}     now: {b[:180]}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
