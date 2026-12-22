"""Build helper for books 3-6. A book is a list of cells with fixed names, written as ordinary Korean text.

What was wrong with the old builders: cell ids were random, so every rebuild changed every cell in git; the prose lived in
quoted fragments ("...\\n"), which is hard to review; and result numbers were typed into the prose by hand.

    B = Book("03_조금만_남겨도_되나.ipynb")
    B.md("claim", '''## 1. ...''')
    B.code("topk", '''...''')
    B.read("topk-read", '''...''')      # "읽는 법" cell, folded under a summary line
    B.build()                            # execute and write;  --text-only keeps the outputs of unchanged code cells
"""
from __future__ import annotations

import re
import sys
import textwrap
import unicodedata
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nbview import fold_html  # noqa: E402  the same fold for results and for readings


def broken_bold(text: str) -> list[str]:
    """Bold marks that Markdown will print as literal asterisks. '**평균(mean)**과' is one: a closing ** that follows
    punctuation must not touch a letter. Easy to write in Korean, and invisible until the page is rendered."""
    text = re.sub(r"```.*?```|`[^`\n]*`", lambda m: "x" * len(m[0]), text, flags=re.S)          # code is not Markdown
    punct = lambda ch: unicodedata.category(ch)[0] in "PS"
    bad, opening = [], True
    for m in re.finditer(r"\*\*", text):
        before, after = text[m.start() - 1:m.start()] or " ", text[m.end():m.end() + 1] or " "
        inner, outer = (after, before) if opening else (before, after)
        if inner.isspace() or (punct(inner) and not outer.isspace() and not punct(outer)):
            bad.append(text[max(0, m.start() - 25):m.end() + 12].replace("\n", " "))
        opening = not opening
    return bad


class Book:
    def __init__(self, filename: str):
        self.path, self.cells, self.names = ROOT / filename, [], set()

    def _add(self, make, name: str, text: str):
        assert re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", name) and name not in self.names, f"cell name {name!r} is invalid or used twice"
        self.names.add(name)
        cell = make(textwrap.dedent(text).strip("\n"))
        cell["id"] = name
        self.cells.append(cell)

    def md(self, name: str, text: str):
        assert not broken_bold(text), f"cell {name}: bold will not render: {broken_bold(text)}"
        self._add(nbformat.v4.new_markdown_cell, name, text)

    def code(self, name: str, text: str):
        self._add(nbformat.v4.new_code_cell, name, text)

    def read(self, name: str, text: str, title: str = "읽는 법 (결과를 연 뒤에)"):
        """Interpretation cell. Folded, so it is not in view while the reader is still predicting."""
        self.md(name, fold_html(f"<b>{title}</b>", f"\n\n{textwrap.dedent(text).strip()}\n\n"))

    def notebook(self) -> nbformat.NotebookNode:
        nb = nbformat.v4.new_notebook(cells=self.cells)
        nb.metadata["kernelspec"] = dict(display_name="Python 3", language="python", name="python3")
        nb.metadata["language_info"] = dict(name="python")
        return nb

    def build(self):
        nb, old = self.notebook(), nbformat.read(self.path, 4) if self.path.exists() else None
        if "--text-only" in sys.argv:
            kept = {c["id"]: c for c in old.cells if c.cell_type == "code"}
            for c in nb.cells:
                if c.cell_type == "code":
                    assert c["id"] in kept and kept[c["id"]].source == c.source, f"code cell {c['id']} changed: build without --text-only"
                    c.outputs, c.execution_count = kept[c["id"]].outputs, kept[c["id"]].execution_count
        else:
            from nbclient import NotebookClient

            NotebookClient(nb, timeout=900, kernel_name="python3", record_timing=False, resources={"metadata": {"path": str(ROOT)}}).execute()
            nb.metadata["language_info"] = dict(name="python")
        for c in nb.cells:                      # stderr holds download and rate-limit messages of the building machine, never a result
            if c.cell_type == "code":
                c.outputs = [o for o in c.outputs if o.get("name") != "stderr"]
        nbformat.validate(nb)
        nbformat.write(nb, self.path)
        print(f"wrote {self.path.name}: {len(nb.cells)} cells")


def pct(x: float, digits: int = 0) -> str:
    """0.4403 -> '+44%'. Used to put numbers from the result files into the prose."""
    return f"{x:+.{digits}%}"
