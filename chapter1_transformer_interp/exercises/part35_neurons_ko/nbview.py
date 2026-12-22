"""결과를 접어 두는 표시 도구. notebook에서 읽을 필요는 없는 배관이다.

    with folded("결과 1 · 무엇을 쟀나"):      # 제목만 보이고, 눌러야 표와 그림이 열린다
        table(["조건", "손실"], [["원래", "3.17"], ...])
        plt.plot(...)

예측을 적기 전에 숫자가 눈에 들어오지 않게 하려고 쓴다. JupyterLab과 VS Code에서 연다. GitHub의 notebook 화면에서는 열리지 않는다(아래 fold_html).
"""
from __future__ import annotations

import base64
import contextlib
import html
import io

_parts: list | None = None          # folded 블록이 열려 있는 동안 (종류, 내용)을 순서대로 모은다


def fold_html(summary: str, body: str) -> str:
    """제목만 보이고 눌러야 열리는 HTML. 결과 셀과 "읽는 법" 셀이 함께 쓴다.

    <details>만으로는 모자란다. GitHub의 notebook 화면은 <details>와 <summary>를 지우고 안의 내용은 남긴다. 그래서 접어 둔 표와 그림과
    풀이가 모두 펼쳐져 보였다(2026-12-23에 그 화면을 직접 열어 확인했다. 그림도 지워지지 않는다). 화면마다 남기는 것이 다르다.

        GitHub                       <style>과 <details>를 지우고 style='…'은 남긴다   -> 내용은 감춰지고 안내 한 줄이 보인다
        JupyterLab, 신뢰하기 전        <style>과 모르는 속성(content-visibility)을 지운다  -> 보통의 <details>로 움직인다
        JupyterLab, 신뢰한 뒤. VS Code  모두 남긴다                                    -> <style>의 규칙이 내용을 열고 안내를 감춘다
    """
    style = "<style>details[open]>.nv-fold{content-visibility:visible!important}details>.nv-off{display:none}</style>"
    note = "이 화면에서는 열리지 않는다. 예측을 적은 뒤 JupyterLab이나 VS Code에서 연다. (거기서도 이 줄이 보이면 이 폴더를 신뢰하도록 바꾼다.)"
    return (f"{style}\n<details><summary style='cursor:pointer'>{summary}</summary>"
            f"<div class='nv-off'><div style='display:none;display:-webkit-box'>{note}</div></div>"
            f"<div class='nv-fold' style='content-visibility:hidden'>{body}</div></details>")


class _Writer(io.TextIOBase):
    def write(self, s: str) -> int:
        if _parts and _parts[-1][0] == "text":
            _parts[-1] = ("text", _parts[-1][1] + s)
        else:
            _parts.append(("text", s))
        return len(s)


def table(head: list[str], rows: list[list], note: str = "") -> None:
    """표 하나. folded 블록 밖에서는 글로 찍는다."""
    head, *rows = [[str(c) for c in r] for r in [head, *rows]]
    if _parts is None:
        print("\n".join(" | ".join(r) for r in [head, *rows]) + (f"\n{note}" if note else ""))
    else:
        _parts.append(("table", (head, rows, note)))


def _as_html(kind: str, x) -> str:
    if kind == "text":
        return f"<pre style='white-space:pre-wrap;margin:6px 0'>{html.escape(x.strip(chr(10)))}</pre>" if x.strip() else ""
    if kind == "image":
        return f"<div><img style='max-width:100%;background:white' src='data:image/png;base64,{x}'></div>"
    head, rows, note = x
    cell = lambda tag, c, i: f"<{tag} style='padding:3px 10px;text-align:{'left' if i == 0 else 'right'}'>{html.escape(c)}</{tag}>"
    line = lambda tag, r: "<tr>" + "".join(cell(tag, c, i) for i, c in enumerate(r)) + "</tr>"
    tail = f"<div style='margin:4px 0 8px'>{html.escape(note)}</div>" if note else ""
    return "<table style='margin:6px 0;border-collapse:collapse'>" + line("th", head) + "".join(line("td", r) for r in rows) + "</table>" + tail


def _as_text(kind: str, x) -> str:
    if kind == "table":
        head, rows, note = x
        return "\n".join(" | ".join(r) for r in [head, *rows]) + (f"\n{note}" if note else "")
    return "[그림]" if kind == "image" else x.strip("\n")


@contextlib.contextmanager
def folded(title: str = "결과"):
    """안에서 찍은 글, 표, 그림을 제목 아래로 접는다. 그림은 마지막에 붙으므로 plt.show()를 부르지 않는다."""
    global _parts
    import matplotlib.pyplot as plt
    from IPython.display import display

    plt.close("all")
    _parts = []
    try:
        with contextlib.redirect_stdout(_Writer()):
            yield
        for n in plt.get_fignums():
            png = io.BytesIO()
            plt.figure(n).savefig(png, format="png", dpi=110, bbox_inches="tight", metadata={"Software": None})
            _parts.append(("image", base64.b64encode(png.getvalue()).decode()))
        parts = _parts
    except BaseException:                                   # 접힌 채로 오류가 묻히지 않게, 모은 글을 그대로 보인다
        shown, _parts = _parts, None
        print("\n".join(_as_text(k, x) for k, x in shown))
        raise
    finally:
        _parts = None
        plt.close("all")
    body = "".join(_as_html(k, x) for k, x in parts)
    page = fold_html(f"<b>{html.escape(title)}</b> (예측을 적은 뒤에 눌러서 열기)", body)
    display({"text/html": page, "text/plain": f"[{title}]\n" + "\n".join(_as_text(k, x) for k, x in parts)}, raw=True)


def check(mine, reference, *cases) -> None:
    """빈칸 채점. mine이 빈칸(None을 돌려줌)이면 그렇게 말하고, 아니면 cases마다 reference와 같은지 본다."""
    import torch

    name = mine.__name__
    for i, case in enumerate(cases, 1):
        got = mine(*case)
        if got is None:
            print(f"{name}: 아직 빈칸이다. 한 줄을 채우고 다시 실행한다. 문법이 막히면 문장으로 적어 둔다.")
            return
        got, want = (torch.as_tensor(x).double() for x in (got, reference(*case)))
        if got.shape != want.shape:
            print(f"{name}: 시험 {i}에서 모양이 기준 구현과 다르다. {tuple(got.shape)} / 기준 {tuple(want.shape)}")
            return
        off = (~torch.isclose(got, want, atol=1e-4)).flatten().nonzero().flatten()
        if len(off):
            shown = ", ".join(f"{k}번 값 {got.flatten()[k].item():.3g} (기준 {want.flatten()[k].item():.3g})" for k in off[:3].tolist())
            print(f"{name}: 시험 {i}에서 값 {want.numel()}개 가운데 {len(off)}개가 기준 구현과 다르다. {shown}")
            return
    print(f"{name}: 시험 {len(cases)}개 모두 기준 구현과 같다.")
