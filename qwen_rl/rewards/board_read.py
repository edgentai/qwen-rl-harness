"""What a whiteboard script puts on the board, read from the script itself: parts, arrows, cells, bars, routes and written lines."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from qwen_rl.rewards.derivation_check import safe_eval_math

MARKS = ("circle", "box", "underline", "point")
FIGURES = ("blocks", "flow", "graph", "grid", "timeline", "plot")


def norm(v: Any) -> str:
    t = re.sub(r"[$\\{}_]", " ", str(v if v is not None else "").replace("−", "-"))
    return " ".join(t.lower().split())


@dataclass
class Figure:
    kind: str
    id: str
    beat: int
    names: list[str] = field(default_factory=list)                           # normalised names of its parts
    notes: dict[str, str] = field(default_factory=dict)                      # part -> the second line written in it
    links: list[tuple[str, str, str]] = field(default_factory=list)          # from, to, label
    directed: bool = True
    inside: dict[str, set[str]] = field(default_factory=dict)                # part -> every frame round it
    cells: list[list[str]] = field(default_factory=list)
    col_names: list[str] = field(default_factory=list)
    row_names: list[str] = field(default_factory=list)
    lanes: dict[str, list[tuple[float, float, str]]] = field(default_factory=dict)
    bars: dict[str, float] = field(default_factory=dict)
    scale: tuple[float, float] | None = None                                 # the range of the y axis
    marks: list[tuple[str, tuple[str, ...], int]] = field(default_factory=list)  # what was done, to which parts, in which beat
    steps: set[int] = field(default_factory=set)                             # the beats in which something of it was drawn


@dataclass
class Board:
    figures: list[Figure] = field(default_factory=list)
    written: list[str] = field(default_factory=list)
    wiped: bool = False

    def of(self, *kinds: str) -> list[Figure]:
        return [f for f in self.figures if f.kind in kinds]


def _list(v: Any) -> list[Any]:
    return v if isinstance(v, list) else []


def _parts(op: dict[str, Any]) -> tuple[str, ...]:
    ps = _list(op.get("parts")) or ([op["part"]] if op.get("part") not in (None, "") else [])
    return tuple(norm(p) for p in ps)


def _number(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _blocks(spec: dict[str, Any], fig: Figure) -> dict[str, str]:
    """Fills in the parts; returns every way to name a part -> its name."""
    alias: dict[str, str] = {}

    def walk(item: Any, frames: set[str]) -> None:
        if isinstance(item, (str, int, float)):
            item = {"label": item}
        if not isinstance(item, dict):
            return
        name = norm(item.get("label") or item.get("id"))
        inner = [k for k in ("row", "col") if isinstance(item.get(k), list)]
        if name:
            fig.names.append(name)
            fig.notes[name] = " ".join([fig.notes.get(name, ""), *(str(item[k]) for k in ("note",) if item.get(k))]).strip()
            fig.inside.setdefault(name, set()).update(frames)
            alias.setdefault(name, name)
            if item.get("id"):
                alias[norm(item["id"])] = name
        for k in inner:
            for x in item[k]:
                walk(x, frames | {name} if name else frames)

    walk({k: v for k, v in spec.items() if k != "links"}, set())
    return alias


_NODE = re.compile(r"\s*([A-Za-z0-9_]+)\s*(\[\[.*?\]\]|\(\(.*?\)\)|\[.*?\]|\(.*?\)|\{.*?\})?")
_ARROW = re.compile(r"\s*(?:(-\.->|-->|==>|---)(?:\|([^|]*)\|)?|-\.\s*(.*?)\s*\.->|--\s*(.*?)\s*-->)")


def _flow(text: str, fig: Figure) -> dict[str, str]:
    alias: dict[str, str] = {}
    for part in re.split(r"[;\n]", re.sub(r"^\s*(?:graph|flowchart)\s+\w+\s*;?", "", text)):
        at, prev, label = 0, "", ""
        while m := _NODE.match(part, at):
            key = norm(m.group(1))
            if m.group(2):
                alias[key] = norm(re.sub(r"^[\[({]+|[\])}]+$", "", m.group(2)))
            alias.setdefault(key, key)
            if prev:
                fig.links.append((prev, key, label))
            a = _ARROW.match(part, m.end())
            if not a:
                break
            prev, label, at = key, norm(a.group(2) or a.group(3) or a.group(4)), a.end()
    fig.links = [(alias[a], alias[b], w) for a, b, w in fig.links]
    fig.names = list(dict.fromkeys(alias.values()))
    fig.notes = {}
    for n in fig.names:
        alias.setdefault(n, n)
    return alias


def _graph(spec: dict[str, Any], fig: Figure) -> dict[str, str]:
    alias: dict[str, str] = {}
    fig.directed = spec.get("directed") is not False
    for n in _list(spec.get("nodes")):
        n = n if isinstance(n, dict) else {"id": n}
        name = norm(n.get("label") or n.get("id"))
        fig.names.append(name)
        fig.notes[name] = str(n.get("note") or "")
        alias[name] = name
        alias[norm(n.get("id") or name)] = name
    layers = [[norm(x.get("id") or x.get("label") if isinstance(x, dict) else x) for x in _list(la)] for la in _list(spec.get("layers"))]
    for la in layers:
        for x in la:
            fig.names.append(x)
            alias[x] = x
    if layers and not spec.get("edges"):
        fig.links += [(a, b, "") for la, nx in zip(layers, layers[1:]) for a in la for b in nx]
    return alias


def _edges(items: Any, alias: dict[str, str]) -> list[tuple[str, str, str]]:
    out = []
    for e in _list(items):
        a, b, w = (e.get("from"), e.get("to"), e.get("label")) if isinstance(e, dict) else (e[0], e[1], e[2] if len(e) > 2 else "") if isinstance(e, list) and len(e) > 1 else (None, None, "")
        a, b = norm(a), norm(b)
        if a and b:
            out.append((alias.get(a, a), alias.get(b, b), norm(w)))
    return out


def _put(cells: list[list[str]], r: int, c: int, v: Any) -> None:
    if 1 <= r <= 40 and 1 <= c <= 40:
        while len(cells) < r:
            cells.append([])
        while len(cells[r - 1]) < c:
            cells[r - 1].append("")
        cells[r - 1][c - 1] = str(v if v is not None else "")


def read_board(beats: list[dict[str, Any]]) -> Board:
    """Everything the beats draw. A figure that is added to later is read as it stands at the end."""
    board, by_id, alias = Board(), {}, {}
    for i, beat in enumerate(beats):
        board.wiped |= beat.get("board") == "new"
        for op in _list(beat.get("draw")):
            if not isinstance(op, dict):
                continue
            for k in ("write", "formula"):
                if op.get(k):
                    board.written.append(str(op[k]))
            board.wiped |= bool(op.get("erase"))
            kind = next((k for k in FIGURES if op.get(k)), None)
            if kind and isinstance(op[kind], (dict, str)):
                fig = Figure(kind, norm(op.get("id") or f"fig{len(board.figures)}"), i, steps={i})
                spec = op[kind]
                names: dict[str, str] = {}
                if kind == "flow":
                    names = _flow(str(spec), fig)
                elif not isinstance(spec, dict):
                    continue
                elif kind == "blocks":
                    names = _blocks(spec, fig)
                    fig.links = _edges(spec.get("links"), names)
                elif kind == "graph":
                    names = _graph(spec, fig)
                    fig.links += _edges(spec.get("edges"), names)
                elif kind == "grid":
                    rows, size = _list(spec.get("rows")), _list(spec.get("size"))
                    if not rows and len(size) == 2 and all(isinstance(n, int) and 0 < n <= 40 for n in size):
                        rows = [[""] * size[1] for _ in range(size[0])]
                    for r, row in enumerate(rows, 1):
                        for c, v in enumerate(_list(row), 1):
                            _put(fig.cells, r, c, v)
                    fig.col_names, fig.row_names = [norm(x) for x in _list(spec.get("col_names"))], [norm(x) for x in _list(spec.get("row_names"))]
                elif kind == "timeline":
                    for la in _list(spec.get("lanes")):
                        if isinstance(la, dict):
                            for b in _list(la.get("bars")):
                                a, z = (_number(b.get("from")), _number(b.get("to"))) if isinstance(b, dict) else (None, None)
                                if a is not None and z is not None:
                                    fig.lanes.setdefault(norm(la.get("name")), []).append((a, z, norm(b.get("label"))))
                elif isinstance(spec.get("y"), dict):
                    lo, hi = _number(spec["y"].get("min")), _number(spec["y"].get("max"))
                    fig.scale = (lo, hi) if lo is not None and hi is not None else None
                if kind == "plot":
                    _plot_bars(spec, fig)
                by_id[fig.id], alias[fig.id] = fig, names
                board.figures.append(fig)
            for k in ("more", "fill", "shade", "trace", "plot_add", *MARKS):
                fig = by_id.get(norm(op.get(k))) if isinstance(op.get(k), str) else None
                if not fig:
                    continue
                if k == "fill":
                    for c in _list(op.get("cells")):
                        r, col, v = (c.get("r"), c.get("c"), c.get("text")) if isinstance(c, dict) else (c + [None] * 3)[:3] if isinstance(c, list) else (None, None, None)
                        if isinstance(r, int) and isinstance(col, int):
                            _put(fig.cells, r, col, v)
                if k == "plot_add":
                    _plot_bars(op, fig)
                fig.steps.add(i)
                fig.marks.append((k, _parts(op), i))
            arrow = op.get("arrow")
            if isinstance(arrow, dict) and norm(arrow.get("from")) == norm(arrow.get("to")) in by_id and arrow.get("from_part") and arrow.get("to_part"):
                key = norm(arrow["from"])
                a, b = norm(arrow["from_part"]), norm(arrow["to_part"])
                by_id[key].links.append((alias[key].get(a, a), alias[key].get(b, b), norm(op.get("label"))))
                by_id[key].steps.add(i)
    for key, fig in by_id.items():
        fig.marks = [(k, tuple(_part_name(p, alias[key]) for p in ps), i) for k, ps, i in fig.marks]
    return board


def _part_name(p: str, alias: dict[str, str]) -> str:
    if "->" in p:
        return " -> ".join(alias.get(x.strip(), x.strip()) for x in p.split("->"))
    return alias.get(p, p)


def _plot_bars(spec: dict[str, Any], fig: Figure) -> None:
    for b in _list(spec.get("bars")):
        v = _number(b.get("y")) if isinstance(b, dict) else None
        if v is not None and b.get("label"):
            fig.bars[norm(b["label"])] = v


# ── written calculations ────────────────────────────────────────────────────

def _plain(tex: str) -> str:
    t = tex.replace("−", "-").replace("×", "*").replace("·", "*").replace("÷", "/").replace("²", "^2").replace("³", "^3").replace("$", "")
    t = re.sub(r"\\(?:left|right|,|;|!|quad|qquad|displaystyle)", " ", t)
    for _ in range(4):
        t = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", t)
        t = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", t)
        t = re.sub(r"\^\s*\{([^{}]*)\}", r"^(\1)", t)
    t = re.sub(r"\\(?:cdot|times)(?![a-z])", "*", t)
    t = re.sub(r"\\approx(?![a-z])", "≈", t)
    t = re.sub(r"\\div(?![a-z])", "/", t)
    units = re.findall(r"\\(?:text|mathrm)\s*\{([^{}]*)\}", t)
    if len({u.strip() for u in units}) == 1:  # one unit says what the result is; with different ones the sides may differ by a factor
        t = re.sub(r"\\(?:text|mathrm)\s*\{[^{}]*\}", " ", t)
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)


_CALC = re.compile(r"[-+*/^().\d\s]|sqrt")


def _value(side: str) -> tuple[float, bool] | None:
    """The value of a side that is only numbers and operations, and whether something is worked out in it."""
    s = side.strip()
    if not s or not re.search(r"\d", s) or _CALC.sub("", s):
        return None
    if re.search(r"[\d.)]\s+[\d.(]", s) or re.search(r"\)\s*\(|\d\s*\(", s):  # "3 4" and "2(3)": not a calculation we can be sure of
        return None
    try:
        v = float(safe_eval_math(s.replace("^", "**"), {}))
    except Exception:  # noqa: BLE001  (anything unreadable is not judged)
        return None
    return (v, bool(re.search(r"[\d)]\s*[-+*/^]|sqrt", s))) if math.isfinite(v) else None


def false_equation(texts: list[str]) -> str | None:
    """The first written calculation whose two sides are not equal, allowing for the rounding of the shorter number."""
    for t in texts:
        sides = [s for s in re.split(r"=|≈", _plain(t))]
        for a, b in zip(sides, sides[1:]):
            va, vb = _value(a), _value(b)
            if not va or not vb or not (va[1] or vb[1]):
                continue
            digits = max((len(m.split(".")[1]) for m in re.findall(r"\d+\.\d+", a + " " + b)), default=0)
            if abs(va[0] - vb[0]) > max(0.012 * max(abs(va[0]), abs(vb[0])), 0.6 * 10 ** -digits if digits else 1e-6) :
                return t
    return None


def worked_out(texts: list[str], want: float, terms: list[float], rel: float = 6e-3) -> bool:
    """A calculation on the board has `want` in it, and at least half of the terms stand in the calculations.

    Not every term is asked for, because there is more than one right way: 1 + 50 + 0.05 x 50 is also 0.95 x 51 + 0.05 x 101.
    Whether each calculation is true is a separate check (`false_equation`). Zeros and ones may be left out, a percentage may
    be written as a fraction of one, and the work may take several lines."""
    def near(x: float, y: float) -> bool:
        return abs(x - y) <= max(rel * abs(y), 1e-9 if y == int(y) else 5e-3)

    texts = [re.sub(r"\\(?:text|mathrm)\s*\{[^{}]*\}", " ", t) for t in texts]  # 27 ms + 18 ms = 45 ms
    calcs = [p for p in map(_plain, texts) if re.search(r"[=≈]", p) and re.search(r"[\d)]\s*[-+*/^]|sqrt|\\(?:ln|log|exp)(?![a-z])", p)]
    nums = [[float(n) for n in re.findall(r"\d+(?:\.\d+)?", p)] for p in calcs]
    if not any(len(ns) >= 2 and any(near(n, abs(want)) for n in ns) for ns in nums):
        return False
    asked = [x for x in terms if x not in (0, 1)]
    there = sum(any(near(n, y) for ns in nums for n in ns for y in (abs(x), abs(x) / 100)) for x in asked)
    return 2 * there >= len(asked)
