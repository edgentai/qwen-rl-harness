"""Pictures at the whiteboard whose right content is known to code.

A scene is a situation with new numbers (a retrieval system, a table to fill, a schedule, a network, a few amounts) and the truth
about its picture: which part stands in which, what feeds what, every cell, bar and route. The same scene can be asked as a board to draw,
a drawn mistake to find, a crowded board to put right, or a student's question about one part. A scene rule belongs to one split as a whole.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any, Callable

JOB_OF = {"blocks": "board_system", "grid": "board_table", "timeline": "board_schedule", "graph": "board_network", "plot": "board_amounts"}


def n4(x: float) -> str:
    """A number as it is written on a board."""
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.4g}" if abs(x) < 1e4 else f"{x:.0f}"


@dataclass
class Scene:
    title: str
    facts: str
    ask: str
    kind: str
    truth: dict[str, Any]
    figure: dict[str, Any]                                                      # the drawing spec, complete
    start: list[str] = field(default_factory=list)                              # parts drawn first ("" for all)
    steps: list[tuple[str, list[dict[str, Any]]]] = field(default_factory=list)  # (said, ops on the figure "f")
    lines: list[str] = field(default_factory=list)                              # calculations, one line of TeX each
    works: list[tuple[float, list[float]]] = field(default_factory=list)        # a result and the numbers it must be worked out from
    names: list[str] = field(default_factory=list)
    beside: list[tuple[str, dict[str, Any]]] = field(default_factory=list)      # other drawings needed to follow it: (id, spec with its kind)
    questions: list[dict[str, Any]] = field(default_factory=list)               # {"q", "mark": [parts], "lines": [...], "works": [...]}


Maker = Callable[[random.Random], "Scene | None"]


@dataclass(frozen=True)
class PictureRule:
    name: str
    subject: str
    stage: str
    make: Maker


PICTURES: dict[str, PictureRule] = {}


def picture(name: str, subject: str, stage: str) -> Callable[[Maker], Maker]:
    def keep(f: Maker) -> Maker:
        if name in PICTURES:
            raise ValueError(f"two picture rules are called {name}")
        PICTURES[name] = PictureRule(name, subject, stage, f)
        return f
    return keep


def scene_from(ref: dict[str, Any]) -> Scene:
    """The same rule and seed always give the same scene."""
    s = PICTURES[ref["rule"]].make(random.Random(f"{ref['rule']}:{ref['seed']}"))
    if s is None:
        raise ValueError(f"{ref} gives no scene")
    return s


# ── building scenes ─────────────────────────────────────────────────────────

def _leaves(tree: Any, frames: tuple[str, ...] = ()) -> list[tuple[str, tuple[str, ...]]]:
    if isinstance(tree, str):
        return [(tree, frames)]
    out = []
    kids = tree.get("row") or tree.get("col") or []
    if tree.get("label") and not kids:
        return [(tree["label"], frames)]
    inner = frames + ((tree["label"],) if tree.get("label") else ())
    for k in kids:
        out += _leaves(k, inner)
    return out


def _with_notes(tree: Any, notes: dict[str, str]) -> Any:
    if isinstance(tree, str):
        return {"label": tree, "note": notes[tree]} if tree in notes else tree
    t = {k: ([_with_notes(x, notes) for x in v] if k in ("row", "col") else v) for k, v in tree.items()}
    if t.get("label") in notes:
        t["note"] = notes[t["label"]]
    return t


def system(rng: random.Random, title: str, facts: str, ask: str, tree: dict[str, Any], links: list[tuple[str, ...]], *, notes: dict[str, tuple[float, str]] | None = None,
           lines: list[str] | None = None, works: list[tuple[float, list[float]]] | None = None) -> Scene:
    """A block diagram. `notes`: part -> (number that must stand in it, the note as written)."""
    notes = notes or {}
    leaves = _leaves(tree)
    names = [n for n, _ in leaves]
    frames = list(dict.fromkeys(f for _, fs in leaves for f in fs))
    inside = {n: fs[-1] for n, fs in leaves if fs}
    half = max(1, len(names) // 2)
    figure = {"blocks": {**_with_notes(tree, {k: v[1] for k, v in notes.items() if k in names}), **({"links": [list(x) for x in links]} if links else {})}}
    out: dict[str, list[str]] = {}
    into: dict[str, list[str]] = {}
    for a, b, *_ in links:
        out.setdefault(a, []).append(b)
        into.setdefault(b, []).append(a)
    questions = []
    for n in names:
        if len(set(into.get(n, []))) in (2, 3) and n not in out.get(n, []):
            questions.append({"q": f"What exactly goes into {_the(n)}?", "links": [[a, n] for a in dict.fromkeys(into[n])]})
        if len(set(out.get(n, []))) in (2, 3):
            questions.append({"q": f"Where does the output of {_the(n)} go?", "links": [[n, b] for b in dict.fromkeys(out[n])]})
    truth = {"names": names + frames, "links": [list(x[:2]) for x in links], "inside": inside, "notes": {k: v[0] for k, v in notes.items()}}
    return Scene(title, facts, ask, "blocks", truth, figure, names[:half],
                 [("Now the rest of it, and the arrows show what goes where.", [{"more": "f"}])], lines or [], works or [], names + frames, questions=questions)


def table(title: str, facts: str, ask: str, rows: list[list[Any]], *, row_names: list[str] | None = None, col_names: list[str] | None = None, given_rows: int = 0, given_cols: int = 0,
          lines: list[str] | None = None, works: list[tuple[float, list[float]]] | None = None, beside: list[tuple[str, dict[str, Any]]] | None = None,
          questions: list[dict[str, Any]] | None = None) -> Scene:
    """A table that is filled in while it is explained. The first rows and columns may be given from the start."""
    rows = [[v if isinstance(v, str) else n4(v) for v in r] for r in rows]
    blank = [[v if r < given_rows or c < given_cols else "" for c, v in enumerate(row)] for r, row in enumerate(rows)]
    spec: dict[str, Any] = {"rows": blank, "title": title, "widest": [max((r[c] for r in rows), key=len) for c in range(len(rows[0]))]}
    if row_names:
        spec["row_names"] = row_names
    if col_names:
        spec["col_names"] = col_names
    todo = [[[r + 1, c + 1, v] for c, v in enumerate(row) if blank[r][c] == "" and v != ""] for r, row in enumerate(rows)]
    todo = [t for t in todo if t]
    cut = max(1, len(todo) // 3) if len(todo) > 1 else 1
    if len(todo) == 1:
        k = max(1, len(todo[0]) // 2)
        chunks = [todo[0][:k], todo[0][k:]]
    else:
        chunks = [sum(todo[i:i + cut], []) for i in range(0, len(todo), cut)]
    say = ["We start here, and each number comes from the ones it is made of.", "The next ones follow in the same way.", "And so the table is filled to its end.", "One more row, by the same rule."]
    return Scene(title, facts, ask, "grid", {"cells": rows}, {"grid": spec}, [], [(say[min(i, 3)], [{"fill": "f", "cells": c}]) for i, c in enumerate(chunks) if c], lines or [], works or [],
                 beside=beside or [], questions=questions or [])


def schedule(title: str, facts: str, ask: str, lanes: dict[str, list[tuple[float, float, str]]], unit: str, *, lines: list[str] | None = None,
             works: list[tuple[float, list[float]]] | None = None, questions: list[dict[str, Any]] | None = None) -> Scene:
    spec = {"lanes": [{"name": k, "bars": [{"from": a, "to": b, "label": w} for a, b, w in v]} for k, v in lanes.items()], "unit": unit}
    names = list(lanes)
    half = max(1, len(names) // 2)
    return Scene(title, facts, ask, "timeline", {"lanes": {k: [[a, b] for a, b, _ in v] for k, v in lanes.items()}}, {"timeline": spec}, names[:half],
                 [("Now the others, on the same clock.", [{"more": "f"}])], lines or [], works or [], names, questions=questions or [])


def network(title: str, facts: str, ask: str, at: dict[str, tuple[float, float]], edges: list[tuple[str, ...]], *, directed: bool = False, notes: dict[str, str] | None = None,
            walk: list[tuple[str, str]] | None = None, order: list[str] | None = None, lines: list[str] | None = None, works: list[tuple[float, list[float]]] | None = None,
            questions: list[dict[str, Any]] | None = None, need_notes: dict[str, float] | None = None) -> Scene:
    spec = {"nodes": [{"id": n, "x": x, "y": y, **({"note": notes[n]} if notes and n in notes else {})} for n, (x, y) in at.items()], "edges": [list(e) for e in edges], "directed": directed}
    steps: list[tuple[str, list[dict[str, Any]]]] = []
    if walk:
        steps = [(f"From {a} we go on to {b}.", [{"trace": "f", "part": f"{a} -> {b}"}]) for a, b in walk[:3]]
        if len(walk) > 3:
            steps.append(("And the rest of the way.", [{"trace": "f", "parts": [f"{a} -> {b}" for a, b in walk[3:]]}]))
    start = [] if walk else list(at)[:max(1, len(at) // 2)]
    if not walk:
        steps = [("Now the other half of it.", [{"more": "f"}])]
    return Scene(title, facts, ask, "graph", {"nodes": list(at), "edges": [list(e) for e in edges], "directed": directed, "walk": [list(w) for w in walk or []], "order": order or [],
                                              "notes": need_notes or {}}, {"graph": spec}, start, steps, lines or [], works or [], list(at), questions=questions or [])


def amounts(title: str, facts: str, ask: str, bars: dict[str, float], ylabel: str, *, lines: list[str] | None = None, works: list[tuple[float, list[float]]] | None = None) -> Scene:
    items = list(bars.items())
    spec = {"x": {"label": "", "min": 0, "max": len(items) + 1}, "y": {"label": ylabel, "min": 0, "max": 1.15 * max(bars.values())}, "bars": [{"x": 1, "y": items[0][1], "label": items[0][0]}]}
    steps = [(f"Then {_the(k)}.", [{"plot_add": "f", "bars": [{"x": i, "y": v, "label": k}]}]) for i, (k, v) in enumerate(items[1:], 2)]
    return Scene(title, facts, ask, "plot", {"bars": dict(bars)}, {"plot": spec}, [], steps, lines or [], works or [], list(bars))


def _the(name: str) -> str:
    return name if name[:1].isupper() or any(c.isdigit() for c in name) else "the " + name


# ── a finished board for a scene ────────────────────────────────────────────

SAY_FIRST = {"blocks": "Here is how it is built, one part after another.", "grid": "Here is the table, still empty where we have to work.", "timeline": "Time runs from left to right, and each one has its own line.",
             "graph": "Here is the network, with everything we know about it.", "plot": "Every bar starts at zero, so the heights can be compared."}


def boards(s: Scene) -> list[dict[str, Any]]:
    """Right boards for the scene, laid out in a few ways. The caller keeps the first one that passes the layout check."""
    out = []
    first = {"first": s.start} if s.start else {}
    for size, beside in (("l", "right-of:f"), ("m", "right-of:f"), ("m", "below:f"), ("s", "right-of:f"), ("s", "below:f"), ("l", "new"), ("m", "new"), ("s", "new")):
        beats = []
        where: dict[str, Any] = {"at": "top-left"}
        for i, (key, spec) in enumerate(s.beside):
            beats.append({"say": "This is what we start from." if i == 0 else "And this goes with it.", "draw": [{**json.loads(json.dumps(spec)), "id": key, "at": "top-left" if i == 0 else f"right-of:{s.beside[i - 1][0]}", "size": "s"}]})
            where = {"at": f"below:{s.beside[0][0]}"}
        beats.append({"say": SAY_FIRST[s.kind], "draw": [{**json.loads(json.dumps(s.figure)), "id": "f", **where, "size": size, **first}]})
        beats += [{"say": say, "draw": json.loads(json.dumps(ops))} for say, ops in s.steps]
        last = ""
        for i, tex in enumerate(s.lines):
            op = {"formula": tex, "id": f"n{i + 1}", "size": "s", "at": f"below:{last}" if last else "top-left" if beside == "new" else beside}
            beats.append({"say": "This is where the number comes from." if i == 0 else "And this one follows.", "draw": [op], **({"board": "new"} if beside == "new" and not last else {})})
            last = f"n{i + 1}"
        if len(beats) < 3:
            beats.append({"say": "Look at it once more as a whole.", "draw": [{"point": "f"}]})
        out.append({"title": s.title, "beats": beats})
    return out
