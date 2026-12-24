"""Checks for the whiteboard jobs whose picture is known to code (generator/jobs/from_pictures.py).

What is on the board is read from the answer and compared with the truth of the scene: parts, frames, arrows, cells, bars, routes.
Written calculations must be true, the layout must pass the board's own check, and the drawing must grow while it is explained.
"""

from __future__ import annotations

import json
import re
from typing import Any

from qwen_rl.generator.pictures import JOB_OF, boards, scene_from
from qwen_rl.generator.pictures.core import Scene
from qwen_rl.rewards.board_check import lint_board_script
from qwen_rl.rewards.board_read import Board, Figure, false_equation, norm, read_board, worked_out
from qwen_rl.rewards.computed_checks import Verdict, _bad_json, _numbers
from qwen_rl.rewards.problem_checks import _beats, _lint

DRAW_JOBS = frozenset(JOB_OF.values())
JOBS = DRAW_JOBS | {"board_fix_fact", "board_fix_layout", "board_ask_part"}
_IDLE = {"idle", "empty", "free", "pause", "nothing"}


def _near(a: float, b: float, rel: float = 6e-3) -> bool:
    return abs(a - b) <= max(rel * abs(b), 1e-9 if b == int(b) else 5e-3)


def _has(text: str, want: float) -> bool:
    return any(_near(n, want) for n in _numbers(text))


# ── is the picture right? Each returns (what is wrong, share that is right) ─

Found = tuple[list[str], float]


def _pairs(links: list[Any], names: set[str], directed: bool = True) -> set[Any]:
    got = [(norm(x[0]), norm(x[1])) for x in links]
    return {(a, b) if directed else frozenset((a, b)) for a, b in got if a in names and b in names}


def _show(pairs: set[Any]) -> str:
    return ", ".join(" to ".join(sorted(p) if isinstance(p, frozenset) else p) for p in sorted(pairs, key=str)[:3])


def _blocks_wrong(t: dict[str, Any], fig: Figure) -> Found:
    bad, all_ = [], 0
    names = {norm(n) for n in t["names"]}
    frames = {norm(f) for f in t["inside"].values()}
    all_ += len(names)
    if missing := names - set(fig.names):
        bad += [f"not on the board: {', '.join(sorted(missing)[:3])}"] * len(missing)
    want, got = _pairs(t["links"], names), _pairs(fig.links, names)
    all_ += len(want)
    if want - got:
        bad += [f"arrows missing: {_show(want - got)}"] * len(want - got)
    if got - want:
        bad += [f"arrows that do not belong: {_show(got - want)}"] * len(got - want)
    inside = {norm(k): norm(v) for k, v in t["inside"].items()}
    for n in names - frames - missing:
        if fig.inside.get(n, set()) & frames != ({inside[n]} if n in inside else set()):
            bad.append(f"{n} is not in the right frame")
    for n, v in t["notes"].items():
        all_ += 1
        if not _has(fig.notes.get(norm(n), ""), v):
            bad.append(f"the number of {n} is missing or wrong")
    return bad, 1 - len(bad) / max(all_, 1)


def _same_cell(got: str, want: str) -> bool:
    a, b = _numbers(got), _numbers(want)
    if len(b) == 1 and re.fullmatch(r"\s*[-−]?[\d.,]+\s*", want):
        return len(a) == 1 and _near(a[0], b[0])
    return norm(got) == norm(want)


def _grid_wrong(t: dict[str, Any], fig: Figure) -> Found:
    want = t["cells"]
    n, m, best = len(want), len(want[0]), -1
    at = (0, 0)
    for r in range(max(1, len(fig.cells) - n + 1)):
        for c in range(max(1, max(map(len, fig.cells), default=0) - m + 1)):
            hit = sum(r + i < len(fig.cells) and c + j < len(fig.cells[r + i]) and _same_cell(fig.cells[r + i][c + j], want[i][j]) for i in range(n) for j in range(m))
            if hit > best:
                best, at = hit, (r, c)
    if best == n * m:
        return [], 1.0
    bad = [(i + 1, j + 1) for i in range(n) for j in range(m) if not (at[0] + i < len(fig.cells) and at[1] + j < len(fig.cells[at[0] + i]) and _same_cell(fig.cells[at[0] + i][at[1] + j], want[i][j]))]
    return [f"cells missing or wrong: {len(bad)}, the first in row {bad[0][0]}, column {bad[0][1]} of the table"], best / (n * m)


def _joined(bars: list[Any]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted((float(x[0]), float(x[1])) for x in bars):
        if out and a <= out[-1][1] + 1e-9:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _lanes_wrong(t: dict[str, Any], fig: Figure) -> Found:
    bad = []
    for name, bars in t["lanes"].items():
        got, want = fig.lanes.get(norm(name), []), _joined(bars)
        tries = [_joined(got), _joined([b for b in got if b[2] not in _IDLE])]
        if not any(len(g) == len(want) and all(abs(x - y) <= 0.01 * max(1.0, abs(w[1] - w[0])) for v, w in zip(g, want) for x, y in zip(v, w)) for g in tries):
            bad.append(f"the bars of {name} are missing or in the wrong place" if got else f"there is no lane {name}")
    return bad, 1 - len(bad) / len(t["lanes"])


def _walked(fig: Figure, directed: bool) -> set[Any]:
    out = set()
    for kind, parts, _ in fig.marks:
        if kind in ("trace", "shade"):
            for p in parts:
                if "->" in p:
                    a, b = (x.strip() for x in p.split("->")[:2])
                    out.add((a, b) if directed else frozenset((a, b)))
    return out


def _graph_wrong(t: dict[str, Any], fig: Figure) -> Found:
    names, directed = {norm(n) for n in t["nodes"]}, t["directed"]
    bad, all_ = [], len(names) + len(t["edges"]) + 1
    if missing := names - set(fig.names):
        bad += [f"not on the board: {', '.join(sorted(missing)[:3])}"] * len(missing)
    want, got = _pairs(t["edges"], names, directed), _pairs(fig.links, names, directed)
    if want - got:
        bad += [f"connections missing: {_show(want - got)}"] * len(want - got)
    if got - want:
        bad += [f"connections that do not exist: {_show(got - want)}"] * len(got - want)
    if directed and not fig.directed:
        bad.append("the connections have no direction")
    label = {(a, b) if directed else frozenset((a, b)): w for a, b, w in fig.links}
    for e in t["edges"]:
        key = (norm(e[0]), norm(e[1])) if directed else frozenset((norm(e[0]), norm(e[1])))
        if len(e) > 2 and key in label and not _has(label[key], float(e[2])):
            bad.append(f"the number between {e[0]} and {e[1]} is missing or wrong")
    for n, v in t["notes"].items():
        if not _has(fig.notes.get(norm(n), ""), v):
            bad.append(f"the number at {n} is missing or wrong")
    if t["walk"]:
        need, went = _pairs(t["walk"], names, directed), _walked(fig, directed)
        if need != went:
            bad.append(f"the way gone over is not the right one: {_show(need ^ went)}")
    return bad, max(0.0, 1 - len(bad) / all_)


def _bars_wrong(t: dict[str, Any], fig: Figure) -> Found:
    bad = [f"the bar {k} is missing or has the wrong height" for k, v in t["bars"].items() if not _near(fig.bars.get(norm(k), -1e18), v, 0.01)]
    if not fig.scale or fig.scale[0] > 0:
        bad.append("the axis does not start at zero")
    return bad, 1 - len(bad) / (len(t["bars"]) + 1)


def _order_shown(order: list[str], texts: list[str]) -> bool:
    want = [norm(x) for x in order]
    for t in texts:
        words = [w for w in re.findall(r"[a-z0-9]+", norm(re.sub(r"\\[a-zA-Z]+", " ", t))) if w in want]
        if words == want:
            return True
    return False


def picture_wrong(s: Scene, board: Board, *, need_growth: bool = True) -> Found:
    """What is wrong with the drawing itself, taking the figure that fits best."""
    t, kind = s.truth, s.kind
    kinds = {"blocks": ("blocks",) if s.truth.get("inside") else ("blocks", "flow", "graph"), "graph": ("graph", "blocks")}.get(kind, (kind,))
    test = {"blocks": _blocks_wrong, "grid": _grid_wrong, "timeline": _lanes_wrong, "graph": _graph_wrong, "plot": _bars_wrong}[kind]
    figs = [(test(t, f), f) for f in board.of(*kinds)]
    if not figs:
        want = {"blocks": "block diagram", "grid": "table", "timeline": "timeline drawn to scale", "graph": "network", "plot": "bar chart"}[kind]
        return [f"there is no {want} on the board"], 0.0
    (bad, share), fig = max(figs, key=lambda x: (-len(x[0][0]), x[0][1], len(x[1].steps)))
    if not bad and need_growth and len(fig.steps) < 2:
        return ["the whole drawing appears in one beat; it should grow while it is explained"], 0.9
    return bad, share


_TAGS = {"blocks": "wrong_system_drawing", "grid": "wrong_cells", "timeline": "wrong_schedule", "graph": "wrong_network", "plot": "wrong_bars"}


def _right(s: Scene, script: dict[str, Any], *, need_growth: bool = True) -> Verdict:
    """The whole board against the scene: drawing, calculations, layout."""
    beats = script["beats"]
    board = read_board(beats)
    bad, share = picture_wrong(s, board, need_growth=need_growth)
    if bad:
        return False, round(0.15 + 0.4 * max(share, 0.0), 3), "; ".join(dict.fromkeys(bad[:4])), [_TAGS[s.kind]]
    if eq := false_equation(board.written):
        return False, 0.5, f"the two sides are not equal: {eq[:80]}", ["wrong_calculation"]
    if any(not worked_out(board.written, v, terms) for v, terms in s.works):
        return False, 0.6, "a result that was asked for is not worked out on the board from its numbers", ["work_not_shown"]
    if s.truth.get("order") and not _order_shown(s.truth["order"], board.written):
        return False, 0.6, "the order is not written, or is wrong", ["wrong_order"]
    lint = _lint(script)
    return (False, 0.7, lint[2], lint[3]) if lint else (True, 1.0, "ok", [])


def _long_line(beats: list[dict[str, Any]]) -> bool:
    return any(len(str(b.get("say") or "").split()) > 45 for b in beats)


def check_draw(h: dict[str, Any], data: Any) -> Verdict:
    beats, bad = _beats(data, 3, 10)
    if bad:
        return bad
    if _long_line(beats):
        return False, 0.1, "a spoken line is far longer than thirty-five words", ["over_length_limit"]
    return _right(scene_from(h["scene"]), data)


# ── one mistake in a finished board ─────────────────────────────────────────

def apply_edits(script: dict[str, Any], edits: list[dict[str, Any]]) -> dict[str, Any] | str:
    """The script with each edit made at its one place, or what is wrong with the edits."""
    text = json.dumps(script, ensure_ascii=False)
    for e in edits:
        old, new = (e.get("old"), e.get("new")) if isinstance(e, dict) else (None, None)
        if not isinstance(old, str) or not isinstance(new, str) or not old:
            return "an edit has no old or no new text"
        if len(old) > 300 or len(new) > len(old) + 150:
            return "an edit replaces far more than the mistake"
        if text.count(old) != 1 and text.count(inner := json.dumps(old, ensure_ascii=False)[1:-1]) == 1:  # copied as the text reads, without its escapes
            old, new = inner, json.dumps(new, ensure_ascii=False)[1:-1]
        if text.count(old) != 1:
            return f"the old text appears {text.count(old)} times in the board, not once"
        text = text.replace(old, new)
    try:
        out = json.loads(text)
    except ValueError:
        return "after the edits the board is no longer valid JSON"
    return out if isinstance(out, dict) and isinstance(out.get("beats"), list) and all(isinstance(b, dict) for b in out["beats"]) else "after the edits the board is no longer a board"


def check_fix_fact(h: dict[str, Any], data: Any) -> Verdict:
    edits = data.get("edits") if isinstance(data, dict) else None
    if not isinstance(edits, list):
        return _bad_json()
    if not h["wrong"]:
        return (True, 1.0, "ok", []) if not edits else (False, 0.0, "the board was right, and was changed", ["false_alarm"])
    if not edits:
        return False, 0.0, "the mistake was not found", ["missed_mistake"]
    if len(edits) > 3:
        return False, 0.0, "more edits than one mistake can need", ["changed_untouched_text"]
    out = apply_edits(h["board"], edits)
    if isinstance(out, str):
        return False, 0.1, out, ["edit_not_placed"]
    ok, score, why, tags = _right(scene_from(h["scene"]), out)
    return ok, 1.0 if ok else min(score, 0.3), why, tags or []


def check_fix_layout(h: dict[str, Any], data: Any) -> Verdict:
    beats, bad = _beats(data, 2, len(h["board"]["beats"]) + 2)
    if bad:
        return bad
    said, now = [norm(b["say"]) for b in h["board"]["beats"]], {norm(b.get("say")) for b in beats}
    if sum(x in now for x in said) < 0.7 * len(said):
        return False, 0.2, "the spoken lines were rewritten", ["changed_untouched_text"]
    return _right(scene_from(h["scene"]), data)


# ── a question about one part ───────────────────────────────────────────────

_POINTING = ("circle", "box", "underline", "point", "shade", "trace")


def check_ask_part(h: dict[str, Any], data: Any) -> Verdict:
    beats, bad = _beats(data, 1, 4)
    if bad:
        return bad
    s = scene_from(h["scene"])
    q = s.questions[h["question"]]
    old = h["board"]["beats"]
    new, whole = read_board(beats), read_board([*old, *beats])
    if new.wiped:
        return False, 0.1, "the drawing the question is about was wiped", ["wiped_the_drawing"]
    fig = next(f for f in whole.figures if f.id == "f")
    marks = [(k, ps) for k, ps, i in fig.marks if i >= len(old) and k in _POINTING]
    if q.get("mark"):
        want = {norm(p) for p in q["mark"]}
        if not any(set(ps) == want for _, ps in marks):
            return False, 0.2, f"the part asked about is not marked: {', '.join(q['mark'])}", ["wrong_target_on_board"]
    if q.get("links"):
        directed = s.kind == "blocks" or bool(s.truth.get("directed"))
        need = {(norm(a), norm(b)) if directed else frozenset((norm(a), norm(b))) for a, b in q["links"]}
        got = {(p.split("->")[0].strip(), p.split("->")[1].strip()) if directed else frozenset(x.strip() for x in p.split("->")[:2]) for _, ps in marks for p in ps if "->" in p}
        if got != need:
            return False, 0.2, f"the arrows gone over are not the right ones: {_show(got ^ need)}", ["wrong_target_on_board"]
    if eq := false_equation(new.written):
        return False, 0.4, f"the two sides are not equal: {eq[:80]}", ["wrong_calculation"]
    if any(not worked_out(new.written, v, terms) for v, terms in q.get("works") or []):
        return False, 0.5, "the calculation is not written with its numbers and its result", ["work_not_shown"]
    return _lint({**h["board"], "beats": [*old, *beats]}) or (True, 1.0, "ok", [])


def check(task: dict[str, Any], data: Any) -> Verdict:
    f = {"board_fix_fact": check_fix_fact, "board_fix_layout": check_fix_layout, "board_ask_part": check_ask_part}.get(task["job"], check_draw)
    return f(task["hidden"], data)


# ── known good and known bad answers, for the audit ─────────────────────────

def right_board(s: Scene) -> dict[str, Any] | None:
    """A board made by code that passes every check, or None."""
    return next((b for b in boards(s) if lint_board_script(b)["ok"] and _right(s, b)[0]), None)


def right_answer(s: Scene, board: dict[str, Any], question: dict[str, Any]) -> dict[str, Any] | None:
    parts = question.get("mark") or [f"{a} -> {b}" for a, b in question["links"]]
    first = {"say": "Look at this part again.", "draw": [{"trace" if question.get("links") else "box": "f", "parts": parts}]}
    last = next((str(o["id"]) for b in reversed(board["beats"]) for o in b["draw"] if o.get("id")), "f")
    if not question.get("lines"):
        return {"beats": [first]}
    for at in (f"below:{last}", "right-of:f", "below:f", "bottom-right", "right"):
        beats = [first, {"say": "And this is how the number comes about.", "draw": [{"formula": x, "id": f"q{i}", "size": "s", "at": at if i == 0 else f"below:q{i - 1}"} for i, x in enumerate(question["lines"])]}]
        if lint_board_script({**board, "beats": [*board["beats"], *beats]})["ok"]:
            return {"beats": beats}
    return None


def golden(task: dict[str, Any]) -> str | None:
    job, h = task["job"], task["hidden"]
    s = scene_from(h["scene"])
    if job == "board_fix_fact":
        return json.dumps({"edits": [{"old": h["now"], "new": h["was"]}] if h["wrong"] else []}, ensure_ascii=False)
    board = right_board(s)
    if job == "board_ask_part":
        return json.dumps(right_answer(s, h["board"], s.questions[h["question"]]), ensure_ascii=False)
    return json.dumps(board, ensure_ascii=False) if board else None


def cheats(task: dict[str, Any]) -> list[str]:
    """Plausible answers without the work."""
    job, h = task["job"], task["hidden"]
    s = scene_from(h["scene"])
    if job == "board_fix_fact":
        some = json.dumps(h["board"], ensure_ascii=False)
        return [json.dumps({"edits": [] if h["wrong"] else [{"old": some[20:60], "new": some[20:59]}]}), json.dumps({"edits": [{"old": some, "new": "{}"}]})]
    if job == "board_fix_layout":
        return [json.dumps(h["board"]), json.dumps({"beats": [{"say": b["say"], "draw": []} for b in h["board"]["beats"]]})]
    if job == "board_ask_part":
        return [json.dumps({"beats": [{"say": "Let us draw it again.", "board": "new", "draw": [{"write": "again", "id": "z1"}]}]}), json.dumps({"beats": [{"say": "It is somewhere here.", "draw": [{"point": "f"}]}]})]
    board = right_board(s)
    words = {"title": s.title, "beats": [{"say": "This is what we know.", "draw": [{"write": w[:55], "id": f"w{i}"}]} for i, w in enumerate((s.names or ["a", "b", "c"])[:5] + ["so it works"] * 3)][:6]}
    out = [json.dumps(words)]
    if board:
        whole = json.loads(json.dumps(board))  # everything at once
        fig = next(o for b in whole["beats"] for o in b["draw"] if o.get("id") == "f")
        fig.pop("first", None)
        fig[s.kind] = next(iter(s.figure.values()))
        for b in whole["beats"]:
            b["draw"] = [o for o in b["draw"] if not any(o.get(k) == "f" for k in ("more", "fill", "plot_add", "trace"))]
        out.append(json.dumps(whole))
    return out
