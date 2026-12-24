"""Whiteboard tasks whose picture is known to code: systems, tables, schedules, networks and amounts (generator/pictures).

Each scene is asked in up to four ways: draw it, find the one mistake in it, put its layout right, answer a question about one part of it.
Every task is kept only if a board made by code passes all its checks, so each has at least one right answer.
"""

from __future__ import annotations

import collections
import hashlib
import json
import multiprocessing
import random
from pathlib import Path
from typing import Any, Callable, Iterator

from qwen_rl.generator.jobs.computed import _task
from qwen_rl.generator.learners import LearnerProfile, learner_for
from qwen_rl.generator.pictures import JOB_OF, PICTURES, Scene, scene_from
from qwen_rl.generator.pictures.depth import DEEP
from qwen_rl.generator.splits import split_groups
from qwen_rl.rewards.board_check import lint_board_script
from qwen_rl.rewards.picture_checks import _right, right_answer, right_board
from qwen_rl.rewards.trust import needs_judge

SCRIPT_HELP = """## How you draw
Answer with one JSON object only: {"title": "...", "beats": [{"say": "...", "draw": [...]}]}
A beat is what you say (one or two sentences, at most 35 words, plain words without signs) and what appears while you say it (0 to 3 items). "board": "new" in a beat starts a clean board.
Everything that is put on the board takes an "id" and a place: "at" is top-left, top, top-right, left, middle, right, bottom-left, bottom, bottom-right, or below:<id>, above:<id>, right-of:<id>, left-of:<id>. "size" is s, m or l.
- {"write": "at most 60 characters", "id": "a", "at": "top-left"}
- {"formula": "\\\\frac{12}{4} + 2 = 5", "id": "b", "at": "below:a"}   one line of TeX
- {"blocks": {"row": ["input", {"label": "engine", "col": ["part 1", {"label": "part 2", "note": "8 GB"}]}, "output"], "links": [["input", "part 1"], ["part 1", "part 2"], ["part 2", "output"]]}, "id": "f"}
  a system. "row" is side by side, "col" one under another; an item with a "label" and a "row" or "col" of its own is a frame round what is in it; "note" is a small second line in the box; "links" are arrows [from, to].
- {"grid": {"rows": [[1, 2], ["", ""]], "row_names": ["a", "b"], "col_names": ["x", "y"], "title": "scores"}, "id": "f"}   a table or a matrix; "" is an empty cell
- {"timeline": {"lanes": [{"name": "worker 1", "bars": [{"from": 0, "to": 5, "label": "job A"}]}], "unit": "ms"}, "id": "f"}   who does what when, drawn to scale
- {"graph": {"nodes": [{"id": "A", "x": 0, "y": 0, "note": "7"}, {"id": "B", "x": 1.5, "y": 0}], "edges": [["A", "B", "3"]], "directed": false}, "id": "f"}   nodes and edges; x goes right, y goes DOWN, neighbours about 1.5 apart; the third entry of an edge is its label
- {"plot": {"x": {"label": "", "min": 0, "max": 4}, "y": {"label": "GB", "min": 0, "max": 20}, "bars": [{"x": 1, "y": 12, "label": "before"}]}, "id": "f"}   bars, or "points", "lines" and "curves"
Let a drawing grow while you talk:
- blocks, grid, timeline or graph with "first": ["input", "part 1"] beside its "id" shows only these parts at first; {"more": "f", "parts": ["part 2"]} brings more of them, {"more": "f"} all the rest
- {"fill": "f", "cells": [[2, 1, "5"]]} writes into row 2, column 1 of a grid; {"plot_add": "f", "bars": [...]} adds to a plot
- {"trace": "f", "parts": ["A -> B"]} goes over arrows or edges in red; {"shade": "f", "part": "row 2"} shades a part
- {"circle": "f", "part": "r2c1"}, or box, underline, point: marks a part. A part is a name, an arrow "A -> B", or in a grid "r2c1", "row 2", "col 1\""""

_OPEN = ["You are a tutor at a whiteboard. Explain this to the learner and draw the picture of it.",
         "A learner wants to understand this. Teach it at the whiteboard, with the drawing a good teacher would make.",
         "Prepare one board of a lesson: what is drawn, step by step, and what is said with it.",
         "You stand at the whiteboard and explain the following. The picture comes first, the words go with it."]

_RULES = """- Use the names of the text exactly, as they are written there, each for one part of the drawing.
{arrows}- Let the drawing grow over at least two beats while you say what each part is for.
- Write each calculation that is asked for as a line with its numbers and its result, such as 3 \\\\times 4 + 5 = 17. Write whole numbers as whole numbers, and round others to no fewer than three significant digits.
- Use 3 to 10 beats."""

STAGE_TAG = {"blocks": "mechanism_or_process", "grid": "data_table_or_chart", "timeline": "mechanism_or_process", "graph": "algorithm", "plot": "data_table_or_chart"}


def _make(rule: str, seed: int, s: Scene, job: str, prompt: str, hidden: dict[str, Any], learner: LearnerProfile, feedback: list[str]) -> dict[str, Any]:
    r = PICTURES[rule]
    t = _task("teaching_chat", job, "whiteboard", f"pict:{rule}", prompt, {"scene": {"rule": rule, "seed": seed}, **hidden}, subject=r.subject, learner=learner, feedback=feedback, kind=STAGE_TAG[s.kind])
    return {**t, "prompt": prompt, "stage": r.stage}


def _about(s: Scene) -> str:
    names = f"\n\nNames in the drawing: {', '.join(s.names)}." if s.names and s.kind != "grid" else ""
    return f"{s.facts}\n\nThe finished board shows: {s.ask}{names}"


def draw_task(rule: str, seed: int, s: Scene, board: dict[str, Any], learner: LearnerProfile, rng: random.Random) -> dict[str, Any]:
    rules = _RULES.replace("{arrows}", "- Draw every arrow or connection that is there, and none that is not.\n" if s.kind in ("blocks", "graph") else "")
    prompt = f"{rng.choice(_OPEN)}\n\n{_about(s)}\n\n{rules}\n\n{SCRIPT_HELP}\n\n## Learner\n{learner.prompt_block()}"
    return _make(rule, seed, s, JOB_OF[s.kind], prompt, {}, learner, ["whiteboard_lint_error", "wrong_calculation", "work_not_shown"])


# ── one mistake ─────────────────────────────────────────────────────────────

def _other(v: str, rng: random.Random) -> str:
    """A number like this one, but wrong."""
    x = float(v)
    if x == int(x) and "." not in v:
        n = int(x)
        return str(rng.choice([n + 1, n - 1, n + 2, *([n * 10, n + 10] if abs(n) >= 10 else [])]))
    d = len(v.split(".")[1])
    return f"{x + rng.choice([-1, 1]) * rng.randint(2, 9) * 10 ** (1 - d):.{d}f}"


def _is_number(v: Any) -> bool:
    try:
        float(v)
    except (TypeError, ValueError):
        return False
    return True


def _mistake(s: Scene, board: dict[str, Any], rng: random.Random) -> tuple[str, str] | None:
    """(what stands there, what should be written instead of it to spoil the board), both as text of the script."""
    ops = [o for b in board["beats"] for o in b["draw"]]
    fig = next(o for o in ops if o.get("id") == "f")
    out: list[tuple[str, str]] = []

    def j(v: Any) -> str:
        return json.dumps(v, ensure_ascii=False)
    if s.kind == "blocks":
        links = fig["blocks"].get("links") or []
        names = [n for n in s.names if n not in s.truth["inside"].values()]
        for x in rng.sample(links, min(3, len(links))):
            out.append((j(x), j([x[1], x[0], *x[2:]])))
            out.append((j(x), j([x[0], rng.choice(names), *x[2:]])))
        for n, v in s.truth["notes"].items():
            text = next((it["note"] for it in _walk(fig["blocks"]) if it.get("label") == n and it.get("note")), "")
            num = text.split(" ")[0].split("x")[0].rstrip(",")
            for num in [num] if _is_number(num) else [w for w in text.split() if _is_number(w)][:1]:
                out.append((f'"label": {j(n)}, "note": {j(text)}', f'"label": {j(n)}, "note": {j(text.replace(num, _other(num, rng), 1))}'))
    elif s.kind == "grid":
        cells = [c for o in ops if o.get("fill") == "f" for c in o["cells"] if _is_number(c[2])]
        for c in rng.sample(cells, min(4, len(cells))):
            out.append((j(c), j([c[0], c[1], _other(str(c[2]), rng)])))
    elif s.kind == "timeline":
        bars = [b for la in fig["timeline"]["lanes"] for b in la["bars"]]
        for b in rng.sample(bars, min(3, len(bars))):
            d = max(1, round((b["to"] - b["from"]) * rng.choice([0.3, 0.5])))
            out += [(j(b), j({**b, "to": b["to"] + d})), (j(b), j({**b, "from": b["from"] + d, "to": b["to"] + d}))]
    elif s.kind == "graph":
        for e in rng.sample(fig["graph"]["edges"], 2):
            if len(e) > 2 and _is_number(e[2]):
                out.append((j(e), j([e[0], e[1], _other(str(e[2]), rng)])))
        for n in fig["graph"]["nodes"]:
            if n.get("note") and rng.random() < 0.3:
                out.append((j(n), j({**n, "note": _other(n["note"], rng)})))
        walked = [o["part"] for o in ops if o.get("trace") == "f" and o.get("part")]
        for p in walked[-1:]:
            other = [f"{e[0]} -> {e[1]}" for e in fig["graph"]["edges"] if [e[0], e[1]] not in s.truth["walk"] and [e[1], e[0]] not in s.truth["walk"]]
            if other:
                out.append((f'"trace": "f", "part": {j(p)}', f'"trace": "f", "part": {j(rng.choice(other))}'))
        if len(o := s.truth["order"]) > 3:
            i = rng.randrange(1, len(o) - 1)
            out.append((" ".join(o), " ".join([*o[:i], o[i + 1], o[i], *o[i + 2:]])))
    else:
        bars = [b for o in ops for b in (o.get("plot") or o).get("bars") or []]
        for b in rng.sample(bars, 2):
            out.append((j(b), j({**b, "y": float(f"{b['y'] * rng.choice([0.6, 0.75, 1.3, 1.5]):.4g}")})))
    for o in ops:
        tex = o.get("formula", "")
        end = tex.replace("\\approx", "=").split("=")[-1].strip()
        if _is_number(end) and rng.random() < 0.35:
            out.append((j(tex), j(tex[:tex.rindex(end)] + _other(end, rng))))
    text = j(board)
    out = [(a, b) for a, b in out if a != b and text.count(a) == 1]
    return rng.choice(out) if out else None


def _walk(item: Any) -> Iterator[dict[str, Any]]:
    if isinstance(item, dict):
        yield item
        for k in ("row", "col"):
            for x in item.get(k) or []:
                yield from _walk(x)


def fact_task(rule: str, seed: int, s: Scene, board: dict[str, Any], learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    hidden: dict[str, Any] = {"wrong": False, "board": board}
    if rng.random() < 0.75:
        m = _mistake(s, board, rng)
        if not m:
            return None
        was, now = m
        text = json.dumps(board, ensure_ascii=False).replace(was, now)
        bad = json.loads(text)
        if text.count(now) != 1 or not lint_board_script(bad)["ok"] or _right(s, bad)[0]:
            return None
        hidden = {"wrong": True, "board": bad, "was": was, "now": now}
    prompt = ("A colleague drew this board. Check it against the text before a learner sees it: every part, arrow, number, place and calculation. Work each one out yourself.\n\n"
              f"## The text\n{_about(s)}\n\n## The board\n{json.dumps(hidden['board'], ensure_ascii=False)}\n\n"
              "The board is either right, or has exactly one mistake. Put the mistake right with the smallest edit. \"old\" is copied exactly from the board and appears there only once, \"new\" takes its place. "
              "If the board is right, give no edit. The spoken lines are not in question, and a shorter way of drawing is not a mistake.\n\n"
              'Return JSON only: {"edits": [{"old": "...", "new": "..."}]}')
    return _make(rule, seed, s, "board_fix_fact", prompt, hidden, learner, ["missed_mistake", "false_alarm", "edit_not_placed"])


# ── a layout that the board refuses ─────────────────────────────────────────

def _spoil(s: Scene, board: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    bad = json.loads(json.dumps(board))
    beats = bad["beats"]
    ops = [o for b in beats for o in b["draw"]]
    fig = next(o for o in ops if o.get("id") == "f")
    lines = [o for o in ops if o.get("formula")]
    how = rng.choice(["unfinished", "no such part", "no such thing", "too long", "off the board", "outside the table"])
    if how == "unfinished" and (more := next((b for b in beats if any(o.get("more") for o in b["draw"])), None)):
        more["draw"] = [o for o in more["draw"] if not o.get("more")]
    elif how == "no such part":
        beats[-1]["draw"].append({rng.choice(["circle", "box"]): "f", "part": rng.choice(["r99c1", "result box", "last step", "the total"])})
    elif how == "no such thing" and lines:
        rng.choice(lines)["at"] = rng.choice(["below:sum", "right-of:table1", "below:drawing", "right-of:fig"])
        beats[-1]["draw"].append({"underline": rng.choice(["sum", "total", "fig"])})
    elif how == "too long":
        beats[-1]["draw"].append({"write": f"{s.title}: this is the whole picture, and every single number in it follows from the ones before it", "id": "end", "at": "bottom"})
    elif how == "off the board":
        for i in range(rng.randint(9, 12)):
            beats[-1]["draw"].append({"write": f"{rng.choice(s.names or ['step'])} once more", "id": f"x{i}", "at": "below:f" if i == 0 else f"below:x{i - 1}", "size": "l"})
    elif how == "outside the table" and s.kind == "grid":
        beats[-1]["draw"].append({"fill": "f", "cells": [[len(fig["grid"]["rows"]) + rng.randint(1, 3), 1, "0"]]})
    else:
        return None
    return bad


def layout_task(rule: str, seed: int, s: Scene, board: dict[str, Any], learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    bad = _spoil(s, board, rng)
    found = lint_board_script(bad) if bad else None
    if not found or found["ok"]:
        return None
    prompt = ("The whiteboard refuses this script. Put it right. The content is correct: keep the drawing, its numbers, the calculations and what is said, and change only what the messages need. Lines that only repeat something may go.\n\n"
              f"## What it is about\n{_about(s)}\n\n## The script\n{json.dumps(bad, ensure_ascii=False)}\n\n## What the board says\n" + "\n".join(f"- {p}" for p in found["problems"][:6]) +
              f"\n\n{SCRIPT_HELP}\n\nReturn the whole script.")
    return _make(rule, seed, s, "board_fix_layout", prompt, {"board": bad}, learner, ["whiteboard_lint_error", "changed_untouched_text"])


# ── a question about one part ───────────────────────────────────────────────

def ask_task(rule: str, seed: int, s: Scene, board: dict[str, Any], learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    if not s.questions:
        return None
    i = rng.randrange(len(s.questions))
    q = s.questions[i]
    if right_answer(s, board, q) is None:
        return None
    if q.get("links"):
        do = "go over exactly the arrows or edges that answer the question (trace), and no others"
    else:
        where = f"cell {q['mark'][0]}" if s.kind == "grid" else "the lane that answers the question"
        do = f"mark {where} with an op that marks nothing else, and write the calculation with its numbers and its result beside the drawing"
    prompt = (f"You are at the whiteboard, and this board is finished.\n\n## What it is about\n{s.facts}\n\n## The board now\n{json.dumps(board, ensure_ascii=False)}\n\n"
              f"The learner asks: \"{q['q']}\"\n\nAnswer on this board with 1 to 4 new beats. The drawing stays where it is, because the question is about it: do not wipe it, erase it or draw it again. In the drawing \"f\", {do}. "
              f"Give only the new beats, with new ids.\n\n{SCRIPT_HELP}\n\n## Learner\n{learner.prompt_block()}")
    return _make(rule, seed, s, "board_ask_part", prompt, {"board": board, "question": i}, learner, ["wrong_target_on_board", "wiped_the_drawing", "work_not_shown"])


Form = Callable[..., "dict[str, Any] | None"]
# form -> most training tasks from one rule
FORMS: dict[str, tuple[Form, int]] = {"draw": (draw_task, 200), "fact": (fact_task, 160), "layout": (layout_task, 60), "ask": (ask_task, 110)}


def picture_tasks(*, seed: int = 42, scale: float = 1.0, heldout_subject: str = "biology", heldout_learner: str = "class_8", rules: list[str] | None = None) -> Iterator[dict[str, Any]]:
    """All tasks, rule by rule. A rule that has no new cases left gives fewer; nothing is repeated."""
    names = rules or sorted(PICTURES)
    free = [f"pict:{n}" for n in sorted(PICTURES) if PICTURES[n].subject != heldout_subject]
    split_of = split_groups(free)
    from qwen_rl.generator.pipeline import _normalize_build_sheet  # here, because pipeline imports the jobs

    for name in names:
        r, split = PICTURES[name], split_of.get(f"pict:{name}", "heldout_subject")
        rng = random.Random(f"{seed}:{name}")
        want = {k: max(1, round(n * scale * (1 if split == "train" else 0.4))) for k, (_, n) in FORMS.items()}
        got: collections.Counter = collections.Counter()
        seen: set[bytes] = set()
        dry = at = 0
        while dry < 400 and any(got[k] < n for k, n in want.items()):
            at += 1
            dry += 1
            made = r.make(random.Random(f"{name}:{at}"))
            if made is None:
                continue
            board = right_board(made)
            if board is None:
                raise AssertionError(f"{name}:{at} has no right board")
            for form, (f, _) in FORMS.items():
                if got[form] >= want[form]:
                    continue
                learner = learner_for(r.subject, r.stage, rng)
                t = f(name, at, made, board, learner, rng)
                if t is None:
                    continue
                shown = learner.prompt_block() in t["prompt"]
                key = hashlib.blake2b((t["job"] + made.facts + made.ask + json.dumps({k: v for k, v in t["hidden"].items() if k != "scene"}, ensure_ascii=False)).encode(), digest_size=16).digest()
                if key in seen or (shown and learner.id == heldout_learner and split == "train"):
                    continue
                seen.add(key)
                got[form] += 1
                dry = 0
                if not shown:
                    t["learner"] = {"id": "not_shown"}
                yield _normalize_build_sheet(t, split="heldout_learner" if shown and learner.id == heldout_learner else split)


def _one_rule(job: tuple[str, str, dict[str, Any]]) -> list[dict[str, Any]]:
    from qwen_rl.generator.jobs.from_depth import depth_tasks

    return list((depth_tasks if job[0] == "deep" else picture_tasks)(rules=[job[1]], **job[2]))


def build_picture_file(out_path: str | Path, *, seed: int = 42, scale: float = 1.0, heldout_subject: str = "biology", heldout_learner: str = "class_8", workers: int = 3, progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Write the task file and return a report on it. The file is the same for any number of workers."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + ".part")
    n: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    ids: set[str] = set()
    how = {"seed": seed, "scale": scale, "heldout_subject": heldout_subject, "heldout_learner": heldout_learner}
    with part.open("w", encoding="utf-8") as f, multiprocessing.get_context("spawn").Pool(workers) as pool:
        for t in (t for ts in pool.imap(_one_rule, [*(("pict", r, how) for r in sorted(PICTURES)), *(("deep", r, how) for r in sorted(DEEP))]) for t in ts):
            if t["id"] in ids:
                raise AssertionError(f"two tasks have the id {t['id']}")
            ids.add(t["id"])
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
            n["by_split"][t["split"]] += 1
            n["rewarded_by"]["a judge, after code found no fault" if needs_judge(t) else "code alone"] += 1
            n["rule_split"][f"{t['group']} {'train' if t['split'] == 'train' else 'unseen'}"] += 1
            if t["split"] == "train":
                n["train_by_job"][t["job"]] += 1
                n["train_by_subject"][t["subject"]] += 1
                n["train_by_rule"][t["group"]] += 1
            if progress and len(ids) % 2000 == 0:
                progress(f"{len(ids)} tasks")
    rules = [k.split(" ")[0] for k in n.pop("rule_split")]
    if len(rules) != len(set(rules)):
        raise AssertionError("a rule is in training and in a test split")
    part.replace(out)
    return {"total_tasks": len(ids), "rules": len(rules), **{k: dict(v.most_common()) for k, v in n.items()}}


__all__ = ["FORMS", "build_picture_file", "picture_tasks", "scene_from"]
