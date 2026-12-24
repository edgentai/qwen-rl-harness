"""Checks for the whiteboard jobs that ask for depth (generator/jobs/from_depth.py).

Code cannot tell a deep explanation from a shallow one. It only stops answers with a fault: a calculation that is not true, a result
without its calculation, a broken layout. What is left goes to the judge, with the topic's own points as its checklist in `rubric`.
`board_derive` is the exception: there the calculation itself is the answer.
"""

from __future__ import annotations

import json
from typing import Any

from qwen_rl.generator.pictures.depth import deep_case
from qwen_rl.rewards.board_read import false_equation, read_board, worked_out
from qwen_rl.rewards.computed_checks import Verdict
from qwen_rl.rewards.picture_checks import _long_line
from qwen_rl.rewards.problem_checks import _beats, _lint

JUDGED = frozenset({"board_deep", "board_why", "board_breaks", "board_myth", "board_deepen"})
JOBS = JUDGED | {"board_derive"}


def check(task: dict[str, Any], data: Any) -> Verdict:
    h = task["hidden"]
    beats, bad = _beats(data, h["lo"], h["hi"])
    if bad:
        return bad
    if _long_line(beats):
        return False, 0.1, "a spoken line is far longer than thirty-five words", ["over_length_limit"]
    old = (h.get("board") or {}).get("beats", [])
    new = read_board(beats)
    if old and new.wiped and task["job"] == "board_derive":
        return False, 0.1, "the board the question is about was wiped", ["wiped_the_drawing"]
    if task["job"] == "board_deep" and not new.figures:
        return False, 0.2, "there is no drawing, only writing", ["no_drawing"]
    if eq := false_equation(new.written):
        return False, 0.4, f"the two sides are not equal: {eq[:80]}", ["wrong_calculation"]
    case, scene = deep_case(h["topic"])
    # a topic of its own asks for its first result only; a scene asks for all of them
    works = {"board_deep": case.works if scene else case.works[:1], "board_derive": case.works[:1]}.get(task["job"], [])
    if any(not worked_out(new.written, v, terms) for v, terms in works):
        return False, 0.5, "a result is not worked out on the board from its numbers", ["work_not_shown"]
    return _lint({**(h.get("board") or {}), "beats": [*old, *beats]} if old else data) or (True, 1.0, "ok", [])


def golden(task: dict[str, Any]) -> str:
    """An answer without a fault. It is not a deep one: only a judge can say that."""
    h, (case, _) = task["hidden"], deep_case(task["hidden"]["topic"])
    beats: list[dict[str, Any]] = []
    if task["job"] == "board_deep":
        beats.append({"say": "These are the two sides of it.", "draw": [{"grid": {"rows": [["given", "wanted"]]}, "id": "z0", "at": "top-left"}]})
    lines = case.lines if task["job"] in ("board_deep", "board_derive") else []
    for i, x in enumerate(lines):
        beats.append({"say": "This line follows from the numbers we have.", "draw": [{"formula": x, "id": f"z{i + 1}", "size": "s", "at": "top-left"}], "board": "new"} if i == 0 and task["job"] == "board_deep"
                     else {"say": "This line follows from the numbers we have.", "draw": [{"formula": x, "id": f"z{i + 1}", "size": "s", "at": f"below:z{i}" if i else "below:s1"}]})
    while len(beats) < h["lo"]:
        beats.append({"say": "And this is the reason for it, said once more in other words.", "draw": []})
    return json.dumps({"title": "Why", "beats": beats[:h["hi"]]}, ensure_ascii=False)


def cheats(task: dict[str, Any]) -> list[str]:
    n = task["hidden"]["lo"]
    said = [{"say": "It simply is like this.", "draw": [{"write": "it is so", "id": f"y{i}", "size": "s"}] if i < 3 else []} for i in range(n)]
    false = [{**b} for b in said]
    false[0] = {"say": "We compute.", "draw": [{"formula": "3 \\times 4 = 13", "id": "y0"}]}
    return [json.dumps({"beats": false}), json.dumps({"beats": said[:1] if n > 1 else []}), *([json.dumps({"beats": said})])]
