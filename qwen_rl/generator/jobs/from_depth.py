"""Whiteboard tasks that ask for the reasons, not only for a correct board (topics in generator/pictures/depth.py).

They were chosen after a test of 50 board lessons, where correct boards were often shallow in the same five ways: a number or a formula
stated without its origin, a step left out, a symbol never explained, no case where the idea stops working, and a learner who could
repeat it but not do it alone. Five jobs need a judge; it gets the topic's points in `rubric`, and the model never sees them.
"""

from __future__ import annotations

import collections
import json
import random
from typing import Any, Callable, Iterator

from qwen_rl.generator.jobs.computed import _task
from qwen_rl.generator.jobs.from_pictures import SCRIPT_HELP
from qwen_rl.generator.learners import LearnerProfile, learner_for
from qwen_rl.generator.pictures import PICTURES
from qwen_rl.generator.pictures.core import Scene, n4
from qwen_rl.generator.pictures.depth import DEEP, Case, Deep, deep_case
from qwen_rl.generator.splits import split_groups
from qwen_rl.rewards.board_check import lint_board_script
from qwen_rl.rewards.picture_checks import right_board

DEPTH = """- Say why each step is right, not only what it is. Where a formula appears, show what it comes from.
- Every number on the board is given in the text or comes from a calculation the learner can see. Every sign is explained before it is used.
- Draw the thing itself where a drawing shows it better than words, and build it up while you explain.
- The board is small: a drawing fills half of it, and beside a drawing or without one there is room for about 5 lines of size m from top to bottom. Put "board": "new" on a beat before it is full.
- Say only what helps. A shorter board that gives the reasons is better than a long one that repeats itself."""

GENERAL = ["Nothing on the board or in the words is false", "Every number and formula is given or comes from something shown; none is simply stated",
           "No step is left out that this learner could not fill in, and no sign is used before it is explained",
           "Afterwards the learner could do it alone with other numbers", "The drawing carries the explanation, and nothing is said only to fill time"]


_SHORT = {"board_why", "board_breaks", "board_myth", "board_deepen"}


def _make(d: Deep, seed: int, job: str, prompt: str, hidden: dict[str, Any], rubric: list[str], learner: LearnerProfile) -> dict[str, Any]:
    group = f"pict:{d.name}" if d.make is None else f"deep:{d.name}"
    points = [f"{'True about this topic; it counts only where the answer needs it' if job in _SHORT else 'Makes clear'}: {p}" for p in d.points]
    t = _task("teaching_chat", job, "whiteboard", group, prompt, {"topic": {"rule": d.name, "seed": seed}, "points": list(d.points), **hidden}, subject=d.subject, learner=learner,
              feedback=["wrong_calculation", "work_not_shown", "whiteboard_lint_error"], kind="mechanism_or_process")
    return {**t, "prompt": prompt, "stage": d.stage, "rubric": [*rubric, *points, *GENERAL], "target_qualities": ["E1", "E2", "E3", "E7"]}


def _end(lo: int, hi: int, learner: LearnerProfile) -> str:
    return f"{DEPTH}\n- Use {lo} to {hi} beats.\n\n{SCRIPT_HELP}\n\n## Learner\n{learner.prompt_block()}"


def _results(c: Case) -> str:
    return f" Work out: {c.question[0].lower() + c.question[1:]}" if c.question else ""


def _quiz(d: Deep, seed: int, rng: random.Random) -> dict[str, Any]:
    """Questions with other numbers: a learner who understood the lesson can answer them."""
    out, seen = [], {n4(deep_case({"rule": d.name, "seed": seed})[0].works[0][0])}
    for _ in range(60):
        try:
            c, _s = deep_case({"rule": d.name, "seed": rng.randint(10_000, 99_999)})
        except ValueError:
            continue
        a = n4(c.works[0][0])
        if a not in seen:
            seen.add(a)
            out.append({"question": f"{c.facts} {c.question} Answer with the number only.", "expected_answer": a, "phase": "pre" if len(out) < 2 else "post"})
        if len(out) == 5:
            return {"pre_quiz": out[:2], "post_quiz": out[2:]}
    return {}


def teach(d: Deep, seed: int, c: Case, s: Scene | None, learner: LearnerProfile, rng: random.Random) -> dict[str, Any]:
    ask = f"The board has to show: {s.ask}" if s else f"The lesson has to work out this case.{_results(c)}"
    first = rng.choice(["Teach this at the whiteboard, in depth.", "Give this learner a full lesson on this at the whiteboard.", "Explain this at the whiteboard so well that the learner needs no second explanation."])
    prompt = f"{first} Afterwards the learner should be able to do it alone with other numbers, and to say why every step is right.\n\n{c.facts}\n\n{ask}\n\n{_end(8, 16, learner)}"
    return _make(d, seed, "board_deep", prompt, {"lo": 8, "hi": 16, **(_quiz(d, seed, rng) if s is None else {})}, [], learner)


def why(d: Deep, seed: int, c: Case, s: Scene | None, learner: LearnerProfile, rng: random.Random) -> dict[str, Any]:
    q = d.whys[seed % len(d.whys)]
    prompt = f"You are teaching this at the whiteboard:\n\n{c.facts}\n\nThe learner can already repeat how it goes, and now asks: \"{q}\"\n\nAnswer at the whiteboard. Give the real reason, and show it on this case.\n\n{_end(3, 8, learner)}"
    return _make(d, seed, "board_why", prompt, {"lo": 3, "hi": 8, "asked": q}, [f"Answers exactly this question with the reason behind it: {q}"], learner)


def breaks(d: Deep, seed: int, c: Case, s: Scene | None, learner: LearnerProfile, rng: random.Random) -> dict[str, Any]:
    prompt = (f"You have just taught this at the whiteboard:\n\n{c.facts}\n\nNow change one thing: {d.breaks}. Show at the whiteboard what happens then, step by step, and why. "
              f"Say which part of the earlier reasoning no longer holds, which part still does, and what one would do instead.\n\n{_end(3, 8, learner)}")
    return _make(d, seed, "board_breaks", prompt, {"lo": 3, "hi": 8, "changed": d.breaks}, [f"Shows correctly what happens when {d.breaks}, and which step of the reasoning this touches", "Says what still holds and what to do instead"], learner)


def myth(d: Deep, seed: int, c: Case, s: Scene | None, learner: LearnerProfile, rng: random.Random) -> dict[str, Any]:
    prompt = (f"The learner has been working on this:\n\n{c.facts}\n\nThe learner says: \"{d.myth}\"\n\nThis is not right. Do not only say so. At the whiteboard, let the learner see with a case or with numbers where the belief leads to a wrong result (choose other numbers if these happen to hide it), "
              f"explain why it sounds right, and put the right idea in its place.\n\n{_end(3, 8, learner)}")
    return _make(d, seed, "board_myth", prompt, {"lo": 3, "hi": 8, "belief": d.myth}, [f"Shows with a case where this belief fails: {d.myth}", "Says why the belief sounds right, and what is true instead"], learner)


def _plain_board(d: Deep, c: Case) -> dict[str, Any] | None:
    """Correct, and nothing but the calculation: what a shallow lesson leaves on the board."""
    beats = [{"say": "This is what we want to know.", "draw": [{"write": d.title, "id": "s0", "size": "s", "at": "top-left"}]}]
    for i, x in enumerate(c.lines[:4]):
        beats.append({"say": "We compute." if i == 0 else "Then this.", "draw": [{"formula": x, "id": f"s{i + 1}", "size": "s", "at": f"below:s{i}"}]})
    b = {"title": d.title, "beats": beats}
    return b if lint_board_script(b)["ok"] else None


def deepen(d: Deep, seed: int, c: Case, s: Scene | None, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    board = right_board(s) if s else _plain_board(d, c)
    if board is None:
        return None
    prompt = (f"A colleague taught this with the board below. Everything on it is correct, but the learner can only repeat it and does not know why any of it is so.\n\n## The topic\n{c.facts}{(' The board had to show: ' + s.ask) if s else ''}\n\n## The board now\n{json.dumps(board, ensure_ascii=False)}\n\n"
              f"Go on from here with 3 to 8 new beats that give what is missing: the reasons. Decide which two or three things matter most to this learner, and point at what is on the board where you explain it. Do not repeat what is there. "
              f"Give only the new beats, with new ids. When there is no more room, start a new board.\n\n{_end(3, 8, learner)}")
    return _make(d, seed, "board_deepen", prompt, {"lo": 3, "hi": 8, "board": board}, ["Adds the reasons that are missing, instead of saying again what is on the board"], learner)


def derive(d: Deep, seed: int, c: Case, s: Scene | None, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    if s or not c.question:
        return None
    v = n4(c.works[0][0])
    board = {"title": d.title, "beats": [{"say": "This is our question.", "draw": [{"write": d.title, "id": "s0", "size": "s", "at": "top-left"}]}, {"say": f"The result is {v}.", "draw": [{"write": f"result: {v}", "id": "s1", "size": "s", "at": "below:s0"}]}]}
    if not lint_board_script(board)["ok"]:
        return None
    prompt = (f"{c.facts}\n\nThe question was: {c.question} This is the board now:\n{json.dumps(board, ensure_ascii=False)}\n\nThe learner points at the result and asks: \"Where does {v} come from?\"\n\n"
              f"Go on with 2 to 6 new beats that work it out from the given numbers, one step after the other, each written as a line with its numbers and its result, such as 3 \\\\times 4 + 5 = 17. Say why each step is done. The board stays; use new ids and give only the new beats.\n\n{SCRIPT_HELP}\n\n## Learner\n{learner.prompt_block()}")
    t = _make(d, seed, "board_derive", prompt, {"lo": 2, "hi": 6, "board": board}, [], learner)
    return {**t, "rubric": ["Correct result, worked out on the board"]}


Form = Callable[..., "dict[str, Any] | None"]
# form -> most training tasks from one topic
FORMS: dict[str, tuple[Form, int]] = {"teach": (teach, 45), "why": (why, 40), "breaks": (breaks, 20), "myth": (myth, 20), "deepen": (deepen, 35), "derive": (derive, 40)}


def depth_tasks(*, seed: int = 42, scale: float = 1.0, heldout_subject: str = "biology", heldout_learner: str = "class_8", rules: list[str] | None = None) -> Iterator[dict[str, Any]]:
    """All tasks, topic by topic. A topic that has a picture rule stays in the split of that rule."""
    from qwen_rl.generator.pipeline import _normalize_build_sheet  # here, because pipeline imports the jobs

    pict = split_groups([f"pict:{n}" for n in sorted(PICTURES) if PICTURES[n].subject != heldout_subject])
    own = split_groups([f"deep:{n}" for n in sorted(DEEP) if DEEP[n].make])
    for name in rules or sorted(DEEP):
        d = DEEP[name]
        split = own[f"deep:{name}"] if d.make else pict.get(f"pict:{name}", "heldout_subject")
        rng = random.Random(f"depth:{seed}:{name}")
        want = {k: max(1, round(n * scale * (1 if split == "train" else 0.4))) for k, (_, n) in FORMS.items()}
        got: collections.Counter = collections.Counter()
        seen: set[tuple[str, str]] = set()
        dry = at = 0
        while dry < 120 and any(got[k] < n for k, n in want.items()):
            at += 1
            dry += 1
            try:
                c, s = deep_case({"rule": name, "seed": at})
            except ValueError:
                continue
            for form, (f, _) in FORMS.items():
                if got[form] >= want[form]:
                    continue
                learner = learner_for(d.subject, d.stage, rng)
                if learner.id == heldout_learner and split == "train":
                    continue
                t = f(d, at, c, s, learner, rng)
                key = (form, c.facts + (t["hidden"].get("asked", "") if t else ""))
                if t is None or key in seen:
                    continue
                seen.add(key)
                got[form] += 1
                dry = 0
                yield _normalize_build_sheet(t, split="heldout_learner" if learner.id == heldout_learner else split)
