"""Every kind of task that can be asked about one problem rule (generator/problems).

A form takes a case (a rule with numbers), a learner and a random generator, and returns a task, or None
when that rule cannot serve that form. Tasks of one rule share the group `prob:<rule>` in every form.
"""

from __future__ import annotations

import json
import math
import random
from typing import Any, Callable

from qwen_rl.generator.jobs.computed import _r, _task
from qwen_rl.generator.learners import LearnerProfile, learner_for
from qwen_rl.generator.problems import RULES, Case, draw
from qwen_rl.generator.problems.build import (
    case_from,
    case_ref,
    clean_board,
    decimals,
    fresh_quiz,
    is_smooth,
    line_text,
    line_tokens,
    numeric_input,
    short,
    student_lines,
)
from qwen_rl.generator.problems.core import free_values, num, py_function

Form = Callable[[Case, LearnerProfile, random.Random], "dict[str, Any] | None"]

BOARD_HELP = (
    'Answer with a FlowBoard script as JSON only: {"title": "...", "beats": [{"say": "...", "draw": [...]}]}\n'
    "- `say` is spoken aloud: at most 35 words, no symbols.\n"
    '- Draw items: {"write": "<at most 60 characters>", "id": "a1", "at": "top-left"} or {"formula": "<one line of TeX>", "id": "a2", "at": "below:a1"}. '
    "`at` is top-left, top-right, middle, bottom, below:<id> or right-of:<id>.\n"
    '- Mark an item with {"circle": "a1"}, {"box": "a1"}, {"underline": "a1"} or {"point": "a1"}.\n'
    '- Before the board gets crowded, put "board": "new" on a beat.')


def _t(case: Case, family: str, job: str, area: str, prompt: str, hidden: dict[str, Any], learner: LearnerProfile, *,
       feedback: list[str], kind: str = "procedure", has_formula: bool = True) -> dict[str, Any]:
    t = _task(family, job, area, case.group, prompt, hidden, subject=case.rule.subject, learner=learner, feedback=feedback, kind=kind)
    return {**t, "prompt": prompt, "stage": case.rule.stage, "has_formula": has_formula}


def _asked(case: Case, key: str) -> str:
    unit = "percent" if case.unit(key) == "%" else case.unit(key)
    return case.label(key) + (f" in {unit}" if unit else "")


def _learner(learner: LearnerProfile) -> str:
    return f"## Learner\n{learner.prompt_block()}"


# ── numbers ─────────────────────────────────────────────────────────────────

_WORK = ["Work it out step by step first.", "Think each step through before you answer.", "Set up the calculation, then carry it out carefully.", "Solve it and check your result once."]
_DIGITS = "Give every number with at least 4 significant digits, without a unit."


def calculate(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any]:
    want = case.answers
    shape = ", ".join(f'"{k}": <{_asked(case, k)}>' for k in want)
    return _t(case, "core_skills", "calculate", "studio_core_joined", f"{case.text}\n\n{rng.choice(_WORK)} {_DIGITS}\n\nReturn JSON only: {{{shape}}}",
              {"expected": want, "tol": 0.0, "rel": 3e-3}, learner, feedback=["wrong_calculation"])


def _other_value(case: Case, key: str, rng: random.Random) -> float | None:
    now = case.vars[case.rule.free]
    xs = [x for x in free_values(case, 60) if x != now and not math.isclose(case.at(x, key), case.values[key], rel_tol=0.02, abs_tol=1e-9)]
    return rng.choice(xs) if xs else None


def what_if(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    key = case.curve_key if case.rule.free else ""
    x = _other_value(case, key, rng) if key else None
    if x is None:
        return None
    before, after = case.values[key], case.at(x, key)
    prompt = (f"{case.open_text}\n\nHere v is {num(case.vars[case.rule.free])} at first and then becomes {num(x)}. Everything else stays the same. "
              f"What happens to the {_asked(case, key)}?\n\n{rng.choice(_WORK)} {_DIGITS}\n\n"
              'Return JSON only: {"before": <value at first>, "after": <new value>, "change": <after minus before>}')
    return _t(case, "core_skills", "what_if", "studio_core_joined", prompt, {"expected": {"before": before, "after": after, "change": after - before}, "tol": 0.0, "rel": 5e-3},
              learner, feedback=["wrong_calculation"])


def solve_backwards(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    key = case.curve_key if case.rule.free else ""
    if not key or not is_smooth(case, key):
        return None
    xs = free_values(case, 200)
    ys = [case.at(x, key) for x in xs]
    x = case.vars[case.rule.free]
    if not (all(a < b for a, b in zip(ys, ys[1:])) or all(a > b for a, b in zip(ys, ys[1:]))) or not x:
        return None
    # A flat stretch would turn the rounding of the given answer into a wrong v.
    h = 0.01 * abs(x)
    try:
        slope = abs(case.at(x + h, key) - case.at(x - h, key)) / 2
    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None
    if slope < 0.001 * abs(ys[xs.index(x)] if x in xs else case.values[key]):
        return None
    prompt = (f"{case.open_text}\n\nThe {_asked(case, key)} turned out to be {num(case.values[key])}. Find v.\n\n{rng.choice(_WORK)} {_DIGITS}\n\n"
              'Return JSON only: {"v": <number>}')
    return _t(case, "core_skills", "solve_backwards", "studio_core_joined", prompt, {"expected": {"v": x}, "tol": 0.0, "rel": 5e-3}, learner, feedback=["wrong_calculation"])


def mark_student_work(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    s = student_lines(case, rng, clean=rng.random() < 0.35)
    if s is None:
        return None
    body = "\n".join(f"{i}. {ln}" for i, ln in enumerate(s["lines"], 1))
    prompt = (f"A student handed in this solution.\n\nProblem: {case.text}\n\nStudent's work:\n{body}\n\n"
              "It is either right, or has exactly one mistake. Later lines may be wrong only because they use the wrong value. Rounding to 4 digits is not a mistake.\n"
              "Name the line where the mistake is made, and the value that line should have.\n\n"
              'Return JSON only: {"wrong_line": <line number, or 0 if the work is right>, "right_value": <number, or null>, "what_went_wrong": "<one kind sentence to the student, or empty>"}')
    return _t(case, "core_skills", "mark_student_work", "studio_core_joined", prompt, {"wrong_line": s["wrong"], "right_value": s["right_value"]}, learner,
              feedback=["missed_mistake", "false_alarm"], kind="misconception")


# ── the whiteboard ──────────────────────────────────────────────────────────

_BOARD_OPEN = ["You are a tutor at a whiteboard. Work this problem out on the board, one step per beat, with every intermediate result written down.",
               "A student brings you this problem. Solve it on the whiteboard while you talk, one step per beat, and write down each result.",
               "Teach this problem at the board: say what each step is for, and write the step with its result."]


def board_worked(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any]:
    must = sorted({_r(v) for v in [*case.answers.values(), *[ln[2] for ln in case.lines[-2:]]]})
    prompt = (f"{rng.choice(_BOARD_OPEN)}\n\nProblem: {case.text}\n\nWrite results with at least three significant digits. Use 3 to 9 beats, each with 1 to 3 draw items.\n\n{BOARD_HELP}\n\n{_learner(learner)}")
    return _t(case, "teaching_chat", "board_worked", "whiteboard", prompt, {"must_write": must, "tol": 1e-9, "rel": 6e-3, "case": case_ref(case)}, learner,
              feedback=["whiteboard_lint_error", "wrong_calculation", "unsayable_narration_symbols"])


def board_mark_step(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    s = student_lines(case, rng, clean=rng.random() < 0.3)
    if s is None or any(len(ln) > 60 for ln in s["lines"]):
        return None
    items = [{"write": ln, "id": f"s{i}", "at": "top-left" if i == 1 else f"below:s{i - 1}"} for i, ln in enumerate(s["lines"], 1)]
    if len(items) > 6:
        return None
    prompt = (f"A student wrote this solution on the board. Correct it like a tutor who stands next to them.\n\nProblem: {case.text}\n\n"
              f"On the board now (ids s1 to s{len(items)}):\n" + "\n".join(f"- {it['id']}: {it['write']}" for it in items) + "\n\n"
              "Continue the board with 1 to 4 beats. If a line is wrong, mark only the first wrong line (circle, box or underline), and write the value it should have. "
              "Lines that are wrong only because they use that value are not marked. If the work is right, mark nothing and say so.\n\n"
              f"{BOARD_HELP}\n- Use new ids. The student's lines stay on the board, on the left.\n\n{_learner(learner)}")
    return _t(case, "teaching_chat", "board_mark_step", "whiteboard", prompt,
              {"board": items, "wrong_id": f"s{s['wrong']}" if s["wrong"] else "", "right_value": s["right_value"]}, learner,
              feedback=["missed_mistake", "false_alarm", "whiteboard_lint_error"], kind="misconception")


def board_repair(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    """A good board with one planted fault. The caller lints the broken script and keeps it only if it really fails."""
    good = clean_board(case)
    bad = json.loads(json.dumps(good))
    beats = bad["beats"]
    fault = rng.choice(["mark_missing", "place_missing", "too_long", "symbols"])
    i = rng.randrange(1, len(beats))
    item = beats[i]["draw"][0]
    if fault == "mark_missing":
        beats[i]["draw"].append({rng.choice(["circle", "box", "underline"]): f"a{len(beats) + rng.randint(1, 4)}"})
        message = "the board refused it: something is marked that is not on the board"
    elif fault == "place_missing":
        item["at"] = f"below:step{rng.randint(1, 9)}"
        message = "the board refused it: something is placed next to an item that does not exist"
    elif fault == "too_long":
        item["write"] = f"{item['write']}, which is the {case.lines[i - 1][0]} that we need for the next step of this problem"
        message = "the board refused it: a line is too long to write"
    else:
        beats[i]["say"] = f"Now {case.lines[i - 1][0]} = {short(case.lines[i - 1][2])} => next step."
        message = "the voice cannot read one of the spoken lines"
    prompt = (f"This whiteboard script has one fault: {message}.\n\n```json\n{json.dumps(bad, ensure_ascii=False)}\n```\n\n"
              "Repair it. Change only what the fault needs: every number on the board stays, and so do the beats and their order.\n\n" + BOARD_HELP)
    return _t(case, "teaching_chat", "board_repair", "whiteboard", prompt, {"case": case_ref(case), "beats": len(beats), "fault": fault, "broken": bad}, learner,
              feedback=["board_needed_repair", "whiteboard_lint_error"])


def board_point(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    if len(case.lines) < 3:
        return None
    rows = [line_text(*ln, limit=60) for ln in case.lines]
    i = rng.randrange(len(rows))
    v = short(case.lines[i][2])
    if sum(short(ln[2]) == v for ln in case.lines) > 1:
        return None
    later = any(v in rows[j] for j in range(i + 1, len(rows)))
    ask = rng.choice(["Sorry, where did the {v} come from?", "Wait, how did you get {v}?", "Can you go back to the place where you worked out {v}?"]).format(v=v)
    ids = rng.sample([f"b{k}" for k in range(1, 30)], len(rows))
    prompt = (f"You are explaining at a whiteboard.\n\nProblem: {case.text}\n\nOn the board:\n" + "\n".join(f"- {d}: {r}" for d, r in zip(ids, rows)) +
              f"\n\nThe student asks: \"{ask}\"\n\nWhich item do you point at while you answer? Choose the one where the number is worked out, not one that only uses it.\n\n"
              'Return JSON only: {"point": "<id>"}')
    return _t(case, "teaching_chat", "board_point", "whiteboard", prompt, {"point": ids[i], "used_later": later}, learner, feedback=["wrong_target_on_board"])


def board_graph(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    key = case.curve_key if case.rule.free else ""
    if not key or not is_smooth(case, key):
        return None
    xs = free_values(case, 200)
    ys = [case.at(x, key) for x in xs]
    if max(abs(y) for y in ys) > 1e6 or max(ys) - min(ys) < 1e-3:
        return None
    x0 = case.vars[case.rule.free]
    prompt = (f"You are a tutor at a whiteboard. Show with a graph how the {_asked(case, key)} depends on v.\n\nSituation: {case.open_text}\n\n"
              f"Draw v from {num(xs[0])} to {num(xs[-1])} on the x axis and the {case.label(key)} on the y axis. Draw the curve over that whole range, and mark the point for v = {num(x0)} with its value. "
              "Use 2 to 5 beats: say what the axes mean, how the curve moves and why.\n\n" + BOARD_HELP +
              '\n- Graph: {"plot": {"x": {"label": "v", "min": 0, "max": 10}, "y": {"label": "...", "min": 0, "max": 50}, "curves": [{"points": [[0, 1], [2, 5], ...]}], '
              '"points": [{"x": 2, "y": 5, "label": "5"}]}, "id": "g1", "at": "middle"}. A curve has at least 8 points, or "fn": "2*x^2+1" instead (+ - * / ^ and sin cos exp log sqrt of x).\n'
              '- Later beats may add to it: {"plot_add": "g1", "points": [...]}\n\n' + _learner(learner))
    return _t(case, "teaching_chat", "board_graph", "whiteboard", prompt, {"case": case_ref(case), "key": key, "x_range": [xs[0], xs[-1]], "y_range": [min(ys), max(ys)], "x0": x0}, learner,
              feedback=["wrong_graph", "whiteboard_lint_error"], kind="data_table_or_chart")


def board_continue(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    key = case.curve_key if case.rule.free else ""
    x = _other_value(case, key, rng) if key else None
    if x is None or len(case.lines) > 5:
        return None
    board = clean_board(case)
    if abs(case.at(x, key)) < 1e-3 or any(abs(case.at(x, key) - ln[2]) <= 0.01 * abs(ln[2]) for ln in case.lines) or not any(k == key for k, *_ in case.rule.steps if k not in case.rule.given):
        return None  # already on the board, too small to write, or never a line of it
    prompt = (f"You just worked this out on the whiteboard.\n\nProblem: {case.text}\n\n```json\n{json.dumps(board, ensure_ascii=False)}\n```\n\n"
              f"The student asks: \"And in \u2018{case.open_text}\u2019, what if v were {num(x)} instead of {num(case.vars[case.rule.free])}?\"\n\n"
              "Continue on the board with 2 to 5 more beats. Show what changes and write the new result with at least three significant digits. Say why it moved that way. Give only the new beats, with new ids.\n\n"
              f"{BOARD_HELP}\n\n{_learner(learner)}")
    return _t(case, "teaching_chat", "board_continue", "whiteboard", prompt, {"case": case_ref(case), "must_write": [_r(case.at(x, key))], "tol": 1e-9, "rel": 6e-3, "new": x}, learner,
              feedback=["wrong_calculation", "whiteboard_lint_error"])


# ── widgets ─────────────────────────────────────────────────────────────────

def _usable_values(case: Case, key: str, rng: random.Random, n: int) -> list[float] | None:
    xs = free_values(case, 200)
    if len(xs) < 4:
        return None
    pick = rng.sample(xs, min(n, len(xs)))
    ys = [case.at(x, key) for x in pick]
    return pick if len({round(y, 3) for y in ys}) >= 3 and max(map(abs, ys)) >= 0.05 else None


def _function_text(case: Case, key: str) -> str:
    return f"{case.open_text}\nThe input is v. The result is the {_asked(case, key)}."


def _widget_base(case: Case, rng: random.Random, n: int = 5) -> tuple[str, list[float], int] | None:
    key = case.curve_key if case.rule.free and case.rule.js else ""
    xs = _usable_values(case, key, rng, n) if key else None
    return (key, xs, decimals([case.at(x, key) for x in xs])) if xs else None


def widget_function(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    base = _widget_base(case, rng)
    if not base:
        return None
    key, xs, _ = base
    prompt = (f"A teaching widget has one input v and shows one number. Write only its calculation.\n\n{_function_text(case, key)}\n\nDo not round the result.\n\n"
              'Return JSON only: {"python_code": "def value(v):\\n    ..."}')
    return _t(case, "widget", "widget_function", "widgets", prompt, {"fn_name": "value", "cases": [[x, case.at(x, key)] for x in xs], "rel": 1e-3, "case": case_ref(case)}, learner, feedback=["wrong_calculation"])


def widget_fix_function(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    base = _widget_base(case, rng)
    if not base or not case.rule.trap[0] or base[0] != case.trap_key:
        return None
    key, xs, _ = base
    code = py_function(case, wrong=True)
    ns: dict[str, Any] = {}
    exec(code, ns)  # noqa: S102 - code written by this repository from its own rule
    try:
        if not any(abs(ns["value"](x) - case.at(x, key)) > 0.01 * abs(case.at(x, key)) for x in xs):
            return None
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    code = "\n".join(ln.split("  #")[0] for ln in code.splitlines())
    prompt = (f"This function belongs to a teaching widget. It runs without an error but gives wrong results.\n\n{_function_text(case, key)}\n\n```python\n{code}\n```\n\n"
              'Fix it. Do not round the result. Return JSON only: {"python_code": "def value(v):\\n    ...", "bug": "<one sentence>"}')
    return _t(case, "widget", "widget_fix_function", "widgets", prompt, {"fn_name": "value", "cases": [[x, case.at(x, key)] for x in xs], "rel": 1e-3, "buggy": code, "case": case_ref(case)}, learner,
              feedback=["wrong_calculation"], kind="misconception")


_WIDGET_END = ("- Every element id starts with `w0-`. No outside scripts, fonts or images.\n- `explanation` is spoken aloud: plain sentences, no symbols.\n")
_WIDGET_JSON = 'Return JSON only: {"heading": "...", "html": "...", "css": "...", "script": "...", "explanation": "..."}'


def _live(case: Case, learner: LearnerProfile, job: str, what: str, parts: str, hidden: dict[str, Any]) -> dict[str, Any]:
    prompt = (f"{what}\n\nFixed parts, so that it can be checked in a browser:\n{parts}{_WIDGET_END}\n{_learner(learner)}\n\n{_WIDGET_JSON}")
    return _t(case, "widget", job, "widgets", prompt, {"case": case_ref(case), **hidden}, learner, feedback=["broken_widget_contract", "wrong_calculation"])


def widget_live(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    base = _widget_base(case, rng, 4)
    if not base:
        return None
    key, xs, dec = base
    x0, f = xs[-1], case.rule.free
    runs = [{"name": f"v={num(x)}", "do": [["set", "w0-in", num(x)]], "expect": {"w0-out": case.at(x, key)}} for x in xs[:-1]]
    runs += [{"name": "after reset", "do": [["click", "w0-reset"]], "expect": {"w0-out": case.at(x0, key)}}]
    runs = [{"name": "when the page opens", "do": [], "expect": {"w0-out": case.at(x0, key)}}, *runs]
    parts = (f"- `#w0-in` is the control for v: {numeric_input(case, f, 'w0-in', x0)[1]}, starting at {num(x0)}.\n"
             f"- `#w0-out` contains the result and no other number, rounded to {dec} decimals. It is right as soon as the page opens and after every `input` event.\n"
             f"- `#w0-reset` is a button that puts v back to {num(x0)}.\n")
    return _live(case, learner, "widget_live", f"Build a small interactive widget for the learner below.\n\n{_function_text(case, key)}", parts,
                 {"kind": "single", "names": [f], "start": [x0], "decimals": dec, "runs": runs})


def widget_two_inputs(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    r = case.rule
    others = [k for k, s in r.vars.items() if k != r.free and k in case.vars and isinstance(case.vars[k], (int, float)) and "{" + k + "}" in r.text and not (isinstance(s, list) and isinstance(s[0], (tuple, str)))]
    if not r.free or not r.js or not others or not case.curve_key:
        return None
    key, g = case.curve_key, rng.choice(others)
    pairs: list[tuple[float, float, float]] = []
    for _ in range(60):
        c = draw(r, rng)
        x, w = c.vars[r.free], c.vars[g]
        try:
            y = case_from(case_ref(case), **{r.free: x, g: w}).values[key]
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            continue
        from qwen_rl.generator.problems.core import _eval
        if (not r.where or _eval(r.where, {**case.vars, r.free: x, g: w})) and abs(y) < 1e9:
            pairs.append((x, w, y))
    pairs = pairs[:4]
    if len(pairs) < 4 or len({round(p[2], 3) for p in pairs}) < 3 or max(abs(p[2]) for p in pairs) < 0.05 or len({p[1] for p in pairs}) < 2:
        return None
    from qwen_rl.generator.problems.core import _fill
    text = _fill(r.text, {**case.vars, **case.values, r.free: "v", g: "w"})
    dec, (x0, w0, y0) = decimals([p[2] for p in pairs]), pairs[-1]
    runs = [{"name": "when the page opens", "do": [], "expect": {"w0-out": y0}}]
    runs += [{"name": f"v={num(x)}, w={num(w)}", "do": [["set", "w0-in1", num(x)], ["set", "w0-in2", num(w)]], "expect": {"w0-out": y}} for x, w, y in pairs[:-1]]
    runs += [{"name": "after reset", "do": [["click", "w0-reset"]], "expect": {"w0-out": y0}}]
    parts = (f"- `#w0-in1` is the control for v: {numeric_input(case, r.free, 'x', x0)[1]}, starting at {num(x0)}.\n- `#w0-in2` is the control for w: {numeric_input(case, g, 'x', w0)[1]}, starting at {num(w0)}.\n"
             f"- `#w0-out` contains the result and no other number, rounded to {dec} decimals, right when the page opens and after every `input` event of either control.\n"
             "- `#w0-reset` is a button that puts both back.\n")
    return _live(case, learner, "widget_two_inputs", f"Build a small widget with two controls for the learner below, so that they can see how both quantities act together.\n\n{text}\nThe inputs are v and w. The result is the {_asked(case, key)}.",
                 parts, {"kind": "two", "names": [r.free, g], "start": [x0, w0], "decimals": dec, "runs": runs})


def widget_stepper(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    n, vals = len(case.lines), [ln[2] for ln in case.lines]
    if not 3 <= n <= 8 or max(map(abs, vals)) > 1e9:
        return None
    dec = decimals(vals)
    if any(v and abs(v) < 10 ** -dec for v in vals):
        return None
    runs = [{"name": f"step {i}", "do": [["click", "w0-next"]], "expect": {"w0-step": i, "w0-out": v}} for i, v in enumerate(vals, 1)]
    runs += [{"name": "next after the last step", "do": [["click", "w0-next"]], "expect": {"w0-step": n, "w0-out": vals[-1]}},
             {"name": "reset, then next", "do": [["click", "w0-reset"], ["click", "w0-next"]], "expect": {"w0-step": 1, "w0-out": vals[0]}}]
    parts = (f"- `#w0-next` is a button that shows the next of the {n} steps. After the last step it stays there.\n- `#w0-step` contains the number of the step shown, and no other number: 0 at the start.\n"
             f"- `#w0-out` contains the result of that step and no other number, rounded to {dec} decimals.\n- `#w0-reset` is a button that goes back to the start.\n- The words and the calculation of each step go into other elements.\n")
    steps = "\n".join(f"{i}. {ln[0]}" + (f" ({ln[3]})" if ln[3] else "") for i, ln in enumerate(case.lines, 1))
    return _live(case, learner, "widget_stepper", f"Build a widget that shows the solution of this problem one step at a time, for the learner below.\n\n{case.text}\n\nThe steps:\n{steps}", parts,
                 {"kind": "stepper", "names": [], "start": [], "decimals": dec, "runs": runs})


def widget_compare(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    r = case.rule
    base = _widget_base(case, rng, 3) if r.trap[0] else None
    if not base or base[0] != case.trap_key:
        return None
    key, xs, dec = base
    from qwen_rl.generator.problems.core import _eval, solve

    def wrong(x: float) -> float:
        return float(_eval(r.trap[0], solve(r, {**case.vars, r.free: x})))

    try:
        ws = [wrong(x) for x in xs]
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    if any(abs(w) > 1e9 for w in ws) or not any(abs(w - case.at(x, key)) > 10 ** -dec * 5 for w, x in zip(ws, xs)):
        return None
    x0 = xs[-1]
    runs = [{"name": "when the page opens", "do": [], "expect": {"w0-out": case.at(x0, key), "w0-wrong": ws[-1]}}]
    runs += [{"name": f"v={num(x)}", "do": [["set", "w0-in", num(x)]], "expect": {"w0-out": case.at(x, key), "w0-wrong": w}} for x, w in zip(xs[:-1], ws)]
    parts = (f"- `#w0-in` is the control for v: {numeric_input(case, r.free, 'x', x0)[1]}, starting at {num(x0)}.\n- `#w0-out` contains the right result and `#w0-wrong` what the mistake gives, each with no other number and rounded to {dec} decimals. "
             "Both are right when the page opens and after every `input` event.\n- `#w0-reset` is a button that puts v back.\n")
    return _live(case, learner, "widget_compare", f"Many learners make this mistake: someone {r.trap[1]}. Build a widget that shows the right result next to the result of that mistake, for the learner below.\n\n{_function_text(case, key)}",
                 parts, {"kind": "compare", "names": [r.free], "start": [x0], "decimals": dec, "runs": runs})


def widget_write_test(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    base = _widget_base(case, rng, 4)
    if not base or not case.rule.trap[0] or base[0] != case.trap_key:
        return None
    key, xs, dec = base
    x0, f = xs[-1], case.rule.free
    prompt = (f"Write the test for this widget.\n\n{_function_text(case, key)}\n\nPage: `#w0-in` is {numeric_input(case, f, 'x', x0)[1]}, for v, and starts at {num(x0)}. `#w0-out` shows the result with {dec} decimals "
              "and updates on every `input` event. `#w0-reset` puts v back.\n\n"
              "The test is the body of an async JavaScript function that receives `doc` and `win`. It returns null when the widget is right, or a sentence saying what is wrong. "
              "It must catch a widget that never updates and one that calculates with a common mistake. Work out the right values yourself. Never take them from the page.\n\n"
              'Return JSON only: {"test": "<function body>"}')
    return _t(case, "widget", "widget_write_test", "widgets", prompt, {"case": case_ref(case), "start": x0, "decimals": dec, "try": xs[:-1]}, learner, feedback=["broken_widget_contract"])


# ── speech ──────────────────────────────────────────────────────────────────

def speak_line(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    good = []
    for ln in case.lines:
        text = line_text(*ln)
        middle = text.split(" = ")
        tokens = line_tokens(middle[1], short(ln[2])) if len(middle) == 3 else None
        if tokens and 4 <= len(tokens) <= 12:
            good.append((text, tokens))
    if not good:
        return None
    text, tokens = rng.choice(good)
    prompt = (f"A lesson is read aloud by a speech engine. Write this line the way a teacher says it, in the order it is written.\n\n{text}\n\n"
              "- Only words: no digits, no signs, no abbreviations. Units in full.\n- Say every number and every operation exactly once. A decimal is said digit by digit after the word point.\n\n"
              'Return JSON only: {"spoken": "..."}')
    return _t(case, "narration", "speak_line", "html_narration", prompt, {"tokens": tokens}, learner, feedback=["unsayable_narration_symbols", "wrong_spoken_number"])


# ── films ───────────────────────────────────────────────────────────────────

def _nice_range(lo: float, hi: float) -> tuple[float, float]:
    span = hi - lo or 1.0
    step = 10 ** math.floor(math.log10(span))
    return _r(math.floor(lo / step) * step), _r(math.ceil(hi / step) * step)


def manim_curve(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    key = case.curve_key if case.rule.free else ""
    if not key or not is_smooth(case, key):
        return None
    xs = free_values(case, 200)
    ys = [case.at(x, key) for x in xs]
    if max(map(abs, ys)) > 1e5:
        return None
    (xa, xb), (ya, yb) = _nice_range(xs[0], xs[-1]), _nice_range(min(ys), max(ys))
    x0, x1 = rng.sample(xs, 2)
    if abs(case.at(x1, key) - case.at(x0, key)) < 0.1 * (yb - ya) or abs(x1 - x0) < 0.1 * (xb - xa):
        return None
    prompt = (f"Write one Manim (Community edition) beat that shows how the {_asked(case, key)} changes with v.\n\nSituation: {case.open_text}\n\n"
              f"Draw the curve and move a dot along it from v = {num(x0)} to v = {num(x1)}.\n\n"
              "Write only the Python lines that go inside `construct(self)`: no imports, no class, no text around them.\n"
              f"- Call the axes `axes`, with x from {num(xa)} to {num(xb)} and y from {num(ya)} to {num(yb)}. Call the moving dot `dot`.\n"
              f"- The dot stays on the curve, moves with `self.play(...)`, and ends at v = {num(x1)}.\n"
              "- Do not use LaTeX (`MathTex`, `Tex`, axis numbers). `Text` is fine.")
    return _t(case, "film_code", "manim_dot", "films", prompt, {"end": [x1, case.at(x1, key)], "tol": [0.015 * (xb - xa), 0.015 * (yb - ya)], "case": case_ref(case)}, learner,
              feedback=["invalid_manim_code", "static_beat"])


def manim_bars(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    key = case.curve_key if case.rule.free else ""
    xs = free_values(case, 200) if key else []
    if len(xs) < 4:
        return None
    pick = sorted(rng.sample(xs, 4))
    ys = [case.at(x, key) for x in pick]
    if min(ys) <= 0 or max(ys) / min(ys) > 15 or max(ys) / min(ys) < 1.3:
        return None
    prompt = (f"Write one Manim (Community edition) beat with four bars that compare the {_asked(case, key)} for v = {', '.join(num(x) for x in pick)}.\n\nSituation: {case.open_text}\n\n"
              "Write only the Python lines that go inside `construct(self)`: no imports, no class, no text around them.\n"
              "- `bars` is a VGroup of four `Rectangle` objects, from left to right in the order given.\n- They stand on one line, and their heights are in the same ratio as the values. The tallest is between 2 and 5 units high.\n"
              "- They appear with `self.play(...)` and stay on the screen.\n- Do not use LaTeX (`MathTex`, `Tex`). `Text` is fine.")
    return _t(case, "film_code", "manim_bars", "films", prompt, {"values": ys}, learner, feedback=["invalid_manim_code", "wrong_graph"], kind="data_table_or_chart")


# ── teaching: scored by a simulated student or the calibrated judge ─────────

def _prose(case: Case, learner: LearnerProfile, rng: random.Random, job: str, family: str, area: str, prompt: str, *, lo: int, hi: int, spoken: bool = False,
           needs: list[float] | None = None, hides: list[float] | None = None, kind: str = "procedure") -> dict[str, Any] | None:
    quiz = fresh_quiz(case, rng, 5)
    if len(quiz) < 5:
        return None
    hidden = {"lo": lo, "hi": hi, "spoken": spoken, "needs": needs or [], "hides": hides or [], "pre_quiz": quiz[:2], "post_quiz": quiz[2:]}
    return _t(case, family, job, area, f"{prompt}\n\nLength: {lo} to {hi} words.\n\n{_learner(learner)}", hidden, learner, feedback=["wrong_calculation", "over_length_limit"], kind=kind)


def teach_problem(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    ask = rng.choice(["Teach this learner how to solve problems of this kind, using this one as the example. Say why each step is taken, not only what is done.",
                      "Explain this problem so that the learner can solve the next one alone. Give the reason behind every step.",
                      "Work through this problem with the learner. Start from what they already know, and make clear why the method works."])
    return _prose(case, learner, rng, "teach_problem", "explanation", "explanation", f"{ask}\n\nProblem: {case.text}", lo=120, hi=420, needs=[case.values[case.rule.ask[-1]]])


def explain_wrong_idea(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    if case.trap_value is None:
        return None
    key = case.trap_key
    prompt = (f"A learner answered this problem and got the wrong result.\n\nProblem: {case.text}\nTheir {case.label(key)}: {short(case.trap_value)}\nWhat they did: the learner {case.rule.trap[1]}.\n\n"
              "Write to the learner. Say what is reasonable about their idea, show with these numbers where it breaks, and lead them to the right result.")
    return _prose(case, learner, rng, "explain_wrong_idea", "explanation", "explanation", prompt, lo=90, hi=320, needs=[case.values[key]], kind="misconception")


def why_this_step(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    rows = [(i, line_text(*ln)) for i, ln in enumerate(case.lines) if ln[1]]
    if len(rows) < 2:
        return None
    i, row = rng.choice(rows)
    prompt = (f"A learner follows the arithmetic below but asks why step {i + 1} is done at all.\n\nProblem: {case.text}\n\n" + "\n".join(f"{j}. {line_text(*ln)}" for j, ln in enumerate(case.lines, 1)) +
              f"\n\nExplain the reason for step {i + 1} ({case.lines[i][0]}): what it stands for in this situation, and what would go wrong without it.")
    return _prose(case, learner, rng, "why_this_step", "explanation", "explanation", prompt, lo=70, hi=260)


def hint_ladder(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    if len(case.lines) < 2:
        return None
    prompt = (f"A learner is stuck on this problem.\n\nProblem: {case.text}\n\nWrite three hints, one per line, starting with \"1.\", \"2.\" and \"3.\". The first only points at the right idea, the second names the first step, "
              "the third nearly gets them there. Never state the final answer.")
    return _prose(case, learner, rng, "hint_ladder", "explanation", "explanation", prompt, lo=40, hi=170, hides=list(case.answers.values()))


def voice_reply(case: Case, learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    ask = rng.choice(["I got lost, can you just tell me how to do this one?", "Why does this even work?", "Can you explain it once more, but simpler?", "What should I look at first here?"])
    prompt = (f"You are the tutor in a voice call. The learner has this problem in front of them and says: \"{ask}\"\n\nProblem: {case.text}\n\n"
              "Reply as you would speak. No symbols, no lists, no headings, and numbers that are easy to hear. End with one short question that checks whether they followed.")
    return _prose(case, learner, rng, "voice_reply", "teaching_chat", "html_narration", prompt, lo=50, hi=170, spoken=True)


# job -> (form, share of the area it belongs to)
EXACT_FORMS: dict[str, dict[str, Form]] = {
    "studio_core_joined": {"calculate": calculate, "what_if": what_if, "solve_backwards": solve_backwards, "mark_student_work": mark_student_work},
    "whiteboard": {"board_worked": board_worked, "board_mark_step": board_mark_step, "board_graph": board_graph, "board_continue": board_continue, "board_repair": board_repair, "board_point": board_point},
    "widgets": {"widget_live": widget_live, "widget_two_inputs": widget_two_inputs, "widget_stepper": widget_stepper, "widget_compare": widget_compare,
                "widget_function": widget_function, "widget_fix_function": widget_fix_function, "widget_write_test": widget_write_test},
    "html_narration": {"speak_line": speak_line},
    "films": {"manim_dot": manim_curve, "manim_bars": manim_bars},
}
GATED_FORMS: dict[str, dict[str, Form]] = {
    "explanation": {"teach_problem": teach_problem, "explain_wrong_idea": explain_wrong_idea, "why_this_step": why_this_step, "hint_ladder": hint_ladder},
    "html_narration": {"voice_reply": voice_reply},
}


def problem_tasks(forms: dict[str, Form], rng: random.Random, *, limit: int) -> list[dict[str, Any]]:
    """`limit` tasks: forms in turn, and within a form subjects and rules in turn, so no rule fills a job."""
    by_subject: dict[str, list[str]] = {}
    for r in RULES.values():
        by_subject.setdefault(r.subject, []).append(r.name)
    out: list[dict[str, Any]] = []
    names = list(forms)
    misses = 0
    i = rng.randrange(1000)
    while len(out) < limit and misses < 60 * len(names) + 5 * limit:
        form = forms[names[i % len(names)]]
        i += 1
        rule = RULES[rng.choice(by_subject[rng.choice(sorted(by_subject))])]
        t = form(draw(rule, rng), learner_for(rule.subject, rule.stage, rng), rng)
        if t is None:
            misses += 1
            i -= rng.random() < 0.8  # try the same form with another rule, mostly
            continue
        out.append(t)
    return out
