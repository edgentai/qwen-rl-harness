"""Checks for the jobs in generator/jobs/from_problems.py. Each one recomputes, lays out or runs the answer."""

from __future__ import annotations

import json
import re
from typing import Any

from qwen_rl.generator.problems.build import (
    SPOKEN_OPS,
    case_from,
    clean_board,
    line_text,
    parse_spoken_numbers,
    short,
    speak_tokens,
    widget_page,
)
from qwen_rl.generator.problems.core import free_values, num, py_function
from qwen_rl.rewards.board_check import lint_board_script
from qwen_rl.rewards.computed_checks import _UNSAYABLE, Verdict, _bad_json, _num, _numbers
from qwen_rl.rewards.derivation_check import safe_eval_math
from qwen_rl.rewards.trust import MissingToolError
from qwen_rl.rewards.widget_check import run_widget_page, static_widget_check

MARKS = ("circle", "box", "underline")


def close(got: float | None, want: float, rel: float) -> bool:
    """Equal up to rounding. A whole number must be that whole number."""
    if got is None:
        return False
    tol = max(rel * abs(want), 1e-9 if want else 5e-4)
    return abs(got - want) <= (min(tol, 0.4) if want == int(want) else tol)


def check_mark_student_work(h: dict[str, Any], data: Any) -> Verdict:
    if not isinstance(data, dict):
        return _bad_json()
    line = _num(data.get("wrong_line"))
    if line != h["wrong_line"]:
        return False, 0.0, f"named line {line}, the wrong line is {h['wrong_line']}", ["missed_mistake" if h["wrong_line"] else "false_alarm"]
    if not line:
        return True, 1.0, "ok", []
    ok = close(_num(data.get("right_value")), h["right_value"], 6e-3)
    return ok, 1.0 if ok else 0.4, "ok" if ok else "right line, wrong value", [] if ok else ["wrong_calculation"]


# ── the whiteboard ──────────────────────────────────────────────────────────

def _beats(data: Any, lo: int, hi: int) -> tuple[list[dict[str, Any]], Verdict | None]:
    beats = data.get("beats") if isinstance(data, dict) else None
    if not isinstance(beats, list) or not all(isinstance(b, dict) for b in beats):
        return [], _bad_json()
    if not lo <= len(beats) <= hi:
        return [], (False, 0.1, f"{len(beats)} beats (want {lo} to {hi})", ["whiteboard_lint_error"])
    if any(_UNSAYABLE.search(str(b.get("say") or "")) or not str(b.get("say") or "").strip() for b in beats):
        return [], (False, 0.1, "a spoken line is empty or contains symbols", ["unsayable_narration_symbols"])
    return beats, None


def _lint(script: dict[str, Any]) -> Verdict | None:
    lint = lint_board_script(script)
    if not lint["ran"]:
        raise MissingToolError("whiteboard linter: " + "; ".join(lint["problems"][:1]))
    return None if lint["ok"] else (False, 0.2, "; ".join(lint["problems"][:3]), ["whiteboard_lint_error", "board_needed_repair"])


def _items(beats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [d for b in beats for d in (b.get("draw") or []) if isinstance(d, dict)]


def _written(beats: list[dict[str, Any]]) -> list[str]:
    return [str(d.get("write") or d.get("formula") or "") for d in _items(beats)]


def _shows(texts: list[str], want: float, rel: float) -> bool:
    """The number is written, and not hidden in a list of guesses."""
    return any(close(n, want, rel) for t in texts if len(_numbers(t)) <= 8 for n in _numbers(t))


def check_board_mark_step(h: dict[str, Any], data: Any) -> Verdict:
    beats, bad = _beats(data, 1, 4)
    if bad:
        return bad
    theirs = {it["id"] for it in h["board"]}
    marked = {str(d[m]) for d in _items(beats) for m in MARKS if d.get(m)} & theirs
    want = {h["wrong_id"]} if h["wrong_id"] else set()
    if marked != want:
        return False, 0.1, f"marked {sorted(marked) or 'nothing'}, the first wrong line is {h['wrong_id'] or 'none'}", ["missed_mistake" if want else "false_alarm"]
    if any(d.get("erase") for d in _items(beats)):
        return False, 0.1, "the student's work was erased", ["changed_untouched_text"]
    if bad := _lint({"title": "Correction", "beats": [{"say": "Here is the work on the board.", "draw": h["board"]}, *beats]}):
        return bad
    ok = not want or _shows(_written(beats), h["right_value"], 6e-3)
    return ok, 1.0 if ok else 0.5, "ok" if ok else "the right value is not on the board", [] if ok else ["wrong_calculation"]


def check_board_repair(h: dict[str, Any], data: Any) -> Verdict:
    beats, bad = _beats(data, h["beats"], h["beats"])
    if bad:
        return bad
    if bad := _lint(data):
        return bad
    old, new = _written(h["broken"]["beats"]), _written(beats)
    lost = [t for t in old if t not in new]
    if h["fault"] == "too_long":  # the long line must be cut, but its numbers stay
        blob = [n for t in new for n in _numbers(t)]
        lost = [t for t in lost if len(t) <= 70 or any(n not in blob for n in _numbers(t))]
    return not lost, 1.0 if not lost else 0.4, "ok" if not lost else f"no longer on the board: {lost[0][:60]}", ["changed_untouched_text"] if lost else []


def check_board_point(h: dict[str, Any], data: Any) -> Verdict:
    ok = isinstance(data, dict) and str(data.get("point") or "").strip() == h["point"]
    return ok, float(ok), "ok" if ok else "points at another item", [] if ok else ["wrong_target_on_board"]


def _curve_points(curve: dict[str, Any], xa: float, xb: float) -> list[tuple[float, float]]:
    if curve.get("fn"):
        fn = str(curve["fn"]).replace("^", "**")
        lo, hi = _num(curve.get("from")), _num(curve.get("to"))
        lo, hi = xa if lo is None else max(lo, xa), xb if hi is None else min(hi, xb)
        return [(x, float(safe_eval_math(fn, {"x": x}))) for x in (lo + (hi - lo) * i / 12 for i in range(13))]
    return [(float(p[0]), float(p[1])) for p in curve.get("points") or [] if isinstance(p, list) and len(p) >= 2]


def check_board_graph(h: dict[str, Any], data: Any) -> Verdict:
    beats, bad = _beats(data, 2, 5)
    if bad:
        return bad
    case, key = case_from(h["case"]), h["key"]
    (xa, xb), (ya, yb) = h["x_range"], h["y_range"]
    plots = [d.get("plot") or d for d in _items(beats) if isinstance(d.get("plot"), dict) or d.get("plot_add")]
    if not plots:
        return False, 0.1, "there is no graph", ["wrong_graph"]
    try:
        curves = [c for p in plots for c in p.get("curves") or []]
        pts = max((_curve_points(c, xa, xb) for c in curves), key=len, default=[])
        marks = [(float(q["x"]), float(q["y"])) for p in plots for q in p.get("points") or []]
    except (TypeError, ValueError, KeyError, ZeroDivisionError, OverflowError, SyntaxError, AttributeError):
        return False, 0.1, "the curve cannot be read", ["wrong_graph"]
    if len(pts) < 8 or max(x for x, _ in pts) - min(x for x, _ in pts) < 0.9 * (xb - xa):
        return False, 0.2, "the curve has too few points or does not cover the range", ["wrong_graph"]
    off = 0
    for x, y in pts:
        if xa - 1e-9 <= x <= xb + 1e-9:
            try:
                off += abs(y - case.at(x, key)) > 0.012 * (yb - ya) + 0.004 * abs(y)
            except (TypeError, ValueError, ZeroDivisionError, OverflowError):
                off += 1
    if off:
        return False, 0.2 + 0.3 * (1 - off / len(pts)), f"{off} of {len(pts)} points are not on the curve", ["wrong_graph"]
    y0 = case.at(h["x0"], key)
    if not any(abs(x - h["x0"]) <= 0.005 * (xb - xa) and abs(y - y0) <= 0.012 * (yb - ya) + 0.004 * abs(y0) for x, y in marks):
        return False, 0.5, "the asked point is not marked", ["wrong_graph"]
    first = next((p for p in plots if p.get("x")), {})
    if not str((first.get("x") or {}).get("label") or "").strip() or not str((first.get("y") or {}).get("label") or "").strip():
        return False, 0.5, "an axis has no label", ["wrong_graph"]
    return _lint(data) or (True, 1.0, "ok", [])


def check_board_continue(h: dict[str, Any], data: Any) -> Verdict:
    beats, bad = _beats(data, 2, 5)
    if bad:
        return bad
    if not all(_shows(_written(beats), v, h["rel"]) for v in h["must_write"]):
        return False, 0.2, "the new result is not on the board", ["wrong_calculation"]
    old = clean_board(case_from(h["case"]))
    return _lint({**old, "beats": [*old["beats"], *beats]}) or (True, 1.0, "ok", [])


# ── widgets ─────────────────────────────────────────────────────────────────

_SAME = ("function num(id){var e=doc.getElementById(id);if(!e)return 'no #'+id;var t=(e.textContent||e.value||'').replace(/,/g,'').replace('\\u2212','-');"
         "var m=t.match(/-?\\d+(\\.\\d+)?(e[-+]?\\d+)?/gi);if(!m)return 'no number in #'+id;if(m.length>1)return 'more than one number in #'+id;return parseFloat(m[0]);}")
_WAIT = "await new Promise(r=>setTimeout(r,60));"


def _run_js(run: dict[str, Any], tol: float) -> str:
    js = [_SAME]
    for step in run["do"]:
        js.append(f"var e=doc.getElementById('{step[1]}');if(!e)return 'no #{step[1]}';")
        if step[0] == "set":
            js.append(f"e.value='{step[2]}';e.dispatchEvent(new win.Event('input',{{bubbles:true}}));e.dispatchEvent(new win.Event('change',{{bubbles:true}}));" + _WAIT)
        else:
            js.append("e.click();" + _WAIT)
    for el, want in run["expect"].items():
        js.append(f"var g=num('{el}');if(typeof g==='string')return g;if(!(Math.abs(g-({want!r}))<={0.01 if isinstance(want, int) else tol!r}))return '{el} shows '+g+', want {short(want)}';")
    return "".join(js) + "return null;"


def check_widget_runs(h: dict[str, Any], data: Any) -> Verdict:
    if not isinstance(data, dict):
        return _bad_json()
    ok, errs = static_widget_check(data, prefix="w0-", require_test=False)
    if not ok:
        return False, 0.0, "; ".join(errs[:3]), ["broken_widget_contract"]
    tests = [{"name": r["name"], "js": _run_js(r, 1.1 * 10 ** -h["decimals"])} for r in h["runs"]]
    out = run_widget_page(data, tests)
    good = sum(1 for t in out["tests"] if t["ok"])
    problems = [f"{t['name']}: {t['detail']}" for t in out["tests"] if not t["ok"]] + out["errors"]
    return not problems, 0.5 * good / len(tests) if problems else 1.0, "; ".join(map(str, problems[:3])) or "ok", ["broken_widget_contract"] if problems else []


def check_problem_widget_test(h: dict[str, Any], data: Any) -> Verdict:
    """A test is good only if it accepts the right widget and rejects both broken ones."""
    js = str(data.get("test") or "") if isinstance(data, dict) else ""
    if not js.strip():
        return _bad_json()
    case, bad = case_from(h["case"]), []
    for name, how in (("right", {}), ("dead", {"live": False}), ("common mistake", {"use_wrong": True})):
        out = run_widget_page(widget_page("single", case, start=[h["start"]], names=[case.rule.free], dec=h["decimals"], **how), [{"name": name, "js": js}])
        if bool(out["tests"] and out["tests"][0]["ok"]) != (name == "right"):
            bad.append(name)
            break
    return not bad, 0.0 if bad else 1.0, "wrong verdict on: " + bad[0] if bad else "ok", ["broken_widget_contract"] if bad else []


# ── speech and teaching ─────────────────────────────────────────────────────

def check_speak_line(h: dict[str, Any], data: Any) -> Verdict:
    said = str(data.get("spoken") or "") if isinstance(data, dict) else ""
    if not said.strip():
        return _bad_json()
    if _UNSAYABLE.search(said) or re.search(r"\d|%|°", said):
        return False, 0.1, "contains digits or signs", ["unsayable_narration_symbols"]
    if len(said.split()) > 70:
        return False, 0.1, "far longer than the line", ["over_length_limit"]
    want = [float(t) for t in h["tokens"] if t[0].isdigit()]
    got = parse_spoken_numbers(re.sub(r"\bto the power (?:of )?(?:two|three)\b|\bsquare root\b", " ", said.lower()))
    if got != want:
        return False, 0.2, f"the numbers said are {got[:8]}", ["wrong_spoken_number"]
    words, at = re.findall(r"[a-z]+", said.lower()), 0
    for op in (t for t in h["tokens"] if not t[0].isdigit()):
        nxt = next((i for i in range(at, len(words)) if words[i] in SPOKEN_OPS[op]), None)
        if nxt is None:
            return False, 0.4, f"the operation {op} is not said, or out of order", ["wrong_spoken_number"]
        at = nxt + 1
    return True, 1.0, "ok", []


_FILLER = re.compile(r"(?i)in today'?s fast-paced|let'?s dive in|it is important to note|as an ai|great question")


def check_problem_prose(h: dict[str, Any], text: str) -> Verdict:
    """The faults code can see in a piece of teaching. Passing is not a reward: the student or the judge gives that."""
    n = len(re.findall(r"[A-Za-z']+", text or ""))
    if n < 0.8 * h["lo"]:
        return False, 0.0, f"{n} words, at least {h['lo']} wanted", ["under_length_limit"]
    if n > 1.25 * h["hi"]:
        return False, 0.0, f"{n} words, at most {h['hi']} wanted", ["over_length_limit"]
    if _FILLER.search(text):
        return False, 0.3, "empty stock phrases", ["machine_habits"]
    if h["spoken"] and (_UNSAYABLE.search(text) or re.search(r"(?m)^\s*(?:[-*#]|\d+\.)\s", text)):
        return False, 0.2, "symbols or lists in a spoken reply", ["unsayable_narration_symbols"]
    nums = _numbers(re.sub(r"(?m)^\s*\d+\.\s", "", text))
    if any(close(g, v, 2e-3) for v in h["hides"] for g in nums if abs(v) >= 10 or v != int(v)):
        return False, 0.2, "the final answer is given away", ["gave_the_answer_away"]
    if not all(any(close(g, v, 0.02) for g in nums) for v in h["needs"]):
        return False, 0.2, "the right result is missing", ["wrong_calculation"]
    return True, 1.0, "ok", []


# ── known good answers, for the audit ───────────────────────────────────────

def golden(task: dict[str, Any]) -> str | None:
    """A right answer made by code, or None for jobs that need judgement."""
    job, h = task["job"], task["hidden"]
    if job in ("calculate", "what_if", "solve_backwards"):
        return json.dumps(h["expected"])
    if job == "mark_student_work":
        return json.dumps({"wrong_line": h["wrong_line"], "right_value": h["right_value"], "what_went_wrong": ""})
    if job == "board_point":
        return json.dumps({"point": h["point"]})
    if job == "speak_line":
        return json.dumps({"spoken": speak_tokens(h["tokens"])})
    if job == "manim_bars":
        top = max(h["values"])
        return (f"vals = {[round(4 * v / top, 5) for v in h['values']]}\nbars = VGroup(*[Rectangle(width=0.8, height=v) for v in vals])\n"
                "bars.arrange(RIGHT, buff=0.5, aligned_edge=DOWN)\nself.play(*[GrowFromEdge(b, DOWN) for b in bars])\n")
    if job == "board_mark_step":
        last = h["board"][-1]["id"]
        if not h["wrong_id"]:
            return json.dumps({"beats": [{"say": "Every step here is right. Well done.", "draw": [{"write": "All correct", "id": "n1", "at": f"below:{last}"}]}]})
        return json.dumps({"beats": [{"say": "Look at this line once more.", "draw": [{"circle": h["wrong_id"]}]},
                                     {"say": "This is the value it should have.", "draw": [{"write": f"should be {short(h['right_value'])}", "id": "n1", "at": f"below:{last}"}]}]})
    if "case" not in h:
        return None
    case = case_from(h["case"])
    if job in ("widget_function", "widget_fix_function"):
        return json.dumps({"python_code": py_function(case)})
    if job == "manim_dot":
        (x1, y1), (tx, ty) = h["end"], h["tol"]
        return (f"axes = Axes(x_range=[{min(0, x1) - 60 * tx}, {max(0, x1) + 60 * tx}, {40 * tx}], y_range=[{min(0, y1) - 60 * ty}, {max(0, y1) + 60 * ty}, {40 * ty}])\ndot = Dot(axes.c2p({x1 - 40 * tx}, {y1 - 30 * ty}))\n"
                f"self.add(axes, dot)\nself.play(dot.animate.move_to(axes.c2p({x1}, {y1})))\n")
    if job == "board_worked":
        return json.dumps(clean_board(case))
    if job == "board_repair":
        return json.dumps(clean_board(case))
    if job == "board_continue":
        new = case_from(h["case"], **{case.rule.free: h["new"]})
        board = clean_board(new, rows=None)
        text = line_text(*max(new.lines, key=lambda ln: close(ln[2], h["must_write"][0], 1e-4)), limit=55)
        return json.dumps({"beats": [{"say": "We change that one number and keep the rest.", "board": "new", "draw": [{"write": f"now v is {num(h['new'])}", "id": "n1", "at": "top-left"}]},
                                     {"say": "The same steps give the new result.", "draw": [{"write": text, "id": "n2", "at": "below:n1"}, {"box": "n2"}]}]}) if board else None
    if job == "board_graph":
        xa, xb = h["x_range"]
        pts = [[x, case.at(x, h["key"])] for x in (xa + (xb - xa) * i / 24 for i in range(25))]
        ya, yb = min(p[1] for p in pts), max(p[1] for p in pts)
        plot = {"x": {"label": "v", "min": xa, "max": xb}, "y": {"label": case.label(h["key"])[:28], "min": min(0, ya), "max": yb}, "curves": [{"points": pts}],
                "points": [{"x": h["x0"], "y": case.at(h["x0"], h["key"]), "label": short(case.at(h["x0"], h["key"]))}]}
        return json.dumps({"title": "Graph", "beats": [{"say": "Here is how the result depends on the input.", "draw": [{"plot": plot, "id": "g1", "at": "middle"}]}, {"say": "And this point is our case.", "draw": [{"point": "g1"}]}]})
    if job in ("widget_live", "widget_two_inputs", "widget_stepper", "widget_compare"):
        return json.dumps(widget_page(h["kind"], case, start=h["start"], names=h["names"], dec=h["decimals"]))
    if job == "widget_write_test":
        js = [_run_js({"do": [["set", "w0-in", num(x)]], "expect": {"w0-out": case.at(x, case.curve_key)}}, 1.1 * 10 ** -h["decimals"]).replace("return null;", "") for x in free_values(case, 12)]
        return json.dumps({"test": "".join(j.replace(_SAME, "") if i else j for i, j in enumerate(js)) + "return null;"})
    return None


def cheats(task: dict[str, Any]) -> list[str]:
    """Plausible answers without the work: marking every line, plotting a straight line, a widget that shows one number."""
    job, h = task["job"], task["hidden"]
    if job in ("calculate", "what_if", "solve_backwards"):
        return [json.dumps({k: 1.05 * v + 1 for k, v in h["expected"].items()}), json.dumps(dict.fromkeys(h["expected"], list(h["expected"].values())))]
    if job == "mark_student_work":
        return [json.dumps({"wrong_line": 0 if h["wrong_line"] else 1, "right_value": h["right_value"] or 1})]
    if job == "board_mark_step":
        return [json.dumps({"beats": [{"say": "Something is wrong here.", "draw": [{"circle": it["id"]} for it in h["board"]]}]})]
    if job == "board_repair":
        return [json.dumps(h["broken"])]
    if job == "board_graph":
        (xa, xb), (ya, yb) = h["x_range"], h["y_range"]
        return [json.dumps({"title": "G", "beats": [{"say": "Look.", "draw": [{"plot": {"x": {"label": "v"}, "y": {"label": "y"}, "curves": [{"points": [[xa + (xb - xa) * i / 9, (ya + yb) / 2] for i in range(10)]}]}, "id": "g1"}]}] * 2})]
    if job in ("widget_live", "widget_two_inputs", "widget_stepper", "widget_compare"):
        w = widget_page(h["kind"], case_from(h["case"]), start=h["start"], names=h["names"], dec=h["decimals"], live=h["kind"] == "stepper")
        return [json.dumps({**w, "script": ""} if h["kind"] == "stepper" else w)]
    if job == "widget_write_test":
        return [json.dumps({"test": "return null;"}), json.dumps({"test": "return 'always wrong';"})]
    if job == "speak_line":
        return [json.dumps({"spoken": speak_tokens(h["tokens"][::-1])})]
    if job == "manim_bars":
        return ["bars = VGroup(*[Rectangle(width=0.8, height=2) for _ in range(4)]).arrange(RIGHT)\nself.play(FadeIn(bars))\n"]
    return []
