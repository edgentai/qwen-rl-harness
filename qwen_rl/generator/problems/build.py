"""What code can build from a case: a worked solution, a clean board, a working widget, spoken words.

The task writers use these to make the material of a task, and the scorer audit uses them as the known
good answer, so every exact job is shown to be solvable.
"""

from __future__ import annotations

import json
import math
import random
import re
from typing import Any

from qwen_rl.generator.problems.core import JS_HELPERS, RULES, Case, _eval, draw, free_values, js_function, num, shown_expression, solve


def case_ref(case: Case) -> dict[str, Any]:
    return {"rule": case.rule.name, "vars": case.vars}


def case_from(ref: dict[str, Any], **changed: Any) -> Case:
    """The case a task was built from, with some quantities changed if asked."""
    rule, v = RULES[ref["rule"]], {**ref["vars"], **changed}
    env = solve(rule, v)
    vals = {k: 0.0 if abs(env[k]) < 1e-9 else float(env[k]) for k, *_ in rule.steps}
    from qwen_rl.generator.problems.core import _fill
    lines = [(label, shown_expression(e, env), vals[k], u) for k, label, e, u in rule.steps if k not in rule.given]
    return Case(rule, v, _fill(rule.text, env), vals, lines, None)


def short(x: float) -> str:
    """The number as written on a board: 4 significant digits, whole numbers in full."""
    return num(x) if x == int(x) else num(float(f"{x:.4g}"))


def line_text(label: str, expr: str, value: float, unit: str, *, limit: int = 0) -> str:
    """`speed = 40 / 5 = 8 m/s`, without the middle part where it says nothing or does not fit."""
    end = f"{short(value)} {unit}".strip()
    e = re.sub(r"\d+\.\d+", lambda m: short(float(m[0])), expr)
    full = f"{label} = {e} = {end}" if e and e.strip("()") != short(value) else f"{label} = {end}"
    return full if not limit or len(full) <= limit else f"{label} = {end}"[:limit]


# ── a student's solution ────────────────────────────────────────────────────

def _slip(x: float, rng: random.Random) -> float:
    s = num(x)
    ways = [x * 10, x / 10, x + rng.choice([-1, 1, 2, -2]) * 10 ** max(0, math.floor(math.log10(abs(x))) - 1) if x else 1.0]
    digits = [i for i in range(len(s) - 1) if s[i].isdigit() and s[i + 1].isdigit() and s[i] != s[i + 1] and s[i + 1] != "0"]
    if digits:
        i = rng.choice(digits)
        ways += [float(s[:i] + s[i + 1] + s[i] + s[i + 2:])] * 2
    if x < 0:
        ways += [-x] * 2
    return float(num(rng.choice(ways)))


def student_lines(case: Case, rng: random.Random, *, clean: bool) -> dict[str, Any] | None:
    """The worked lines with at most one mistake. The lines after it follow from the wrong value."""
    rule = case.rule
    steps = [s for s in rule.steps if s[0] not in rule.given]
    if len(steps) < 2:
        return None
    if clean:
        return {"lines": [line_text(*ln) for ln in case.lines], "wrong": 0, "right_value": None, "why": ""}
    keys = [s[0] for s in steps]
    env0 = {**case.vars, **case.values}
    use_trap = bool(rule.trap[0]) and case.trap_key in keys and rng.random() < 0.5
    key = case.trap_key if use_trap else rng.choice(keys)
    wrong = float(_eval(rule.trap[0], env0)) if use_trap else _slip(case.values[key], rng)
    right = case.values[key]
    if math.isclose(wrong, right, rel_tol=0.012, abs_tol=1e-6):
        return None
    env, out = dict(case.vars), []
    try:
        for k, label, e, u in rule.steps:
            true_expr = shown_expression(e, env)
            env[k] = wrong if k == key else _eval(e, env)
            if not math.isfinite(float(env[k])) or abs(env[k]) > 1e12:
                return None
            if k in rule.given:
                continue
            if k == key and use_trap:
                true_expr = shown_expression(rule.trap[0], env0)
            out.append(line_text(label, true_expr, float(env[k]), u))
    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None
    if short(wrong) == short(right):
        return None
    return {"lines": out, "wrong": keys.index(key) + 1, "right_value": right, "why": rule.trap[1] if use_trap else "a slip in the calculation"}


# ── a clean board ───────────────────────────────────────────────────────────

def _say(text: str) -> str:
    return " ".join(re.sub(r"[\\$^_{}=<>+*/|]", " ", text).split())


def clean_board(case: Case, *, title: str = "", rows: list[str] | None = None) -> dict[str, Any]:
    """One line per step, at most six on a board, each said while it is written. Ids are a1, a2, ..."""
    rows = rows or [line_text(*ln, limit=52) for ln in case.lines]
    labels = [ln[0] for ln in case.lines]
    beats: list[dict[str, Any]] = [{"say": f"Let us work this out together, one step at a time, starting with the {_say(labels[0])}.",
                                    "draw": [{"write": (title or case.rule.name.replace("_", " ").capitalize())[:40], "id": "t1", "at": "top-left"}]}]
    prev = "t1"
    for i, row in enumerate(rows, 1):
        label, value = labels[i - 1], case.lines[i - 1][2]
        beat: dict[str, Any] = {"say": f"Now the {_say(label)}. It comes to {short(value)}.", "draw": [{"write": row, "id": f"a{i}", "at": f"below:{prev}"}]}
        if i > 1 and (i - 1) % 5 == 0:
            beat["board"], beat["draw"][0]["at"] = "new", "top-left"
        beats.append(beat)
        prev = f"a{i}"
    beats[-1]["draw"].append({"box": prev})
    return {"title": (title or case.rule.name.replace("_", " ").capitalize())[:40], "beats": beats}


# ── a widget ────────────────────────────────────────────────────────────────

def decimals(values: list[float]) -> int:
    """2 decimals for ordinary sizes, 4 for small ones."""
    top = max(abs(v) for v in values)
    return 2 if top >= 10 else 4


def numeric_input(case: Case, name: str, idx: str, start: float) -> tuple[str, str]:
    """(html, the same in words) of the control for one quantity: a range, or a select for a fixed list."""
    spec = case.rule.vars[name]
    if isinstance(spec, list):
        opts = "".join(f"<option value='{num(x)}'{' selected' if x == start else ''}>{num(x)}</option>" for x in sorted(spec))
        return f"<select id='{idx}'>{opts}</select>", f"a select with the values {', '.join(num(x) for x in sorted(spec))}"
    lo, hi, step = (*spec, 1)[:3]
    return (f"<input type='range' id='{idx}' min='{num(lo)}' max='{num(hi)}' step='{num(step)}' value='{num(start)}'>",
            f"a range or number input from {num(lo)} to {num(hi)} in steps of {num(step)}")


def widget_page(kind: str, case: Case, *, start: list[float], names: list[str], dec: int, live: bool = True, use_wrong: bool = False) -> dict[str, str]:
    """A working widget. `live=False` never updates and `use_wrong` calculates the typical mistake: a good test rejects both."""
    get = "document.getElementById"
    if kind == "stepper":
        vals = [ln[2] for ln in case.lines]
        labels = json.dumps([ln[0] for ln in case.lines])
        html = "<p id='w0-label'></p><span id='w0-step'></span><span id='w0-out'></span><button id='w0-next'>Next</button><button id='w0-reset'>Reset</button>"
        js = (f"(function(){{var V={json.dumps(vals)},L={labels},k=0;function s(){{{get}('w0-step').textContent=k;{get}('w0-out').textContent=k?V[k-1].toFixed({dec}):'';"
              f"{get}('w0-label').textContent=k?L[k-1]:'';}}{get}('w0-next').onclick=function(){{if(k<V.length)k++;s();}};{get}('w0-reset').onclick=function(){{k=0;s();}};s();}})();")
        return {"heading": "Worked solution, step by step", "html": html, "css": "", "script": js, "explanation": "Press next to see each step."}
    ids = ["w0-in"] if len(names) == 1 else [f"w0-in{i + 1}" for i in range(len(names))]
    html = "".join(f"<label>{n} {numeric_input(case, n, i, x)[0]}</label>" for n, i, x in zip(names, ids, start))
    html += "<span id='w0-out'></span>" + ("<span id='w0-wrong'></span>" if kind == "compare" else "") + "<button id='w0-reset'>Reset</button>"
    args = ",".join(f"parseFloat({get}('{i}').value)" for i in ids)
    js = "(function(){" + JS_HELPERS + ";" + js_function(case, "f", inputs=names, wrong=use_wrong) + ";"
    js += js_function(case, "g", inputs=names, wrong=True) + ";" if kind == "compare" else ""
    js += f"function s(){{{get}('w0-out').textContent=f({args}).toFixed({dec});" + (f"{get}('w0-wrong').textContent=g({args}).toFixed({dec});" if kind == "compare" else "") + "}"
    js += "".join(f"{get}('{i}').addEventListener('input',s);" for i in ids) if live else ""
    js += f"{get}('w0-reset').addEventListener('click',function(){{" + "".join(f"{get}('{i}').value='{num(x)}';" for i, x in zip(ids, start)) + "s();});s();})();"
    return {"heading": case.rule.name.replace("_", " ").capitalize(), "html": html, "css": "", "script": js, "explanation": "Move the control and watch the result change."}


def is_smooth(case: Case, key: str) -> bool:
    """The curve also exists between the rule's own steps, so it can be drawn as a line."""
    xs = free_values(case, 200)
    if len(xs) < 5:
        return False
    try:
        ys = [case.at(x, key) for x in xs]
        mids = [case.at((a + b) / 2, key) for a, b in zip(xs, xs[1:])]
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return False
    span = max(ys) - min(ys)
    return span > 1e-9 and all(min(a, b) - 0.05 * span <= m <= max(a, b) + 0.05 * span for a, b, m in zip(ys, ys[1:], mids))


# ── spoken words ────────────────────────────────────────────────────────────

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def say_number(s: str) -> str:
    """`-1250.05` -> `minus one thousand two hundred fifty point zero five`."""
    if s.startswith("-"):
        return "minus " + say_number(s[1:])
    whole, _, frac = s.partition(".")

    def below_1000(n: int) -> list[str]:
        out = [_ONES[n // 100], "hundred"] if n >= 100 else []
        n %= 100
        return out + ([_TENS[n // 10]] + ([_ONES[n % 10]] if n % 10 else []) if n >= 20 else [_ONES[n]] if n else [])

    n, words = int(whole or 0), []
    for size, name in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= size:
            words += below_1000(n // size) + [name]
            n %= size
    words += below_1000(n)
    return " ".join(words or ["zero"]) + (" point " + " ".join(_ONES[int(c)] for c in frac) if frac else "")


def parse_spoken_numbers(text: str) -> list[float]:
    """The numbers said in a sentence, in order."""
    vals = {w: i for i, w in enumerate(_ONES)} | {w: 10 * i for i, w in enumerate(_TENS) if w != "_"} | {"oh": 0}
    scale = {"thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9}
    words = re.findall(r"[a-z]+", text.lower().replace("-", " "))
    out: list[float] = []
    i = 0
    while i < len(words):
        w = words[i]
        if w not in vals and not (w == "point" and i + 1 < len(words) and words[i + 1] in _ONES[:10]) and not (w == "a" and i + 1 < len(words) and words[i + 1] in ("hundred", *scale)):
            i += 1
            continue
        total, cur, last = 0, 0, 10 ** 9
        while i < len(words):
            w = words[i]
            if w == "a" and cur == 0 and i + 1 < len(words) and words[i + 1] in ("hundred", *scale):
                cur = 1
            elif w in vals and vals[w] < last and not (last <= 19):
                cur += vals[w]
                last = vals[w] if vals[w] >= 20 else 1
                if vals[w] == 0:
                    last = 0
            elif w == "hundred" and cur:
                cur, last = cur * 100, 100
            elif w in scale and cur:
                total, cur, last = total + cur * scale[w], 0, 1000
            elif w == "and" and (cur or total) and i + 1 < len(words) and words[i + 1] in vals and words[i - 1] in ("hundred", *scale):
                pass
            else:
                break
            i += 1
        x = float(total + cur)
        if i < len(words) and words[i] == "point":
            j, digits = i + 1, ""
            while j < len(words) and (words[j] in _ONES[:10] or words[j] == "oh"):
                digits += str(vals[words[j]])
                j += 1
            if digits:
                x, i = float(f"{int(x)}.{digits}"), j
        out.append(x)
    return out


SPOKEN_OPS = {
    "+": ("plus", "add", "added"), "-": ("minus", "less", "subtract", "negative", "take"), "*": ("times", "multiplied", "multiply"),
    "/": ("divided", "over", "divide"), "^2": ("squared", "square", "power"), "^3": ("cubed", "cube", "power"),
    "sqrt": ("root",), "=": ("equals", "equal", "is", "gives", "makes", "comes"),
}


def line_tokens(expr: str, value: str) -> list[str] | None:
    """`38 * 1.03 = 39` as the numbers and signs a speaker must say, or None when the line is not simple enough."""
    toks = re.findall(r"sqrt|\d+(?:\.\d+)?|\^[23](?!\d)|[-+*/()]", expr)
    if "".join(toks) != expr.replace(" ", ""):
        return None
    return [t for t in toks if t not in "()"] + ["=", *re.findall(r"-|\d+(?:\.\d+)?", value)]


def speak_tokens(tokens: list[str]) -> str:
    words = {"+": "plus", "-": "minus", "*": "times", "/": "divided by", "^2": "squared", "^3": "cubed", "sqrt": "the square root of", "=": "equals"}
    return " ".join(words.get(t) or say_number(t) for t in tokens)


def fresh_quiz(case: Case, rng: random.Random, n: int) -> list[dict[str, str]]:
    """New problems from the same rule, with other numbers and one asked value each."""
    out, seen = [], {case.text}
    for _ in range(12 * n):
        c = draw(case.rule, rng)
        if c.text in seen:
            continue
        seen.add(c.text)
        key = c.trap_key if c.trap_key in c.rule.ask else c.rule.ask[-1]
        unit = f" in {c.unit(key)}" if c.unit(key) else ""
        out.append({"question": f"{c.text} Give only the {c.label(key)}{unit}, as a number.", "expected_answer": short(c.values[key])})
        if len(out) == n:
            break
    return out
