"""Problem rules. One rule is a text with random numbers and the steps that solve it.

Every value is computed here from the step expressions, so the worked solution, the answer, the wrong
answer a typical student gives and the curve of a graph always agree. One rule feeds many jobs:
calculating, teaching, marking a student's work, boards, widgets, films and narration. A rule belongs to
one split as a whole, in every job, so a validation problem is never a training problem with new numbers.
"""

from __future__ import annotations

import ast
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any

PEOPLE = ["Asha", "Ravi", "Meera", "Farhan", "Lucia", "Tom", "Wei", "Amara", "Joseph", "Noor", "Kabir", "Elena", "Tenzin", "Grace", "Omar", "Ines"]
FUNCS: dict[str, Any] = {
    "sqrt": math.sqrt, "exp": math.exp, "log": math.log, "log2": math.log2, "log10": math.log10, "sin": math.sin, "cos": math.cos,
    "tan": math.tan, "radians": math.radians, "floor": math.floor, "ceil": lambda x: math.ceil(round(x, 9)), "abs": abs, "min": min, "max": max,
    "comb": math.comb, "gcd": math.gcd, "round": round, "sorted": sorted, "sum": sum, "len": len,
}


@dataclass(frozen=True)
class Rule:
    name: str
    subject: str
    field: str
    stage: str
    text: str
    vars: dict[str, Any]
    steps: tuple[tuple[str, str, str, str], ...]
    ask: tuple[str, ...]
    given: tuple[str, ...] = ()
    where: str = ""
    free: str = ""
    trap: tuple[str, str] = ("", "")
    js: bool = True


@dataclass
class Case:
    """A rule with its numbers filled in."""

    rule: Rule
    vars: dict[str, Any]
    text: str
    values: dict[str, float]           # every step
    lines: list[tuple[str, str, float, str]] = field(default_factory=list)  # label, "40 / 5", value, unit
    trap_value: float | None = None    # what the typical mistake gives for `trap_key`

    @property
    def group(self) -> str:
        return f"prob:{self.rule.name}"

    @property
    def trap_key(self) -> str:
        return TRAP_KEYS.get(self.rule.name, self.rule.ask[-1])

    @property
    def open_text(self) -> str:
        """The problem with the letter v in place of its free quantity."""
        env = {**self.vars, **self.values, self.rule.free: "v"}
        return _fill(self.rule.text, env)

    @property
    def curve_key(self) -> str:
        """An asked value that really changes with the free quantity, or an empty string."""
        xs = free_values(self, 9)
        for key in dict.fromkeys([self.trap_key, *reversed(self.rule.ask)]):
            ys = [self.at(x, key) for x in xs]
            if len({round(y, 9) for y in ys}) > 3 and all(math.isfinite(y) for y in ys):
                return key
        return ""

    @property
    def answers(self) -> dict[str, float]:
        return {k: self.values[k] for k in self.rule.ask}

    def label(self, key: str) -> str:
        return next(s[1] for s in self.rule.steps if s[0] == key)

    def unit(self, key: str) -> str:
        return next(s[3] for s in self.rule.steps if s[0] == key)

    def at(self, x: float, key: str = "") -> float:
        """The answer when the free quantity has the value x."""
        env = solve(self.rule, {**self.vars, self.rule.free: x})
        return env[key or self.rule.ask[-1]]


RULES: dict[str, Rule] = {}


def add(name: str, subject: str, field_: str, stage: str, text: str, vars: dict[str, Any], steps: list[tuple[str, str, str, str]], *,
        ask: list[str] | None = None, given: list[str] | None = None, where: str = "", free: str = "", trap: tuple[str, str] = ("", ""), js: bool = True) -> None:
    if name in RULES:
        raise ValueError(f"two rules are called {name}")
    RULES[name] = Rule(name, subject, field_, stage, text, vars, tuple(steps), tuple(ask or [steps[-1][0]]), tuple(given or ()), where, free, trap, js)


# Where the typical mistake concerns an asked value that is not the last one.
TRAP_KEYS = {
    "fraction_of_group": "red", "simultaneous_tickets": "adults", "quadratic_roots": "big", "arithmetic_series": "last", "trapezoid_rule": "est",
    "symmetric_eigen": "big", "least_squares_through_origin": "m", "simpson_groups": "a", "inclusion_exclusion": "any", "modular_clock": "show",
    "truth_rows": "rows", "two_resistors": "r", "thin_lens": "v", "density_float": "rho", "photon_energy": "e", "moles_from_mass": "n",
    "weak_acid_ph": "ph", "limiting_reagent": "w", "half_life_first_order": "left", "dihybrid_cross": "both", "body_mass_index": "bmi",
    "reproduction_number": "h", "oxygen_cylinder": "m", "earthquake_magnitudes": "amp", "lapse_rate": "T", "binary_search_steps": "b",
    "nested_loop_count": "a", "image_size": "mb", "recursion_calls": "calls", "cache_average_time": "t", "amdahl": "s", "cross_entropy_one": "l",
    "conv_output_size": "o", "softmax_two": "p", "bagging_variance": "total", "kepler_third": "t", "weight_on_planet": "g", "hubble_distance": "d",
    "gear_train": "n2", "stress_factor": "s", "loan_payment": "m", "tax_brackets": "tax", "elasticity": "e", "break_even": "n",
    "straight_line_depreciation": "d", "inventory_order": "q", "reign_overlap": "o", "comparative_fault": "a", "bayes_belief": "c1",
    "argument_chain": "a", "expected_utility": "b", "metre_count": "sy", "vocabulary_growth": "w", "typing_page_layout": "p",
    "forgetting_curve": "r", "equal_temperament": "g", "rhythm_against": "m", "contrast_ratio": "r", "perspective_size": "s",
    "pattern_tiles": "n", "photo_exposure": "t", "fertiliser_bags": "k", "bread_hydration": "d",
}


def _fill(text: str, env: dict[str, Any]) -> str:
    out = text.format(**{k: num(x) if isinstance(x, (int, float)) else x for k, x in env.items()})
    out = re.sub(r"\+ -(?=\d)", "- ", out)                         # x^2 + -3x
    return re.sub(r"(?<![\d.])1x\b", "x", out)


def _eval(expr: str, env: dict[str, Any]) -> Any:
    # One namespace: the expressions come from this repository, and a comprehension must see the variables.
    return eval(expr, {"__builtins__": {}, **FUNCS, **env})  # noqa: S307


def num(x: float) -> str:
    """A number as a person writes it: at most 6 significant digits, no trailing zeros."""
    if isinstance(x, str):
        return x
    x = float(x)
    if abs(x) < 1e-9:
        return "0"
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    return f"{float(f'{x:.6g}'):.10f}".rstrip("0").rstrip(".") if abs(x) >= 1e-4 else f"{x:.4g}"


def solve(rule: Rule, vars: dict[str, Any]) -> dict[str, Any]:
    env = dict(vars)
    for key, _, expr, _ in rule.steps:
        env[key] = _eval(expr, env)
    return env


def shown_expression(expr: str, env: dict[str, Any]) -> str:
    """`v/a` with its numbers: `40 / 5`. Empty where the step is a rule in words and not a sum."""
    if re.search(r"\bsorted\b|\bif\b|\bfor\b", expr):
        return ""
    def swap(m: re.Match) -> str:
        v = env.get(m[0])
        if not isinstance(v, (int, float)):
            return m[0]
        s = num(v)
        return f"({s})" if v < 0 else s

    s = re.sub(r"\b(?!(?:%s)\()[A-Za-z_]\w*\b" % "|".join(FUNCS), swap, expr)
    s = re.sub(r"(?<![e*(,\s])(\*\*|[*/+])", lambda m: "^" if m[0] == "**" else f" {m[0]} ", s)
    s = re.sub(r"(?<=[\d)])-", " - ", s)
    s = re.sub(r"radians\(([^()]*)\)", r"\1 degrees", s)
    s = re.sub(r"\bfloor\(", "round down (", re.sub(r"\bceil\(", "round up (", s))
    s = re.sub(r"comb\((\w+),(\w+)\)", r"\1 choose \2", s)
    return re.sub(r"\blog\(", "ln(", s)


def draw(rule: Rule, rng: random.Random) -> Case:
    """A case with numbers that make sense: finite, not all trivial, and the typical mistake gives another answer."""
    for _ in range(4000):
        v: dict[str, Any] = {"person": rng.choice(PEOPLE)} if "{person}" in rule.text else {}
        for name, spec in rule.vars.items():
            if isinstance(spec, list):
                pick = rng.choice(spec)
                if isinstance(pick, tuple):
                    v.update(zip(name.split("_"), pick))
                else:
                    v[name] = pick
            else:
                lo, hi, step = (*spec, 1)[:3]
                x = lo + rng.randint(0, int(round((hi - lo) / step))) * step
                v[name] = x if isinstance(x, int) else round(x, 6)
        if rule.where and not _eval(rule.where, v):
            continue
        try:
            env = solve(rule, v)
            wrong = float(_eval(rule.trap[0], env)) if rule.trap[0] else None
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        vals = {k: 0.0 if abs(env[k]) < 1e-9 else float(env[k]) for k, *_ in rule.steps}
        if any(not math.isfinite(x) or abs(x) > 1e12 for x in vals.values()):
            continue
        # Judged by the printed number: a mistake that nobody can see is no mistake.
        if wrong is not None and (not math.isfinite(wrong) or math.isclose(wrong, vals[TRAP_KEYS.get(rule.name, rule.ask[-1])], rel_tol=0.01, abs_tol=1e-6)):
            continue
        text = _fill(rule.text, env)
        lines = [(label, shown_expression(expr, env), vals[key], unit) for key, label, expr, unit in rule.steps if key not in rule.given]
        return Case(rule, v, text, vals, lines, wrong)
    raise RuntimeError(f"rule {rule.name} never gives usable numbers")


# ── the same expression in JavaScript, for widgets ──────────────────────────

JS_HELPERS = ("var sqrt=Math.sqrt,exp=Math.exp,log=Math.log,log2=Math.log2,log10=Math.log10,sin=Math.sin,cos=Math.cos,tan=Math.tan,floor=Math.floor,"
              "min=Math.min,max=Math.max,round=Math.round;function abs(x){return Math.abs(x)}function radians(x){return x*Math.PI/180}"
              "function ceil(x){return Math.ceil(Math.round(x*1e9)/1e9)}function gcd(a,b){return b?gcd(b,a%b):a}"
              "function comb(n,k){var r=1;for(var i=1;i<=k;i++)r=r*(n-k+i)/i;return r}")


def to_js(expr: str) -> str:
    ops = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
    cmp = {ast.Lt: "<", ast.Gt: ">", ast.LtE: "<=", ast.GtE: ">="}

    def go(n: ast.AST) -> str:
        if isinstance(n, ast.BinOp):
            if isinstance(n.op, ast.Pow):
                return f"Math.pow({go(n.left)},{go(n.right)})"
            return f"({go(n.left)}{ops[type(n.op)]}{go(n.right)})"
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return f"(-{go(n.operand)})"
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            return f"{n.func.id}({','.join(map(go, n.args))})"
        if isinstance(n, ast.IfExp):
            return f"({go(n.test)}?{go(n.body)}:{go(n.orelse)})"
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            return f"({go(n.left)}{cmp[type(n.ops[0])]}{go(n.comparators[0])})"
        if isinstance(n, ast.Name):
            return n.id
        if isinstance(n, ast.Constant):
            return repr(n.value)
        raise ValueError(f"cannot turn {ast.dump(n)} into JavaScript")

    return go(ast.parse(expr, mode="eval").body)


def js_function(case: Case, name: str = "f", *, inputs: list[str] | None = None, key: str = "", wrong: bool = False) -> str:
    """`function f(v){...}` that returns one value of the rule; `wrong` returns what the typical mistake gives.

    With several inputs the parameters are a0, a1, ...
    """
    r = case.rule
    args = inputs or [r.free]
    params = ["v"] if len(args) == 1 else [f"a{i}" for i in range(len(args))]
    body = "".join(f"var {k}={p};" for k, p in zip(args, params))
    body += "".join(f"var {k}={v!r};" for k, v in case.vars.items() if k not in args and isinstance(v, (int, float)))
    body += "".join(f"var {k}={to_js(e)};" for k, _, e, _ in r.steps)
    return f"function {name}({','.join(params)}){{{body}return {to_js(r.trap[0]) if wrong else key or case.curve_key};}}"


def py_function(case: Case, *, key: str = "", wrong: bool = False) -> str:
    """The same rule as a Python function `value(v)`, with a comment on every step."""
    r = case.rule
    used = sorted({f for _, _, e, _ in r.steps for f in FUNCS if re.search(rf"\b{f}\(", e)} | {f for f in FUNCS if wrong and re.search(rf"\b{f}\(", r.trap[0])})
    imports = [f for f in used if hasattr(math, f)]
    lines = [f"from math import {', '.join(imports)}", ""] if imports else []
    lines += ["def value(v):", f"    {r.free} = v"]
    lines += [f"    {k} = {v!r}" for k, v in case.vars.items() if k != r.free and isinstance(v, (int, float))]
    lines += [f"    {k} = {e}  # {label}" for k, label, e, _ in r.steps]
    return "\n".join(lines + [f"    return {r.trap[0] if wrong else key or case.curve_key}"])


def free_values(case: Case, n: int = 21) -> list[float]:
    """Values the free quantity may take, in order: the rule's own range."""
    spec = case.rule.vars[case.rule.free]
    if isinstance(spec, list):
        xs = sorted(spec)
    else:
        lo, hi, step = (*spec, 1)[:3]
        xs = [round(lo + i * step, 6) for i in range(int(round((hi - lo) / step)) + 1)]
    xs = [x for x in xs if not case.rule.where or _eval(case.rule.where, {**case.vars, case.rule.free: x})]
    return xs if len(xs) <= n else [xs[round(i * (len(xs) - 1) / (n - 1))] for i in range(n)]
