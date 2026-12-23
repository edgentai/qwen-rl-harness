"""Checks that run or recompute the answer. Used by the jobs in generator/jobs/computed.py."""

from __future__ import annotations

import functools
import json
import math
import os
import re
import shutil
import sys
from typing import Any

from bs4 import BeautifulSoup, NavigableString

from qwen_rl.rewards.board_check import lint_board_script
from qwen_rl.rewards.derivation_check import expressions_equivalent
from qwen_rl.rewards.sandbox import run_python
from qwen_rl.rewards.trust import MissingToolError
from qwen_rl.rewards.widget_check import run_widget_page, static_widget_check

Verdict = tuple[bool, float, str, list[str]]  # passed, partial score, why, failure tags
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        return float(str(v).replace(",", "").strip())
    except ValueError:
        return None


def _numbers(text: str) -> list[float]:
    return [float(m.replace(",", "")) for m in _NUM.findall((text or "").replace("−", "-"))]


def _bad_json() -> Verdict:
    return False, 0.0, "no JSON object", ["invalid_json"]


def _close(got: float, want: float, h: dict[str, Any]) -> bool:
    """Tasks from the problem rules carry `rel`: rounding is fine, but a whole number must be that whole number."""
    if "rel" not in h:
        return math.isclose(got, want, rel_tol=2e-4, abs_tol=h["tol"])
    tol = h["rel"] * abs(want) or 5e-4
    return abs(got - want) <= (min(tol, 0.4) if want == int(want) else tol)


def check_calculate(h: dict[str, Any], data: Any) -> Verdict:
    if not isinstance(data, dict):
        return _bad_json()
    want = h["expected"]
    ok = [k for k, v in want.items() if (g := _num(data.get(k))) is not None and _close(g, v, h)]
    wrong = [k for k in want if k not in ok]
    return not wrong, len(ok) / len(want), f"wrong values: {wrong}" if wrong else "ok", ["wrong_calculation"] if wrong else []


def check_wrong_line(h: dict[str, Any], data: Any) -> Verdict:
    if not isinstance(data, dict):
        return _bad_json()
    line = _num(data.get("wrong_line"))
    if line != h["wrong_line"]:
        return False, 0.0, f"named line {line}, the wrong line is {h['wrong_line']}", ["missed_mistake" if h["wrong_line"] else "false_alarm"]
    if h["wrong_line"] == 0:
        return True, 1.0, "ok", []
    ok, why = expressions_equivalent(str(data.get("fixed_py") or ""), h["expected_py"], h["test_points"])
    return ok, 1.0 if ok else 0.5, why, [] if ok else ["wrong_algebra_step"]


def check_function(h: dict[str, Any], data: Any) -> Verdict:
    code = str(data.get("python_code") or "") if isinstance(data, dict) else ""
    if not code.strip():
        return _bad_json()
    # The verdict is computed out here from printed values, so code that prints its own "pass" gains nothing.
    mark = "@@" + os.urandom(8).hex()
    run = code + "\n\nimport json as _j\n" + f"print({mark!r} + _j.dumps([float({h['fn_name']}(_x)) for _x in {[c[0] for c in h['cases']]!r}]))\n"
    res = run_python(run, timeout=15)
    m = re.search(re.escape(mark) + r"(\[.*\])", res["stdout"])
    if res["status"] != "ok" or not m:
        return False, 0.0, f"did not run: {res['stderr'][-160:]}", ["wrong_calculation"]
    got = json.loads(m.group(1))
    hits = sum(math.isclose(g, want, rel_tol=h.get("rel", 1e-6), abs_tol=1e-6) for g, (_, want) in zip(got, h["cases"]))
    ok = hits == len(h["cases"])
    return ok, hits / len(h["cases"]) * (1.0 if ok else 0.5), "ok" if ok else f"{hits}/{len(h['cases'])} inputs right", [] if ok else ["wrong_calculation"]


def _drive(x: float) -> str:
    return (f"var i=doc.getElementById('w0-in');if(!i)return 'no #w0-in';i.value='{x}';"
            "i.dispatchEvent(new win.Event('input',{bubbles:true}));i.dispatchEvent(new win.Event('change',{bubbles:true}));"
            "await new Promise(r=>setTimeout(r,60));")


_READ = ("var o=doc.getElementById('w0-out');if(!o)return 'no #w0-out';"
         "var m=(o.textContent||o.value||'').replace(/,/g,'').replace('\\u2212','-').match(/-?\\d+(\\.\\d+)?/);"
         "if(!m)return 'no number in #w0-out';var got=parseFloat(m[0]);")


def _expect(want: float, label: str) -> str:
    return _READ + f"return Math.abs(got-({want}))<=0.011?null:'{label}: got '+got+', want {want}';"


def check_widget_live(h: dict[str, Any], data: Any) -> Verdict:
    if not isinstance(data, dict):
        return _bad_json()
    ok, errs = static_widget_check(data, prefix="w0-", require_test=False)
    if not ok:
        return False, 0.0, "; ".join(errs[:3]), ["broken_widget_contract"]
    tests = [{"name": f"x={x}", "js": _drive(x) + _expect(y, f"x={x}")} for x, y in h["cases"]]
    x0, y0 = h["start"]
    tests.append({"name": "reset", "js": "var b=doc.getElementById('w0-reset');if(!b)return 'no #w0-reset';b.click();"
                  "await new Promise(r=>setTimeout(r,60));" + f"if(parseFloat(doc.getElementById('w0-in').value)!=={x0})return 'reset did not restore the input';"
                  + _expect(y0, "after reset")})
    out = run_widget_page(data, tests)
    good = sum(1 for t in out["tests"] if t["ok"])
    problems = [t["detail"] for t in out["tests"] if not t["ok"]] + out["errors"]
    return not problems, 0.5 * good / len(tests) if problems else 1.0, "; ".join(map(str, problems[:3])) or "ok", ["broken_widget_contract"] if problems else []


def check_widget_test(h: dict[str, Any], data: Any) -> Verdict:
    """A test is good only if it accepts the right widget and rejects every broken one."""
    js = str(data.get("test") or "") if isinstance(data, dict) else ""
    if not js.strip():
        return _bad_json()
    bad = []
    for name, script in h["widgets"].items():
        out = run_widget_page({"heading": "", "html": h["html"], "script": script}, [{"name": name, "js": js}])
        if bool(out["tests"] and out["tests"][0]["ok"]) != (name == "right"):
            bad.append(name)
    why = "ok" if not bad else "wrong verdict on: " + ", ".join(bad)
    return not bad, 1.0 if not bad else 0.0, why, ["broken_widget_contract"] if bad else []


_UNSAYABLE = re.compile(r"[\\$^_{}=<>+*/|]")


def check_board_worked(h: dict[str, Any], data: Any) -> Verdict:
    beats = data.get("beats") if isinstance(data, dict) else None
    if not isinstance(beats, list) or not all(isinstance(b, dict) for b in beats):
        return _bad_json()
    if not 3 <= len(beats) <= 9:
        return False, 0.1, f"{len(beats)} beats (want 3 to 9)", ["whiteboard_lint_error"]
    if any(_UNSAYABLE.search(str(b.get("say") or "")) or not str(b.get("say") or "").strip() for b in beats):
        return False, 0.1, "a spoken line is empty or contains symbols", ["unsayable_narration_symbols"]
    lint = lint_board_script(data)
    if not lint["ran"]:
        raise MissingToolError("whiteboard linter: " + "; ".join(lint["problems"][:1]))
    if not lint["ok"]:
        return False, 0.2, "; ".join(lint["problems"][:3]), ["whiteboard_lint_error", "board_needed_repair"]
    written = [str(d.get("write") or d.get("formula") or "") for b in beats for d in (b.get("draw") or []) if isinstance(d, dict)]
    nums = [n for t in written for n in _numbers(t)]
    missing = [v for v in h["must_write"] if not any(_close(n, v, h) if "rel" in h else math.isclose(n, v, abs_tol=h["tol"]) for n in nums)]
    # A row of numbers is not a worked solution: every written line may carry only a few.
    if any(len(_numbers(t)) > 8 for t in written):
        return False, 0.2, "one board line lists too many numbers", ["wrong_calculation"]
    share = 1 - len(missing) / len(h["must_write"])
    return not missing, 1.0 if not missing else 0.2 + 0.4 * share, f"not on the board: {missing}" if missing else "ok", ["wrong_calculation"] if missing else []


_MANIM_RUNNER = '''
import json, sys
import numpy as np
from manim import *
config.dry_run = True
config.frame_rate = 5
config.pixel_width, config.pixel_height = 160, 90
config.verbosity = "ERROR"
config.progress_bar = "none"
BEAT = {beat!r}
MOVED = []
class Beat(Scene):
    def play(self, *a, **k):
        before = {{id(m): m.get_center().copy() for m in self.get_mobject_family_members()}}
        super().play(*a, **k)
        MOVED.append(max([float(np.linalg.norm(m.get_center() - before[id(m)])) for m in self.get_mobject_family_members() if id(m) in before] or [0.0]))
    def construct(self):
        ns = dict(globals()); ns["self"] = self
        exec(BEAT, ns)
        ax, dot = ns.get("axes"), ns.get("dot")
        at = [float(v) for v in ax.p2c(dot.get_center())[:2]] if ax is not None and dot is not None else None
        bars = list(ns.get("bars") or []) if not isinstance(ns.get("bars"), (int, float)) else []
        family = self.get_mobject_family_members()
        self.report = dict(bars=[[float(b.get_center()[0]), float(b.get_bottom()[1]), float(b.height)] for b in bars], bars_shown=bool(bars) and all(b in family for b in bars), at=at, moved=max(MOVED or [0.0]), shown=dot in self.get_mobject_family_members() if dot is not None else False)
s = Beat(); s.render()
print("{mark}" + json.dumps(s.report))
'''


def manim_python() -> str:
    return os.environ.get("QWEN_RL_MANIM_PYTHON") or sys.executable


@functools.lru_cache(maxsize=1)
def manim_available() -> bool:
    return run_python("import manim", timeout=90, python_bin=manim_python())["status"] == "ok"


def _run_beat(text: str) -> dict[str, Any] | Verdict:
    beat = re.sub(r"^```\w*\n|\n```\s*$", "", (text or "").strip())
    if "self.play" not in beat:
        return False, 0.0, "no self.play call", ["static_beat"]
    mark = "@@" + os.urandom(8).hex()
    res = run_python(_MANIM_RUNNER.format(beat=beat, mark=mark), timeout=90, python_bin=manim_python())
    if res["status"] == "skipped":
        raise MissingToolError("manim is not installed (" + res["stderr"] + ")")
    m = re.search(re.escape(mark) + r"(\{.*\})", res["stdout"])
    if not m:
        return False, 0.0, "the beat did not run: " + res["stderr"][-200:], ["invalid_manim_code"]
    return json.loads(m.group(1))


def check_manim_bars(h: dict[str, Any], text: str) -> Verdict:
    got = _run_beat(text)
    if isinstance(got, tuple):
        return got
    bars, want = got["bars"], h["values"]
    if len(bars) != len(want) or not got["bars_shown"]:
        return False, 0.2, f"`bars` has {len(bars)} bars on the screen, {len(want)} wanted", ["invalid_manim_code"]
    tall, top = max(b[2] for b in bars), max(want)
    if not 1.9 <= tall <= 5.1 or any(abs(b[2] / tall - v / top) > 0.02 for b, v in zip(bars, want)):
        return False, 0.4, "the heights are not in the ratio of the values", ["wrong_graph"]
    if max(b[1] for b in bars) - min(b[1] for b in bars) > 0.03 or any(a[0] >= b[0] for a, b in zip(bars, bars[1:])):
        return False, 0.4, "the bars do not stand on one line from left to right", ["wrong_graph"]
    return True, 1.0, "ok", []


def check_manim_dot(h: dict[str, Any], text: str) -> Verdict:
    got = _run_beat(text)
    if isinstance(got, tuple):
        return got
    if not got["at"] or not got["shown"]:
        return False, 0.2, "`axes` or `dot` is missing from the scene", ["invalid_manim_code"]
    if got["moved"] < 0.2:
        return False, 0.2, "nothing moves", ["static_beat"]
    ok = all(abs(a - b) <= t for a, b, t in zip(got["at"], h["end"], h.get("tol", [0.05, 0.05])))
    return ok, 1.0 if ok else 0.4, "ok" if ok else f"dot ends at {got['at']}, should be {h['end']}", [] if ok else ["wrong_calculation"]


def check_quote_or_absent(h: dict[str, Any], data: Any) -> Verdict:
    if not isinstance(data, dict):
        return _bad_json()
    found = {"true": True, "false": False}.get(str(data.get("found")).lower())
    if found is not h["found"]:
        return False, 0.0, "wrong verdict", ["hallucinated_unstated_fact" if found else "missed_mistake"]
    if not found:
        return True, 1.0, "ok", []
    q = " ".join(str(data.get("quote") or "").split())
    ok = 5 <= len(q.split()) <= 80 and q in " ".join(h["text"].split()) and h["term"].lower() in q.lower()
    return ok, 1.0 if ok else 0.3, "ok" if ok else "the quote is not an exact sentence of the passage with the term", [] if ok else ["hallucinated_unstated_fact"]


def _squash(s: str) -> str:
    return " ".join(s.split())


def check_html_structure(h: dict[str, Any], text: str) -> Verdict:
    raw = re.sub(r"^```\w*\n|\n```\s*$", "", (text or "").strip())
    soup = BeautifulSoup(raw, "html.parser")
    if any(isinstance(n, NavigableString) and n.strip() for n in soup.contents):
        return False, 0.0, "text outside any block", ["invalid_plan_schema"]
    top = soup.find_all(recursive=False)
    want = h["blocks"]
    if len(top) != len(want):
        return False, 0.0, f"{len(top)} blocks, the source has {len(want)}", ["invalid_plan_schema"]
    bad = []
    for i, (el, (kind, src)) in enumerate(zip(top, want), 1):
        tag_ok = {
            "prose": el.name == "p",
            "code": el.name == "pre" and el.find("code") is not None,
            "formula": el.name == "div" and "formula" in (el.get("class") or []),
            "table": el.name == "table",
            "list": el.name in ("ul", "ol"),
        }[kind]
        got = el.get_text()
        if kind == "code":
            text_ok = got.strip("\n").rstrip() == src.strip("\n").rstrip()
        elif kind == "formula":
            text_ok = _squash(got).replace("$", "").strip() == _squash(src)
        elif kind == "table":
            rows = [[_squash(c.get_text()) for c in r.find_all(["td", "th"])] for r in el.find_all("tr")]
            text_ok = rows == [list(r) for r in src]
        elif kind == "list":
            text_ok = [_squash(li.get_text()) for li in el.find_all("li")] == list(src)
        else:
            text_ok = _squash(got) == _squash(src)
        if not (tag_ok and text_ok and el.get("data-section") == f"s{i}"):
            bad.append(f"block {i} ({kind}): " + ("wrong tag" if not tag_ok else "text changed" if not text_ok else "wrong data-section"))
    return not bad, 1.0 if not bad else 0.5 * (1 - len(bad) / len(want)), "; ".join(bad[:3]) or "ok", ["changed_untouched_text"] if bad else []


def tool_status() -> dict[str, bool]:
    """Which executed checks can run on this machine."""
    try:
        browser = run_widget_page({"heading": "", "html": "<p id='w0-x'>1</p>", "script": ""}, [{"name": "t", "js": "return null;"}])["tests"][0]["ok"]
    except MissingToolError:
        browser = False
    return {"browser": browser, "board": bool(shutil.which("node")), "manim": manim_available()}
