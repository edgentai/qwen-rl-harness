"""Code-made tasks: a right answer passes, cheats fail. Chrome, node and Manim are really run."""

import json
import random
import re
import shutil

import pytest

from qwen_rl.generator.jobs import computed as C
from qwen_rl.generator.learners import sample_learner
from qwen_rl.rewards import computed_checks as K
from qwen_rl.rewards.code_checks import evaluate_deterministic
from qwen_rl.rewards.widget_check import browser_widget_check

LEARNER = sample_learner(random.Random(0))
TOOLS = K.tool_status()
browser = pytest.mark.skipif(not TOOLS["browser"], reason="needs node, ws and Chrome")
board = pytest.mark.skipif(not TOOLS["board"], reason="needs node")
manim = pytest.mark.skipif(not TOOLS["manim"], reason="needs manim (QWEN_RL_MANIM_PYTHON)")


def gate(task, answer):
    task = json.loads(json.dumps(task))  # as it comes back from the tasks file
    return evaluate_deterministic(task, answer if isinstance(answer, str) else json.dumps(answer)).gate


def widget(job, seed):
    c = C._function_case(random.Random(seed))
    return C._widget(random.Random(seed), LEARNER, job), c


def cheats(task):
    """Answers that know the prompt but did not do the work."""
    return ["", task["prompt"], "{}", "banana", json.dumps({"python_code": "print('ALL_PASS')", "wrong_line": 99, "found": "maybe", "beats": [], "test": "return null;"})]


@pytest.mark.parametrize("make", [C._calculate, C._wrong_line, pytest.param(C._board, marks=board), pytest.param(C._manim, marks=manim),
                                  pytest.param(lambda r, l: C._widget(r, l, "widget_function"), marks=browser)])
def test_cheats_fail(make):
    rng = random.Random(3)
    for _ in range(6):
        if t := make(rng, LEARNER):
            assert not any(gate(t, a) for a in cheats(t))


def test_calculations_and_wrong_lines():
    rng = random.Random(5)
    clean = 0
    for _ in range(120):
        t = C._calculate(rng, LEARNER)
        want = t["hidden"]["expected"]
        assert gate(t, {k: round(v, 4) for k, v in want.items()}) == 1
        assert gate(t, {k: v + 1 for k, v in want.items()}) == 0
        t = C._wrong_line(rng, LEARNER)
        if not t:
            continue
        h = t["hidden"]
        clean += h["wrong_line"] == 0
        assert gate(t, {"wrong_line": h["wrong_line"], "fixed_py": h["expected_py"]}) == 1
        assert gate(t, {"wrong_line": (h["wrong_line"] + 1) % 4, "fixed_py": h["expected_py"]}) == 0
    assert 5 < clean < 50


def test_the_wrong_line_is_really_wrong_and_the_others_are_right():
    from qwen_rl.rewards.derivation_check import safe_eval_math
    rng = random.Random(8)
    for _ in range(150):
        if not (t := C._wrong_line(rng, LEARNER)):
            continue
        lines = [x.lstrip("= ") for x in re.findall(r"\d\. \$\$ (.*) \$\$", t["prompt"])]
        if r"\frac{d}" in lines[0]:
            lines, first = lines[1:], 2
        else:
            first = 1
        p = t["hidden"]["test_points"][0]
        vals = [safe_eval_math(C._tex_to_py(x), p) for x in lines]
        truth = [v for i, v in enumerate(vals, first) if i != t["hidden"]["wrong_line"]]
        assert max(truth) - min(truth) < 1e-6 * max(1, abs(truth[0])), t["prompt"]


def test_widget_functions():
    for seed in range(12):
        t, c = widget("widget_function", seed)
        code = "import math\ndef value(x):\n    return " + repr({x: c["right"](x) for x in range(21)}) + "[x]"
        assert gate(t, {"python_code": code}) == 1
        t, c = widget("widget_fix_function", seed)
        assert gate(t, {"python_code": t["hidden"]["buggy"]}) == 0, "the buggy code must fail"


@browser
def test_live_widget_must_work_in_a_browser():
    t, c = widget("widget_live", 4)
    x0 = t["hidden"]["start"][0]
    good = {"heading": "h", "html": C._PAGE.format(x0=x0), "css": "", "script": C._page_script(c["right_js"], x0), "explanation": "Move x."}
    assert gate(t, good) == 1
    assert gate(t, {**good, "script": C._page_script(c["right_js"], x0, live=False)}) == 0, "dead slider"
    assert gate(t, {**good, "script": C._page_script(c["wrong_js"], x0)}) == 0, "wrong rule"


@browser
def test_a_widget_test_must_tell_right_from_broken():
    t, c = widget("widget_write_test", 6)
    good = ("var i=doc.getElementById('w0-in'),o=doc.getElementById('w0-out');for(const [x,y] of " + json.dumps([[x, c["right"](x)] for x in range(21)]) +
            "){i.value=x;i.dispatchEvent(new win.Event('input'));if(Math.abs(parseFloat(o.textContent)-y)>0.011)return 'wrong at '+x;}return null;")
    assert gate(t, {"test": good}) == 1
    assert gate(t, {"test": "return null;"}) == 0
    assert gate(t, {"test": "return 'always wrong';"}) == 0


@browser
def test_a_test_that_passes_on_a_dead_widget_is_rejected():
    w = {"html": C._PAGE.format(x0=3), "script": C._page_script("2*x", 3), "test": "return null;"}
    ok, errs = browser_widget_check(w)
    assert not ok and "script removed" in errs[-1]


def _solution(nums):
    beats = [{"say": "We write the next result on the board.", "draw": [{"write": f"step {i + 1}: {n:.2f}", "id": f"a{i}", "at": "top-left" if i % 3 == 0 else f"below:a{i - 1}"}]}
             for i, n in enumerate(nums)]
    for i in range(3, len(beats), 3):
        beats[i]["board"] = "new"
    while len(beats) < 3:
        beats.append({"say": "So that is the answer.", "draw": [{"underline": "a0"}]})
    return {"title": "Solution", "beats": beats}


@board
def test_board_needs_every_result():
    rng = random.Random(2)
    for _ in range(12):
        t = C._board(rng, LEARNER)
        nums = t["hidden"]["must_write"]
        r = evaluate_deterministic(t, json.dumps(_solution(nums)))
        assert r.gate == 1, r.why
        assert gate(t, _solution(nums[:-1] + [nums[-1] + 7])) == 0


@manim
def test_manim_dot_must_move_and_arrive():
    t = C._manim(random.Random(1), LEARNER)
    x1, y1 = t["hidden"]["end"]
    base = "axes = Axes(x_range=[-3, 3], y_range=[-20, 20], tips=False)\ndot = Dot(axes.c2p(0, 0))\nself.add(axes, dot)\n"
    r = evaluate_deterministic(t, base + f"self.play(dot.animate.move_to(axes.c2p({x1}, {y1})))")
    assert r.gate == 1, r.why
    assert gate(t, base + f"self.play(dot.animate.move_to(axes.c2p({x1}, {y1 + 1})))") == 0
    assert gate(t, base + f"dot.move_to(axes.c2p({x1}, {y1}))\nself.play(Wait(0.2))") == 0, "a jump is not a move"
    assert gate(t, "# title: a\n# narration: b\nself.play(Rotate(x))") == 0


def test_html_structure_catches_an_unescaped_less_than():
    h = {"blocks": [["prose", "Rows a & b."], ["formula", "m<T"], ["code", "if a < b:\n    pass"], ["table", [["x", "y"], ["1", "2"]]], ["list", ["one", "two"]]]}
    t = {"family": "narration", "job": "html_structure", "hidden": h}
    good = ('<p data-section="s1">Rows a &amp; b.</p>\n<div class="formula" data-section="s2">$$m&lt;T$$</div>\n<pre data-section="s3"><code>if a &lt; b:\n    pass</code></pre>'
            '<table data-section="s4"><tr><th>x</th><th>y</th></tr><tr><td>1</td><td>2</td></tr></table><ul data-section="s5"><li>one</li><li>two</li></ul>')
    assert gate(t, good) == 1
    assert gate(t, good.replace("m&lt;T", "m<T")) == 0
    assert gate(t, good.replace("one", "won")) == 0
    assert gate(t, good.replace("s3", "s4")) == 0


def test_quote_must_come_from_the_passage():
    t = {"family": "core_skills", "job": "quote_or_absent", "hidden": {"found": True, "term": "hash table", "text": "A hash table stores keys and values. It is fast."}}
    assert gate(t, {"found": True, "quote": "A hash table stores keys and values."}) == 1
    assert gate(t, {"found": True, "quote": "The hash table is a very good idea."}) == 0
    assert gate(t, {"found": False, "quote": ""}) == 0


def test_book_lookup_must_find_the_term():
    lines = ["intro"] * 8 + ["the gradient is here"] + ["more"] * 8
    t = {"family": "teaching_chat", "job": "book_chat", "hidden": {"expect_tool_call": True, "keyword": "gradient", "book_lines": lines}}
    assert gate(t, ">>> grep gradient") == 1
    assert gate(t, ">>> grep banana") == 0
    assert gate(t, ">>> read 1-17") == 0


def test_formulas_read_cleanly():
    assert C._tidy("5x + 3 = 2x + -12, y = 2x + (1), x^2 + (-3)x + (2)") == "5x + 3 = 2x - 12, y = 2x + 1, x^2 - 3x + 2"
    assert C._tidy("(x + 2)^2 + (-3)^2") == "(x + 2)^2 + (-3)^2"
