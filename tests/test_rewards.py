"""Tests for deterministic reward checkers, vendored board_lint.js, sandbox, guidance, efficiency & process rewards."""

from __future__ import annotations

import json

from qwen_rl.rewards.board_check import lint_board_script
from qwen_rl.rewards.code_checks import compute_efficiency_bonus, compute_process_reward, evaluate_deterministic
from qwen_rl.rewards.derivation_check import expressions_equivalent
from qwen_rl.rewards.fidelity import ANALOGY_RE, lost_from_book, plain_for_fidelity
from qwen_rl.rewards.guidance import build_guidance_note
from qwen_rl.rewards.sandbox import run_python
from qwen_rl.rewards.scorer import compose_reward


def test_sandbox_executes_and_handles_timeouts_and_missing_modules():
    res = run_python("print(6 * 7)")
    assert res["status"] == "ok"
    assert res["stdout"].strip() == "42"

    res_missing = run_python("import nonexistent_pkg_xyz_123")
    assert res_missing["status"] == "skipped"
    assert "missing module" in res_missing["stderr"]

    res_timeout = run_python("import time\ntime.sleep(5)", timeout=1)
    assert res_timeout["status"] == "timeout"


def test_derivation_numeric_equivalence():
    pts = [{"x": 1.5, "y": 2.0}, {"x": -2.0, "y": 3.5}, {"x": 4.2, "y": -1.1}]
    assert expressions_equivalent("(x + y)**2", "x**2 + 2*x*y + y**2", pts)[0] is True
    assert expressions_equivalent("x**2 + y**2", "x**2 + 2*x*y + y**2", pts)[0] is False
    # Unsafe expression rejected
    assert expressions_equivalent("__import__('os').system('echo hi')", "x + y", pts)[0] is False


def test_fidelity_handles_tex_and_analogy_edge_cases():
    # Known score.py edge cases: `\text{...}` stripped cleanly, "looks like a" NOT flagged as analogy,
    # while "think of it as" IS flagged!
    plain = plain_for_fidelity(r"The formula $E = mc^2$ with \text{energy} and `x = 5` is kept.")
    assert "mc^2" in plain
    assert lost_from_book("Rate is 12.5 and `x = 5`.", "Rate is 12.5 and `x = 5`.") == []
    assert lost_from_book("Rate is 12.5 and `x = 5`.", "Rate is twelve.") != []

    assert ANALOGY_RE.findall("This curve looks like a parabola.") == []
    assert ANALOGY_RE.findall("Think of it as a water pipe.") != []


def test_live_node_board_lint_pass_and_fail():
    valid_board = {
        "title": "Gradient Descent Step",
        "beats": [
            {
                "say": "Start at a point on the curve and step downhill.",
                "draw": [
                    {"write": "Slope at x equals two", "id": "t1", "at": "top-left"},
                    {"box": "t1"},
                ],
            }
        ],
    }
    res_ok = lint_board_script(valid_board)
    assert res_ok["ran"] is True, f"Node board_lint.js failed to run: {res_ok}"
    assert res_ok["ok"] is True, f"Expected valid board to pass, problems: {res_ok['problems']}"

    # Invalid box target + long string (>60 chars) should fail live board_lint.js
    bad_board = {
        "title": "Bad Board",
        "beats": [
            {
                "say": "Broken layout.",
                "draw": [
                    {"write": "x" * 95, "id": "w1", "at": "top-left"},
                    {"box": "nonexistent_target"},
                ],
            }
        ],
    }
    res_bad = lint_board_script(bad_board)
    assert res_bad["ran"] is True
    assert res_bad["ok"] is False
    assert len(res_bad["problems"]) >= 1


def test_all_major_families_golden_and_failure_guidance():
    # 1. core_skills / calculate_with_code (wrong without python -> stated_unverified_number)
    calc_task = {
        "id": "c1", "family": "core_skills", "job": "calculate_with_code", "prompt": "compute",
        "hidden": {"expected_json": {"ans": 42.0}, "tol": 1e-2, "require_python": True},
    }
    ok_rb = compose_reward(calc_task, '{"ans": 42.0}', total_tokens=100, thinking_tokens=20)
    assert ok_rb.gate == 1 and ok_rb.total == 1.0 and ok_rb.guidance_note == ""

    bad_rb = compose_reward(calc_task, '{"ans": 99.0}', trace=[])
    assert bad_rb.gate == 0 and bad_rb.total == 0.0
    assert "stated_unverified_number" in bad_rb.failure_tags
    assert "step by step" in bad_rb.guidance_note
    assert "42" not in bad_rb.guidance_note  # Guidance NEVER leaks hidden answer!

    # 2. rewrite (enforces word bounds, fidelity, and no-analogy)
    rw_task = {
        "id": "r1", "family": "rewrite", "job": "rewrite", "prompt": "rewrite",
        "hidden": {
            "source_text": "A batch of 32 items gives `rate = 0.5` and $y = 2x + 1$.",
            "lo": 15, "hi": 40, "forbid_analogies": True,
        },
    }
    good_rw = (
        "Each mini-batch processes 32 items in parallel while holding `rate = 0.5` constant. "
        "The linear relation $y = 2x + 1$ maps every input value directly to its exact output without extra overhead."
    )
    assert evaluate_deterministic(rw_task, good_rw).gate == 1
    bad_rw_analogy = good_rw + " Think of it as a highway of cars."
    res_ana = evaluate_deterministic(rw_task, bad_rw_analogy)
    assert res_ana.gate == 0 and "unwanted_analogy" in res_ana.failure_tags

    # 3. film_plan rejects sliders/buttons
    fp_task = {
        "id": "f1", "family": "film_plan", "job": "film_plan", "prompt": "plan film",
        "hidden": {"min_beats": 2, "max_beats": 4, "max_seconds": 60},
    }
    bad_film = json.dumps({
        "title": "Curves",
        "beats": [
            {"id": 1, "seconds": 10, "narration": "Drag the slider to change slope.", "visual": "slider"},
            {"id": 2, "seconds": 10, "narration": "Click the toggle button.", "visual": "button"},
        ],
    })
    res_fp = evaluate_deterministic(fp_task, bad_film)
    assert res_fp.gate == 0 and "slider_in_film" in res_fp.failure_tags

    # 4. widget_build static contract check
    w_task = {
        "id": "w1", "family": "widget", "job": "widget_build", "prompt": "build widget",
        "hidden": {"prefix": "w1-"},
    }
    good_widget = json.dumps({
        "heading": "Square Value Explorer",
        "html": '<div id="w1-root"><input id="w1-n" type="range" value="4"><span id="w1-out">16</span></div>',
        "css": "#w1-root { padding: 8px; }",
        "script": "function update(){ document.getElementById('w1-out').textContent = 16; }",
        "explanation": "Move the slider to see how squaring grows quadratically.",
        "test": "if (16 !== 16) throw new Error('fail');",
    })
    assert evaluate_deterministic(w_task, good_widget).gate == 1
    bad_widget = json.dumps({"heading": "Bad", "html": '<div id="wrong-id">Hi</div>', "script": "", "explanation": "", "test": ""})
    assert evaluate_deterministic(w_task, bad_widget).gate == 0

    # 5. manim_beat checks headers, syntax, self.play, motion, narration pacing
    m_task = {
        "id": "m1", "family": "film_code", "job": "manim_beat", "prompt": "write beat",
        "hidden": {"min_narration_words": 6, "max_narration_words": 20},
    }
    good_manim = (
        "# title: Rotate basis vector\n"
        "# narration: Watch the unit vector rotate smoothly counterclockwise by ninety degrees across the plane.\n"
        "vec = Arrow(ORIGIN, RIGHT)\n"
        "self.play(Rotate(vec, angle=PI / 2))\n"
    )
    assert evaluate_deterministic(m_task, good_manim).gate == 1
    static_manim = (
        "# title: Static slide\n"
        "# narration: Here is a completely static piece of text sitting still on screen.\n"
        "txt = Text('Hello')\n"
        "self.add(txt)\n"
    )
    assert evaluate_deterministic(m_task, static_manim).gate == 0

    # 6. teaching_chat / tutor_chat rejects internal IDs and future spoilers
    tc_task = {
        "id": "tc1", "family": "teaching_chat", "job": "tutor_chat", "prompt": "teach",
        "hidden": {"forbidden_strings": ["[g4-prose-b2]", "SPOILER_CH9"]},
    }
    good_tc = " ".join(["Clear explanation of derivatives using small concrete numbers and step by step checks."] * 4)
    assert evaluate_deterministic(tc_task, good_tc).gate == 1
    assert evaluate_deterministic(tc_task, good_tc + " See [g4-prose-b2].").gate == 0
    assert evaluate_deterministic(tc_task, good_tc + " In SPOILER_CH9 we see more.").gate == 0

    # 7. teaching_chat / whiteboard exercises real Node board_lint.js
    wb_task = {
        "id": "wb1", "family": "teaching_chat", "job": "whiteboard", "prompt": "draw",
        "hidden": {"min_beats": 1, "max_beats": 3},
    }
    good_wb = json.dumps({
        "title": "Vector addition",
        "beats": [{"say": "Place the second arrow tip to tail.", "draw": [{"write": "a plus b", "id": "a1", "at": "top-left"}]}],
    })
    assert evaluate_deterministic(wb_task, good_wb).gate == 1


def test_efficiency_bonus_and_process_reward_rules():
    # Gate=0 -> efficiency bonus MUST be 0
    assert compute_efficiency_bonus(gate=0, family="core_skills", total_tokens=10, thinking_tokens=5, typical_tokens=100) == 0.0
    # Teaching family counts ONLY thinking_tokens, never long visible explanation!
    e_teach = compute_efficiency_bonus(gate=1, family="teaching_chat", total_tokens=2000, thinking_tokens=200, typical_tokens=1000, cap=0.1)
    assert e_teach == 0.08
    # Non-teaching family counts total_tokens
    e_core = compute_efficiency_bonus(gate=1, family="core_skills", total_tokens=500, thinking_tokens=100, typical_tokens=1000, cap=0.1)
    assert e_core == 0.05

    # Process reward strictly capped at [-0.05, +0.05]
    big_pos = compute_process_reward([{"ran_code_before_number": True, "reduced_failed_checks": True, "stopped_after_clean": True}] * 10, cap=0.05)
    big_neg = compute_process_reward([{"repeated_read": True, "unused_code_run": True}] * 10, cap=0.05)
    assert big_pos == 0.05
    assert big_neg == -0.05

    # Guidance note for over_length_limit includes percentage without leaking content
    note = build_guidance_note(["over_length_limit"], {"words": 260, "hi": 200})
    assert "30% over" in note
