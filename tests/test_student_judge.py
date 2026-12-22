"""Tests for Open Simulated Student (S) and Blind Swapped Open Pairwise Judge (J)."""

from __future__ import annotations

import pytest

from qwen_rl.rewards.judge import OpenPairwiseJudge, calibration_agreement, length_bias_correlation
from qwen_rl.rewards.student import QuizItem, SimulatedStudent


def test_simulated_student_gain_gate_baseline_and_leak_filter():
    # Rejects closed models
    with pytest.raises(ValueError):
        SimulatedStudent("claude-sonnet-4", lambda p: "42")

    # Fake student answers pre-quiz wrong (b=0.0), post-quiz right (a=1.0) -> gain=1.0
    def _fake_student(prompt: str) -> str:
        if "Teacher's explanation:" in prompt:
            return "The answer is 18 joules."
        return "I have no idea."

    student = SimulatedStudent("mlx-community/Qwen3-4B-4bit", _fake_student)
    pre = [QuizItem("What is work for F=3N, d=2m?", "6 joules", "pre")]
    post = [QuizItem("What is work for F=6N, d=3m?", "18 joules", "post")]

    # Gate == 0 -> score MUST be 0 (facts checked first!)
    res_g0 = student.score_explanation(
        learner_block="Class 8", explanation="Work = Force * Distance", pre_quiz=pre, post_quiz=post, gate_passed=0
    )
    assert res_g0 is not None and res_g0.score == 0.0

    # Gate == 1, clean lesson (does not leak "18 joules") -> gain = 1.0
    res_ok = student.score_explanation(
        learner_block="Class 8",
        explanation="Multiply force by distance in the direction of motion.",
        pre_quiz=pre,
        post_quiz=post,
        gate_passed=1,
    )
    assert res_ok is not None
    assert res_ok.before == 0.0 and res_ok.after == 1.0 and res_ok.score == 1.0
    assert res_ok.filtered_verbatim_leaks == 0

    # Anti-cheating: lesson verbatim leaks post-quiz answer ("18 joules") -> item filtered -> score 0
    res_leak = student.score_explanation(
        learner_block="Class 8",
        explanation="Just memorize that the answer is 18 joules!",
        pre_quiz=pre,
        post_quiz=post,
        gate_passed=1,
    )
    assert res_leak is not None
    assert res_leak.filtered_verbatim_leaks == 1
    assert res_leak.score == 0.0

    # High baseline drop (student already knows everything -> dropped_high_baseline=True)
    smart = SimulatedStudent("mlx-community/Qwen3-4B-4bit", lambda p: "6 joules")
    res_hi = smart.score_explanation(
        learner_block="PhD", explanation="Work = F * d", pre_quiz=pre, post_quiz=post, gate_passed=1
    )
    assert res_hi is not None and res_hi.dropped_high_baseline is True and res_hi.score == 0.0


def test_open_pairwise_judge_safeguards_swap_consistency_and_calibration():
    # Judge MUST NOT be Qwen or closed model
    with pytest.raises(ValueError):
        OpenPairwiseJudge("mlx-community/Qwen4-35B-A3B-4bit", lambda p: '{"winner":"A"}')
    with pytest.raises(ValueError):
        OpenPairwiseJudge("gemini-2.5-pro", lambda p: '{"winner":"A"}')

    # Uncalibrated judge blocked when enforce_calibration=True
    uncal = OpenPairwiseJudge("mlx-community/Mistral-Small-3.2-24B-Instruct-4bit", lambda p: '{"winner":"A"}', calibrated=False)
    with pytest.raises(RuntimeError):
        uncal.compare_blind(task_prompt="Explain X", rubric=["Clarity"], candidate="Good", baseline="Bad")

    # Order-consistent judge: always picks whichever slot contains "CLEAR_STEP"
    def _consistent_fn(prompt: str) -> str:
        _, _, rest = prompt.partition("## Response A")
        resp_a, _, resp_b = rest.partition("## Response B")
        if "CLEAR_STEP" in resp_a:
            return '{"winner": "A", "reason": "Clear step"}'
        if "CLEAR_STEP" in resp_b:
            return '{"winner": "B", "reason": "Clear step"}'
        return '{"winner": "tie", "reason": "Equal"}'

    judge = OpenPairwiseJudge("mlx-community/Mistral-Small-3.2-24B-Instruct-4bit", _consistent_fn, calibrated=True)
    v_win = judge.compare_blind(task_prompt="Explain X", rubric=["Clarity"], candidate="CLEAR_STEP", baseline="Muddled")
    assert v_win.score == 1.0 and v_win.consistent is True

    v_lose = judge.compare_blind(task_prompt="Explain X", rubric=["Clarity"], candidate="Muddled", baseline="CLEAR_STEP")
    assert v_lose.score == 0.0 and v_lose.consistent is True

    # Position-biased judge (always picks A regardless of swap) -> MUST resolve to tie (0.5)!
    biased = OpenPairwiseJudge("mlx-community/gemma-3-27b-it-4bit", lambda p: '{"winner": "A"}', calibrated=True)
    v_bias = biased.compare_blind(task_prompt="Explain X", rubric=["Clarity"], candidate="C", baseline="B")
    assert v_bias.score == 0.5 and v_bias.consistent is False

    # Calibration agreement 80% gate & length bias correlation
    cal_pass = calibration_agreement(["A"] * 8 + ["B"] * 2, ["A"] * 10)
    assert cal_pass["passed"] is True and cal_pass["agreement"] == 0.8
    cal_fail = calibration_agreement(["A"] * 7 + ["B"] * 3, ["A"] * 10)
    assert cal_fail["passed"] is False

    r_len = length_bias_correlation([100, 200, 300, 400], [0.1, 0.4, 0.7, 1.0])
    assert r_len > 0.99
