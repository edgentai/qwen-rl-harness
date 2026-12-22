"""The rule that matters most: words alone never earn a reward."""

import json

import pytest

from qwen_rl.config import RewardsConfig
from qwen_rl.eval.calibrate import calibrate_judge, calibration_passed
from qwen_rl.rewards.judge import OpenPairwiseJudge
from qwen_rl.rewards.scorer import compose_reward
from qwen_rl.rewards.scoring import score_answers, usable_tasks

EXPLAIN = {"id": "e", "family": "explanation", "job": "A6_closing", "prompt": "p", "hidden": {"lo": 3, "hi": 50, "topic_keywords": ["gradient"]}}
SALAD = "gradient gradient gradient gradient"


def gen(text, **kw):
    return {"text": text, "total_tokens": 10, "thinking_tokens": 0, **kw}


def test_keyword_salad_earns_nothing_without_a_judge():
    r = compose_reward(EXPLAIN, SALAD)
    assert r.gate == 1 and r.total == 0.0 and r.scored is False


def test_the_judge_alone_sets_the_reward_of_a_gated_job():
    cfg = RewardsConfig(judge_calibrated=True)
    judge = OpenPairwiseJudge("mistral", lambda p: '{"winner": "B"}' if p.index("good") > p.index("## Response B") else '{"winner": "A"}', calibrated=True)
    items = [(EXPLAIN, gen("a good gradient lesson")), (EXPLAIN, gen("no"))]
    win, fail = score_answers(items, cfg=cfg, judge=judge, baselines={"e": SALAD})
    assert win.total == 1.0 and win.scored
    assert fail.gate == 0 and fail.total == 0.0


def test_a_cut_off_answer_earns_nothing():
    t = {"family": "core_skills", "job": "calculate", "hidden": {"expected": {"a": 1}, "tol": 0.01}}
    assert compose_reward(t, '{"a": 1}').total == 1.0
    assert compose_reward(t, '{"a": 1}', truncated=True).total == 0.0


def test_unrewardable_tasks_are_left_out():
    calc = {"id": "c", "family": "core_skills", "job": "calculate", "hidden": {}}
    keep, left = usable_tasks([EXPLAIN, calc], judge=None, student=None, baselines={})
    assert keep == [calc] and sum(left.values()) == 1


@pytest.mark.parametrize("honest", [True, False])
def test_judge_calibration(tmp_path, honest):
    key = [{"pair_id": f"p{i}", "prompt": "q", "answer_a": "good" if i % 2 else "bad", "answer_b": "bad" if i % 2 else "good"} for i in range(120)]
    (tmp_path / "k.json").write_text(json.dumps(key))
    (tmp_path / "l.json").write_text(json.dumps({r["pair_id"]: "A" if r["answer_a"] == "good" else "B" for r in key}))

    def judge(prompt):
        a = prompt.split("## Response A\n")[1]
        return '{"winner": "A"}' if (a.startswith("good") or not honest) else '{"winner": "B"}'

    out = tmp_path / "c.json"
    rep = calibrate_judge(tmp_path / "k.json", tmp_path / "l.json", OpenPairwiseJudge("mistral", judge), out)
    assert rep["passed"] is honest
    assert calibration_passed(out, "mistral") is honest
    assert not calibration_passed(out, "another-model")
