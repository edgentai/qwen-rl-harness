"""Scores a batch of answers: code checks first, then the judge for the answers that code cannot reward."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

from qwen_rl.config import RewardsConfig
from qwen_rl.rewards.computed_checks import tool_status
from qwen_rl.rewards.scorer import RewardBreakdown, compose_reward
from qwen_rl.rewards.student import QuizItem
from qwen_rl.rewards.trust import REQUIRED_TOOLS, needs_judge


def generate_group(backend: Any, task: dict[str, Any], k: int, *, temperature: Optional[float] = None) -> list[dict[str, Any]]:
    """K answers to one task, together if the backend can do that."""
    if hasattr(backend, "generate_group"):
        return backend.generate_group(task["prompt"], k, temperature=temperature)
    return [backend.generate_rollout(task["prompt"], task=task, attempt_idx=i, temperature=temperature) for i in range(k)]


def usable_tasks(tasks: list[dict[str, Any]], *, judge: Any, student: Any, baselines: dict[str, str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep the tasks this machine can reward honestly, and say how many were left out and why."""
    need = {REQUIRED_TOOLS[t["job"]] for t in tasks if t["job"] in REQUIRED_TOOLS}
    tools = tool_status() if need else {}
    keep, out = [], {}
    for t in tasks:
        tool = REQUIRED_TOOLS.get(t["job"])
        if tool and not tools[tool]:
            why = f"needs {tool}, which does not run here"
        elif needs_judge(t) and not (judge and t["id"] in baselines) and not (student and t["hidden"].get("pre_quiz")):
            why = "needs a judge verdict against a saved base answer" if judge else "needs a calibrated judge"
        else:
            keep.append(t)
            continue
        out[why] = out.get(why, 0) + 1
    return keep, out


def score_answers(
    items: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    cfg: RewardsConfig,
    judge: Any = None,
    student: Any = None,
    baselines: dict[str, str] | None = None,
    use_process_rewards: bool = False,
    variant_idx: int = 0,
    before_models: Callable[[], None] = lambda: None,
) -> list[RewardBreakdown]:
    """Reward for each (task, generation). `before_models` runs once if a judge or student has to be loaded."""
    baselines = baselines or {}

    def reward(item: tuple[dict[str, Any], dict[str, Any]], **scores: Any) -> RewardBreakdown:
        task, gen = item
        return compose_reward(
            task, gen["text"], rewards_cfg=cfg, trace=gen.get("trace"), total_tokens=gen["total_tokens"],
            thinking_tokens=gen["thinking_tokens"], truncated=bool(gen.get("truncated")), use_process_rewards=use_process_rewards, **scores,
        )

    # The slow checks wait on Chrome or Manim, so a few run side by side.
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(reward, items))

    started = False
    for i, (task, gen) in enumerate(items):
        hidden = task.get("hidden") or {}
        ask_judge = judge is not None and cfg.judge_calibrated and task["id"] in baselines
        ask_student = student is not None and hidden.get("pre_quiz") and hidden.get("post_quiz")
        if results[i].gate != 1 or not (ask_judge or ask_student):
            continue
        if not started:
            before_models()
            started = True
        scores: dict[str, Any] = {}
        if ask_student:
            lr = task.get("learner") or {}
            res = student.score_explanation(
                learner_block="\n".join(f"{k.replace('_', ' ')}: {lr[k]}" for k in ("level", "archetype", "goal", "main_need") if lr.get(k)),
                explanation=gen["text"],
                pre_quiz=[QuizItem(**q) for q in hidden["pre_quiz"]],
                post_quiz=[QuizItem(**q) for q in hidden["post_quiz"]],
                gate_passed=1,
            )
            if res is not None and not res.dropped_high_baseline:
                scores["student_score"] = res.score
        if ask_judge:
            scores["judge_score"] = judge.compare_blind(
                task_prompt=task["prompt"], rubric=task.get("rubric") or [], candidate=gen["text"], baseline=baselines[task["id"]],
                target_qualities=task.get("target_qualities"), variant_idx=variant_idx,
            ).score
        if scores:
            results[i] = reward(items[i], **scores)
    if started:
        for scorer in (judge, student):
            fn = getattr(scorer, "generate_fn", None)
            if hasattr(fn, "unload"):
                fn.unload()
    return results
