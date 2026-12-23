"""Open-model simulated student reward S (Section 14 of RL_FINETUNING_GUIDE.md).

Protocol:
1. Give a smaller open model the learner profile + pre-lesson quiz -> baseline score `b`.
2. Drop topics where `b >= high_baseline_cutoff` (nothing left to teach).
3. Show the student Qwen's explanation, then ask NEW questions (fresh numbers/situations) -> `a`.
4. Anti-cheating: throw out any post-quiz item whose answer appears verbatim inside the lesson.
5. Normalized learning gain: S = max(0, (a - b) / (1 - b)).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

from qwen_rl.provenance import validate_open_model_id


@dataclass
class QuizItem:
    question: str
    expected_answer: str
    phase: str = "post"   # "pre" or "post"


@dataclass
class StudentScoreResult:
    score: float
    before: float
    after: float
    dropped_high_baseline: bool
    filtered_verbatim_leaks: int


def _normalize(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9.\-+]+", " ", (s or "").lower()).split())


_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def answer_matches(reply: str, expected: str) -> bool:
    """A number must be the last number of the reply, up to 1%; words must appear in it."""
    if _NUMBER.fullmatch(expected.strip()):
        said = _NUMBER.findall((reply or "").replace("\u2212", "-"))
        want = float(expected.replace(",", ""))
        return bool(said) and abs(float(said[-1].replace(",", "")) - want) <= max(0.01 * abs(want), 1e-9)
    e = _normalize(expected)
    r = _normalize(reply)
    if not e or not r:
        return False
    return e in r


def lesson_leaks_answer(lesson_text: str, expected_answer: str) -> bool:
    """True if the lesson states a multi-word/specific quiz answer verbatim."""
    e = _normalize(expected_answer)
    if len(e) < 6:
        return False
    return e in _normalize(lesson_text)


class SimulatedStudent:
    """Evaluates teaching effectiveness via pre/post quiz gain on an open model."""

    def __init__(
        self,
        model_id: str,
        generate_fn: Callable[[str], str],
        *,
        high_baseline_cutoff: float = 0.85,
    ):
        ok, why = validate_open_model_id(model_id, role="simulated_student")
        if not ok:
            raise ValueError(why)
        self.model_id = model_id
        self.generate_fn = generate_fn
        self.high_baseline_cutoff = high_baseline_cutoff

    def score_explanation(
        self,
        *,
        learner_block: str,
        explanation: str,
        pre_quiz: list[QuizItem],
        post_quiz: list[QuizItem],
        gate_passed: int,
    ) -> Optional[StudentScoreResult]:
        # Facts are checked first: a persuasive but factually wrong lesson scores 0.
        if gate_passed != 1:
            return StudentScoreResult(score=0.0, before=0.0, after=0.0, dropped_high_baseline=False, filtered_verbatim_leaks=0)
        if not pre_quiz or not post_quiz:
            return None

        # Pre-lesson quiz -> b
        pre_hits = 0
        for q in pre_quiz:
            prompt = (
                f"You are role-playing the student below. Answer concisely using ONLY what this student already knows.\n\n"
                f"{learner_block}\n\nQuestion: {q.question}\nAnswer:"
            )
            if answer_matches(self.generate_fn(prompt), q.expected_answer):
                pre_hits += 1
        b = pre_hits / len(pre_quiz)
        if b >= self.high_baseline_cutoff:
            return StudentScoreResult(score=0.0, before=b, after=b, dropped_high_baseline=True, filtered_verbatim_leaks=0)

        # Anti-cheating filter on post-quiz
        valid_post: list[QuizItem] = []
        leaks = 0
        for q in post_quiz:
            if lesson_leaks_answer(explanation, q.expected_answer):
                leaks += 1
            else:
                valid_post.append(q)
        if not valid_post:
            return StudentScoreResult(score=0.0, before=b, after=0.0, dropped_high_baseline=False, filtered_verbatim_leaks=leaks)

        # Post-lesson quiz -> a
        post_hits = 0
        for q in valid_post:
            prompt = (
                f"You are the student below. Carefully read the teacher's explanation, then answer the new question.\n\n"
                f"{learner_block}\n\nTeacher's explanation:\n{explanation}\n\nNew question: {q.question}\nAnswer:"
            )
            if answer_matches(self.generate_fn(prompt), q.expected_answer):
                post_hits += 1
        a = post_hits / len(valid_post)
        gain = max(0.0, (a - b) / max(1.0 - b, 1e-6))
        return StudentScoreResult(
            score=round(min(1.0, gain), 4),
            before=round(b, 4),
            after=round(a, 4),
            dropped_high_baseline=False,
            filtered_verbatim_leaks=leaks,
        )
