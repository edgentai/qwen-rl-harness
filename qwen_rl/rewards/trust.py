"""Which jobs code alone may reward, and which need the calibrated judge.

EXACT: the check proves the answer right (a recomputed number, executed code, a unique edit).
Every other job is GATED: code can only catch faults such as a wrong length, a leaked id or broken
JSON. A list of the right words passes those checks, so a gated job earns reward only when the
calibrated judge (or the simulated student) has scored it. Without one it is left out of training.
"""

from __future__ import annotations

from typing import Any

EXACT_JOBS = frozenset({
    # from the books
    "find_mistake", "long_mistakes", "code_output", "chapter_check", "surgical_delete_sentence",
    "surgical_insert_after", "surgical_replace_note", "book_chat", "quote_or_absent", "html_structure",
    # numbers made by code (generator/jobs/computed.py)
    "calculate", "calculate_with_code", "find_wrong_line", "widget_function", "widget_fix_function",
    "widget_live", "widget_write_test", "board_worked", "manim_dot",
})

# What each executed check needs on this machine. A missing tool is an error, never a pass or a fail.
REQUIRED_TOOLS = {
    "widget_live": "browser", "widget_write_test": "browser", "widget_build": "browser",
    "board_worked": "board", "whiteboard": "board", "manim_dot": "manim",
}


class MissingToolError(RuntimeError):
    """A checker cannot run here, so nothing can be said about the answer."""


def needs_judge(task: dict[str, Any]) -> bool:
    return task["job"] not in EXACT_JOBS
