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
    # one problem rule in many forms (generator/jobs/from_problems.py)
    "what_if", "solve_backwards", "mark_student_work", "board_mark_step", "board_repair", "board_point", "board_graph", "board_continue",
    "widget_two_inputs", "widget_stepper", "widget_compare", "speak_line", "manim_bars",
    # pictures at the whiteboard that code knows (generator/jobs/from_pictures.py)
    "board_system", "board_table", "board_schedule", "board_network", "board_amounts", "board_fix_fact", "board_fix_layout", "board_ask_part",
    "board_derive",
    # one passage of an open book in many forms (generator/jobs/from_passages.py)
    "pick_heading", "next_paragraph", "place_sentence", "order_paragraphs", "html_repair", "board_timeline",
})

# What each executed check needs on this machine. A missing tool is an error, never a pass or a fail.
REQUIRED_TOOLS = {
    "widget_live": "browser", "widget_write_test": "browser", "widget_build": "browser",
    "widget_two_inputs": "browser", "widget_stepper": "browser", "widget_compare": "browser",
    "board_worked": "board", "whiteboard": "board", "board_mark_step": "board", "board_repair": "board", "board_graph": "board",
    "board_continue": "board", "board_timeline": "board",
    **dict.fromkeys(("board_system", "board_table", "board_schedule", "board_network", "board_amounts", "board_fix_fact", "board_fix_layout", "board_ask_part"), "board"),
    **dict.fromkeys(("board_deep", "board_why", "board_breaks", "board_myth", "board_deepen", "board_derive"), "board"),
    **dict.fromkeys(("board_explain", "board_flow", "board_compare", "board_term", "board_formula", "board_argument", "board_example", "board_still_stuck"), "board"),
     "manim_dot": "manim", "manim_bars": "manim",
}


class MissingToolError(RuntimeError):
    """A checker cannot run here, so nothing can be said about the answer."""


def needs_judge(task: dict[str, Any]) -> bool:
    return task["job"] not in EXACT_JOBS
