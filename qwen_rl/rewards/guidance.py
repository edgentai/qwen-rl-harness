"""Procedural targeted-guidance feedback writer (Section 16 of RL_FINETUNING_GUIDE.md).

Rule: feedback says WHAT TO DO, never the hidden answer — otherwise Qwen learns to guess.
"""

from __future__ import annotations

from typing import Any

FEEDBACK_TEMPLATES: dict[str, str] = {
    "stated_unverified_number": "Work the calculation out step by step before you state any number.",
    "wrong_calculation": "Recompute every arithmetic step and verify your result before answering.",
    "did_not_stop": "All checks already pass. Stop immediately and hand in the work.",
    "repeated_read": "You have already read or counted this with nothing changed. Make the edit now.",
    "over_length_limit": "This exceeds the requested word limit. Cut repeated ideas first while keeping every formula, code block, and number intact.",
    "under_length_limit": "This is shorter than the requested length. Expand the core explanation with concrete steps without padding.",
    "changed_untouched_text": "Change ONLY the exact sentence or passage named in the instruction; leave every other character verbatim.",
    "missed_requested_edit": "Carry out the exact edit requested in the instruction before finishing.",
    "lost_book_content": "Keep every formula, code block, and numerical fact from the source passage intact.",
    "unwanted_analogy": "This learner asked for direct technical prose with no analogies or metaphors. Remove figurative comparisons.",
    "skipped_algebra_step": "This learner cannot follow that algebraic jump. Show the intermediate step explicitly.",
    "wrong_algebra_step": "Check each sign and algebraic factor carefully (test with concrete numbers) before writing the step.",
    "repeated_same_explanation": "The student did not follow your earlier explanation. Switch to a genuinely different approach (e.g., a small worked number example).",
    "agreed_with_wrong_premise": "The student's premise is false. Correct the misconception directly and kindly before explaining the true mechanism.",
    "slider_in_film": "A film is watched passively and cannot contain sliders or viewer controls. Show the change over time instead.",
    "wrong_visual_medium": "Match the medium to the teaching need: static structure -> diagram, learner-controlled parameter -> widget, continuous motion over time -> film.",
    "missing_visual": "Add a clear diagram or interactive widget where a picture explains the idea better than prose alone.",
    "unsayable_narration_symbols": "Spoken fields are read aloud by TTS. Write plain English words only, with zero TeX, HTML tags, or raw math symbols.",
    "generic_heading": "Replace the generic heading with a specific name describing what this block actually shows.",
    "long_raw_decimal": "Round long decimals (4+ decimal places) into natural spoken phrasing instead of strings of digits.",
    "whiteboard_lint_error": "Plan the whiteboard layout cleanly: keep each `write` short (<=60 chars), use valid `part` strings, and start a new board instead of crowding.",
    "leaked_internal_id": "Never print internal block ids like `[g4-prose-b2]` to the student. Name the section or table in plain words.",
    "spoiled_future_chapter": "Do not reveal content from chapters marked `(not yet reached)`. Give only the intuition needed right now.",
    "did_not_lookup_book": "You have not read the book lines yet. Use `>>> grep` or `>>> read` first before answering.",
    "missing_class_citation": "Cite the exact class number and timestamp (e.g. `(Class 2, 0:24:10)`) when answering from a recorded class.",
    "wrong_depth_for_learner": "Match answer depth to the question: short and direct for quick checks, structured step-by-step for deep 'why/how' questions.",
    "misread_quantity": "State precisely what the ratio or rate measures; do not confuse per-parameter counts, bandwidth, capacity, or base rates.",
    "hallucinated_unstated_fact": "The source passage does not state this fact. Say plainly that the passage does not contain the answer.",
    "missed_mistake": "Verify every single calculation line by line rather than skimming.",
    "false_alarm": "Do not report a mistake unless the printed result genuinely disagrees with the recomputed value.",
    "missed_defect": "Scan the whole draft systematically for placeholders, unclosed code fences, stray headings, and leaked IDs.",
    "invalid_json": "Return ONLY a single valid JSON object matching the exact schema requested, with no extra prose.",
    "invalid_plan_schema": "Ensure every section_id appears exactly once with a valid action and positive integer target_words.",
    "broken_widget_contract": "Prefix all HTML IDs as specified, include an interactive control, and verify your JS test against the real formula.",
    "invalid_manim_code": "Include `# title:` and `# narration:` headers and valid Python Manim code using `self.play(...)`.",
    "static_beat": "Avoid static text slides; animate a genuine visual transformation or motion with `self.play(...)`.",
    "wrong_code_trace": "Trace every variable state line by line carefully instead of guessing the printed output.",
    # Guide §16 W1-W8 & Catalogue §9 feedback templates
    "choppy_notes_prose": "This reads like notes. Join the ideas so that each sentence leads smoothly to the next.",
    "broken_edit_grammar": "Read the whole sentence again after changing part of it so grammar and verb agreement hold.",
    "overclaimed_strength": "The source is less certain than this. Keep its exact claim strength without inflating hedges.",
    "false_simplification": "Your simplification dropped a real condition or exception and became false. Keep the exception.",
    "removed_unrequested_block": "Put back what the instruction did not ask you to cut.",
    "false_equality_approx": "Test every equality with numbers before writing '='. State dropped terms explicitly or use approximate wording.",
    "copied_wrong_brief": "Check the brief's formula before you use it. If it is wrong, say so and correct it.",
    "copied_source_verbatim": "Rewrite in fresh teaching prose suited to this learner rather than copying source sentences verbatim.",
    "changed_good_text": "This passage is already accurate and clear. Leave it unchanged instead of inventing unnecessary edits.",
    "sight_dependent_description": "Describe every number and structure completely for a blind learner without phrases like 'as you can see' or 'shown above'.",
    "machine_habits": "Remove empty AI openers, decorative triple lists, and 'not just X, it is Y' phrasing; write plain specific sentences.",
    "board_needed_repair": "Produce clean raw FlowBoard JSON that passes layout checks directly with zero automatic repairs.",
    "wrong_target_on_board": "Look for the line where that value is worked out for the first time, and point there.",
    "wrong_system_drawing": "List every part, the frame it stands in and every arrow of the text first. Then draw exactly these, and write the asked numbers into their boxes.",
    "wrong_cells": "Work out every cell from the rule of the table, one row after the other, before you fill it in.",
    "wrong_schedule": "Work out the start and the end of every bar from what it has to wait for, and draw it from exactly there to there.",
    "wrong_network": "Draw every connection of the text once with its number, find the way step by step on paper, and go over exactly those edges.",
    "wrong_bars": "Work out each amount first, start the axis at zero, and give every bar the name used in the text.",
    "work_not_shown": "Write the calculation that was asked for as a line with all its numbers and its result, not only the result.",
    "edit_not_placed": "Copy the old text character for character from the board, long enough to appear only once and no longer than the mistake needs.",
    "no_drawing": "Choose one drawing that shows the idea itself, a table, a diagram, a schedule or a curve, and explain along it.",
    "wiped_the_drawing": "Leave the drawing on the board. Mark the part the question is about, and write beside it.",
    "wrong_graph": "Calculate the value for each point before you draw it, cover the whole range, and label the axes.",
    "wrong_spoken_number": "Say each number and each operation once, in the order they are written.",
    "gave_the_answer_away": "A hint points to the next move. Leave the final result for the learner to find.",
    "wrong_order": "Look for what each paragraph takes as already known: names introduced, words such as this or however, and the order of the argument.",
}


def build_guidance_note(failure_tags: list[str], details: dict[str, Any] | None = None) -> str:
    """Return a short procedural note for the teacher pass (empty string if no actionable tag)."""
    if not failure_tags:
        return ""
    notes: list[str] = []
    details = details or {}
    for tag in failure_tags[:2]:
        if tag == "over_length_limit" and details.get("words") and details.get("hi"):
            pct = max(1, round((details["words"] - details["hi"]) / max(details["hi"], 1) * 100))
            notes.append(
                f"This is {pct}% over the length limit ({details['words']} vs max {details['hi']} words). "
                "Cut repeated ideas first; keep every formula, code block, and number."
            )
        elif tag in FEEDBACK_TEMPLATES:
            notes.append(FEEDBACK_TEMPLATES[tag])
    return " ".join(dict.fromkeys(notes))
