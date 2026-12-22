"""Joined multi-skill jobs (Catalogue §8: X1-X6).

Tests cross-stage consistency so single skills don't improve while whole lessons break:
- X1_full_section: explanation + block tags + spoken narration + 1 visual agreeing on names & numbers
- X2_text_widget_voice: text, widget brief, and narration without duplicating one another
- X3_right_medium: 5-way medium decision (prose, figure, widget, film, whiteboard)
- X4_fix_one_number_everywhere: propagate one corrected number across text, widget, test, and narration
- X5_lesson_then_chat: answer a follow-up using the lesson's exact notation and numbers
- X6_stuck_after_widget: student still stuck after widget -> raw whiteboard script (linted via Node)
"""

from __future__ import annotations

import random
from typing import Any

from qwen_rl.generator.clean import Passage
from qwen_rl.generator.learners import LearnerProfile

_FIVE_WAY_MEDIA = [
    ("Explaining a single concise definition with a concrete counterexample.", "prose"),
    ("Showing a static 4-box pipeline architecture where components do not move.", "figure"),
    ("Letting the student drag a price cap above and below equilibrium to watch shortage appear or vanish.", "widget"),
    ("Showing a secant line smoothly tilting into the tangent line as delta-x shrinks to zero over 20 seconds.", "film"),
    ("A student interrupts mid-lesson asking 'Wait, why did the sign flip on line 3 of that derivation?'", "whiteboard"),
]


def generate_joined_tasks(
    passages: list[Passage],
    learners: list[LearnerProfile],
    rng: random.Random,
    *,
    limit: int = 80,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    if not passages:
        return tasks
    shuffled = list(passages)
    rng.shuffle(shuffled)
    jobs = [
        "X1_full_section",
        "X2_text_widget_voice",
        "X3_right_medium",
        "X4_fix_one_number_everywhere",
        "X5_lesson_then_chat",
        "X6_stuck_after_widget",
    ]
    for idx in range(limit):
        p = shuffled[idx % len(shuffled)]
        learner = rng.choice(learners)
        job = jobs[idx % len(jobs)]

        if job == "X1_full_section":
            a, b = rng.randint(4, 9), rng.randint(3, 8)
            prod = a * b
            prompt = (
                f"Create one coherent mini-section teaching why a grid of {a} rows by {b} columns holds {prod} cells "
                f"for this learner. Every part MUST agree on the exact numbers ({a}, {b}, {prod}) and variable names.\n"
                "Return JSON only:\n"
                '{"explanation": "<60-140 words>", "block_kind": "prose|formula|derivation|figure", '
                '"spoken_narration": "<plain speech <=300 chars, NO symbols>", "visual_brief": "<1 sentence>"}'
            )
            hidden = {"numbers": [str(a), str(b), str(prod)], "valid_kinds": ["prose", "formula", "derivation", "figure"]}
            fb = ["unsayable_narration_symbols", "wrong_calculation"]

        elif job == "X2_text_widget_voice":
            prompt = (
                "Design three coordinated pieces for teaching a binding vs non-binding price cap (equilibrium P=20, Q=60):\n"
                "- `prose`: explains the economic cause (50-120 words)\n"
                "- `widget_action`: what the learner drags/tests in the widget (1-2 sentences)\n"
                "- `voice`: short spoken setup pointing at the control (<=220 chars, plain speech, does NOT just repeat `prose`)\n\n"
                'Return JSON only: {"prose": "...", "widget_action": "...", "voice": "..."}'
            )
            hidden = {"max_voice_prose_overlap": 0.55, "required_numbers": ["20", "60"]}
            fb = ["repeated_same_explanation", "unsayable_narration_symbols"]

        elif job == "X3_right_medium":
            scenario, expected = _FIVE_WAY_MEDIA[idx % len(_FIVE_WAY_MEDIA)]
            prompt = (
                "Choose the single best teaching medium from the 5 options below:\n"
                "`prose`, `figure`, `widget`, `film`, `whiteboard`.\n\n"
                f"Situation: {scenario}\n\n"
                'Return JSON only: {"medium": "prose|figure|widget|film|whiteboard", "why": "<1-2 sentences>"}'
            )
            hidden = {"expected_medium": expected}
            fb = ["wrong_visual_medium", "slider_in_film"]

        elif job == "X4_fix_one_number_everywhere":
            old_n, new_n, mult = 12, 15, 4
            old_prod, new_prod = old_n * mult, new_n * mult
            prompt = (
                f"The base batch size changed from `{old_n}` to `{new_n}` (with {mult} micro-batches, total changes from {old_prod} to {new_prod}). "
                "Update ALL FOUR artefacts below consistently so ZERO stale numbers (`12` or `48`) remain anywhere:\n"
                f'- prose: "Each of the {mult} micro-batches holds {old_n} items, giving {old_prod} items per step."\n'
                f'- widget_default: {old_n}\n'
                f'- test_js: "if (total({old_n}, {mult}) !== {old_prod}) throw new Error(\'bad\');"\n'
                f'- spoken: "Four micro-batches of twelve give forty-eight items per step."\n\n'
                'Return JSON only: {"prose": "...", "widget_default": <int>, "test_js": "...", "spoken": "..."}'
            )
            hidden = {"new_n": new_n, "new_prod": new_prod, "stale": [str(old_n), str(old_prod), "twelve", "forty-eight"]}
            fb = ["wrong_calculation", "unsayable_narration_symbols"]

        elif job == "X5_lesson_then_chat":
            prompt = (
                "Read the lesson notation below, then answer the student's follow-up chat question using the EXACT "
                "same symbol names (`eta` for learning rate, `g_t` for gradient) and numbers (`eta = 0.05`, `g_t = 4`, step = `0.20`) "
                "without switching notation (40-130 words).\n\n"
                "Lesson: We update weight `w` using `w_new = w - eta * g_t`. With `eta = 0.05` and `g_t = 4`, the step size is `0.20`.\n"
                "Student: Wait, if `g_t` doubles to `8`, how much does `w` move now?"
            )
            hidden = {"required_tokens": ["eta", "g_t", "0.4"], "lo": 30, "hi": 145}
            fb = ["wrong_calculation", "wrong_depth_for_learner"]

        else:  # X6_stuck_after_widget
            prompt = (
                "The student just played with a slider widget for projectile motion (`v = 20 m/s`, `30 deg`, vertical speed `10 m/s`, "
                "horizontal speed `17.3 m/s`, total flight time `2.04 s`, range `35.3 m`), and says: "
                "'I moved the slider, but I still don't get why doubling ONLY the sideways speed does not change how long the ball stays in the air.'\n\n"
                "Switch to a valid FlowBoard JSON whiteboard script (4 to 6 beats, plain spoken `say` <=35 words, clean layout, zero overlap) "
                "that teaches WHY vertical and horizontal motion are independent.\n"
                'Return JSON only: {"title": "...", "beats": [{"say": "...", "draw": [...]}]}'
            )
            hidden = {"min_beats": 4, "max_beats": 6, "lint_with_node": True, "required_concepts": ["vertical", "gravity", "time", "sideways", "horizontal"]}
            fb = ["whiteboard_lint_error", "unsayable_narration_symbols", "repeated_same_explanation"]

        tasks.append({
            "area": "studio_core_joined",
            "family": "joined",
            "job": job,
            "target_qualities": ["E2", "E7", "E10"],
            "subject": p.canonical_subject,
            "content_kind": p.content_kind,
            "has_formula": job in ("X4_fix_one_number_everywhere", "X5_lesson_then_chat"),
            "learner": learner.to_dict(),
            "source": p.source.to_dict(),
            "prompt": prompt,
            "files": {},
            "tools": [],
            "limits": {},
            "hidden": hidden,
            "known_bad": ["inconsistent numbers across artefacts", "repeats prose verbatim in voice", "invalid JSON or board lint error"],
            "rubric": ["All joined artefacts stay factually and notationally consistent"],
            "feedback_rules": fb,
        })

    return tasks
