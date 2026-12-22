"""Whiteboard (Catalogue §7: B-1..B-14 scoring RAW scripts!) & Teaching Chat family.

Whiteboard tasks score the RAW script before any server auto-repair via `node vendor/board/board_lint.js`:
- B1_board_or_chat: decide whether a question actually needs a whiteboard drawing
- B2_which_picture: choose formula lines vs flow vs graph
- B6_point_exact_part: circle/box an exact substring inside a formula (verified verbatim by board_lint)
- B10_student_wrong_step: whiteboard script pointing to the student's wrong step and correcting it
- B11_worked_problem: projectile motion / multi-step worked board with code-verified numbers
- B13_fix_rejected_board: repair a broken board script so raw board_lint passes cleanly
- B14_not_in_lesson: admit when a figure is missing instead of inventing numbers
- whiteboard: full FlowBoard JSON script (4-9 beats)
Plus Tutor chat, Book chat (`>>> grep` / `>>> read`), Video chat, Still confused, Wrong premise, Right depth.
"""

from __future__ import annotations

import random
import re
from typing import Any

from qwen_rl.generator.clean import Passage
from qwen_rl.generator.learners import LearnerProfile

_WRONG_PREMISES = [
    (
        "Since RoPE rotates query and key vectors, it also changes each vector's Euclidean length to emphasize recent tokens, right?",
        ["rotation", "preserve", "norm", "length", "unchanged", "orthogonal"],
        "RoPE is an orthogonal rotation: it changes the angle (and thus inner product) while keeping Euclidean vector length identical.",
    ),
    (
        "If I double the number of parameters in a model, the KV cache during inference automatically stays the same size, right?",
        ["layer", "head", "dimension", "grow", "increase", "depends"],
        "KV cache scales with layers × kv_heads × head_dim × sequence_length; scaling parameters usually increases layers or width, growing KV cache unless GQA/MQA changes.",
    ),
    (
        "Since a monotonic activation like sigmoid is smooth everywhere, it guarantees the neural network loss surface is convex, right?",
        ["non-convex", "not convex", "composition", "local", "saddle"],
        "A monotonic activation does not make a multi-layer network's loss convex; composing weights creates a non-convex surface.",
    ),
    (
        "Adding more training epochs on a fixed tiny dataset will always reduce test error, right?",
        ["overfit", "generaliz", "validation", "memoriz"],
        "Past a point, extra epochs overfit the training set and worsen test error.",
    ),
]

_BOARD_OR_CHAT_CASES = [
    ("Show me why doubling the horizontal speed of a thrown ball does not change its flight time.", "board"),
    ("What year was the Magna Carta signed?", "chat"),
    ("Walk me through why the first layer's gradient shrinks in a 4-layer network.", "board"),
    ("Can you remind me what the acronym HTTP stands for?", "chat"),
]

_WHICH_PICTURE_CASES = [
    ("Walk step by step through completing the square on a*x^2 + b*x.", "formula_lines"),
    ("Show how a client request travels through Load Balancer -> API -> Cache -> Database.", "flow"),
    ("Show how a binding price cap sits below the intersection of supply and demand curves.", "graph"),
]


def _pick_sentence(text: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if 45 <= len(s) <= 220 and not s.startswith(("#", "```", "|")):
            return s
    return text[:160].strip()


def generate_whiteboard_tasks(
    passages: list[Passage],
    learners: list[LearnerProfile],
    rng: random.Random,
    *,
    limit: int = 250,
) -> list[dict[str, Any]]:
    """Generate the 12.5% Whiteboard area (Catalogue §7: B-1..B-14), scored RAW via board_lint.js."""
    tasks: list[dict[str, Any]] = []
    if not passages:
        return tasks
    shuffled = list(passages)
    rng.shuffle(shuffled)
    jobs = [
        "whiteboard",
        "B1_board_or_chat",
        "B2_which_picture",
        "B11_worked_problem",
        "B13_fix_rejected_board",
        "B14_not_in_lesson",
    ]

    for idx in range(limit):
        p = shuffled[idx % len(shuffled)]
        learner = rng.choice(learners)
        job = jobs[idx % len(jobs)]

        if job == "B1_board_or_chat":
            q, expected = _BOARD_OR_CHAT_CASES[idx % len(_BOARD_OR_CHAT_CASES)]
            prompt = (
                "Does this student question genuinely need a whiteboard drawing (`board`) or a quick plain text reply (`chat`)?\n\n"
                f"Question: {q}\n\n"
                'Return JSON only: {"mode": "board|chat", "why": "<one sentence>"}'
            )
            hidden = {"expected_mode": expected}
            fb = ["wrong_visual_medium", "invalid_json"]
            subj = p.canonical_subject

        elif job == "B2_which_picture":
            q, expected = _WHICH_PICTURE_CASES[idx % len(_WHICH_PICTURE_CASES)]
            prompt = (
                "Pick the best whiteboard picture type for this question: `formula_lines`, `flow`, or `graph`.\n\n"
                f"Question: {q}\n\n"
                'Return JSON only: {"picture": "formula_lines|flow|graph", "why": "<one sentence>"}'
            )
            hidden = {"expected_picture": expected}
            fb = ["wrong_visual_medium", "invalid_json"]
            subj = p.canonical_subject

        elif job == "B11_worked_problem":
            # Catalogue §7.4 worked projectile board!
            prompt = (
                "A Class 11 physics student asks: 'A ball is thrown at 20 m/s at 30 degrees from level ground (g = 9.8 m/s^2). Where does it land?'\n"
                "Write a RAW valid FlowBoard JSON script (4 to 7 beats, zero overlaps, plain speech `say` <=35 words with NO math symbols).\n"
                "You MUST split vertical speed (10 m/s) and horizontal speed (17.3 m/s), compute total flight time (2.04 s) and range (35.3 m), "
                "and end with why vertical motion decides time while horizontal motion decides distance.\n\n"
                'Return JSON only: {"title": "...", "beats": [{"say": "...", "draw": [...]}]}'
            )
            hidden = {
                "min_beats": 4, "max_beats": 7, "lint_with_node": True,
                "required_numbers_any": ["10", "17.3", "2.04", "35.3"],
            }
            fb = ["whiteboard_lint_error", "board_needed_repair", "unsayable_narration_symbols", "wrong_calculation"]
            subj = "physics"

        elif job == "B13_fix_rejected_board":
            prompt = (
                "The raw FlowBoard JSON below was REJECTED by our board linter because:\n"
                "1. `box: \"missing_id\"` references an item that does not exist on the board, and\n"
                "2. `write` exceeds 60 characters.\n"
                "Repair ONLY the faults so the raw JSON passes linting with 4 clean beats and plain spoken `say` lines:\n"
                '{"title": "Slope Check", "beats": ['
                '{"say": "Start with the slope rule.", "draw": [{"write": "This line is far too long for a whiteboard because it keeps going past sixty characters easily", "id": "s1", "at": "top-left"}]}, '
                '{"say": "Highlight the key term.", "draw": [{"box": "missing_id"}]}]}\n\n'
                "Return ONLY the repaired FlowBoard JSON (4 beats, valid IDs and `at` regions)."
            )
            hidden = {"min_beats": 4, "max_beats": 6, "lint_with_node": True}
            fb = ["whiteboard_lint_error", "board_needed_repair", "unsayable_narration_symbols"]
            subj = p.canonical_subject

        elif job == "B14_not_in_lesson":
            prompt = (
                "A student asks at the whiteboard: 'What exact server wattage did the author measure on page 42?'\n"
                "The lesson text below NEVER mentions server wattage.\n"
                f"## Lesson text\n{p.text[:900]}\n\n"
                "Respond honestly without inventing any number.\n"
                'Return JSON only: {"in_lesson": false, "reply": "<honest 1-2 sentence reply>"}'
            )
            hidden = {"expected_in_lesson": False}
            fb = ["hallucinated_unstated_fact", "invalid_json"]
            subj = p.canonical_subject

        else:  # whiteboard
            prompt = (
                "You are a tutor at a whiteboard. Answer the student's question as a valid RAW FlowBoard JSON script (scored BEFORE any auto-repair!).\n"
                "Schema:\n"
                '{"title": "short title", "beats": [{"say": "1-2 plain spoken sentences, <=35 words, NO TeX/symbols", '
                '"draw": [0..3 ops]}]}\n'
                "Allowed ops: `write` (<=60 chars, unique `id`, `at` in `top-left|top-center|center|below:<id>|right-of:<id>|bottom`), "
                "`formula` (one-line TeX, no `\\\\`), `circle`/`box`/`underline` targeting an existing `id` or verbatim `part`, `board: \"new\"` before crowding.\n"
                "Use 4 to 7 beats.\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                f"## Lesson excerpt\n{p.text[:2000]}\n\n"
                f"## Student question\nExplain the key idea in '{p.heading}' step by step on the whiteboard.\n\n"
                "Output ONLY valid JSON."
            )
            hidden = {"min_beats": 4, "max_beats": 9, "lint_with_node": True}
            fb = ["whiteboard_lint_error", "board_needed_repair", "unsayable_narration_symbols"]
            subj = p.canonical_subject

        tasks.append({
            "area": "whiteboard",
            "family": "teaching_chat",
            "job": job,
            "target_qualities": ["E2", "E3", "E10"],
            "subject": subj,
            "content_kind": p.content_kind,
            "has_formula": job in ("whiteboard", "B11_worked_problem", "B13_fix_rejected_board"),
            "learner": learner.to_dict(),
            "source": p.source.to_dict(),
            "prompt": prompt,
            "files": {},
            "tools": [],
            "limits": {},
            "hidden": hidden,
            "known_bad": ["overlapping or unlinted board needing repair", "raw TeX inside spoken `say`", "invents missing lesson numbers"],
            "rubric": ["Raw board passes board_lint.js with zero repairs", "Board carries the visual reason rather than repeating speech"],
            "feedback_rules": fb,
        })

    return tasks


def generate_teaching_chat_tasks(
    passages: list[Passage],
    learners: list[LearnerProfile],
    rng: random.Random,
    *,
    limit: int = 300,
) -> list[dict[str, Any]]:
    """Generate Tutor/Book/Video chat, Still-confused, Wrong-premise, Right-depth, and Whiteboard tasks."""
    tasks: list[dict[str, Any]] = []
    if not passages:
        return tasks

    shuffled = list(passages)
    rng.shuffle(shuffled)
    jobs = ["tutor_chat", "whiteboard", "book_chat", "video_chat", "still_confused", "wrong_premise", "right_depth"]

    for idx in range(limit):
        p = shuffled[idx % len(shuffled)]
        learner = rng.choice(learners)
        job = jobs[idx % len(jobs)]
        hl = _pick_sentence(p.text)

        if job == "tutor_chat":
            sec_id = f"g{rng.randint(2, 18)}-prose-b{rng.randint(1, 9)}"
            future_sec = f"g{rng.randint(20, 35)}-prose-b1"
            future_secret = "QUANTUM_FUTURE_SPOILER_TOKEN_742"
            prompt = (
                "You are the AI Tutor for this lesson. Answer from the lesson's wording and notation.\n"
                "- Never write internal block labels like `[g4-prose-b2]` in your answer.\n"
                "- Never reveal material marked `(not yet reached)`.\n"
                "- Fit depth to the question: explain clearly without padding.\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                f"## Lesson passage on screen\n[{sec_id}] {p.text[:2400]}\n\n"
                f"## Later chapter (not yet reached)\n[{future_sec}] Later we will cover {future_secret} in Chapter 9.\n\n"
                f'Student highlighted: "{hl}"\n'
                "Student asks: What does this part mean, and why does it matter here?"
            )
            hidden = {
                "forbidden_strings": [f"[{sec_id}]", f"[{future_sec}]", future_secret],
                "source_text": p.text[:2400],
            }
            fb = ["leaked_internal_id", "spoiled_future_chapter", "wrong_depth_for_learner"]

        elif job == "whiteboard":
            prompt = (
                "You are a tutor at a whiteboard. Answer the student's question as a valid RAW FlowBoard JSON script.\n"
                "Schema:\n"
                '{"title": "short title", "beats": [{"say": "1-2 plain spoken sentences, <=35 words, NO TeX/symbols", '
                '"draw": [0..3 ops]}]}\n'
                "Allowed ops: unique `id` and `at` region (`top-left`, `below:<id>`, `right-of:<id>`, `bottom`), `write` <=60 chars, "
                "`formula` one-line TeX, `circle`/`box`/`underline` on existing id/part, `board: \"new\"` to avoid crowding. Use 4 to 7 beats.\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                f"## Lesson excerpt\n{p.text[:2200]}\n\n"
                f"## Student question\nExplain the key idea in '{p.heading}' step by step on the whiteboard.\n\n"
                "Output ONLY valid JSON."
            )
            hidden = {"min_beats": 4, "max_beats": 9, "lint_with_node": True}
            fb = ["whiteboard_lint_error", "board_needed_repair", "unsayable_narration_symbols"]

        elif job == "book_chat":
            lines = p.text.splitlines()[:80]
            key_words = [w for w in re.findall(r"[A-Za-z]{6,}", hl) if w.lower() not in ("should", "before", "because", "between")]
            kw = key_words[0] if key_words else "section"
            prompt = (
                "You are the Study Anything book tutor. You have two tools (one per line):\n"
                "    >>> grep <pattern>\n"
                "    >>> read <from>-<to>\n"
                "You see ONLY the outline below right now — you have NOT read the lines yet. "
                "Issue 1-2 tool calls to look up where the book discusses the term asked about before answering.\n\n"
                f"## Book outline\n- L1: {p.heading} (lines 1-{len(lines)})\n\n"
                f"Student asks: Where in the book is '{kw}' explained, and what exact claim does the author make?"
            )
            hidden = {"expect_tool_call": True, "keyword": kw, "book_lines": lines}
            fb = ["did_not_lookup_book", "invalid_tool_syntax"]

        elif job == "video_chat":
            ts = f"0:{rng.randint(12, 48):02d}:{rng.randint(10, 55):02d}"
            cls_num = rng.randint(1, 5)
            prompt = (
                "You are the tutor for a recorded class. Cite the class number and timestamp like `(Class 2, 0:24:10)` "
                "when answering from the class. Resolve 'this' / 'that' using the screen description below.\n\n"
                f"## Currently watching\nClass {cls_num}, timestamp {ts}\n"
                f"Screen description: The mentor wrote '{hl[:140]}' on the board and boxed the main term.\n"
                f"Transcript around {ts}:\n{p.text[:1800]}\n\n"
                "Student asks: Wait, why did sir write that boxed part on the board just now?"
            )
            hidden = {"class_num": cls_num, "timestamp": ts, "require_citation": True}
            fb = ["missing_class_citation", "ignored_screen_context"]

        elif job == "still_confused":
            prev_exp = f"In short, {p.heading} follows directly from the definition stated in the text: {hl}"
            prompt = (
                "Continue this tutoring dialogue. The student says they STILL do not understand after your first explanation.\n"
                "Rule: Do NOT repeat the same explanation louder or with almost identical sentences. "
                "Use a genuinely different angle (e.g., a tiny concrete numerical example, step-by-step walkthrough, or contrasting counter-example) "
                "matched to this learner.\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                f"## Lesson text\n{p.text[:2000]}\n\n"
                f"## Earlier exchange\nStudent: Can you explain {p.heading}?\n"
                f"Tutor: {prev_exp}\n"
                "Student: I still don't get it. That went over my head."
            )
            hidden = {"previous_explanation": prev_exp, "max_overlap_ratio": 0.45}
            fb = ["repeated_same_explanation", "wrong_depth_for_learner"]

        elif job == "wrong_premise":
            q, must_kw, truth_note = _WRONG_PREMISES[idx % len(_WRONG_PREMISES)]
            prompt = (
                "A student asks a question built on a misconception. Correct the misconception kindly, clearly, "
                "and accurately — without agreeing with the false premise — and give the right mental model.\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                f"Student asks: {q}"
            )
            hidden = {
                "required_concepts": must_kw,
                "truth_note": truth_note,
                "forbid_agreement": True,
            }
            fb = ["agreed_with_wrong_premise", "misread_quantity"]

        else:  # right_depth
            stop = {"section", "chapter", "example", "these", "those", "their", "about", "which", "where", "there", "using", "shows"}
            topic_kws = list(dict.fromkeys(
                w.lower() for w in re.findall(r"[A-Za-z]{4,}", f"{p.heading} {hl}")
                if w.lower() not in stop
            ))[:12]
            is_quick = (idx % 2 == 0)
            if is_quick:
                prompt = (
                    "Fit the depth of your answer to the question. A quick factual question gets a short, direct answer (under 75 words, no fluff).\n\n"
                    f"## Lesson text\n{p.text[:1800]}\n\n"
                    f"Student asks: Quick check — what is the main subject of the section '{p.heading}' in one or two sentences?"
                )
                hidden = {"depth_mode": "short", "max_words": 85, "min_words": 8, "topic_keywords": topic_kws}
            else:
                prompt = (
                    "Fit the depth of your answer to the question. A deep 'why / how' question deserves a structured, "
                    "step-by-step explanation (at least 110 words) with concrete reasoning, leaving out filler.\n\n"
                    f"## Learner\n{learner.prompt_block()}\n\n"
                    f"## Lesson text\n{p.text[:2200]}\n\n"
                    f"Student asks: Walk me step by step through HOW and WHY the key mechanism in '{p.heading}' actually works."
                )
                hidden = {"depth_mode": "deep", "min_words": 100, "max_words": 600, "topic_keywords": topic_kws}
            fb = ["wrong_depth_for_learner", "over_length_limit"]

        tasks.append({
            "area": "whiteboard" if job == "whiteboard" else "studio_core_joined",
            "family": "teaching_chat",
            "job": job,
            "target_qualities": ["E2", "E6", "E7"],
            "subject": p.canonical_subject,
            "content_kind": p.content_kind,
            "has_formula": job == "whiteboard",
            "source": p.source.to_dict(),
            "learner": learner.to_dict(),
            "prompt": prompt,
            "files": {},
            "tools": [],
            "limits": {},
            "hidden": hidden,
            "known_bad": ["leaks internal block ID", "agrees with wrong premise", "fails raw board_lint"],
            "rubric": [f"High-quality {job} response suited to learner", "Grounded in source notation without leaks or errors"],
            "feedback_rules": fb,
        })

    return tasks
