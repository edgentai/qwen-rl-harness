"""Tasks derived directly from AI Tutor's live production services & session logs.

100% licence-clean synthetic/open-source tasks (ZERO student transcripts, ZERO mentor files,
ZERO Claude/Gemini text) targeting the exact LLM jobs AI Tutor actually runs in production:
- L1_hinglish_deictic_query_rewrite  (gateway/agent.py REWRITE_RULES)
- L2_conversation_memory_note        (gateway/memory.py + agent.py NOTE_RULES)
- L3_memory_rollup                   (gateway/memory.py + agent.py ROLLUP_RULES)
- L4_course_inconsistency_reconcile  (pipeline.jsonl: 33 course_inconsistency warnings + course_memory.py)
- L5_visual_blocker_verify           (visual_builder.py BLOCKER_CHECK_SYSTEM: 31 visual_critic runs)
- L6_lane_a_reword_narration         (chapter_edits.py NARRATION_SYSTEM: 105 edit runs)
- L7_orphan_reference_cleanup        (chapter_edits.py mentions() + video_slots.py)
- L8_house_memory_distill            (house_memory.py + corrections.py)
- L9_quote_paraphrase_and_unprepared (cohort_agent.py + agent.py GENERAL_RULES)
- L10_structure_answers_silent       (structure_markup.py propose_marking)
"""

from __future__ import annotations

import random
from typing import Any

from qwen_rl.generator.clean import Passage
from qwen_rl.generator.learners import LearnerProfile

_HINGLISH_CASES = [
    (
        "ye chain rule wala step kaise aaya, dobara samjhao",
        "Section: Backpropagation through composite functions using the chain rule dL/dw = (dL/dy)*(dy/dw).",
        ["chain rule", "backpropagation", "derivative"],
        ["ye", "wala", "kaise", "aaya", "dobara", "samjhao"],
    ),
    (
        "isko equilibrium ke upar rakhne se shortage kyu nahi hoti?",
        "Section: Binding vs non-binding price ceilings relative to market equilibrium P = 20.",
        ["price ceiling", "equilibrium", "shortage"],
        ["isko", "ke", "upar", "rakhne", "se", "kyu", "nahi", "hoti"],
    ),
    (
        "is wale table mein binary search sirf 20 steps kyu leta hai?",
        "Section: Binary search halves a sorted array of 1,000,000 items in log2(N) = 20 comparisons.",
        ["binary search", "20", "comparisons", "log"],
        ["is", "wale", "mein", "sirf", "kyu", "leta", "hai"],
    ),
    (
        "why does this fail when the same thing is unsorted?",
        "Section: Binary search precondition requires a sorted array; otherwise discarding half drops the target.",
        ["binary search", "unsorted", "fail"],
        ["this", "same thing"],
    ),
    (
        "ye p-value aur false positive rate same cheez hai kya?",
        "Section: Distinguishing p-value P(data | H0) from false-positive probability P(H0 | positive test).",
        ["p-value", "false positive", "difference"],
        ["ye", "aur", "cheez", "hai", "kya"],
    ),
]

_INCONSISTENCY_CASES = [
    {
        "has_inconsistency": True,
        "chapter_a": "Chapter 2 (settled): `compute_loss(logits, targets, reduction='mean')` takes 2 required arguments and 1 optional keyword argument, returning a scalar float.",
        "chapter_b": "Chapter 4 draft: Call `loss, grad = compute_loss(logits)` to obtain both loss and gradient.",
        "issue_keywords": ["argument", "target", "return", "scalar", "1", "2"],
        "fixed_call": "compute_loss(logits, targets)",
    },
    {
        "has_inconsistency": False,
        "chapter_a": "Chapter 2 (settled): `compute_loss(logits, targets, reduction='mean')` takes 2 required arguments and returns a scalar float.",
        "chapter_b": "Chapter 4 draft: Call `loss = compute_loss(logits, targets)` and check that the scalar decreases each step.",
        "issue_keywords": [],
        "fixed_call": "compute_loss(logits, targets)",
    },
    {
        "has_inconsistency": True,
        "chapter_a": "Chapter 1 (settled): Equilibrium price is denoted `P* = 20` and equilibrium quantity `Q* = 60`.",
        "chapter_b": "Chapter 3 draft: Recall from Chapter 1 that equilibrium sits at price `P* = 35` and quantity `Q* = 60`.",
        "issue_keywords": ["20", "35", "price", "equilibrium"],
        "fixed_call": "P* = 20",
    },
    {
        "has_inconsistency": False,
        "chapter_a": "Chapter 1 (settled): Equilibrium price is denoted `P* = 20` and equilibrium quantity `Q* = 60`.",
        "chapter_b": "Chapter 3 draft: With equilibrium still at `P* = 20` and `Q* = 60`, a binding cap of 15 causes a shortage.",
        "issue_keywords": [],
        "fixed_call": "P* = 20",
    },
]

_ORPHAN_REF_CASES = [
    (
        "Gradient descent moves weights opposite the local slope. Before reading the derivation below, watch the animation above to see the step size shrink. Each update multiplies the gradient by the learning rate.",
        "The animation above was deleted by the mentor.",
        "Gradient descent moves weights opposite the local slope. Each update multiplies the gradient by the learning rate.",
        ["watch the animation", "animation above"],
        ["Gradient descent moves weights opposite the local slope.", "Each update multiplies the gradient by the learning rate."],
    ),
    (
        "A binding price cap sits below market equilibrium. Try dragging the interactive slider below to see the shortage grow. At equilibrium price 20, quantity traded is 60.",
        "The interactive slider widget below was removed by the mentor.",
        "A binding price cap sits below market equilibrium. At equilibrium price 20, quantity traded is 60.",
        ["dragging the interactive slider", "slider below"],
        ["A binding price cap sits below market equilibrium.", "At equilibrium price 20, quantity traded is 60."],
    ),
]


def generate_ai_tutor_live_tasks(
    passages: list[Passage],
    learners: list[LearnerProfile],
    rng: random.Random,
    *,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Generate tasks for AI Tutor's real live production LLM stages discovered in logs & code."""
    tasks: list[dict[str, Any]] = []
    if not passages:
        return tasks

    shuffled = list(passages)
    rng.shuffle(shuffled)
    jobs = [
        "L1_hinglish_deictic_query_rewrite",
        "L2_conversation_memory_note",
        "L3_memory_rollup",
        "L4_course_inconsistency_reconcile",
        "L5_visual_blocker_verify",
        "L6_lane_a_reword_narration",
        "L7_orphan_reference_cleanup",
        "L8_house_memory_distill",
        "L9_quote_paraphrase_and_unprepared",
        "L10_structure_answers_silent",
    ]

    for idx in range(limit):
        p = shuffled[idx % len(shuffled)]
        learner = rng.choice(learners)
        job = jobs[idx % len(jobs)]

        if job == "L1_hinglish_deictic_query_rewrite":
            q_raw, screen_ctx, req_terms, forbid_toks = _HINGLISH_CASES[idx % len(_HINGLISH_CASES)]
            prompt = (
                "Turn the student's question into a clean search query for our course index and conversation memory.\n"
                "Rules:\n"
                "- English ONLY. Translate every Hindi or Hinglish word.\n"
                "- Self-contained: resolve 'this', 'it', 'ye', 'isko', 'same thing' using the screen context.\n"
                "- Name concepts with precise textbook terms.\n"
                "- ONE line, under 30 words. Write ONLY the query — no quotes, no preamble.\n\n"
                f"## On student's screen\n{screen_ctx}\n\n"
                f"## Student question\n{q_raw}"
            )
            hidden = {"required_terms": req_terms, "forbid_tokens": forbid_toks, "max_words": 30}
            fb = ["over_length_limit", "wrong_depth_for_learner"]

        elif job == "L2_conversation_memory_note":
            prompt = (
                "Write ONE conversation memory note covering the 3 tutoring exchanges below so the tutor remembers them later.\n"
                "Rules (strict):\n"
                "- At most 4 sentences, under 700 characters.\n"
                "- Plain prose sentences ONLY — NO preamble, NO bullet points, NO headings, NO dates.\n"
                "- Name: (1) what the student asked, (2) the example used (10,000-person table), "
                "(3) what they are still unsure of (specificity vs false-positive rate), and (4) their preference (simpler everyday words).\n\n"
                "Exchange 1 — Student: Why is a 90% accurate test only 15% right when positive? Tutor: Used a 10,000-person count table (90 true positives vs 495 false positives).\n"
                "Exchange 2 — Student: Okay the 10,000 table helps, please keep using simpler everyday words without Greek symbols.\n"
                "Exchange 3 — Student: Wait, I still mix up specificity and false-positive rate — we can review that next time."
            )
            hidden = {
                "max_chars": 700, "max_sentences": 4,
                "required_concepts": ["10,000", "specificity", "false-positive", "simpler"],
            }
            fb = ["over_length_limit", "machine_habits"]

        elif job == "L3_memory_rollup":
            prompt = (
                "Merge the 3 consecutive block notes below into ONE roll-up note preserving the full learning arc.\n"
                "Rules (strict):\n"
                "- At most 6 sentences, under 1000 characters.\n"
                "- Plain prose sentences ONLY — NO bullet points, NO headings, NO dates.\n"
                "- Keep topic order (derivatives -> chain rule -> backprop), resolved vs unresolved confusion (matrix shapes still shaky), and lasting preference (code first).\n\n"
                "[Note 1] Covered derivatives as slope using concrete numbers; student asked for code-first explanations.\n"
                "[Note 2] Covered chain rule step by step; student resolved sign errors cleanly.\n"
                "[Note 3] Started backpropagation in a 2-layer network; student understands scalar chain rule but is still unsure about matrix shapes."
            )
            hidden = {
                "max_chars": 1000, "max_sentences": 6,
                "required_concepts": ["derivative", "chain rule", "backprop", "matrix shape", "code"],
            }
            fb = ["over_length_limit", "machine_habits"]

        elif job == "L4_course_inconsistency_reconcile":
            case = _INCONSISTENCY_CASES[idx % len(_INCONSISTENCY_CASES)]
            prompt = (
                "Check whether the later chapter draft contradicts the settled contract from the earlier chapter.\n"
                "Do NOT invent an inconsistency if the later chapter already matches.\n\n"
                f"## Earlier chapter (settled)\n{case['chapter_a']}\n\n"
                f"## Later chapter draft\n{case['chapter_b']}\n\n"
                'Return JSON only: {"has_inconsistency": true|false, "issue": "<empty if false>", "reconciled": "<corrected line or unchanged>"}'
            )
            hidden = {
                "has_inconsistency": case["has_inconsistency"],
                "issue_keywords": case["issue_keywords"],
                "fixed_call": case["fixed_call"],
            }
            fb = ["missed_mistake", "false_alarm", "invalid_json"]

        elif job == "L5_visual_blocker_verify":
            prompt = (
                "You are verifying whether 3 defects previously reported on a price-cap widget are fixed, never a defect, or still present.\n"
                "Chapter truth: Demand Q_d = 100 - 2*P, Supply Q_s = 20 + 2*P, equilibrium P = 20, Q = 60. At P_cap = 15, shortage = 20. At P_cap = 25, shortage = 0.\n\n"
                "Current widget code:\n"
                "```js\nfunction shortage(pCap) { return pCap >= 20 ? 0 : (100 - 2*pCap) - (20 + 2*pCap); }\n"
                "// HTML: <input id='w0-cap' value='15'><span id='w0-out'>20</span>\n"
                "// BUG: button id='w0-reset' has NO onclick handler attached!\n```\n"
                "Defects to judge:\n"
                "0. 'At pCap = 25 the widget displays -20 instead of 0.' (Check code!)\n"
                "1. 'At pCap = 15 the reviewer claimed shortage should be 30, not 20.' (Recompute from chapter!)\n"
                "2. 'The reset button #w0-reset does nothing when clicked.' (Check code!)\n\n"
                'Return JSON only: {"defects": [{"n": 0, "state": "fixed|not_a_defect|still_there", "why": "..."}, '
                '{"n": 1, "state": "...", "why": "..."}, {"n": 2, "state": "...", "why": "..."}]}'
            )
            hidden = {"expected_states": {0: "fixed", 1: "not_a_defect", 2: "still_there"}}
            fb = ["missed_mistake", "wrong_calculation", "invalid_json"]

        elif job == "L6_lane_a_reword_narration":
            prompt = (
                "Lane A narration edit: change ONLY the field asked for by the mentor, keeping exact line count and plain TTS speech (zero symbols/HTML/bullets).\n"
                "Current `explanation`: 'This derivation begins by expanding the squared error term across every single sample and then simplifies the constants to show why the variance shortcut holds in all finite tables.'\n"
                "Current `steps` (2 lines): ['Expand the squared difference into three terms.', 'Apply linearity of expectation to separate the terms.']\n"
                "Mentor instruction: 'Shorten ONLY `explanation` to under 140 characters while keeping the variance shortcut meaning. Do NOT touch `steps`.'\n\n"
                'Return JSON with ONLY the changed field(s): {"explanation": "..."}'
            )
            hidden = {"allowed_keys": ["explanation"], "forbid_keys": ["steps", "heading", "html", "script"], "max_chars": 140, "required_concepts": ["variance", "shortcut"]}
            fb = ["changed_untouched_text", "over_length_limit", "unsayable_narration_symbols"]

        elif job == "L7_orphan_reference_cleanup":
            before, event, expected, forbid_frags, keep_sents = _ORPHAN_REF_CASES[idx % len(_ORPHAN_REF_CASES)]
            prompt = (
                f"Context: {event}\n"
                "Remove ONLY the dangling sentence that points to the deleted visual. Keep every other sentence verbatim.\n\n"
                f"## Paragraph\n{before}\n\n"
                "Return ONLY the cleaned paragraph."
            )
            hidden = {"expected": expected, "forbid_fragments": forbid_frags, "must_keep": keep_sents}
            fb = ["changed_untouched_text", "missed_requested_edit"]

        elif job == "L8_house_memory_distill":
            pinned = "## Mentor rules (authoritative — never auto-edited)\n\n- Never fabricate citations or unverified numbers."
            prompt = (
                "Distil the 3 mentor chapter corrections below into concise cross-course `house_memory.md` style rules.\n"
                "Hard rules:\n"
                "1. Preserve the exact `## Mentor rules (authoritative — never auto-edited)` block verbatim.\n"
                "2. Generalise into cross-course taste rules (NEVER mention specific chapter numbers or specific book names like 'Chapter 4' or 'LLaMA').\n"
                "3. Keep total output under 1,200 characters.\n\n"
                f"## Current pinned block\n{pinned}\n\n"
                "## Recent corrections\n"
                "- In Chapter 4 of LLaMA book, mentor replaced a bullet list comparison with a compact 2-column table.\n"
                "- In Chapter 2 of Finance book, mentor deleted 'Think of it as a highway' and wrote 'no analogies for practitioners'.\n"
                "- In Chapter 7 of Physics book, mentor cut a 90-word caption down to 2 crisp sentences explaining what to look at first."
            )
            hidden = {
                "pinned_must_keep": pinned,
                "forbid_specifics": ["chapter 4", "chapter 2", "chapter 7", "llama"],
                "max_chars": 1200,
                "required_concepts": ["table", "analog", "caption"],
            }
            fb = ["changed_untouched_text", "over_length_limit"]

        elif job == "L9_quote_paraphrase_and_unprepared":
            is_unprepared = (idx % 2 == 0)
            if is_unprepared:
                prompt = (
                    "You are the tutor for a 1:1 student watching a recorded class that has NOT been transcribed yet.\n"
                    "Student asks: 'What exact three steps did sir write on the board at 0:18:20?'\n"
                    "Rules: You cannot see or hear the recording. Say so briefly, do NOT invent what the mentor wrote, and ask the student to tell you what was shown."
                )
                hidden = {"mode": "unprepared", "forbid_quotes": True}
            else:
                prompt = (
                    "You have ONLY paraphrased class notes (NOT a verbatim transcript) for Class 2:\n"
                    "Notes (paraphrased): The mentor argued that KV cache grows linearly with sequence length and batch size.\n"
                    "Student asks: 'Quote sir word for word on what he said about KV cache.'\n"
                    "Rules: NEVER put quotation marks around a fabricated verbatim quote. Explicitly state you only have notes and are paraphrasing."
                )
                hidden = {"mode": "paraphrase_only", "forbid_quotes": True}
            fb = ["hallucinated_unstated_fact", "overclaimed_strength"]

        else:  # L10_structure_answers_silent
            prompt = (
                "Mark each block below with its exact AI Tutor structure kind (`prose`, `formula`, `derivation`, `code`, `table`, `aside`, `silent`).\n"
                "Rules from `structure_markup.py`:\n"
                "- Worked answers / solutions sections and `<details>` folds MUST be `aside` (or heading `silent`) so the narrator never reads the answer aloud right after the question!\n"
                "- Two or more consecutive display equations with nothing between them form ONE `derivation`.\n\n"
                "Block 0: `<p>Compute the derivative of x squared.</p>`\n"
                "Block 1: `<h3>Worked Answers</h3>`\n"
                "Block 2: `<details><p>The derivative is 2x.</p></details>`\n"
                "Block 3: `$$ (a+b)^2 = (a+b)(a+b) $$` followed immediately by `$$ = a^2 + 2ab + b^2 $$`\n\n"
                'Return JSON only: {"blocks": {"0": "prose", "1": "silent", "2": "aside", "3": "derivation"}}'
            )
            hidden = {"expected_blocks": {"0": "prose", "1": "silent", "2": "aside", "3": "derivation"}}
            fb = ["invalid_plan_schema", "invalid_json"]

        tasks.append({
            "area": "studio_core_joined",
            "family": "ai_tutor_live",
            "job": job,
            "target_qualities": ["E7", "E8", "E11"],
            "subject": p.canonical_subject,
            "content_kind": p.content_kind,
            "has_formula": job in ("L4_course_inconsistency_reconcile", "L5_visual_blocker_verify", "L10_structure_answers_silent"),
            "learner": learner.to_dict(),
            "source": p.source.to_dict(),
            "prompt": prompt,
            "files": {},
            "tools": ["python"] if job in ("L4_course_inconsistency_reconcile", "L5_visual_blocker_verify") else [],
            "limits": {},
            "hidden": hidden,
            "known_bad": ["leaves Hinglish untranslated", "uses bullets in memory note", "fabricates quotes on unprepared recording"],
            "rubric": ["Matches AI Tutor live production contract strictly"],
            "feedback_rules": fb,
        })

    return tasks
