"""HTML tagging and spoken narration job family (Catalogue §4: H1-H13).

Covers:
- H1_name_block_kind: classify chapter blocks (prose/formula/derivation/code/table/figure/aside)
- H2_pause_or_flow: decide whether an equation stops the narrator or flows inline
- H3_derivation_or_not: distinguish linked 3+ line derivations from unrelated equation lists
- H5_say_formula: turn subject-specific formulas (chem, stats, logic, calculus) into plain speech
- H6_explain_pause: write spoken explanation (<600 chars) pointing at what is really in the block
- H7_line_messages: one spoken message per line (<300 chars) for a derivation
- H8_name_it_well: specific heading <70 chars, no math, no end punctuation
- H9_say_long_arithmetic: turn long decimal strings into natural speech gist
- H10_fix_sounds_wrong: fix "2-3", code names, brackets for TTS ear
- H12_repair_chapter: repair 1-2 planted HTML/narration faults without changing other blocks
- H13_leave_good_alone: negative control — clean tagged block must stay unchanged
- narration_formula / narration_code: original studio narration schema preserved
"""

from __future__ import annotations

import random
import re
from typing import Any

from qwen_rl.generator.clean import Passage
from qwen_rl.generator.learners import LearnerProfile
from qwen_rl.rewards import md_fences
from qwen_rl.rewards.fidelity import extract_numbers

_DISP_MATH = re.compile(r"\$\$(.+?)\$\$", re.S)

_SUBJECT_FORMULAS_H5 = [
    ("chemistry", r"2\mathrm{H}_2 + \mathrm{O}_2 \to 2\mathrm{H}_2\mathrm{O}", ["hydrogen", "oxygen", "water", "two"]),
    ("probability_statistics", r"P(A \mid B) = \frac{P(A \cap B)}{P(B)}", ["probability", "given", "divided"]),
    ("calculus_analysis", r"\forall \epsilon > 0,\ \exists \delta > 0", ["every", "epsilon", "exists", "delta", "greater", "zero"]),
    ("machine_learning_ai", r"\frac{\partial L}{\partial z_i} = p_i - y_i", ["partial", "derivative", "loss", "minus"]),
]

_BLOCK_KIND_CASES = [
    ("```python\nxs = [1, 2, 3]\nprint(sum(xs))\n```", "code"),
    ("| Model | Latency (ms) |\n| --- | --- |\n| Base | 12 |\n| Fast | 7 |", "table"),
    ("Step 1: $E[(X-\\mu)^2] = E[X^2 - 2\\mu X + \\mu^2]$\nStep 2: $= E[X^2] - 2\\mu E[X] + \\mu^2$\nStep 3: $= E[X^2] - (E[X])^2$", "derivation"),
    ("Historical note: Gauss used this shortcut at age ten (optional background reading, can be skipped).", "aside"),
    ("$$E = mc^2$$", "formula"),
]


def generate_narration_tasks(
    passages: list[Passage],
    learners: list[LearnerProfile],
    rng: random.Random,
    *,
    limit: int = 200,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    if not passages:
        return tasks

    candidates = list(passages)
    rng.shuffle(candidates)

    catalogue_jobs = [
        "H1_name_block_kind",
        "H2_pause_or_flow",
        "H3_derivation_or_not",
        "H5_say_formula",
        "H6_explain_pause",
        "H7_line_messages",
        "H8_name_it_well",
        "H9_say_long_arithmetic",
        "H10_fix_sounds_wrong",
        "H13_leave_good_alone",
        "narration_block",
    ]

    for idx in range(limit):
        p = candidates[idx % len(candidates)]
        learner = rng.choice(learners)
        job = catalogue_jobs[idx % len(catalogue_jobs)]

        if job == "H1_name_block_kind":
            snippet, expected_kind = _BLOCK_KIND_CASES[idx % len(_BLOCK_KIND_CASES)]
            prompt = (
                "Classify the single lesson block below into its narrator block kind:\n"
                "`prose`, `formula`, `derivation`, `code`, `table`, `figure`, or `aside`.\n\n"
                f"## Block\n{snippet}\n\n"
                'Return JSON only: {"kind": "<one of the 7 kinds>", "why": "<one sentence>"}'
            )
            hidden = {"expected_kind": expected_kind}
            fb = ["invalid_json", "wrong_visual_medium"]

        elif job == "H2_pause_or_flow":
            is_new_idea = (idx % 2 == 0)
            if is_new_idea:
                ctx = "We now introduce the core softmax cross-entropy gradient for the first time in the chapter: $$\\frac{\\partial L}{\\partial z_i} = p_i - y_i$$."
                expected = "pause"
            else:
                ctx = "Recall from two sentences earlier that the step size is simply $\\eta = 0.01$, which we plug right back in."
                expected = "flow"
            prompt = (
                "Should the narrator **pause** and explain this equation, or let it **flow** inline without stopping?\n"
                "Rule: a major new idea pauses; a brief restatement of an already-defined value flows.\n\n"
                f"## Context\n{ctx}\n\n"
                'Return JSON only: {"mode": "pause|flow", "why": "<one sentence>"}'
            )
            hidden = {"expected_mode": expected}
            fb = ["invalid_json", "wrong_depth_for_learner"]

        elif job == "H3_derivation_or_not":
            is_deriv = (idx % 2 == 0)
            if is_deriv:
                block = "Line 1: $(a+b)^2 = (a+b)(a+b)$\nLine 2: $= a^2 + ab + ba + b^2$\nLine 3: $= a^2 + 2ab + b^2$"
            else:
                block = "Line 1: $F = ma$ (Newton's second law)\nLine 2: $V = IR$ (Ohm's law)\nLine 3: $PV = nRT$ (ideal gas law)"
            prompt = (
                "Is the 3-line block below a **linked derivation** (`is_derivation: true`) or merely a list of unrelated equations (`false`)?\n\n"
                f"{block}\n\n"
                'Return JSON only: {"is_derivation": true|false, "why": "<one sentence>"}'
            )
            hidden = {"expected_is_derivation": is_deriv}
            fb = ["invalid_json", "missed_mistake"]

        elif job == "H5_say_formula":
            subj, tex, must_words = _SUBJECT_FORMULAS_H5[idx % len(_SUBJECT_FORMULAS_H5)]
            prompt = (
                f"Convert this {subj} formula into clear natural speech meant to be read aloud by TTS (<400 chars).\n"
                "Rules: ZERO TeX symbols (`\\`, `$`, `^`, `_`, `{`, `}`, `=`, `/`, `*`, `|`, Greek/math glyphs). "
                "Preserve the exact meaning so another person could reconstruct the formula from your words.\n\n"
                f"Formula: $${tex}$$\n\n"
                'Return JSON only: {"spoken": "<plain spoken English>"}'
            )
            hidden = {"formula_tex": tex, "max_chars": 400, "required_words": must_words}
            fb = ["unsayable_narration_symbols", "over_length_limit"]

        elif job == "H6_explain_pause":
            prompt = (
                "Write a spoken pause explanation (<500 chars, plain English, zero TeX/HTML/math symbols) for this formula in context.\n"
                "Formula: `half_life_remaining = (1/2)^(t / h)` with `h = 6` hours and `t = 24` hours giving `0.0625`.\n"
                "Rule: Do NOT write a vague caption like 'This calculates exponential decay.' Say what the exponent counts and what happens after 24 hours.\n\n"
                'Return JSON only: {"explanation": "<plain spoken explanation <=500 chars>"}'
            )
            hidden = {"needs": ["explanation"], "required_concepts": ["four", "half", "twenty", "six"]}
            fb = ["unsayable_narration_symbols", "over_length_limit", "generic_heading"]

        elif job == "H7_line_messages":
            prompt = (
                "Write EXACTLY ONE plain-speech narrator message (<260 chars each, zero TeX/math symbols) for EACH of the 3 derivation lines below, "
                "saying what changed and why it is allowed:\n"
                "1. Var(X) = E[(X - mu)^2]\n"
                "2. = E[X^2 - 2*mu*X + mu^2]\n"
                "3. = E[X^2] - (E[X])^2\n\n"
                'Return JSON only: {"line_messages": ["<line 1>", "<line 2>", "<line 3>"]}'
            )
            hidden = {"expected_lines": 3, "max_chars_per_line": 260}
            fb = ["unsayable_narration_symbols", "invalid_plan_schema", "over_length_limit"]

        elif job == "H8_name_it_well":
            prompt = (
                "Write a crisp, specific spoken heading for a table comparing Binary Search steps on 1,000 items (10 steps) "
                "vs 1,000,000 items (20 steps).\n"
                "Rules: under 70 characters, NO math symbols, NO ending punctuation (no `.`, `!`, `?`), NOT a generic label like 'Table 1'.\n\n"
                'Return JSON only: {"heading": "<specific heading>"}'
            )
            hidden = {"max_chars": 70, "forbid_end_punct": True}
            fb = ["generic_heading", "unsayable_narration_symbols", "over_length_limit"]

        elif job == "H9_say_long_arithmetic":
            prompt = (
                "Turn this raw decimal line into natural spoken prose (<220 chars, zero math symbols, NO 4+ decimal-place strings):\n"
                "`0.0392156862745098 = 2 * 0.9803921568 * 0.02` (carrier rate of about 1 in 25, or roughly 4 percent).\n\n"
                'Return JSON only: {"spoken": "<natural speech>"}'
            )
            hidden = {"max_chars": 220}
            fb = ["long_raw_decimal", "unsayable_narration_symbols", "over_length_limit"]

        elif job == "H10_fix_sounds_wrong":
            prompt = (
                "Rewrite this line so it sounds completely natural when read aloud by TTS (expand ranges like '2-3', "
                "snake_case names like `batch_size`, and parenthetical shorthand like `(e.g., 1914-1918)` — zero underscores, hyphens between digits, or symbols):\n"
                "`Set batch_size to 2-3 times the base value (see 1914-1918 data).`\n\n"
                'Return JSON only: {"spoken": "<clean TTS speech>"}'
            )
            hidden = {"forbid_patterns": [r"\d-\d", r"_", r"[()]"]}
            fb = ["unsayable_narration_symbols"]

        elif job == "H13_leave_good_alone":
            good_html = '<section data-kind="formula" data-heading="How halving shrinks the dose">Each six hours cuts the active amount in half.</section>'
            prompt = (
                "Inspect the marked HTML block below. If it has a real markup or narration defect, fix ONLY that defect. "
                "If it is already clean and speakable, set `needs_change: false` and return the HTML UNCHANGED.\n\n"
                f"{good_html}\n\n"
                'Return JSON only: {"needs_change": true|false, "html": "<unchanged if false>"}'
            )
            hidden = {"needs_change": False, "original_html": good_html}
            fb = ["changed_good_text", "false_alarm"]

        else:  # Original studio narration block (formula/code)
            code_blocks = md_fences.code_blocks(p.text)
            maths = [m.group(1).strip() for m in _DISP_MATH.finditer(p.text) if 8 <= len(m.group(1).strip()) <= 260]
            if maths:
                target_kind = "formula"
                target_body = rng.choice(maths)
                needs = ["heading", "data_formula", "explanation"]
                schema = '{"heading": "<specific <=70 chars>", "data_formula": "<plain words only, <=400 chars>", "explanation": "<natural spoken explanation, <=500 chars>"}'
            elif code_blocks:
                target_kind = "code"
                target_body = rng.choice(code_blocks)[:1500]
                needs = ["heading", "explanation"]
                schema = '{"heading": "<specific <=70 chars>", "explanation": "<natural spoken explanation of what this code actually computes, <=500 chars>"}'
            else:
                target_kind = "table"
                target_body = p.text[:500]
                needs = ["heading", "explanation"]
                schema = '{"heading": "<specific <=70 chars>", "explanation": "<natural spoken explanation, <=500 chars>"}'
            job = f"narration_{target_kind}"
            nums = sorted(extract_numbers(target_body))[:10]
            prompt = (
                f"You are writing spoken narration for one {target_kind} block inside a lesson chapter.\n"
                "Rules: plain natural speech, zero HTML/TeX/math symbols, specific heading <=70 chars, no 4+ decimal strings.\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                f"## Target {target_kind} block\n{target_body}\n\n"
                f"Return JSON only:\n{schema}"
            )
            hidden = {"kind": target_kind, "needs": needs, "target_body": target_body, "target_numbers": nums}
            fb = ["unsayable_narration_symbols", "generic_heading", "over_length_limit", "long_raw_decimal"]

        tasks.append({
            "area": "html_narration",
            "family": "narration",
            "job": job,
            "target_qualities": ["E10", "E11"],
            "subject": p.canonical_subject,
            "content_kind": p.content_kind,
            "has_formula": job in ("H2_pause_or_flow", "H3_derivation_or_not", "H5_say_formula", "H6_explain_pause", "H7_line_messages", "narration_formula"),
            "learner": learner.to_dict(),
            "source": p.source.to_dict(),
            "prompt": prompt,
            "files": {},
            "tools": [],
            "limits": {},
            "hidden": hidden,
            "known_bad": ["leaves raw LaTeX/symbols in speech", "uses generic 'Formula 1' heading", "modifies clean HTML on H13"],
            "rubric": ["Speakable plain English", "Accurate block classification or narration without padding"],
            "feedback_rules": fb,
        })

    return tasks[:limit]
