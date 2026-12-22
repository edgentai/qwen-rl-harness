"""Derivation job family (Section 12.2):
- missing_step: supply the missing algebraic/calculus step verified numerically/symbolically
- repair_wrong_step: identify the corrupted line (e.g. flipped sign) and provide the corrected line
- choose_steps: choose step granularity for Class 12 vs PhD learner
- cut_without_breaking: shorten a derivation for a researcher while keeping mathematical equivalence
- say_aloud: turn a mathematical equation into plain natural speech (zero raw TeX symbols)
- explain_why: explain the mathematical reason behind a key step
"""

from __future__ import annotations

import random
from typing import Any

from qwen_rl.generator.clean import Passage
from qwen_rl.generator.learners import LearnerProfile

# Verified parameterized derivation templates with executable Python/numeric verification points
_DERIVATION_BANK: list[dict[str, Any]] = [
    {
        "topic": "sigmoid derivative",
        "vars": ["z"],
        "test_points": [{"z": -1.5}, {"z": 0.0}, {"z": 0.7}, {"z": 2.1}],
        "steps": [
            {"tex": r"\sigma(z) = \frac{1}{1 + e^{-z}}", "py": "1 / (1 + math.exp(-z))"},
            {"tex": r"\frac{d\sigma}{dz} = -(1 + e^{-z})^{-2} (-e^{-z})", "py": "math.exp(-z) / ((1 + math.exp(-z)) ** 2)"},
            {"tex": r"\frac{d\sigma}{dz} = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}}", "py": "(1 / (1 + math.exp(-z))) * (math.exp(-z) / (1 + math.exp(-z)))"},
            {"tex": r"\frac{d\sigma}{dz} = \sigma(z)(1 - \sigma(z))", "py": "(1 / (1 + math.exp(-z))) * (1 - 1 / (1 + math.exp(-z)))"},
        ],
        "wrong_step_idx": 1,
        "wrong_tex": r"\frac{d\sigma}{dz} = -(1 + e^{-z})^{-2} (e^{-z})",
        "why_q": "Why can we rewrite e^{-z} / (1 + e^{-z}) as 1 - sigma(z) in step 3?",
        "why_keywords": ["1 -", "numerator", "subtract", "algebra"],
        "spoken_formula_tex": r"\frac{d\sigma}{dz} = \sigma(z)(1 - \sigma(z))",
    },
    {
        "topic": "cross-entropy gradient with softmax",
        "vars": ["p", "y"],
        "test_points": [{"p": 0.2, "y": 1.0}, {"p": 0.7, "y": 0.0}, {"p": 0.85, "y": 1.0}],
        "steps": [
            {"tex": r"L = -\sum_k y_k \log p_k", "py": "-y * math.log(p)"},
            {"tex": r"\frac{\partial L}{\partial z_i} = -\sum_k \frac{y_k}{p_k} \frac{\partial p_k}{\partial z_i}", "py": "p - y"},
            {"tex": r"\frac{\partial L}{\partial z_i} = -y_i (1 - p_i) + \sum_{k \neq i} y_k p_i", "py": "p - y"},
            {"tex": r"\frac{\partial L}{\partial z_i} = p_i - y_i", "py": "p - y"},
        ],
        "wrong_step_idx": 3,
        "wrong_tex": r"\frac{\partial L}{\partial z_i} = y_i - p_i",
        "why_q": "Why does taking the logarithm of the softmax probabilities turn a product of likelihoods into a sum and simplify the gradient?",
        "why_keywords": ["product", "sum", "exponential", "cancel"],
        "spoken_formula_tex": r"\frac{\partial L}{\partial z_i} = p_i - y_i",
    },
    {
        "topic": "variance identity",
        "vars": ["ex", "ex2"],
        "test_points": [{"ex": 2.0, "ex2": 7.0}, {"ex": -1.5, "ex2": 5.0}, {"ex": 0.5, "ex2": 1.25}],
        "steps": [
            {"tex": r"\operatorname{Var}(X) = E[(X - \mu)^2]", "py": "ex2 - ex**2"},
            {"tex": r"= E[X^2 - 2\mu X + \mu^2]", "py": "ex2 - 2*ex*ex + ex**2"},
            {"tex": r"= E[X^2] - 2\mu E[X] + \mu^2", "py": "ex2 - 2*ex*ex + ex**2"},
            {"tex": r"= E[X^2] - (E[X])^2", "py": "ex2 - ex**2"},
        ],
        "wrong_step_idx": 2,
        "wrong_tex": r"= E[X^2] + 2\mu E[X] + \mu^2",
        "why_q": "Which property of expectation lets us move the constant 2*mu outside E[2*mu*X]?",
        "why_keywords": ["linearity", "constant", "expectation"],
        "spoken_formula_tex": r"\operatorname{Var}(X) = E[X^2] - (E[X])^2",
    },
    {
        "topic": "quadratic completion of the square",
        "vars": ["x", "a", "b"],
        "test_points": [{"x": 1.0, "a": 2.0, "b": 6.0}, {"x": -2.0, "a": 3.0, "b": -4.0}, {"x": 0.5, "a": 1.5, "b": 3.0}],
        "steps": [
            {"tex": r"f(x) = a x^2 + b x", "py": "a*x**2 + b*x"},
            {"tex": r"= a\left(x^2 + \frac{b}{a}x\right)", "py": "a*(x**2 + (b/a)*x)"},
            {"tex": r"= a\left(x + \frac{b}{2a}\right)^2 - \frac{b^2}{4a}", "py": "a*(x + b/(2*a))**2 - (b**2)/(4*a)"},
        ],
        "wrong_step_idx": 2,
        "wrong_tex": r"= a\left(x + \frac{b}{2a}\right)^2 + \frac{b^2}{4a}",
        "why_q": "Why do we subtract b^2 / (4a) rather than b^2 / (4a^2)?",
        "why_keywords": ["multiply", "factor", "outside", "a"],
        "spoken_formula_tex": r"x^* = -\frac{b}{2a}",
    },
    {
        "topic": "log-derivative trick (REINFORCE policy gradient)",
        "vars": ["p", "dp", "r"],
        "test_points": [{"p": 0.4, "dp": 0.2, "r": 3.0}, {"p": 0.8, "dp": -0.1, "r": 2.5}],
        "steps": [
            {"tex": r"\nabla_\theta J(\theta) = \sum_\tau R(\tau) \nabla_\theta \pi_\theta(\tau)", "py": "r * dp"},
            {"tex": r"= \sum_\tau R(\tau) \pi_\theta(\tau) \frac{\nabla_\theta \pi_\theta(\tau)}{\pi_\theta(\tau)}", "py": "r * p * (dp / p)"},
            {"tex": r"= \sum_\tau \pi_\theta(\tau) R(\tau) \nabla_\theta \log \pi_\theta(\tau)", "py": "p * r * (dp / p)"},
        ],
        "wrong_step_idx": 1,
        "wrong_tex": r"= \sum_\tau R(\tau) \frac{\nabla_\theta \pi_\theta(\tau)}{\pi_\theta(\tau)}",
        "why_q": "Why do we multiply and divide by pi_theta(tau) in step 2?",
        "why_keywords": ["expectation", "sample", "monte carlo", "log"],
        "spoken_formula_tex": r"\nabla_\theta J(\theta) = E[\,R(\tau)\,\nabla_\theta \log \pi_\theta(\tau)\,]",
    },
]


def generate_derivation_tasks(
    passages: list[Passage],
    learners: list[LearnerProfile],
    rng: random.Random,
    *,
    limit: int = 200,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    if not passages:
        return tasks

    math_passages = [p for p in passages if "formula" in p.tags or "derivation" in p.tags] or passages
    rng.shuffle(math_passages)

    jobs = ["missing_step", "repair_wrong_step", "say_aloud", "explain_why", "choose_steps", "cut_without_breaking"]
    for idx in range(limit):
        p = math_passages[idx % len(math_passages)]
        deriv = _DERIVATION_BANK[idx % len(_DERIVATION_BANK)]
        job = jobs[idx % len(jobs)]
        learner = rng.choice(learners)

        if job == "missing_step":
            mid = min(1, len(deriv["steps"]) - 2)
            shown = [
                f"Step {i + 1}: $$ {s['tex']} $$" if i != mid else f"Step {i + 1}: [MISSING STEP]"
                for i, s in enumerate(deriv["steps"])
            ]
            prompt = (
                f"Fill in the missing step (Step {mid + 1}) in this derivation of {deriv['topic']}.\n\n"
                + "\n".join(shown)
                + "\n\nReturn JSON only:\n"
                '{"step_tex": "<LaTeX of missing step>", "python_expr": "<equivalent Python expression using variables '
                + ", ".join(deriv["vars"])
                + '>", "explanation": "<1-2 sentences for this learner>"}\n\n'
                f"## Learner\n{learner.prompt_block()}"
            )
            hidden = {
                "vars": deriv["vars"],
                "test_points": deriv["test_points"],
                "expected_py": deriv["steps"][mid]["py"],
                "expected_tex": deriv["steps"][mid]["tex"],
            }
            fb = ["wrong_algebra_step", "skipped_algebra_step"]
        elif job == "repair_wrong_step":
            w_idx = deriv["wrong_step_idx"]
            shown = [
                f"Line {i + 1}: $$ {deriv['wrong_tex'] if i == w_idx else s['tex']} $$"
                for i, s in enumerate(deriv["steps"])
            ]
            prompt = (
                f"Exactly ONE line in this derivation of {deriv['topic']} has a mathematical error (such as a flipped sign or missing factor).\n\n"
                + "\n".join(shown)
                + "\n\nFind the erroneous line number (1-indexed) and provide the corrected expression.\n"
                'Return JSON only: {"wrong_line": <int>, "fixed_tex": "<corrected LaTeX>", "fixed_py": "<Python expr in '
                + ", ".join(deriv["vars"])
                + '>", "why": "<one sentence>"}'
            )
            hidden = {
                "wrong_line": w_idx + 1,
                "vars": deriv["vars"],
                "test_points": deriv["test_points"],
                "expected_py": deriv["steps"][w_idx]["py"],
            }
            fb = ["missed_mistake", "wrong_algebra_step"]
        elif job == "say_aloud":
            prompt = (
                "Convert the mathematical formula below into clear, natural spoken English suitable for a text-to-speech narrator.\n"
                "Rules: plain spoken words ONLY — no TeX backslashes, no `$`, `^`, `_`, `{`, `}`, `=`, `/`, `*`, or raw Greek glyphs. "
                "Keep the exact mathematical meaning and stay under 350 characters.\n\n"
                f"Formula: $${deriv['spoken_formula_tex']}$$\n"
                f"Context: {deriv['topic']}\n\n"
                'Return JSON only: {"spoken": "<plain spoken text>"}'
            )
            hidden = {"formula_tex": deriv["spoken_formula_tex"], "max_chars": 350}
            fb = ["unsayable_narration_symbols", "over_length_limit"]
        elif job == "explain_why":
            steps_txt = "\n".join(f"{i + 1}. $${s['tex']}$$" for i, s in enumerate(deriv["steps"]))
            prompt = (
                f"Given this derivation of {deriv['topic']}:\n{steps_txt}\n\n"
                f"Question: {deriv['why_q']}\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                "Answer clearly and directly in 2-5 sentences matched to this learner."
            )
            hidden = {"required_concepts": deriv["why_keywords"], "topic": deriv["topic"]}
            fb = ["skipped_algebra_step", "wrong_depth_for_learner"]
        elif job == "choose_steps":
            steps_txt = "\n".join(f"{i + 1}. $${s['tex']}$$" for i, s in enumerate(deriv["steps"]))
            prompt = (
                f"Adapt the derivation of {deriv['topic']} below for the learner described.\n"
                f"- For a school learner (Class 8/12): keep EVERY algebra step and add any intermediate step needed.\n"
                f"- For a PhD student/practitioner: keep it tight (at most 2 key steps) without losing validity.\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                f"## Full derivation\n{steps_txt}\n\n"
                'Return JSON only: {"steps": [{"tex": "...", "note": "..."}]}'
            )
            min_s = len(deriv["steps"]) if learner.id in ("class_8", "class_12") else 1
            max_s = len(deriv["steps"]) + 3 if learner.id in ("class_8", "class_12") else 3
            hidden = {"min_steps": min_s, "max_steps": max_s, "learner_id": learner.id}
            fb = ["skipped_algebra_step", "over_length_limit"]
        else:  # cut_without_breaking
            steps_txt = "\n".join(f"{i + 1}. $${s['tex']}$$" for i, s in enumerate(deriv["steps"]))
            prompt = (
                f"Shorten this derivation of {deriv['topic']} for a PhD researcher to at most 2 concise steps, "
                "ensuring the final line is mathematically identical to the original result.\n\n"
                f"{steps_txt}\n\n"
                'Return JSON only: {"steps": ["<tex1>", "<tex2>"], "final_py": "<Python expr for final line in '
                + ", ".join(deriv["vars"])
                + '>"}'
            )
            hidden = {
                "max_steps": 2,
                "vars": deriv["vars"],
                "test_points": deriv["test_points"],
                "expected_py": deriv["steps"][-1]["py"],
            }
            fb = ["over_length_limit", "wrong_algebra_step"]

        tasks.append({
            "family": "derivation",
            "job": job,
            "source": p.source.to_dict(),
            "subject": p.source.subject,
            "learner": learner.to_dict(),
            "prompt": prompt,
            "files": {},
            "tools": ["python"] if job in ("missing_step", "repair_wrong_step", "cut_without_breaking") else [],
            "hidden": hidden,
            "rubric": [f"Mathematically sound {job} for {deriv['topic']}", "Suited to the target learner"],
            "feedback_rules": fb,
        })

    return tasks
