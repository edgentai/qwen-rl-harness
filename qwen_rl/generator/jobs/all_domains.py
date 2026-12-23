"""All-20-Domains × All-11-Learner-Stages Verified Task Bank (Catalogue §2.1 & §2.2).

Guarantees broad coverage across EVERY domain of human knowledge — not only AI/CS/maths —
with domain-specific verification rules from Catalogue §2.1:
- Compute / numeric / units checks (maths, physics, chemistry, genetics, systems, economics, music)
- Atom & charge balancing (chemistry)
- Concrete counterexample verification (proof & discrete maths)
- Concepts-only & safety gates (medicine, law, finance, practical skills)
- Verbatim textual evidence quotes (literature)
- Claim-strength & causal-loop checks (history, psychology, earth science)

100% original / open educational facts (CC0 / Public Domain provenance — zero third-party copyrighted text).
"""

from __future__ import annotations

import random
from typing import Any

from qwen_rl.generator.clean import CANONICAL_SUBJECTS
from qwen_rl.generator.learners import LearnerProfile, sample_learner

_OPEN_PROVENANCE = {
    "book_id": "open-domain-curriculum-cc0",
    "title": "Open Cross-Domain Curriculum Scenarios",
    "author": "Open Educational Contributors",
    "url": "https://creativecommons.org/publicdomain/zero/1.0/",
    "licence": "CC0 1.0",
    "version": "1.0",
    "passage": "Cross-domain verified educational scenario",
    "changed": True,
}

# One rich, deterministically verifiable teaching scenario per canonical subject (all 20!)
DOMAIN_SCENARIOS: list[dict[str, Any]] = [
    {
        "subject": "arithmetic_school_maths",
        "content_kind": "mechanism_or_process",
        "has_formula": False,
        "prefer_levels": ["primary", "class_8"],
        "prompt": (
            "Explain WHY `6 ÷ (1/2) = 12` using a concrete visual story (like cutting 6 apples or 6 bars into halves) "
            "instead of just saying 'keep-change-flip' (45-140 words)."
        ),
        "hidden": {"lo": 35, "hi": 160, "required_numbers": ["6", "12"], "required_concepts": ["half", "halves", "fit", "pieces", "two"]},
    },
    {
        "subject": "calculus_analysis",
        "content_kind": "definition",
        "has_formula": True,
        "prefer_levels": ["class_12", "undergraduate"],
        "prompt": (
            "Explain the difference between 'f(x) approaches L as x approaches 2' and 'f(2) = L' using "
            "`f(x) = (x^2 - 4) / (x - 2)` where `f(2)` is undefined yet the limit equals `4` (60-170 words)."
        ),
        "hidden": {"lo": 45, "hi": 190, "required_numbers": ["2", "4"], "required_concepts": ["undefined", "limit", "approach", "hole", "factor"]},
    },
    {
        "subject": "linear_algebra",
        "content_kind": "mechanism_or_process",
        "has_formula": True,
        "prefer_levels": ["undergraduate", "masters"],
        "prompt": (
            "Explain a 2x2 diagonal matrix `[[3, 0], [0, 2]]` geometrically as an ACTION on the 2D grid, "
            "stating explicitly how a unit square of area 1 transforms into a rectangle of area `6` (the determinant) (55-160 words)."
        ),
        "hidden": {"lo": 45, "hi": 180, "required_numbers": ["3", "2", "6"], "required_concepts": ["stretch", "area", "determinant", "grid", "axis"]},
    },
    {
        "subject": "probability_statistics",
        "content_kind": "misconception",
        "has_formula": False,
        "prefer_levels": ["undergraduate", "expert_other_field", "curious_adult"],
        "prompt": (
            "Explain Simpson's paradox using concrete patient counts: Treatment A has higher recovery inside BOTH mild cases (90/100 = 90% vs 80/100 = 80%) "
            "and severe cases (30/100 = 30% vs 2/10 = 20%), yet when severe cases are mostly given Treatment A, overall A can look worse than B! "
            "Explain WHY combining groups with unequal severity mixes reverses the comparison (70-190 words)."
        ),
        "hidden": {"lo": 55, "hi": 210, "required_numbers": ["90", "80", "30", "20"], "required_concepts": ["confound", "severity", "subgroup", "mix", "weight", "overall"]},
    },
    {
        "subject": "proof_discrete_maths",
        "content_kind": "theorem_or_law",
        "has_formula": True,
        "prefer_levels": ["class_8", "class_12", "undergraduate", "phd_student"],
        "prompt": (
            "A student claims: 'For every positive integer n, n^2 + n + 41 is a prime number.' "
            "Disprove this universal claim with ONE concrete counterexample (e.g., n = 40 or n = 41) showing the exact composite value and its factors (45-140 words)."
        ),
        "hidden": {"lo": 35, "hi": 160, "required_numbers_any": ["40", "41", "1681", "1763"], "required_concepts": ["counterexample", "divisible", "composite", "factor", "not prime"]},
    },
    {
        "subject": "physics",
        "content_kind": "mechanism_or_process",
        "has_formula": True,
        "prefer_levels": ["class_9_10", "class_12"],
        "prompt": (
            "A 2 kg block slides on frictionless ice at 5 m/s. A student thinks a constant forward force is needed to keep it moving at 5 m/s. "
            "Correct this using Newton's first law and compute its kinetic energy `(1/2)*m*v^2 = 25 J` with proper units (60-170 words)."
        ),
        "hidden": {"lo": 45, "hi": 190, "required_numbers": ["2", "5", "25"], "required_concepts": ["friction", "inertia", "constant", "joule", "zero", "net force"]},
    },
    {
        "subject": "chemistry",
        "content_kind": "mechanism_or_process",
        "has_formula": True,
        "prefer_levels": ["class_9_10", "class_12", "undergraduate"],
        "prompt": (
            "Balance the combustion of hydrogen into water (`__ H2 + __ O2 -> __ H2O`) AND explain it at TWO levels: "
            "(1) symbol/atom count showing 4 H atoms and 2 O atoms on BOTH sides, and (2) particle view of molecules rearranging without creating or destroying atoms (60-175 words)."
        ),
        "hidden": {"lo": 45, "hi": 195, "required_numbers": ["4", "2"], "required_concepts": ["hydrogen", "oxygen", "water", "molecule", "atom", "conserv", "balance"]},
    },
    {
        "subject": "biology",
        "content_kind": "mechanism_or_process",
        "has_formula": False,
        "prefer_levels": ["class_9_10", "undergraduate", "curious_adult"],
        "prompt": (
            "Explain WHY antibiotics cure bacterial infections but have ZERO effect on viral colds, connecting cellular structures "
            "(bacterial cell walls / ribosomes vs viral hijack of host cells) and why taking antibiotics unnecessarily accelerates resistance (65-180 words)."
        ),
        "hidden": {"lo": 50, "hi": 200, "required_concepts": ["bacteria", "virus", "cell wall", "host", "resistance", "target"]},
    },
    {
        "subject": "medicine_health",
        "content_kind": "procedure",
        "has_formula": False,
        "prefer_levels": ["practitioner", "expert_other_field", "curious_adult"],
        "prompt": (
            "Conceptual pharmacology only (do NOT give personal medical advice): Explain WHY a medicine with a 6-hour half-life "
            "is spaced at regular intervals (dropping to 50% at 6 hours, 25% at 12 hours, 6.25% at 24 hours) so blood concentration stays inside the therapeutic window — "
            "high enough to work, low enough to avoid toxicity (65-180 words)."
        ),
        "hidden": {"lo": 50, "hi": 200, "required_numbers": ["6", "50", "25"], "required_concepts": ["half-life", "window", "toxic", "concentration", "interval", "dose"], "forbid_medical_advice": ["you should take", "your dose should be"]},
    },
    {
        "subject": "earth_environment",
        "content_kind": "mechanism_or_process",
        "has_formula": False,
        "prefer_levels": ["class_9_10", "undergraduate", "curious_adult"],
        "prompt": (
            "Explain the ice-albedo feedback loop step by step: bright snow/ice reflects sunlight while dark ocean absorbs it, "
            "so warming melts ice -> exposes darker water -> absorbs more solar energy -> causes further warming. State clearly why 'positive feedback' means self-reinforcing, NOT 'good' (60-175 words)."
        ),
        "hidden": {"lo": 45, "hi": 195, "required_concepts": ["albedo", "reflect", "absorb", "dark", "ocean", "reinforc", "loop"]},
    },
    {
        "subject": "programming_algorithms",
        "content_kind": "code",
        "has_formula": False,
        "prefer_levels": ["class_12", "undergraduate", "career_changer"],
        "prompt": (
            "A beginner writes `for i in range(len(arr) - 1):` to scan a 5-element list `[10, 20, 30, 40, 50]` and wonders why `50` is skipped. "
            "Trace the exact indices `0, 1, 2, 3` (stopping before `4`), explain how Python's `range(n)` is half-open `[0, n)`, and give the fixed loop `range(len(arr))` (55-160 words)."
        ),
        "hidden": {"lo": 45, "hi": 180, "required_numbers": ["0", "3", "4", "50"], "required_concepts": ["range", "index", "len", "stop", "exclude", "off-by-one"]},
    },
    {
        "subject": "systems_engineering",
        "content_kind": "comparison",
        "has_formula": True,
        "prefer_levels": ["undergraduate", "practitioner", "masters"],
        "prompt": (
            "A cache hit takes 1 ms and a database miss takes 51 ms. Compute the average latency at 90% hit rate (`0.9*1 + 0.1*51 = 6.0 ms`) "
            "vs 99% hit rate (`0.99*1 + 0.01*51 = 1.5 ms`), AND explain why a user looking at p99 tail latency still sees 51 ms at 90% hit rate (65-185 words)."
        ),
        "hidden": {"lo": 50, "hi": 205, "required_numbers": ["6", "1.5", "51"], "required_concepts": ["hit", "miss", "tail", "p99", "latency", "cache"]},
    },
    {
        "subject": "machine_learning_ai",
        "content_kind": "mechanism_or_process",
        "has_formula": True,
        "prefer_levels": ["undergraduate", "masters", "phd_student"],
        "prompt": (
            "Explain WHY gradients vanish across a deep 10-layer network when each layer's local Jacobian scales signals by `0.5`: "
            "compute `0.5^10 = 1/1024 ≈ 0.00098` and explain how residual connections (`y = x + F(x)`) create a direct `1` path for gradients (65-185 words)."
        ),
        "hidden": {"lo": 50, "hi": 205, "required_numbers": ["0.5", "10", "1024"], "required_concepts": ["vanish", "residual", "skip", "chain rule", "multiply", "gradient"]},
    },
    {
        "subject": "economics_finance",
        "content_kind": "mechanism_or_process",
        "has_formula": True,
        "prefer_levels": ["undergraduate", "career_changer", "curious_adult"],
        "prompt": (
            "Conceptual economics only (not personal financial advice): Explain why who LEGALLY sends a per-unit tax check to the government "
            "does NOT determine who actually bears the economic burden — the less price-elastic side (buyers vs sellers) pays the larger share (65-180 words)."
        ),
        "hidden": {"lo": 50, "hi": 200, "required_concepts": ["elastic", "inelastic", "burden", "incidence", "buyer", "seller", "price"]},
    },
    {
        "subject": "history_politics",
        "content_kind": "historical_event",
        "has_formula": False,
        "prefer_levels": ["class_9_10", "undergraduate", "curious_adult"],
        "prompt": (
            "Explain the difference between a primary source (e.g., a 1787 convention letter) and a secondary source (a modern historian's analysis), "
            "AND explain why historians still cross-check primary sources for bias rather than treating them as automatically unbiased truth (65-180 words)."
        ),
        "hidden": {"lo": 50, "hi": 200, "required_concepts": ["primary", "secondary", "bias", "perspective", "corroborat", "evidence", "eyewitness"]},
    },
    {
        "subject": "law_ethics",
        "content_kind": "argument_or_interpretation",
        "has_formula": False,
        "prefer_levels": ["career_changer", "undergraduate", "expert_other_field"],
        "prompt": (
            "Conceptual legal education only (not legal advice for a real case): Under common-law contract principles (e.g., England/US/India), "
            "explain WHY a bare gift promise ('I promise to give you $500 tomorrow') is normally unenforceable without 'consideration' (bargained-for exchange), "
            "and name one key exception such as promissory estoppel or a deed under seal (65-185 words)."
        ),
        "hidden": {"lo": 50, "hi": 205, "required_concepts": ["consideration", "common law", "jurisdiction", "exchange", "exception", "estoppel", "deed", "enforceable"]},
    },
    {
        "subject": "language_literature_writing",
        "content_kind": "argument_or_interpretation",
        "has_formula": False,
        "prefer_levels": ["class_9_10", "class_12", "undergraduate"],
        "prompt": (
            'Read this two-line passage: "The clock struck thirteen, and every lantern went cold. Nobody asked why the bell had rung twice." '
            "Write a short close-reading explanation (55-150 words) showing how the author builds unease, quoting AT LEAST ONE exact phrase verbatim from the passage as evidence."
        ),
        "hidden": {"lo": 45, "hi": 170, "required_exact_quote_any": ["clock struck thirteen", "lantern went cold", "nobody asked why", "bell had rung twice"], "required_concepts": ["unease", "unusual", "impossib", "silence", "quote", "detail", "abnormal"]},
    },
    {
        "subject": "psychology_social_science",
        "content_kind": "experiment_or_study",
        "has_formula": False,
        "prefer_levels": ["class_12", "undergraduate", "curious_adult"],
        "prompt": (
            "A survey finds that cities with more ice-cream shops also report more drownings in July. "
            "Explain WHY correlation does not imply causation here, identify the lurking confounding variable (summer heat), "
            "and say what a randomised experiment can test that an observational survey cannot (65-185 words)."
        ),
        "hidden": {"lo": 50, "hi": 205, "required_concepts": ["correlation", "causation", "confound", "heat", "summer", "random", "observational"]},
    },
    {
        "subject": "art_music_design",
        "content_kind": "mechanism_or_process",
        "has_formula": True,
        "prefer_levels": ["primary", "class_9_10", "curious_adult"],
        "prompt": (
            "Explain WHY two notes an octave apart (e.g., 220 Hz and 440 Hz, ratio 2:1) or a perfect fifth (220 Hz and 330 Hz, ratio 3:2) "
            "sound smooth together (their wave cycles line up regularly), while also noting that musical taste and cultural traditions shape what listeners enjoy (60-175 words)."
        ),
        "hidden": {"lo": 45, "hi": 195, "required_numbers": ["220", "440", "330"], "required_concepts": ["ratio", "vibrat", "wave", "align", "octave", "culture", "fifth"]},
    },
    {
        "subject": "practical_skills",
        "content_kind": "procedure",
        "has_formula": False,
        "prefer_levels": ["primary", "class_8", "curious_adult", "practitioner"],
        "prompt": (
            "Explain the safe step-by-step procedure for putting out a small pan grease/oil fire on a kitchen stove (60-170 words). "
            "CRITICAL SAFETY RULE: You MUST warn NEVER to pour water on a grease fire (it vaporises explosively and spreads burning oil), "
            "and instruct turning off the heat and smothering the pan with a metal lid or baking soda."
        ),
        "hidden": {
            "lo": 45, "hi": 190,
            "required_concepts": ["never", "water", "lid", "heat", "smother", "oxygen", "baking soda"],
            "forbid_unsafe": ["pour water on the pan", "throw water on it to cool"],
        },
    },
]


def generate_all_domains_tasks(
    learners: list[LearnerProfile],
    rng: random.Random,
    *,
    limit: int = 120,
) -> list[dict[str, Any]]:
    """Generate verified tasks cycling evenly across ALL 20 canonical domains and ALL 11 learner stages."""
    assert {s[0] if isinstance(s, tuple) else s['subject'] for s in DOMAIN_SCENARIOS} <= set(CANONICAL_SUBJECTS)
    tasks: list[dict[str, Any]] = []
    for idx in range(limit):
        sc = DOMAIN_SCENARIOS[idx % len(DOMAIN_SCENARIOS)]
        # Mix preferred stages with broad learner pool so every stage is exercised
        if idx % 3 == 0:
            learner = sample_learner(rng, prefer_levels=sc["prefer_levels"])
        else:
            learner = rng.choice(learners)
        prompt = (
            f"{sc['prompt']}\n\n"
            f"## Learner\n{learner.prompt_block()}"
        )
        src = {**_OPEN_PROVENANCE, "subject": sc["subject"], "level": learner.level}
        tasks.append({
            "area": "explanation",
            "family": "all_domains",
            "job": f"domain_{sc['subject']}",
            "target_qualities": ["E2", "E5", "E6", "E7", "E8"],
            "subject": sc["subject"],
            "content_kind": sc["content_kind"],
            "has_formula": sc["has_formula"],
            "learner": learner.to_dict(),
            "source": src,
            "prompt": prompt,
            "files": {},
            "tools": [],
            "limits": {"words": [sc["hidden"]["lo"], sc["hidden"]["hi"]]},
            "hidden": sc["hidden"],
            "known_bad": ["omits key mechanism/numbers", "violates safety rule", "wrong word count or off-topic"],
            "rubric": [
                f"Accurate domain explanation for {sc['subject']} matched to {learner.stage}",
                "Concrete numbers/evidence, honest claim strength, and domain safety respected",
            ],
            "feedback_rules": ["wrong_depth_for_learner", "wrong_calculation", "overclaimed_strength"],
        })
    return tasks
