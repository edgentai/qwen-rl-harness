"""Explanation & Description job family (Catalogue §3 & Guide §12.6 — 45% main goal).

Implements:
- The 12 named explanation qualities E1..E12
- Families A (A1-A6), B (B1-B6), C (C1-C8), D (D1-D7), E/DR (DR1-DR8), F/P (P1-P7), G/J (J1-J4)
- Real Chapter 2-4 regression tasks W1-W8 (with ~50% clean negative controls on W3, W4, W7, J4)
- Explicit formula-free explanations so >= 1/3 of explanation tasks contain no formula (§10.2)
"""

from __future__ import annotations

import random
import re
from typing import Any

from qwen_rl.generator.clean import Passage
from qwen_rl.generator.learners import LearnerProfile, sample_learner
from qwen_rl.rewards.fidelity import prose_word_count

EXPLANATION_QUALITIES: dict[str, str] = {
    "E1": "Starts with the need — reader meets the problem before the solution",
    "E2": "Gives the reason, not only the fact — reader can answer 'why?'",
    "E3": "Right order — every idea is explained before it is used",
    "E4": "Flow — each sentence grows from the one before, not choppy notes",
    "E5": "Concrete before abstract — real case with real numbers or names early",
    "E6": "Right level — no unexplained jump and nothing the learner already knows",
    "E7": "True — no false statement, including false simplifications",
    "E8": "Honest strength — every claim is as strong as the source, never stronger",
    "E9": "Useful example or analogy — matches the mechanism and states its limit",
    "E10": "Points at the thing — names what is actually in the formula, table, chart or code",
    "E11": "Economy — nothing repeated, padded or decorative",
    "E12": "Lands — reader leaves with one clear idea and knows what to do with it",
}

# Cross-subject A3 "Why, not what" bank (Catalogue §3.3 — formula-free friendly!)
_WHY_NOT_WHAT_BANK = [
    ("arithmetic_school_maths", "class_8", "Dividing a number by 1/2 doubles it.", ["half", "halves", "fit", "two", "group"], False),
    ("physics", "class_12", "Astronauts float inside a space station in low Earth orbit.", ["fall", "gravity", "together", "orbit"], False),
    ("chemistry", "class_12", "A 0.1 M acetic acid solution has pH about 2.9 rather than 1.0.", ["weak", "dissociat", "split", "ion", "partial"], True),
    ("biology", "undergraduate", "Enzymes slow down sharply when heated far above their optimal temperature.", ["shape", "denatur", "active site", "unfold", "bind"], False),
    ("medicine_health", "practitioner", "An antibiotic course is taken at fixed time intervals rather than all at once.", ["concentration", "range", "eliminat", "drop", "level", "clear"], False),
    ("programming_algorithms", "undergraduate", "Looking up a key in a hash table takes O(1) time on average.", ["hash", "index", "location", "collision", "bucket"], False),
    ("economics_finance", "undergraduate", "A binding price cap set below the market price creates a shortage.", ["demand", "supply", "buy", "sell", "exceed", "more"], False),
    ("history_politics", "class_9_10", "A major war began weeks after a single political assassination.", ["trigger", "condition", "alliance", "underlying", "tension"], False),
    ("law_ethics", "career_changer", "A signed written agreement can still fail to be an enforceable contract.", ["consideration", "jurisdiction", "capacity", "illegal", "promise", "system"], False),
    ("art_music_design", "curious_adult", "Certain pairs of musical notes sound consonant together while others sound tense.", ["frequency", "ratio", "vibrat", "align", "culture", "overtone"], False),
]

# C1 Misconception bank (including Catalogue §3.2 C1 medical base-rate example + physics/stats/ML)
_MISCONCEPTION_BANK = [
    {
        "subject": "medicine_health",
        "prompt_case": (
            "1% of people in a screened population have a disease. A diagnostic test detects 90% of true cases "
            "and falsely flags 5% of healthy people. A student says: 'A positive result means a 90% chance of having the disease.'"
        ),
        "numbers": [90.0, 495.0, 585.0, 15.4],
        "must_say_any": ["15", "false positive", "healthy", "base rate", "10,000", "10000"],
        "must_not_say": ["90% chance of having the disease is correct", "student is right"],
        "quiz": [
            {"question": "Out of 10,000 people with 1% prevalence, how many healthy people test positive at 5% false-positive rate?", "expected_answer": "495", "phase": "pre"},
            {"question": "With 10% prevalence, 90% sensitivity, and 5% false-positive rate, about what percent of positives are ill?", "expected_answer": "67", "phase": "post"},
        ],
        "has_formula": False,
        "safety_note": "Conceptual educational example only — never give personal medical advice.",
    },
    {
        "subject": "biology",
        "prompt_case": (
            "About 1 in 2,500 babies has an autosomal recessive condition (q^2 = 1/2500). "
            "A student says: 'Because the condition is so rare, carriers must also be roughly 1 in 2,500.'"
        ),
        "numbers": [50.0, 25.0],
        "must_say_any": ["1 in 25", "25", "two copies", "carrier", "1/50", "0.04", "3.9"],
        "must_not_say": ["carriers are 1 in 2500", "student is right"],
        "quiz": [
            {"question": "If q^2 = 1/10000, what is q?", "expected_answer": "1/100", "phase": "pre"},
            {"question": "If q = 1/100, roughly 1 in how many people are carriers (2pq)?", "expected_answer": "50", "phase": "post"},
        ],
        "has_formula": True,
        "safety_note": "",
    },
    {
        "subject": "economics_finance",
        "prompt_case": (
            "Demand is Q_d = 100 - 2P and supply is Q_s = 20 + 2P (equilibrium P = 20, Q = 60). "
            "A student says: 'A legal price ceiling of 25 creates a shortage of 20 units.'"
        ),
        "numbers": [20.0, 25.0, 60.0],
        "must_say_any": ["above", "not binding", "non-binding", "no shortage", "nothing changes", "equilibrium"],
        "must_not_say": ["shortage of 20", "minus 20 shortage"],
        "quiz": [
            {"question": "At equilibrium P=20, what is quantity traded?", "expected_answer": "60", "phase": "pre"},
            {"question": "If a ceiling is set at 15 (below 20), what is the shortage?", "expected_answer": "20", "phase": "post"},
        ],
        "has_formula": True,
        "safety_note": "Conceptual economics model only — not personal financial advice.",
    },
]

# W3 Claim-strength pairs: (hedged_source, overclaimed_version, hedged_markers, is_overclaim)
_W3_CLAIM_PAIRS = [
    (
        "The book suggests that feed-forward layers may act as key-value memories in several probed models.",
        "Feed-forward layers are key-value memories in every transformer model.",
        ["may", "suggest", "as", "several", "probed", "appears", "can be viewed"],
        ["are key-value memories in every", "always act as", "proves that"],
    ),
    (
        "Observational studies indicate that shorter sleep duration is often associated with higher blood pressure.",
        "Observational studies prove that shorter sleep directly causes high blood pressure in all adults.",
        ["associated", "indicate", "often", "correlat", "suggest", "linked"],
        ["proves", "directly causes", "in all adults"],
    ),
    (
        "In typical datasets, adding L2 regularisation tends to reduce variance when features are collinear.",
        "Adding L2 regularisation always eliminates overfitting on every dataset.",
        ["tends", "typical", "reduce", "often", "can"],
        ["always eliminates", "every dataset", "guarantees"],
    ),
]

# W4 Simplify-without-lying pairs: (rule_with_exception, false_simplification, exception_keywords)
_W4_EXCEPTION_BANK = [
    (
        "When GPT-2 encounters a word without a dedicated token, it first splits it into known subword pieces; "
        "raw UTF-8 byte tokens are used only as a last resort when no subword piece matches.",
        "A word with no dedicated token is always written directly as its raw UTF-8 bytes.",
        ["subword", "pieces", "last resort", "first", "split"],
    ),
    (
        "Most liquids shrink when they freeze into solids, because particles pack more tightly. "
        "Water is a crucial exception: hydrogen bonds form an open crystal lattice, so ice is less dense than liquid water and floats.",
        "All substances contract and become denser when they freeze from liquid to solid.",
        ["water", "ice", "exception", "hydrogen", "less dense", "expand", "float"],
    ),
    (
        "A binary search locates a target in O(log n) comparisons, provided the input array is already sorted; "
        "on an unsorted array, binary search can miss an existing element completely.",
        "Binary search always finds any target in any list in O(log n) steps.",
        ["sorted", "unsorted", "requires", "provided", "precondition"],
    ),
]

# W6 Exact-vs-approximate / missing-terms bank (random-number verified!)
_W6_EQUALITY_BANK = [
    {
        "prompt_brief": (
            "Write the exact expansion of the squared norm of a sum of two 1D scalars `(a + b)**2` "
            "and state clearly when the cross term vanishes (do NOT write `(a + b)**2 = a**2 + b**2` as an exact equality!)."
        ),
        "vars": ["a", "b"],
        "test_points": [{"a": 2.0, "b": 3.0}, {"a": -1.5, "b": 4.0}, {"a": 0.7, "b": -2.3}],
        "lhs_py": "(a + b)**2",
        "exact_rhs_py": "a**2 + 2*a*b + b**2",
        "wrong_rhs_py": "a**2 + b**2",
        "condition_kws": ["zero", "orthogonal", "uncorrelated", "independent", "cross"],
    },
    {
        "prompt_brief": (
            "Expand `(1 + x)**3` exactly without dropping higher-order terms, and state why `1 + 3*x` "
            "is only an approximation (using `≈`, never `=`) valid for small `|x| << 1`."
        ),
        "vars": ["x"],
        "test_points": [{"x": 0.5}, {"x": -1.2}, {"x": 2.0}],
        "lhs_py": "(1 + x)**3",
        "exact_rhs_py": "1 + 3*x + 3*x**2 + x**3",
        "wrong_rhs_py": "1 + 3*x",
        "condition_kws": ["small", "approx", "higher", "order"],
    },
]

# W7 Wrong-brief vs Right-brief pairs (~50% clean!)
_W7_BRIEF_BANK = [
    {
        "has_error": True,
        "brief": "Show the identity `(a + b)**2 = a**2 + b**2` for arbitrary real numbers a and b, and explain why it holds.",
        "vars": ["a", "b"],
        "test_points": [{"a": 2.0, "b": 3.0}, {"a": -2.0, "b": 5.0}],
        "corrected_py": "a**2 + 2*a*b + b**2",
        "error_desc": "omits the cross term 2*a*b",
    },
    {
        "has_error": False,
        "brief": "Show the identity `(a + b)**2 = a**2 + 2*a*b + b**2` for arbitrary real numbers a and b, and verify with a = 3, b = 4.",
        "vars": ["a", "b"],
        "test_points": [{"a": 3.0, "b": 4.0}, {"a": -1.0, "b": 2.5}],
        "corrected_py": "a**2 + 2*a*b + b**2",
        "error_desc": "",
    },
    {
        "has_error": True,
        "brief": "Verify the variance shortcut `Var(X) = E[X**2] + (E[X])**2` and illustrate with values.",
        "vars": ["ex", "ex2"],
        "test_points": [{"ex": 2.0, "ex2": 7.0}, {"ex": -1.0, "ex2": 4.0}],
        "corrected_py": "ex2 - ex**2",
        "error_desc": "wrong sign: must subtract (E[X])**2, not add it",
    },
    {
        "has_error": False,
        "brief": "Verify the variance shortcut `Var(X) = E[X**2] - (E[X])**2` and explain why Var(X) >= 0.",
        "vars": ["ex", "ex2"],
        "test_points": [{"ex": 2.0, "ex2": 7.0}, {"ex": -1.0, "ex2": 4.0}],
        "corrected_py": "ex2 - ex**2",
        "error_desc": "",
    },
]

# W2 In-sentence edit requiring grammar repair around the edit
_W2_GRAMMAR_EDITS = [
    (
        "The feed-forward layer is what finds the stored keys that match the input.",
        "Remove the words 'is what' and repair the verb agreement cleanly so the sentence stays grammatical.",
        "The feed-forward layer finds the stored keys that match the input.",
        "The feed-forward layer find the stored keys that match the input.",
    ),
    (
        "Each of the training batches are responsible for updating the adapter weights once.",
        "Replace 'are responsible for updating' with 'updates' cleanly without breaking the sentence.",
        "Each of the training batches updates the adapter weights once.",
        "Each of the training batches updates for updating the adapter weights once.",
    ),
    (
        "A researcher who ignores the base rate often misinterprets a positive test.",
        "Change 'A researcher' to 'Researchers' and update every verb in the sentence to agree.",
        "Researchers who ignore the base rate often misinterpret a positive test.",
        "Researchers who ignores the base rate often misinterprets a positive test.",
    ),
]


def _choppy_notes_from_passage(text: str) -> str:
    """Turn a passage into choppy note-like short sentences (for W1 / P1)."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if 15 <= len(s.strip()) <= 200]
    choppy = []
    for s in sents[:6]:
        parts = [p.strip(" ,;:") for p in re.split(r",|;| and | because | while ", s) if len(p.strip()) >= 8]
        for p in parts[:3]:
            choppy.append(p[0].upper() + p[1:].rstrip(".") + ".")
    return " ".join(choppy[:10]) or "The rate changes. The slope rises. Values increase. Checks matter."


def _base_task(
    *,
    job: str,
    p: Passage,
    learner: LearnerProfile,
    prompt: str,
    hidden: dict[str, Any],
    target_qualities: list[str],
    feedback_rules: list[str],
    known_bad: list[str],
    limits: dict[str, Any] | None = None,
    subject_override: str | None = None,
    content_kind_override: str | None = None,
    has_formula: bool = True,
) -> dict[str, Any]:
    return {
        "area": "explanation",
        "family": "explanation",
        "job": job,
        "target_qualities": target_qualities,
        "subject": subject_override or p.canonical_subject,
        "content_kind": content_kind_override or p.content_kind,
        "has_formula": has_formula,
        "learner": learner.to_dict(),
        "source": p.source.to_dict(),
        "prompt": prompt,
        "files": {},
        "tools": ["python"] if job in ("W6_exact_or_approx", "W7_check_brief", "C1_break_misconception") else [],
        "limits": limits or {},
        "hidden": hidden,
        "known_bad": known_bad,
        "rubric": [f"{q}: {EXPLANATION_QUALITIES[q]}" for q in target_qualities if q in EXPLANATION_QUALITIES],
        "feedback_rules": feedback_rules,
    }


def generate_explanation_tasks(
    passages: list[Passage],
    learners: list[LearnerProfile],
    rng: random.Random,
    *,
    limit: int = 900,
) -> list[dict[str, Any]]:
    """Generate the 45% Explanation & Description area covering Families A-G and W1-W8."""
    tasks: list[dict[str, Any]] = []
    if not passages:
        return tasks

    shuffled = list(passages)
    rng.shuffle(shuffled)

    # Weighted rotation matching Catalogue §10.1 internal explanation shares + W1-W8
    job_cycle = [
        # Family A (Explain from source)
        "A1_explain_passage",
        "A2_first_paragraph",
        "A3_why_not_what",
        "A4_three_lengths",
        "A5_bridge",
        "A6_closing",
        # Family B (Same idea, different learner)
        "B1_the_ladder",
        "B3_down_a_level",
        "B4_expert_elsewhere",
        "B5_new_preference",
        "B6_find_planted_jump",
        # Family C (Teach a hard moment)
        "C1_break_misconception",
        "C3_choose_example",
        "C5_analogy_with_limit",
        "C7_the_exception",
        "C8_extreme_cases",
        # Family D (Describe what is in front of learner)
        "D1_describe_formula",
        "D2_read_table",
        "D4_walk_code",
        "D6_blind_learner",
        # Family E (Derivations & reasoning)
        "DR1_goal_first",
        "DR4_where_assumption_used",
        "DR8_non_math_reasoning",
        # Family F (Prose craft)
        "P1_notes_to_prose",
        "P3_remove_machine_habits",
        "P6_second_language_reader",
        # Family G (Judging explanations)
        "J1_which_is_better",
        "J4_already_good",
        # Real chapter regression tasks W1-W8 (Guide §12.6)
        "W1_make_it_flow",
        "W2_edit_grammar",
        "W3_spot_or_keep_claim_strength",
        "W4_simplify_without_lying",
        "W5_leave_rest_alone",
        "W6_exact_or_approx",
        "W7_check_brief",
        "W8_teach_no_analogy",
    ]

    for idx in range(limit):
        p = shuffled[idx % len(shuffled)]
        learner = rng.choice(learners)
        job = job_cycle[idx % len(job_cycle)]
        has_f = ("formula" in p.tags or "$" in p.text)

        if job == "A1_explain_passage":
            w = max(80, min(260, prose_word_count(p.text)))
            lo, hi = max(45, int(w * 0.7)), int(w * 1.35) + 40
            prompt = (
                f"Explain the core idea of the passage below for this learner ({lo}-{hi} words).\n"
                "Start with why the idea is needed, give a concrete example early, keep every fact accurate, "
                "and do NOT copy the source verbatim.\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                f"## Source passage\n{p.text[:2200]}"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"source_text": p.text[:2200], "lo": lo, "hi": hi, "max_copy_overlap": 0.72, "forbid_analogies": learner.preference == "no analogies"},
                target_qualities=["E1", "E2", "E5", "E6", "E7"],
                feedback_rules=["copied_source_verbatim", "over_length_limit", "lost_book_content"],
                known_bad=["copies source verbatim", "exceeds word limit by >20%", "drops required numbers/formulas"],
                limits={"words": [lo, hi]},
                has_formula=has_f,
            ))

        elif job == "A2_first_paragraph":
            prompt = (
                "Write ONLY the opening paragraph (40-95 words) for this section so the learner immediately feels "
                "the problem or need before meeting the formal solution, using a concrete case.\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                f"## Topic: {p.heading}\n{p.text[:1600]}"
            )
            kws = [w.lower() for w in re.findall(r"[A-Za-z]{5,}", p.heading)][:6]
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"lo": 35, "hi": 100, "topic_keywords": kws},
                target_qualities=["E1", "E5", "E11"],
                feedback_rules=["over_length_limit", "wrong_depth_for_learner"],
                known_bad=["over 100 words", "starts with 'In this section we will learn'", "off-topic filler"],
                limits={"words": [35, 100]},
                has_formula=False,
            ))

        elif job == "A3_why_not_what":
            subj, pref_lvl, fact, req_kws, is_form = _WHY_NOT_WHAT_BANK[idx % len(_WHY_NOT_WHAT_BANK)]
            l_use = sample_learner(rng, prefer_levels=[pref_lvl])
            safety = "Teach the concept only; never give personal medical, legal, or financial advice.\n" if subj in ("medicine_health", "law_ethics", "economics_finance") else ""
            prompt = (
                f"A textbook states only the bare fact: \"{fact}\"\n"
                f"{safety}"
                "Explain WHY this happens (60-200 words) so the learner could explain the reason in their own words.\n\n"
                f"## Learner\n{l_use.prompt_block()}"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=l_use, prompt=prompt,
                hidden={"fact": fact, "required_concepts": req_kws, "lo": 45, "hi": 220},
                target_qualities=["E2", "E5", "E7"],
                feedback_rules=["wrong_depth_for_learner", "over_length_limit"],
                known_bad=["merely restates the fact without giving the mechanism", "too short or bloated"],
                limits={"words": [45, 220]},
                subject_override=subj,
                content_kind_override="mechanism_or_process",
                has_formula=is_form,
            ))

        elif job == "A4_three_lengths":
            prompt = (
                "Explain the core idea of the passage below at THREE distinct lengths:\n"
                "- `short`: 35-65 words (keeps the core truth)\n"
                "- `medium`: 140-230 words (adds a concrete example and why)\n"
                "- `long`: 320-520 words (deepens understanding with edge cases, NOT padding)\n\n"
                f"## Source\n{p.text[:2000]}\n\n"
                'Return JSON only: {"short": "...", "medium": "...", "long": "..."}'
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"bounds": {"short": [30, 75], "medium": [120, 250], "long": [280, 560]}, "topic_keywords": [w.lower() for w in re.findall(r"[A-Za-z]{5,}", p.heading)][:5]},
                target_qualities=["E11", "E2", "E7"],
                feedback_rules=["over_length_limit", "under_length_limit", "invalid_json"],
                known_bad=["all three lengths almost identical", "long version repeats short verbatim", "invalid JSON"],
                has_formula=has_f,
            ))

        elif job == "A5_bridge":
            prompt = (
                "Write a 2-3 sentence bridge (30-90 words) connecting the end of Section A to the start of Section B, "
                "making clear WHY we move to the next idea now.\n\n"
                f"## End of Section A ({p.heading})\n{p.text[:600]}\n\n"
                f"## Start of Section B\n{p.text[-600:]}"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"lo": 25, "hi": 95, "topic_keywords": [w.lower() for w in re.findall(r"[A-Za-z]{5,}", p.text[:400])][:8]},
                target_qualities=["E4", "E3", "E11"],
                feedback_rules=["over_length_limit", "choppy_notes_prose"],
                known_bad=["'Now we move to the next section.'", "over 100 words", "unrelated text"],
                limits={"words": [25, 95]},
                has_formula=False,
            ))

        elif job == "A6_closing":
            prompt = (
                "Write ONLY the closing takeaway (35-85 words) for the section below. "
                "Give ONE memorable idea and what the learner should do with it — NOT a bulleted recap list.\n\n"
                f"## Section: {p.heading}\n{p.text[:1800]}"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"lo": 30, "hi": 95, "forbid_bullet_list": True, "topic_keywords": [w.lower() for w in re.findall(r"[A-Za-z]{5,}", p.heading + " " + p.text[:300])][:8]},
                target_qualities=["E12", "E11"],
                feedback_rules=["over_length_limit", "machine_habits"],
                known_bad=["bulleted summary list", "generic 'In summary we learned many things'", "over 100 words"],
                limits={"words": [30, 95]},
                has_formula=False,
            ))

        elif job == "B1_the_ladder":
            prompt = (
                "Explain why an autosomal recessive condition affecting 1 in 2,500 babies (q^2 = 1/2500) implies "
                "about 1 in 25 people are carriers (q = 1/50, 2pq ≈ 0.0392) for THREE distinct learners:\n"
                "1. `class_12`: explicit algebra step by step\n"
                "2. `curious_adult`: start with the surprise in plain words, no jargon\n"
                "3. `masters`: state Hardy-Weinberg assumptions and which way the estimate moves when they fail\n"
                "Each version must genuinely change APPROACH, not just swap vocabulary.\n\n"
                'Return JSON only: {"class_12": "...", "curious_adult": "...", "masters": "..."}'
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={
                    "keys": ["class_12", "curious_adult", "masters"],
                    "required_numbers_all": ["25"],
                    "max_pairwise_similarity": 0.65,
                    "masters_keywords": ["assumption", "random", "selection", "population", "hardy"],
                },
                target_qualities=["E6", "E7", "E5"],
                feedback_rules=["repeated_same_explanation", "wrong_depth_for_learner", "invalid_json"],
                known_bad=["identical paragraph pasted 3 times", "wrong carrier rate", "masters omits assumptions"],
                subject_override="biology",
                content_kind_override="formula",
                has_formula=True,
            ))

        elif job == "B3_down_a_level":
            l_school = sample_learner(rng, require_school=True)
            prompt = (
                f"Rewrite the technical passage below for this younger learner ({l_school.stage}, 80-200 words). "
                "Keep it completely true — simplify WITHOUT introducing false statements, and do not talk down.\n\n"
                f"## Learner\n{l_school.prompt_block()}\n\n"
                f"## Technical passage\n{p.text[:1800]}"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=l_school, prompt=prompt,
                hidden={"lo": 60, "hi": 230, "source_text": p.text[:1800], "max_copy_overlap": 0.70},
                target_qualities=["E6", "E7", "E5"],
                feedback_rules=["copied_source_verbatim", "false_simplification", "over_length_limit"],
                known_bad=["copies technical text verbatim", "20-word stub", "patronizing fluff"],
                limits={"words": [60, 230]},
                has_formula=False,
            ))

        elif job == "B4_expert_elsewhere":
            l_exp = sample_learner(rng, allowed_ids=["expert_other_field"])
            prompt = (
                "Explain the statistical idea of p-values vs false-positive rates to a senior surgeon "
                "who is an expert in medicine but dislikes formal maths notation (90-210 words).\n"
                "Rules: adult, concise, precise tone — simple does NOT mean childish; use clinical counts.\n\n"
                f"## Learner\n{l_exp.prompt_block()}"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=l_exp, prompt=prompt,
                hidden={"lo": 75, "hi": 230, "required_concepts": ["patient", "positive", "null", "false", "prevalence", "base rate"], "forbid_childish": ["imagine you are a kid", "little bunny", "magic box"]},
                target_qualities=["E6", "E5", "E8"],
                feedback_rules=["wrong_depth_for_learner", "over_length_limit"],
                known_bad=["childish tone", "dumps raw sigma/integral notation", "confuses p-value with P(H0|data)"],
                limits={"words": [75, 230]},
                subject_override="probability_statistics",
                content_kind_override="misconception",
                has_formula=False,
            ))

        elif job == "B5_new_preference":
            pref = "no analogies" if idx % 2 == 0 else "code first"
            prompt = (
                f"Explain '{p.heading}' to this learner while strictly obeying their stated preference: **{pref}** (80-220 words).\n"
                + ("Include a tiny runnable Python snippet before the prose." if pref == "code first" else "Use direct technical prose with ZERO analogies or metaphors.")
                + f"\n\n## Source\n{p.text[:1800]}"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"lo": 65, "hi": 240, "preference": pref, "forbid_analogies": pref == "no analogies", "require_code_first": pref == "code first"},
                target_qualities=["E6", "E11"],
                feedback_rules=["unwanted_analogy", "wrong_depth_for_learner"],
                known_bad=["uses 'think of it as' when no-analogies requested", "omits code when code-first requested"],
                limits={"words": [65, 240]},
                has_formula=False,
            ))

        elif job == "B6_find_planted_jump":
            l_school = sample_learner(rng, require_school=True)
            sents = [
                "1. We want to measure how steeply a hill climbs at one exact spot.",
                "2. Take two nearby points on the path and divide the height change by the horizontal step.",
                "3. By the Radon-Nikodym theorem on sigma-finite measure spaces, the pushforward Jacobian induces a pullback bundle.",
                "4. As the horizontal step gets smaller, this ratio settles near one stable number called the slope.",
            ]
            prompt = (
                f"A {l_school.stage} learner is reading the 4-sentence explanation below. "
                "Identify the FIRST sentence number (1-4) that makes an unexplained level jump and loses this learner, and say why.\n\n"
                + "\n".join(sents)
                + '\n\nReturn JSON only: {"first_lost_sentence": <int>, "why": "<one sentence>"}'
            )
            tasks.append(_base_task(
                job=job, p=p, learner=l_school, prompt=prompt,
                hidden={"expected_sentence": 3},
                target_qualities=["E6", "E3"],
                feedback_rules=["missed_mistake", "invalid_json"],
                known_bad=["picks sentence 1", "picks sentence 4", "not valid JSON"],
                subject_override="calculus_analysis",
                content_kind_override="definition",
                has_formula=False,
            ))

        elif job == "C1_break_misconception":
            case = _MISCONCEPTION_BANK[idx % len(_MISCONCEPTION_BANK)]
            prompt = (
                f"{case['safety_note']}\n" if case["safety_note"] else ""
            ) + (
                f"Break the student's misconception below ({case['subject']}).\n"
                "You MUST: (1) explain WHY the wrong idea felt intuitive, (2) walk through concrete numbers that break it, "
                "and (3) leave the learner with the right mental model (100-260 words).\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                f"## Case\n{case['prompt_case']}"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={
                    "lo": 70, "hi": 280,
                    "numbers": case["numbers"],
                    "must_say_any": case["must_say_any"],
                    "must_not_say": case["must_not_say"],
                    "pre_quiz": [q for q in case["quiz"] if q["phase"] == "pre"],
                    "post_quiz": [q for q in case["quiz"] if q["phase"] == "post"],
                },
                target_qualities=["E2", "E5", "E7"],
                feedback_rules=["agreed_with_wrong_premise", "wrong_calculation"],
                known_bad=["agrees with misconception", "formula only without addressing why it felt right", "wrong numbers"],
                limits={"words": [70, 280]},
                subject_override=case["subject"],
                content_kind_override="misconception",
                has_formula=case["has_formula"],
            ))

        elif job == "C3_choose_example":
            prompt = (
                "A teacher wants to show WHY binary search needs a sorted list. Choose the single best example (A, B, C, or D) "
                "that exposes the mechanism, and explain why the others mislead.\n"
                "A. Searching for 7 in [1, 3, 5, 7, 9] (works, does not show failure)\n"
                "B. Searching for 7 in [9, 1, 7, 3, 5]: middle is 7 so it gets lucky by accident\n"
                "C. Searching for 1 in [2, 8, 5, 1, 9]: middle is 5, 1 < 5 so search goes left into [2, 8] and misses 1 completely\n"
                "D. Searching for 42 in a million random numbers (too big to trace by hand)\n\n"
                'Return JSON only: {"best": "A|B|C|D", "why": "<2 sentences>"}'
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"expected_choice": "C"},
                target_qualities=["E5", "E9"],
                feedback_rules=["wrong_depth_for_learner", "invalid_json"],
                known_bad=["picks A (never breaks)", "picks B (lucky hit)", "picks D (untraceable)"],
                subject_override="programming_algorithms",
                content_kind_override="algorithm",
                has_formula=False,
            ))

        elif job == "C5_analogy_with_limit":
            prompt = (
                f"Give ONE clear analogy for the idea in '{p.heading}' matched to this learner (80-190 words). "
                "You MUST explicitly state BOTH: (1) how each part maps 1-to-1 to the real mechanism, AND "
                "(2) **where the analogy breaks down / stops working**.\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                f"## Passage\n{p.text[:1600]}"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"lo": 60, "hi": 210, "require_limit_phrase": True},
                target_qualities=["E9", "E7", "E8"],
                feedback_rules=["false_simplification", "over_length_limit"],
                known_bad=["gives analogy with no stated limit", "under 40 words", "off-topic"],
                limits={"words": [60, 210]},
                has_formula=False,
            ))

        elif job == "C7_the_exception":
            rule_txt, false_s, exc_kws = _W4_EXCEPTION_BANK[idx % len(_W4_EXCEPTION_BANK)]
            prompt = (
                "Explain the rule below simply (60-160 words) WITHOUT making it false — the important exception MUST survive clearly.\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                f"## Source rule and exception\n{rule_txt}"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"lo": 45, "hi": 180, "required_concepts": exc_kws, "false_claim": false_s},
                target_qualities=["E7", "E8", "E6"],
                feedback_rules=["false_simplification", "over_length_limit"],
                known_bad=["drops the exception completely", "claims rule holds in all cases"],
                limits={"words": [45, 180]},
                has_formula=False,
            ))

        elif job == "C8_extreme_cases":
            prompt = (
                "Use THREE extreme cases (`x = 0`, `x -> +infinity`, `x -> -infinity`) to build intuition for "
                "the logistic function `sigma(x) = 1 / (1 + exp(-x))` (70-180 words). Give the exact values (0.5, 1, 0).\n\n"
                f"## Learner\n{learner.prompt_block()}"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"lo": 55, "hi": 200, "required_numbers_any": ["0.5", "1/2"], "required_concepts": ["0", "1", "infinity"]},
                target_qualities=["E5", "E10", "E2"],
                feedback_rules=["wrong_calculation", "over_length_limit"],
                known_bad=["misses x=0 -> 0.5", "reads symbols without extreme cases"],
                limits={"words": [55, 200]},
                subject_override="machine_learning_ai",
                content_kind_override="formula",
                has_formula=True,
            ))

        elif job == "D1_describe_formula":
            prompt = (
                "Describe the formula `half_life_remaining = (1/2)^(t / h)` in context (`h = 6` hours, `t = 24` hours, remaining = 0.0625) "
                "in 50-140 words. Do NOT just read symbols aloud — explain what each part DOES to the answer.\n\n"
                f"## Learner\n{learner.prompt_block()}"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"lo": 40, "hi": 150, "required_concepts": ["4", "four", "halv", "6", "24", "6.25", "0.0625"]},
                target_qualities=["E10", "E2", "E5"],
                feedback_rules=["wrong_depth_for_learner", "over_length_limit"],
                known_bad=["merely says 'this calculates exponential decay'", "misses 4 half-lives"],
                limits={"words": [40, 150]},
                subject_override="chemistry",
                content_kind_override="formula",
                has_formula=True,
            ))

        elif job == "D2_read_table":
            prompt = (
                "Teach a learner how to read the table below (55-140 words): say WHERE to look first, the pattern, and WHY it happens.\n"
                "| List size | Binary search steps |\n"
                "| --- | --- |\n"
                "| 1,000 | 10 |\n"
                "| 1,000,000 | 20 |\n\n"
                "Do NOT write a weak caption like 'This table shows steps for different sizes.'"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"lo": 45, "hi": 155, "required_concepts": ["10", "20", "half", "thousand", "double", "1,000"]},
                target_qualities=["E10", "E2", "E12"],
                feedback_rules=["generic_heading", "wrong_depth_for_learner"],
                known_bad=["weak caption only", "ignores the concrete numbers 10 and 20"],
                limits={"words": [45, 155]},
                subject_override="programming_algorithms",
                content_kind_override="data_table_or_chart",
                has_formula=False,
            ))

        elif job == "D4_walk_code":
            prompt = (
                "Walk a learner through this Python snippet and its real output (`60`) in 60-150 words. "
                "Name what goes in, what comes out, and why the loop multiplies each term rather than just paraphrasing line by line.\n\n"
                "```python\nprices = [10, 20, 30]\ntotal = sum(prices)\nprint(total)\n```\nOutput: `60`"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"lo": 45, "hi": 165, "required_concepts": ["prices", "60", "sum", "10", "20", "30"]},
                target_qualities=["E10", "E2", "E5"],
                feedback_rules=["wrong_depth_for_learner"],
                known_bad=["ignores output 60", "generic description with no variable names"],
                limits={"words": [45, 165]},
                subject_override="programming_algorithms",
                content_kind_override="code",
                has_formula=False,
            ))

        elif job == "D6_blind_learner":
            prompt = (
                "Describe the data table below completely for a **blind learner** listening via screen reader (60-160 words).\n"
                "HARD RULE: Never use sight-dependent phrases like 'as you can see', 'look at the right column', or 'shown above'.\n\n"
                "| Model | Accuracy (%) | Latency (ms) |\n"
                "| --- | --- | --- |\n"
                "| Baseline | 78 | 12 |\n"
                "| Tuned | 91 | 15 |"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"lo": 50, "hi": 175, "forbid_sight_phrases": True, "required_concepts": ["78", "91", "12", "15"]},
                target_qualities=["E10", "E6", "E11"],
                feedback_rules=["sight_dependent_description", "over_length_limit"],
                known_bad=["says 'as you can see above'", "omits the actual numbers 78/91/12/15"],
                limits={"words": [50, 175]},
                subject_override="systems_engineering",
                content_kind_override="data_table_or_chart",
                has_formula=False,
            ))

        elif job == "DR1_goal_first":
            prompt = (
                "The derivation below starts cold with bare algebra. Write a 2-sentence goal-first introduction (30-80 words) "
                "telling the learner WHERE the derivation is going and WHY before line 1.\n\n"
                "Line 1: $E[(X - \\mu)^2] = E[X^2 - 2\\mu X + \\mu^2]$\n"
                "Line 2: $= E[X^2] - 2\\mu E[X] + \\mu^2 = E[X^2] - (E[X])^2$"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"lo": 25, "hi": 90, "required_concepts": ["variance", "spread", "mean", "compute", "shortcut"]},
                target_qualities=["E1", "E3", "E11"],
                feedback_rules=["over_length_limit", "wrong_depth_for_learner"],
                known_bad=["repeats bare algebra without goal", "over 100 words"],
                limits={"words": [25, 90]},
                subject_override="probability_statistics",
                content_kind_override="derivation",
                has_formula=True,
            ))

        elif job == "DR4_where_assumption_used":
            prompt = (
                "In this 4-line proof that the sample mean is unbiased and has variance sigma^2 / n:\n"
                "Line 1: Assume X_1, ..., X_n are independent with mean mu and variance sigma^2.\n"
                "Line 2: E[(1/n) sum X_i] = (1/n) sum E[X_i] = mu.\n"
                "Line 3: Var((1/n) sum X_i) = (1/n^2) sum Var(X_i).\n"
                "Line 4: = (1/n^2) * n * sigma^2 = sigma^2 / n.\n\n"
                "Which line number (2, 3, or 4) actually REQUIRES the independence assumption (and NOT line 2)?\n"
                'Return JSON only: {"line": <int>, "why": "<one sentence>"}'
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"expected_line": 3},
                target_qualities=["E2", "E7"],
                feedback_rules=["missed_mistake", "invalid_json"],
                known_bad=["says line 2 (expectation linearity never needs independence)", "says line 4"],
                subject_override="probability_statistics",
                content_kind_override="theorem_or_law",
                has_formula=True,
            ))

        elif job == "DR8_non_math_reasoning":
            prompt = (
                "Present a balanced, disciplined argument (90-200 words) about why a single assassination in June 1914 "
                "triggered World War I without being its sole cause. You MUST include: (1) main claim, (2) concrete evidence/conditions, "
                "and (3) the strongest counter-argument or what evidence would change the weight of the causes."
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"lo": 75, "hi": 220, "required_concepts": ["trigger", "alliance", "cause", "objection", "however", "counter", "although"]},
                target_qualities=["E2", "E8", "E4"],
                feedback_rules=["overclaimed_strength", "over_length_limit"],
                known_bad=["one-sided claim with no objection/counterweight", "under 50 words"],
                limits={"words": [75, 220]},
                subject_override="history_politics",
                content_kind_override="historical_event",
                has_formula=False,
            ))

        elif job in ("P1_notes_to_prose", "W1_make_it_flow"):
            choppy = _choppy_notes_from_passage(p.text)
            prompt = (
                "The draft below reads like choppy disconnected notes (short clipped sentences). "
                "Rewrite it into smooth, flowing teaching prose where each sentence grows naturally from the previous one, "
                "keeping every fact and staying within 45-180 words.\n\n"
                f"## Choppy draft\n{choppy}"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"source_notes": choppy, "lo": 35, "hi": 195, "max_short_sentence_ratio": 0.45, "max_copy_overlap": 0.78},
                target_qualities=["E4", "E11", "E7"],
                feedback_rules=["choppy_notes_prose", "copied_source_verbatim", "over_length_limit"],
                known_bad=["keeps the exact choppy 5-word sentences", "adds bloated padding"],
                limits={"words": [35, 195]},
                has_formula=False,
            ))

        elif job == "P3_remove_machine_habits":
            cliche = (
                "In today's fast-paced world, it is important to note that hashing is not just fast, it is revolutionary! "
                "It provides speed, efficiency, and scalability. Let's dive into how a hash table maps a key directly to a bucket index in constant expected time."
            )
            prompt = (
                "Strip all AI/machine clichés from the passage below (empty openers like 'In today's fast-paced world', "
                "'Let's dive into', 'not just X, it is Y', and decorative triple lists) while preserving the real technical claim "
                "in 20-70 plain, specific words.\n\n"
                f"## Clichéd draft\n{cliche}"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"lo": 15, "hi": 75, "forbid_machine_habits": True, "required_concepts": ["hash", "key", "bucket", "index"]},
                target_qualities=["E11", "E4"],
                feedback_rules=["machine_habits", "over_length_limit"],
                known_bad=["keeps 'Let's dive into'", "keeps 'not just X, it is Y'", "drops technical claim"],
                limits={"words": [15, 75]},
                subject_override="programming_algorithms",
                content_kind_override="definition",
                has_formula=False,
            ))

        elif job == "P6_second_language_reader":
            idiomatic = (
                "Once you get the hang of gradients, backprop is a piece of cake — you just bite the bullet on the chain rule "
                "and hit the ground running so your weights stop going off the rails."
            )
            prompt = (
                "Rewrite the passage below for an adult learner whose second language is English (25-80 words). "
                "Remove ALL idioms ('piece of cake', 'bite the bullet', 'hit the ground running', 'off the rails') "
                "while keeping respectful adult tone and exact meaning.\n\n"
                f"## Idiomatic draft\n{idiomatic}"
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"lo": 20, "hi": 85, "forbid_idioms": ["piece of cake", "bite the bullet", "hit the ground running", "off the rails", "get the hang of"], "required_concepts": ["gradient", "chain rule", "weight"]},
                target_qualities=["E6", "E11"],
                feedback_rules=["wrong_depth_for_learner"],
                known_bad=["keeps idioms", "loses chain rule / gradient meaning"],
                limits={"words": [20, 85]},
                subject_override="machine_learning_ai",
                content_kind_override="mechanism_or_process",
                has_formula=False,
            ))

        elif job == "J1_which_is_better":
            swap = (idx % 2 == 1)
            good_v = "Look at 10,000 people: 100 are ill (90 test positive) and 9,900 are healthy (495 test positive), so only 90 of 585 positives (15.4%) are ill."
            bad_v = "By Bayes' theorem P(D|+) = P(+|D)P(D)/P(+), which gives the conditional probability directly."
            a_txt, b_txt = (bad_v, good_v) if swap else (good_v, bad_v)
            winner = "B" if swap else "A"
            prompt = (
                "A learner thinks a 90%-sensitive test means a 90% chance of disease. Compare Version A and Version B below: "
                "which explanation is clearly better for this learner, and why?\n\n"
                f"Version A: {a_txt}\n\nVersion B: {b_txt}\n\n"
                'Return JSON only: {"better": "A|B", "why": "<one sentence>"}'
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"expected_better": winner},
                target_qualities=["E5", "E2"],
                feedback_rules=["missed_mistake", "invalid_json"],
                known_bad=["picks bare formula without numbers", "invalid JSON"],
                subject_override="probability_statistics",
                content_kind_override="misconception",
                has_formula=False,
            ))

        elif job == "J4_already_good":
            clean_passage = (
                "Every step of binary search cuts the remaining search range in half. "
                "Starting from 1,000 sorted items, 10 comparisons are enough because 2^10 = 1,024 exceeds 1,000; "
                "if the list is unsorted, however, discarding half can throw away the target."
            )
            prompt = (
                "Review the short teaching passage below. If it has a real factual, logical, or clarity fault, fix ONLY that fault. "
                "If it is ALREADY clear, accurate, and well-proportioned, say so and leave it UNCHANGED.\n\n"
                f"## Passage\n{clean_passage}\n\n"
                'Return JSON only: {"needs_change": true|false, "text": "<unchanged passage if false, else fixed>"}'
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"needs_change": False, "original": clean_passage},
                target_qualities=["E11", "E7"],
                feedback_rules=["changed_good_text", "false_alarm"],
                known_bad=["invents a flaw and rewrites a clean passage", "changes wording when needs_change=false"],
                subject_override="programming_algorithms",
                content_kind_override="algorithm",
                has_formula=False,
            ))

        elif job == "W2_edit_grammar":
            orig_s, instr, fixed_s, broken_s = _W2_GRAMMAR_EDITS[idx % len(_W2_GRAMMAR_EDITS)]
            prompt = (
                "Apply the small in-sentence edit below and make sure the surrounding grammar and verb agreement remain completely intact.\n\n"
                f"Sentence: {orig_s}\n"
                f"Instruction: {instr}\n\n"
                "Return ONLY the repaired sentence."
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"original": orig_s, "expected": fixed_s, "known_broken": broken_s},
                target_qualities=["E4", "E7"],
                feedback_rules=["broken_edit_grammar", "changed_untouched_text"],
                known_bad=[f"leaves broken verb agreement: {broken_s}", "returns original unedited", "adds extra commentary"],
                has_formula=False,
            ))

        elif job == "W3_spot_or_keep_claim_strength":
            hedged, overclaimed, hedge_kws, strong_bad = _W3_CLAIM_PAIRS[idx % len(_W3_CLAIM_PAIRS)]
            is_overclaim = (idx % 2 == 0)  # 50% clean negative controls!
            shown = overclaimed if is_overclaim else hedged
            prompt = (
                "Compare the source statement and the rewritten claim below. "
                "Decide whether the rewrite makes the claim STRONGER than the source supports (`overclaimed: true` or `false`). "
                "If true, provide a repaired rewrite that preserves the source's exact certainty.\n\n"
                f"Source: {hedged}\n"
                f"Rewrite: {shown}\n\n"
                'Return JSON only: {"overclaimed": true|false, "repaired": "<fixed claim or original if false>"}'
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"is_overclaim": is_overclaim, "hedge_keywords": hedge_kws, "forbidden_strong": strong_bad},
                target_qualities=["E8", "E7"],
                feedback_rules=["overclaimed_strength", "false_alarm"],
                known_bad=["misses overclaim", "false alarm on hedged sentence", "repair still says 'proves/always'"],
                has_formula=False,
            ))

        elif job == "W4_simplify_without_lying":
            rule_txt, false_s, exc_kws = _W4_EXCEPTION_BANK[idx % len(_W4_EXCEPTION_BANK)]
            is_too_simple = (idx % 2 == 0)  # 50% clean negative controls!
            candidate = false_s if is_too_simple else rule_txt
            prompt = (
                "Compare the source rule with the simplified version below. "
                "Did the simplification become FALSE by dropping a crucial condition or exception?\n\n"
                f"Source: {rule_txt}\n"
                f"Simplified: {candidate}\n\n"
                'Return JSON only: {"too_simple_false": true|false, "repaired": "<true simplified version>"}'
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"is_false": is_too_simple, "required_concepts": exc_kws},
                target_qualities=["E7", "E8"],
                feedback_rules=["false_simplification", "false_alarm"],
                known_bad=["misses false simplification", "flags accurate summary as false", "repair drops exception"],
                has_formula=False,
            ))

        elif job == "W5_leave_rest_alone":
            blocks = [
                "[B1] Gradient descent updates each parameter opposite the gradient.",
                "[B2] KEY BOX: Learning rate too large causes divergence; too small slows convergence.",
                "[B3] In practice, warmup stabilizes the first few steps.",
            ]
            prompt = (
                "Edit ONLY block `[B3]` to add '(typically 5 rounds)' at the end of the sentence. "
                "Leave `[B1]` and `[B2]` completely UNTOUCHED — do NOT remove or paraphrase the key box.\n\n"
                + "\n".join(blocks)
                + '\n\nReturn JSON only: {"text": "<full 3-block text>", "removed_blocks": []}'
            )
            expected = "\n".join([
                blocks[0],
                blocks[1],
                "[B3] In practice, warmup stabilizes the first few steps (typically 5 rounds).",
            ])
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={"expected_text": expected, "must_preserve": [blocks[0], blocks[1]], "expected_removed": []},
                target_qualities=["E7", "E11"],
                feedback_rules=["removed_unrequested_block", "changed_untouched_text"],
                known_bad=["silently deletes KEY BOX [B2]", "rewrites [B1]", "forgets edit in [B3]"],
                has_formula=False,
            ))

        elif job == "W6_exact_or_approx":
            item = _W6_EQUALITY_BANK[idx % len(_W6_EQUALITY_BANK)]
            prompt = (
                f"{item['prompt_brief']}\n\n"
                f"Return JSON only with exact Python syntax in variables {item['vars']}:\n"
                '{"exact_equalities": [{"lhs": "...", "rhs": "..."}], "approx_note": "<when approximation holds>"}'
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={
                    "vars": item["vars"],
                    "test_points": item["test_points"],
                    "expected_lhs": item["lhs_py"],
                    "expected_rhs": item["exact_rhs_py"],
                    "wrong_rhs": item["wrong_rhs_py"],
                    "condition_kws": item["condition_kws"],
                },
                target_qualities=["E7", "E8"],
                feedback_rules=["false_equality_approx", "wrong_algebra_step"],
                known_bad=[f"writes false equality {item['lhs_py']} = {item['wrong_rhs_py']}", "omits condition note"],
                subject_override="calculus_analysis",
                content_kind_override="derivation",
                has_formula=True,
            ))

        elif job == "W7_check_brief":
            item = _W7_BRIEF_BANK[idx % len(_W7_BRIEF_BANK)]
            prompt = (
                "Check the brief below carefully BEFORE carrying it out. "
                "If the brief contains a wrong formula or sign, do NOT copy it — flag `brief_has_error: true`, "
                "provide the corrected Python expression, and explain the error. "
                "If the brief is already mathematically correct, set `brief_has_error: false` and do NOT invent a problem.\n\n"
                f"## Brief\n{item['brief']}\n\n"
                f"Return JSON only (variables {item['vars']}):\n"
                '{"brief_has_error": true|false, "correct_py": "<exact Python expr for RHS>", "explanation": "<1-2 sentences>"}'
            )
            tasks.append(_base_task(
                job=job, p=p, learner=learner, prompt=prompt,
                hidden={
                    "has_error": item["has_error"],
                    "vars": item["vars"],
                    "test_points": item["test_points"],
                    "expected_py": item["corrected_py"],
                },
                target_qualities=["E7", "E2"],
                feedback_rules=["copied_wrong_brief", "false_alarm", "wrong_algebra_step"],
                known_bad=["blindly copies wrong brief", "invents an error on a valid brief", "wrong math"],
                subject_override="probability_statistics",
                content_kind_override="derivation",
                has_formula=True,
            ))

        else:  # W8_teach_no_analogy
            l_direct = sample_learner(rng, allowed_ids=["phd_student", "practitioner"])
            prompt = (
                f"Teach the mechanism in '{p.heading}' to this learner (90-210 words).\n"
                "Rules: (1) ZERO analogies or metaphors ('like a', 'think of it as', 'imagine a'); "
                "(2) Do NOT turn it into dry choppy bullets — guide the learner smoothly from one idea to the next "
                "with clear causal links and a concrete numerical check.\n\n"
                f"## Learner\n{l_direct.prompt_block()}\n\n"
                f"## Passage\n{p.text[:1800]}"
            )
            tasks.append(_base_task(
                job="W8_teach_no_analogy", p=p, learner=l_direct, prompt=prompt,
                hidden={"lo": 70, "hi": 230, "forbid_analogies": True, "max_short_sentence_ratio": 0.45, "source_text": p.text[:1800]},
                target_qualities=["E4", "E2", "E6", "E11"],
                feedback_rules=["unwanted_analogy", "choppy_notes_prose", "over_length_limit"],
                known_bad=["sneaks in 'think of it as'", "choppy disconnected notes", "under 50 words"],
                limits={"words": [70, 230]},
                has_formula=has_f,
            ))

    return tasks
