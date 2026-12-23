"""Synthetic learner profiles (Catalogue §2.2 & Guide §11.2).

11 learner stages × 5 separate settings (`stage`, `knows`/`shaky`, `wrong_idea`,
`purpose`, `preference`), explicitly including the two trap profiles:
- An expert in one field who is new in another (adult language, zero assumed jargon)
- A strong young student (Class 8 ready for a real proof)

All learners are invented — zero real student data is ever used.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

SCHOOL_STAGE_IDS = frozenset({"primary", "class_8", "class_9_10", "class_12"})
GRAD_PLUS_STAGE_IDS = frozenset({"masters", "phd_student"})


@dataclass(frozen=True)
class LearnerProfile:
    id: str
    level: str
    stage: str
    archetype: str
    goal: str
    purpose: str
    main_need: str
    knows: tuple[str, ...]
    shaky: tuple[str, ...]
    misconceptions: tuple[str, ...]
    time_budget: str
    language_level: str
    preference: str
    is_school: bool = False
    is_grad_plus: bool = False
    trap_profile: str = ""
    persona: str = ""       # which archetype of personas.py; empty for the 11 basic stages

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "level": self.level,
            "stage": self.stage,
            "archetype": self.archetype,
            "goal": self.goal,
            "purpose": self.purpose,
            "main_need": self.main_need,
            "knows": list(self.knows),
            "shaky": list(self.shaky),
            "wrong_idea": self.misconceptions[0] if self.misconceptions else "",
            "misconceptions": list(self.misconceptions),
            "time_budget": self.time_budget,
            "language_level": self.language_level,
            "preference": self.preference,
            "is_school": self.is_school,
            "is_grad_plus": self.is_grad_plus,
            "trap_profile": self.trap_profile,
            "persona": self.persona or self.id,
        }

    def prompt_block(self) -> str:
        trap = f"\nSpecial note: {self.trap_profile}" if self.trap_profile else ""
        return (
            f"Learner stage: {self.stage} ({self.archetype})\n"
            f"Purpose: {self.purpose} — {self.goal}\n"
            f"Knows well: {', '.join(self.knows)}\n"
            f"Shaky on: {', '.join(self.shaky)}\n"
            f"Likely wrong idea: {self.misconceptions[0]}\n"
            f"Main need: {self.main_need}\n"
            f"Time budget: {self.time_budget}\n"
            f"Language: {self.language_level}\n"
            f"Preference: {self.preference}{trap}"
        )

    @staticmethod
    def block_of(prompt: str) -> str:
        """The learner description inside a prompt, or an empty string."""
        m = re.search(r"Learner stage: .*?\nPreference: [^\n]*(?:\nSpecial note: [^\n]*)?", prompt, re.S)
        return m[0] if m else ""


ARCHETYPES: list[dict[str, Any]] = [
    {
        "id": "primary",
        "level": "primary",
        "stage": "Primary school",
        "archetype": "Primary school pupil (age 9-10)",
        "purpose": "curiosity",
        "goal": "See why a rule works using everyday objects and small whole numbers",
        "main_need": "Concrete visual stories, tiny whole numbers, one short step at a time",
        "knows": ("counting and grouping", "basic addition and multiplication", "simple halves and quarters"),
        "shaky": ("negative numbers", "fractions with different denominators"),
        "misconceptions": (
            "thinks multiplying always makes a number bigger",
            "thinks heavier objects always fall faster than lighter ones",
        ),
        "time_budget": "10 minutes",
        "language_level": "warm, very clear everyday English",
        "preferences": (
            "examples from daily life",
            "short",
        ),
        "is_school": True,
    },
    {
        "id": "class_8",
        "level": "class 8",
        "stage": "Class 6-8",
        "archetype": "Class 8 student",
        "purpose": "exam",
        "goal": "Understand why a formula or rule works without memorizing blindly",
        "main_need": "Everyday words, small concrete numbers, very short steps",
        "knows": ("fractions and ratios", "basic arithmetic", "plotting points on a graph"),
        "shaky": ("algebraic rearrangements", "conditional probability"),
        "misconceptions": (
            "thinks a larger denominator always means a larger fraction",
            "assumes correlation means one variable directly causes the other",
            "confuses speed with acceleration",
        ),
        "time_budget": "15 minutes",
        "language_level": "simple everyday English",
        "preferences": (
            "examples from daily life",
            "short",
            "English is my second language",
        ),
        "is_school": True,
        "traps": ("", "Strong young student: Class 8, but ready for a real proof — do not talk down."),
    },
    {
        "id": "class_9_10",
        "level": "class 10",
        "stage": "Class 9-10",
        "archetype": "Class 10 student",
        "purpose": "exam",
        "goal": "Build rock-solid understanding for board exams and science labs",
        "main_need": "Clear causal steps, worked examples with units, explicit distinction between similar terms",
        "knows": ("linear equations", "basic trigonometry", "atoms and chemical formulas"),
        "shaky": ("quadratic graphs", "balancing redox reactions", "distinguishing triggers from causes"),
        "misconceptions": (
            "thinks force is required to keep an object moving at constant speed",
            "confuses a historical trigger with underlying long-term causes",
        ),
        "time_budget": "20 minutes",
        "language_level": "clear school textbook English",
        "preferences": (
            "examples from daily life",
            "show all the maths",
            "English is my second language",
        ),
        "is_school": True,
    },
    {
        "id": "class_12",
        "level": "class 12",
        "stage": "Class 11-12",
        "archetype": "Class 12 student",
        "purpose": "exam",
        "goal": "Exam preparation with zero skipped algebra steps",
        "main_need": "Every algebra step shown explicitly, plus common exam traps",
        "knows": ("single-variable calculus", "vectors and matrices basics", "probability rules"),
        "shaky": ("chain rule on nested functions", "chemical equilibrium shifts", "Bayes updates"),
        "misconceptions": (
            "drops chain-rule factors when differentiating composite functions",
            "forgets sign flips when dividing an inequality by a negative number",
            "treats independent and mutually exclusive events as the same thing",
        ),
        "time_budget": "25 minutes",
        "language_level": "clear textbook English",
        "preferences": (
            "show all the maths",
            "no analogies",
        ),
        "is_school": True,
    },
    {
        "id": "undergraduate",
        "level": "undergraduate",
        "stage": "Undergraduate",
        "archetype": "Undergraduate",
        "purpose": "build something",
        "goal": "Pass a university course and build a working implementation",
        "main_need": "Links to earlier ideas, clean notation, worked examples and runnable code",
        "knows": ("linear algebra", "multivariable calculus", "Python programming", "basic probability"),
        "shaky": ("eigenvalue intuition", "asymptotic bounds", "statistical power"),
        "misconceptions": (
            "assumes sample mean variance equals population variance without dividing by n",
            "confuses algorithmic time complexity with constant-factor runtime",
            "mixes up matrix row/column broadcasting shapes",
        ),
        "time_budget": "40 minutes",
        "language_level": "standard university English",
        "preferences": (
            "code first",
            "show all the maths",
        ),
    },
    {
        "id": "masters",
        "level": "master's",
        "stage": "Master's student",
        "archetype": "Master's student",
        "purpose": "research",
        "goal": "Understand assumptions, failure cases, and how to adapt the method",
        "main_need": "Assumptions stated up front, where approximations break, links to adjacent methods",
        "knows": ("probability and linear algebra", "gradient-based optimization", "experimental design"),
        "shaky": ("finite-sample concentration bounds", "identifiability assumptions"),
        "misconceptions": (
            "assumes asymptotic approximations stay accurate when sample size is small or assumptions fail",
            "ignores selection bias when interpreting observational data",
        ),
        "time_budget": "30 minutes",
        "language_level": "concise graduate-level English",
        "preferences": (
            "show all the maths",
            "no analogies",
            "code first",
        ),
        "is_grad_plus": True,
    },
    {
        "id": "phd_student",
        "level": "phd",
        "stage": "PhD student",
        "archetype": "PhD student",
        "purpose": "research",
        "goal": "Use the method rigorously in research and extend it",
        "main_need": "Exact assumptions, boundary conditions, full rigour, no hand-holding",
        "knows": ("measure-theoretic probability", "convex optimization", "formal proof writing", "numerical computing"),
        "shaky": ("hidden regularity constants", "non-asymptotic tightness"),
        "misconceptions": (
            "assumes asymptotic convergence guarantees hold at finite sample sizes without checking constants",
            "overlooks hidden regularity conditions when exchanging limits and integrals",
        ),
        "time_budget": "20 minutes (dense, direct)",
        "language_level": "concise technical English",
        "preferences": (
            "no analogies",
            "show all the maths",
        ),
        "is_grad_plus": True,
    },
    {
        "id": "practitioner",
        "level": "practitioner",
        "stage": "Working practitioner",
        "archetype": "Working practitioner",
        "purpose": "build something",
        "goal": "Apply the concept safely in production on Monday",
        "main_need": "Trade-offs, runnable code, failure modes, memory/latency cost",
        "knows": ("production backend engineering", "Python and SQL", "debugging systems", "percentages"),
        "shaky": ("conditional probability", "tail-latency math"),
        "misconceptions": (
            "conflates memory bandwidth limits with total memory capacity",
            "assumes lower training loss always means better live generalization",
            "estimates latency from averages instead of tail percentiles",
        ),
        "time_budget": "15 minutes",
        "language_level": "direct engineering English",
        "preferences": (
            "no analogies",
            "code first",
            "short",
        ),
    },
    {
        "id": "expert_other_field",
        "level": "expert from another field",
        "stage": "Expert from another field",
        "archetype": "Surgeon / Senior Lawyer learning a new technical domain",
        "purpose": "teach others",
        "goal": "Grasp the real mechanism accurately in adult language without assumed maths jargon",
        "main_need": "Respectful adult tone, exact mechanism, zero childish simplification, bridge from domain intuition",
        "knows": ("scientific evidence & clinical or legal reasoning", "reading real-world case tables", "percentages"),
        "shaky": ("formal mathematical notation", "conditional probability formulas"),
        "misconceptions": (
            "assumes a 90% sensitive test means a 90% chance of disease when positive",
            "assumes statistical significance automatically implies practical importance",
        ),
        "time_budget": "15 minutes",
        "language_level": "sharp, adult plain English (simple does NOT mean childish)",
        "preferences": (
            "no analogies",
            "short",
            "examples from daily life",
        ),
        "traps": ("Expert in another field: adult reasoning and precision, zero assumed maths jargon — never talk down.",),
    },
    {
        "id": "career_changer",
        "level": "career changer",
        "stage": "Career changer",
        "archetype": "Career changer",
        "purpose": "interview",
        "goal": "Build genuine confidence and land a first technical role",
        "main_need": "Clear prerequisite order, zero assumed jargon, encouraging but honest feedback",
        "knows": ("spreadsheet analysis", "basic Python scripts", "business problem framing"),
        "shaky": ("matrix shapes", "asymptotic notation", "contract law basics"),
        "misconceptions": (
            "assumes every ML model requires deep learning rather than simpler baselines",
            "confuses syntax familiarity with conceptual understanding of the underlying algorithm",
        ),
        "time_budget": "30 minutes",
        "language_level": "plain, warm, jargon-free English",
        "preferences": (
            "examples from daily life",
            "code first",
            "English is my second language",
        ),
    },
    {
        "id": "curious_adult",
        "level": "curious adult",
        "stage": "Curious adult",
        "archetype": "Curious adult learner",
        "purpose": "curiosity",
        "goal": "Understand the surprising core idea deeply without slogging through textbook drills",
        "main_need": "Start with the surprise or need, real numbers, crisp intuition, honest limits",
        "knows": ("everyday arithmetic and percentages", "reading news charts", "general world knowledge"),
        "shaky": ("algebraic manipulation", "statistical base rates"),
        "misconceptions": (
            "thinks rare diseases also mean rare carriers",
            "thinks a smooth curve cannot have hidden trade-offs",
        ),
        "time_budget": "15 minutes",
        "language_level": "engaging, clear adult prose",
        "preferences": (
            "examples from daily life",
            "short",
        ),
    },
]


def all_learner_ids() -> list[str]:
    return [a["id"] for a in ARCHETYPES]


def sample_learner(
    rng: random.Random,
    *,
    allowed_ids: list[str] | None = None,
    prefer_levels: list[str] | None = None,
    require_school: bool = False,
    require_grad_plus: bool = False,
) -> LearnerProfile:
    pool = [a for a in ARCHETYPES if not allowed_ids or a["id"] in allowed_ids]
    if require_school:
        pool = [a for a in pool if a.get("is_school")] or pool
    if require_grad_plus:
        pool = [a for a in pool if a.get("is_grad_plus")] or pool
    if prefer_levels:
        matched = [a for a in pool if a["id"] in prefer_levels or a["level"] in prefer_levels or a["stage"] in prefer_levels]
        if matched:
            pool = matched
    arch = rng.choice(pool)
    misc = rng.choice(arch["misconceptions"])
    pref = rng.choice(arch["preferences"])
    traps = arch.get("traps") or ("",)
    trap = rng.choice(traps)
    return LearnerProfile(
        id=arch["id"],
        level=arch["level"],
        stage=arch["stage"],
        archetype=arch["archetype"],
        goal=arch["goal"],
        purpose=arch["purpose"],
        main_need=arch["main_need"],
        knows=arch["knows"],
        shaky=arch["shaky"],
        misconceptions=(misc,),
        time_budget=arch["time_budget"],
        language_level=arch["language_level"],
        preference=pref,
        is_school=bool(arch.get("is_school")),
        is_grad_plus=bool(arch.get("is_grad_plus")),
        trap_profile=trap,
    )


# personas.py speaks of finer groups; every group belongs to one of the 11 basic stages.
_BASE_ID = {"working_engineer": "practitioner", "manager": "practitioner"}
_STAGE_NAME = {"primary": "Primary school", "class_8": "Class 6-8", "class_9_10": "Class 9-10", "class_12": "Class 11-12", "undergraduate": "Undergraduate", "masters": "Master's", "phd_student": "PhD and research",
               "working_engineer": "Working professional", "manager": "Working professional", "expert_other_field": "Expert from another field", "career_changer": "Career changer", "curious_adult": "Curious adult"}
# How well a group fits material of each level. Adults and experts meet every level.
_FIT = {"school": {"primary": 2.5, "class_8": 5, "class_9_10": 8, "class_12": 5, "undergraduate": 1, "masters": 6, "phd_student": 4},
        "undergraduate": {"primary": 0.7, "class_8": 2, "class_9_10": 9, "class_12": 13, "undergraduate": 4, "masters": 10, "phd_student": 8},
        "graduate": {"primary": 0.3, "class_8": 1, "class_9_10": 7, "class_12": 16, "undergraduate": 5, "masters": 12, "phd_student": 11}}


def level_of(raw: str) -> str:
    """The free-form level of a book or rule, as school, undergraduate or graduate."""
    low = (raw or "").lower()
    if re.search(r"grad(?!e)(?<!undergrad)|phd|master|research", low.replace("undergraduate", "")):
        return "graduate"
    return "school" if re.search(r"school|primary|class|grade|child", low) else "undergraduate"


def learner_for(subject: str, level: str, rng: random.Random) -> LearnerProfile:
    """An invented learner who could plausibly meet this subject at this level.

    About a third are at school and a quarter in or after a master's, whatever the mix of books.
    """
    from qwen_rl.generator import personas as P

    fit = _FIT[level_of(level)]
    weights = [fit.get(band, 2.0) for _, band, *_ in P.PEOPLE]
    pid, band, who, knows, need = rng.choices(P.PEOPLE, weights)[0]
    known, shaky, wrong = P.BY_SUBJECT.get(subject, P.BY_SUBJECT["practical_skills"])[P.BAND[band]]
    purpose, goal = rng.choice(P.PURPOSES[P.WORLD[band]])
    base = _BASE_ID.get(band, band)
    return LearnerProfile(
        id=base, level=_STAGE_NAME[band], stage=_STAGE_NAME[band], archetype=who, goal=goal, purpose=purpose, main_need=need,
        knows=(knows, known), shaky=(shaky,), misconceptions=(wrong,), time_budget=rng.choice(P.TIMES), language_level=rng.choice(P.LANGUAGE[band]),
        preference=rng.choice(P.PREFERENCES), is_school=base in SCHOOL_STAGE_IDS, is_grad_plus=base in GRAD_PLUS_STAGE_IDS,
        trap_profile=rng.choice(P.ACCESS) if rng.random() < 0.18 else "", persona=pid)
