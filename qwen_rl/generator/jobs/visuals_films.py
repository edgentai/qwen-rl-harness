"""Interactive Widgets (Catalogue §5: WD1-WD7, WC1-WC9 across 12 shapes)
and Manim Films (Catalogue §6: F1-F8 story, M1-M8 code).
"""

from __future__ import annotations

import random
from typing import Any

from qwen_rl.generator.clean import Passage
from qwen_rl.generator.learners import LearnerProfile

# 12 Widget shapes from Catalogue §5.3 spread across diverse subjects
WIDGET_SHAPES: list[dict[str, Any]] = [
    {"shape": "move_value_curve", "subject": "economics_finance", "title": "Price Cap Shortage Explorer",
     "spec": "Demand Q_d = 100 - 2*P, Supply Q_s = 20 + 2*P (equilibrium P=20, Q=60). Slider sets cap P_cap in [10, 30]. If P_cap < 20, shortage = (100 - 2*P_cap) - (20 + 2*P_cap); if P_cap >= 20, shortage MUST be 0 (non-binding!).",
     "fn_name": "computeShortage", "cases": [(15, 20), (20, 0), (25, 0), (10, 40)]},
    {"shape": "step_process", "subject": "programming_algorithms", "title": "Binary Search Range Stepper",
     "spec": "Given sorted array length N, after k steps the remaining items count is ceil(N / 2^k).",
     "fn_name": "remainingItems", "cases": [(1000, 10), (16, 1)]},
    {"shape": "sort_classify", "subject": "chemistry", "title": "pH Acid-Base Classifier",
     "spec": "Classify pH < 7 as 'acidic', pH == 7 as 'neutral', pH > 7 as 'basic'.",
     "fn_name": "classifyPH", "cases": [(2.9, "acidic"), (7, "neutral"), (9.5, "basic")]},
    {"shape": "build_it", "subject": "physics", "title": "Series Resistor Total Builder",
     "spec": "Given two resistors R1 and R2 in series, total resistance is R1 + R2 and current for voltage V is V / (R1 + R2).",
     "fn_name": "seriesCurrent", "cases": [(10, 2, 3, 2.0)]},
    {"shape": "random_trials", "subject": "probability_statistics", "title": "Positive Test Base-Rate Counter",
     "spec": "Out of 10,000 people with prevalence p (percent), sensitivity 90%, false positive 5%: true_pos = 10000*(p/100)*0.9, false_pos = 10000*(1-p/100)*0.05, ppv = 100*true_pos/(true_pos+false_pos).",
     "fn_name": "computePPV", "cases": [(1, 15.38), (10, 66.67)]},
    {"shape": "compare_side_by_side", "subject": "systems_engineering", "title": "Linear vs Binary Lookup Comparison",
     "spec": "Compare worst-case linear lookups (N) vs binary lookups (ceil(log2(N))).",
     "fn_name": "compareSteps", "cases": [(1024, 10)]},
    {"shape": "break_assumption", "subject": "physics", "title": "Projectile Time vs Horizontal Speed",
     "spec": "Vertical speed vy determines flight time T = 2*vy/9.8; changing horizontal speed vx changes range = vx*T but NEVER changes flight time T.",
     "fn_name": "flightTime", "cases": [(10, 2.04)]},
    {"shape": "drag_geometry", "subject": "linear_algebra", "title": "2D Vector Rotation Explorer",
     "spec": "Rotate vector (1, 1) by theta radians: x' = cos(theta) - sin(theta), y' = sin(theta) + cos(theta); length stays sqrt(2).",
     "fn_name": "rotateVec", "cases": [(0.5, 0.3982)]},
    {"shape": "timeline_map", "subject": "biology", "title": "Half-Life Decay Timeline",
     "spec": "Remaining fraction = 0.5 ** (t / h) for elapsed hours t and half-life h.",
     "fn_name": "remainingFraction", "cases": [(24, 6, 0.0625)]},
    {"shape": "grid_matrix", "subject": "biology", "title": "Punnett Square Carrier Grid",
     "spec": "For disease frequency q^2 = 1/N, allele q = 1/sqrt(N), carrier frequency = 2*(1-q)*q.",
     "fn_name": "carrierFreq", "cases": [(2500, 0.0392)]},
    {"shape": "threshold_cost", "subject": "medicine_health", "title": "Screening Threshold Trade-off",
     "spec": "As threshold rises, false positives drop while missed true cases rise.",
     "fn_name": "alertCount", "cases": [(50, 50)]},
    {"shape": "follow_evidence", "subject": "language_literature_writing", "title": "Evidence Span Highlighter",
     "spec": "Clicking a claim highlights the exact supporting quote in the passage.",
     "fn_name": "matchQuote", "cases": [(1, 1)]},
]

_WIDGET_OR_NOT_CASES = [
    ("Letting a student drag a price cap above and below equilibrium price to watch shortage appear or vanish.", "widget"),
    ("Stating a short historical date and treaty name.", "nothing"),
    ("Showing a static 4-box server pipeline diagram.", "figure"),
    ("Showing a secant line smoothly tilting into a tangent over 20 seconds.", "film"),
    ("Comparing 3 fixed numbers across 4 rows of benchmark latencies.", "table"),
]

_FILM_OR_NOT_CASES = [
    ("Showing a secant line smoothly turning into the tangent line as delta-x shrinks to zero.", True),
    ("Showing two balls — one dropped straight down and one thrown sideways — hitting the ground at the exact same instant.", True),
    ("Listing five legal elements of a valid contract in bullet points.", False),
    ("Giving the formal definition of a prime number.", False),
    ("Showing sample means piling up into a bell curve as more random samples are drawn over time.", True),
]


def generate_widget_tasks(
    passages: list[Passage],
    learners: list[LearnerProfile],
    rng: random.Random,
    *,
    limit: int = 250,
) -> list[dict[str, Any]]:
    """Generate the 12.5% Interactive Widgets area (WD1, WD4, WC1, WC3/widget_build, WC5, WC6)."""
    tasks: list[dict[str, Any]] = []
    if not passages:
        return tasks
    shuffled = list(passages)
    rng.shuffle(shuffled)
    jobs = ["WD1_widget_or_not", "WC1_calc_function", "widget_build", "WC5_fix_wrong_value", "WC6_write_widget_test"]

    for idx in range(limit):
        p = shuffled[idx % len(shuffled)]
        learner = rng.choice(learners)
        shape_info = WIDGET_SHAPES[idx % len(WIDGET_SHAPES)]
        job = jobs[idx % len(jobs)]

        if job == "WD1_widget_or_not":
            desc, expected = _WIDGET_OR_NOT_CASES[idx % len(_WIDGET_OR_NOT_CASES)]
            prompt = (
                "Does this teaching moment need an interactive widget, a still figure, a film, a table, or nothing?\n"
                "Note: 'nothing' is often the right answer when plain prose is clearest.\n\n"
                f"Moment: {desc}\n\n"
                'Return JSON only: {"medium": "widget|figure|film|table|nothing", "why": "<1-2 sentences>"}'
            )
            hidden = {"expected_medium": expected}
            fb = ["wrong_visual_medium", "slider_in_film"]
            subj = p.canonical_subject

        elif job == "WC1_calc_function":
            # Price cap non-binding trap (Catalogue §5.5 example!)
            prompt = (
                "Write ONLY the pure Python calculation function `compute_shortage(p_cap)` for an economics price-cap widget:\n"
                "Demand is `Q_d = 100 - 2 * P`, supply is `Q_s = 20 + 2 * P` (equilibrium P = 20, Q = 60).\n"
                "CRITICAL: If `p_cap >= 20` (above or equal to equilibrium), the cap is NOT binding and shortage MUST be `0` (never negative!).\n"
                "If `p_cap < 20`, return `Q_d(p_cap) - Q_s(p_cap)`.\n\n"
                'Return JSON only: {"python_code": "def compute_shortage(p_cap):\\n    ..."}'
            )
            hidden = {
                "fn_name": "compute_shortage",
                "hidden_tests": [{"arg": 15, "expected": 20}, {"arg": 20, "expected": 0}, {"arg": 25, "expected": 0}, {"arg": 10, "expected": 40}],
            }
            fb = ["wrong_calculation", "broken_widget_contract"]
            subj = "economics_finance"

        elif job == "WC5_fix_wrong_value":
            prompt = (
                "The price-cap widget code below runs with zero errors, EXCEPT it has a mathematical bug when the price cap is ABOVE the equilibrium price (e.g. `p_cap = 25` shows `-20` instead of `0`).\n"
                "Buggy code:\n```python\ndef compute_shortage(p_cap):\n    qd = 100 - 2 * p_cap\n    qs = 20 + 2 * p_cap\n    return qd - qs\n```\n"
                "Fix the function so non-binding caps (`p_cap >= 20`) return `0` while binding caps return the exact shortage.\n\n"
                'Return JSON only: {"python_code": "def compute_shortage(p_cap):\\n    ...", "bug_explained": "<one sentence>"}'
            )
            hidden = {
                "fn_name": "compute_shortage",
                "hidden_tests": [{"arg": 15, "expected": 20}, {"arg": 20, "expected": 0}, {"arg": 25, "expected": 0}, {"arg": 30, "expected": 0}],
            }
            fb = ["wrong_calculation", "broken_widget_contract"]
            subj = "economics_finance"

        elif job == "WC6_write_widget_test":
            prompt = (
                "Write a JavaScript widget test body given `(doc, win)` that catches BOTH:\n"
                "1. A dead slider (`#w0-cap`) that fails to update `#w0-out` when changed from 15 to 25, AND\n"
                "2. A buggy widget that displays `-20` instead of `0` when the cap is set to 25 (above equilibrium).\n"
                "Do NOT read the widget's own answer as truth — assert against expected values `20` (at cap=15) and `0` (at cap=25).\n\n"
                'Return JSON only: {"test": "<JS test body>"}'
            )
            hidden = {"required_tokens": ["w0-cap", "w0-out", "25", "15", "0", "20"]}
            fb = ["broken_widget_contract"]
            subj = "economics_finance"

        else:  # widget_build (across all 12 shapes!)
            prefix = "w0-"
            prompt = (
                f"Build a small, self-contained interactive teaching widget (shape: `{shape_info['shape']}`) for:\n"
                f"**{shape_info['title']}**: {shape_info['spec']}\n"
                f"Rules:\n"
                f"- Every HTML element `id` must start with `{prefix}`.\n"
                "- Include an interactive control (`<input>`, `<button>`, or `<select>`) AND a reset button.\n"
                "- No external CDN scripts or network calls; work cleanly at both 1100px and 400px width.\n"
                "- `explanation` must be plain TTS-safe spoken text naming a control actually in `html`.\n"
                "- `test` drives the control and verifies real expected numbers (never reads widget output as truth).\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                'Return JSON only: {"heading": "...", "html": "...", "css": "...", "script": "...", "explanation": "...", "test": "..."}'
            )
            hidden = {"prefix": prefix, "shape": shape_info["shape"], "require_control": True, "require_test": True}
            fb = ["broken_widget_contract", "unsayable_narration_symbols"]
            subj = shape_info["subject"]

        tasks.append({
            "area": "widgets",
            "family": "widget",
            "job": job,
            "widget_shape": shape_info["shape"],
            "target_qualities": ["E5", "E10", "E7"],
            "subject": subj,
            "content_kind": p.content_kind,
            "has_formula": True,
            "learner": learner.to_dict(),
            "source": p.source.to_dict(),
            "prompt": prompt,
            "files": {},
            "tools": ["python"] if job in ("WC1_calc_function", "WC5_fix_wrong_value") else [],
            "limits": {},
            "hidden": hidden,
            "known_bad": ["unprefixed HTML IDs", "negative shortage for non-binding price cap", "self-confirming test"],
            "rubric": ["Accurate hidden calculation", "Clean widget contract & pedagogically meaningful control"],
            "feedback_rules": fb,
        })

    return tasks


def generate_film_tasks(
    passages: list[Passage],
    learners: list[LearnerProfile],
    rng: random.Random,
    *,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Generate the 10% Manim Films area (F1, F2, F5, F6/film_plan, F7, M1/M2/manim_beat, M3)."""
    tasks: list[dict[str, Any]] = []
    if not passages:
        return tasks
    shuffled = list(passages)
    rng.shuffle(shuffled)
    jobs = ["F1_film_or_not", "choose_medium", "film_plan", "F7_fix_storyboard", "manim_beat", "M3_fix_render_error"]

    for idx in range(limit):
        p = shuffled[idx % len(shuffled)]
        learner = rng.choice(learners)
        job = jobs[idx % len(jobs)]

        if job == "F1_film_or_not":
            desc, needs_film = _FILM_OR_NOT_CASES[idx % len(_FILM_OR_NOT_CASES)]
            prompt = (
                "Should this teaching moment be a short animated Manim **film** (`needs_film: true`) or NOT (`false`)?\n"
                "Rule: only use a film when motion over time IS the idea itself. 'No film' is often right.\n\n"
                f"Concept: {desc}\n\n"
                'Return JSON only: {"needs_film": true|false, "why": "<one sentence>"}'
            )
            fam = "film_plan"
            hidden = {"expected_needs_film": needs_film}
            fb = ["wrong_visual_medium", "invalid_json"]

        elif job == "choose_medium":
            desc, expected = _WIDGET_OR_NOT_CASES[idx % len(_WIDGET_OR_NOT_CASES)]
            if expected == "nothing" or expected == "table":
                desc, expected = ("Showing a 2D vector rotating continuously over 25 seconds.", "film") if idx % 2 == 0 else ("Letting the learner drag a threshold slider.", "widget")
            elif expected == "figure":
                expected = "diagram"
            prompt = (
                "Choose the single best visual medium: `diagram`, `widget`, or `film` (NO viewer controls in films).\n\n"
                f"Teaching moment: {desc}\n\n"
                'Return JSON only: {"medium": "diagram|widget|film", "why": "<1-2 sentences>"}'
            )
            fam = "film_plan"
            hidden = {"expected_medium": expected}
            fb = ["slider_in_film", "wrong_visual_medium"]

        elif job == "film_plan":
            cap_s = rng.choice([30, 45, 60])
            prompt = (
                f"Design a short animated Manim film storyboard (<= {cap_s} seconds, 3 to 5 beats: hook, problem, build, turn, landing) "
                "teaching one visual idea from the passage below.\n"
                "Rules:\n"
                "- Passive film ONLY: NEVER include sliders, buttons, hover, or viewer controls.\n"
                "- Narration paced at ~2.5 words/sec, plain speech (no raw TeX symbols).\n"
                "- Every beat must animate a genuine change on screen (not a static slide).\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                f"<passage>\n{p.text[:2200]}\n</passage>\n\n"
                'Return JSON only: {"title": "...", "napkin_takeaway": "<1 sentence viewer can say after>", '
                '"beats": [{"id": 1, "title": "...", "seconds": 8, "narration": "...", "visual": "..."}]}'
            )
            fam = "film_plan"
            hidden = {"max_seconds": cap_s, "min_beats": 3, "max_beats": 5}
            fb = ["slider_in_film", "over_length_limit", "unsayable_narration_symbols"]

        elif job == "F7_fix_storyboard":
            prompt = (
                "The 2-beat film storyboard below has TWO faults: (1) it puts a viewer slider inside a passive film, and "
                "(2) beat 2 is a static text slide with no motion. Fix both faults in a clean 3-beat storyboard (<=35s).\n"
                "Bad storyboard: Beat 1 (10s): 'Drag the slider to tilt the secant line.' Beat 2 (10s): 'Show static slide of derivative formula.'\n\n"
                'Return JSON only: {"faults_found": ["slider_in_film", "static_beat"], '
                '"beats": [{"id": 1, "title": "...", "seconds": 8, "narration": "...", "visual": "..."}]}'
            )
            fam = "film_plan"
            hidden = {"max_seconds": 35, "min_beats": 3, "max_beats": 4}
            fb = ["slider_in_film", "static_beat"]

        elif job == "M3_fix_render_error":
            prompt = (
                "Fix the Python syntax / Manim call error in the beat below while keeping `# title:` and `# narration:` headers "
                "and real visual motion via `self.play(...)`:\n"
                "# title: Rotate basis vector\n"
                "# narration: Watch the unit vector turn smoothly counterclockwise by ninety degrees around the origin.\n"
                "vec = Arrow(ORIGIN, RIGHT\n"
                "self.play(Rotate(vec, angle=PI / 2))\n\n"
                "Return ONLY the fixed beat file contents (no markdown fences)."
            )
            fam = "film_code"
            hidden = {"require_play": True, "min_narration_words": 8, "max_narration_words": 40}
            fb = ["invalid_manim_code", "static_beat"]

        else:  # manim_beat
            prompt = (
                "Write one Manim beat file showing a secant line smoothly turning into a tangent line (or a 2D vector rotating).\n"
                "Format (no markdown fences):\n"
                "# title: <short title>\n"
                "# narration: <plain spoken sentence, 12-32 words, zero math symbols>\n"
                "<valid Python Manim beat body using `self.play(...)` with motion/Transform/Rotate>"
            )
            fam = "film_code"
            hidden = {"require_play": True, "min_narration_words": 10, "max_narration_words": 40}
            fb = ["invalid_manim_code", "static_beat"]

        tasks.append({
            "area": "films",
            "family": fam,
            "job": job,
            "target_qualities": ["E1", "E5", "E10"],
            "subject": p.canonical_subject,
            "content_kind": p.content_kind,
            "has_formula": job in ("manim_beat", "M3_fix_render_error"),
            "learner": learner.to_dict(),
            "source": p.source.to_dict(),
            "prompt": prompt,
            "files": {},
            "tools": ["python"] if fam == "film_code" else [],
            "limits": {},
            "hidden": hidden,
            "known_bad": ["asks for slider in film", "static text slide", "invalid Python syntax"],
            "rubric": ["Genuine motion over time", "Zero viewer controls", "Valid beat structure"],
            "feedback_rules": fb,
        })

    return tasks


def generate_visual_film_tasks(
    passages: list[Passage],
    learners: list[LearnerProfile],
    rng: random.Random,
    *,
    limit: int = 160,
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper returning a balanced mix of widget & film tasks."""
    n_w = limit // 2
    n_f = limit - n_w
    return generate_widget_tasks(passages, learners, rng, limit=n_w) + generate_film_tasks(passages, learners, rng, limit=n_f)
