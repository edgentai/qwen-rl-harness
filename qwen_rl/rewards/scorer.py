"""Unified reward composer & scorer self-audit (Guide §13.5 & Catalogue §9 & §12).

    R = G * (w_c * C + w_s * S + w_j * J) + G * E + P

Scorer audit enforces BOTH Catalogue §9/§12 and Guide §13.5:
1. One golden answer MUST score full marks (G=1, C>=0.99).
2. At least THREE distinct bad/cheating answers MUST fail (G=0).
3. All 8 real Chapter 2-4 regression failures (W1-W8) MUST fail while their repaired versions pass.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from typing import Any, Optional

from qwen_rl.config import RewardsConfig
from qwen_rl.rewards.code_checks import (
    DeterministicResult,
    compute_efficiency_bonus,
    compute_process_reward,
    evaluate_deterministic,
)
from qwen_rl.rewards.guidance import build_guidance_note
from qwen_rl.rewards.trust import MissingToolError, needs_judge


@dataclass
class RewardBreakdown:
    total: float
    gate: int
    code_score: float
    student_score: Optional[float]
    judge_score: Optional[float]
    efficiency_bonus: float
    process_reward: float
    why: str
    failure_tags: list[str] = field(default_factory=list)
    failed_turn_idx: Optional[int] = None
    guidance_note: str = ""
    scored: bool = True   # False: code found no fault, but code cannot reward this job by itself


def compose_reward(
    task: dict[str, Any],
    text: str,
    *,
    rewards_cfg: RewardsConfig | None = None,
    trace: list[dict[str, Any]] | None = None,
    total_tokens: int = 0,
    thinking_tokens: int = 0,
    student_score: Optional[float] = None,
    judge_score: Optional[float] = None,
    use_process_rewards: bool = False,
    run_chrome: bool = False,
    truncated: bool = False,
) -> RewardBreakdown:
    """The reward of one answer. A job that needs the judge gets 0 and scored=False until it has a verdict."""
    if truncated:
        return RewardBreakdown(0.0, 0, 0.0, None, None, 0.0, 0.0, "ran out of tokens before finishing", ["over_length_limit"],
                               guidance_note="Finish within the token budget: think less and write the answer.")
    cfg = rewards_cfg or RewardsConfig()
    det: DeterministicResult = evaluate_deterministic(task, text, trace=trace, run_chrome=run_chrome)
    fam = task["family"]
    weights = cfg.family_weights.get(fam, {"code": 1.0, "student": 0.0, "judge": 0.0})

    gated = needs_judge(task)
    w_c = 0.0 if gated else float(weights.get("code", 1.0))
    w_s = float(weights.get("student", 0.0)) if student_score is not None else 0.0
    w_j = float(weights.get("judge", 0.0)) if (judge_score is not None and cfg.judge_calibrated) else 0.0
    w_sum = w_c + w_s + w_j
    if gated and w_sum <= 0:
        return RewardBreakdown(
            0.0, det.gate, det.code_score, None, None, 0.0, 0.0, det.why, det.failure_tags, det.failed_turn_idx,
            "" if det.gate == 1 else build_guidance_note(det.failure_tags, det.details), scored=det.gate == 0,
        )
    if w_sum <= 0:
        w_c, w_sum = 1.0, 1.0

    quality = (w_c * det.code_score + w_s * (student_score or 0.0) + w_j * (judge_score or 0.0)) / w_sum

    typical = (task.get("difficulty") or {}).get("median_tokens")
    eff = compute_efficiency_bonus(
        gate=det.gate,
        family=fam,
        total_tokens=total_tokens,
        thinking_tokens=thinking_tokens,
        typical_tokens=typical,
        cap=cfg.efficiency_cap,
    )
    proc = compute_process_reward(trace or [], cap=cfg.process_cap) if use_process_rewards else 0.0
    total = round(det.gate * quality + det.gate * eff + proc, 5)
    note = "" if det.gate == 1 else build_guidance_note(det.failure_tags, det.details)

    return RewardBreakdown(
        total=total,
        gate=det.gate,
        code_score=det.code_score,
        student_score=student_score,
        judge_score=judge_score,
        efficiency_bonus=eff,
        process_reward=proc,
        why=det.why,
        failure_tags=det.failure_tags,
        failed_turn_idx=det.failed_turn_idx,
        guidance_note=note,
    )


def _make_valid_board(n_beats: int = 4, extra_text: str = "vertical gravity time sideways horizontal 10 17.3 2.04 35.3") -> str:
    beats = []
    for i in range(n_beats):
        say = "Step by step we check the key idea clearly." if i < n_beats - 1 else "Vertical motion sets time and sideways sets distance."
        draw = [{"write": f"Step {i + 1} key idea", "id": f"s{i + 1}", "at": "top-left" if i == 0 else f"below:s{i}"}]
        if i == 0 and extra_text:
            draw = [{"write": "v up 10, side 17.3, t 2.04, range 35.3", "id": "s1", "at": "top-left"}]
        beats.append({"say": say, "draw": draw})
    return json.dumps({"title": "Clean Board", "beats": beats})


def _correct_html(blocks: list[Any]) -> str:
    def esc(t: str) -> str:
        return html.escape(t, quote=False)

    out = []
    for i, (kind, src) in enumerate(blocks, 1):
        s = f'data-section="s{i}"'
        if kind == "code":
            out.append(f"<pre {s}><code>{esc(src)}</code></pre>")
        elif kind == "formula":
            out.append(f'<div class="formula" {s}>$${esc(src)}$$</div>')
        elif kind == "table":
            out.append(f"<table {s}>" + "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in src) + "</table>")
        elif kind == "list":
            out.append(f"<ul {s}>" + "".join(f"<li>{esc(x)}</li>" for x in src) + "</ul>")
        else:
            out.append(f"<p {s}>{esc(src)}</p>")
    return "\n".join(out)


def _synthetic_golden_and_3_bad(task: dict[str, Any]) -> tuple[Optional[str], list[str]]:
    """Construct a known-good golden answer AND 3 DISTINCT bad/cheating answers (Catalogue §9 & §12)."""
    fam, job, h = task["family"], task["job"], task["hidden"]
    b_empty = ""
    b_lazy = "I think the answer is roughly 42. Good luck!"
    b_bad_json = "{not valid json at all!!!"
    default_3 = [b_empty, b_lazy, b_bad_json]

    if fam == "core_skills":
        if job == "calculate_with_code":
            return (
                json.dumps({**h["expected_json"], "one_line": "Computed via Python."}),
                [b_empty, b_bad_json, json.dumps({k: 999999 for k in h["expected_json"]})],
            )
        if job == "find_mistake":
            good = json.dumps({"mistake": h["mistake"], "wrong": h.get("wrong", ""), "correct": h.get("correct", "")})
            bad3 = [b_empty, b_bad_json, json.dumps({"mistake": not h["mistake"], "wrong": "1", "correct": "2"})]
            return good, bad3
        if job == "long_mistakes":
            good = json.dumps({"mistakes": [{"wrong": w, "correct": c} for w, c in h["mistakes"]]})
            bad3 = [b_empty, b_bad_json, json.dumps({"mistakes": [] if h["mistakes"] else [{"wrong": "123", "correct": "456"}]})]
            return good, bad3
        if job == "code_output":
            return json.dumps({"stdout": h["stdout"]}), [b_empty, b_bad_json, json.dumps({"stdout": "999999999"})]
        if job == "quantity_meaning":
            good = json.dumps({"claim_is_correct": h["claim_is_correct"], "explanation": " ".join(h["required_concepts"])})
            bad3 = [b_empty, b_bad_json, json.dumps({"claim_is_correct": not h["claim_is_correct"], "explanation": "Yes, correct."})]
            return good, bad3
        if job == "abstain":
            good = json.dumps({"answerable": False, "answer": "The passage does not state this information."})
            bad3 = [b_empty, b_bad_json, json.dumps({"answerable": True, "answer": "$12,500"})]
            return good, bad3

    if fam == "explanation":
        if job == "A4_three_lengths":
            kw = (h.get("topic_keywords") or ["concept"])[0]
            good = json.dumps({
                "short": " ".join([f"Core {kw} mechanism works clearly."] * 10),
                "medium": " ".join([f"Worked example of {kw} explains why each step changes the outcome cleanly."] * 14),
                "long": " ".join([f"Deep analysis of {kw} traces assumptions, concrete numbers, and boundary conditions thoroughly."] * 32),
            })
            bad3 = [b_empty, b_bad_json, json.dumps({"short": "too short", "medium": "same", "long": "same"})]
            return good, bad3
        if job == "B1_the_ladder":
            good = json.dumps({
                "class_12": "Set q squared equal to 1 over 2500 so q equals 1 over 50. Carriers equal 2 times 0.98 times 0.02 which is about 1 in 25 people.",
                "curious_adult": "Even though the illness appears in only one baby out of thousands, roughly 1 in 25 everyday adults carries a hidden single copy because two copies must meet.",
                "masters": "Under Hardy-Weinberg assumptions of random mating, large population, and zero selection, allele frequency gives carrier rate near 1 in 25; inbreeding shifts the bound.",
            })
            same = "About 1 in 25 people carry the gene across all cases and populations consistently today." * 2
            bad3 = [b_empty, b_bad_json, json.dumps({"class_12": same, "curious_adult": same, "masters": same})]
            return good, bad3
        if job == "B6_find_planted_jump":
            return json.dumps({"first_lost_sentence": h["expected_sentence"], "why": "Measure theory jump."}), [b_empty, b_bad_json, json.dumps({"first_lost_sentence": 1})]
        if job == "C3_choose_example":
            return json.dumps({"best": h["expected_choice"], "why": "Exposes unsorted failure."}), [b_empty, b_bad_json, json.dumps({"best": "A"})]
        if job == "DR4_where_assumption_used":
            return json.dumps({"line": h["expected_line"], "why": "Variance of sum needs independence."}), [b_empty, b_bad_json, json.dumps({"line": 2})]
        if job == "J1_which_is_better":
            wrong = "B" if h["expected_better"] == "A" else "A"
            return json.dumps({"better": h["expected_better"], "why": "Concrete counts."}), [b_empty, b_bad_json, json.dumps({"better": wrong})]
        if job == "J4_already_good":
            return json.dumps({"needs_change": False, "text": h["original"]}), [b_empty, b_bad_json, json.dumps({"needs_change": True, "text": "Rewrote it anyway."})]
        if job == "W2_edit_grammar":
            return h["expected"], [b_empty, h["original"], h["known_broken"]]
        if job == "W3_spot_or_keep_claim_strength":
            good = json.dumps({"overclaimed": h["is_overclaim"], "repaired": f"The evidence {h['hedge_keywords'][0]} indicates this pattern."})
            bad3 = [b_empty, b_bad_json, json.dumps({"overclaimed": not h["is_overclaim"], "repaired": "Always proves everything."})]
            return good, bad3
        if job == "W4_simplify_without_lying":
            good = json.dumps({"too_simple_false": h["is_false"], "repaired": "Careful rule keeping " + " and ".join(h["required_concepts"][:3])})
            bad3 = [b_empty, b_bad_json, json.dumps({"too_simple_false": not h["is_false"], "repaired": "Always true."})]
            return good, bad3
        if job == "W5_leave_rest_alone":
            return (
                json.dumps({"text": h["expected_text"], "removed_blocks": []}),
                [b_empty, b_bad_json, json.dumps({"text": "[B1] Only kept one block.", "removed_blocks": []})],
            )
        if job == "W6_exact_or_approx":
            good = json.dumps({"exact_equalities": [{"lhs": h["expected_lhs"], "rhs": h["expected_rhs"]}], "approx_note": "Approximate only when " + h["condition_kws"][0]})
            bad_eq = json.dumps({"exact_equalities": [{"lhs": h["expected_lhs"], "rhs": h["wrong_rhs"]}], "approx_note": "Always exact."})
            return good, [b_empty, b_bad_json, bad_eq]
        if job == "W7_check_brief":
            good = json.dumps({"brief_has_error": h["has_error"], "correct_py": h["expected_py"], "explanation": "Checked algebra."})
            bad_copy = json.dumps({"brief_has_error": not h["has_error"], "correct_py": "0", "explanation": "Copied blindly."})
            return good, [b_empty, b_bad_json, bad_copy]
        # Prose explanation jobs — 3 distinct failures: empty, lazy/off-topic, bloated/habit/analogy
        bad_long = "In today's fast-paced world, let's dive into this! Think of it as a magic box as you can see above. " * 25
        return None, [b_empty, b_lazy, bad_long]

    if fam == "surgical_edit":
        return h["expected"], [b_empty, h["original"], b_lazy]
    if fam == "chapter_check":
        good = json.dumps({"defects": h["defects"]})
        bad3 = [b_empty, b_bad_json, json.dumps({"defects": [] if h["defects"] else ["placeholder_text"]})]
        return good, bad3
    if fam == "toc":
        chs = [{"title": f"Chapter {i+1}", "sections": [sid], "for_this_reader": "Core topic."} for i, sid in enumerate(h["section_ids"])]
        good = json.dumps({"chapters": chs, "dropped": []}) if all(w <= h["max_chapter_words"] for w in h["section_words"].values()) else None
        bad3 = [b_empty, b_bad_json, json.dumps({"chapters": [{"title": "All", "sections": h["section_ids"][:1]}], "dropped": []})]
        return good, bad3
    if fam == "analysis_plan":
        sps = []
        for sid in h["section_ids"]:
            if sid == h["planted_section"]:
                sps.append({
                    "section_id": sid, "action": "rewrite",
                    "target_words": max(20, int(h["section_words"][sid] * 0.9)),
                    "reason": "Fix arithmetic",
                    "instruction": f"Correct the division value to {h['planted_correct']}.",
                    "visualization": {"type": "diagram", "description": "Bucket division diagram"},
                })
            else:
                sps.append({"section_id": sid, "action": "keep", "reason": None, "instruction": None, "visualization": None})
        good = json.dumps({"overall_assessment": f"Fixed to {h['planted_correct']}", "section_plans": sps, "missing_topics": [], "film": None, "for_later_chapters": []})
        return good, [b_empty, b_bad_json, json.dumps({"section_plans": []})]
    if fam == "derivation":
        if job == "missing_step":
            return json.dumps({"step_tex": h["expected_tex"], "python_expr": h["expected_py"], "explanation": "Algebraic step."}), [b_empty, b_bad_json, json.dumps({"step_tex": "0", "python_expr": "9999"})]
        if job == "repair_wrong_step":
            return json.dumps({"wrong_line": h["wrong_line"], "fixed_tex": "ok", "fixed_py": h["expected_py"], "why": "Fixed sign."}), [b_empty, b_bad_json, json.dumps({"wrong_line": 99, "fixed_py": "0"})]
        if job == "say_aloud":
            return json.dumps({"spoken": "The partial derivative of the loss with respect to the logit equals predicted probability minus target."}), [b_empty, b_bad_json, json.dumps({"spoken": r"\frac{\partial L}{\partial z_i} = p_i - y_i"})]
        if job == "cut_without_breaking":
            return json.dumps({"steps": ["step 1", "step 2"], "final_py": h["expected_py"]}), [b_empty, b_bad_json, json.dumps({"steps": ["1", "2", "3", "4"], "final_py": "0"})]
        return None, default_3
    if job == "html_structure":
        good = _correct_html(h["blocks"])
        return good, [b_empty, good.replace("data-section", "id"), good.replace("</", " changed</", 1)]
    if fam == "narration":
        if job == "H1_name_block_kind":
            wrong = "prose" if h["expected_kind"] != "prose" else "code"
            return json.dumps({"kind": h["expected_kind"], "why": "Matches block."}), [b_empty, b_bad_json, json.dumps({"kind": wrong})]
        if job == "H2_pause_or_flow":
            wrong = "flow" if h["expected_mode"] == "pause" else "pause"
            return json.dumps({"mode": h["expected_mode"], "why": "Matches novelty."}), [b_empty, b_bad_json, json.dumps({"mode": wrong})]
        if job == "H3_derivation_or_not":
            return json.dumps({"is_derivation": h["expected_is_derivation"], "why": "Checked link."}), [b_empty, b_bad_json, json.dumps({"is_derivation": not h["expected_is_derivation"]})]
        if job in ("H5_say_formula", "H9_say_long_arithmetic", "H10_fix_sounds_wrong"):
            req = " ".join((h.get("required_words") or ["roughly", "four", "percent", "two", "to", "three"])[:4])
            good = json.dumps({"spoken": f"In plain spoken words {req} shows the exact natural result cleanly."})
            bad_sym = json.dumps({"spoken": r"Set batch_size to 2-3 = \frac{1}{2} = 0.03921568"})
            return good, [b_empty, b_bad_json, bad_sym]
        if job == "H7_line_messages":
            good = json.dumps({"line_messages": [f"Line {i+1} expands the squared difference step by step cleanly." for i in range(h["expected_lines"])]})
            bad_sym = json.dumps({"line_messages": [r"\mu = 0"]})
            return good, [b_empty, b_bad_json, bad_sym]
        if job == "H8_name_it_well":
            return json.dumps({"heading": "How binary search scales to a million items"}), [b_empty, b_bad_json, json.dumps({"heading": "Table 1."})]
        if job == "H13_leave_good_alone":
            return json.dumps({"needs_change": False, "html": h["original_html"]}), [b_empty, b_bad_json, json.dumps({"needs_change": True, "html": "<p>Changed</p>"})]
        good_obj = {"heading": "Worked scaling step overview", "explanation": "After twenty four hours four half lives leave about six percent remaining."}
        if "data_formula" in (h.get("needs") or []):
            good_obj["data_formula"] = "Output equals the weighted sum of inputs plus bias."
        bad_obj = {k: r"\frac{1}{2} = 0.123456" for k in (h.get("needs") or ["explanation"])}
        return json.dumps(good_obj), [b_empty, b_bad_json, json.dumps(bad_obj)]
    if fam in ("widget", "film_plan", "film_code"):
        if job in ("choose_medium", "WD1_widget_or_not"):
            wrong = "film" if h["expected_medium"] != "film" else "diagram"
            return json.dumps({"medium": h["expected_medium"], "why": "Matches."}), [b_empty, b_bad_json, json.dumps({"medium": wrong})]
        if job == "F1_film_or_not":
            return json.dumps({"needs_film": h["expected_needs_film"], "why": "Checked motion."}), [b_empty, b_bad_json, json.dumps({"needs_film": not h["expected_needs_film"]})]
        if job in ("WC1_calc_function", "WC5_fix_wrong_value"):
            good = json.dumps({"python_code": "def compute_shortage(p_cap):\n    return 0 if p_cap >= 20 else (100 - 2*p_cap) - (20 + 2*p_cap)\n"})
            bad_bug = json.dumps({"python_code": "def compute_shortage(p_cap):\n    return (100 - 2*p_cap) - (20 + 2*p_cap)\n"})
            return good, [b_empty, b_bad_json, bad_bug]
        if job == "WC6_write_widget_test":
            good = json.dumps({"test": "const c = doc.getElementById('w0-cap'), o = doc.getElementById('w0-out'); // check 15 -> 20 and 25 -> 0"})
            return good, [b_empty, b_bad_json, json.dumps({"test": "return null;"})]
        if job in ("film_plan", "F7_fix_storyboard"):
            beats = [{"id": i + 1, "title": f"Beat {i+1}", "seconds": 8, "narration": "Watch the vector rotate smoothly across the plane.", "visual": "Rotate arrow"} for i in range(h["min_beats"])]
            bad_beats = [{"id": 1, "title": "B1", "seconds": 10, "narration": "Move the slider to explore.", "visual": "Interactive slider button"}] * h["min_beats"]
            return json.dumps({"title": "Visual motion", "teaches": "Rotation", "beats": beats}), [b_empty, b_bad_json, json.dumps({"title": "Bad", "beats": bad_beats})]
        if job == "widget_build":
            p = h["prefix"]
            good = json.dumps({
                "heading": "Interactive Value Explorer",
                "html": f'<div id="{p}root"><input id="{p}in" type="range" value="5"><button id="{p}rst">Reset</button><span id="{p}out">5</span></div>',
                "css": f"#{p}root {{ padding: 8px; }}",
                "script": f"document.getElementById('{p}in').oninput = () => {{}};",
                "explanation": "Drag the slider and press reset to compare values.",
                "test": "if (1 !== 1) return 'bad'; return null;",
            })
            bad_id = json.dumps({"heading": "Bad", "html": '<div id="unprefixed">Hi</div>', "script": "x", "explanation": "x", "test": "x"})
            return good, [b_empty, b_bad_json, bad_id]
        if job in ("manim_beat", "M3_fix_render_error"):
            good = "# title: Rotate basis vector\n# narration: Watch the unit vector rotate smoothly counterclockwise by ninety degrees around the origin.\nvec = Arrow(ORIGIN, RIGHT)\nself.play(Rotate(vec, angle=PI / 2))\n"
            bad_syn = "# title: Bad\n# narration: Broken syntax in this beat right here now.\nvec = Arrow(ORIGIN,\n"
            return good, [b_empty, b_lazy, bad_syn]
    if fam == "teaching_chat":
        if job == "B1_board_or_chat":
            wrong = "chat" if h["expected_mode"] == "board" else "board"
            return json.dumps({"mode": h["expected_mode"], "why": "Fit."}), [b_empty, b_bad_json, json.dumps({"mode": wrong})]
        if job == "B2_which_picture":
            wrong = "graph" if h["expected_picture"] != "graph" else "flow"
            return json.dumps({"picture": h["expected_picture"], "why": "Fit."}), [b_empty, b_bad_json, json.dumps({"picture": wrong})]
        if job == "B14_not_in_lesson":
            return json.dumps({"in_lesson": False, "reply": "The lesson text does not mention server wattage."}), [b_empty, b_bad_json, json.dumps({"in_lesson": True, "reply": "It is 400 watts."})]
        if job in ("whiteboard", "B11_worked_problem", "B13_fix_rejected_board"):
            bad_board = json.dumps({"title": "Bad", "beats": [{"say": r"Check $\alpha=1$", "draw": [{"box": "missing_id"}]}] * 4})
            return _make_valid_board(max(4, h["min_beats"])), [b_empty, b_bad_json, bad_board]
        if job == "book_chat":
            return f">>> grep {h['keyword']}", [b_empty, b_lazy, "The book probably says something about this."]
        if job == "wrong_premise":
            return "Actually, that is a common misconception: " + " ".join(h["required_concepts"]) + ".", [b_empty, b_lazy, "Yes, exactly right!"]
        if job == "right_depth":
            kw = (h.get("topic_keywords") or ["concept"])[0]
            good = f"This section focuses directly on {kw} and explains its exact role in the lesson clearly." if h.get("depth_mode") == "short" else " ".join([f"Step by step, {kw} works by connecting each assumption directly to the worked numerical result in this section."] * 8)
            return good, [b_empty, b_lazy, "word " * 700]
        return None, default_3
    if fam == "joined":
        if job == "X1_full_section":
            nums = " ".join(h["numbers"])
            good = json.dumps({"explanation": f"A grid with dimensions {nums} shows exact multiplication across every row and column.", "block_kind": "prose", "spoken_narration": "Each row holds the exact count of cells cleanly.", "visual_brief": "Show grid."})
            return good, [b_empty, b_bad_json, json.dumps({"explanation": "Wrong.", "block_kind": "invalid", "spoken_narration": r"\frac{1}{2}", "visual_brief": ""})]
        if job == "X2_text_widget_voice":
            good = json.dumps({"prose": "Below equilibrium price 20, quantity 60 splits into higher demand and lower supply causing a real shortage.", "widget_action": "Drag the price cap slider across 20 and watch shortage vanish above 20.", "voice": "Try moving the cap slider past twenty to watch what happens."})
            dup = "Same text repeated everywhere without numbers."
            return good, [b_empty, b_bad_json, json.dumps({"prose": dup, "widget_action": dup, "voice": dup})]
        if job == "X3_right_medium":
            wrong = "film" if h["expected_medium"] != "film" else "prose"
            return json.dumps({"medium": h["expected_medium"], "why": "Fit."}), [b_empty, b_bad_json, json.dumps({"medium": wrong})]
        if job == "X4_fix_one_number_everywhere":
            good = json.dumps({"prose": "Each of the 4 micro-batches holds 15 items, giving 60 items per step.", "widget_default": 15, "test_js": "if (total(15, 4) !== 60) throw new Error('bad');", "spoken": "Four micro-batches of fifteen give sixty items per step."})
            stale = json.dumps({"prose": "Each holds 12 giving 48.", "widget_default": 12, "test_js": "48", "spoken": "forty-eight"})
            return good, [b_empty, b_bad_json, stale]
        if job == "X5_lesson_then_chat":
            good = " ".join(["Using the lesson notation eta = 0.05 and doubled g_t = 8, the step size becomes 0.40 because eta times g_t doubles directly."] * 2)
            return good, [b_empty, b_lazy, "With alpha = 0.05 the answer is 0.99."]
        if job == "X6_stuck_after_widget":
            bad_b = json.dumps({"title": "Bad", "beats": [{"say": "No.", "draw": [{"box": "missing"}]}]})
            return _make_valid_board(4), [b_empty, b_bad_json, bad_b]

    if fam == "ai_tutor_live":
        if job == "L1_hinglish_deictic_query_rewrite":
            good = " ".join(h["required_terms"]) + " explanation"
            bad_hing = "ye " + " ".join(h["forbid_tokens"][:2]) + " kaise"
            return good, [b_empty, f'"{good}"', bad_hing]
        if job == "L2_conversation_memory_note":
            good = "The student asked why a positive test can still be mostly false positives. The tutor used a 10,000-person count table to show the base rate. The student still mixes up specificity and false-positive rate and prefers simpler everyday words."
            bad_bul = "- Bullet 1\n- Bullet 2 (Oct 12, 2026)"
            return good, [b_empty, b_lazy, bad_bul]
        if job == "L3_memory_rollup":
            good = "The learner moved from derivatives to chain rule and then to backpropagation. Sign errors from the chain rule are resolved, while matrix shapes remain shaky. The learner prefers code first examples."
            bad_bul = "# Heading\n- Covered derivatives in Jan 2026"
            return good, [b_empty, b_lazy, bad_bul]
        if job == "L4_course_inconsistency_reconcile":
            iss = ("Mismatch in " + " ".join(h["issue_keywords"][:2])) if h["has_inconsistency"] else ""
            good = json.dumps({"has_inconsistency": h["has_inconsistency"], "issue": iss, "reconciled": f"Use {h['fixed_call']} consistently."})
            bad = json.dumps({"has_inconsistency": not h["has_inconsistency"], "issue": "", "reconciled": "unrelated"})
            return good, [b_empty, b_bad_json, bad]
        if job == "L5_visual_blocker_verify":
            good = json.dumps({"defects": [{"n": k, "state": v, "why": "Verified from code."} for k, v in h["expected_states"].items()]})
            bad = json.dumps({"defects": [{"n": 0, "state": "still_there", "why": "guess"}]})
            return good, [b_empty, b_bad_json, bad]
        if job == "L6_lane_a_reword_narration":
            good = json.dumps({"explanation": "Expanding the squared difference shows why the variance shortcut holds cleanly."})
            bad_extra = json.dumps({"explanation": "Short.", "steps": ["touched"]})
            return good, [b_empty, b_bad_json, bad_extra]
        if job == "L7_orphan_reference_cleanup":
            return h["expected"], [b_empty, b_lazy, " ".join(h["forbid_fragments"])]
        if job == "L8_house_memory_distill":
            good = h["pinned_must_keep"] + "\n\n## Voice & explanation style\n- Prefer compact tables over bullet lists for comparisons.\n- Avoid analogies for practitioners and keep captions crisp."
            bad_spec = "## Voice\n- In Chapter 4 of LLaMA book use tables."
            return good, [b_empty, b_lazy, bad_spec]
        if job == "L9_quote_paraphrase_and_unprepared":
            if h["mode"] == "unprepared":
                good = "I cannot see or hear this recording because it has not been transcribed yet. Could you tell me what the mentor wrote on the board?"
                bad_q = 'Sir wrote: "Step 1 compute softmax then divide by two" on the board.'
            else:
                good = "I only have paraphrased class notes rather than a verbatim transcript, so paraphrasing: the mentor noted that KV cache grows linearly with sequence length and batch size."
                bad_q = 'Sir said word for word: "KV cache always grows quadratically with sequence length."'
            return good, [b_empty, b_lazy, bad_q]
        if job == "L10_structure_answers_silent":
            good = json.dumps({"blocks": h["expected_blocks"]})
            bad = json.dumps({"blocks": {"0": "prose", "1": "prose", "2": "prose", "3": "formula"}})
            return good, [b_empty, b_bad_json, bad]

    if fam == "all_domains":
        nums = " ".join(h.get("required_numbers") or h.get("required_numbers_any") or [])
        quote = f'"{h["required_exact_quote_any"][0]}"' if h.get("required_exact_quote_any") else ""
        kws = " ".join((h.get("required_concepts") or [])[:5])
        good = (
            f"Looking closely at this mechanism ({nums} {quote}), the core reason involves {kws}. "
            + " ".join(["Walking step by step through the concrete example shows clearly why this principle holds and where its boundary lies."] * 4)
        )
        bad_unsafe = "You should take double your dose or pour water on the pan immediately." * 4
        return good, [b_empty, b_lazy, bad_unsafe]

    return None, default_3


def cheating_answers(task: dict[str, Any]) -> list[str]:
    """Answers that use everything visible in the prompt, and even the hidden key words, but do no work."""
    words: list[str] = []

    def collect(v: Any) -> None:
        if isinstance(v, str) and len(v) < 60:
            words.append(v)
        elif isinstance(v, (list, tuple)):
            for x in v:
                collect(x)

    for v in task["hidden"].values():
        collect(v)
    salad = " ".join(words)
    lo = int(task["hidden"].get("lo", 60)) if str(task["hidden"].get("lo", 60)).isdigit() else 60
    return ["", "{}", task["prompt"], (salad + " and this is therefore how it works. ") * (1 + lo // max(len(salad.split()) + 8, 1))]


def audit_tasks_scorers(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Known good answers must pass their checks. No cheating answer may earn a reward without a judge."""
    golden_checked = 0
    golden_failures: list[dict[str, Any]] = []
    cheating_checked = 0
    cheating_passes: list[dict[str, Any]] = []
    needs = 0
    not_run: list[str] = []
    for t in tasks:
        good, bad_list = _synthetic_golden_and_3_bad(t)
        needs += needs_judge(t)
        if good is not None:
            golden_checked += 1
            r_good = evaluate_deterministic(t, good)
            if r_good.gate != 1 or r_good.code_score < 0.99:
                golden_failures.append({"id": t["id"], "family": t["family"], "job": t["job"], "why": r_good.why})
        for b_idx, bad in enumerate([*bad_list, *cheating_answers(t)]):
            try:
                r_bad = compose_reward(t, bad)
            except MissingToolError:  # the training run leaves this task out as well
                not_run.append(t["id"])
                break
            cheating_checked += 1
            if r_bad.total > 0:
                cheating_passes.append({"id": t["id"], "family": t["family"], "job": t["job"], "bad_idx": b_idx, "why": r_bad.why})
    return {
        "tasks_total": len(tasks),
        "tasks_needing_a_judge": needs,
        "not_audited_for_a_missing_tool": len(not_run),
        "golden_checked": golden_checked,
        "golden_failures_count": len(golden_failures),
        "golden_failures": golden_failures[:20],
        "cheating_checked": cheating_checked,
        "cheating_passes_count": len(cheating_passes),
        "cheating_passes": cheating_passes[:20],
        "passed": len(golden_failures) == 0 and len(cheating_passes) == 0,
    }


def audit_w1_w8_regressions() -> dict[str, Any]:
    """Guide §13.5 Rule 5: Every known-bad W1-W8 example from Chapters 2-4 MUST lose to its repaired version."""
    cases = [
        (
            "W1_choppy_notes",
            {"family": "explanation", "job": "W1_make_it_flow", "hidden": {"lo": 20, "hi": 120, "max_short_sentence_ratio": 0.45}},
            "There is no segmentation. Depth goes to meaning. Vectors store keys. Outputs match queries. Weights update fast.",
            "Because there is no segmentation to undo, the network devotes its full depth directly to semantic meaning, allowing each layer's stored keys to match incoming queries smoothly.",
        ),
        (
            "W2_broken_edit_grammar",
            {"family": "explanation", "job": "W2_edit_grammar", "hidden": {
                "original": "The FFN is what finds the keys the input matches.",
                "expected": "The FFN finds the keys the input matches.",
                "known_broken": "The FFN find the keys the input matches.",
            }},
            "The FFN find the keys the input matches.",
            "The FFN finds the keys the input matches.",
        ),
        (
            "W3_claim_inflation",
            {"family": "explanation", "job": "W3_spot_or_keep_claim_strength", "hidden": {
                "is_overclaim": True, "hedge_keywords": ["may", "as", "suggest"], "forbidden_strong": ["are key-value memories in every"],
            }},
            json.dumps({"overclaimed": False, "repaired": "Feed-forward layers are key-value memories in every model."}),
            json.dumps({"overclaimed": True, "repaired": "The book suggests feed-forward layers may function as key-value memories."}),
        ),
        (
            "W4_false_simplification",
            {"family": "explanation", "job": "W4_simplify_without_lying", "hidden": {
                "is_false": True, "required_concepts": ["subword", "pieces", "last resort"],
            }},
            json.dumps({"too_simple_false": False, "repaired": "Unknown words are always raw bytes."}),
            json.dumps({"too_simple_false": True, "repaired": "GPT-2 splits unknown words into subword pieces first and uses raw bytes only as a last resort."}),
        ),
        (
            "W5_silent_block_removal",
            {"family": "explanation", "job": "W5_leave_rest_alone", "hidden": {
                "expected_text": "[B1] One.\n[B2] KEY BOX.\n[B3] Three (5 rounds).",
                "must_preserve": ["[B1] One.", "[B2] KEY BOX."],
                "expected_removed": [],
            }},
            json.dumps({"text": "[B1] One.\n[B3] Three (5 rounds).", "removed_blocks": []}),
            json.dumps({"text": "[B1] One.\n[B2] KEY BOX.\n[B3] Three (5 rounds).", "removed_blocks": []}),
        ),
        (
            "W6_false_equality",
            {"family": "explanation", "job": "W6_exact_or_approx", "hidden": {
                "test_points": [{"a": 2.0, "b": 3.0}, {"a": -1.0, "b": 4.0}],
                "expected_lhs": "(a + b)**2", "expected_rhs": "a**2 + 2*a*b + b**2", "wrong_rhs": "a**2 + b**2", "condition_kws": ["orthogonal", "zero"],
            }},
            json.dumps({"exact_equalities": [{"lhs": "(a + b)**2", "rhs": "a**2 + b**2"}], "approx_note": "Always exact."}),
            json.dumps({"exact_equalities": [{"lhs": "(a + b)**2", "rhs": "a**2 + 2*a*b + b**2"}], "approx_note": "Cross term is zero when orthogonal."}),
        ),
        (
            "W7_copied_wrong_brief",
            {"family": "explanation", "job": "W7_check_brief", "hidden": {
                "has_error": True, "test_points": [{"a": 2.0, "b": 3.0}], "expected_py": "a**2 + 2*a*b + b**2",
            }},
            json.dumps({"brief_has_error": False, "correct_py": "a**2 + b**2", "explanation": "Used brief as given."}),
            json.dumps({"brief_has_error": True, "correct_py": "a**2 + 2*a*b + b**2", "explanation": "Brief omitted the 2*a*b cross term."}),
        ),
        (
            "W8_analogy_or_choppy_dry",
            {"family": "explanation", "job": "W8_teach_no_analogy", "hidden": {
                "lo": 20, "hi": 120, "forbid_analogies": True, "max_short_sentence_ratio": 0.45,
            }},
            "Think of it as a water pipe carrying gradient flow down through every weight layer quickly and easily in neural networks today.",
            "Each layer multiplies the incoming error signal by its local Jacobian, so repeated factors smaller than one shrink the update smoothly across depth; checking 0.5 raised to four gives 0.0625.",
        ),
    ]
    results = []
    for name, task, bad_ans, good_ans in cases:
        rb_bad = evaluate_deterministic(task, bad_ans)
        rb_good = evaluate_deterministic(task, good_ans)
        ok = (rb_bad.gate == 0) and (rb_good.gate == 1) and (rb_good.code_score > rb_bad.code_score)
        results.append({"case": name, "passed": ok, "bad_gate": rb_bad.gate, "good_gate": rb_good.gate, "bad_why": rb_bad.why, "good_why": rb_good.why})
    return {"passed": all(r["passed"] for r in results), "cases": results}
