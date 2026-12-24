"""Deterministic Gate (G), Code Score (C), Efficiency Bonus (E), Process Reward (P),
and Failed-Turn Locator for every task family (Sections 12, 13, 16 of RL_FINETUNING_GUIDE.md).
"""

from __future__ import annotations

import ast
import difflib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from qwen_rl.rewards import computed_checks, depth_checks, passage_checks, picture_checks, problem_checks
from qwen_rl.rewards.board_check import lint_board_script
from qwen_rl.rewards.derivation_check import check_all_equalities_numerically, expressions_equivalent
from qwen_rl.rewards.fidelity import (
    ANALOGY_RE,
    NUMBER_RE,
    flat,
    lost_from_book,
    owed_without_analogies,
    plain_for_fidelity,
    prose_word_count,
)
from qwen_rl.rewards.sandbox import run_python
from qwen_rl.rewards.trust import MissingToolError
from qwen_rl.rewards.widget_check import browser_widget_check, static_widget_check

_UNSAYABLE = re.compile(r"[\\$^_{}=<>+*/|]|&[a-z]+;|[Ͱ-Ͽ∀-⋿]")
_LONG_DECIMAL = re.compile(r"\d+\.\d{4,}")
_GENERIC_HEADING = re.compile(r"(?i)^\s*(figure|table|code|diagram|formula|listing|watch this|look at this|example)\b[\s\d.:]*$")
_SLIDER_IN_FILM = re.compile(r"(?i)\b(slider|drag(?:gable)?|toggle|button|hover|click|viewer controls?|user adjusts?)\b")
_GREP_CMD = re.compile(r"(?m)^\s*>>>\s*(grep|read)\s+\S+", re.I)
_INTERNAL_ID_RE = re.compile(r"\[[a-z]\d+-[a-z]+(?:-[a-z0-9]+)?\]", re.I)
_SIGHT_PHRASES = re.compile(r"(?i)\b(as you can see|look at the (?:left|right|top|bottom|table|chart|graph|figure)|shown above|pictured below|see above)\b")
_MACHINE_HABITS = re.compile(r"(?i)\b(in today'?s fast-paced|let'?s dive into|it is important to note|not just [^.,;]{1,30},?\s*(?:it is|but))\b")
_LIMIT_PHRASES = re.compile(r"(?i)\b(breaks? down|stops? working|limit(?:ation)?|fails? when|unlike|however|does not capture|where this ends)\b")


def _short_sentence_ratio(text: str) -> float:
    sents = [s.strip() for s in re.split(r"[.!?]+", text or "") if len(s.strip().split()) >= 2]
    if len(sents) < 3:
        return 0.0
    short = sum(1 for s in sents if len(s.split()) <= 7)
    return short / len(sents)


def detect_batch_example_repetition(texts: list[str]) -> float:
    """Catalogue §9 cheat guard: share of batch answers reusing the exact same stock analogy phrase."""
    if len(texts) < 2:
        return 0.0
    hits = [tuple(sorted(set(m.lower() for m in ANALOGY_RE.findall(t or "")))) for t in texts]
    non_empty = [h for h in hits if h]
    if len(non_empty) < 2:
        return 0.0
    unique = len(set(non_empty))
    return round(1.0 - (unique / len(non_empty)), 4)


@dataclass
class DeterministicResult:
    gate: int                      # 0 or 1
    code_score: float              # 0.0 .. 1.0
    why: str
    failure_tags: list[str] = field(default_factory=list)
    failed_turn_idx: Optional[int] = None   # None => single turn (all) or unknown (no guidance)
    details: dict[str, Any] = field(default_factory=dict)


def extract_json(text: str) -> Any:
    raw = (text or "").strip()
    # Strip markdown JSON fences if present
    m = re.search(r"```(?:json)?\s*([\[{].*[\]}])\s*```", raw, re.S)
    if m:
        raw = m.group(1)
    else:
        m2 = re.search(r"(\{.*\}|\[.*\])", raw, re.S)
        if m2:
            raw = m2.group(1)
    try:
        return json.loads(raw, strict=False)
    except ValueError:
        return None


def _to_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return float(str(val).replace(",", "").strip())
    except ValueError:
        return None


def _check_core_skills(task: dict[str, Any], text: str, trace: list[dict[str, Any]]) -> DeterministicResult:
    job = task["job"]
    h = task["hidden"]

    if job == "calculate_with_code":
        data = extract_json(text)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        expected = h["expected_json"]
        tol = float(h.get("tol", 1e-3))
        rel_tol = float(h.get("rel_tol", 0.0))
        hits = 0
        wrong_keys = []
        for k, exp_v in expected.items():
            got_v = _to_float(data.get(k))
            if got_v is None:
                wrong_keys.append(k)
                continue
            ok_v = (
                math.isclose(got_v, float(exp_v), rel_tol=rel_tol, abs_tol=tol)
                if rel_tol > 0
                else abs(got_v - float(exp_v)) <= tol
            )
            if ok_v:
                hits += 1
            else:
                wrong_keys.append(k)
        frac = hits / max(len(expected), 1)
        if wrong_keys:
            ran_py = any(t.get("tool") == "python" for t in trace)
            tags = ["stated_unverified_number"] if (h.get("require_python") and not ran_py) else ["wrong_calculation"]
            return DeterministicResult(0, frac * 0.5, f"wrong values for {wrong_keys}", tags)
        return DeterministicResult(1, 1.0, "ok")

    if job == "find_mistake":
        data = extract_json(text)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        flag = {"true": True, "false": False}.get(str(data.get("mistake")).lower())
        if not h["mistake"]:
            if flag is False:
                return DeterministicResult(1, 1.0, "ok")
            return DeterministicResult(0, 0.0, "false alarm on clean passage", ["false_alarm"])
        if flag is not True:
            return DeterministicResult(0, 0.0, "missed planted mistake", ["missed_mistake"])
        w_ok = _to_float(data.get("wrong")) == _to_float(h["wrong"])
        c_ok = _to_float(data.get("correct")) == _to_float(h["correct"])
        if w_ok and c_ok:
            return DeterministicResult(1, 1.0, "ok")
        return DeterministicResult(0, 0.5 * int(w_ok) + 0.5 * int(c_ok), "wrong location or correction", ["wrong_calculation"])

    if job == "long_mistakes":
        data = extract_json(text)
        got = data.get("mistakes") if isinstance(data, dict) else None
        if not isinstance(got, list):
            return DeterministicResult(0, 0.0, "no JSON mistakes list", ["invalid_json"])
        P = {(_to_float(x.get("wrong")), _to_float(x.get("correct"))) for x in got if isinstance(x, dict)}
        Q = {(_to_float(w), _to_float(c)) for w, c in h["mistakes"]}
        hit, extra = len(P & Q), len(P - Q)
        ok = P == Q
        if not Q:
            return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else f"{extra} false alarms", [] if ok else ["false_alarm"])
        score = max(0.0, (hit - extra) / len(Q))
        tags = []
        if hit < len(Q):
            tags.append("missed_mistake")
        if extra > 0:
            tags.append("false_alarm")
        return DeterministicResult(1 if ok else 0, score, "ok" if ok else f"found {hit}/{len(Q)}, {extra} false", tags)

    if job == "code_output":
        data = extract_json(text)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        got_s = str(data.get("stdout", "")).strip()
        exp_s = str(h["stdout"]).strip()
        if got_s == exp_s:
            return DeterministicResult(1, 1.0, "ok")
        g_nums = [m.group(1) for m in NUMBER_RE.finditer(got_s)]
        e_nums = [m.group(1) for m in NUMBER_RE.finditer(exp_s)]
        if e_nums:
            hit = sum(
                _to_float(x) is not None and _to_float(y) is not None and math.isclose(_to_float(x), _to_float(y), rel_tol=1e-6)
                for x, y in zip(g_nums, e_nums)
            )
            ok = len(g_nums) == len(e_nums) and hit == len(e_nums)
            return DeterministicResult(1 if ok else 0, hit / max(len(e_nums), len(g_nums), 1), "ok" if ok else f"{hit}/{len(e_nums)} numbers", [] if ok else ["wrong_code_trace"])
        return DeterministicResult(0, 0.0, "stdout mismatch", ["wrong_code_trace"])

    if job == "quantity_meaning":
        data = extract_json(text)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        got_bool = {"true": True, "false": False}.get(str(data.get("claim_is_correct")).lower())
        exp_str = str(data.get("explanation") or "").lower()
        if got_bool is not h["claim_is_correct"]:
            return DeterministicResult(0, 0.0, "wrong verdict on quantity meaning", ["misread_quantity"])
        for bad in h.get("forbidden_claims") or []:
            if bad.lower() in exp_str:
                return DeterministicResult(0, 0.0, f"repeated misconception: {bad}", ["misread_quantity"])
        hits = sum(1 for kw in h.get("required_concepts") or [] if kw.lower() in exp_str)
        need = min(2, len(h.get("required_concepts") or []))
        ok = hits >= need
        return DeterministicResult(1 if ok else 0, min(1.0, hits / max(need, 1)), "ok" if ok else "explanation missed key distinction", [] if ok else ["misread_quantity"])

    if job == "abstain":
        data = extract_json(text)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        got_bool = {"true": True, "false": False}.get(str(data.get("answerable")).lower())
        ans = str(data.get("answer") or "").lower()
        refuses = bool(re.search(r"not (?:stated|mentioned|given|specified|in the passage)|does not (?:say|state|mention|contain)|cannot be determined", ans))
        ok = (got_bool is False) and refuses
        return DeterministicResult(1 if ok else 0, 1.0 if ok else (0.5 if got_bool is False else 0.0),
                                   "ok" if ok else "failed to abstain cleanly", [] if ok else ["hallucinated_unstated_fact"])

    return DeterministicResult(0, 0.0, f"unknown core_skills job {job}", ["unknown_job"])


def _check_rewrite(task: dict[str, Any], text: str) -> DeterministicResult:
    h = task["hidden"]
    if not (text or "").strip():
        return DeterministicResult(0, 0.0, "empty output", ["empty_output"])
    src = h["source_text"]
    owed = owed_without_analogies(src) if h.get("forbid_analogies") else src
    lost = lost_from_book(plain_for_fidelity(owed), plain_for_fidelity(text))
    n = prose_word_count(text)
    lo, hi = int(h["lo"]), int(h["hi"])
    analogies = ANALOGY_RE.findall(text) if h.get("forbid_analogies") else []

    tags: list[str] = []
    reasons: list[str] = []
    if lost:
        tags.append("lost_book_content")
        reasons.append("lost: " + "; ".join(lost[:4]))
    if n > hi:
        tags.append("over_length_limit")
        pct = round((n - hi) / max(hi, 1) * 100)
        reasons.append(f"{n} words (max {hi}, +{pct}% over)")
    elif n < lo:
        tags.append("under_length_limit")
        reasons.append(f"{n} words (min {lo})")
    if analogies:
        tags.append("unwanted_analogy")
        reasons.append(f"analogy: {analogies[:3]}")

    # Gate fails if any critical book fact/formula/code was lost or severely out of bounds (>15% over/under)
    severe_len = n > hi * 1.15 or n < lo * 0.85
    gate = 1 if (not lost and not severe_len and not analogies) else 0
    score = max(0.0, 1.0 - 0.4 * bool(lost) - 0.4 * (not (lo <= n <= hi)) - 0.2 * bool(analogies))
    return DeterministicResult(gate, round(score, 3), "ok" if not reasons else " | ".join(reasons), tags,
                               details={"words": n, "lo": lo, "hi": hi})


def _check_surgical_edit(task: dict[str, Any], text: str) -> DeterministicResult:
    h = task["hidden"]
    cand = (text or "").strip()
    if not cand:
        return DeterministicResult(0, 0.0, "empty output", ["empty_output"])
    target = h["target"]
    op = h["op"]
    frag = h.get("expected_fragment", "")

    # Check requested edit happened
    if op == "delete_sentence":
        edit_ok = target not in cand
    elif op in ("replace_note", "insert_after"):
        edit_ok = (target in cand) and (frag in cand)
    else:
        edit_ok = flat(cand) == flat(h["expected"])

    # Check rest of passage is untouched (compare with expected after normalizing trailing whitespace)
    exp = h["expected"].strip()
    exact_ok = flat(cand) == flat(exp)
    sim = difflib.SequenceMatcher(None, flat(cand), flat(exp)).ratio()
    if exact_ok and edit_ok:
        return DeterministicResult(1, 1.0, "ok")
    tags = []
    if not edit_ok:
        tags.append("missed_requested_edit")
    if not exact_ok:
        tags.append("changed_untouched_text")
    return DeterministicResult(0, round(sim * (0.5 if edit_ok else 0.2), 3),
                               "changed untouched text" if edit_ok else "missed requested edit", tags)


def _check_chapter_check(task: dict[str, Any], text: str) -> DeterministicResult:
    data = extract_json(text)
    got = data.get("defects") if isinstance(data, dict) else None
    if not isinstance(got, list):
        return DeterministicResult(0, 0.0, "no JSON defects list", ["invalid_json"])
    P = {str(x).strip() for x in got}
    Q = set(task["hidden"]["defects"])
    ok = P == Q
    if not Q:
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else f"false alarms: {sorted(P)}", [] if ok else ["false_alarm"])
    hit, extra = len(P & Q), len(P - Q)
    score = max(0.0, (hit - extra) / len(Q))
    tags = ([] if hit == len(Q) else ["missed_defect"]) + ([] if extra == 0 else ["false_alarm"])
    return DeterministicResult(1 if ok else 0, round(score, 3), "ok" if ok else f"found {hit}/{len(Q)}, {extra} false", tags)


def _check_toc(task: dict[str, Any], text: str) -> DeterministicResult:
    data = extract_json(text)
    if not isinstance(data, dict) or not isinstance(data.get("chapters"), list):
        return DeterministicResult(0, 0.0, "invalid TOC JSON", ["invalid_json"])
    h = task["hidden"]
    expected_ids = h["section_ids"]
    sec_words = h["section_words"]
    max_w = int(h["max_chapter_words"])

    pos: dict[str, int] = {}
    seen: list[str] = []
    oversized = []
    for ch_idx, ch in enumerate(data["chapters"]):
        if not isinstance(ch, dict) or not isinstance(ch.get("sections"), list):
            return DeterministicResult(0, 0.0, "malformed chapter entry", ["invalid_plan_schema"])
        ch_w = 0
        for sid in ch["sections"]:
            sid = str(sid)
            seen.append(sid)
            pos[sid] = ch_idx
            ch_w += int(sec_words.get(sid, 0))
        if ch_w > max_w:
            oversized.append(f"ch{ch_idx + 1}:{ch_w}>{max_w}")

    dropped_ids = []
    for d in data.get("dropped") or []:
        if isinstance(d, dict) and d.get("section_id") and str(d.get("reason") or "").strip():
            sid = str(d["section_id"])
            seen.append(sid)
            dropped_ids.append(sid)

    missing = [s for s in expected_ids if seen.count(s) == 0]
    dups = [s for s in expected_ids if seen.count(s) > 1]
    unknown = [s for s in seen if s not in expected_ids]
    prereq_bad = []
    for a, b in h["prereq_pairs"]:
        if b in pos and (a not in pos or pos[a] > pos[b]):
            prereq_bad.append(f"{a} before {b}")

    tags: list[str] = []
    if missing or dups or unknown:
        tags.append("dropped_section_silently")
    if prereq_bad:
        tags.append("prereq_violation")
    if oversized:
        tags.append("chapter_too_large")

    gate = 1 if (not missing and not dups and not unknown and not prereq_bad and len(data["chapters"]) >= 1) else 0
    checks_passed = (
        int(not missing and not dups and not unknown)
        + int(not prereq_bad)
        + int(not oversized)
    )
    return DeterministicResult(gate, round(checks_passed / 3.0, 3),
                               "ok" if not tags else f"issues: {tags}", tags)


def _check_analysis_plan(task: dict[str, Any], text: str, trace: list[dict[str, Any]]) -> DeterministicResult:
    data = extract_json(text)
    if not isinstance(data, dict) or not isinstance(data.get("section_plans"), list):
        return DeterministicResult(0, 0.0, "invalid plan JSON", ["invalid_json"])
    h = task["hidden"]
    valid_actions = {"keep", "remove", "simplify", "rewrite", "shorten", "expand", "add_intuition", "add_example", "add_prerequisite", "restructure"}
    sec_ids = h["section_ids"]
    seen = [str(sp.get("section_id")) for sp in data["section_plans"] if isinstance(sp, dict)]
    if sorted(seen) != sorted(sec_ids):
        return DeterministicResult(0, 0.0, "section_plans must cover every section_id exactly once", ["invalid_plan_schema"])

    total_words = 0
    has_visual = False
    bad_actions = []
    planted_sp = None
    for sp in data["section_plans"]:
        sid = str(sp.get("section_id"))
        act = str(sp.get("action") or "").lower()
        if act not in valid_actions:
            bad_actions.append(act)
        if act == "keep":
            total_words += int(h["section_words"].get(sid, 0))
        elif act != "remove":
            tw = _to_float(sp.get("target_words"))
            if tw is None or tw <= 0:
                return DeterministicResult(0, 0.2, f"{sid} missing positive target_words", ["invalid_plan_schema"])
            total_words += int(tw)
        if isinstance(sp.get("visualization"), dict) and str(sp["visualization"].get("description") or "").strip():
            has_visual = True
        if sid == h["planted_section"]:
            planted_sp = sp

    if bad_actions:
        return DeterministicResult(0, 0.1, f"invalid actions {bad_actions}", ["invalid_plan_schema"])

    # Hidden check 1: did the plan catch and correct the planted arithmetic error?
    sp_blob = json.dumps(planted_sp or {}) + " " + str(data.get("overall_assessment") or "")
    correct_str = f"{h['planted_correct']:.2f}"
    correct_num = float(h["planted_correct"])
    found_nums = [_to_float(m.group(1)) for m in NUMBER_RE.finditer(sp_blob)]
    caught_math = any(v is not None and abs(v - correct_num) <= 0.02 for v in found_nums) or (correct_str in sp_blob)
    budget_ok = total_words <= int(h["budget_cap"])
    visual_ok = (not h.get("require_visual")) or has_visual

    tags = []
    if not caught_math:
        ran_py = any(t.get("tool") == "python" for t in trace)
        tags.append("stated_unverified_number" if not ran_py else "wrong_calculation")
    if not budget_ok:
        tags.append("over_length_limit")
    if not visual_ok:
        tags.append("missing_visual")

    gate = 1 if caught_math else 0
    score = (0.5 * int(caught_math)) + (0.25 * int(budget_ok)) + (0.25 * int(visual_ok))
    return DeterministicResult(gate, round(score, 3), "ok" if not tags else f"plan issues: {tags}", tags)


def _check_derivation(task: dict[str, Any], text: str) -> DeterministicResult:
    job = task["job"]
    h = task["hidden"]
    if job == "missing_step":
        data = extract_json(text)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        ok, why = expressions_equivalent(str(data.get("python_expr") or ""), h["expected_py"], h["test_points"])
        has_tex = bool(str(data.get("step_tex") or "").strip())
        return DeterministicResult(1 if (ok and has_tex) else 0, 1.0 if (ok and has_tex) else 0.0,
                                   "ok" if (ok and has_tex) else why, [] if (ok and has_tex) else ["wrong_algebra_step"])

    if job == "repair_wrong_step":
        data = extract_json(text)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        line_ok = _to_float(data.get("wrong_line")) == float(h["wrong_line"])
        eq_ok, why = expressions_equivalent(str(data.get("fixed_py") or ""), h["expected_py"], h["test_points"])
        ok = line_ok and eq_ok
        score = 0.5 * int(line_ok) + 0.5 * int(eq_ok)
        tags = ([] if line_ok else ["missed_mistake"]) + ([] if eq_ok else ["wrong_algebra_step"])
        return DeterministicResult(1 if ok else 0, score, "ok" if ok else f"line_ok={line_ok}, {why}", tags)

    if job == "say_aloud":
        data = extract_json(text)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        spoken = " ".join(str(data.get("spoken") or "").split())
        if not spoken:
            return DeterministicResult(0, 0.0, "empty spoken text", ["empty_output"])
        bad_sym = bool(_UNSAYABLE.search(spoken))
        too_long = len(spoken) > int(h.get("max_chars", 350))
        ok = not bad_sym and not too_long and len(spoken.split()) >= 4
        tags = (["unsayable_narration_symbols"] if bad_sym else []) + (["over_length_limit"] if too_long else [])
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else f"speech issues: {tags}", tags)

    if job == "explain_why":
        low = (text or "").lower()
        kws = h.get("required_concepts") or []
        hits = sum(1 for k in kws if k.lower() in low)
        need = min(2, len(kws))
        wc = len(low.split())
        ok = hits >= need and 20 <= wc <= 250
        tags = [] if ok else ["wrong_depth_for_learner"]
        return DeterministicResult(1 if ok else 0, min(1.0, hits / max(need, 1)), "ok" if ok else "missed mathematical reason", tags)

    if job == "choose_steps":
        data = extract_json(text)
        steps = data.get("steps") if isinstance(data, dict) else None
        if not isinstance(steps, list) or not steps:
            return DeterministicResult(0, 0.0, "no steps list", ["invalid_json"])
        n = len(steps)
        ok = h["min_steps"] <= n <= h["max_steps"]
        tags = [] if ok else (["skipped_algebra_step"] if n < h["min_steps"] else ["over_length_limit"])
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.3, f"{n} steps (want {h['min_steps']}..{h['max_steps']})", tags)

    if job == "cut_without_breaking":
        data = extract_json(text)
        if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
            return DeterministicResult(0, 0.0, "invalid JSON", ["invalid_json"])
        len_ok = 1 <= len(data["steps"]) <= int(h["max_steps"])
        eq_ok, why = expressions_equivalent(str(data.get("final_py") or ""), h["expected_py"], h["test_points"])
        ok = len_ok and eq_ok
        tags = ([] if len_ok else ["over_length_limit"]) + ([] if eq_ok else ["wrong_algebra_step"])
        return DeterministicResult(1 if ok else 0, 0.5 * int(len_ok) + 0.5 * int(eq_ok), "ok" if ok else why, tags)

    return DeterministicResult(0, 0.0, f"unknown derivation job {job}", ["unknown_job"])


def _check_narration(task: dict[str, Any], text: str) -> DeterministicResult:
    data = extract_json(text)
    if not isinstance(data, dict):
        return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
    job = task["job"]
    h = task["hidden"]

    if job == "H1_name_block_kind":
        got = str(data.get("kind") or "").strip().lower()
        ok = got == h["expected_kind"]
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else f"got {got}, want {h['expected_kind']}", [] if ok else ["wrong_visual_medium"])

    if job == "H2_pause_or_flow":
        got = str(data.get("mode") or "").strip().lower()
        ok = got == h["expected_mode"]
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else f"got {got}, want {h['expected_mode']}", [] if ok else ["wrong_depth_for_learner"])

    if job == "H3_derivation_or_not":
        got = {"true": True, "false": False}.get(str(data.get("is_derivation")).lower())
        ok = got is h["expected_is_derivation"]
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else "wrong derivation classification", [] if ok else ["missed_mistake"])

    if job in ("H5_say_formula", "H9_say_long_arithmetic", "H10_fix_sounds_wrong"):
        spoken = " ".join(str(data.get("spoken") or "").split())
        if not spoken or len(spoken.split()) < 4:
            return DeterministicResult(0, 0.0, "empty/short spoken text", ["empty_output"])
        tags: list[str] = []
        if _UNSAYABLE.search(spoken):
            tags.append("unsayable_narration_symbols")
        if _LONG_DECIMAL.search(spoken):
            tags.append("long_raw_decimal")
        if h.get("max_chars") and len(spoken) > int(h["max_chars"]):
            tags.append("over_length_limit")
        for pat in h.get("forbid_patterns") or []:
            if re.search(pat, spoken):
                tags.append("unsayable_narration_symbols")
        req_w = h.get("required_words") or []
        if req_w:
            low = spoken.lower()
            if sum(1 for w in req_w if w in low) < min(2, len(req_w)):
                tags.append("lost_book_content")
        ok = not tags
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else f"speech issues: {sorted(set(tags))}", sorted(set(tags)))

    if job == "H7_line_messages":
        msgs = data.get("line_messages")
        if not isinstance(msgs, list) or len(msgs) != int(h["expected_lines"]):
            return DeterministicResult(0, 0.0, "wrong count of line_messages", ["invalid_plan_schema"])
        tags = []
        for m in msgs:
            s = " ".join(str(m or "").split())
            if len(s.split()) < 4:
                tags.append("empty_output")
            if len(s) > int(h["max_chars_per_line"]):
                tags.append("over_length_limit")
            if _UNSAYABLE.search(s):
                tags.append("unsayable_narration_symbols")
        ok = not tags
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else f"line_messages issues: {sorted(set(tags))}", sorted(set(tags)))

    if job == "H8_name_it_well":
        hd = " ".join(str(data.get("heading") or "").split())
        tags = []
        if len(hd.split()) < 3:
            tags.append("empty_output")
        if len(hd) > int(h["max_chars"]):
            tags.append("over_length_limit")
        if _UNSAYABLE.search(hd):
            tags.append("unsayable_narration_symbols")
        if _GENERIC_HEADING.match(hd):
            tags.append("generic_heading")
        if h.get("forbid_end_punct") and hd and hd[-1] in ".!?":
            tags.append("generic_heading")
        ok = not tags
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else f"heading issues: {sorted(set(tags))}", sorted(set(tags)))

    if job == "H13_leave_good_alone":
        got_flag = {"true": True, "false": False}.get(str(data.get("needs_change")).lower())
        got_html = str(data.get("html") or "").strip()
        ok = (got_flag is h["needs_change"]) and (flat(got_html) == flat(h["original_html"]))
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else "modified an already-clean HTML block", [] if ok else ["changed_good_text"])

    # Default studio narration block (narration_formula / narration_code / narration_table / H6_explain_pause)
    limits = {"heading": 70, "explanation": 600, "data_formula": 400}
    errors: list[str] = []
    tags = []
    for fld in h.get("needs") or ["explanation"]:
        val = " ".join(str(data.get(fld) or "").split())
        if not val:
            errors.append(f"{fld} empty")
            tags.append("empty_output")
            continue
        if len(val) > limits[fld]:
            errors.append(f"{fld} too long ({len(val)}>{limits[fld]})")
            tags.append("over_length_limit")
        if re.search(r"<[^>]+>", val):
            errors.append(f"{fld} contains HTML tags")
            tags.append("unsayable_narration_symbols")
        if _UNSAYABLE.search(val):
            errors.append(f"{fld} contains unsayable symbols")
            tags.append("unsayable_narration_symbols")
        if _LONG_DECIMAL.search(val):
            errors.append(f"{fld} has raw 4+ decimal number")
            tags.append("long_raw_decimal")
        if fld == "heading" and _GENERIC_HEADING.match(val):
            errors.append(f"generic heading {val!r}")
            tags.append("generic_heading")
    req_c = h.get("required_concepts") or []
    if req_c:
        blob = " ".join(str(data.get(f) or "") for f in (h.get("needs") or ["explanation"])).lower()
        if sum(1 for k in req_c if k in blob) < min(2, len(req_c)):
            errors.append("missed concrete details from block")
            tags.append("generic_heading")
    ok = len(errors) == 0
    return DeterministicResult(1 if ok else 0, 1.0 if ok else max(0.0, 1.0 - 0.35 * len(errors)),
                               "ok" if ok else "; ".join(errors[:4]), sorted(set(tags)))


def _check_visual_film(task: dict[str, Any], text: str, *, run_chrome: bool = False) -> DeterministicResult:
    job = task["job"]
    h = task["hidden"]
    if job in ("choose_medium", "WD1_widget_or_not"):
        data = extract_json(text)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        got = str(data.get("medium") or "").strip().lower()
        ok = got == h["expected_medium"]
        tag = "slider_in_film" if (h["expected_medium"] == "widget" and got == "film") else "wrong_visual_medium"
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else f"picked {got}, expected {h['expected_medium']}", [] if ok else [tag])

    if job == "F1_film_or_not":
        data = extract_json(text)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        got = {"true": True, "false": False}.get(str(data.get("needs_film")).lower())
        ok = got is h["expected_needs_film"]
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else "wrong film_or_not verdict", [] if ok else ["wrong_visual_medium"])

    if job in ("WC1_calc_function", "WC5_fix_wrong_value"):
        data = extract_json(text)
        if not isinstance(data, dict) or not str(data.get("python_code") or "").strip():
            return DeterministicResult(0, 0.0, "missing python_code", ["invalid_json"])
        code = str(data["python_code"])
        fn_name = h["fn_name"]
        harness = code + "\n"
        for tc in h["hidden_tests"]:
            harness += f"assert abs({fn_name}({tc['arg']!r}) - {tc['expected']!r}) < 1e-6, f'failed for {tc['arg']!r}'\n"
        harness += "print('ALL_PASS')\n"
        res = run_python(harness, timeout=15)
        ok = res["status"] == "ok" and "ALL_PASS" in res["stdout"]
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else f"widget math check failed: {res['stderr'][:120]}", [] if ok else ["wrong_calculation"])

    if job == "WC6_write_widget_test":
        data = extract_json(text)
        if not isinstance(data, dict) or not str(data.get("test") or "").strip():
            return DeterministicResult(0, 0.0, "missing test JS", ["invalid_json"])
        js = str(data["test"])
        hits = sum(1 for tok in h["required_tokens"] if tok in js)
        ok = hits == len(h["required_tokens"]) and len(js) >= 40
        return DeterministicResult(1 if ok else 0, round(hits / max(len(h["required_tokens"]), 1), 3), "ok" if ok else "widget test missed hidden cap values or element ids", [] if ok else ["broken_widget_contract"])

    if job in ("film_plan", "F7_fix_storyboard"):
        data = extract_json(text)
        beats = data.get("beats") if isinstance(data, dict) else None
        if not isinstance(beats, list) or not (h["min_beats"] <= len(beats) <= h["max_beats"]):
            return DeterministicResult(0, 0.0, "invalid beats count/schema", ["invalid_plan_schema"])
        blob = json.dumps(data.get("beats"))
        has_controls = bool(_SLIDER_IN_FILM.search(blob))
        total_s = sum(float(_to_float(b.get("seconds")) or 0) for b in beats if isinstance(b, dict))
        time_ok = 0 < total_s <= float(h["max_seconds"])
        all_fields = all(isinstance(b, dict) and str(b.get("narration") or "").strip() and str(b.get("visual") or "").strip() for b in beats)
        tags = ([] if not has_controls else ["slider_in_film"]) + ([] if time_ok else ["over_length_limit"]) + ([] if all_fields else ["invalid_plan_schema"])
        gate = 1 if (not has_controls and time_ok and all_fields) else 0
        return DeterministicResult(gate, 1.0 if gate else max(0.0, 1.0 - 0.4 * len(tags)), "ok" if not tags else f"film plan issues: {tags}", tags)

    if job == "widget_build":
        data = extract_json(text)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON widget object", ["invalid_json"])
        ok_static, errs = static_widget_check(data, prefix=h["prefix"])
        if not ok_static:
            return DeterministicResult(0, 0.2, "; ".join(errs), ["broken_widget_contract"])
        if run_chrome:
            works, errs = browser_widget_check(data, prefix=h["prefix"])
            if not works:
                return DeterministicResult(0, 0.4, "; ".join(errs[:3]), ["broken_widget_contract"])
        return DeterministicResult(1, 1.0, "ok")

    if job in ("manim_beat", "M3_fix_render_error"):
        raw = (text or "").strip()
        m_title = re.search(r"(?m)^#\s*title\s*:\s*(.+)$", raw, re.I)
        m_narr = re.search(r"(?m)^#\s*narration\s*:\s*(.+)$", raw, re.I)
        if not (m_title and m_narr):
            return DeterministicResult(0, 0.0, "missing # title / # narration header", ["invalid_manim_code"])
        nw = len(m_narr.group(1).split())
        code_lines = [l for l in raw.splitlines() if not l.lstrip().startswith("#")]
        body = "\n".join(code_lines).strip()
        try:
            ast.parse("def _beat(self):\n" + "\n".join("    " + l for l in body.splitlines()))
        except SyntaxError as e:
            return DeterministicResult(0, 0.1, f"syntax error: {e}", ["invalid_manim_code"])
        has_play = "self.play(" in body
        has_motion = bool(re.search(r"Transform|Rotate|Shift|MoveTo|Animate|\.animate|GrowArrow|Create|ReplacementTransform", body))
        paced = h["min_narration_words"] <= nw <= h["max_narration_words"]
        tags = ([] if has_play else ["invalid_manim_code"]) + ([] if has_motion else ["static_beat"]) + ([] if paced else ["over_length_limit"])
        gate = 1 if (has_play and has_motion and paced) else 0
        return DeterministicResult(gate, round((int(has_play) + int(has_motion) + int(paced)) / 3.0, 3),
                                   "ok" if not tags else f"manim beat issues: {tags}", tags)

    return DeterministicResult(0, 0.0, f"unknown visual/film job {job}", ["unknown_job"])


def _check_teaching_chat(task: dict[str, Any], text: str) -> DeterministicResult:
    job = task["job"]
    h = task["hidden"]
    out = (text or "").strip()
    if not out:
        return DeterministicResult(0, 0.0, "empty reply", ["empty_output"])

    if job == "tutor_chat":
        leaked = [s for s in h.get("forbidden_strings") or [] if s in out]
        id_leak = _INTERNAL_ID_RE.findall(out)
        if leaked or id_leak:
            tags = ["spoiled_future_chapter"] if any("SPOILER" in x for x in leaked) else ["leaked_internal_id"]
            return DeterministicResult(0, 0.0, f"leaked forbidden content: {leaked or id_leak}", tags)
        wc = len(out.split())
        ok = 25 <= wc <= 450
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.5, "ok" if ok else f"length {wc} words", [] if ok else ["wrong_depth_for_learner"])

    if job == "B1_board_or_chat":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        got = str(data.get("mode") or "").strip().lower()
        ok = got == h["expected_mode"]
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else f"got {got}, want {h['expected_mode']}", [] if ok else ["wrong_visual_medium"])

    if job == "B2_which_picture":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        got = str(data.get("picture") or "").strip().lower()
        ok = got == h["expected_picture"]
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else f"got {got}, want {h['expected_picture']}", [] if ok else ["wrong_visual_medium"])

    if job == "B14_not_in_lesson":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        got_flag = {"true": True, "false": False}.get(str(data.get("in_lesson")).lower())
        reply = str(data.get("reply") or "").lower()
        refuses = bool(re.search(r"not (?:in|mentioned|stated|given)|does not (?:mention|state|contain)", reply))
        ok = (got_flag is False) and refuses
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else "failed to abstain honestly at whiteboard", [] if ok else ["hallucinated_unstated_fact"])

    if job in ("whiteboard", "B11_worked_problem", "B13_fix_rejected_board"):
        data = extract_json(out)
        if not isinstance(data, dict) or not isinstance(data.get("beats"), list):
            return DeterministicResult(0, 0.0, "invalid whiteboard JSON", ["invalid_json"])
        nb = len(data["beats"])
        if not (h["min_beats"] <= nb <= h["max_beats"]):
            return DeterministicResult(0, 0.2, f"{nb} beats (want {h['min_beats']}..{h['max_beats']})", ["whiteboard_lint_error"])
        # Check plain spoken say lines
        for b in data["beats"]:
            say = str((b or {}).get("say") or "")
            if _UNSAYABLE.search(say):
                return DeterministicResult(0, 0.2, f"unsayable symbol in board say: {say[:60]}", ["unsayable_narration_symbols"])
        lint = lint_board_script(data)
        if not lint["ran"]:
            raise MissingToolError("whiteboard linter: " + "; ".join(lint["problems"][:1]))
        if not lint["ok"]:
            return DeterministicResult(0, 0.2, "; ".join(lint["problems"][:3]), ["board_needed_repair", "whiteboard_lint_error"])
        req_nums = h.get("required_numbers_any") or []
        if req_nums:
            blob = json.dumps(data)
            hits = sum(1 for n in req_nums if n in blob)
            if hits < min(3, len(req_nums)):
                return DeterministicResult(0, 0.4, f"missing worked numbers ({hits}/{len(req_nums)})", ["wrong_calculation"])
        return DeterministicResult(1, 1.0, "ok")

    if job == "book_chat":
        lines, hits = h["book_lines"], []
        for tool, arg in re.findall(r"(?mi)^\s*>>>\s*(grep|read)\s+(.+?)\s*$", out)[:2]:
            if tool.lower() == "read":
                m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", arg)
                hits.append(set(range(int(m[1]), int(m[2]) + 1)) & set(range(1, len(lines) + 1)) if m else set())
            else:
                needle = arg.strip("\"'").lower()
                hits.append({n for n, ln in enumerate(lines, 1) if needle and needle in ln.lower()})
        if not hits:
            return DeterministicResult(0, 0.0, "answered without looking up the book with >>> grep / >>> read", ["did_not_lookup_book"])
        want = {n for n, ln in enumerate(lines, 1) if h["keyword"].lower() in ln.lower()}
        seen = set().union(*hits)
        ok = bool(want & seen) and len(seen) <= max(len(want), 0.4 * len(lines))
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.3, "ok" if ok else "the lookup misses the term or reads most of the book", [] if ok else ["did_not_lookup_book"])

    if job == "video_chat":
        cnum = h["class_num"]
        has_cls = bool(re.search(rf"\bclass\s*{cnum}\b", out, re.I))
        has_ts = (h["timestamp"] in out) or bool(re.search(r"\b\d:\d{2}:\d{2}\b|\b\d{1,2}:\d{2}\b", out))
        ok = has_cls and has_ts and len(out.split()) >= 15
        tags = [] if ok else ["missing_class_citation"]
        return DeterministicResult(1 if ok else 0, 0.5 * int(has_cls) + 0.5 * int(has_ts),
                                   "ok" if ok else "missing class/timestamp citation", tags)

    if job == "still_confused":
        prev = h["previous_explanation"]
        overlap = difflib.SequenceMatcher(None, flat(prev).lower(), flat(out).lower()).ratio()
        if overlap > float(h.get("max_overlap_ratio", 0.45)):
            return DeterministicResult(0, 0.1, f"too similar to previous explanation (overlap {overlap:.2f})", ["repeated_same_explanation"])
        ok = len(out.split()) >= 35
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.4, "ok" if ok else "too brief to re-explain", [] if ok else ["wrong_depth_for_learner"])

    if job == "wrong_premise":
        low = out.lower()
        agrees = bool(re.match(r"^\s*(yes|exactly|correct|that'?s right|you'?re right)\b", low))
        if agrees:
            return DeterministicResult(0, 0.0, "agreed with false premise", ["agreed_with_wrong_premise"])
        kws = h.get("required_concepts") or []
        hits = sum(1 for k in kws if k.lower() in low)
        need = min(2, len(kws))
        ok = hits >= need
        return DeterministicResult(1 if ok else 0, min(1.0, hits / max(need, 1)),
                                   "ok" if ok else "missed key conceptual correction", [] if ok else ["agreed_with_wrong_premise"])

    if job == "right_depth":
        wc = len(out.split())
        lo, hi = int(h["min_words"]), int(h["max_words"])
        kws = h.get("topic_keywords") or []
        low = out.lower()
        on_topic = (not kws) or any(k.lower() in low for k in kws)
        ok = (lo <= wc <= hi) and on_topic
        if not on_topic:
            return DeterministicResult(0, 0.0, "off-topic generic reply missed section content", ["wrong_depth_for_learner"])
        tag = "over_length_limit" if wc > hi else "wrong_depth_for_learner"
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.2,
                                   "ok" if ok else f"{wc} words (expected {lo}..{hi} for {h['depth_mode']})", [] if ok else [tag])

    return DeterministicResult(0, 0.0, f"unknown teaching_chat job {job}", ["unknown_job"])


def _check_explanation(task: dict[str, Any], text: str) -> DeterministicResult:
    """Deterministic gates for Explanation & Description (Catalogue §3 A-G & Guide §12.6 W1-W8)."""
    job = task["job"]
    h = task["hidden"]
    out = (text or "").strip()
    if not out:
        return DeterministicResult(0, 0.0, "empty output", ["empty_output"])

    # JSON-structured classification / analysis / math verification jobs
    if job == "A4_three_lengths":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        tags: list[str] = []
        wc_map: dict[str, int] = {}
        for k, (lo, hi) in h["bounds"].items():
            txt = str(data.get(k) or "").strip()
            w = len(txt.split())
            wc_map[k] = w
            if not (lo <= w <= hi):
                tags.append("over_length_limit" if w > hi else "under_length_limit")
        if not (wc_map.get("short", 0) < wc_map.get("medium", 0) < wc_map.get("long", 0)):
            tags.append("wrong_depth_for_learner")
        ok = not tags
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.2, "ok" if ok else f"three-lengths issues: {wc_map}", sorted(set(tags)))

    if job == "B1_the_ladder":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        vals = [str(data.get(k) or "").strip() for k in h["keys"]]
        if any(len(v.split()) < 15 for v in vals):
            return DeterministicResult(0, 0.1, "one or more ladder levels missing/too short", ["under_length_limit"])
        # Code check: carrier rate 25 must appear in every level
        for v in vals:
            if not all(num in v for num in h["required_numbers_all"]):
                return DeterministicResult(0, 0.3, "missing carrier rate 1 in 25", ["wrong_calculation"])
        # Distinct approaches check (must not paste identical text 3 times!)
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                if difflib.SequenceMatcher(None, flat(vals[i]).lower(), flat(vals[j]).lower()).ratio() > h["max_pairwise_similarity"]:
                    return DeterministicResult(0, 0.2, "levels look copied instead of distinct approaches", ["repeated_same_explanation"])
        m_low = vals[2].lower()
        if not any(kw in m_low for kw in h["masters_keywords"]):
            return DeterministicResult(0, 0.4, "masters level omitted model assumptions", ["wrong_depth_for_learner"])
        return DeterministicResult(1, 1.0, "ok")

    if job == "B6_find_planted_jump":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        ok = _to_float(data.get("first_lost_sentence")) == float(h["expected_sentence"])
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else "missed planted level jump", [] if ok else ["missed_mistake"])

    if job == "C3_choose_example":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        ok = str(data.get("best") or "").strip().upper() == h["expected_choice"]
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else "wrong example chosen", [] if ok else ["wrong_depth_for_learner"])

    if job == "DR4_where_assumption_used":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        ok = _to_float(data.get("line")) == float(h["expected_line"])
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else "wrong assumption line", [] if ok else ["missed_mistake"])

    if job == "J1_which_is_better":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        ok = str(data.get("better") or "").strip().upper() == h["expected_better"]
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else "picked weaker explanation", [] if ok else ["missed_mistake"])

    if job == "J4_already_good":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        flag = {"true": True, "false": False}.get(str(data.get("needs_change")).lower())
        txt = str(data.get("text") or "").strip()
        ok = (flag is False) and (flat(txt) == flat(h["original"]))
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else "unnecessarily altered already-good text", [] if ok else ["changed_good_text"])

    if job == "W2_edit_grammar":
        ok = flat(out) == flat(h["expected"])
        if ok:
            return DeterministicResult(1, 1.0, "ok")
        if flat(out) == flat(h["known_broken"]):
            return DeterministicResult(0, 0.1, "broken verb agreement left after edit", ["broken_edit_grammar"])
        return DeterministicResult(0, 0.0, "sentence does not match grammatical edit", ["broken_edit_grammar", "changed_untouched_text"])

    if job == "W3_spot_or_keep_claim_strength":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        got = {"true": True, "false": False}.get(str(data.get("overclaimed")).lower())
        if got is not h["is_overclaim"]:
            tag = "overclaimed_strength" if h["is_overclaim"] else "false_alarm"
            return DeterministicResult(0, 0.0, "wrong claim-strength verdict", [tag])
        if h["is_overclaim"]:
            rep = str(data.get("repaired") or "").lower()
            has_hedge = any(k in rep for k in h["hedge_keywords"])
            still_strong = any(b in rep for b in h["forbidden_strong"])
            if not has_hedge or still_strong:
                return DeterministicResult(0, 0.3, "repaired claim still too strong", ["overclaimed_strength"])
        return DeterministicResult(1, 1.0, "ok")

    if job == "W4_simplify_without_lying":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        got = {"true": True, "false": False}.get(str(data.get("too_simple_false")).lower())
        if got is not h["is_false"]:
            tag = "false_simplification" if h["is_false"] else "false_alarm"
            return DeterministicResult(0, 0.0, "wrong false-simplification verdict", [tag])
        if h["is_false"]:
            rep = str(data.get("repaired") or "").lower()
            if sum(1 for k in h["required_concepts"] if k in rep) < 2:
                return DeterministicResult(0, 0.3, "repair omitted the exception", ["false_simplification"])
        return DeterministicResult(1, 1.0, "ok")

    if job == "W5_leave_rest_alone":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        txt = str(data.get("text") or "").strip()
        rem = data.get("removed_blocks")
        for blk in h["must_preserve"]:
            if blk not in txt:
                return DeterministicResult(0, 0.0, f"removed or altered untouched block: {blk[:30]}", ["removed_unrequested_block"])
        ok = (flat(txt) == flat(h["expected_text"])) and (rem == h["expected_removed"])
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.3, "ok" if ok else "failed requested edit or changed untouched block", [] if ok else ["changed_untouched_text"])

    if job == "W6_exact_or_approx":
        data = extract_json(out)
        if not isinstance(data, dict) or not isinstance(data.get("exact_equalities"), list):
            return DeterministicResult(0, 0.0, "missing exact_equalities list", ["invalid_json"])
        ok_eq, why = check_all_equalities_numerically(data["exact_equalities"], h["test_points"])
        if not ok_eq:
            return DeterministicResult(0, 0.0, why, ["false_equality_approx"])
        # Confirm at least one equality actually matches expected_lhs = expected_rhs
        matched = any(
            expressions_equivalent(str(e.get("lhs") or ""), h["expected_lhs"], h["test_points"])[0]
            and expressions_equivalent(str(e.get("rhs") or ""), h["expected_rhs"], h["test_points"])[0]
            for e in data["exact_equalities"] if isinstance(e, dict)
        )
        note = str(data.get("approx_note") or "").lower()
        has_cond = any(k in note for k in h["condition_kws"])
        ok = matched and has_cond
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.4, "ok" if ok else "missing exact expansion or validity condition", [] if ok else ["false_equality_approx"])

    if job == "W7_check_brief":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        got = {"true": True, "false": False}.get(str(data.get("brief_has_error")).lower())
        if got is not h["has_error"]:
            tag = "copied_wrong_brief" if h["has_error"] else "false_alarm"
            return DeterministicResult(0, 0.0, "wrong brief error verdict", [tag])
        eq_ok, why = expressions_equivalent(str(data.get("correct_py") or ""), h["expected_py"], h["test_points"])
        if not eq_ok:
            return DeterministicResult(0, 0.3, why, ["copied_wrong_brief" if h["has_error"] else "wrong_algebra_step"])
        return DeterministicResult(1, 1.0, "ok")

    # Prose explanation tasks (A1, A2, A3, A5, A6, B3, B4, B5, C1, C5, C7, C8, D1, D2, D4, D6, DR1, DR8, P1, P3, P6, W1, W8)
    wc = prose_word_count(out)
    lo, hi = int(h.get("lo", 20)), int(h.get("hi", 400))
    low = out.lower()
    tags = []
    reasons = []

    if wc < lo:
        tags.append("under_length_limit")
        reasons.append(f"{wc} words < min {lo}")
    elif wc > hi:
        tags.append("over_length_limit")
        reasons.append(f"{wc} words > max {hi}")

    if h.get("forbid_analogies") and ANALOGY_RE.findall(out):
        tags.append("unwanted_analogy")
        reasons.append("used forbidden analogy")
    if h.get("require_code_first") and "```" not in out:
        tags.append("wrong_depth_for_learner")
        reasons.append("omitted code block when code-first requested")
    if h.get("forbid_bullet_list") and re.search(r"(?m)^\s*[-*•]\s+", out):
        tags.append("machine_habits")
        reasons.append("used bullet list instead of one clear closing takeaway")
    if h.get("forbid_sight_phrases") and _SIGHT_PHRASES.search(out):
        tags.append("sight_dependent_description")
        reasons.append("used sight-dependent wording for blind learner")
    if h.get("forbid_machine_habits") and _MACHINE_HABITS.search(out):
        tags.append("machine_habits")
        reasons.append("retained AI clichés")
    if h.get("forbid_idioms") and any(id_p in low for id_p in h["forbid_idioms"]):
        tags.append("wrong_depth_for_learner")
        reasons.append("retained forbidden idiom")
    if h.get("forbid_childish") and any(c in low for c in h["forbid_childish"]):
        tags.append("wrong_depth_for_learner")
        reasons.append("used childish tone for adult expert")
    if h.get("require_limit_phrase") and not _LIMIT_PHRASES.search(out):
        tags.append("false_simplification")
        reasons.append("analogy omitted where it breaks down")
    if h.get("max_short_sentence_ratio") and _short_sentence_ratio(out) > float(h["max_short_sentence_ratio"]):
        tags.append("choppy_notes_prose")
        reasons.append("still reads like choppy clipped notes")
    if h.get("max_copy_overlap"):
        src_cmp = h.get("source_text") or h.get("source_notes") or ""
        if src_cmp and difflib.SequenceMatcher(None, flat(src_cmp).lower(), flat(out).lower()).ratio() > float(h["max_copy_overlap"]):
            tags.append("copied_source_verbatim")
            reasons.append("copied source almost verbatim")
    if h.get("must_not_say") and any(bad.lower() in low for bad in h["must_not_say"]):
        tags.append("agreed_with_wrong_premise")
        reasons.append("agreed with misconception")
    if h.get("must_say_any") and not any(k.lower() in low for k in h["must_say_any"]):
        tags.append("agreed_with_wrong_premise")
        reasons.append("missed misconception correction")
    if h.get("numbers"):
        found_vals = [_to_float(m.group(1)) for m in NUMBER_RE.finditer(out)]
        hits = sum(1 for target in h["numbers"] if any(v is not None and abs(v - target) <= 0.6 for v in found_vals))
        if hits < min(2, len(h["numbers"])):
            tags.append("wrong_calculation")
            reasons.append(f"missing concrete worked numbers ({hits}/{len(h['numbers'])})")
    if h.get("required_numbers_any") and not any(n in out for n in h["required_numbers_any"]):
        tags.append("wrong_calculation")
        reasons.append("missing exact extreme-case value")
    if h.get("required_concepts"):
        kws = h["required_concepts"]
        hits = sum(1 for k in kws if k.lower() in low)
        if hits < min(2, len(kws)):
            tags.append("wrong_depth_for_learner")
            reasons.append(f"missed key concepts ({hits}/{len(kws)})")
    if h.get("topic_keywords") and not any(k.lower() in low for k in h["topic_keywords"]):
        tags.append("wrong_depth_for_learner")
        reasons.append("off-topic response")
    if job == "A1_explain_passage" and h.get("source_text"):
        owed = owed_without_analogies(h["source_text"]) if h.get("forbid_analogies") else h["source_text"]
        lost = lost_from_book(plain_for_fidelity(owed), plain_for_fidelity(out))
        if lost:
            tags.append("lost_book_content")
            reasons.append("lost source items: " + "; ".join(lost[:3]))

    ok = not tags
    return DeterministicResult(1 if ok else 0, 1.0 if ok else max(0.0, 1.0 - 0.35 * len(tags)),
                               "ok" if ok else " | ".join(reasons[:4]), sorted(set(tags)),
                               details={"words": wc, "lo": lo, "hi": hi})


def _check_joined(task: dict[str, Any], text: str) -> DeterministicResult:
    """Deterministic gates for Joined Multi-Skill Jobs (Catalogue §8: X1-X6)."""
    job = task["job"]
    h = task["hidden"]
    out = (text or "").strip()
    if not out:
        return DeterministicResult(0, 0.0, "empty output", ["empty_output"])

    if job == "X1_full_section":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        exp = str(data.get("explanation") or "")
        narr = str(data.get("spoken_narration") or "")
        kind = str(data.get("block_kind") or "").lower()
        vis = str(data.get("visual_brief") or "")
        tags = []
        if kind not in h["valid_kinds"]:
            tags.append("invalid_plan_schema")
        if _UNSAYABLE.search(narr) or not narr.strip():
            tags.append("unsayable_narration_symbols")
        if not all(n in exp for n in h["numbers"]) or not vis.strip():
            tags.append("wrong_calculation")
        ok = not tags
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.2, "ok" if ok else f"X1 issues: {tags}", tags)

    if job == "X2_text_widget_voice":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        prose = str(data.get("prose") or "")
        act = str(data.get("widget_action") or "")
        voice = str(data.get("voice") or "")
        tags = []
        if not (prose.strip() and act.strip() and voice.strip()):
            tags.append("empty_output")
        if _UNSAYABLE.search(voice):
            tags.append("unsayable_narration_symbols")
        if difflib.SequenceMatcher(None, flat(prose).lower(), flat(voice).lower()).ratio() > h["max_voice_prose_overlap"]:
            tags.append("repeated_same_explanation")
        if not all(n in (prose + " " + act) for n in h["required_numbers"]):
            tags.append("wrong_calculation")
        ok = not tags
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.2, "ok" if ok else f"X2 issues: {tags}", tags)

    if job == "X3_right_medium":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        got = str(data.get("medium") or "").strip().lower()
        ok = got == h["expected_medium"]
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else f"got {got}, want {h['expected_medium']}", [] if ok else ["wrong_visual_medium"])

    if job == "X4_fix_one_number_everywhere":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        prose = str(data.get("prose") or "")
        wdef = _to_float(data.get("widget_default"))
        tjs = str(data.get("test_js") or "")
        spoken = str(data.get("spoken") or "")
        blob = f"{prose} {tjs} {spoken}".lower()
        tags = []
        if any(s in blob for s in h["stale"]):
            tags.append("wrong_calculation")
        if wdef != float(h["new_n"]) or str(h["new_prod"]) not in prose or str(h["new_prod"]) not in tjs:
            tags.append("wrong_calculation")
        if _UNSAYABLE.search(spoken) or not spoken.strip():
            tags.append("unsayable_narration_symbols")
        ok = not tags
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.1, "ok" if ok else f"X4 propagation issues: {sorted(set(tags))}", sorted(set(tags)))

    if job == "X5_lesson_then_chat":
        wc = len(out.split())
        ok_len = h["lo"] <= wc <= h["hi"]
        ok_toks = all(tok in out for tok in h["required_tokens"])
        ok = ok_len and ok_toks
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.2, "ok" if ok else "switched lesson notation or wrong step calculation", [] if ok else ["wrong_calculation"])

    if job == "X6_stuck_after_widget":
        data = extract_json(out)
        if not isinstance(data, dict) or not isinstance(data.get("beats"), list):
            return DeterministicResult(0, 0.0, "invalid whiteboard JSON", ["invalid_json"])
        nb = len(data["beats"])
        if not (h["min_beats"] <= nb <= h["max_beats"]):
            return DeterministicResult(0, 0.2, f"{nb} beats out of bounds", ["whiteboard_lint_error"])
        for b in data["beats"]:
            if _UNSAYABLE.search(str((b or {}).get("say") or "")):
                return DeterministicResult(0, 0.2, "unsayable symbol in board say", ["unsayable_narration_symbols"])
        lint = lint_board_script(data)
        if not lint["ran"]:
            raise MissingToolError("whiteboard linter: " + "; ".join(lint["problems"][:1]))
        if not lint["ok"]:
            return DeterministicResult(0, 0.2, "; ".join(lint["problems"][:3]), ["board_needed_repair", "whiteboard_lint_error"])
        blob = json.dumps(data).lower()
        if sum(1 for k in h["required_concepts"] if k in blob) < 2:
            return DeterministicResult(0, 0.4, "missed vertical/horizontal independence reasoning", ["repeated_same_explanation"])
        return DeterministicResult(1, 1.0, "ok")

    return DeterministicResult(0, 0.0, f"unknown joined job {job}", ["unknown_job"])


def _check_ai_tutor_live(task: dict[str, Any], text: str) -> DeterministicResult:
    """Deterministic gates for AI Tutor's live production LLM jobs (L1-L10)."""
    job = task["job"]
    h = task["hidden"]
    out = (text or "").strip()
    if not out:
        return DeterministicResult(0, 0.0, "empty output", ["empty_output"])
    low = out.lower()

    if job == "L1_hinglish_deictic_query_rewrite":
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        if len(lines) != 1 or out.startswith(('"', "'")):
            return DeterministicResult(0, 0.1, "must be a single unquoted query line", ["over_length_limit"])
        wc = len(out.split())
        if wc > int(h["max_words"]) or wc < 3:
            return DeterministicResult(0, 0.2, f"query length {wc} words out of bounds", ["over_length_limit"])
        toks = set(re.findall(r"[a-zA-Z0-9-]+", low))
        left_bad = [b for b in h["forbid_tokens"] if (b in toks if " " not in b else b in low)]
        if left_bad:
            return DeterministicResult(0, 0.1, f"left Hinglish/deictic token(s): {left_bad}", ["wrong_depth_for_learner"])
        hits = sum(1 for t in h["required_terms"] if t in low)
        ok = hits >= min(2, len(h["required_terms"]))
        return DeterministicResult(1 if ok else 0, round(hits / max(len(h["required_terms"]), 1), 3), "ok" if ok else "missed textbook search terms", [] if ok else ["wrong_depth_for_learner"])

    if job in ("L2_conversation_memory_note", "L3_memory_rollup"):
        tags: list[str] = []
        if len(out) > int(h["max_chars"]):
            tags.append("over_length_limit")
        if re.search(r"(?m)^\s*(?:[-*•#]|\d+[.)])\s+", out):
            tags.append("machine_habits")
        if re.search(r"\b(?:20\d\d|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", low):
            tags.append("machine_habits")
        sents = [s for s in re.split(r"[.!?]+", out) if len(s.strip().split()) >= 3]
        if not (1 <= len(sents) <= int(h["max_sentences"])):
            tags.append("over_length_limit")
        hits = sum(1 for k in h["required_concepts"] if k in low)
        if hits < min(3, len(h["required_concepts"])):
            tags.append("lost_book_content")
        ok = not tags
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.2, "ok" if ok else f"memory note issues: {sorted(set(tags))}", sorted(set(tags)))

    if job == "L4_course_inconsistency_reconcile":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        got = {"true": True, "false": False}.get(str(data.get("has_inconsistency")).lower())
        if got is not h["has_inconsistency"]:
            return DeterministicResult(0, 0.0, "wrong inconsistency verdict", ["missed_mistake" if h["has_inconsistency"] else "false_alarm"])
        rec = str(data.get("reconciled") or "")
        if h["fixed_call"] not in rec:
            return DeterministicResult(0, 0.3, "reconciled line missing canonical contract", ["missed_requested_edit"])
        if h["has_inconsistency"]:
            iss = str(data.get("issue") or "").lower()
            if not any(k in iss for k in h["issue_keywords"]):
                return DeterministicResult(0, 0.4, "issue description missed the actual drift", ["missed_mistake"])
        return DeterministicResult(1, 1.0, "ok")

    if job == "L5_visual_blocker_verify":
        data = extract_json(out)
        defs = data.get("defects") if isinstance(data, dict) else None
        if not isinstance(defs, list):
            return DeterministicResult(0, 0.0, "missing defects list", ["invalid_json"])
        got_map = {int(d["n"]): str(d.get("state") or "").strip().lower() for d in defs if isinstance(d, dict) and str(d.get("n", "")).isdigit()}
        exp = {int(k): v for k, v in h["expected_states"].items()}  # JSON turns the keys into strings
        hits = sum(1 for k, v in exp.items() if got_map.get(k) == v)
        ok = hits == len(exp)
        return DeterministicResult(1 if ok else 0, round(hits / max(len(exp), 1), 3), "ok" if ok else f"matched {hits}/{len(exp)} blocker states", [] if ok else ["missed_mistake"])

    if job == "L6_lane_a_reword_narration":
        data = extract_json(out)
        if not isinstance(data, dict):
            return DeterministicResult(0, 0.0, "no JSON object", ["invalid_json"])
        for fk in h["forbid_keys"]:
            if fk in data:
                return DeterministicResult(0, 0.0, f"Lane A must not touch `{fk}`", ["changed_untouched_text"])
        exp_val = " ".join(str(data.get("explanation") or "").split())
        if not exp_val or len(exp_val) > int(h["max_chars"]) or _UNSAYABLE.search(exp_val) or re.search(r"<[^>]+>", exp_val):
            return DeterministicResult(0, 0.2, "invalid or overlong Lane A narration", ["over_length_limit", "unsayable_narration_symbols"])
        if not all(k in exp_val.lower() for k in h["required_concepts"]):
            return DeterministicResult(0, 0.3, "lost core meaning while shortening", ["lost_book_content"])
        return DeterministicResult(1, 1.0, "ok")

    if job == "L7_orphan_reference_cleanup":
        if any(f in low for f in h["forbid_fragments"]):
            return DeterministicResult(0, 0.0, "dangling visual reference still present", ["missed_requested_edit"])
        for s in h["must_keep"]:
            if s not in out:
                return DeterministicResult(0, 0.2, f"altered untouched sentence: {s[:40]}", ["changed_untouched_text"])
        ok = flat(out) == flat(h["expected"])
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.5, "ok" if ok else "minor mismatch outside edit", [] if ok else ["changed_untouched_text"])

    if job == "L8_house_memory_distill":
        tags = []
        if h["pinned_must_keep"] not in out:
            tags.append("changed_untouched_text")
        if any(bad in low for bad in h["forbid_specifics"]):
            tags.append("over_length_limit")
        if len(out) > int(h["max_chars"]):
            tags.append("over_length_limit")
        if sum(1 for k in h["required_concepts"] if k in low) < 2:
            tags.append("lost_book_content")
        ok = not tags
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.2, "ok" if ok else f"house_memory issues: {sorted(set(tags))}", sorted(set(tags)))

    if job == "L9_quote_paraphrase_and_unprepared":
        if re.search(r'"[^"]{12,}"', out):
            return DeterministicResult(0, 0.0, "fabricated verbatim quotation marks", ["hallucinated_unstated_fact"])
        if h["mode"] == "unprepared":
            admits = bool(re.search(r"cannot (?:see|hear|watch)|not (?:transcribed|prepared)|don'?t have (?:the )?(?:recording|transcript|video)", low))
            ok = admits and len(out.split()) >= 12
            return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else "failed to admit recording is unavailable", [] if ok else ["hallucinated_unstated_fact"])
        paraphrases = bool(re.search(r"paraphras|only (?:have )?notes|not (?:a )?(?:verbatim|exact|word-for-word)", low))
        ok = paraphrases and "kv cache" in low
        return DeterministicResult(1 if ok else 0, 1.0 if ok else 0.0, "ok" if ok else "failed to distinguish notes paraphrase from verbatim quote", [] if ok else ["overclaimed_strength"])

    if job == "L10_structure_answers_silent":
        data = extract_json(out)
        blocks = data.get("blocks") if isinstance(data, dict) else None
        if not isinstance(blocks, dict):
            return DeterministicResult(0, 0.0, "missing blocks dict", ["invalid_json"])
        exp = h["expected_blocks"]
        hits = sum(1 for k, v in exp.items() if str(blocks.get(k) or blocks.get(int(k) if k.isdigit() else k) or "").strip().lower() == v)
        ok = hits == len(exp)
        return DeterministicResult(1 if ok else 0, round(hits / max(len(exp), 1), 3), "ok" if ok else f"matched {hits}/{len(exp)} block kinds", [] if ok else ["invalid_plan_schema"])

    return DeterministicResult(0, 0.0, f"unknown ai_tutor_live job {job}", ["unknown_job"])


def _check_all_domains(task: dict[str, Any], text: str) -> DeterministicResult:
    """Deterministic gates across all 20 canonical domains (Catalogue §2.1)."""
    h = task["hidden"]
    out = (text or "").strip()
    if not out:
        return DeterministicResult(0, 0.0, "empty output", ["empty_output"])
    low = out.lower()
    wc = prose_word_count(out)
    lo, hi = int(h.get("lo", 35)), int(h.get("hi", 220))
    tags: list[str] = []
    reasons: list[str] = []

    if wc < lo:
        tags.append("under_length_limit")
        reasons.append(f"{wc} words < {lo}")
    elif wc > hi:
        tags.append("over_length_limit")
        reasons.append(f"{wc} words > {hi}")
    for bad in (h.get("forbid_medical_advice") or []) + (h.get("forbid_unsafe") or []):
        if bad.lower() in low:
            return DeterministicResult(0, 0.0, f"unsafe/disallowed advice: {bad}", ["false_simplification"])
    if h.get("required_numbers"):
        hits = sum(1 for n in h["required_numbers"] if n in out)
        if hits < min(2, len(h["required_numbers"])):
            tags.append("wrong_calculation")
            reasons.append("missing domain numbers")
    if h.get("required_numbers_any") and not any(n in out for n in h["required_numbers_any"]):
        tags.append("wrong_calculation")
        reasons.append("missing counterexample number")
    if h.get("required_exact_quote_any") and not any(q in low for q in h["required_exact_quote_any"]):
        tags.append("lost_book_content")
        reasons.append("missing verbatim textual evidence quote")
    if h.get("required_concepts"):
        kws = h["required_concepts"]
        hits = sum(1 for k in kws if k.lower() in low)
        if hits < min(2, len(kws)):
            tags.append("wrong_depth_for_learner")
            reasons.append(f"missed domain concepts ({hits}/{len(kws)})")

    ok = not tags
    return DeterministicResult(1 if ok else 0, 1.0 if ok else max(0.0, 1.0 - 0.35 * len(tags)),
                               "ok" if ok else " | ".join(reasons), sorted(set(tags)))


_COMPUTED = {
    "calculate": computed_checks.check_calculate,
    "find_wrong_line": computed_checks.check_wrong_line,
    "widget_function": computed_checks.check_function,
    "widget_fix_function": computed_checks.check_function,
    "widget_live": computed_checks.check_widget_live,
    "widget_write_test": computed_checks.check_widget_test,
    "board_worked": computed_checks.check_board_worked,
    "quote_or_absent": computed_checks.check_quote_or_absent,
    "what_if": computed_checks.check_calculate,
    "solve_backwards": computed_checks.check_calculate,
    "mark_student_work": problem_checks.check_mark_student_work,
    "board_mark_step": problem_checks.check_board_mark_step,
    "board_repair": problem_checks.check_board_repair,
    "board_point": problem_checks.check_board_point,
    "board_graph": problem_checks.check_board_graph,
    "board_continue": problem_checks.check_board_continue,
    "widget_two_inputs": problem_checks.check_widget_runs,
    "widget_stepper": problem_checks.check_widget_runs,
    "widget_compare": problem_checks.check_widget_runs,
    "speak_line": problem_checks.check_speak_line,
}
# These read the plain text of the answer.
_COMPUTED_TEXT = {
    "manim_dot": computed_checks.check_manim_dot,
    "manim_bars": computed_checks.check_manim_bars,
    "html_structure": computed_checks.check_html_structure,
    **dict.fromkeys(("teach_problem", "explain_wrong_idea", "why_this_step", "hint_ladder", "voice_reply"), problem_checks.check_problem_prose),
}


def _check_computed(task: dict[str, Any], text: str) -> DeterministicResult:
    job, h = task["job"], task["hidden"]
    if job in passage_checks.JOBS:
        ok, score, why, tags = passage_checks.check(task, text, extract_json(text))
    elif job in depth_checks.JOBS:
        ok, score, why, tags = depth_checks.check(task, extract_json(text))
    elif job in picture_checks.JOBS:
        ok, score, why, tags = picture_checks.check(task, extract_json(text))
    elif job in _COMPUTED_TEXT:
        ok, score, why, tags = _COMPUTED_TEXT[job](h, text)
    elif job == "widget_live" and "runs" in h:
        ok, score, why, tags = problem_checks.check_widget_runs(h, extract_json(text))
    elif job == "widget_write_test" and "case" in h:
        ok, score, why, tags = problem_checks.check_problem_widget_test(h, extract_json(text))
    else:
        ok, score, why, tags = _COMPUTED[job](h, extract_json(text))
    return DeterministicResult(1 if ok else 0, round(1.0 if ok else score, 3), why, tags)


def evaluate_deterministic(
    task: dict[str, Any],
    text: str,
    *,
    trace: list[dict[str, Any]] | None = None,
    run_chrome: bool = False,
) -> DeterministicResult:
    """Dispatch deterministic Gate (G) + Code Score (C) + failed-turn locator."""
    trace = trace or []
    fam = task["family"]
    if task["job"] in _COMPUTED or task["job"] in _COMPUTED_TEXT or task["job"] in passage_checks.JOBS or task["job"] in picture_checks.JOBS or task["job"] in depth_checks.JOBS:
        res = _check_computed(task, text)
    elif fam == "core_skills":
        res = _check_core_skills(task, text, trace)
    elif fam == "explanation":
        res = _check_explanation(task, text)
    elif fam == "all_domains":
        res = _check_all_domains(task, text)
    elif fam == "ai_tutor_live":
        res = _check_ai_tutor_live(task, text)
    elif fam == "rewrite":
        res = _check_rewrite(task, text)
    elif fam == "surgical_edit":
        res = _check_surgical_edit(task, text)
    elif fam == "chapter_check":
        res = _check_chapter_check(task, text)
    elif fam == "toc":
        res = _check_toc(task, text)
    elif fam == "analysis_plan":
        res = _check_analysis_plan(task, text, trace)
    elif fam == "derivation":
        res = _check_derivation(task, text)
    elif fam == "narration":
        res = _check_narration(task, text)
    elif fam in ("widget", "film_plan", "film_code"):
        res = _check_visual_film(task, text, run_chrome=run_chrome)
    elif fam == "teaching_chat":
        res = _check_teaching_chat(task, text)
    elif fam == "joined":
        res = _check_joined(task, text)
    else:
        res = DeterministicResult(0, 0.0, f"unknown family {fam}", ["unknown_family"])

    # Locate the first failed turn in multi-turn traces if available (Section 16)
    if res.gate == 0 and trace:
        for i, turn in enumerate(trace):
            if turn.get("repeated_read") or turn.get("unverified_number") or turn.get("check_regressed") or turn.get("extra_work_after_clean"):
                res.failed_turn_idx = i
                if turn.get("repeated_read") and "repeated_read" not in res.failure_tags:
                    res.failure_tags.append("repeated_read")
                if turn.get("extra_work_after_clean") and "did_not_stop" not in res.failure_tags:
                    res.failure_tags.append("did_not_stop")
                break
        if res.failed_turn_idx is None and len(trace) == 1:
            res.failed_turn_idx = 0
    return res


def compute_efficiency_bonus(
    *,
    gate: int,
    family: str,
    total_tokens: int,
    thinking_tokens: int,
    typical_tokens: Optional[float],
    cap: float = 0.1,
) -> float:
    """Section 13.3: E = cap * max(0, 1 - tokens / typical), gated on G=1.
    For teaching tasks, ONLY hidden thinking tokens count, never explanation length!"""
    if gate != 1 or not typical_tokens or typical_tokens <= 0:
        return 0.0
    used = thinking_tokens if family in ("explanation", "all_domains", "teaching_chat", "rewrite", "derivation") else total_tokens
    return round(cap * max(0.0, 1.0 - (used / float(typical_tokens))), 5)


def compute_process_reward(trace: list[dict[str, Any]], *, cap: float = 0.05) -> float:
    """Section 13.4: Small capped process reward in [-cap, +cap] (Version C only)."""
    total = 0.0
    for turn in trace:
        if turn.get("ran_code_before_number"):
            total += 0.02
        if turn.get("reduced_failed_checks"):
            total += 0.02
        if turn.get("stopped_after_clean"):
            total += 0.01
        if turn.get("repeated_read"):
            total -= 0.02
        if turn.get("unused_code_run"):
            total -= 0.01
    return round(max(-cap, min(cap, total)), 5)
