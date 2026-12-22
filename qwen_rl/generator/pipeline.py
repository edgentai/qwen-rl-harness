"""Task generation: which tasks exist, where their content came from, and which split they are in.

Every task has an `origin`:
- "book": its content is text from one of the open books.
- "computed": its content is made by code (numbers, formulas, broken widgets).
- "handwritten": a fixed case someone typed into this repo. We cannot show who or what wrote it, so
  these never train. They go to the split "handwritten" and serve as an extra test.

Splits never share a case. Book tasks are split by whole book, computed tasks by the rule they were
built from. No prompt appears twice.
"""

from __future__ import annotations

import collections
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from qwen_rl.generator.clean import CANONICAL_SUBJECTS, Passage, load_passages_from_sources, normalize_subject
from qwen_rl.generator.jobs import (
    generate_ai_tutor_live_tasks,
    generate_all_domains_tasks,
    generate_core_skill_tasks,
    generate_derivation_tasks,
    generate_explanation_tasks,
    generate_film_tasks,
    generate_joined_tasks,
    generate_narration_tasks,
    generate_studio_editing_tasks,
    generate_studio_planning_tasks,
    generate_teaching_chat_tasks,
    generate_whiteboard_tasks,
    generate_widget_tasks,
)
from qwen_rl.generator.jobs.computed import (
    generate_board_problem_tasks,
    generate_calculation_tasks,
    generate_computed_widget_tasks,
    generate_html_structure_tasks,
    generate_manim_dot_tasks,
    generate_quote_tasks,
    generate_wrong_line_tasks,
)
from qwen_rl.generator.learners import (
    GRAD_PLUS_STAGE_IDS,
    SCHOOL_STAGE_IDS,
    LearnerProfile,
    all_learner_ids,
    sample_learner,
)
from qwen_rl.generator.splits import assign_split, split_groups
from qwen_rl.provenance import HANDWRITTEN_SOURCE, validate_task_provenance
from qwen_rl.rewards.trust import needs_judge

DEFAULT_AREA_SHARES: dict[str, float] = {
    "explanation": 0.45,
    "html_narration": 0.10,
    "widgets": 0.125,
    "films": 0.10,
    "whiteboard": 0.125,
    "studio_core_joined": 0.10,
}


def _balanced_learner_pool(rng: random.Random) -> list[LearnerProfile]:
    """Construct a learner sampling pool that satisfies Catalogue §10.2 Rule 3:
    >= 30% school levels (primary, class_8, class_9_10, class_12) and
    >= 20% master's+ (masters, phd_student), while covering all 11 stages."""
    pool: list[LearnerProfile] = []
    # Include every stage at least twice
    for lid in all_learner_ids():
        pool.append(sample_learner(rng, allowed_ids=[lid]))
        pool.append(sample_learner(rng, allowed_ids=[lid]))
    # Boost school & grad+ shares so random sampling comfortably meets >=30% school & >=20% grad+
    for lid in sorted(SCHOOL_STAGE_IDS):
        pool.append(sample_learner(rng, allowed_ids=[lid]))
        pool.append(sample_learner(rng, allowed_ids=[lid]))
    for lid in sorted(GRAD_PLUS_STAGE_IDS):
        pool.append(sample_learner(rng, allowed_ids=[lid]))
        pool.append(sample_learner(rng, allowed_ids=[lid]))
        pool.append(sample_learner(rng, allowed_ids=[lid]))
    return pool


def _normalize_build_sheet(t: dict[str, Any], *, split: str) -> dict[str, Any]:
    """Ensure every generated task conforms to Catalogue §12 build-sheet fields."""
    fam = t["family"]
    if not t.get("area"):
        if fam in ("explanation", "rewrite"):
            t["area"] = "explanation"
        elif fam == "narration":
            t["area"] = "html_narration"
        elif fam == "widget":
            t["area"] = "widgets"
        elif fam in ("film_plan", "film_code"):
            t["area"] = "films"
        elif fam == "teaching_chat" and t.get("job") == "whiteboard":
            t["area"] = "whiteboard"
        else:
            t["area"] = "studio_core_joined"
    t["subject"] = normalize_subject(str(t.get("subject") or t["source"].get("subject") or "general"))
    t.setdefault("target_qualities", ["E2", "E7"])
    t.setdefault("content_kind", "mechanism_or_process")
    t.setdefault("has_formula", fam in ("derivation", "widget"))
    t.setdefault("limits", {})
    t.setdefault("known_bad", ["wrong answer", "broken schema", "off-topic filler"])
    t["id"] = f"{t['area']}-{t['job']}-{hashlib.sha256(t['prompt'].encode()).hexdigest()[:10]}"
    t["difficulty"] = {"base_pass_rate": None, "attempts": 0, "median_tokens": None}
    t["split"] = split
    return t


def audit_balance_rules(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Check all 7 Catalogue §10.2 balance rules and report subject corpus gaps."""
    n = max(len(tasks), 1)
    by_subj = collections.Counter(t["subject"] for t in tasks)
    by_book = collections.Counter(str(t["source"]["book_id"]) for t in tasks if t.get("origin", "book") == "book")
    by_area = collections.Counter(t["area"] for t in tasks)

    max_subj, max_subj_cnt = by_subj.most_common(1)[0] if by_subj else ("none", 0)
    max_book, max_book_cnt = by_book.most_common(1)[0] if by_book else ("none", 0)

    shown = [t for t in tasks if (t.get("learner") or {}).get("id") != "not_shown"]
    m = max(len(shown), 1)
    school_cnt = sum(1 for t in shown if (t.get("learner") or {}).get("id") in SCHOOL_STAGE_IDS or (t.get("learner") or {}).get("is_school"))
    grad_cnt = sum(1 for t in shown if (t.get("learner") or {}).get("id") in GRAD_PLUS_STAGE_IDS or (t.get("learner") or {}).get("is_grad_plus"))

    expl_tasks = [t for t in tasks if t["area"] == "explanation"]
    formula_free_expl = sum(1 for t in expl_tasks if not t.get("has_formula", True))
    formula_free_share = formula_free_expl / max(len(expl_tasks), 1)

    subj_areas: dict[str, set[str]] = collections.defaultdict(set)
    for t in tasks:
        subj_areas[t["subject"]].add(t["area"])

    missing_canonical_subjects = [s for s in CANONICAL_SUBJECTS if by_subj.get(s, 0) == 0]

    return {
        "total_tasks": len(tasks),
        "area_shares": {k: round(v / n, 4) for k, v in sorted(by_area.items())},
        "rule1_max_subject_share": {"subject": max_subj, "share": round(max_subj_cnt / n, 4), "ok_le_10pct": (max_subj_cnt / n) <= 0.10},
        "rule2_subjects_in_3plus_areas": sum(1 for areas in subj_areas.values() if len(areas) >= 3),
        "rule3_school_share": {"share": round(school_cnt / m, 4), "ok_ge_30pct": (school_cnt / m) >= 0.30},
        "rule3_grad_plus_share": {"share": round(grad_cnt / m, 4), "ok_ge_20pct": (grad_cnt / m) >= 0.20},
        "rule4_formula_free_explanation_share": {"share": round(formula_free_share, 4), "ok_ge_33pct": formula_free_share >= (1.0 / 3.0)},
        "rule7_max_book_share": {"book": max_book, "share": round(max_book_cnt / n, 4), "ok_le_3pct": (max_book_cnt / n) <= 0.03},
        "missing_canonical_subjects": missing_canonical_subjects,
    }


# Built from a book although the prompt shares little running text with it (headings, code without comments).
_BOOK_JOBS = {"toc_grouping", "code_output", "book_chat"}
# One fixed question asked about every passage, so the answer is always the same. quote_or_absent replaces them.
_SAME_ANSWER_JOBS = {"B14_not_in_lesson", "abstain"}
# Of the tasks wanted, how many each split gets.
SPLIT_SHARES = {"train": 0.75, "val": 0.10, "test": 0.10, "heldout_subject": 0.05, "heldout_learner": 0.05}
_GRAM = 12


class _BookText:
    """Tells whether a prompt really contains text of the book it names."""

    def __init__(self, passages: list[Passage]):
        self.books: dict[str, set[int]] = collections.defaultdict(set)
        for p in passages:
            self.books[p.source.book_id] |= self._grams(p.text)

    @staticmethod
    def _grams(text: str) -> set[int]:
        w = text.split()
        return {hash(tuple(w[i:i + _GRAM])) for i in range(len(w) - _GRAM + 1)}

    def contains(self, task: dict[str, Any]) -> bool:
        return len(self._grams(task["prompt"]) & self.books.get(str(task["source"].get("book_id")), set())) >= 8


def _balanced(passages: list[Passage], n: int, rng: random.Random) -> list[Passage]:
    """n passages taken in turn from every subject, and within a subject in turn from every book.

    A small subject may give a passage up to 8 times: the generators then ask a different job about it.
    """
    tree: dict[str, dict[str, list[Passage]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in passages:
        tree[p.canonical_subject][p.source.book_id].append(p)
    queues = []
    for books in tree.values():
        lists = [rng.sample(b, len(b)) for b in books.values()]
        rng.shuffle(lists)
        queues.append([b[i] for i in range(max(map(len, lists))) for b in lists if i < len(b)] * 8)
    rng.shuffle(queues)
    out = [q[i] for i in range(max(map(len, queues), default=0)) for q in queues if i < len(q)]
    return out[:n]


def _take_turns(tasks: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Order candidates so that subjects, then books or rules, then jobs come in turn."""
    def turns(rows: list[dict[str, Any]], keys: list[Any]) -> list[dict[str, Any]]:
        if not keys:
            return rng.sample(rows, len(rows))
        by: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for t in rows:
            by[keys[0](t)].append(t)
        queues = [turns(v, keys[1:]) for _, v in sorted(by.items())]
        rng.shuffle(queues)
        return [q[i] for i in range(max(map(len, queues), default=0)) for q in queues if i < len(q)]

    return turns(tasks, [lambda t: t["subject"], lambda t: t.get("group") or t["source"]["book_id"], lambda t: t["job"]])


def _label_origin(tasks: list[dict[str, Any]], book_text: _BookText) -> None:
    for t in tasks:
        if t.get("origin"):
            continue
        t["origin"] = "book" if t["job"] in _BOOK_JOBS or book_text.contains(t) else "handwritten"
        if t["origin"] == "handwritten":
            t["source"] = dict(HANDWRITTEN_SOURCE)


def _candidates(passages: list[Passage], target: int, shares: dict[str, float], rng: random.Random, run_code: bool) -> dict[str, list[tuple[int, list[dict[str, Any]]]]]:
    """For each area: (how many we want, candidates). About twice the need, because duplicates and split clashes are dropped."""
    learners = _balanced_learner_pool(rng)
    total = sum(shares.values()) or 1.0
    want = {a: max(6, round(target * shares.get(a, 0.0) / total)) for a in DEFAULT_AREA_SHARES}

    def part(area: str, share: float) -> int:
        return max(2, round(want[area] * share))

    def books(n: int) -> list[Passage]:
        return _balanced(passages, n, rng)

    e = want["explanation"]
    # Only about a third of the explanation jobs take their content from the passage.
    expl = generate_explanation_tasks(books(6 * e), learners, rng, limit=6 * e)
    h1, h2 = part("html_narration", 0.6), part("html_narration", 0.4)
    f1, f2 = part("films", 0.5), part("films", 0.5)
    b1, b2 = part("whiteboard", 0.5), part("whiteboard", 0.5)
    c = part("studio_core_joined", 1 / 7)
    return {
        "explanation": [(e, expl)],
        "html_narration": [(h1, generate_html_structure_tasks(books(len(passages)), learners, rng, limit=4 * h1)),
                           (h2, generate_narration_tasks(books(40 * h2), learners, rng, limit=40 * h2))],
        "widgets": [(want["widgets"], generate_computed_widget_tasks(learners, rng, limit=3 * want["widgets"]))],
        "films": [(f1, generate_manim_dot_tasks(learners, rng, limit=4 * f1)),
                  (f2, generate_film_tasks(books(12 * f2), learners, rng, limit=12 * f2))],
        "whiteboard": [(b1, generate_board_problem_tasks(learners, rng, limit=4 * b1)),
                       (b2, generate_whiteboard_tasks(books(12 * b2), learners, rng, limit=12 * b2))],
        "studio_core_joined": [
            (c, generate_calculation_tasks(learners, rng, limit=4 * c)),
            (c, generate_wrong_line_tasks(learners, rng, limit=4 * c)),
            (c, generate_quote_tasks(books(12 * c), learners, rng, limit=4 * c)),
            (c, generate_core_skill_tasks(books(len(passages)), learners, rng, limit=6 * c, run_code_sandbox=run_code)),
            (c, generate_studio_editing_tasks(books(6 * c), learners, rng, limit=6 * c)),
            (c, generate_studio_planning_tasks(books(6 * c), learners, rng, limit=6 * c)),
            (c, generate_teaching_chat_tasks(books(6 * c), learners, rng, limit=6 * c)),
        ],
        # Fixed cases only: they end up in the "handwritten" split.
        "handwritten": [(0, generate_all_domains_tasks(learners, rng, limit=80) + generate_widget_tasks(passages, learners, rng, limit=60)
                         + generate_ai_tutor_live_tasks(passages, learners, rng, limit=40) + generate_derivation_tasks(passages, learners, rng, limit=60)
                         + generate_joined_tasks(passages, learners, rng, limit=30))],
    }


def build_tasks_from_passages(
    passages: list[Passage],
    *,
    target_count: int = 2000,
    seed: int = 42,
    heldout_subject: str = "biology",
    heldout_learner: str = "class_8",
    run_code_sandbox: bool = True,
    area_shares: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    shares = area_shares or DEFAULT_AREA_SHARES
    book_text = _BookText(passages)
    areas = _candidates(passages, target_count, shares, rng, run_code_sandbox)
    groups = split_groups({t["group"] for parts in areas.values() for _, ts in parts for t in ts if t.get("origin") == "computed"})
    held_subject = normalize_subject(heldout_subject) if heldout_subject else ""

    tasks: list[dict[str, Any]] = []
    seen: set[str] = set()
    fixed_cases: set[str] = set()
    dropped: collections.Counter = collections.Counter()
    short: dict[str, int] = {}
    for area, parts in areas.items():
        for want, cand in parts:
            _label_origin(cand, book_text)
            for t in cand:
                t["subject"] = normalize_subject(str(t.get("subject") or t["source"].get("subject") or "general"))
            cand = _take_turns([t for t in cand if t["job"] not in _SAME_ANSWER_JOBS], rng)
            taken: collections.Counter = collections.Counter()
            room = {k: max(1, round(want * v)) for k, v in SPLIT_SHARES.items()}
            for t in cand:
                learner = t.get("learner") or {}
                block = LearnerProfile.block_of(t["prompt"])
                case = t["prompt"].replace(block, "") if block else t["prompt"]
                if t["origin"] == "handwritten":
                    split = "handwritten"
                    if case in fixed_cases:
                        dropped["repeated handwritten case"] += 1
                        continue
                    fixed_cases.add(case)
                else:
                    if case in seen:
                        dropped["repeated case"] += 1
                        continue
                    split = groups[t["group"]] if t["origin"] == "computed" else assign_split(
                        book_id=str(t["source"]["book_id"]), subject=t["subject"], heldout_subject=held_subject)
                    if block and learner.get("id") == heldout_learner:
                        if split == "train":  # its book or rule is trained on, so it would not be a clean test
                            dropped["held-out learner on a training book"] += 1
                            continue
                        split = "heldout_learner"
                    if taken[split] >= room[split]:
                        continue
                    taken[split] += 1
                if not block:
                    t["learner"] = {"id": "not_shown"}
                seen.add(case)
                t = _normalize_build_sheet(t, split=split)
                ok, why = validate_task_provenance(t)
                if not ok:
                    raise ValueError(f"{t['id']}: {why}")
                tasks.append(t)
            if taken["train"] < room["train"] and want:
                short[f"{area}/{'+'.join(sorted({t['job'] for t in cand if t['origin'] != 'handwritten'}))[:60]}"] = room["train"] - taken["train"]

    rng.shuffle(tasks)
    leaks = find_leaks(tasks)
    if leaks:
        raise AssertionError(f"splits share cases: {leaks[:3]}")
    train = [t for t in tasks if t["split"] == "train"]

    def count(key: str, rows: list[dict[str, Any]]) -> dict[str, int]:
        return dict(sorted(collections.Counter(t[key] for t in rows).items()))

    report = {
        "total_tasks": len(tasks),
        "by_split": count("split", tasks),
        "by_origin": count("origin", tasks),
        "train_rewarded_by_code": sum(not needs_judge(t) for t in train),
        "train_needs_calibrated_judge": sum(needs_judge(t) for t in train),
        "train_by_area": count("area", train),
        "train_by_job": count("job", train),
        "train_by_subject": count("subject", train),
        "train_by_learner": dict(collections.Counter(t["learner"]["id"] for t in train)),
        "dropped": dict(dropped),
        "short_of_target": short,
        "books": len({t["source"]["book_id"] for t in tasks if t["origin"] == "book"}),
        "heldout_subject": heldout_subject,
        "heldout_learner": heldout_learner,
        "balance_audit_train": audit_balance_rules(train),
    }
    return tasks, report


def find_leaks(tasks: list[dict[str, Any]]) -> list[str]:
    """Cases that appear in more than one split: same prompt without the learner, same book, or same rule."""
    where: dict[str, set[str]] = collections.defaultdict(set)
    for t in tasks:
        block = LearnerProfile.block_of(t["prompt"])
        where["case:" + hashlib.sha256((t["prompt"].replace(block, "") if block else t["prompt"]).encode()).hexdigest()].add(t["split"])
        if t["origin"] != "handwritten":
            key = f"book:{t['source']['book_id']}" if t["origin"] == "book" else f"rule:{t['group']}"
            where[key].add("train" if t["split"] == "train" else "unseen")
    return [k for k, v in where.items() if "train" in v and len(v) > 1]


def build_wide_probe_tasks(passages: list[Passage], *, per_area: int = 20, seed: int = 101) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A small first look: `per_area` tasks from each area, half rewarded by code and half needing the judge."""
    pool, _ = build_tasks_from_passages(passages, target_count=per_area * 24, seed=seed, run_code_sandbox=False)
    out: list[dict[str, Any]] = []
    for area in DEFAULT_AREA_SHARES:
        rows = [t for t in pool if t["area"] == area and t["origin"] != "handwritten"]
        exact = [t for t in rows if not needs_judge(t)]
        gated = [t for t in rows if needs_judge(t)]
        k = min(len(exact), per_area // 2)
        out += exact[:k] + gated[:per_area - k]
    for t in out:
        t["split"] = "probe"
    return out, {
        "mode": "wide_probe",
        "total_tasks": len(out),
        "per_area_target": per_area,
        "by_area": dict(collections.Counter(t["area"] for t in out)),
        "by_subject": dict(collections.Counter(t["subject"] for t in out)),
        "by_learner": dict(collections.Counter(t["learner"]["id"] for t in out)),
        "rewarded_by_code": sum(not needs_judge(t) for t in out),
    }


def build_tasks_file(
    *,
    sources_dir: str | Path,
    out_path: str | Path,
    target_count: int = 2000,
    seed: int = 42,
    heldout_subject: str = "biology",
    heldout_learner: str = "class_8",
    report_path: str | Path | None = None,
    run_code_sandbox: bool = True,
    probe_mode: bool = False,
    probe_per_area: int = 20,
) -> dict[str, Any]:
    passages = load_passages_from_sources(sources_dir)
    if not passages:
        raise RuntimeError(f"No GREEN open-source passages found under {sources_dir}")
    if probe_mode:
        tasks, report = build_wide_probe_tasks(passages, per_area=probe_per_area, seed=seed)
    else:
        tasks, report = build_tasks_from_passages(
            passages,
            target_count=target_count,
            seed=seed,
            heldout_subject=heldout_subject,
            heldout_learner=heldout_learner,
            run_code_sandbox=run_code_sandbox,
        )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    if report_path:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
