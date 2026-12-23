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
import itertools
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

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
    COMPUTED_GROUPS,
    generate_computed_widget_tasks,
    generate_html_structure_tasks,
    generate_manim_dot_tasks,
    generate_quote_tasks,
    generate_wrong_line_tasks,
)
from qwen_rl.generator.jobs.from_passages import exact_passage_tasks, teaching_tasks
from qwen_rl.generator.jobs.from_problems import EXACT_FORMS, GATED_FORMS, problem_tasks
from qwen_rl.generator.learners import GRAD_PLUS_STAGE_IDS, SCHOOL_STAGE_IDS, LearnerProfile, learner_for
from qwen_rl.generator.problems import RULES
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
    t["id"] = f"{t['area']}-{t['job']}-{hashlib.sha256(t['prompt'].encode()).hexdigest()[:14]}"
    t["difficulty"] = {"base_pass_rate": None, "attempts": 0, "median_tokens": None}
    t["split"] = split
    return t


def audit_balance_rules(tasks: list[dict[str, Any]], *, heldout_subject: str = "biology") -> dict[str, Any]:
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

    missing_canonical_subjects = [s for s in CANONICAL_SUBJECTS if by_subj.get(s, 0) == 0 and s != heldout_subject]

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
_PATIENCE = 15  # rounds in a row with almost nothing new, after which a part is taken to have run out


def _grams(text: str) -> set[int]:
    w = text.split()
    return {hash(tuple(w[i:i + _GRAM])) for i in range(len(w) - _GRAM + 1)}


def _label_origin(tasks: list[dict[str, Any]], passages: list[Passage]) -> None:
    """A task is from a book only if its prompt really contains text of the book it names."""
    text: dict[tuple[str, str], list[Passage]] = collections.defaultdict(list)
    for p in passages:
        text[p.source.book_id, p.source.passage_ref].append(p)

    def quoted(t: dict[str, Any]) -> bool:
        found = text.get((str(t["source"].get("book_id")), str(t["source"].get("passage"))), [])
        mine = _grams(t["prompt"]) if found else set()
        return any(len(mine & _grams(p.text)) >= 8 for p in found)

    for t in tasks:
        if t.get("origin"):
            continue
        real = t["job"] in _BOOK_JOBS or quoted(t)
        t["origin"] = "book" if real else "handwritten"
        if not real:
            t["source"] = dict(HANDWRITTEN_SOURCE)


class _Shelf:
    """Hands out passages: subjects in turn, and within a subject its books in turn. Starts again at the end."""

    def __init__(self, passages: list[Passage], rng: random.Random):
        tree: dict[str, dict[str, list[Passage]]] = collections.defaultdict(lambda: collections.defaultdict(list))
        for p in passages:
            tree[p.canonical_subject][p.source.book_id].append(p)
        self.by_book = {b: ps for books in tree.values() for b, ps in books.items()}
        self.lines: dict[str, list[Passage]] = {}
        for subject, books in sorted(tree.items()):
            lists = [rng.sample(b, len(b)) for b in books.values()]
            rng.shuffle(lists)
            self.lines[subject] = [b[i] for i in range(max(map(len, lists))) for b in lists if i < len(b)]
        self.at: collections.Counter = collections.Counter()

    def take(self, who: str, n_per_subject: int, subjects: int | None = None) -> dict[str, list[Passage]]:
        """`n_per_subject` passages of every subject, or of the next `subjects` subjects."""
        names = list(self.lines)
        if subjects and subjects < len(names):
            start = self.at[who]
            self.at[who] += subjects
            names = [names[(start + i) % len(names)] for i in range(subjects)]
        out = {}
        for subject in names:
            line = self.lines[subject]
            start = self.at[who, subject]
            out[subject] = [line[(start + i) % len(line)] for i in range(min(n_per_subject, len(line)))]
            self.at[who, subject] += len(out[subject])
        return out


Maker = Callable[[int], "tuple[list[dict[str, Any]], list[Passage]]"]


@dataclass
class _Part:
    """One way of making tasks. `share` is its part of the area."""
    name: str
    area: str
    share: float
    make: Maker
    want: int = 0
    got: int = 0           # training tasks accepted
    dry: int = 0           # rounds in a row that gave almost nothing new
    taken: collections.Counter = field(default_factory=collections.Counter)


def _parts(shelf: _Shelf, rng: random.Random, run_code: bool) -> list[_Part]:
    def old(generate: Callable[..., list[dict[str, Any]]], look: int, **kw: Any) -> Maker:
        """The first generation of jobs. They pick any learner given to them, so each subject gets its own.

        They go through their jobs in a fixed order, so each call has to ask for a full round of them.
        """
        def make(n: int) -> tuple[list[dict[str, Any]], list[Passage]]:
            each = max(48, -(-n // len(shelf.lines)))
            out, used = [], []
            for subject, ps in shelf.take(generate.__name__, each * look, max(2, -(-n // each))).items():
                learners = [learner_for(subject, p.source.level, rng) for p in ps[:12]]
                out += generate(ps, learners, rng, limit=each, **kw)
                used += ps
            return out, used
        return make

    def passages(who: str, generate: Callable[[list[Passage], int], list[dict[str, Any]]], look: int) -> Maker:
        def make(n: int) -> tuple[list[dict[str, Any]], list[Passage]]:
            each = max(1, -(-n // len(shelf.lines)))
            return [t for ps in shelf.take(who, each * look).values() for t in generate(ps, each)], []
        return make

    def teach(area: str) -> Maker:
        return passages(f"teach {area}", lambda ps, n: teaching_tasks(ps, rng, area=area, limit=n), 2)

    def exact(area: str, look: int) -> Maker:
        return passages(f"exact {area}", lambda ps, n: exact_passage_tasks(ps, shelf.by_book, rng, area=area, limit=n), look)

    def problems(forms: dict[str, Any]) -> Maker:
        return lambda n: (problem_tasks(forms, rng, limit=n), [])

    def rules(generate: Callable[..., list[dict[str, Any]]], subject: str) -> Maker:
        return lambda n: (generate([learner_for(subject, "undergraduate", rng) for _ in range(40)], rng, limit=n), [])

    return [
        _Part("teach a passage", "explanation", 0.66, teach("explanation")),
        _Part("explanation jobs", "explanation", 0.12, old(generate_explanation_tasks, 1)),
        _Part("teach a problem", "explanation", 0.22, problems(GATED_FORMS["explanation"])),
        _Part("text to HTML", "html_narration", 0.22, old(generate_html_structure_tasks, 6)),
        _Part("repair HTML", "html_narration", 0.18, exact("html_narration", 4)),
        _Part("say a formula", "html_narration", 0.20, problems(EXACT_FORMS["html_narration"])),
        _Part("speak a passage", "html_narration", 0.24, teach("html_narration")),
        _Part("narration jobs", "html_narration", 0.04, old(generate_narration_tasks, 2)),
        _Part("answer in a call", "html_narration", 0.12, problems(GATED_FORMS["html_narration"])),
        _Part("widgets from problems", "widgets", 0.60, problems(EXACT_FORMS["widgets"])),
        _Part("widgets from functions", "widgets", 0.12, rules(generate_computed_widget_tasks, "programming_algorithms")),
        _Part("plan a widget", "widgets", 0.28, teach("widgets")),
        _Part("animate a problem", "films", 0.45, problems(EXACT_FORMS["films"])),
        _Part("animate a curve", "films", 0.05, rules(generate_manim_dot_tasks, "calculus_analysis")),
        _Part("plan a film", "films", 0.42, teach("films")),
        _Part("film jobs", "films", 0.08, old(generate_film_tasks, 2)),
        _Part("problems at the board", "whiteboard", 0.52, problems(EXACT_FORMS["whiteboard"])),
        _Part("timeline at the board", "whiteboard", 0.05, exact("whiteboard", 12)),
        _Part("passage at the board", "whiteboard", 0.38, teach("whiteboard")),
        _Part("board jobs", "whiteboard", 0.05, old(generate_whiteboard_tasks, 2)),
        _Part("solve problems", "studio_core_joined", 0.36, problems(EXACT_FORMS["studio_core_joined"])),
        _Part("find the wrong line", "studio_core_joined", 0.04, rules(generate_wrong_line_tasks, "arithmetic_school_maths")),
        _Part("quote a book", "studio_core_joined", 0.14, old(generate_quote_tasks, 3)),
        _Part("order of a book", "studio_core_joined", 0.18, exact("studio_core_joined", 8)),
        _Part("mistakes and code", "studio_core_joined", 0.10, old(generate_core_skill_tasks, 40, run_code_sandbox=run_code)),
        _Part("edit a lesson", "studio_core_joined", 0.07, old(generate_studio_editing_tasks, 2)),
        _Part("plan a lesson", "studio_core_joined", 0.05, old(generate_studio_planning_tasks, 2)),
        _Part("chat about a lesson", "studio_core_joined", 0.06, old(generate_teaching_chat_tasks, 2)),
    ]


class TaskBuilder:
    """Makes tasks round by round, so that lakhs of them never sit in memory.

    A new case is a new prompt with the learner left out: the same question for another learner is a
    repetition. No subject may fill more than a tenth of the training tasks, no book more than 3 percent,
    and no rule more than `per_rule` tasks of one job.
    """

    def __init__(self, passages: list[Passage], *, target_count: int, seed: int = 42, heldout_subject: str = "biology", heldout_learner: str = "class_8",
                 run_code_sandbox: bool = True, area_shares: dict[str, float] | None = None, per_rule: int = 200):
        self.passages, self.target, self.seed, self.per_rule = passages, target_count, seed, per_rule
        self.rng = random.Random(seed)
        self.held_subject = normalize_subject(heldout_subject) if heldout_subject else ""
        self.held_learner = heldout_learner
        shares = area_shares or DEFAULT_AREA_SHARES
        total = sum(shares.values()) or 1.0
        self.shelf = _Shelf(passages, self.rng)
        self.parts = _parts(self.shelf, self.rng, run_code_sandbox)
        for p in self.parts:
            p.want = max(2, round(target_count * shares.get(p.area, 0.0) / total * p.share))
        subject_of = {f"prob:{r.name}": r.subject for r in RULES.values()}
        free = [g for g in [*subject_of, *COMPUTED_GROUPS] if subject_of.get(g) != self.held_subject or not self.held_subject]
        self.groups = {**split_groups(free), **{g: "heldout_subject" for g, s in subject_of.items() if s == self.held_subject}}
        self.seen: set[bytes] = set()
        self.dropped: collections.Counter = collections.Counter()
        self.per_group: collections.Counter = collections.Counter()
        self.per_subject: collections.Counter = collections.Counter()
        self.per_book: collections.Counter = collections.Counter()
        train = target_count * SPLIT_SHARES["train"]
        self.most_per_subject = max(3, int(train * 0.095))
        self.most_per_book = max(2, int(train * 0.028))

    def _accept(self, part: _Part, t: dict[str, Any]) -> dict[str, Any] | None:
        t["subject"] = normalize_subject(str(t.get("subject") or t["source"].get("subject") or "general"))
        if t["origin"] == "handwritten" or t["job"] in _SAME_ANSWER_JOBS:  # fixed cases are added once, by handwritten()
            return None
        block = LearnerProfile.block_of(t["prompt"])
        case = hashlib.blake2b((t["prompt"].replace(block, "") if block else t["prompt"]).encode(), digest_size=16).digest()
        if case in self.seen:
            self.dropped["repeated case"] += 1
            return None
        learner = t.get("learner") or {}
        split = self.groups[t["group"]] if t["origin"] == "computed" else assign_split(
            book_id=str(t["source"]["book_id"]), subject=t["subject"], heldout_subject=self.held_subject)
        if block and learner.get("id") == self.held_learner:
            if split == "train":  # its book or rule is trained on, so it would not be a clean test
                self.dropped["held-out learner on a training book"] += 1
                return None
            split = "heldout_learner"
        if part.taken[split] >= max(1, round(part.want * SPLIT_SHARES[split])):
            return None
        source = t["group"] if t["origin"] == "computed" else t["source"]["book_id"]
        if split == "train":
            if t["origin"] == "computed" and self.per_group[source, t["job"]] >= self.per_rule:
                self.dropped["enough of this rule"] += 1
                return None
            if self.per_subject[t["subject"]] >= self.most_per_subject or (t["origin"] == "book" and self.per_book[source] >= self.most_per_book):
                self.dropped["subject or book is full"] += 1
                return None
            self.per_group[source, t["job"]] += 1
            self.per_subject[t["subject"]] += 1
            self.per_book[source] += t["origin"] == "book"
            part.got += 1
        self.seen.add(case)
        part.taken[split] += 1
        if not block:
            t["learner"] = {"id": "not_shown"}
        t = _normalize_build_sheet(t, split=split)
        ok, why = validate_task_provenance(t)
        if not ok:
            raise ValueError(f"{t['id']}: {why}")
        return t

    def _open(self, part: _Part) -> bool:
        return part.dry < _PATIENCE and part.got < round(part.want * SPLIT_SHARES["train"])

    def rounds(self, chunk: int = 6000) -> Iterator[list[dict[str, Any]]]:
        """Lists of accepted tasks, until every part has what it wants or has nothing new left."""
        for attempt in range(2):
            while any(self._open(p) for p in self.parts):
                out: list[dict[str, Any]] = []
                for part in self.parts:
                    if not self._open(part):
                        continue
                    left = part.want - sum(part.taken.values())
                    n = max(40, min(int(left * 1.4) + 20, max(200, int(chunk * part.want / max(self.target, 1)))))
                    made, used = part.make(n)
                    _label_origin(made, used)
                    before = part.got
                    out += [x for t in made if (x := self._accept(part, t))]
                    part.dry = part.dry + 1 if part.got - before < 0.03 * min(n, max(len(made), 1)) or not made else 0
                self.rng.shuffle(out)
                yield out
            if attempt == 0:  # give what is missing to the parts of the same area that can still make more
                for area in DEFAULT_AREA_SHARES:
                    mine = [p for p in self.parts if p.area == area]
                    missing = sum(p.want - round(p.got / SPLIT_SHARES["train"]) for p in mine if p.dry >= _PATIENCE)
                    able = [p for p in mine if p.dry < _PATIENCE]
                    for p in able:
                        p.want += max(0, round(missing * p.share / sum(q.share for q in able)))

    def handwritten(self) -> list[dict[str, Any]]:
        """Every fixed case typed into this repo, once. They never train."""
        rng = random.Random(self.seed + 1)
        ps = [p for line in self.shelf.lines.values() for p in line[:12]]
        rng.shuffle(ps)
        learners = [learner_for(p.canonical_subject, p.source.level, rng) for p in ps[:60]]
        made = (generate_all_domains_tasks(learners, rng, limit=80) + generate_widget_tasks(ps, learners, rng, limit=60)
                + generate_ai_tutor_live_tasks(ps, learners, rng, limit=40) + generate_derivation_tasks(ps, learners, rng, limit=60)
                + generate_joined_tasks(ps, learners, rng, limit=30) + generate_narration_tasks(ps, learners, rng, limit=120)
                + generate_explanation_tasks(ps, learners, rng, limit=200) + generate_film_tasks(ps, learners, rng, limit=80)
                + generate_whiteboard_tasks(ps, learners, rng, limit=80))
        _label_origin(made, ps)
        out, seen = [], set()
        for t in made:
            block = LearnerProfile.block_of(t["prompt"])
            case = t["prompt"].replace(block, "") if block else t["prompt"]
            if t["origin"] == "handwritten" and t["job"] not in _SAME_ANSWER_JOBS and case not in seen:
                seen.add(case)
                out.append(_normalize_build_sheet(t, split="handwritten"))
        return out


class _Tally:
    """Counts for the report, kept while the tasks go to disk."""

    def __init__(self) -> None:
        self.n: collections.Counter = collections.Counter()
        self.light: list[dict[str, Any]] = []
        self.where: dict[str, set[str]] = collections.defaultdict(set)
        self.leaks: list[str] = []
        self.words = 0

    def add(self, t: dict[str, Any]) -> None:
        self.words += len(t["prompt"].split())
        lr = t["learner"]
        self.light.append({"split": t["split"], "origin": t["origin"], "area": t["area"], "job": t["job"], "subject": t["subject"], "has_formula": t.get("has_formula", True),
                           "source": {"book_id": t["source"]["book_id"]}, "learner": {"id": lr["id"], "persona": lr.get("persona", lr["id"])}, "group": t.get("group", "")})
        if t["origin"] != "handwritten":
            key = f"book:{t['source']['book_id']}" if t["origin"] == "book" else f"rule:{t['group']}"
            self.where[key].add("train" if t["split"] == "train" else "unseen")

    def report(self, builder: TaskBuilder) -> dict[str, Any]:
        rows = self.light
        train = [t for t in rows if t["split"] == "train"]

        def count(key: str, rs: list[dict[str, Any]]) -> dict[str, int]:
            return dict(sorted(collections.Counter(t[key] for t in rs).items()))

        return {
            "asked_for": builder.target,
            "total_tasks": len(rows),
            "by_split": count("split", rows),
            "by_origin": count("origin", rows),
            "train_rewarded_by_code": sum(not needs_judge(t) for t in train),
            "train_needs_calibrated_judge": sum(needs_judge(t) for t in train),
            "train_by_area": count("area", train),
            "train_by_job": count("job", train),
            "train_by_subject": count("subject", train),
            "train_by_learner": dict(collections.Counter(t["learner"]["id"] for t in train)),
            "personas_in_train": len({t["learner"]["persona"] for t in train}),
            "jobs": len({t["job"] for t in rows}),
            "books": len({t["source"]["book_id"] for t in rows if t["origin"] == "book"}),
            "passages": len(builder.passages),
            "rules": len({t["group"] for t in rows if t["origin"] == "computed"}),
            "prompt_words": self.words,
            "dropped": dict(builder.dropped),
            "parts": {p.name: {"wanted_for_training": round(p.want * SPLIT_SHARES["train"]), "made": p.got, "ran_out": p.dry >= _PATIENCE} for p in builder.parts},
            "heldout_subject": builder.held_subject,
            "heldout_learner": builder.held_learner,
            "balance_audit_train": audit_balance_rules(train),
        }

    def shared(self) -> list[str]:
        return [k for k, v in self.where.items() if len(v) > 1]


def build_tasks_from_passages(passages: list[Passage], *, target_count: int = 2000, **options: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """All tasks in memory, for small sets and tests."""
    builder = TaskBuilder(passages, target_count=target_count, **options)
    tasks = [t for r in builder.rounds() for t in r] + builder.handwritten()
    leaks = find_leaks(tasks)
    if leaks:
        raise AssertionError(f"splits share cases: {leaks[:3]}")
    tally = _Tally()
    for t in tasks:
        tally.add(t)
    random.Random(builder.seed).shuffle(tasks)
    return tasks, tally.report(builder)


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
    sources_dir: str | Path | list[str],
    out_path: str | Path,
    target_count: int = 2000,
    seed: int = 42,
    heldout_subject: str = "biology",
    heldout_learner: str = "class_8",
    report_path: str | Path | None = None,
    run_code_sandbox: bool = True,
    probe_mode: bool = False,
    probe_per_area: int = 20,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Build a task file of any size. Tasks go to disk as they are made."""
    dirs = [sources_dir] if isinstance(sources_dir, (str, Path)) else list(sources_dir)
    passages = [p for d in dirs for p in load_passages_from_sources(d)]
    if not passages:
        raise RuntimeError(f"No GREEN open-source passages found under {sources_dir}")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + ".part")
    with part.open("w", encoding="utf-8") as f:
        def write(rows: list[dict[str, Any]]) -> None:
            f.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in rows)

        if probe_mode:
            tasks, report = build_wide_probe_tasks(passages, per_area=probe_per_area, seed=seed)
            write(tasks)
        else:
            builder = TaskBuilder(passages, target_count=target_count, seed=seed, heldout_subject=heldout_subject, heldout_learner=heldout_learner, run_code_sandbox=run_code_sandbox)
            tally = _Tally()
            for rows in itertools.chain(builder.rounds(), [builder.handwritten()]):
                write(rows)
                for t in rows:
                    tally.add(t)
                if progress:
                    progress(f"{len(tally.light)} tasks")
            if tally.shared():
                raise AssertionError(f"splits share a book or rule: {tally.shared()[:3]}")
            report = tally.report(builder)
    part.replace(out)
    if report_path:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
