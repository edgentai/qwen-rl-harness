"""Lakhs of tasks on disk, a small index in memory, and a choice of what to practise next.

The index holds a few words per task and where its line starts in the file. A task is read only when
its turn comes.

What to practise: a job the model always gets right, or never gets right, teaches it nothing. So each
job is drawn with weight 4p(1-p), where p is its running pass rate. This replaces measuring every task
with the base model first, which for lakhs of tasks would take longer than the training. No job is
ever dropped: it keeps a small weight, because the model changes.
"""

from __future__ import annotations

import collections
import json
import random
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from qwen_rl.provenance import validate_task_provenance

LEAST_WEIGHT = 0.08     # share of its normal turn that a job keeps when it teaches nothing at the moment
MEMORY = 0.8            # how slowly a running pass rate forgets
AREA_SHARES = {"explanation": 0.45, "html_narration": 0.10, "widgets": 0.125, "films": 0.10, "whiteboard": 0.125, "studio_core_joined": 0.10}


class TaskPool:
    def __init__(self, path: str | Path, rows: list[dict[str, Any]]):
        self.path = Path(path)
        self.rows = rows
        self._cells: dict[str, dict[str, list[dict[str, Any]]]] | None = None

    @classmethod
    def open(cls, path: str | Path, *, split: str | Iterable[str] | None = "train", allowed_families: list[str] | None = None) -> "TaskPool":
        """Read the file once. Every task's source is checked here, as when loading a small file."""
        splits = {split} if isinstance(split, str) else set(split) if split else None
        rows: list[dict[str, Any]] = []
        at = 0
        with Path(path).open("rb") as f:
            for line in f:
                start, at = at, at + len(line)
                if not line.strip():
                    continue
                t = json.loads(line)
                ok, why = validate_task_provenance(t)
                if not ok:
                    raise ValueError(f"Blocked task {t.get('id')} during load: {why}")
                if (splits and t["split"] not in splits) or (allowed_families and t["family"] not in allowed_families):
                    continue
                rows.append({"at": start, "id": t["id"], "job": t["job"], "family": t["family"], "area": t.get("area", ""), "subject": t.get("subject", ""), "split": t["split"],
                             "hidden": {"pre_quiz": True} if (t.get("hidden") or {}).get("pre_quiz") else {}})
        return cls(path, rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.read(self.rows))

    def only(self, rows: list[dict[str, Any]]) -> "TaskPool":
        return TaskPool(self.path, rows)

    def read(self, rows: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        with self.path.open("rb") as f:
            for r in rows:
                f.seek(r["at"])
                t = json.loads(f.readline())
                if t["id"] != r["id"]:
                    raise ValueError(f"{self.path} changed while it was in use")
                yield t

    def cells(self) -> dict[str, dict[str, list[dict[str, Any]]]]:
        """job -> subject -> tasks"""
        if self._cells is None:
            self._cells = collections.defaultdict(lambda: collections.defaultdict(list))
            for r in self.rows:
                self._cells[r["job"]][r["subject"]].append(r)
        return self._cells

    def spread(self, n: int, *, seed: int = 0) -> list[dict[str, Any]]:
        """The same n tasks every time: jobs in turn, and within a job subjects in turn."""
        rng = random.Random(seed)
        lines = []
        for _, by_subject in sorted(self.cells().items()):
            lists = [rng.sample(v, len(v)) if len(v) <= n else rng.sample(v, n) for _, v in sorted(by_subject.items())]
            rng.shuffle(lists)
            lines.append([x[i] for i in range(max(map(len, lists))) for x in lists if i < len(x)][:n])
        rng.shuffle(lines)
        picked = [x[i] for i in range(max(map(len, lines), default=0)) for x in lines if i < len(x)][:n]
        return list(self.read(picked))

    def sample(self, n: int, rng: random.Random, pass_rates: dict[str, float]) -> list[dict[str, Any]]:
        """n different tasks: an area by its share, a job by what it can still teach, a subject evenly."""
        cells = self.cells()
        area_of = {job: next(iter(subjects.values()))[0]["area"] for job, subjects in cells.items()}
        jobs_in = collections.Counter(area_of.values())
        jobs = sorted(cells)
        weights = [AREA_SHARES.get(area_of[j], 0.05) / jobs_in[area_of[j]] * teaching_value(pass_rates.get(j)) for j in jobs]
        picked: dict[str, dict[str, Any]] = {}
        tries = 0
        while len(picked) < min(n, len(self.rows)) and tries < 200 * n:
            tries += 1
            by_subject = cells[rng.choices(jobs, weights)[0]]
            r = rng.choice(by_subject[rng.choice(sorted(by_subject))])
            picked.setdefault(r["id"], r)
        return list(self.read(picked.values()))


def teaching_value(pass_rate: Optional[float]) -> float:
    """1 for a job passed half of the time or never tried, near 0 for one that is always passed or never."""
    p = 0.5 if pass_rate is None else min(max(pass_rate, 0.0), 1.0)
    return max(LEAST_WEIGHT, 4 * p * (1 - p))


def update_pass_rates(pass_rates: dict[str, float], attempts: Iterable[tuple[str, int]]) -> None:
    """`attempts` are (job, passed). Jobs not tried keep their rate."""
    by_job: dict[str, list[int]] = collections.defaultdict(list)
    for job, passed in attempts:
        by_job[job].append(passed)
    for job, ps in by_job.items():
        now = sum(ps) / len(ps)
        old = pass_rates.get(job, 0.5)
        pass_rates[job] = round(MEMORY * old + (1 - MEMORY) * now, 4)
