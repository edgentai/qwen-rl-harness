"""Splits that never share a case: whole books, and whole rules for tasks made by code."""

from __future__ import annotations

import collections
import hashlib
from typing import Iterable


def _h(s: str) -> float:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def assign_split(*, book_id: str, subject: str, heldout_subject: str = "biology", val_ratio: float = 0.12, test_ratio: float = 0.13) -> str:
    """The split of a book. One full subject is kept out of training."""
    if heldout_subject and subject.strip().lower() == heldout_subject.strip().lower():
        return "heldout_subject"
    h = _h(book_id)
    return "test" if h < test_ratio else "val" if h < test_ratio + val_ratio else "train"


def split_groups(groups: Iterable[str]) -> dict[str, str]:
    """`kind:rule` -> split. Of each kind, about 1 rule in 8 (at least one) goes to test and to val."""
    kinds: dict[str, list[str]] = collections.defaultdict(list)
    for g in groups:
        kinds[g.split(":")[0]].append(g)
    out: dict[str, str] = {}
    for members in kinds.values():
        members.sort(key=_h)
        k = max(1, round(len(members) / 8)) if len(members) >= 3 else 0
        out.update({g: "test" if i < k else "val" if i < 2 * k else "train" for i, g in enumerate(members)})
    return out
