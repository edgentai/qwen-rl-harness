"""Licence and data-provenance enforcement (Section 10 of RL_FINETUNING_GUIDE.md).

Hard rules enforced in code so disallowed sources can never enter training:
1. Only GREEN licences: Public Domain, CC0, CC BY (any version), MIT, BSD, Apache.
2. Blocked licences: CC BY-SA / Share-Alike / GFDL (excluded from pilot), NC, ND,
   All Rights Reserved, default arXiv distribution licence, OpenStax, CK-12, NCERT.
3. Blocked folders / origins: `mentor/` (not cleared), `scaling-book` (on hold),
   `pilot.jsonl` / `pilot-v1.jsonl` (measurement only), student transcripts,
   and any text authored or scored by Claude or Gemini.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BLOCKED_LICENCE_PATTERNS = [
    re.compile(r"\bnc\b|non[- ]?commercial", re.I),
    re.compile(r"\bnd\b|no[- ]?deriv", re.I),
    re.compile(r"\bsa\b|share[- ]?alike|by-sa|gfdl|gpl|agpl", re.I),
    re.compile(r"all rights reserved|copyrighted|on hold|not cleared|default copyright", re.I),
    re.compile(r"arxiv.*non-exclusive|non-exclusive distribution", re.I),
    re.compile(r"openstax|ck-12|ncert|no[- ]?ai|llm[- ]?training ban", re.I),
]

ALLOWED_LICENCE_PATTERNS = [
    re.compile(r"\bpublic\s+domain\b|\bpd\b", re.I),
    re.compile(r"\bcc0\b|publicdomain/zero", re.I),
    re.compile(r"\bcc[\s-]*by(?:\s*\d(?:\.\d)?)?(?!\s*-?(?:nc|nd|sa))\b", re.I),
    re.compile(r"creativecommons\.org/licenses/by/\d", re.I),
    re.compile(r"\bmit\b", re.I),
    re.compile(r"\bbsd\b", re.I),
    re.compile(r"\bapache(?:\s*[- ]?2(?:\.0)?)?\b", re.I),
]

BLOCKED_PATH_PARTS = frozenset({
    "mentor",
    "scaling-book",
    "scaling_book",
    "learners",
    "students",
    "cohorts",
    "sessions",
    "pilot.jsonl",
    "pilot-v1.jsonl",
})

BLOCKED_MODEL_ORIGINS = re.compile(r"\b(claude|anthropic|gemini|google\s+ai\s+draft|student\s+transcript)\b", re.I)


@dataclass(frozen=True)
class SourceProvenance:
    book_id: str
    title: str
    author: str
    url: str
    licence: str
    version: str
    subject: str
    level: str
    passage_ref: str = ""
    changed: bool = True
    year: str = ""          # when the text was first published, where we know it

    def to_dict(self) -> dict[str, Any]:
        return {
            "book_id": self.book_id,
            "title": self.title,
            "author": self.author,
            "url": self.url,
            "licence": self.licence,
            "version": self.version,
            "subject": self.subject,
            "level": self.level,
            "passage": self.passage_ref,
            "changed": self.changed,
            **({"year": self.year} if self.year else {}),
        }


def is_green_licence(licence: str) -> tuple[bool, str]:
    """Return (allowed, reason). Strictly enforces GREEN licences only."""
    lic = (licence or "").strip()
    if not lic:
        return False, "missing licence"
    for pat in BLOCKED_LICENCE_PATTERNS:
        if pat.search(lic):
            return False, f"disallowed licence clause matched ({pat.pattern}): {lic!r}"
    for pat in ALLOWED_LICENCE_PATTERNS:
        if pat.search(lic):
            return True, "ok"
    return False, f"unrecognised licence (not on GREEN allowlist): {lic!r}"


def is_allowed_source_path(path: str | Path) -> tuple[bool, str]:
    """Reject mentor/, scaling-book/, student data, and pilot measurement files."""
    parts = {p.lower() for p in Path(path).parts}
    bad = parts & BLOCKED_PATH_PARTS
    if bad:
        return False, f"blocked source path component(s): {sorted(bad)}"
    return True, "ok"


HANDWRITTEN_SOURCE = {
    "book_id": "handwritten", "title": "Fixed case typed into this repo", "author": "not recorded",
    "url": "qwen_rl/generator/jobs", "licence": "evaluation only", "version": "1", "subject": "general",
    "level": "any", "passage": "", "changed": False,
}


def validate_task_provenance(task: dict[str, Any]) -> tuple[bool, str]:
    """Gate every task before saving or loading for training."""
    if task.get("origin") == "handwritten":
        ok = task.get("split") in ("handwritten", "probe")
        return ok, "ok" if ok else "a handwritten case may only be used for evaluation"
    src = task.get("source")
    if not isinstance(src, dict):
        return False, "task missing source provenance dict"
    for req in ("title", "author", "url", "licence", "version"):
        if not str(src.get(req) or "").strip():
            return False, f"task source missing required field {req!r}"
    ok, why = is_green_licence(str(src["licence"]))
    if not ok:
        return False, why
    for field in ("title", "author", "url", "origin", "notes"):
        val = str(src.get(field) or "")
        if val and BLOCKED_MODEL_ORIGINS.search(val):
            return False, f"disallowed origin in source.{field}: {val!r}"
    book_id = str(src.get("book_id") or "")
    if book_id.lower() in BLOCKED_PATH_PARTS:
        return False, f"blocked book_id: {book_id!r}"
    return True, "ok"


def validate_open_model_id(model_id: str, *, role: str) -> tuple[bool, str]:
    """Ensure training judge / simulated student are open models, not Claude/Gemini/Qwen (for judge)."""
    mid = (model_id or "").strip().lower()
    if not mid:
        return False, f"{role} model_id is empty"
    if any(closed in mid for closed in ("claude", "anthropic", "gemini", "gpt-4", "gpt-5", "openai")):
        return False, f"{role} must be an open-weight model, got {model_id!r}"
    if role == "judge" and "qwen" in mid:
        return False, f"judge should be from a different model family than Qwen to reduce self-favouritism, got {model_id!r}"
    return True, "ok"
