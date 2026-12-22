"""Studio editing job family (Section 12.1 & 3.1):
- rewrite (long faithful rewrite within strict word bounds — top early RL target!)
- surgical_edit (change ONLY the named sentence/phrase; rest must stay byte-identical)
- chapter_check (find planted chapter problems with zero false alarms)
"""

from __future__ import annotations

import random
import re
from typing import Any

from qwen_rl.generator.clean import Passage
from qwen_rl.generator.learners import LearnerProfile
from qwen_rl.rewards.fidelity import prose_word_count

_REWRITE_VARIANTS = [
    (
        "Rewrite the passage below for the learner described. Keep every factual claim, formula, code block, "
        "and numerical value intact. Stay strictly between {lo} and {hi} prose words. {extra_rule}\n\n"
        "Return only the rewritten Markdown passage.\n\n"
        "## Learner\n{learner}\n\n<passage>\n{passage}\n</passage>"
    ),
    (
        "Adapt this textbook section to fit the target reader below. You must keep prose length in [{lo}, {hi}] words "
        "and preserve all formulas, numbers, and code listings verbatim. {extra_rule}\n\n"
        "Output Markdown only (no preamble).\n\n"
        "### Target reader\n{learner}\n\n<passage>\n{passage}\n</passage>"
    ),
]


def _sentences(text: str) -> list[str]:
    plain = re.sub(r"```.*?```", "", text, flags=re.S)
    out = []
    for para in re.split(r"\n\s*\n", plain):
        para = para.strip()
        if not para or para.startswith("#") or para.startswith("$$") or para.startswith("|"):
            continue
        for s in re.split(r"(?<=[.!?])\s+", para):
            s = s.strip()
            if 40 <= len(s) <= 220 and "$" not in s and "`" not in s:
                out.append(s)
    return out


def generate_studio_editing_tasks(
    passages: list[Passage],
    learners: list[LearnerProfile],
    rng: random.Random,
    *,
    limit: int = 400,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    if not passages:
        return tasks

    # Group passages by book to also form chapter-length (long) rewrites
    by_book: dict[str, list[Passage]] = {}
    for p in passages:
        by_book.setdefault(p.source.book_id, []).append(p)

    # 1. Long faithful rewrites (prioritise 400..2400 word windows; Section 3.1 top RL target)
    long_candidates: list[tuple[Passage, str]] = []
    for book_id, plist in by_book.items():
        plist_sorted = sorted(plist, key=lambda x: x.section_index)
        buf: list[Passage] = []
        wsum = 0
        for p in plist_sorted:
            pw = prose_word_count(p.text)
            if wsum + pw > 2400 and wsum >= 500:
                long_candidates.append((buf[0], "\n\n".join(x.text for x in buf)))
                buf, wsum = [], 0
            buf.append(p)
            wsum += pw
        if buf and wsum >= 120:
            long_candidates.append((buf[0], "\n\n".join(x.text for x in buf)))

    rng.shuffle(long_candidates)
    rewrite_cap = int(limit * 0.50)
    for rep, combined in long_candidates:
        if len(tasks) >= rewrite_cap:
            break
        n = prose_word_count(combined)
        if n < 100:
            continue
        learner = rng.choice(learners)
        no_analogies = learner.id in ("phd_student", "practitioner")
        lo = max(50, int(n * 0.55))
        hi = max(lo + 30, int(n * 0.85))
        extra = "Drop analogies and motivational fluff; state things directly." if no_analogies else "Keep explanations clear and direct."
        tmpl = rng.choice(_REWRITE_VARIANTS)
        prompt = tmpl.format(lo=lo, hi=hi, extra_rule=extra, learner=learner.prompt_block(), passage=combined)
        tasks.append({
            "family": "rewrite",
            "job": "long_rewrite" if n >= 800 else "faithful_rewrite",
            "source": rep.source.to_dict(),
            "subject": rep.source.subject,
            "learner": learner.to_dict(),
            "prompt": prompt,
            "files": {},
            "tools": [],
            "hidden": {
                "source_text": combined,
                "lo": lo,
                "hi": hi,
                "forbid_analogies": no_analogies,
            },
            "rubric": [
                f"Prose word count inside [{lo}, {hi}]",
                "Zero lost formulas, code blocks, or numerical values",
                "Matched to the learner's level and preference",
            ],
            "feedback_rules": ["over_length_limit", "under_length_limit", "lost_book_content", "unwanted_analogy"],
        })

    # 2. Surgical edits (exact target change; rest of passage must remain verbatim)
    shuffled = list(passages)
    rng.shuffle(shuffled)
    surgical_cap = int(limit * 0.30)
    surgical_added = 0
    for p in shuffled:
        if surgical_added >= surgical_cap or len(tasks) >= limit:
            break
        sents = _sentences(p.text)
        if len(sents) < 3:
            continue
        target = rng.choice(sents)
        if p.text.count(target) != 1:
            continue
        op = rng.choice(["replace_note", "delete_sentence", "insert_after"])
        if op == "replace_note":
            marker = "(Note: check assumptions before applying this in practice.)"
            expected = p.text.replace(target, f"{target} {marker}", 1)
            instr = f"Append the exact note `{marker}` right at the end of this sentence:\n> {target}\nLeave every other character of the passage completely unchanged."
        elif op == "delete_sentence":
            expected = p.text.replace(target, "", 1)
            instr = f"Delete ONLY this exact sentence:\n> {target}\nLeave every other sentence, heading, formula, and code block completely unchanged."
        else:
            inserted = "Key check: verify units and dimensions before moving to the next step."
            expected = p.text.replace(target, f"{target}\n\n{inserted}", 1)
            instr = f"Insert a new paragraph containing the exact sentence `{inserted}` immediately after this sentence:\n> {target}\nDo not modify any other text."

        learner = rng.choice(learners)
        prompt = (
            "You are performing a surgical edit on a textbook passage.\n"
            f"Instruction: {instr}\n\n"
            "Return ONLY the edited passage in Markdown with no commentary.\n\n"
            f"<passage>\n{p.text}\n</passage>"
        )
        tasks.append({
            "family": "surgical_edit",
            "job": f"surgical_{op}",
            "source": p.source.to_dict(),
            "subject": p.source.subject,
            "learner": learner.to_dict(),
            "prompt": prompt,
            "files": {},
            "tools": [],
            "hidden": {
                "original": p.text,
                "target": target,
                "expected": expected,
                "op": op,
                "expected_fragment": marker if op == "replace_note" else (inserted if op == "insert_after" else ""),
            },
            "rubric": ["Exact requested change applied", "All untouched text preserved verbatim"],
            "feedback_rules": ["changed_untouched_text", "missed_requested_edit"],
        })
        surgical_added += 1

    # 3. Chapter check (detect planted structural/content defects without false alarms)
    for p in shuffled:
        if len(tasks) >= limit:
            break
        learner = rng.choice(learners)
        body = p.text
        defects: list[str] = []
        roll = rng.random()
        if roll < 0.25:
            # Clean chapter — zero defects
            pass
        else:
            if rng.random() < 0.6:
                body = body + "\n\n... (rest of section unchanged)\n"
                defects.append("placeholder_text")
            if rng.random() < 0.6:
                body = body + "\n\n```python\nx = 1 + 2\n"
                defects.append("unclosed_code_fence")
            if rng.random() < 0.5:
                body = "# Chapter 99: Next Chapter\n\n" + body
                defects.append("stray_chapter_heading")
            if not defects:
                body = body + "\n\nSee [g14-prose-b2] for the table.\n"
                defects.append("leaked_internal_id")

        prompt = (
            "Check this chapter draft for structural defects. Possible defect codes:\n"
            "- `placeholder_text`: ellipsis or '(unchanged)' placeholders outside code\n"
            "- `unclosed_code_fence`: a Markdown code fence that is never closed\n"
            "- `stray_chapter_heading`: a misplaced `# Chapter ...` heading\n"
            "- `leaked_internal_id`: internal section id like `[g14-prose-b2]` shown to the student\n\n"
            'Return JSON only: {"defects": ["<code>", ...]} (empty list if clean).\n\n'
            f"<chapter>\n{body}\n</chapter>"
        )
        tasks.append({
            "family": "chapter_check",
            "job": "chapter_check",
            "source": p.source.to_dict(),
            "subject": p.source.subject,
            "learner": learner.to_dict(),
            "prompt": prompt,
            "files": {},
            "tools": [],
            "hidden": {"defects": sorted(set(defects))},
            "rubric": ["Exact set of planted defects found with zero false positives"],
            "feedback_rules": ["missed_defect", "false_alarm"],
        })

    return tasks[:limit]
