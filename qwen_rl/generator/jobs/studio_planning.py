"""Studio planning jobs (Section 12.1 & 3.3):
- toc: group sections into ordered chapters respecting prerequisites & size limits
- analysis_plan: plan one chapter with hidden checks (section coverage, valid pointers,
  structured word targets, recomputed arithmetic — fixing Section 3.3's too-easy plan check)
"""

from __future__ import annotations

import random
from typing import Any

from qwen_rl.generator.clean import Passage
from qwen_rl.generator.learners import LearnerProfile


def generate_studio_planning_tasks(
    passages: list[Passage],
    learners: list[LearnerProfile],
    rng: random.Random,
    *,
    limit: int = 260,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    if not passages:
        return tasks

    by_book: dict[str, list[Passage]] = {}
    for p in passages:
        by_book.setdefault(p.source.book_id, []).append(p)

    # 1. TOC grouping tasks
    toc_cap = int(limit * 0.45)
    for book_id, plist in sorted(by_book.items()):
        if len(tasks) >= toc_cap:
            break
        plist_sorted = sorted(plist, key=lambda x: x.section_index)
        if len(plist_sorted) < 4:
            continue
        # Sample contiguous windows of 6..12 sections
        win_size = min(len(plist_sorted), rng.randint(6, 12))
        for start in range(0, max(1, len(plist_sorted) - win_size + 1), max(1, win_size // 2)):
            if len(tasks) >= toc_cap:
                break
            window = plist_sorted[start:start + win_size]
            if len(window) < 4:
                continue
            learner = rng.choice(learners)
            sec_ids = [f"sec-{i}" for i in range(len(window))]
            # Require sec-0 before sec-2 (prerequisite constraint)
            prereq_pairs = [[sec_ids[0], sec_ids[min(2, len(sec_ids) - 1)]]]
            if len(sec_ids) >= 5:
                prereq_pairs.append([sec_ids[1], sec_ids[4]])

            listing = "\n".join(
                f"- {sid} ({p.words} words): {p.heading} — {p.text.splitlines()[0][:120]}"
                for sid, p in zip(sec_ids, window)
            )
            max_ch_words = max(1200, int(sum(p.words for p in window) * 0.6))
            prompt = (
                "You are designing the table of contents for a personalised course.\n"
                "Group every section below into logical chapters for this learner (or place unneeded sections "
                "explicitly in `dropped` with a reason). Never drop a section silently, and keep prerequisites "
                "in an earlier or same chapter as sections that depend on them.\n\n"
                f"## Learner\n{learner.prompt_block()}\n\n"
                f"## Prerequisite rules\n"
                + "\n".join(f"- `{a}` must come in the same chapter or earlier than `{b}`" for a, b in prereq_pairs)
                + f"\n- Keep each chapter at or below {max_ch_words} source words.\n\n"
                f"## Sections\n{listing}\n\n"
                "Return JSON only:\n"
                '{"chapters": [{"title": "...", "sections": ["sec-0", ...], "for_this_reader": "..."}], '
                '"dropped": [{"section_id": "...", "reason": "..."}]}'
            )
            tasks.append({
                "family": "toc",
                "job": "toc_grouping",
                "source": window[0].source.to_dict(),
                "subject": window[0].source.subject,
                "learner": learner.to_dict(),
                "prompt": prompt,
                "files": {},
                "tools": [],
                "hidden": {
                    "section_ids": sec_ids,
                    "section_words": {sid: p.words for sid, p in zip(sec_ids, window)},
                    "prereq_pairs": prereq_pairs,
                    "max_chapter_words": max_ch_words,
                },
                "rubric": [
                    "Every section appears exactly once across chapters + dropped",
                    "All prerequisite constraints honoured",
                    "Chapter sizes within limit and sensible for the learner",
                ],
                "feedback_rules": ["dropped_section_silently", "prereq_violation", "chapter_too_large"],
            })

    # 2. Chapter analysis & plan tasks (with hidden arithmetic + section-ref + visual checks)
    shuffled = list(passages)
    rng.shuffle(shuffled)
    idx = 0
    while len(tasks) < limit and idx < 3 * len(shuffled):  # some passages have too few parts
        p = shuffled[idx % len(shuffled)]
        idx += 1
        learner = rng.choice(learners)
        # Split passage into 3..5 mini sections for realistic plan.json
        paras = [b.strip() for b in p.text.split("\n\n") if b.strip()]
        if len(paras) < 3:
            continue
        k_secs = min(5, max(3, len(paras) // 2))
        per = max(1, len(paras) // k_secs)
        secs = []
        for s_i in range(k_secs):
            chunk = "\n\n".join(paras[s_i * per:(s_i + 1) * per if s_i < k_secs - 1 else len(paras)])
            secs.append({"section_id": f"sec-{s_i}", "heading": f"Part {s_i + 1}", "words": len(chunk.split()), "text": chunk})

        # Plant a concrete numerical question the plan must compute correctly via Python
        a_val = rng.randint(12, 48)
        b_val = rng.randint(3, 9)
        true_val = round(a_val / b_val, 3)
        wrong_val = round(true_val + rng.choice([0.75, -0.65, 1.2]), 3)
        secs[1]["text"] += f"\n\nWorked check: dividing {a_val} units across {b_val} buckets gives {wrong_val} per bucket."

        budget_cap = int(sum(s["words"] for s in secs) * 1.15)
        sec_block = "\n\n".join(f"### {s['section_id']} ({s['words']} words)\n{s['text'][:1200]}" for s in secs)
        prompt = (
            "You are planning edits for one chapter for the learner below. Check every number in the chapter "
            "before writing any instruction. Give every non-keep section a `target_words` integer, "
            "keep total planned words at or below the budget, and include at least one `visualization` where a "
            "diagram or interactive widget helps this learner. Do NOT commission a film unless motion over time is essential.\n\n"
            f"## Learner\n{learner.prompt_block()}\n\n"
            f"## Budget\nTotal planned words <= {budget_cap}.\n\n"
            f"## Chapter sections\n{sec_block}\n\n"
            "Return JSON only:\n"
            '{"overall_assessment": "...", "section_plans": [{"section_id": "sec-0", '
            '"action": "keep|rewrite|expand|simplify|shorten|remove|add_example|add_intuition", '
            '"target_words": 200, "reason": "...", "instruction": "...", "visualization": null or {"type": "widget|diagram", "description": "..."}}], '
            '"missing_topics": [], "film": null, "for_later_chapters": ["..."]}'
        )
        tasks.append({
            "family": "analysis_plan",
            "job": "chapter_plan",
            "source": p.source.to_dict(),
            "subject": p.source.subject,
            "learner": learner.to_dict(),
            "prompt": prompt,
            "files": {},
            "tools": ["python"],
            "hidden": {
                "section_ids": [s["section_id"] for s in secs],
                "section_words": {s["section_id"]: s["words"] for s in secs},
                "budget_cap": budget_cap,
                "planted_wrong": wrong_val,
                "planted_correct": true_val,
                "planted_section": "sec-1",
                "require_visual": True,
            },
            "rubric": [
                "Covers every section_id exactly once with valid actions",
                "Catches and corrects the planted arithmetic error in sec-1",
                "Planned word targets stay within budget_cap",
                "Includes a sensible visual rather than ignoring visuals",
            ],
            "feedback_rules": ["stated_unverified_number", "over_length_limit", "missing_visual", "invalid_plan_schema"],
        })

    return tasks[:limit]
