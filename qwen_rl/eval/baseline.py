"""Stage 1 baseline sweep (Section 17 & 11.1):
Run base Qwen4 K times per task, record pass rates & median token counts,
filter the 20-80% learning band, rank weakest job families, and export
30 sampled failures for manual audit before trusting any scorer.
"""

from __future__ import annotations

import collections
import json
import statistics
from pathlib import Path
from typing import Any, Optional

from qwen_rl.rewards.scorer import compose_reward
from qwen_rl.rewards.scoring import generate_group
from qwen_rl.rewards.trust import needs_judge
from qwen_rl.train.loop import load_tasks_jsonl
from qwen_rl.train.pool import TaskPool


def load_baseline_answers(rollouts_path: str | Path) -> dict[str, str]:
    """The base model's first clean answer to each task: what the judge compares new answers with."""
    out: dict[str, str] = {}
    with Path(rollouts_path).open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["gate"] == 1 and r["text"]:
                out.setdefault(r["task_id"], r["text"])
    return out


def run_baseline_sweep(
    *,
    tasks_path: str | Path,
    backend: Any,
    out_tasks_path: str | Path,
    report_path: str | Path,
    rollouts_per_task: int = 4,
    max_tasks: Optional[int] = None,
) -> dict[str, Any]:
    if max_tasks is not None:  # spread over all jobs and subjects, in either split
        tasks = [t for split, share in (("train", 0.9), ("val", 0.1)) for t in TaskPool.open(tasks_path, split=split).spread(max(1, round(max_tasks * share)))]
    else:
        tasks = [t for t in load_tasks_jsonl(tasks_path, split=None) if t["split"] in ("train", "val")]

    backend.load(adapter_path=None)
    rollouts_out = Path(report_path).with_name(Path(report_path).stem + "_rollouts.jsonl")
    rollouts_out.parent.mkdir(parents=True, exist_ok=True)

    fam_stats: dict[str, list[float]] = collections.defaultdict(list)
    fam_tokens: dict[str, list[int]] = collections.defaultdict(list)
    band_counts = {"needs_judge": 0, "too_easy_gt80": 0, "sweet_spot_20_80": 0, "too_hard_lt20": 0}
    failures_sample: list[dict[str, Any]] = []

    with rollouts_out.open("w", encoding="utf-8") as rf:
        for t in tasks:
            passes = 0
            toks: list[int] = []
            for k, gen in enumerate(generate_group(backend, t, rollouts_per_task)):
                rb = compose_reward(
                    t,
                    gen["text"],
                    trace=gen.get("trace"),
                    total_tokens=gen["total_tokens"],
                    thinking_tokens=gen["thinking_tokens"],
                    truncated=bool(gen.get("truncated")),
                )
                passes += rb.gate
                toks.append(gen["total_tokens"])
                row = {
                    "task_id": t["id"],
                    "family": t["family"],
                    "job": t["job"],
                    "prompt": t["prompt"],
                    "k": k,
                    "gate": rb.gate,
                    "code_score": rb.code_score,
                    "why": rb.why,
                    "needs_judge": needs_judge(t),
                    "rubric": t.get("rubric") or [],
                    "truncated": bool(gen.get("truncated")),
                    "failure_tags": rb.failure_tags,
                    "tokens": gen["total_tokens"],
                    "thinking_tokens": gen["thinking_tokens"],
                    "text": gen["text"],
                }
                rf.write(json.dumps(row, ensure_ascii=False) + "\n")
                if rb.gate == 0 and len(failures_sample) < 30:
                    failures_sample.append(row)

            pass_rate = passes / max(rollouts_per_task, 1)
            med_tok = float(statistics.median(toks)) if toks else 0.0
            t["difficulty"] = {
                "base_pass_rate": round(pass_rate, 4),
                "attempts": rollouts_per_task,
                "median_tokens": round(med_tok, 1),
            }
            fam_stats[t["family"]].append(pass_rate)
            fam_tokens[t["family"]].append(int(med_tok))
            if needs_judge(t):
                band_counts["needs_judge"] += 1
            elif pass_rate > 0.8:
                band_counts["too_easy_gt80"] += 1
            elif pass_rate < 0.2:
                band_counts["too_hard_lt20"] += 1
            else:
                band_counts["sweet_spot_20_80"] += 1

    out_t = Path(out_tasks_path)
    out_t.parent.mkdir(parents=True, exist_ok=True)
    with out_t.open("w", encoding="utf-8") as tf:
        for t in tasks:
            tf.write(json.dumps(t, ensure_ascii=False) + "\n")

    by_family = {
        fam: {
            "tasks": len(rates),
            "mean_pass_rate": round(sum(rates) / len(rates), 4),
            "median_tokens": round(float(statistics.median(fam_tokens[fam])), 1),
        }
        for fam, rates in sorted(fam_stats.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))
    }
    weakest = list(by_family.keys())[:4]

    report = {
        "tasks_evaluated": len(tasks),
        "rollouts_per_task": rollouts_per_task,
        "difficulty_bands": band_counts,
        "by_family_weakest_first": by_family,
        "recommended_pilot_families": weakest,
        "rollouts_file": str(rollouts_out),
        "scored_tasks_file": str(out_t),
    }

    rp = Path(report_path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Export 30 sampled failures for hand reading (Section 13.5 & 17 Stage 1)
    fail_md = ["# Stage 1 Sampled Failures (read by hand before trusting scorers)", ""]
    for i, frow in enumerate(failures_sample, 1):
        fail_md += [
            f"## {i}. `{frow['task_id']}` ({frow['family']}/{frow['job']})",
            f"- **Why:** {frow['why']} | **Tags:** `{frow['failure_tags']}` | **Tokens:** `{frow['tokens']}`",
            "",
            "```",
            (frow["text"] or "")[:1000],
            "```",
            "",
        ]
    rp.with_name(rp.stem + "_failures_30.md").write_text("\n".join(fail_md), encoding="utf-8")
    backend.unload()
    return report
