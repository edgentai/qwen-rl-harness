"""Step 1b Small Wide Probe runner (Catalogue §11 & Guide §23).

Runs 100 balanced tasks (20 × 5 areas) × K=4 attempts (= 400 answers) BEFORE building
the full 2,000-task set, maps strong vs weak cells (area × subject × learner stage),
and recommends data-driven shares for Section 10.
"""

from __future__ import annotations

import collections
import json
import statistics
from pathlib import Path
from typing import Any

from qwen_rl.generator.clean import load_passages_from_sources
from qwen_rl.generator.pipeline import build_wide_probe_tasks
from qwen_rl.rewards.scorer import compose_reward
from qwen_rl.rewards.scoring import generate_group
from qwen_rl.rewards.trust import needs_judge
from qwen_rl.train.loop import load_tasks_jsonl


def run_wide_probe(
    *,
    backend: Any,
    out_dir: str | Path,
    tasks_path: str | Path | None = None,
    sources_dir: str | Path | None = None,
    per_area: int = 20,
    rollouts_per_task: int = 4,
    seed: int = 101,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if tasks_path:
        tasks = load_tasks_jsonl(tasks_path, split=None)
    elif sources_dir:
        passages = load_passages_from_sources(sources_dir)
        if not passages:
            raise RuntimeError(f"No GREEN open-source passages found under {sources_dir}")
        tasks, _ = build_wide_probe_tasks(passages, per_area=per_area, seed=seed)
        probe_jsonl = out / "wide_probe_tasks.jsonl"
        with probe_jsonl.open("w", encoding="utf-8") as tf:
            for t in tasks:
                tf.write(json.dumps(t, ensure_ascii=False) + "\n")
    else:
        raise ValueError("Provide either tasks_path or sources_dir for run_wide_probe")

    backend.load(adapter_path=None)
    rollouts_path = out / "wide_probe_rollouts.jsonl"

    by_area: dict[str, list[float]] = collections.defaultdict(list)
    by_area_toks: dict[str, list[int]] = collections.defaultdict(list)
    by_subject: dict[str, list[float]] = collections.defaultdict(list)
    by_stage: dict[str, list[float]] = collections.defaultdict(list)
    by_job: dict[str, list[float]] = collections.defaultdict(list)

    with rollouts_path.open("w", encoding="utf-8") as rf:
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
                rf.write(json.dumps({
                    "task_id": t["id"],
                    "area": t.get("area", t["family"]),
                    "family": t["family"],
                    "job": t["job"],
                    "subject": t.get("subject", ""),
                    "stage": (t.get("learner") or {}).get("stage", ""),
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
                    "text": gen["text"],
                }, ensure_ascii=False) + "\n")

            pr = passes / max(rollouts_per_task, 1)
            area = t.get("area", t["family"])
            by_area[area].append(pr)
            by_area_toks[area].append(int(statistics.median(toks)) if toks else 0)
            by_subject[t.get("subject", "general")].append(pr)
            by_stage[(t.get("learner") or {}).get("id", "unknown")].append(pr)
            by_job[t["job"]].append(pr)

    backend.unload()

    area_summary = {
        a: {
            "tasks": len(rates),
            "mean_pass_rate": round(sum(rates) / len(rates), 4),
            "in_20_80_band": sum(1 for r in rates if 0.2 <= r <= 0.8),
            "median_tokens": round(float(statistics.median(by_area_toks[a])), 1),
        }
        for a, rates in sorted(by_area.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))
    }

    # Recommend Section 10 shares inversely weighted by pass rate (keeping explanation priority floor >= 35%)
    raw_w: dict[str, float] = {}
    for a, info in area_summary.items():
        headroom = max(0.10, 1.0 - info["mean_pass_rate"])
        raw_w[a] = headroom * (1.8 if a == "explanation" else 1.0)
    w_sum = sum(raw_w.values()) or 1.0
    recommended_shares = {a: round(w / w_sum, 3) for a, w in raw_w.items()}

    report = {
        "tasks_evaluated": len(tasks),
        "rollouts_per_task": rollouts_per_task,
        "total_answers": len(tasks) * rollouts_per_task,
        "by_area_weakest_first": area_summary,
        "by_subject": {s: round(sum(r) / len(r), 4) for s, r in sorted(by_subject.items())},
        "by_learner_stage": {st: round(sum(r) / len(r), 4) for st, r in sorted(by_stage.items())},
        "weakest_jobs": [
            {"job": j, "mean_pass_rate": round(sum(r) / len(r), 4), "tasks": len(r)}
            for j, r in sorted(by_job.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))[:10]
        ],
        "recommended_2000_shares": recommended_shares,
        "rollouts_file": str(rollouts_path),
    }

    (out / "wide_probe_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = [
        "# Step 1b Small Wide Probe Report",
        "",
        f"- **Tasks:** {len(tasks)} | **Attempts:** {len(tasks) * rollouts_per_task}",
        "",
        "Code can only find faults in explanations and films. A high pass rate there means fault-free, not good.",
        "",
        "## Area Pass Rates (Weakest First)",
        "",
        "| Area | Tasks | Mean Pass Rate | In 20-80% Band | Median Tokens | Recommended Share |",
        "|---|---|---|---|---|---|",
    ]
    for a, info in area_summary.items():
        md.append(
            f"| {a} | {info['tasks']} | {info['mean_pass_rate']:.1%} | {info['in_20_80_band']} | "
            f"{info['median_tokens']:.0f} | {recommended_shares.get(a, 0):.1%} |"
        )
    (out / "wide_probe_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report
