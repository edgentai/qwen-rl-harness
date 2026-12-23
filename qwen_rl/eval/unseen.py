"""Held-out evaluation and Pilot continuation gate (Section 17 & 18)."""

from __future__ import annotations

import collections
import json
import math
import statistics
from pathlib import Path
from typing import Any, Optional

from qwen_rl.rewards.scorer import compose_reward
from qwen_rl.rewards.scoring import generate_group
from qwen_rl.rewards.trust import needs_judge
from qwen_rl.train.loop import load_tasks_jsonl
from qwen_rl.train.pool import TaskPool


def evaluate_model_on_split(
    *,
    tasks_path: str | Path,
    backend: Any,
    split: str = "val",
    adapter_path: Optional[str | Path] = None,
    max_tasks: Optional[int] = None,
    report_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    # The same spread sample for the base model and for every adapter.
    tasks = TaskPool.open(tasks_path, split=split).spread(max_tasks) if max_tasks is not None else load_tasks_jsonl(tasks_path, split=split)
    backend.load(adapter_path=Path(adapter_path) if adapter_path else None)

    rewards: list[float] = []
    gated_pass: list[int] = []
    answers: list[dict[str, Any]] = []
    passes: list[int] = []
    toks: list[int] = []
    think_toks: list[int] = []
    by_fam_pass: dict[str, list[int]] = collections.defaultdict(list)
    by_fam_rew: dict[str, list[float]] = collections.defaultdict(list)

    for t in tasks:
        gen = generate_group(backend, t, 1, temperature=0.0)[0]
        rb = compose_reward(
            t,
            gen["text"],
            trace=gen.get("trace"),
            total_tokens=gen["total_tokens"],
            thinking_tokens=gen["thinking_tokens"],
            truncated=bool(gen.get("truncated")),
        )
        answers.append({"task_id": t["id"], "family": t["family"], "job": t["job"], "prompt": t["prompt"], "rubric": t.get("rubric") or [],
                        "needs_judge": needs_judge(t), "gate": rb.gate, "why": rb.why, "truncated": bool(gen.get("truncated")), "text": gen["text"]})
        if needs_judge(t):  # no reward without a judge; compare these with `qwen-rl blind-pack`
            gated_pass.append(rb.gate)
            toks.append(gen["total_tokens"])
            continue
        rewards.append(rb.total)
        passes.append(rb.gate)
        toks.append(gen["total_tokens"])
        think_toks.append(gen["thinking_tokens"])
        by_fam_pass[t["family"]].append(rb.gate)
        by_fam_rew[t["family"]].append(rb.total)

    n = len(rewards)
    mean_r = sum(rewards) / max(n, 1)
    std_r = statistics.stdev(rewards) if n > 1 else 0.0
    se_r = std_r / math.sqrt(max(n, 1))
    report = {
        "split": split,
        "adapter": str(adapter_path) if adapter_path else "base",
        "count": n,
        "count_needing_a_judge": len(gated_pass),
        "fault_free_share_of_those": round(sum(gated_pass) / max(len(gated_pass), 1), 4),
        "mean_reward": round(mean_r, 4),
        "std_reward": round(std_r, 4),
        "se_reward": round(se_r, 4),
        "pass_rate": round(sum(passes) / max(n, 1), 4),
        "median_tokens": round(float(statistics.median(toks)), 1) if toks else 0.0,
        "median_thinking_tokens": round(float(statistics.median(think_toks)), 1) if think_toks else 0.0,
        "by_family": {
            fam: {
                "count": len(ps),
                "pass_rate": round(sum(ps) / len(ps), 4),
                "mean_reward": round(sum(by_fam_rew[fam]) / len(ps), 4),
            }
            for fam, ps in sorted(by_fam_pass.items())
        },
    }
    if report_path:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        answers_path = rp.with_name(rp.stem + "_answers.jsonl")
        answers_path.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in answers), encoding="utf-8")
        report["answers_file"] = str(answers_path)
        rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    backend.unload()
    return report


def check_pilot_gate(base_report: dict[str, Any], cand_report: dict[str, Any], *, max_drop: float = 0.03) -> dict[str, Any]:
    """Section 17 Stage 2 continuation gate:
    Pass if (score rises clearly beyond 1.96 * SE OR tokens fall >= 25% with no quality loss)
    AND no family drops by more than max_drop."""
    r_delta = cand_report["mean_reward"] - base_report["mean_reward"]
    se_comb = math.sqrt(base_report.get("se_reward", 0.0) ** 2 + cand_report.get("se_reward", 0.0) ** 2)
    score_rose_clearly = r_delta > max(0.03, 1.96 * se_comb)

    base_tok = max(float(base_report.get("median_tokens") or 1.0), 1.0)
    cand_tok = float(cand_report.get("median_tokens") or base_tok)
    tok_reduction = (base_tok - cand_tok) / base_tok
    efficient_no_loss = (tok_reduction >= 0.25) and (r_delta >= -0.01)

    regressions = []
    for fam, b_info in (base_report.get("by_family") or {}).items():
        c_info = (cand_report.get("by_family") or {}).get(fam)
        if c_info and (b_info["mean_reward"] - c_info["mean_reward"]) > max_drop:
            regressions.append(f"{fam}: {b_info['mean_reward']:.3f} -> {c_info['mean_reward']:.3f}")

    passed = (score_rose_clearly or efficient_no_loss) and not regressions
    return {
        "passed": passed,
        "reward_delta": round(r_delta, 4),
        "token_reduction_pct": round(tok_reduction * 100.0, 2),
        "score_rose_clearly": score_rose_clearly,
        "efficient_no_loss": efficient_no_loss,
        "regressions": regressions,
    }
