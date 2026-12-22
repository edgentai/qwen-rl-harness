"""Does the open judge agree with the mentor? Training may use the judge only if it does."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from qwen_rl.rewards.judge import OpenPairwiseJudge, length_bias_correlation

MIN_PAIRS = 100
MIN_AGREEMENT = 0.80


def calibrate_judge(key_path: str | Path, labels_path: str | Path, judge: OpenPairwiseJudge, out_path: str | Path) -> dict[str, Any]:
    """`labels` is the mentor's {"pair_0001": "A" | "B" | "tie"}. Pairs the mentor called a tie are not counted."""
    labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    rows, lengths, scores = [], [], []
    for row in json.loads(Path(key_path).read_text(encoding="utf-8")):
        mentor = str(labels.get(row["pair_id"], "")).strip().upper()
        if mentor not in ("A", "B"):
            continue
        v = judge.compare_blind(task_prompt=row["prompt"], rubric=row.get("rubric") or [], candidate=row["answer_a"], baseline=row["answer_b"],
                                variant_idx=len(rows), enforce_calibration=False)
        said = {1.0: "A", 0.0: "B"}.get(v.score, "tie")
        rows.append({"pair_id": row["pair_id"], "mentor": mentor, "judge": said, "reason": v.reason})
        lengths.append(len(row["answer_a"]) - len(row["answer_b"]))
        scores.append(v.score)
    n = len(rows)
    agree = sum(r["mentor"] == r["judge"] for r in rows) / max(n, 1)
    report = {
        "judge_model": judge.model_id,
        "pairs": n,
        "agreement": round(agree, 4),
        "judge_ties": sum(r["judge"] == "tie" for r in rows),
        "length_correlation": length_bias_correlation(lengths, scores),
        "passed": n >= MIN_PAIRS and agree >= MIN_AGREEMENT,
        "needs": f"at least {MIN_PAIRS} decided pairs and {MIN_AGREEMENT:.0%} agreement",
        "disagreements": [r for r in rows if r["mentor"] != r["judge"]][:40],
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def calibration_passed(path: str | Path | None, judge_model: str) -> bool:
    if not path or not Path(path).exists():
        return False
    rep = json.loads(Path(path).read_text(encoding="utf-8"))
    return bool(rep.get("passed")) and rep.get("judge_model") == judge_model
