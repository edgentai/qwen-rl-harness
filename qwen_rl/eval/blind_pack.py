"""Blind A/B comparison packs for mentor judge calibration (200 pairs) and final eval (50 chat / LLaMA)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any


def generate_blind_pack(
    pairs: list[dict[str, Any]],
    *,
    out_md_path: str | Path,
    key_json_path: str | Path,
    count: int = 200,
    seed: int = 7,
) -> dict[str, Any]:
    """Randomise A/B order per pair, emit a clean Markdown packet for blind mentor rating,
    and save the sealed answer key separately."""
    rng = random.Random(seed)
    chosen = list(pairs)
    rng.shuffle(chosen)
    chosen = chosen[:count]

    key: list[dict[str, Any]] = []
    md_lines = [
        f"# Blind A/B Review Packet ({len(chosen)} pairs)",
        "",
        "For each pair, record `A`, `B`, or `tie` in a JSON map `{\"pair_0001\": \"A\", ...}`.",
        "Order is randomised per pair; model identities are sealed in the key file.",
        "",
    ]

    for idx, item in enumerate(chosen, 1):
        pid = f"pair_{idx:04d}"
        swap = rng.random() < 0.5
        a_label = item.get("model_b", "candidate") if swap else item.get("model_a", "base")
        b_label = item.get("model_a", "base") if swap else item.get("model_b", "candidate")
        a_text = item["answer_b"] if swap else item["answer_a"]
        b_text = item["answer_a"] if swap else item["answer_b"]

        key.append({
            "pair_id": pid,
            "task_id": item.get("task_id", ""),
            "family": item.get("family", ""),
            "A": a_label,
            "B": b_label,
            "prompt": item.get("prompt") or "",
            "rubric": item.get("rubric") or [],
            "answer_a": a_text,
            "answer_b": b_text,
        })
        md_lines += [
            f"## {pid} — `{item.get('family', '')}` (`{item.get('task_id', '')}`)",
            "",
            "### Prompt",
            item.get("prompt") or "",
            "",
            "### Response A",
            a_text or "",
            "",
            "### Response B",
            b_text or "",
            "",
            "---",
            "",
        ]

    Path(out_md_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md_path).write_text("\n".join(md_lines), encoding="utf-8")
    Path(key_json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(key_json_path).write_text(json.dumps(key, indent=2), encoding="utf-8")
    return {"pairs_written": len(key), "md": str(out_md_path), "key": str(key_json_path)}


def unseal_blind_verdicts(key_json_path: str | Path, verdicts: dict[str, str], *, candidate_name: str = "candidate") -> dict[str, Any]:
    """Unseal mentor's blind A/B/tie labels and report candidate win rate with 95% Wilson CI."""
    key = json.loads(Path(key_json_path).read_text(encoding="utf-8"))
    wins = losses = ties = 0
    for row in key:
        v = (verdicts.get(row["pair_id"]) or "").strip().upper()
        if v not in ("A", "B", "TIE"):
            continue
        if v == "TIE":
            ties += 1
        elif row[v] == candidate_name:
            wins += 1
        else:
            losses += 1
    decisive = wins + losses
    total = decisive + ties
    win_rate = (wins + 0.5 * ties) / max(total, 1)
    # Wilson 95% CI on effective score
    z = 1.96
    denom = 1 + (z ** 2) / max(total, 1)
    centre = (win_rate + (z ** 2) / (2 * max(total, 1))) / denom
    half = (z * math.sqrt((win_rate * (1 - win_rate) + (z ** 2) / (4 * max(total, 1))) / max(total, 1))) / denom
    return {
        "total_rated": total,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": round(win_rate, 4),
        "ci95": [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)],
        "meets_65pct_target": win_rate >= 0.65,
    }
