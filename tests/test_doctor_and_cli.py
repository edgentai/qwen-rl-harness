"""Tests for configs, watchdog time windows, doctor, pilot gate, blind pack, and unified `qwen-rl` CLI."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from qwen_rl.cli import main as cli_main
from qwen_rl.config import OpsConfig, RewardsConfig, TrainConfig, load_train_config
from qwen_rl.eval.blind_pack import generate_blind_pack, unseal_blind_verdicts
from qwen_rl.eval.unseen import check_pilot_gate
from qwen_rl.train.doctor import run_doctor
from qwen_rl.train.watchdog import inside_training_window

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_all_shipped_yaml_configs_validate():
    for name in ("pilot_a_gspo.yaml", "pilot_b_tg.yaml", "pilot_c_process.yaml"):
        cfg = load_train_config(REPO_ROOT / "configs" / name)
        assert cfg.ops.max_metal_gb <= 74.0
        assert cfg.lora.freeze_ngram_table is True
        assert cfg.lora.freeze_router is True
        assert cfg.rewards.process_cap <= 0.05
        assert cfg.rewards.efficiency_cap <= 0.10


def test_train_config_safety_guards():
    # Metal ceiling above 74 GB rejected (protects M3 Ultra 96 GB from kernel panic / OOM)
    with pytest.raises(ValueError):
        TrainConfig(ops=OpsConfig(max_metal_gb=80.0)).validate()

    # Uncalibrated judge rejected
    with pytest.raises(ValueError):
        TrainConfig(rewards=RewardsConfig(judge_model_id="mlx-community/gemma-3-27b-it-4bit", judge_calibrated=False)).validate()

    # Oversized process reward rejected
    with pytest.raises(ValueError):
        TrainConfig(rewards=RewardsConfig(process_cap=0.25)).validate()


def test_training_window_daytime_and_overnight():
    assert inside_training_window(None) is True
    # Daytime 09:00-17:00
    assert inside_training_window("09:00-17:00", now=dt.datetime(2026, 1, 1, 12, 30)) is True
    assert inside_training_window("09:00-17:00", now=dt.datetime(2026, 1, 1, 20, 0)) is False
    # Overnight wrap 23:00-07:00
    assert inside_training_window("23:00-07:00", now=dt.datetime(2026, 1, 1, 23, 30)) is True
    assert inside_training_window("23:00-07:00", now=dt.datetime(2026, 1, 2, 3, 15)) is True
    assert inside_training_window("23:00-07:00", now=dt.datetime(2026, 1, 2, 14, 0)) is False


def test_pilot_gate_and_blind_pack_unseal(tmp_path: Path):
    base = {"mean_reward": 0.50, "se_reward": 0.02, "median_tokens": 1000.0, "by_family": {"core": {"mean_reward": 0.50}}}
    cand_win = {"mean_reward": 0.65, "se_reward": 0.02, "median_tokens": 900.0, "by_family": {"core": {"mean_reward": 0.65}}}
    cand_eff = {"mean_reward": 0.50, "se_reward": 0.02, "median_tokens": 700.0, "by_family": {"core": {"mean_reward": 0.50}}}
    cand_reg = {"mean_reward": 0.65, "se_reward": 0.02, "median_tokens": 700.0, "by_family": {"core": {"mean_reward": 0.40}}}

    assert check_pilot_gate(base, cand_win)["passed"] is True
    assert check_pilot_gate(base, cand_eff)["passed"] is True
    assert check_pilot_gate(base, cand_reg)["passed"] is False

    pairs = [
        {"task_id": f"t{i}", "family": "teaching_chat", "prompt": "Explain X", "model_a": "base", "answer_a": "old", "model_b": "candidate", "answer_b": "new"}
        for i in range(10)
    ]
    md_p = tmp_path / "blind.md"
    key_p = tmp_path / "key.json"
    rep = generate_blind_pack(pairs, out_md_path=md_p, key_json_path=key_p, count=10, seed=7)
    assert rep["pairs_written"] == 10
    key = json.loads(key_p.read_text(encoding="utf-8"))
    # Simulate mentor picking whichever side is "candidate" on 8 of 10 pairs, tie on 2
    verdicts = {}
    for idx, row in enumerate(key):
        if idx < 8:
            verdicts[row["pair_id"]] = "A" if row["A"] == "candidate" else "B"
        else:
            verdicts[row["pair_id"]] = "tie"
    res = unseal_blind_verdicts(key_p, verdicts, candidate_name="candidate")
    assert res["wins"] == 8 and res["ties"] == 2 and res["losses"] == 0
    assert res["win_rate"] == 0.9
    assert res["meets_65pct_target"] is True


def test_doctor_and_cli_end_to_end_smoke(tmp_path: Path):
    # 1. Doctor runs cleanly and confirms live Node board_lint.js works!
    doc_out = tmp_path / "doctor.json"
    doc = run_doctor(tts_url=None, output_path=doc_out)
    assert doc["board_lint_smoke"]["ran"] is True
    assert doc["board_lint_smoke"]["ok"] is True
    assert doc_out.with_suffix(".md").exists()

    # 2. Build tasks from a temp GREEN source via CLI
    src_book = tmp_path / "sources" / "open_calc"
    src_book.mkdir(parents=True)
    (src_book / "ch1.md").write_text(
        "# Calculus Basics\n\n## Derivatives\n\n"
        "Definition 1: The slope of $y = x^2 + 2x$ is $2x + 2$. "
        "For example, $12 * 5 = 60$ and $60 / 4 = 15$ shows exact division. "
        "Look at Figure 1 to visualize the tangent line moving along the parabola.\n\n"
        "```python\nprint(12 * 5)\n```\n\n"
        + ("Clear worked reasoning helps students verify every number before proceeding. " * 12),
        encoding="utf-8",
    )
    (src_book / "_provenance.json").write_text(
        json.dumps({
            "book_id": "open_calc", "title": "Open Calc", "author": "Author",
            "url": "https://example.org", "licence": "MIT", "version": "1.0",
            "subject": "calculus", "level": "undergraduate", "include_globs": ["*.md"],
        }),
        encoding="utf-8",
    )

    tasks_file = tmp_path / "tasks.jsonl"
    assert cli_main(["build-tasks", "--sources-dir", str(tmp_path / "sources"), "--out", str(tasks_file), "--target-count", "40", "--report", str(tmp_path / "rep.json")]) == 0
    assert cli_main(["audit-scorers", "--tasks", str(tasks_file)]) == 0

    # 3. Baseline sweep + blind-pack + eval + status via CLI (NumPy backend)
    scored_tasks = tmp_path / "tasks_scored.jsonl"
    base_rep = tmp_path / "baseline.json"
    assert cli_main([
        "baseline", "--tasks", str(tasks_file), "--out-tasks", str(scored_tasks),
        "--report", str(base_rep), "--rollouts", "2", "--max-tasks", "4", "--backend", "numpy",
    ]) == 0
    rollouts_file = tmp_path / "baseline_rollouts.jsonl"
    assert rollouts_file.exists()
    first_row = json.loads(rollouts_file.read_text(encoding="utf-8").splitlines()[0])
    assert "prompt" in first_row and len(first_row["prompt"]) > 10

    assert cli_main([
        "blind-pack", "--baseline", str(rollouts_file), "--count", "4",
        "--out", str(tmp_path / "pack.md"), "--key", str(tmp_path / "pack_key.json"),
    ]) == 0
    assert cli_main([
        "eval", "--tasks", str(tasks_file), "--split", "train", "--max-tasks", "2",
        "--report", str(tmp_path / "eval.json"), "--backend", "numpy",
    ]) == 0
    assert cli_main(["status", "--results-dir", str(tmp_path / "nonexistent_res")]) == 0
