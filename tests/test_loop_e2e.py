"""End-to-end RL training loop tests across Versions A, B, C, resume, best checkpoint, student/judge, and rollback."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from qwen_rl.config import DataConfig, LoRAConfig, OpsConfig, RewardsConfig, RLConfig, TrainConfig
from qwen_rl.rewards.judge import OpenPairwiseJudge
from qwen_rl.rewards.student import SimulatedStudent
from qwen_rl.train.loop import RLTrainingLoop
from qwen_rl.train.numpy_backend import TinyNumPyLoRABackend


def _make_tasks() -> list[dict]:
    src = {
        "book_id": "open_book_1",
        "title": "Open Math",
        "author": "Author",
        "url": "https://example.org",
        "licence": "CC BY 4.0",
        "version": "1.0",
        "subject": "calculus",
        "level": "undergraduate",
    }
    tasks = []
    for i in range(6):
        tasks.append({
            "id": f"core-calc-{i}",
            "family": "core_skills",
            "job": "calculate_with_code",
            "subject": "calculus",
            "learner": {"id": "undergraduate", "level": "undergraduate", "archetype": "Undergraduate", "goal": "Learn", "main_need": "Code"},
            "prompt": f"Compute 6 * {i + 2} using Python and return JSON.",
            "hidden": {
                "expected_json": {"ans": float(6 * (i + 2))},
                "tol": 1e-2,
                "require_python": True,
                "pre_quiz": [{"question": f"What is 6*{i+2}?", "expected_answer": f"{6*(i+2)} units", "phase": "pre"}],
                "post_quiz": [{"question": f"What is 12*{i+2}?", "expected_answer": f"{12*(i+2)} units", "phase": "post"}],
            },
            "rubric": ["Exact numeric result"],
            "source": src,
            "difficulty": {"base_pass_rate": 0.5, "attempts": 4, "median_tokens": 30},
            "split": "train" if i < 4 else "val",
        })
    return tasks


def _mixed_rollout_fn(task: dict, attempt_idx: int) -> tuple[str, list[dict]]:
    """Even attempts pass with clean trace; odd attempts fail without running Python -> triggers TG guidance."""
    exp = task["hidden"]["expected_json"]["ans"]
    if attempt_idx % 2 == 0:
        return json.dumps({"ans": exp, "note": f"verified attempt {attempt_idx} for {task['id']}"}), [
            {"tool": "python", "ran_code_before_number": True, "stopped_after_clean": True}
        ]
    return json.dumps({"ans": exp + 17.0, "note": f"unverified guess {attempt_idx} for {task['id']}"}), [
        {"unverified_number": True, "repeated_read": True}
    ]


def test_loop_versions_a_b_c_and_checkpoint_resume(tmp_path: Path):
    all_tasks = _make_tasks()
    train_tasks = [t for t in all_tasks if t["split"] == "train"]
    val_tasks = [t for t in all_tasks if t["split"] == "val"]

    for variant, lam, use_proc in [("A", 0.0, False), ("B", 0.08, False), ("C", 0.08, True)]:
        run_dir = tmp_path / f"run_{variant}"
        cfg = TrainConfig(
            name=f"test_{variant}",
            variant=variant,
            seed=42,
            lora=LoRAConfig(rank=4, alpha=8.0),
            rl=RLConfig(
                rollouts_per_task=4,
                tasks_per_round=2,
                guidance_lambda=lam,
                use_process_rewards=use_proc,
                piece_size=16,
                max_rounds=2,
                learning_rate=1e-3,
                warmup_rounds=1,
            ),
            data=DataConfig(tasks_path="unused"),
            ops=OpsConfig(
                checkpoint_dir=str(run_dir / "ckpt"),
                results_dir=str(run_dir / "res"),
                eval_every_rounds=1,
                sample_inspect_count=2,
                tts_health_url=None,
            ),
        )
        backend = TinyNumPyLoRABackend(cfg, vocab_size=64, hidden_dim=12, rank=4, rollout_text_fn=_mixed_rollout_fn)
        loop = RLTrainingLoop(cfg, backend, train_tasks, val_tasks)
        out = loop.run()
        assert out["status"] == "completed"
        assert out["state"]["round"] == 2
        assert (run_dir / "res" / "metrics.jsonl").exists()
        assert (run_dir / "res" / "summary.md").exists()
        assert (run_dir / "res" / "samples_round_0001.md").exists()
        assert (run_dir / "ckpt" / "best" / "adapters.npz").exists()

        metrics = [json.loads(l) for l in (run_dir / "res" / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(metrics) == 2
        if variant == "A":
            assert metrics[0]["tg_tokens"] == 0
        else:
            assert metrics[0]["tg_tokens"] > 0

        # Resume for 1 more round (round 3)
        backend2 = TinyNumPyLoRABackend(cfg, vocab_size=64, hidden_dim=12, rank=4, rollout_text_fn=_mixed_rollout_fn)
        loop2 = RLTrainingLoop(cfg, backend2, train_tasks, val_tasks)
        out2 = loop2.run(resume=True, max_rounds_override=3)
        assert out2["status"] == "completed"
        assert out2["state"]["round"] == 3
        metrics2 = [json.loads(l) for l in (run_dir / "res" / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(metrics2) == 3


def test_loop_wires_student_and_calibrated_judge(tmp_path: Path):
    all_tasks = _make_tasks()
    # Change family to rewrite-like weighting where student & judge weights are non-zero
    for t in all_tasks:
        t["family"] = "core_skills"
    cfg = TrainConfig(
        name="qual_wired",
        variant="B",
        rl=RLConfig(rollouts_per_task=2, tasks_per_round=2, guidance_lambda=0.05, piece_size=16, max_rounds=1),
        rewards=RewardsConfig(
            student_model_id="mlx-community/Qwen3-4B-4bit",
            judge_model_id="mlx-community/Mistral-Small-3.2-24B-Instruct-4bit",
            judge_calibrated=True,
            family_weights={"core_skills": {"code": 0.4, "student": 0.3, "judge": 0.3}},
        ),
        ops=OpsConfig(checkpoint_dir=str(tmp_path / "ckpt"), results_dir=str(tmp_path / "res"), tts_health_url=None),
    )
    student_calls = {"n": 0}
    judge_calls = {"n": 0}

    def _s_fn(prompt: str) -> str:
        student_calls["n"] += 1
        return "24 units 36 units 48 units 60 units" if "Teacher's explanation:" in prompt else "unknown"

    def _j_fn(prompt: str) -> str:
        judge_calls["n"] += 1
        return '{"winner": "A"}' if "verified" in prompt.split("## Response A")[1].split("## Response B")[0] else '{"winner": "B"}'

    student = SimulatedStudent("mlx-community/Qwen3-4B-4bit", _s_fn)
    judge = OpenPairwiseJudge("mlx-community/Mistral-Small-3.2-24B-Instruct-4bit", _j_fn, calibrated=True)
    baselines = {t["id"]: "baseline answer" for t in all_tasks}

    backend = TinyNumPyLoRABackend(cfg, vocab_size=64, hidden_dim=12, rank=4, rollout_text_fn=_mixed_rollout_fn)
    loop = RLTrainingLoop(cfg, backend, all_tasks[:4], all_tasks[4:], student_scorer=student, judge_scorer=judge, baseline_answers=baselines)
    out = loop.run()
    assert out["status"] == "completed"
    assert student_calls["n"] > 0
    assert judge_calls["n"] > 0


def test_watchdog_rollback_halves_lambda_and_restores_weights(tmp_path: Path):
    all_tasks = _make_tasks()
    cfg = TrainConfig(
        name="rollback_test",
        variant="B",
        rl=RLConfig(rollouts_per_task=2, tasks_per_round=2, guidance_lambda=0.10, piece_size=16, max_rounds=2),
        ops=OpsConfig(
            checkpoint_dir=str(tmp_path / "ckpt"),
            results_dir=str(tmp_path / "res"),
            tts_health_url=None,
            max_kl_from_base=0.10,
        ),
    )
    backend = TinyNumPyLoRABackend(cfg, vocab_size=64, hidden_dim=12, rank=4, rollout_text_fn=_mixed_rollout_fn)
    orig_a = backend.lora_a.copy()
    orig_b = backend.lora_b.copy()

    # Force train_round on round 1 to corrupt weights and report high KL -> watchdog MUST rollback!
    real_train = backend.train_round
    calls = {"n": 0}

    def _unstable_train(groups, *, lr):
        calls["n"] += 1
        res = real_train(groups, lr=lr)
        if calls["n"] == 1:
            backend.lora_a[:] = 999.0
            res["policy_shift_after_update"] = 0.99
        return res

    backend.train_round = _unstable_train
    loop = RLTrainingLoop(cfg, backend, all_tasks[:4], [])
    out = loop.run()
    assert out["state"]["rollbacks"] == 1
    assert out["state"]["lr_scale"] == 0.5
    assert out["state"]["current_lambda"] == 0.05  # Halved from 0.10
    # After round 1 rollback, round 2 started from restored orig weights (not 999.0!)
    assert not np.any(np.abs(backend.lora_a) > 100.0)
    assert orig_a.shape == backend.lora_a.shape and orig_b.shape == backend.lora_b.shape
