"""The on-policy training loop.

One round: check the machine, write K answers to each task, score them (rewards/scoring.py), take one
update step, check the step, save. If the step moved the model too far it is undone, and the learning
rate and guidance are halved. Only tasks that can be rewarded honestly on this machine are used.
"""

from __future__ import annotations

import collections
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any, Optional

from qwen_rl.config import TrainConfig
from qwen_rl.provenance import validate_task_provenance
from qwen_rl.rewards.code_checks import detect_batch_example_repetition
from qwen_rl.rewards.scoring import generate_group, score_answers, usable_tasks
from qwen_rl.rewards.trust import needs_judge
from qwen_rl.train.pool import TaskPool, update_pass_rates
from qwen_rl.train.gspo import RolloutRecord, answer_diversity
from qwen_rl.train.watchdog import StudioWatchdog


def load_tasks_jsonl(
    path: str | Path,
    *,
    allowed_families: list[str] | None = None,
    split: Optional[str] = "train",
    pass_rate_band: tuple[float, float] | None = None,
) -> list[dict[str, Any]]:
    """Load tasks while enforcing GREEN provenance and optional split/family/difficulty filters."""
    out: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            t = json.loads(line)
            ok, why = validate_task_provenance(t)
            if not ok:
                raise ValueError(f"Blocked task {t.get('id')} during load: {why}")
            if split is not None and t.get("split") != split:
                continue
            if allowed_families and t.get("family") not in allowed_families:
                continue
            if pass_rate_band is not None:
                pr = (t.get("difficulty") or {}).get("base_pass_rate")
                if pr is None:
                    raise ValueError(f"{t['id']} has no measured pass rate. Run `qwen-rl baseline` and train on its --out-tasks file.")
                # Where the judge gives the reward, passing the fault checks often is fine.
                if float(pr) < pass_rate_band[0] or (not needs_judge(t) and float(pr) > pass_rate_band[1]):
                    continue
            out.append(t)
    return out


def learning_rate_for_round(round_idx: int, base_lr: float, warmup_rounds: int) -> float:
    if warmup_rounds <= 0 or round_idx >= warmup_rounds:
        return base_lr
    return base_lr * float(round_idx + 1) / float(warmup_rounds)


class RLTrainingLoop:
    def __init__(
        self,
        cfg: TrainConfig,
        backend: Any,
        train_tasks: list[dict[str, Any]] | TaskPool,
        val_tasks: list[dict[str, Any]] | None = None,
        *,
        student_scorer: Optional[Any] = None,
        judge_scorer: Optional[Any] = None,
        baseline_answers: Optional[dict[str, str]] = None,
    ):
        self.cfg = cfg
        self.backend = backend
        self.train_tasks = train_tasks
        self.val_tasks = val_tasks or []
        self.student_scorer = student_scorer
        self.judge_scorer = judge_scorer
        self.baseline_answers = baseline_answers or {}
        self.watchdog = StudioWatchdog(cfg.ops)
        self.rng = random.Random(cfg.seed)

        self.ckpt_dir = Path(cfg.ops.checkpoint_dir)
        self.res_dir = Path(cfg.ops.results_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.res_dir.mkdir(parents=True, exist_ok=True)

        self.state_path = self.ckpt_dir / "state.json"
        self.metrics_path = self.res_dir / "metrics.jsonl"

    def _fresh_state(self) -> dict[str, Any]:
        return {
            "round": 0,
            "best_val_reward": -1.0,
            "best_round": 0,
            "last_good_round": 0,
            "rollbacks": 0,
            "current_lambda": self.cfg.rl.guidance_lambda,
            "lr_scale": 1.0,
        }

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return self._fresh_state()

    def _save_state(self, state: dict[str, Any]) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def _write_samples_md(self, round_num: int, rollouts: list[RolloutRecord]) -> None:
        n = min(self.cfg.ops.sample_inspect_count, len(rollouts))
        if n <= 0:
            return
        picked = self.rng.sample(rollouts, n)
        lines = [f"# Round {round_num} — Random Samples ({n})", ""]
        for i, r in enumerate(picked, 1):
            lines += [
                f"## Sample {i}: `{r.task_id}` ({r.family}/{r.job})",
                f"- **Reward:** `{r.reward}` | **Gate:** `{r.gate}` | **Code:** `{r.code_score}` | **Tokens:** `{r.total_tokens}` (think `{r.thinking_tokens}`)",
                f"- **Verdict:** {r.why}",
                f"- **Guidance note:** {r.guidance_note or '(none)'}",
                "",
                "```",
                (r.text or "")[:1200],
                "```",
                "",
            ]
        (self.res_dir / f"samples_round_{round_num:04d}.md").write_text("\n".join(lines), encoding="utf-8")

    def _write_summary_md(self, history: list[dict[str, Any]], state: dict[str, Any]) -> None:
        lines = [
            f"# Training Summary: `{self.cfg.name}` (Variant {self.cfg.variant})",
            "",
            f"- **Rounds completed:** {state['round']}",
            f"- **Best val reward:** {state['best_val_reward']:.4f} (round {state['best_round']})",
            f"- **Rollbacks:** {state['rollbacks']}",
            f"- **Current guidance lambda:** {state['current_lambda']}",
            "",
            "| Round | Avg Reward | Pass Rate | Mean Tokens | Shift | Diversity | Grad Norm | Metal GB | Val Reward |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for m in history[-25:]:
            val_s = f"{m['val_reward']:.3f}" if m.get("val_reward") is not None else "—"
            lines.append(
                f"| {m['round']} | {m['avg_reward']:.3f} | {m['pass_rate']:.1%} | {m['mean_tokens']:.0f} | "
                f"{m.get('policy_shift_after_update', 0):.4f} | {m['answer_diversity']:.3f} | "
                f"{m.get('grad_norm', 0):.3f} | {m.get('peak_metal_gb', 0):.2f} | {val_s} |"
            )
        (self.res_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _score(self, items: list[tuple[dict[str, Any], dict[str, Any]]], variant_idx: int) -> list[Any]:
        """Score answers. If the judge has to run, the trained model steps out of memory and comes back."""
        away = False

        def step_out() -> None:
            nonlocal away
            if getattr(self.backend, "requires_phase_unload", False):
                self.backend.save_adapter(self.ckpt_dir / "current")
                self.backend.unload()
                away = True

        try:
            return score_answers(
                items, cfg=self.cfg.rewards, judge=self.judge_scorer, student=self.student_scorer, baselines=self.baseline_answers,
                use_process_rewards=self.cfg.rl.use_process_rewards, variant_idx=variant_idx, before_models=step_out,
            )
        finally:
            if away:
                self.backend.load(adapter_path=self.ckpt_dir / "current")

    def evaluate_split(self, tasks: list[dict[str, Any]], *, max_tasks: int = 40) -> dict[str, Any]:
        """Greedy answers to the first `max_tasks` unseen tasks. Always the same tasks and the same judge wording."""
        if not tasks:
            return {"count": 0, "avg_reward": 0.0, "pass_rate": 0.0, "by_family": {}}
        items = [(t, generate_group(self.backend, t, 1, temperature=0.0)[0]) for t in tasks[:max_tasks]]
        by_fam: dict[str, list[float]] = collections.defaultdict(list)
        scores = self._score(items, 0)
        for (t, _), rb in zip(items, scores):
            by_fam[t["family"]].append(rb.total)
        return {
            "count": len(items),
            "avg_reward": round(sum(r.total for r in scores) / len(items), 4),
            "pass_rate": round(sum(r.gate for r in scores) / len(items), 4),
            "by_family": {k: round(sum(v) / len(v), 4) for k, v in by_fam.items()},
        }

    def _record(self, task: dict[str, Any], gen: dict[str, Any], rb: Any) -> RolloutRecord:
        n = len(gen["response_ids"])
        own = list(gen.get("model_wrote") or [1] * n)  # 0 where the harness closed the thinking
        guide = rb.gate == 0 and bool(rb.guidance_note)
        failed = [0] * n
        if guide:
            start = 0 if self.cfg.rl.guidance_include_thinking else gen["thinking_tokens"]
            failed = [o if i >= start else 0 for i, o in enumerate(own)]
        encode = getattr(self.backend, "encode_prompt", self.backend.encode)
        return RolloutRecord(
            task_id=task["id"], family=task["family"], job=task["job"],
            prompt_ids=gen["prompt_ids"], response_ids=gen["response_ids"], assistant_mask=own, old_logprobs=gen["old_logprobs"],
            failed_turn_mask=failed, guidance_note=rb.guidance_note,
            teacher_prefix_ids=encode(f"{task['prompt']}\n\n[Feedback: {rb.guidance_note}]") if guide else [],
            text=gen["text"], thinking=gen.get("thinking", ""), total_tokens=gen["total_tokens"], thinking_tokens=gen["thinking_tokens"],
            reward=rb.total, gate=rb.gate, code_score=rb.code_score, why=rb.why, failure_tags=rb.failure_tags, trace=gen.get("trace") or [],
        )

    def run(self, *, resume: bool = False, max_rounds_override: Optional[int] = None) -> dict[str, Any]:
        kw = dict(judge=self.judge_scorer, student=self.student_scorer, baselines=self.baseline_answers)
        pool = self.train_tasks if isinstance(self.train_tasks, TaskPool) else None
        usable, left_out = usable_tasks(self.train_tasks if pool is None else pool.rows, **kw)
        self.train_tasks = usable if pool is None else pool.only(usable)
        self.val_tasks, _ = usable_tasks(self.val_tasks, **kw)
        print(f"Training on {len(self.train_tasks)} tasks, validating on {len(self.val_tasks)}. Left out: {left_out or 'none'}", flush=True)
        if not self.train_tasks:
            raise ValueError(
                f"No task to train on. Left out for scoring: {left_out or 'none'}. "
                f"Tasks outside data.pass_rate_band {self.cfg.data.pass_rate_band} (too hard or already solved) were dropped on loading."
            )
        state = self._load_state() if resume else self._fresh_state()
        if resume and state["last_good_round"] > 0:
            ckpt = self.ckpt_dir / f"round_{state['last_good_round']:04d}"
            self.backend.load(adapter_path=ckpt if ckpt.exists() else None)
        else:
            self.backend.load(adapter_path=None)
            if not resume and self.metrics_path.exists():
                self.metrics_path.unlink()

        target_rounds = max_rounds_override if max_rounds_override is not None else self.cfg.rl.max_rounds
        history: list[dict[str, Any]] = []
        if resume and self.metrics_path.exists():
            history = [json.loads(l) for l in self.metrics_path.read_text(encoding="utf-8").splitlines() if l.strip()]

        k_rollouts = self.cfg.rl.rollouts_per_task
        n_tasks = min(self.cfg.rl.tasks_per_round, len(self.train_tasks))

        for round_num in range(state["round"] + 1, target_rounds + 1):
            pre = self.watchdog.check_before_round()
            if not pre.ok:
                state["stopped_reason"] = pre.reason
                self._save_state(state)
                return {"status": pre.action, "reason": pre.reason, "state": state}

            t_round = time.monotonic()
            # Seeded by the round, so a resumed run does not repeat the tasks of round 1.
            pick = random.Random(f"{self.cfg.seed}:{round_num}:{state['rollbacks']}")
            rates = state.setdefault("pass_rates", {})
            batch_tasks = self.train_tasks.sample(n_tasks, pick, rates) if isinstance(self.train_tasks, TaskPool) else pick.sample(self.train_tasks, n_tasks)

            # Save pre-step backup adapter if round 1 hasn't saved one yet
            if round_num == 1 and state["last_good_round"] == 0:
                self.backend.save_adapter(self.ckpt_dir / "round_0000")

            items = [(t, gen) for t in batch_tasks for gen in generate_group(self.backend, t, k_rollouts)]
            flat_rollouts = [self._record(t, g, rb) for (t, g), rb in zip(items, self._score(items, round_num))]
            update_pass_rates(rates, [(r.job, r.gate) for r in flat_rollouts])
            groups = [flat_rollouts[i:i + k_rollouts] for i in range(0, len(flat_rollouts), k_rollouts)]
            by_fam_r: dict[str, list[float]] = collections.defaultdict(list)
            by_fam_p: dict[str, list[int]] = collections.defaultdict(list)
            for r in flat_rollouts:
                by_fam_r[r.family].append(r.reward)
                by_fam_p[r.family].append(r.gate)

            # Step 5: Chunked GSPO + Targeted Guidance update
            self.cfg.rl.guidance_lambda = float(state["current_lambda"])
            lr = state.setdefault("lr_scale", 1.0) * learning_rate_for_round(round_num - 1, self.cfg.rl.learning_rate, self.cfg.rl.warmup_rounds)
            train_stats = self.backend.train_round(groups, lr=lr)

            div = answer_diversity([r.text for r in flat_rollouts])
            avg_r = sum(r.reward for r in flat_rollouts) / max(len(flat_rollouts), 1)
            pass_r = sum(r.gate for r in flat_rollouts) / max(len(flat_rollouts), 1)
            mean_tok = sum(r.total_tokens for r in flat_rollouts) / max(len(flat_rollouts), 1)
            mean_think = sum(r.thinking_tokens for r in flat_rollouts) / max(len(flat_rollouts), 1)

            round_metrics: dict[str, Any] = {
                "round": round_num,
                "lr": lr,
                "guidance_lambda": self.cfg.rl.guidance_lambda,
                "attempts": len(flat_rollouts),
                "avg_reward": round(avg_r, 4),
                "pass_rate": round(pass_r, 4),
                "mean_tokens": round(mean_tok, 1),
                "mean_thinking_tokens": round(mean_think, 1),
                "truncated": sum(bool(g.get("truncated")) for _, g in items),
                "answer_diversity": div,
                "batch_example_repetition": detect_batch_example_repetition([r.text for r in flat_rollouts]),
                "reward_by_family": {k: round(sum(v) / len(v), 4) for k, v in by_fam_r.items()},
                "jobs": sorted(r["job"] for r in batch_tasks),
                "pass_by_family": {k: round(sum(v) / len(v), 4) for k, v in by_fam_p.items()},
                **train_stats,
                "round_seconds": round(time.monotonic() - t_round, 2),
                "val_reward": None,
                "rolled_back": False,
            }

            # Step 6: Post-round safety check + automatic rollback on instability
            post = self.watchdog.check_after_round(round_metrics)
            if not post.ok:
                round_metrics["watchdog_action"] = post.action
                round_metrics["watchdog_reason"] = post.reason
                if post.action == "rollback":
                    prev_dir = self.ckpt_dir / f"round_{state['last_good_round']:04d}"
                    if prev_dir.exists():
                        self.backend.load_adapter(prev_dir)
                    state["rollbacks"] += 1
                    state["current_lambda"] = round(state["current_lambda"] * 0.5, 5)
                    state["lr_scale"] *= 0.5
                    round_metrics["rolled_back"] = True
                with self.metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(round_metrics) + "\n")
                history.append(round_metrics)
                self._write_summary_md(history, state)
                self._save_state(state)
                if post.action == "stop_memory":
                    return {"status": "stop_memory", "reason": post.reason, "state": state}
                continue

            # Step 7: Save round checkpoint
            round_dir = self.ckpt_dir / f"round_{round_num:04d}"
            self.backend.save_adapter(round_dir)
            keep = {round_num, state["best_round"], round_num - 1}
            if not self.cfg.ops.save_every_round:
                for old in self.ckpt_dir.glob("round_*"):
                    if int(old.name.split("_")[1]) not in keep:
                        shutil.rmtree(old)
            state["round"] = round_num
            state["last_good_round"] = round_num

            # Step 8: Periodic unseen validation & best-checkpoint tracking
            if self.val_tasks and (round_num % self.cfg.ops.eval_every_rounds == 0 or round_num == target_rounds):
                val_res = self.evaluate_split(self.val_tasks)
                round_metrics["val_reward"] = val_res["avg_reward"]
                round_metrics["val_pass_rate"] = val_res["pass_rate"]
                if val_res["avg_reward"] > state["best_val_reward"]:
                    state["best_val_reward"] = val_res["avg_reward"]
                    state["best_round"] = round_num
                    best_dir = self.ckpt_dir / "best"
                    if best_dir.exists():
                        shutil.rmtree(best_dir)
                    self.backend.save_adapter(best_dir)

            with self.metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(round_metrics) + "\n")
            history.append(round_metrics)
            self._write_samples_md(round_num, flat_rollouts)
            self._write_summary_md(history, state)
            self._save_state(state)

        return {"status": "completed", "state": state, "rounds_run": len(history)}
