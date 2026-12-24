"""Unified `qwen-rl` CLI for local development and remote Mac Studio operation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from qwen_rl.config import load_train_config
from qwen_rl.eval.baseline import load_baseline_answers, run_baseline_sweep
from qwen_rl.eval.blind_pack import generate_blind_pack
from qwen_rl.eval.calibrate import calibrate_judge, calibration_passed
from qwen_rl.eval.probe import run_wide_probe
from qwen_rl.eval.unseen import evaluate_model_on_split
from qwen_rl.generator.fetch import fetch_all
from qwen_rl.generator.open_sources import KINDS, fetch_open_sources, sources_markdown
from qwen_rl.generator.pipeline import build_tasks_file
from qwen_rl.rewards.judge import OpenPairwiseJudge
from qwen_rl.rewards.local_model import LocalChatModel
from qwen_rl.rewards.scorer import audit_tasks_scorers, audit_w1_w8_regressions
from qwen_rl.rewards.student import SimulatedStudent
from qwen_rl.train.doctor import run_doctor
from qwen_rl.train.loop import RLTrainingLoop, load_tasks_jsonl
from qwen_rl.train.pool import TaskPool
from qwen_rl.train.memory_test import run_stage0_memory_test
from qwen_rl.train.mlx_backend import MLXQLoRABackend, run_mlx_synthetic_smoke
from qwen_rl.train.numpy_backend import TinyNumPyLoRABackend


def _print_json(obj: dict) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qwen-rl", description="Qwen4 RL post-training harness for Apple Silicon")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Run Mac Studio preflight environment & Metal diagnostics")
    p_doc.add_argument("--tts-url", default=None, help="Optional health URL of a service that shares this Mac")
    p_doc.add_argument("--output", default=None)

    p_fetch = sub.add_parser("fetch-sources", help="Download pinned GREEN open sources from manifest")
    p_fetch.add_argument("--manifest", default="configs/sources_manifest.yaml")
    p_fetch.add_argument("--out", default="sources")
    p_fetch.add_argument("--skip-arxiv", action="store_true")
    p_fetch.add_argument("--only", default="", help=f"Comma-separated: manifest, {', '.join(KINDS)}. Default: all")

    p_list = sub.add_parser("list-sources", help="Write SOURCES.md: every link of configs/sources by subject")
    p_list.add_argument("--out", default="SOURCES.md")

    p_show = sub.add_parser("show-tasks", help="Print a few tasks of a task file, to read them")
    p_show.add_argument("--tasks", required=True)
    p_show.add_argument("--job", default=None)
    p_show.add_argument("--subject", default=None)
    p_show.add_argument("--split", default=None)
    p_show.add_argument("--count", type=int, default=5)
    p_show.add_argument("--seed", type=int, default=0)

    p_pict = sub.add_parser("build-whiteboard-tasks", help="Whiteboard tasks: pictures known to code, and deep explanations for a judge. Needs Node, no sources")
    p_pict.add_argument("--out", default="tasks/whiteboard_v1.jsonl")
    p_pict.add_argument("--scale", type=float, default=1.0, help="1 is the full size; 0.05 is enough for a first look")
    p_pict.add_argument("--seed", type=int, default=42)

    p_build = sub.add_parser("build-tasks", help="Clean GREEN sources and generate verified RL tasks JSONL")
    p_build.add_argument("--sources-dir", required=True, nargs="+")
    p_build.add_argument("--out", default="tasks/pilot_open_v1.jsonl")
    p_build.add_argument("--target-count", type=int, default=300_000, help="The report says how many were made and what ran out")
    p_build.add_argument("--seed", type=int, default=42)
    p_build.add_argument("--heldout-subject", default="biology")
    p_build.add_argument("--heldout-learner", default="class_8")
    p_build.add_argument("--report", default="results/tasks_report.json")
    p_build.add_argument("--no-sandbox-code", action="store_true")
    p_build.add_argument("--probe", action="store_true", help="Build Step 1b 100-task Wide Probe (20 per area)")
    p_build.add_argument("--probe-per-area", type=int, default=20)

    p_probe = sub.add_parser("probe", help="Step 1b Small Wide Probe: 100 tasks (20x5 areas) x K=4 attempts")
    p_probe.add_argument("--sources-dir", default=None)
    p_probe.add_argument("--tasks", default=None)
    p_probe.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit")
    p_probe.add_argument("--per-area", type=int, default=20)
    p_probe.add_argument("--rollouts", type=int, default=4)
    p_probe.add_argument("--out-dir", default="results/wide_probe")
    p_probe.add_argument("--seed", type=int, default=101)
    p_probe.add_argument("--backend", choices=["mlx", "numpy"], default="mlx")

    p_audit = sub.add_parser("audit-scorers", help="Verify golden answers pass and cheating answers fail (Section 13.5)")
    p_audit.add_argument("--tasks", required=True)
    p_audit.add_argument("--output", default=None)
    p_audit.add_argument("--sample", type=int, default=None, help="Audit this many tasks, spread over all jobs and subjects")

    p_smk = sub.add_parser("smoke-mlx", help="15-second real MLX synthetic MoE+ngram+LoRA autograd verification")
    p_smk.add_argument("--output", default=None)

    p_mem = sub.add_parser("memory-test", help="Stage 0 1-hour memory, overfit & adapter parity test on Mac Studio")
    p_mem.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit")
    p_mem.add_argument("--pieces", default="256,512,1024,2048,4096")
    p_mem.add_argument("--context-prefill", type=int, default=6000)
    p_mem.add_argument("--overfit-steps", type=int, default=10)
    p_mem.add_argument("--upper-layers-only", type=int, default=None)
    p_mem.add_argument("--output", default="results/stage0_memory_test.json")

    p_base = sub.add_parser("baseline", help="Stage 1 baseline sweep (K=4) across generated tasks")
    p_base.add_argument("--tasks", required=True)
    p_base.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit")
    p_base.add_argument("--rollouts", type=int, default=4)
    p_base.add_argument("--thinking-budget", type=int, default=6000)
    p_base.add_argument("--out-tasks", required=True)
    p_base.add_argument("--report", default="results/stage1_baseline.json")
    p_base.add_argument("--max-tasks", type=int, default=None)
    p_base.add_argument("--backend", choices=["mlx", "numpy"], default="mlx")

    p_tr = sub.add_parser("train", help="Run on-policy GSPO (+ Targeted Guidance) RL training loop")
    p_tr.add_argument("--config", required=True)
    p_tr.add_argument("--resume", action="store_true")
    p_tr.add_argument("--max-rounds", type=int, default=None)
    p_tr.add_argument("--backend", choices=["mlx", "numpy"], default="mlx")

    p_ev = sub.add_parser("eval", help="Evaluate base or adapted model on a held-out split")
    p_ev.add_argument("--tasks", required=True)
    p_ev.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit")
    p_ev.add_argument("--adapter", default=None)
    p_ev.add_argument("--split", default="val")
    p_ev.add_argument("--max-tasks", type=int, default=None)
    p_ev.add_argument("--report", default="results/eval.json")
    p_ev.add_argument("--backend", choices=["mlx", "numpy"], default="mlx")

    p_bp = sub.add_parser("blind-pack", help="Build a blind A/B review packet from baseline/candidate rollouts")
    p_bp.add_argument("--baseline", required=True)
    p_bp.add_argument("--candidate", default=None)
    p_bp.add_argument("--count", type=int, default=200)
    p_bp.add_argument("--out", default="results/blind_pack.md")
    p_bp.add_argument("--key", default="results/blind_pack_key.json")

    p_cal = sub.add_parser("calibrate-judge", help="Compare the open judge with the mentor's blind labels")
    p_cal.add_argument("--key", default="results/blind_pack_key.json")
    p_cal.add_argument("--labels", required=True, help='JSON: {"pair_0001": "A", ...}')
    p_cal.add_argument("--judge-model", required=True)
    p_cal.add_argument("--out", default="results/judge_calibration.json")

    p_st = sub.add_parser("status", help="Print latest training metrics & state from a results directory")
    p_st.add_argument("--results-dir", required=True)

    args = parser.parse_args(argv)

    if args.cmd == "doctor":
        _print_json(run_doctor(tts_url=args.tts_url, output_path=args.output))
        return 0

    if args.cmd == "fetch-sources":
        only = [x.strip() for x in args.only.split(",") if x.strip()]
        if unknown := set(only) - {"manifest", *KINDS}:
            raise SystemExit(f"unknown source kind: {', '.join(sorted(unknown))}")
        out: dict = {}
        if kinds := [k for k in KINDS if not only or k in only]:
            out["open_sources"] = fetch_open_sources(args.out, only=kinds, say=lambda s: print(s, file=sys.stderr, flush=True))
        if not only or "manifest" in only:
            out["manifest"] = fetch_all(args.manifest, args.out, skip_arxiv=args.skip_arxiv)
        _print_json(out)
        return 0

    if args.cmd == "list-sources":
        Path(args.out).write_text(sources_markdown(), encoding="utf-8")
        print(args.out)
        return 0

    if args.cmd == "show-tasks":
        pool = TaskPool.open(args.tasks, split=args.split)
        rows = [r for r in pool.rows if (not args.job or r["job"] == args.job) and (not args.subject or r["subject"] == args.subject)]
        for t in pool.only(rows).spread(args.count, seed=args.seed):
            print(f"{'=' * 90}\n{t['id']} | {t['area']} | {t['job']} | {t['subject']} | {t['split']} | {t['source']['title']} ({t['source']['licence']})\n\n{t['prompt']}\n\nHidden: {json.dumps(t['hidden'], ensure_ascii=False)[:600]}")
        return 0

    if args.cmd == "build-whiteboard-tasks":
        from qwen_rl.generator.jobs.from_pictures import build_picture_file

        rep = build_picture_file(args.out, seed=args.seed, scale=args.scale, progress=lambda m: print(m, flush=True))
        Path(f"{args.out}.report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0

    if args.cmd == "build-tasks":
        rep = build_tasks_file(
            sources_dir=args.sources_dir,
            out_path=args.out,
            target_count=args.target_count,
            seed=args.seed,
            heldout_subject=args.heldout_subject,
            heldout_learner=args.heldout_learner,
            report_path=args.report,
            run_code_sandbox=not args.no_sandbox_code,
            probe_mode=args.probe,
            probe_per_area=args.probe_per_area,
            progress=lambda s: print(s, file=sys.stderr, flush=True),
        )
        _print_json(rep)
        return 0

    if args.cmd == "probe":
        from qwen_rl.config import ModelConfig, TrainConfig
        cfg = TrainConfig(model=ModelConfig(id=args.model))
        backend = MLXQLoRABackend(cfg) if args.backend == "mlx" else TinyNumPyLoRABackend(cfg)
        rep = run_wide_probe(
            backend=backend,
            out_dir=args.out_dir,
            tasks_path=args.tasks,
            sources_dir=args.sources_dir,
            per_area=args.per_area,
            rollouts_per_task=args.rollouts,
            seed=args.seed,
        )
        _print_json(rep)
        return 0

    if args.cmd == "audit-scorers":
        tasks = TaskPool.open(args.tasks, split=None).spread(args.sample) if args.sample else load_tasks_jsonl(args.tasks, split=None)
        rep = audit_tasks_scorers(tasks)
        w_rep = audit_w1_w8_regressions()
        rep["w1_w8_regressions"] = w_rep
        rep["passed"] = bool(rep["passed"] and w_rep["passed"])
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        _print_json(rep)
        return 0 if rep["passed"] else 1

    if args.cmd == "smoke-mlx":
        rep = run_mlx_synthetic_smoke()
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        _print_json(rep)
        return 0 if rep["ok"] else 1

    if args.cmd == "memory-test":
        pieces = [int(x.strip()) for x in args.pieces.split(",") if x.strip()]
        rep = run_stage0_memory_test(
            model_id=args.model,
            piece_sizes=pieces,
            context_prefill=args.context_prefill,
            overfit_steps=args.overfit_steps,
            upper_layers_only=args.upper_layers_only,
            output_path=args.output,
        )
        _print_json(rep)
        return 0 if not rep["stop_rule_triggered"] else 2

    if args.cmd == "baseline":
        from qwen_rl.config import ModelConfig, TrainConfig
        cfg = TrainConfig(model=ModelConfig(id=args.model, thinking_budget_tokens=args.thinking_budget))
        backend = MLXQLoRABackend(cfg) if args.backend == "mlx" else TinyNumPyLoRABackend(cfg)
        rep = run_baseline_sweep(
            tasks_path=args.tasks,
            backend=backend,
            out_tasks_path=args.out_tasks,
            report_path=args.report,
            rollouts_per_task=args.rollouts,
            max_tasks=args.max_tasks,
        )
        _print_json(rep)
        return 0

    if args.cmd == "train":
        cfg = load_train_config(args.config)
        if cfg.data.pass_rate_band is None:
            train_tasks = TaskPool.open(cfg.data.tasks_path, allowed_families=cfg.data.allowed_families)
            val_rows = TaskPool.open(cfg.data.tasks_path, split="val", allowed_families=cfg.data.allowed_families)
            # Enough for the 40 validation answers after the ones this machine cannot score are left out.
            val_tasks = val_rows.spread(1200, seed=cfg.seed)
        else:
            train_tasks = load_tasks_jsonl(cfg.data.tasks_path, allowed_families=cfg.data.allowed_families, split="train", pass_rate_band=cfg.data.pass_rate_band)
            val_tasks = load_tasks_jsonl(cfg.data.tasks_path, allowed_families=cfg.data.allowed_families, split="val")
        backend = MLXQLoRABackend(cfg) if args.backend == "mlx" else TinyNumPyLoRABackend(cfg)
        judge = student = None
        baselines: dict[str, str] = {}
        rw = cfg.rewards
        if rw.judge_model_id:
            if not calibration_passed(rw.judge_calibration_path, rw.judge_model_id):
                raise SystemExit(f"{rw.judge_model_id} has no passing calibration at {rw.judge_calibration_path}. Run `qwen-rl calibrate-judge` first.")
            if not cfg.data.baseline_answers_path or not Path(cfg.data.baseline_answers_path).exists():
                raise SystemExit("The judge compares with the base model's answers. Run `qwen-rl baseline` first.")
            rw.judge_calibrated = True
            judge = OpenPairwiseJudge(rw.judge_model_id, LocalChatModel(rw.judge_model_id), calibrated=True)
            baselines = load_baseline_answers(cfg.data.baseline_answers_path)
        if rw.student_model_id:
            student = SimulatedStudent(rw.student_model_id, LocalChatModel(rw.student_model_id))
        loop = RLTrainingLoop(cfg, backend, train_tasks, val_tasks, judge_scorer=judge, student_scorer=student, baseline_answers=baselines)
        res = loop.run(resume=args.resume, max_rounds_override=args.max_rounds)
        _print_json(res)
        return 0

    if args.cmd == "eval":
        from qwen_rl.config import ModelConfig, TrainConfig
        cfg = TrainConfig(model=ModelConfig(id=args.model))
        backend = MLXQLoRABackend(cfg) if args.backend == "mlx" else TinyNumPyLoRABackend(cfg)
        rep = evaluate_model_on_split(
            tasks_path=args.tasks,
            backend=backend,
            split=args.split,
            adapter_path=args.adapter,
            max_tasks=args.max_tasks,
            report_path=args.report,
        )
        _print_json(rep)
        return 0

    if args.cmd == "blind-pack":
        base_rows = [json.loads(l) for l in Path(args.baseline).read_text(encoding="utf-8").splitlines() if l.strip()]
        base_rows = [r for r in base_rows if r.get("needs_judge", True) and r.get("text")]
        if not args.candidate:
            # Calibration: only pairs where code sees no fault, so the difference is quality.
            base_rows = [r for r in base_rows if r.get("gate", 1) == 1]
        pairs = []
        if args.candidate:
            cand_rows = {
                r["task_id"]: r for r in (json.loads(l) for l in Path(args.candidate).read_text(encoding="utf-8").splitlines() if l.strip())
            }
            seen = set()
            for r in base_rows:
                tid = r["task_id"]
                if tid in seen or tid not in cand_rows:
                    continue
                seen.add(tid)
                pairs.append({
                    "task_id": tid, "family": r.get("family", ""), "prompt": r.get("prompt", tid), "rubric": r.get("rubric"),
                    "model_a": "base", "answer_a": r.get("text", ""),
                    "model_b": "candidate", "answer_b": cand_rows[tid].get("text", ""),
                })
        else:
            # Pair k=0 vs k=1 attempts from baseline for mentor calibration
            by_tid: dict[str, list[dict]] = {}
            for r in base_rows:
                by_tid.setdefault(r["task_id"], []).append(r)
            for tid, items in by_tid.items():
                if len(items) >= 2:
                    pairs.append({
                        "task_id": tid, "family": items[0].get("family", ""), "prompt": items[0].get("prompt", tid), "rubric": items[0].get("rubric"),
                        "model_a": "rollout_0", "answer_a": items[0].get("text", ""),
                        "model_b": "rollout_1", "answer_b": items[1].get("text", ""),
                    })
        rep = generate_blind_pack(pairs, out_md_path=args.out, key_json_path=args.key, count=args.count)
        _print_json(rep)
        return 0

    if args.cmd == "calibrate-judge":
        judge = OpenPairwiseJudge(args.judge_model, LocalChatModel(args.judge_model))
        rep = calibrate_judge(args.key, args.labels, judge, args.out)
        _print_json(rep)
        return 0 if rep["passed"] else 1

    if args.cmd == "status":
        rdir = Path(args.results_dir)
        mpath = rdir / "metrics.jsonl"
        if not mpath.exists():
            _print_json({"status": "no_metrics_yet", "results_dir": str(rdir)})
            return 0
        rows = [json.loads(l) for l in mpath.read_text(encoding="utf-8").splitlines() if l.strip()]
        _print_json({"rounds_logged": len(rows), "latest": rows[-1] if rows else None})
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
