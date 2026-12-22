# Runbook for the Mac Studio

**Rules**

1. Never change `iogpu.wired_limit_mb`. It has caused kernel panics on this kind of Mac.
2. Before any step that loads the model, stop other large models on the Mac (a Qwen server, a TTS server), and start
   them again afterwards. Agree the time with whoever uses them.
3. Never train on student data, on text written by another AI model, or on sources outside the manifest.
4. Commit only small reports from `results/`. Weights, sources, tasks and raw answers are ignored by git.

## 1. Set up (about 5 to 10 minutes)

```bash
brew install node            # if missing; Google Chrome must be in /Applications
brew install cairo pango pkg-config
WITH_MANIM=1 ./setup_studio.sh
```

It runs the tests and writes `results/doctor.json`. Check there:

- `mlx.qwen4_model_module` is true
- `executed_checks` shows `browser`, `board` and `manim` as true. A false one means those tasks are left out.

If Manim lives in another Python, set `QWEN_RL_MANIM_PYTHON=/path/to/python`.

## 2. Does it fit? (needs the memory free)

```bash
.venv/bin/qwen-rl smoke-mlx --output results/smoke_mlx.json
caffeinate -i .venv/bin/qwen-rl memory-test --output results/stage0_memory_test.json
```

The first real run downloads about 32 GB. The test tries pieces of 256 to 4,096 tokens and stops at the first that
does not fit. Put the size it recommends in `rl.piece_size` in the config files. If nothing fits, try
`--upper-layers-only 20`; if that fails too, stop here. The seconds per step in this report are the only sound basis
for estimating how long training takes.

## 3. Sources and tasks (no model needed)

```bash
.venv/bin/qwen-rl fetch-sources --manifest configs/sources_manifest.yaml --out sources/
.venv/bin/qwen-rl build-tasks --sources-dir sources/ --out tasks/pilot_open_v1.jsonl \
  --target-count 2000 --report results/tasks_v1_report.json
.venv/bin/qwen-rl audit-scorers --tasks tasks/pilot_open_v1.jsonl --output results/scorer_audit.json
```

In the report, read `train_rewarded_by_code`, `train_needs_calibrated_judge` and the balance rules. The audit must
end with `"passed": true`.

## 4. What the model can do before training

```bash
caffeinate -i .venv/bin/qwen-rl probe --sources-dir sources/ --per-area 5 --rollouts 4 --out-dir results/wide_probe
caffeinate -i .venv/bin/qwen-rl baseline --tasks tasks/pilot_open_v1.jsonl --rollouts 4 \
  --out-tasks tasks/pilot_open_v1_scored.jsonl --report results/stage1_baseline.json
```

The probe is short. Time it before starting the baseline, which answers every training task four times. Training
reads the scored file, and uses the tasks that are neither hopeless nor already solved.

## 5. Train on what code can prove

```bash
caffeinate -i .venv/bin/qwen-rl train --config configs/pilot_a_gspo.yaml --max-rounds 3     # a short trial first
caffeinate -i .venv/bin/qwen-rl train --config configs/pilot_a_gspo.yaml --resume
caffeinate -i .venv/bin/qwen-rl train --config configs/pilot_b_tg.yaml                  # the same with guidance
.venv/bin/qwen-rl status --results-dir results/pilot_b_tg
```

The first line printed says how many tasks are used and why others were left out. Read
`results/<name>/samples_round_*.md` as it goes: rising scores with worse answers mean a check is being gamed.

## 6. The judge, for explanations

```bash
.venv/bin/qwen-rl blind-pack --baseline results/stage1_baseline_rollouts.jsonl --count 200 \
  --out results/calibration_200_blind.md --key results/calibration_200_key.json
```

A person reads the pack and writes `labels.json`: `{"pair_0001": "A", "pair_0002": "tie", ...}`. Then, with an open
model that is not a Qwen (it has to share the Mac, so about 24B at 4-bit):

```bash
.venv/bin/qwen-rl calibrate-judge --key results/calibration_200_key.json --labels labels.json \
  --judge-model <open-model> --out results/judge_calibration.json
```

If it passes, set `rewards.judge_model_id` and `rewards.judge_calibration_path` in the config and train again.
If it does not pass, try another judge. Do not lower the bar.

## 7. Is it better?

```bash
.venv/bin/qwen-rl eval --tasks tasks/pilot_open_v1.jsonl --split test --report results/base_test.json
.venv/bin/qwen-rl eval --tasks tasks/pilot_open_v1.jsonl --split test \
  --adapter checkpoints/pilot_b_tg/best --report results/pilot_b_test.json
```

Repeat with `--split heldout_subject`. For explanations, compare the two `_answers.jsonl` files blind with
`blind-pack --baseline … --candidate …`; the code score says nothing about how good they are.
