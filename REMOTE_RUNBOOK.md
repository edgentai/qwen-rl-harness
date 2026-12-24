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

The quick way is to download the ready-made files, `tasks/open_wide_v1.jsonl` and the small `tasks/pilot_open_v1.jsonl`:

```bash
./get_tasks.sh
```

Then only the audit below is needed. The rest of this section is for making new files.

```bash
caffeinate -i .venv/bin/qwen-rl fetch-sources --out sources/ 2>&1 | tee fetch.log
```

This takes some hours, because each site is asked for one page at a time. It can be stopped and started again: what is
there is kept. "refused" means the open licence was not found on the text itself, and the text is left out; that is
right, leave it. To take one group, add for example `--only github,medlineplus` (groups: `manifest`, `github`,
`gutenberg`, `articles`, `young_minds`, `siyavula`, `medlineplus`). You can build tasks as soon as some are there, and
build again later.

```bash
caffeinate -i .venv/bin/qwen-rl build-tasks --sources-dir sources/ --out tasks/open_wide_v1.jsonl \
  --target-count 300000 --report results/tasks_wide_report.json            # about 10 minutes, 1.5 GB
.venv/bin/qwen-rl audit-scorers --tasks tasks/open_wide_v1.jsonl --sample 400 --output results/scorer_audit.json
.venv/bin/qwen-rl show-tasks --tasks tasks/open_wide_v1.jsonl --count 8    # read some; also --job, --subject, --seed
.venv/bin/qwen-rl build-tasks --sources-dir sources/ --out tasks/pilot_open_v1.jsonl \
  --target-count 2000 --report results/tasks_v1_report.json                # the small file for the pilots
```

In the report, read `total_tasks`, `train_rewarded_by_code`, `train_needs_calibrated_judge`, the balance rules, and
`ran_out` under `parts`. The audit must end with `"passed": true`. Do not build again into a file that a run is using.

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

### The long run

When the pilots have shown which version is better, train on the whole file with `configs/wide_a.yaml` (reward only) or
`configs/wide_b.yaml` (with guidance). Copy the `rl.piece_size` that passed the memory test into it first.

```bash
caffeinate -i .venv/bin/qwen-rl train --config configs/wide_b.yaml --max-rounds 3
caffeinate -i .venv/bin/qwen-rl train --config configs/wide_b.yaml --resume
```

It needs no baseline sweep: `pass_rates` in its state file says how often each job is passed now, and decides what is
practised next. Stop it whenever the Mac is needed and go on with `--resume`.

### The whiteboard alone

`tasks/whiteboard_v1.jsonl` needs Node. Three quarters of it is rewarded by code. The depth tasks (`board_deep`,
`board_why`, `board_breaks`, `board_myth`, `board_deepen`) are left out until a judge is set, see below. Copy the `rl.piece_size`
that passed the memory test into the config first.

```bash
.venv/bin/qwen-rl audit-scorers --tasks tasks/whiteboard_v1.jsonl --sample 400 --output results/whiteboard_audit.json
caffeinate -i .venv/bin/qwen-rl baseline --tasks tasks/whiteboard_v1.jsonl --max-tasks 60 --rollouts 1 \
  --out-tasks tasks/whiteboard_v1_scored.jsonl --report results/whiteboard_baseline.json     # what it can do now
caffeinate -i .venv/bin/qwen-rl train --config configs/whiteboard_b.yaml --max-rounds 3     # whiteboard_a: reward only
caffeinate -i .venv/bin/qwen-rl train --config configs/whiteboard_b.yaml --resume
```

**With the judge, for depth.** Set `rewards.judge_model_id` and `rewards.judge_calibration_path` as in section 6. The
judge compares with an answer of the untrained model, so write those first. `--max-tasks` spreads evenly over the jobs, so
of 2,000 tasks about 700 are depth tasks:

```bash
caffeinate -i .venv/bin/qwen-rl baseline --tasks tasks/whiteboard_v1.jsonl --max-tasks 2000 --rollouts 1 \
  --out-tasks tasks/whiteboard_v1_scored.jsonl --report results/whiteboard_baseline.json
```

The configs already look for them in `results/whiteboard_baseline_rollouts.jsonl`. A judge of your own has to use
`task["rubric"]`. Without a judge, `rewards.student_model_id` alone is enough for most of `board_deep`.

To practise it together with everything else, join the files and give the joined one in `data.tasks_path`:
`cat tasks/open_wide_v1.jsonl tasks/whiteboard_v1.jsonl > tasks/all_v1.jsonl`. Whiteboard work keeps its share of 12.5%.

To make the file again: `.venv/bin/qwen-rl build-whiteboard-tasks`.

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

The judge compares a new answer with one the untrained model gave, so only judged tasks that have such an answer can
train. For the long run, write a few thousand of them first, spread over all jobs and subjects, and give the report in
`data.baseline_answers_path`:

```bash
caffeinate -i .venv/bin/qwen-rl baseline --tasks tasks/open_wide_v1.jsonl --max-tasks 5000 --rollouts 1 \
  --out-tasks tasks/open_wide_v1_scored.jsonl --report results/wide_baseline.json
```

### The simulated student

Many explanation tasks (`teach_problem` and others with a `pre_quiz`) can train without the judge and without anyone
marking pairs. A small open model that is not a Qwen answers fresh problems of the same kind before and after reading the
explanation; the reward is what it learned. Set its id in `rewards.student_model_id`. It has to share the Mac with the
trained model, so run `--max-rounds 3` first and watch the memory in `metrics.jsonl`.

## 7. Is it better?

```bash
.venv/bin/qwen-rl eval --tasks tasks/pilot_open_v1.jsonl --split test --report results/base_test.json
.venv/bin/qwen-rl eval --tasks tasks/pilot_open_v1.jsonl --split test \
  --adapter checkpoints/pilot_b_tg/best --report results/pilot_b_test.json
```

Repeat with `--split heldout_subject`. For explanations, compare the two `_answers.jsonl` files blind with
`blind-pack --baseline … --candidate …`; the code score says nothing about how good they are.
