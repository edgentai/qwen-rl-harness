# Handover: everything still to do, in order

This repository is complete on its own. The person who owns the Mac decides when to free memory and when to start a long
run; everything else is below. Commands are in [REMOTE_RUNBOOK.md](REMOTE_RUNBOOK.md).

## 1. Get ready (no model)

1. `git pull`. Keep local changes to `rl.piece_size`.
2. `WITH_MANIM=1 ./setup_studio.sh`; browser, board and manim must be true in `results/doctor.json`.
3. `./get_tasks.sh` downloads the task files. `fetch-sources` and `build-tasks` are needed only to make new ones.
4. `audit-scorers --tasks tasks/open_wide_v1.jsonl --sample 400` must end with `"passed": true`. The same for
   `tasks/whiteboard_v1.jsonl`.

## 2. First small run (needs the memory)

1. Ask the owner, then unload other models. Write down how to start them again.
2. `memory-test`. Put the recommended size in `rl.piece_size` of the configs. Never change `iogpu.wired_limit_mb`.
3. `baseline` on `tasks/pilot_open_v1.jsonl`, then `eval --split test` on the untrained model. Time ten tasks first.
4. `pilot_a_gspo.yaml` for 3 rounds, then 20 to 50. Only tasks that code can check are used while no judge is set.
5. Stop it once and go on with `--resume`.
6. Look at minutes per round, peak memory, groups that scored all 0 or all 1, and the answers in `samples_round_*.md`.

A run this short shows that the loop works. It does not show that the model got better.

## 3. An automatic judge for explanations

The judge in `qwen_rl/rewards/judge.py` needs about 200 pairs marked by a person. The owner prefers an automatic one.
Build it as a separate mode, on a branch, with tests. It is not in this repository yet.

- **Reviewers:** the frozen base model in three roles: fact checker, the learner of the task, strict teacher.
- **Ranking:** the four attempts and the base model's answer are ranked together, twice, in shuffled order. Where the two
  rankings disagree it is a tie. An attempt that does not beat the base answer earns nothing.
- **Faults need a quote**, and code checks that the quote is in the answer. For a missing step the judge quotes the line
  just before the gap and says what is missing.
- **Exam before its scores count:**
  - answers damaged on purpose (a changed number, a removed step, padding, the wrong learner's version): 90% caught;
  - good answers with no damage: report false alarms;
  - pairs of normal answers to tasks with `hidden.pre_quiz`: report how often it agrees with the simulated student.
- **Outside auditor:** an open model that is not a Qwen, which passes the same exam, compares new answers with the base
  model's every few rounds. Limits for stopping and going back to an earlier checkpoint are in the config.
- Judge replies that are cut off or unreadable are counted and reported, never taken as ties.
- Reports say "automatic judge", never that a person approved it.
- Judging is slow. Measure one round. At 15 minutes a round, 6,000 rounds are 62 days, so start with 100 rounds and mix
  in tasks that code checks.

## 4. The long run

Compare `pilot_a_gspo` and `pilot_b_tg` on the test split. Train on the whole file with the better one: `configs/wide_a.yaml`
or `configs/wide_b.yaml`. It can be stopped and resumed at any time.

## 5. When is it better?

Only on tasks it never trained on: `--split test`, then `--split heldout_subject`. For explanations, compare the answers
blind with the untrained model's. Rising training scores alone prove nothing: read the samples.

## Known limits

- The full model has not been trained with this code yet. Only a tiny Qwen4 with random weights has.
- Test tasks and hidden answers are in the public release. Do not train another model on that file and then test it there.
- Subjects with the fewest training tasks are listed in the release report under `train_by_subject`.
