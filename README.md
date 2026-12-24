# Qwen4 RL harness

Trains a small adapter (QLoRA) for `mlx-community/Qwen4-35B-A3B-4bit` on one Apple Silicon Mac, with reinforcement
learning: the model answers a task several times, the answers are scored, and the better ones are made more likely.
It is meant for teaching material: explanations, narration and HTML tagging, widgets, Manim films, whiteboards.

Setup and every command are in [REMOTE_RUNBOOK.md](REMOTE_RUNBOOK.md). What is left to do, in order, is in
[HANDOVER.md](HANDOVER.md). `./get_tasks.sh` downloads the ready-made tasks from the
[release](https://github.com/edgentai/qwen-rl-harness/releases/tag/tasks-v1).

## The one rule about rewards

| Kind of job | Examples | What gives the reward |
|---|---|---|
| Code can prove the answer | calculations, widgets run in Chrome, HTML structure, worked boards, Manim scenes with a known result | the check |
| Code can only find faults | explanations, analogies, film plans, narration | a judge model, and only after it agreed with a person on at least 80% of 100 or more pairs |

Without a calibrated judge the second kind is left out of training, and the run says how many tasks it left out.
A missing tool (Chrome, Node, Manim) also leaves tasks out. It never counts as a pass or a fail.

## How it learns

- **GSPO**, a form of GRPO that compares whole answers, which suits a mixture-of-experts model.
- **Targeted guidance** (optional): a failed answer is also pulled toward what the model itself would write after
  reading a one-line note about the fault.
- The 4-bit weights, the router and the n-gram table stay frozen.
- Long answers are learned in pieces of `rl.piece_size` tokens. Memory depends on the piece, not on the answer.
- After each step the change is measured again. Too large, and the step is undone and the learning rate halved.

## Data

[SOURCES.md](SOURCES.md) lists about 2,000 open texts in 26 subjects with their links: books, course repositories,
review articles, articles written for children, school textbooks, country profiles, health topics.

- Only openly licensed sources (CC0, CC BY, MIT, BSD, Apache, public domain). The licence is read again when a text is
  downloaded, and `qwen_rl/provenance.py` refuses anything else. The lists are `configs/sources/*.tsv` and
  `configs/sources_manifest.yaml`.
- In `SOURCES.md`, repositories are pinned to commits from before 30 November 2022 and articles are from 2022 or earlier,
  so that no text was written by a chat model. The older manifest also has some later arXiv papers by named authors.
- No student data. No text written by another AI model in training.
- The cases written by hand in `qwen_rl/generator/jobs` are a separate test set and are refused in training.

## Tasks

`build-tasks` makes hundreds of thousands of tasks out of two things:

- **Passages** of those texts: teach this, put it at the board, plan a film of it, turn it into tagged HTML, quote it.
- **Problems** made by about 190 rules (`qwen_rl/generator/problems`), from fractions and tides to drug doses, vote
  counts, gear trains and attention heads. Each draw has new numbers and a known answer, so the same problem can be asked
  as a calculation, a mistake to find, a widget to build, an animation or a worked board.

Learners are put together from 11 stages (primary school to expert in another field) and about 60 people with a goal, a
gap, a typical wrong idea, a language level and a time budget, chosen to fit the subject.

| Area | Share |
|---|---|
| explanations | 45% |
| HTML tagging and narration | 10% |
| widgets | 12.5% |
| films | 10% |
| whiteboard | 12.5% |
| calculation, checking, editing, planning | 10% |

(These are the shares of `open_wide_v1.jsonl`.)

What the builder guarantees, and writes in its report:

- No prompt twice, and no case twice with only another learner.
- Whole books, and whole problem rules, are kept apart for validation and testing. One subject (biology) and one learner
  stage (class 8) are never trained on.
- No subject above 10%, no book above 3%, no rule above 200 tasks in one kind of job.
- A part that runs out of new tasks says so. Nothing is padded with repeats.

### The whiteboard file

`tasks/whiteboard_v1.jsonl` is a second file, made by `build-whiteboard-tasks`, for the whiteboard alone. It has block
diagrams, tables, schedules, networks and bar charts from 85 rules (`qwen_rl/generator/pictures`): a RAG system, an
agent's loop, a decoder block, a U-Net, prefill and decoding, a web service, edit distance, Bellman-Ford, pipelines,
training memory, and as many from outside computing. Code knows what each picture must show, so no judge is needed.

| Job | The model has to | Checked by code |
|---|---|---|
| `board_system`, `board_table`, `board_schedule`, `board_network`, `board_amounts` | draw and explain it, growing over several beats | every part, frame, arrow, cell, bar and route; each calculation; the layout |
| `board_fix_fact` | find the one mistake in a finished board, or say there is none | the corrected board as a whole |
| `board_fix_layout` | repair a script the board refuses | layout is clean, content unchanged |
| `board_ask_part` | answer a question about one part without wiping the drawing | the right part is marked, the calculation is there |

**Depth.** These checks say nothing about how good the explanation is. A second group of tasks in the same file asks for
the reasons, on 86 topics (`qwen_rl/generator/pictures/depth.py`) from LLM training, retrieval, agents, inference, deep
learning, algebra, calculus, system design, statistics, GPU work and algorithms:

| Job | The model has to | Reward |
|---|---|---|
| `board_deep` | give a full lesson, so that the learner can do it alone | judge, or the simulated student with new numbers |
| `board_why` | answer one "why" with the real reason | judge |
| `board_breaks` | show what happens when one condition changes | judge |
| `board_myth` | show with a case where a wrong belief fails | judge |
| `board_deepen` | add the missing reasons to a correct but shallow board | judge |
| `board_derive` | show where a bare result comes from | code |

Code first throws out answers with a false calculation, a missing one or a broken layout. The judge then gets the topic's
own points as a checklist in the task's `rubric` (also in `hidden.points`); they are not in the prompt. A judge that only
sees "which is better?" tends to reward length, so any judge used here has to read `rubric`.

## How a run uses so many tasks

No run gets through all of them, and it does not need to. With `pass_rate_band: null` (`configs/wide_*.yaml`) the
trainer keeps only an index in memory and draws the next tasks by area, by job and by subject. A job that the model
passes about half of the time comes up most; one it always or never passes comes up rarely.

## Limits

- Each task is one prompt and one answer. There is no tool use across turns.
- Qwen4 support comes from an mlx-lm pull request that is not released yet; `pyproject.toml` pins the tested commit.
- Training has been tested end to end on a tiny Qwen4 with random weights. The full model needs the memory test first.

## Tests

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[studio,dev]" && .venv/bin/pytest
```
