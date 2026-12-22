# Qwen4 RL harness

Trains a small adapter (QLoRA) for `mlx-community/Qwen4-35B-A3B-4bit` on one Apple Silicon Mac, with reinforcement
learning: the model answers a task several times, the answers are scored, and the better ones are made more likely.
It is meant for teaching material: explanations, narration and HTML tagging, widgets, Manim films, whiteboards.

Setup and every command are in [REMOTE_RUNBOOK.md](REMOTE_RUNBOOK.md).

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

- Only openly licensed sources (CC0, CC BY, MIT, BSD, Apache, public domain), listed in `configs/sources_manifest.yaml`.
  `qwen_rl/provenance.py` refuses anything else.
- No student data. No text written by another AI model in training.
- The cases written by hand in `qwen_rl/generator/jobs` are a separate test set and are refused in training.
- Whole books are kept apart for validation and testing, and one subject is never trained on.

## Limits

- Each task is one prompt and one answer. There is no tool use across turns.
- Qwen4 support comes from an mlx-lm pull request that is not released yet; `pyproject.toml` pins the tested commit.
- Training has been tested end to end on a tiny Qwen4 with random weights. The full model needs the memory test first.

## Tests

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[studio,dev]" && .venv/bin/pytest
```
