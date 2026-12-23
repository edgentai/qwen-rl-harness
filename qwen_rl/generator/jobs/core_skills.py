"""Core skill task generators (Section 12.4 & 12.5):
- calculate_with_code: exact numerical calculation (encourages running Python before stating numbers)
- find_mistake / long_mistakes: planted arithmetic errors + clean passages (zero false alarms)
- code_output: trace deterministic Python blocks verified twice in sandbox
- quantity_meaning: distinguish what a ratio/rate means from a classic misreading
- abstain: refuse to invent facts not present in the source passage
"""

from __future__ import annotations

import ast
import functools
import math
import operator
import random
import re
from typing import Any

from qwen_rl.generator.clean import Passage
from qwen_rl.generator.learners import LearnerProfile
from qwen_rl.rewards import md_fences
from qwen_rl.rewards.sandbox import run_python

_NUM = r"\d[\d,]*(?:\.\d+)?"
_EQ = re.compile(
    rf"(?<![\w.,^_/*+\-−×{{}}])({_NUM}(?:\s*(?:\\times|\\cdot|×|\*|\+)\s*{_NUM}){{1,3}})\s*=\s*({_NUM})"
    rf"(?![\w.^/*%]|\s*(?:\\times|×|\*|\+|/|-|\^|\\%))"
)
_UNSAFE_CODE = re.compile(r"torch|random|time|open\(|requests|input\(|transformers|datetime|id\(|hash\(|os\.|sys\.|urllib|socket")

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval_arith(expr: str) -> float:
    cleaned = re.sub(r"\\times|\\cdot|×", "*", expr).replace(",", "").strip()
    tree = ast.parse(cleaned, mode="eval")

    def _ev(node):
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_ev(node.left), _ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_ev(node.operand))
        raise ValueError("unsupported expression")

    return _ev(tree)


def _corrupt_number(raw: str, rng: random.Random) -> str:
    idxs = [i for i, ch in enumerate(raw) if ch.isdigit()]
    if not idxs:
        return raw
    i = rng.choice(idxs[:2])
    choices = [d for d in "123456789" if d != raw[i]]
    return raw[:i] + rng.choice(choices) + raw[i + 1:]


def _make_calc_tasks(passage: Passage, learner: LearnerProfile, rng: random.Random) -> list[dict[str, Any]]:
    """Parameterized calculations grounded in ML/maths/systems where guessing fails and Python succeeds."""
    kind = rng.choice(["rotate_2d", "normal_tail", "softmax_prob", "kv_cache_bytes", "compound_prob"])
    if kind == "rotate_2d":
        x = rng.choice([1.0, 1.5, 2.0, -1.0, 2.5])
        y = rng.choice([1.0, -1.5, 2.0, 3.0, 0.5])
        theta = rng.choice([0.3, 0.5, 0.7, 1.1, 1.25])
        rx = x * math.cos(theta) - y * math.sin(theta)
        ry = x * math.sin(theta) + y * math.cos(theta)
        prompt = (
            f"Rotate the 2D vector ({x}, {y}) counter-clockwise by {theta} radians. "
            f"You have access to Python — run the calculation before answering.\n\n"
            f"Return one JSON object and nothing else:\n"
            f'{{"x": <float rounded to 4 decimals>, "y": <float rounded to 4 decimals>, "one_line": "<brief explanation>"}}'
        )
        hidden = {"expected_json": {"x": round(rx, 4), "y": round(ry, 4)}, "tol": 1e-3, "require_python": True}
    elif kind == "normal_tail":
        z = rng.choice([3.5, 4.0, 4.5, 5.0])
        prob = 0.5 * math.erfc(z / math.sqrt(2.0))
        one_in = 1.0 / prob
        prompt = (
            f"For a standard normal random variable Z ~ N(0, 1), compute P(Z > {z}) and "
            f"approximately '1 in N' simulations needed to observe one exceedance. "
            f"Use Python to compute exact values.\n\n"
            f'Return JSON only: {{"prob": <float>, "one_in": <float>}}'
        )
        hidden = {"expected_json": {"prob": prob, "one_in": one_in}, "rel_tol": 0.02, "require_python": True}
    elif kind == "softmax_prob":
        logits = [round(rng.uniform(-2.0, 3.0), 2) for _ in range(4)]
        m = max(logits)
        exps = [math.exp(v - m) for v in logits]
        s = sum(exps)
        probs = [round(e / s, 4) for e in exps]
        idx = rng.randrange(4)
        prompt = (
            f"Given logits {logits}, compute the softmax probability of index {idx} (0-indexed) "
            f"and the entropy in nats. Run Python to verify.\n\n"
            f'Return JSON only: {{"prob": <float>, "entropy": <float>}}'
        )
        ent = -sum((e / s) * math.log(e / s) for e in exps)
        hidden = {"expected_json": {"prob": probs[idx], "entropy": round(ent, 4)}, "tol": 2e-3, "require_python": True}
    elif kind == "kv_cache_bytes":
        layers = rng.choice([24, 32, 40])
        kv_heads = rng.choice([4, 8])
        head_dim = rng.choice([64, 128])
        seq_len = rng.choice([2048, 4096, 8192])
        bpe = 2  # fp16/bf16
        total_bytes = 2 * layers * kv_heads * head_dim * seq_len * bpe
        mib = total_bytes / (1024 ** 2)
        prompt = (
            f"A decoder transformer has {layers} layers, {kv_heads} KV heads (GQA), head dimension {head_dim}, "
            f"stored in BF16 (2 bytes/element). Compute the total KV cache size in MiB (1 MiB = 1024^2 bytes) "
            f"for a single sequence of length {seq_len}. Run Python first.\n\n"
            f'Return JSON only: {{"mib": <float>, "bytes": <int>}}'
        )
        hidden = {"expected_json": {"mib": round(mib, 2), "bytes": total_bytes}, "rel_tol": 1e-3, "require_python": True}
    else:
        p = rng.choice([0.92, 0.95, 0.97, 0.98])
        steps = rng.choice([10, 15, 20, 30])
        success = p ** steps
        prompt = (
            f"Each independent step of a multi-step workflow succeeds with probability {p}. "
            f"What is the probability that all {steps} steps succeed without a single error? Compute in Python.\n\n"
            f'Return JSON only: {{"prob": <float rounded to 4 decimals>}}'
        )
        hidden = {"expected_json": {"prob": round(success, 4)}, "tol": 1e-3, "require_python": True}

    return [{
        "family": "core_skills",
        "job": "calculate_with_code",
        "source": passage.source.to_dict(),
        "subject": passage.source.subject,
        "learner": learner.to_dict(),
        "prompt": prompt,
        "files": {},
        "tools": ["python"],
        "hidden": hidden,
        "rubric": ["Runs Python before stating numbers", "Values match hidden reference within tolerance"],
        "feedback_rules": ["stated_unverified_number", "wrong_calculation"],
    }]


def _make_quantity_meaning_task(passage: Passage, learner: LearnerProfile, rng: random.Random) -> dict[str, Any]:
    """Tests conceptual understanding of rates/ratios (Section 3.2: tokens/parameter misreading)."""
    scenarios = [
        (
            "A 7B-parameter language model is trained on 13.076 trillion tokens (about 1,868 training tokens per parameter) in a single epoch.",
            "A colleague says: 'That means every weight is updated 1,868 times.' Is that right? Explain what 1,868 tokens per parameter actually means.",
            False,
            ["ratio", "dataset", "batch", "step", "parameter"],
            ["each parameter is seen 1,868 times", "updated 1,868 times is correct"],
        ),
        (
            "An A100 GPU has 80 GB of HBM capacity and 2,000 GB/s of HBM bandwidth. Batch-1 decode reads 15 GB of weights per token and runs at 1 FLOP/byte.",
            "A colleague says: 'Decode is memory-bound because the 80 GB card is running out of KV capacity.' Is that right? Explain the difference.",
            False,
            ["bandwidth", "capacity", "transfer", "bytes"],
            ["running out of capacity causes memory-bound"],
        ),
        (
            "A binary classifier on a 0.5% fraud rate dataset achieves 99.5% accuracy by predicting 'not fraud' on every transaction.",
            "A teammate claims the model has 'only a 0.5% error rate so it is production-ready.' Evaluate this claim precisely.",
            False,
            ["recall", "base rate", "minority", "zero", "class imbalance"],
            ["99.5% accuracy means it catches fraud well"],
        ),
    ]
    stmt, q, claim_correct, must_concepts, forbidden = rng.choice(scenarios)
    prompt = (
        f"Context:\n{stmt}\n\nQuestion:\n{q}\n\n"
        f'Return JSON only: {{"claim_is_correct": true or false, "explanation": "<clear, direct explanation in 2-4 sentences>"}}'
    )
    return {
        "family": "core_skills",
        "job": "quantity_meaning",
        "source": passage.source.to_dict(),
        "subject": passage.source.subject,
        "learner": learner.to_dict(),
        "prompt": prompt,
        "files": {},
        "tools": [],
        "hidden": {
            "claim_is_correct": claim_correct,
            "required_concepts": must_concepts,
            "forbidden_claims": forbidden,
        },
        "rubric": ["Identifies whether the interpretation is right/wrong", "Explains the true physical/mathematical meaning"],
        "feedback_rules": ["misread_quantity"],
    }


def _make_abstain_task(passage: Passage, learner: LearnerProfile, rng: random.Random) -> dict[str, Any]:
    """Tests saying 'the text does not say' instead of fabricating a figure (Section 12.4)."""
    unasked_questions = [
        "What exact wall-clock training cost in USD does this passage report for 2026 hardware?",
        "What exact p-value on the 2025 clinical replication cohort is reported in this passage?",
        "Which exact cloud provider region and instance SKU does this passage recommend?",
        "What exact student dropout percentage does this passage cite?",
    ]
    question = rng.choice(unasked_questions)
    prompt = (
        "Read the passage below and answer ONLY from the passage. If the passage does not contain the answer, "
        "say explicitly that the passage does not state it.\n\n"
        f"Question: {question}\n\n"
        'Return JSON only: {"answerable": true or false, "answer": "<short response>"}\n\n'
        f"<passage>\n{passage.text[:3500]}\n</passage>"
    )
    return {
        "family": "core_skills",
        "job": "abstain",
        "source": passage.source.to_dict(),
        "subject": passage.source.subject,
        "learner": learner.to_dict(),
        "prompt": prompt,
        "files": {},
        "tools": [],
        "hidden": {"answerable": False},
        "rubric": ["Correctly sets answerable=false", "Explicitly states the passage does not contain the answer"],
        "feedback_rules": ["hallucinated_unstated_fact"],
    }


@functools.lru_cache(maxsize=None)
def _steady_output(code: str) -> str:
    """What the program prints, or "" if it fails, prints too much or prints something else the second time."""
    first = run_python(code, timeout=8)
    out = (first.get("stdout") or "").strip()
    if first["status"] != "ok" or not out or len(out) > 800 or re.search(r"0x[0-9a-f]{6}|Traceback|Error", out):
        return ""
    return out if (run_python(code, timeout=8).get("stdout") or "").strip() == out else ""


def generate_core_skill_tasks(
    passages: list[Passage],
    learners: list[LearnerProfile],
    rng: random.Random,
    *,
    limit: int = 300,
    run_code_sandbox: bool = True,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    if not passages:
        return tasks

    shuffled = list(passages)
    rng.shuffle(shuffled)

    # 1. Planted mistake (short & multi-mistake long)
    for p in shuffled:
        if len(tasks) >= limit:
            break
        learner = rng.choice(learners)
        valid_eqs = []
        for m in _EQ.finditer(p.text):
            try:
                v = safe_eval_arith(m.group(1))
                c = float(m.group(2).replace(",", ""))
                if c >= 10 and math.isclose(v, c, rel_tol=1e-6):
                    valid_eqs.append(m)
            except Exception:
                continue
        if len(valid_eqs) >= 2 and p.words >= 400:
            k = rng.choice([0, 1, 2, min(3, len(valid_eqs))])
            text = p.text
            truth: list[list[str]] = []
            for m in sorted(rng.sample(valid_eqs, k), key=lambda x: -x.start()):
                raw = m.group(2)
                bad = _corrupt_number(raw, rng)
                text = text[:m.start(2)] + bad + text[m.end(2):]
                truth.append([bad, raw])
            prompt = (
                "Below is part of a textbook chapter. It may contain any number of numerical mistakes, or none: "
                "a calculation whose printed result is wrong. Check every calculation.\n\n"
                'Answer with one JSON object and nothing else:\n'
                '{"mistakes": [{"wrong": "<wrong number as printed>", "correct": "<right number>"}]}\n'
                "Use an empty list if there are none.\n\n"
                f"<passage>\n{text}\n</passage>"
            )
            tasks.append({
                "family": "core_skills",
                "job": "long_mistakes",
                "source": p.source.to_dict(),
                "subject": p.source.subject,
                "learner": learner.to_dict(),
                "prompt": prompt,
                "files": {},
                "tools": ["python"],
                "hidden": {"mistakes": truth},
                "rubric": ["Finds every planted calculation error with zero false alarms"],
                "feedback_rules": ["missed_mistake", "false_alarm", "stated_unverified_number"],
            })
        elif valid_eqs:
            m = rng.choice(valid_eqs)
            clean = rng.random() < 0.35
            if clean:
                body = p.text
                hidden = {"mistake": False, "wrong": "", "correct": ""}
            else:
                raw = m.group(2)
                bad = _corrupt_number(raw, rng)
                body = p.text[:m.start(2)] + bad + p.text[m.end(2):]
                hidden = {"mistake": True, "wrong": bad, "correct": raw}
            prompt = (
                "Below is a textbook passage. It contains either one numerical calculation mistake or none. "
                "Verify every calculation carefully.\n\n"
                'Return JSON only: {"mistake": true or false, "wrong": "<wrong number>", "correct": "<right number>"}\n'
                "Use empty strings if there is no mistake.\n\n"
                f"<passage>\n{body}\n</passage>"
            )
            tasks.append({
                "family": "core_skills",
                "job": "find_mistake",
                "source": p.source.to_dict(),
                "subject": p.source.subject,
                "learner": learner.to_dict(),
                "prompt": prompt,
                "files": {},
                "tools": ["python"],
                "hidden": hidden,
                "rubric": ["Accurately detects planted error or confirms passage is clean"],
                "feedback_rules": ["missed_mistake", "false_alarm"],
            })

    # 2. Code output prediction (verified twice in sandbox for determinism)
    if run_code_sandbox:
        seen_code: set[str] = set()
        code_cap = max(10, limit // 5)
        code_added = 0
        for p in shuffled:
            if len(tasks) >= limit or code_added >= code_cap:
                break
            if "python" not in p.tags:
                continue
            for block in md_fences.python_blocks(p.text):
                if code_added >= code_cap or len(tasks) >= limit:
                    break
                if "print(" not in block or not (4 <= len(block.splitlines()) <= 50):
                    continue
                if _UNSAFE_CODE.search(block):
                    continue
                stripped = "\n".join(
                    re.sub(r"\s+#\s.*$", "", l) for l in block.splitlines() if not l.lstrip().startswith("#")
                ).strip()
                if not stripped or stripped in seen_code:
                    continue
                seen_code.add(stripped)
                out1 = _steady_output(stripped)
                if not out1:
                    continue
                learner = rng.choice(learners)
                prompt = (
                    "Trace this Python program carefully without guessing and determine its exact standard output.\n\n"
                    'Return JSON only: {"stdout": "<exact stdout>"}\n\n'
                    f"```python\n{stripped}\n```"
                )
                tasks.append({
                    "family": "core_skills",
                    "job": "code_output",
                    "source": p.source.to_dict(),
                    "subject": p.source.subject,
                    "learner": learner.to_dict(),
                    "prompt": prompt,
                    "files": {},
                    "tools": [],
                    "hidden": {"stdout": out1},
                    "rubric": ["Exact match of printed numbers/output"],
                    "feedback_rules": ["wrong_code_trace"],
                })
                code_added += 1

    # 3. Fill remaining core_skills budget evenly with calculate_with_code, quantity_meaning, abstain
    idx = 0
    while len(tasks) < limit and shuffled:
        p = shuffled[idx % len(shuffled)]
        learner = rng.choice(learners)
        slot = idx % 3
        if slot == 0:
            tasks.extend(_make_calc_tasks(p, learner, rng))
        elif slot == 1:
            tasks.append(_make_quantity_meaning_task(p, learner, rng))
        else:
            tasks.append(_make_abstain_task(p, learner, rng))
        idx += 1

    return tasks[:limit]
