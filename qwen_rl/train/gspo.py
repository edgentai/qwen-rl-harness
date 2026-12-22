"""GSPO and On-Policy Targeted Guidance math (Section 6 of RL_FINETUNING_GUIDE.md).

Pure-NumPy reference math shared across backends and unit tests:
- Group-normalised advantage A_i = (R_i - mean) / (std + eps), dropping zero-variance groups from GSPO.
- Sequence-level geometric mean ratio s_i(θ) = exp( mean_{t in M_i} (log π_θ - log π_old) ).
- Clipped GSPO objective and exact per-token chunked gradient coefficient c_i.
- Reverse KL(π_student || stopgrad[π_teacher]) — both full-vocab and memory-efficient top-K + tail.
- Answer diversity metric (trigram uniqueness) for early collapse detection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass
class RolloutRecord:
    task_id: str
    family: str
    job: str
    prompt_ids: list[int]
    response_ids: list[int]
    assistant_mask: list[int]          # 1 for model-written tokens M_i, 0 for tool outputs
    old_logprobs: list[float]          # aligned with response_ids
    failed_turn_mask: list[int]        # 1 for tokens in failed turns F_i, else 0
    guidance_note: str = ""
    teacher_prefix_ids: list[int] = field(default_factory=list)   # [x_before_fail, f]
    text: str = ""
    thinking: str = ""
    total_tokens: int = 0
    thinking_tokens: int = 0
    reward: float = 0.0
    gate: int = 0
    code_score: float = 0.0
    why: str = ""
    failure_tags: list[str] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class GSPOStepSpec:
    ratio: float
    advantage: float
    clipped: bool
    loss_value: float
    per_token_coeff: float     # scalar c_i multiplying sum_{t in M_i} log π_θ(y_{i,t})
    kl_from_old: float         # approximate mean (log π_old - log π_θ) over M_i


def compute_group_advantages(rewards: list[float], eps: float = 1e-6) -> tuple[list[float], bool]:
    """Compute normalised group advantages. Returns (advantages, is_zero_variance)."""
    if not rewards:
        return [], True
    arr = np.asarray(rewards, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std())
    if std < 1e-8:
        return [0.0 for _ in rewards], True
    adv = ((arr - mean) / (std + eps)).tolist()
    return adv, False


def compute_gspo_spec(
    cur_logprobs: np.ndarray,
    old_logprobs: np.ndarray,
    assistant_mask: np.ndarray,
    advantage: float,
    *,
    group_size: int,
    clip_eps: float = 0.2,
    max_log_ratio: float = 10.0,
) -> GSPOStepSpec:
    """Compute sequence-level GSPO ratio s_i(θ), clipping state, loss, and exact chunked gradient coeff.

    Proof of chunked gradient equivalence:
        L_i(θ) = - (1/K) * s_i(θ) * A_i   when unclipped
        ∇_θ L_i(θ) = - (A_i * s_i) / (K * |M_i|) * sum_{t in M_i} ∇_θ log π_θ(y_{i,t})
    Treating c_i = -(A_i * s_i) / (K * |M_i|) as a stop-grad scalar obtained from a no-grad pass
    lets each chunk P_j contribute c_i * sum_{t in P_j ∩ M_i} ∇_θ log π_θ(y_{i,t}), whose sum
    across chunks equals the exact full-sequence GSPO gradient!
    """
    mask = assistant_mask.astype(np.float64)
    n_tok = float(mask.sum())
    if n_tok <= 0:
        return GSPOStepSpec(1.0, advantage, True, 0.0, 0.0, 0.0)

    log_diff = (cur_logprobs.astype(np.float64) - old_logprobs.astype(np.float64)) * mask
    mean_log_diff = float(log_diff.sum() / n_tok)
    clamped = max(-max_log_ratio, min(max_log_ratio, mean_log_diff))
    s_i = math.exp(clamped)
    kl_approx = -mean_log_diff

    if abs(advantage) < 1e-12:
        return GSPOStepSpec(s_i, 0.0, True, 0.0, 0.0, kl_approx)

    unclipped = s_i * advantage
    s_clip = max(1.0 - clip_eps, min(1.0 + clip_eps, s_i))
    clipped_obj = s_clip * advantage
    is_clipped = (advantage > 0 and s_i > 1.0 + clip_eps) or (advantage < 0 and s_i < 1.0 - clip_eps)
    loss_val = -min(unclipped, clipped_obj) / float(group_size)
    coeff = 0.0 if is_clipped else -(advantage * s_i) / (float(group_size) * n_tok)
    return GSPOStepSpec(
        ratio=s_i,
        advantage=advantage,
        clipped=is_clipped,
        loss_value=loss_val,
        per_token_coeff=coeff,
        kl_from_old=kl_approx,
    )


def log_softmax_np(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def reverse_kl_full_np(student_logprobs: np.ndarray, teacher_logprobs: np.ndarray) -> np.ndarray:
    """Exact reverse KL(student || teacher) per position: sum_v p_s(v) * (log p_s(v) - log p_t(v))."""
    p_s = np.exp(student_logprobs)
    kl = np.sum(p_s * (student_logprobs - teacher_logprobs), axis=-1)
    return np.maximum(0.0, kl)


def extract_teacher_topk_np(teacher_logprobs: np.ndarray, k: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compress teacher next-token distribution [T, V] -> (top_ids [T, K], top_lp [T, K], tail_lp [T])."""
    v_size = teacher_logprobs.shape[-1]
    k_eff = min(k, v_size)
    top_ids = np.argpartition(-teacher_logprobs, kth=k_eff - 1, axis=-1)[..., :k_eff]
    top_lp = np.take_along_axis(teacher_logprobs, top_ids, axis=-1)
    # Sort descending within top-K for determinism
    order = np.argsort(-top_lp, axis=-1)
    top_ids = np.take_along_axis(top_ids, order, axis=-1)
    top_lp = np.take_along_axis(top_lp, order, axis=-1)
    top_mass = np.clip(np.sum(np.exp(top_lp), axis=-1), 0.0, 1.0 - 1e-7)
    tail_lp = np.log(np.maximum(1.0 - top_mass, 1e-7))
    return top_ids, top_lp, tail_lp


def reverse_kl_topk_tail_np(
    student_logprobs: np.ndarray,
    teacher_top_ids: np.ndarray,
    teacher_top_lp: np.ndarray,
    teacher_tail_lp: np.ndarray,
) -> np.ndarray:
    """Memory-efficient lumped reverse KL(student || teacher) using teacher's top-K + lumped tail."""
    s_top_lp = np.take_along_axis(student_logprobs, teacher_top_ids, axis=-1)
    s_top_p = np.exp(s_top_lp)
    s_tail_p = np.clip(1.0 - np.sum(s_top_p, axis=-1), 1e-7, 1.0)
    s_tail_lp = np.log(s_tail_p)
    kl_top = np.sum(s_top_p * (s_top_lp - teacher_top_lp), axis=-1)
    kl_tail = s_tail_p * (s_tail_lp - teacher_tail_lp)
    return np.maximum(0.0, kl_top + kl_tail)


def answer_diversity(texts: list[str]) -> float:
    """Measure unique 3-gram fraction across answers (drops sharply if RL collapses to templates)."""
    all_trigrams: list[tuple[str, str, str]] = []
    for t in texts:
        toks = (t or "").lower().split()
        if len(toks) < 3:
            continue
        all_trigrams.extend(zip(toks, toks[1:], toks[2:]))
    if not all_trigrams:
        return 1.0 if len(set(texts)) > 1 else 0.0
    return round(len(set(all_trigrams)) / len(all_trigrams), 4)
