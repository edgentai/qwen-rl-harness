"""Mathematical verification of GSPO + Targeted Guidance reverse-KL + chunked gradient equivalence."""

from __future__ import annotations

import math

import numpy as np

from qwen_rl.config import LoRAConfig, RLConfig, TrainConfig
from qwen_rl.train.gspo import (
    RolloutRecord,
    answer_diversity,
    compute_group_advantages,
    compute_gspo_spec,
    extract_teacher_topk_np,
    log_softmax_np,
    reverse_kl_full_np,
    reverse_kl_topk_tail_np,
)
from qwen_rl.train.numpy_backend import TinyNumPyLoRABackend


def test_group_advantages_and_zero_variance_drop():
    advs, is_zv = compute_group_advantages([1.0, 1.0, 1.0, 1.0])
    assert is_zv is True
    assert all(a == 0.0 for a in advs)

    advs2, is_zv2 = compute_group_advantages([0.0, 0.0, 1.0, 1.0])
    assert is_zv2 is False
    assert math.isclose(sum(advs2), 0.0, abs_tol=1e-9)
    assert advs2[2] > 0 and advs2[0] < 0


def test_gspo_ratio_clipping_sets_zero_gradient_coeff():
    cur = np.array([-1.0, -1.0, -1.0])
    old = np.array([-1.5, -1.5, -1.5])  # ratio = exp(0.5) ≈ 1.6487 > 1.2
    mask = np.array([1, 1, 1])

    spec_pos = compute_gspo_spec(cur, old, mask, advantage=1.0, group_size=4, clip_eps=0.2)
    assert spec_pos.clipped is True
    assert spec_pos.per_token_coeff == 0.0

    # Negative advantage with ratio > 1.2 is NOT clipped (wants to push ratio back down!)
    spec_neg = compute_gspo_spec(cur, old, mask, advantage=-1.0, group_size=4, clip_eps=0.2)
    assert spec_neg.clipped is False
    assert spec_neg.per_token_coeff > 0.0


def test_reverse_kl_topk_tail_properties():
    rng = np.random.default_rng(7)
    s_logits = rng.normal(size=(5, 32))
    t_logits = rng.normal(size=(5, 32))
    s_lp = log_softmax_np(s_logits)
    t_lp = log_softmax_np(t_logits)

    # Identical distributions -> KL == 0
    ids_same, lp_same, tail_same = extract_teacher_topk_np(s_lp, k=10)
    kl_zero = reverse_kl_topk_tail_np(s_lp, ids_same, lp_same, tail_same)
    assert np.allclose(kl_zero, 0.0, atol=1e-6)

    # Full vocab K=V equals exact full reverse KL
    ids_full, lp_full, tail_full = extract_teacher_topk_np(t_lp, k=32)
    kl_topk_full = reverse_kl_topk_tail_np(s_lp, ids_full, lp_full, tail_full)
    kl_exact = reverse_kl_full_np(s_lp, t_lp)
    assert np.allclose(kl_topk_full, kl_exact, atol=1e-4)

    # Non-negative for any K
    ids_k, lp_k, tail_k = extract_teacher_topk_np(t_lp, k=8)
    kl_k = reverse_kl_topk_tail_np(s_lp, ids_k, lp_k, tail_k)
    assert np.all(kl_k >= 0.0)


def test_chunked_vs_full_gradient_equivalence_and_finite_differences():
    """Proves two critical properties:
    1. Chunked accumulation (piece_size=3) matches full-sequence (piece_size=1000) to <1e-10.
    2. Analytical LoRA gradients (GSPO + TG reverse-KL) match numerical finite differences to <1e-6.
    """
    cfg = TrainConfig(
        seed=123,
        lora=LoRAConfig(rank=4, alpha=8.0),
        rl=RLConfig(piece_size=3, guidance_lambda=0.1, guidance_top_k=8),
    )
    backend = TinyNumPyLoRABackend(cfg, vocab_size=24, hidden_dim=8, rank=4)
    # Give non-zero lora_b so both lora_a and lora_b have non-trivial gradients
    rng = np.random.default_rng(99)
    backend.lora_b = rng.normal(0.0, 0.05, size=backend.lora_b.shape)

    prompt_ids = [1, 3, 5, 7]
    resp_ids = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
    teacher_prefix = [1, 3, 5, 7, 9, 11]

    seq = prompt_ids + resp_ids[:-1]
    _, all_lps = backend.forward_logprobs(seq)
    resp_lps = all_lps[len(prompt_ids) - 1:]
    old_lps = [float(resp_lps[i, resp_ids[i]]) for i in range(len(resp_ids))]

    rec = RolloutRecord(
        task_id="t1",
        family="core_skills",
        job="calc",
        prompt_ids=prompt_ids,
        response_ids=resp_ids,
        assistant_mask=[1, 1, 1, 0, 1, 1, 1, 1, 1, 1],
        old_logprobs=old_lps,
        failed_turn_mask=[0, 0, 1, 1, 1, 0, 0, 1, 0, 0],
        guidance_note="Run Python before stating any number.",
        teacher_prefix_ids=teacher_prefix,
        reward=0.0,
        gate=0,
    )

    per_token_coeff = -0.17
    tg_scale = 0.05
    ga_chunk, gb_chunk, tg_chunk, n_tok_chunk = backend.compute_grads_for_rollout(
        rec, per_token_coeff=per_token_coeff, tg_scale=tg_scale, top_k=8, piece_size=3
    )
    ga_full, gb_full, tg_full, n_tok_full = backend.compute_grads_for_rollout(
        rec, per_token_coeff=per_token_coeff, tg_scale=tg_scale, top_k=8, piece_size=1000
    )

    assert n_tok_chunk == n_tok_full == 4
    assert np.allclose(ga_chunk, ga_full, atol=1e-10)
    assert np.allclose(gb_chunk, gb_full, atol=1e-10)
    assert math.isclose(tg_chunk, tg_full, abs_tol=1e-10)

    # Now freeze teacher distribution (stop-grad!) and finite-difference the exact scalar loss wrt lora_a & lora_b
    t_seq = teacher_prefix + resp_ids[:-1]
    _, t_all_lps = backend.forward_logprobs(t_seq)
    t_resp_lps = t_all_lps[len(teacher_prefix) - 1:]
    t_ids, t_lp, t_tail = extract_teacher_topk_np(t_resp_lps, k=8)

    def _eval_loss() -> float:
        _, lps_all = backend.forward_logprobs(seq)
        r_lps = lps_all[len(prompt_ids) - 1:]
        loss = 0.0
        for i, y in enumerate(resp_ids):
            if rec.assistant_mask[i]:
                loss += per_token_coeff * float(r_lps[i, y])
            if rec.failed_turn_mask[i]:
                loss += tg_scale * float(
                    reverse_kl_topk_tail_np(r_lps[i:i + 1], t_ids[i:i + 1], t_lp[i:i + 1], t_tail[i:i + 1])[0]
                )
        return loss

    eps = 1e-6
    for r_idx in range(2):
        for c_idx in range(2):
            orig = backend.lora_a[r_idx, c_idx]
            backend.lora_a[r_idx, c_idx] = orig + eps
            l_plus = _eval_loss()
            backend.lora_a[r_idx, c_idx] = orig - eps
            l_minus = _eval_loss()
            backend.lora_a[r_idx, c_idx] = orig
            fd = (l_plus - l_minus) / (2 * eps)
            assert math.isclose(ga_chunk[r_idx, c_idx], fd, abs_tol=1e-6, rel_tol=1e-4)

            orig_b = backend.lora_b[r_idx, c_idx]
            backend.lora_b[r_idx, c_idx] = orig_b + eps
            l_plus_b = _eval_loss()
            backend.lora_b[r_idx, c_idx] = orig_b - eps
            l_minus_b = _eval_loss()
            backend.lora_b[r_idx, c_idx] = orig_b
            fd_b = (l_plus_b - l_minus_b) / (2 * eps)
            assert math.isclose(gb_chunk[r_idx, c_idx], fd_b, abs_tol=1e-6, rel_tol=1e-4)


def test_answer_diversity_detects_collapse():
    diverse = [
        "First we compute the slope using small integer differences.",
        "Matrices rotate basis vectors across the two dimensional plane.",
        "Probability measures long run relative frequency over repeated trials.",
    ]
    collapsed = ["The answer is always forty two in every single case."] * 4
    assert answer_diversity(diverse) > 0.9
    assert answer_diversity(collapsed) < 0.3
