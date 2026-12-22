"""Pure-NumPy tiny LoRA causal LM backend for 100% local MacBook testing.

Implements the EXACT same mathematical updates as `MLXQLoRABackend` (frozen base W_0,
trainable LoRA A & B, chunked learning-in-pieces gradient accumulation, GSPO ratio &
clipping, reverse-KL Targeted Guidance with top-K+tail, gradient clipping, AdamW,
checkpoint save/load) so the full RL loop can be tested end-to-end without MLX or a GPU.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from qwen_rl.config import TrainConfig
from qwen_rl.train.gspo import (
    RolloutRecord,
    compute_group_advantages,
    compute_gspo_spec,
    extract_teacher_topk_np,
    log_softmax_np,
    reverse_kl_topk_tail_np,
)


class TinyNumPyLoRABackend:
    """Fast, exact-autograd NumPy LoRA language model (bigram/context projection + LoRA)."""

    def __init__(
        self,
        cfg: TrainConfig,
        *,
        vocab_size: int = 128,
        hidden_dim: int = 24,
        rank: int = 4,
        rollout_text_fn: Optional[Callable[[dict[str, Any], int], tuple[str, list[dict[str, Any]]]]] = None,
    ):
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.rank = rank
        self.scale = cfg.lora.alpha / max(rank, 1)
        self.rollout_text_fn = rollout_text_fn

        rng = np.random.default_rng(cfg.seed)
        # Frozen base weights W_0 and frozen embedding table
        self.embed = rng.normal(0.0, 0.25, size=(vocab_size, hidden_dim))
        self.w0 = rng.normal(0.0, 0.15, size=(hidden_dim, vocab_size))
        # Trainable LoRA weights A [hidden_dim, rank], B [rank, vocab_size]
        self.lora_a = rng.normal(0.0, 0.05, size=(hidden_dim, rank))
        self.lora_b = np.zeros((rank, vocab_size), dtype=np.float64)

        # AdamW state
        self._m_a = np.zeros_like(self.lora_a)
        self._v_a = np.zeros_like(self.lora_a)
        self._m_b = np.zeros_like(self.lora_b)
        self._v_b = np.zeros_like(self.lora_b)
        self._step = 0
        self._py_rng = random.Random(cfg.seed)

    def load(self, adapter_path: Optional[Path] = None) -> dict[str, Any]:
        if adapter_path and (Path(adapter_path) / "adapters.npz").exists():
            self.load_adapter(Path(adapter_path))
        return {"loaded_seconds": 0.01, "peak_metal_gb": 0.02, "backend": "numpy_tiny_lora"}

    def unload(self) -> None:
        return None

    def encode(self, text: str) -> list[int]:
        raw = (text or "").encode("utf-8", errors="ignore")
        return [1 + (b % (self.vocab_size - 2)) for b in raw[:256]] or [1]

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(i) for i in ids)

    def _effective_weight(self) -> np.ndarray:
        return self.w0 + self.scale * (self.lora_a @ self.lora_b)

    def _hidden_states(self, input_ids: list[int]) -> np.ndarray:
        """Simple causal exponentially-weighted context state h_t = 0.5*h_{t-1} + embed[x_t]."""
        h = np.zeros((len(input_ids), self.hidden_dim), dtype=np.float64)
        cur = np.zeros((self.hidden_dim,), dtype=np.float64)
        for i, tid in enumerate(input_ids):
            cur = 0.5 * cur + self.embed[tid % self.vocab_size]
            h[i] = cur
        return h

    def forward_logprobs(self, full_ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Return (h [T, D], logprobs [T, V]) predicting next token at each position."""
        h = self._hidden_states(full_ids)
        logits = h @ self._effective_weight()
        return h, log_softmax_np(logits)

    def generate_rollout(
        self,
        prompt: str,
        *,
        task: Optional[dict[str, Any]] = None,
        attempt_idx: int = 0,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> dict[str, Any]:
        prompt_ids = self.encode(prompt)
        if self.rollout_text_fn and task is not None:
            text, trace = self.rollout_text_fn(task, attempt_idx)
            resp_ids = self.encode(text)
        else:
            # Sample small synthetic token sequence directly from current policy
            n_tok = min(max_tokens or 24, 24)
            resp_ids = []
            seq = list(prompt_ids)
            for _ in range(n_tok):
                _, lps = self.forward_logprobs(seq[-32:])
                probs = np.exp(lps[-1])
                probs /= probs.sum()
                nxt = int(self._py_rng.choices(range(self.vocab_size), weights=probs.tolist(), k=1)[0])
                resp_ids.append(nxt)
                seq.append(nxt)
            text = f"synthetic_attempt_{attempt_idx}_{len(resp_ids)}"
            trace = []

        # Compute exact rollout old_logprobs under current policy
        seq = prompt_ids + resp_ids[:-1]
        _, all_lps = self.forward_logprobs(seq)
        resp_lps = all_lps[len(prompt_ids) - 1:]
        old_lps = [float(resp_lps[i, resp_ids[i]]) for i in range(len(resp_ids))]
        return {
            "prompt_ids": prompt_ids,
            "response_ids": resp_ids,
            "old_logprobs": old_lps,
            "text": text,
            "thinking": "",
            "total_tokens": len(resp_ids),
            "thinking_tokens": max(1, len(resp_ids) // 3),
            "trace": trace,
            "seconds": 0.005,
        }

    def compute_grads_for_rollout(
        self,
        r: RolloutRecord,
        *,
        per_token_coeff: float,
        tg_scale: float,
        top_k: int,
        piece_size: int,
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        """Exact analytical LoRA gradients accumulated across chunks of size `piece_size`."""
        seq = r.prompt_ids + r.response_ids[:-1]
        h_all, lps_all = self.forward_logprobs(seq)
        p_off = len(r.prompt_ids) - 1
        h_resp = h_all[p_off:]
        lps_resp = lps_all[p_off:]

        # Optional no-grad teacher pass on failed turns
        teacher_map: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
        if tg_scale > 0 and r.guidance_note and any(r.failed_turn_mask):
            t_pref = r.teacher_prefix_ids or (r.prompt_ids + self.encode(r.guidance_note))
            t_seq = t_pref + r.response_ids[:-1]
            _, t_all_lps = self.forward_logprobs(t_seq)
            t_resp_lps = t_all_lps[len(t_pref) - 1:]
            top_ids, top_lp, tail_lp = extract_teacher_topk_np(t_resp_lps, k=top_k)
            for pos, flag in enumerate(r.failed_turn_mask):
                if flag:
                    teacher_map[pos] = (top_ids[pos], top_lp[pos], float(tail_lp[pos]))

        grad_a = np.zeros_like(self.lora_a)
        grad_b = np.zeros_like(self.lora_b)
        tg_loss_sum = 0.0
        tg_toks = 0

        for s in range(0, len(r.response_ids), piece_size):
            end = min(len(r.response_ids), s + piece_size)
            chunk_len = end - s
            d_logits = np.zeros((chunk_len, self.vocab_size), dtype=np.float64)
            p_chunk = np.exp(lps_resp[s:end])

            # 1. GSPO gradient wrt logits: d/dz_v [c * log p_y] = c * (1_{v==y} - p_v)
            if per_token_coeff != 0.0:
                for i in range(chunk_len):
                    if r.assistant_mask[s + i]:
                        d_logits[i] += per_token_coeff * (-p_chunk[i])
                        d_logits[i, r.response_ids[s + i]] += per_token_coeff

            # 2. Targeted Guidance reverse-KL gradient wrt logits (top-K + lumped tail)
            if teacher_map:
                for i in range(chunk_len):
                    pos = s + i
                    if pos not in teacher_map:
                        continue
                    t_ids, t_lp, t_tail = teacher_map[pos]
                    s_lp_row = lps_resp[pos]
                    kl_val = float(reverse_kl_topk_tail_np(s_lp_row[None, :], t_ids[None, :], t_lp[None, :], np.array([t_tail]))[0])
                    tg_loss_sum += tg_scale * kl_val
                    tg_toks += 1

                    # Exact derivative of KL(p_s || p_t) wrt logits z:
                    # Let g_v = dKL/dp_v = (log p_v - log p_t(v) + 1) for v in topK,
                    #           and (log p_tail - log p_t_tail + 1) for v not in topK.
                    # Then dKL/dz_v = p_v * (g_v - sum_u p_u g_u).
                    p_row = p_chunk[i]
                    s_top_p = p_row[t_ids]
                    s_tail_p = max(1e-7, 1.0 - float(np.sum(s_top_p)))
                    g_vec = np.full(self.vocab_size, math.log(s_tail_p) - t_tail + 1.0, dtype=np.float64)
                    g_vec[t_ids] = s_lp_row[t_ids] - t_lp + 1.0
                    dot_pg = float(np.sum(p_row * g_vec))
                    d_logits[i] += tg_scale * p_row * (g_vec - dot_pg)

            # Chain rule to LoRA A & B: logits = h @ (W0 + scale * A @ B)
            h_chunk = h_resp[s:end]  # [L, D]
            d_w = h_chunk.T @ d_logits  # [D, V]
            grad_a += self.scale * (d_w @ self.lora_b.T)
            grad_b += self.scale * (self.lora_a.T @ d_w)

        return grad_a, grad_b, tg_loss_sum, tg_toks

    def train_round(self, groups: list[list[RolloutRecord]], *, lr: float) -> dict[str, Any]:
        piece_size = self.cfg.rl.piece_size
        clip_eps = self.cfg.rl.clip_eps
        lam = self.cfg.rl.guidance_lambda
        top_k = self.cfg.rl.guidance_top_k
        total_m = sum(sum(r.assistant_mask) for g in groups for r in g)
        if total_m <= 0:
            return {"updated": False, "reason": "no assistant tokens"}

        acc_a = np.zeros_like(self.lora_a)
        acc_b = np.zeros_like(self.lora_b)
        total_gspo = 0.0
        total_tg = 0.0
        tg_tokens = 0
        kls: list[float] = []
        zero_var = 0
        clipped = 0
        attempts = 0

        for group in groups:
            if not group:
                continue
            advs, is_zv = compute_group_advantages([r.reward for r in group])
            if is_zv:
                zero_var += 1
            for r, adv in zip(group, advs):
                attempts += 1
                if not r.response_ids:
                    continue
                seq = r.prompt_ids + r.response_ids[:-1]
                _, all_lps = self.forward_logprobs(seq)
                resp_lps = all_lps[len(r.prompt_ids) - 1:]
                cur_lps = np.array([resp_lps[i, r.response_ids[i]] for i in range(len(r.response_ids))], dtype=np.float64)
                spec = compute_gspo_spec(
                    cur_lps,
                    np.asarray(r.old_logprobs, dtype=np.float64),
                    np.asarray(r.assistant_mask, dtype=np.float64),
                    adv,
                    group_size=len(group),
                    clip_eps=clip_eps,
                )
                total_gspo += spec.loss_value
                kls.append(spec.kl_from_old)
                if spec.clipped:
                    clipped += 1
                tg_scale = (lam / max(total_m, 1)) if (lam > 0 and r.guidance_note and any(r.failed_turn_mask)) else 0.0
                if spec.per_token_coeff == 0.0 and tg_scale == 0.0:
                    continue
                ga, gb, tgl, tgt = self.compute_grads_for_rollout(
                    r, per_token_coeff=spec.per_token_coeff, tg_scale=tg_scale, top_k=top_k, piece_size=piece_size
                )
                acc_a += ga
                acc_b += gb
                total_tg += tgl
                tg_tokens += tgt

        grad_norm = float(math.sqrt(np.sum(acc_a ** 2) + np.sum(acc_b ** 2)))
        if not math.isfinite(grad_norm):
            return {"updated": False, "nan_grad": True, "grad_norm": float("nan"), "peak_metal_gb": 0.02}

        scale = min(1.0, self.cfg.rl.grad_clip_norm / max(grad_norm, 1e-8))
        acc_a *= scale
        acc_b *= scale

        # AdamW step
        self._step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        self._m_a = b1 * self._m_a + (1 - b1) * acc_a
        self._v_a = b2 * self._v_a + (1 - b2) * (acc_a ** 2)
        self._m_b = b1 * self._m_b + (1 - b1) * acc_b
        self._v_b = b2 * self._v_b + (1 - b2) * (acc_b ** 2)
        m_a_hat = self._m_a / (1 - b1 ** self._step)
        v_a_hat = self._v_a / (1 - b2 ** self._step)
        m_b_hat = self._m_b / (1 - b1 ** self._step)
        v_b_hat = self._v_b / (1 - b2 ** self._step)
        self.lora_a -= lr * m_a_hat / (np.sqrt(v_a_hat) + eps)
        self.lora_b -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

        return {
            "updated": True,
            "nan_grad": False,
            "gspo_loss": round(total_gspo / max(len(groups), 1), 6),
            "tg_loss": round(total_tg, 6),
            "tg_tokens": tg_tokens,
            "mean_kl_from_old": round(float(np.mean(kls)) if kls else 0.0, 6),
            "zero_var_group_share": round(zero_var / max(len(groups), 1), 4),
            "clipped_share": round(clipped / max(attempts, 1), 4),
            "grad_norm": round(grad_norm, 5),
            "peak_metal_gb": 0.02,
            "learn_seconds": 0.01,
        }

    def save_adapter(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / "adapters.npz", lora_a=self.lora_a, lora_b=self.lora_b)
        (out_dir / "adapter_config.json").write_text(
            json.dumps({"backend": "numpy_tiny_lora", "rank": self.rank, "scale": self.scale}, indent=2),
            encoding="utf-8",
        )

    def load_adapter(self, adapter_dir: Path) -> None:
        d = np.load(adapter_dir / "adapters.npz")
        self.lora_a = d["lora_a"].copy()
        self.lora_b = d["lora_b"].copy()
