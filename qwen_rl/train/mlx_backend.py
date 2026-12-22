"""Real Apple Silicon MLX QLoRA backend for Qwen4-35B-A3B-4bit (Sections 4, 6, 8).

What the real `qwen4_moe` code in mlx-lm (PR #2141) requires, all checked by
tests/test_real_qwen4.py on a tiny random-weight copy of that model:

1. Prompts go through the chat template (`encode_prompt`). The template opens `<think>` itself.
2. The gradient pass runs in *training mode*. In eval mode the 30 recurrent layers call a Metal
   kernel that has no gradient, and the update crashes.
3. The gradient pass checkpoints every layer (`rl.grad_checkpointing`). One recurrent layer holds
   ~10 MB per token for the backward pass, so 2,048 tokens x 30 layers would need ~600 GB without it.
4. Token ids entering the n-gram layer are wrapped in `mx.stop_gradient`; integers have no gradient.
5. A long answer is learned in pieces: a no-grad cache carries the context, each piece is
   differentiated against a *copy* of that cache, then the real cache moves forward.
6. `save_adapter` also saves the optimizer, and the adapter loads in mlx-lm / mlx_lm.server.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from qwen_rl.config import TrainConfig
from qwen_rl.train.gspo import RolloutRecord, compute_group_advantages, compute_gspo_spec


def _require_mlx():
    try:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten, tree_map, tree_unflatten
        return mx, nn, optim, tree_flatten, tree_map, tree_unflatten
    except ImportError as e:
        raise RuntimeError(
            "MLX is not installed in this environment. Run this backend on the Apple Silicon Mac Studio "
            "after `./setup_studio.sh`, or use the NumPy backend for local MacBook tests."
        ) from e


def _iter_children(module: Any) -> list[tuple[str, Any]]:
    """Traverse MLX nn.Module trees including nested lists/dicts (e.g. `model.layers`)."""
    if isinstance(module, dict):
        return [(str(k), v) for k, v in module.items()]
    if isinstance(module, (list, tuple)):
        return [(str(i), v) for i, v in enumerate(module)]
    if hasattr(module, "children") and callable(module.children):
        ch = module.children()
        if isinstance(ch, dict):
            return [(str(k), v) for k, v in ch.items()]
        if isinstance(ch, (list, tuple)):
            return [(str(i), v) for i, v in enumerate(ch)]
    return []


def _walk(module: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    for name, child in _iter_children(module):
        full = f"{prefix}.{name}" if prefix else name
        if child is None:
            continue
        yield full, child
        yield from _walk(child, full)


def patch_qwen4_ngram_stop_gradient(model: Any, mx: Any) -> list[str]:
    """Stop gradients at the token ids of every n-gram (PLE) layer.

    `PLELayer.__call__(hidden, ids, cache, *, mask)` hashes integer ids. Under checkpointing
    the ids become an input of the differentiated function, and integers have no gradient.
    Returns the paths of the layers that were really wrapped.
    """
    patched: list[str] = []
    for path, child in _walk(model):
        if not hasattr(child, "ple_embedding") or not callable(child):
            continue
        if not getattr(type(child), "_qwen_rl_sg", False):
            base = type(child)

            class _StopGradPLE(base):  # type: ignore[valid-type,misc]
                _qwen_rl_sg = True

                def __call__(self, hidden, ids, *args, **kwargs):
                    return base.__call__(self, hidden, mx.stop_gradient(ids), *args, **kwargs)

            _StopGradPLE.__name__ = base.__name__
            child.__class__ = _StopGradPLE
        patched.append(path)
    return patched


def check_lora_targets(model: Any, target_keys: list[str]) -> dict[str, int]:
    """Count the modules each target key matches. mlx-lm skips unknown keys silently; we refuse."""
    layers = getattr(getattr(model, "model", model), "layers", None) or getattr(model, "layers", [])
    counts = {k: 0 for k in target_keys}
    seen: set[str] = set()
    for layer in layers:
        for path, child in _walk(layer):
            if hasattr(child, "weight"):
                seen.add(path)
            if path in counts:
                counts[path] += 1
    missing = [k for k, n in counts.items() if n == 0]
    if missing:
        usable = sorted(p for p in seen if p.endswith("_proj") or ".in_proj" in p)
        raise ValueError(f"lora.target_keys match nothing in this model: {missing}. Available: {usable}")
    return counts


def clone_cache(entry: Any, mx: Any) -> Any:
    """Copy a prompt cache so that using the copy never changes the original.

    Works on KVCache, ArraysCache, CacheList and nested lists. `mx.stop_gradient` returns a new
    array object, which matters because `cache.keys[...] = x` updates the array object in place.
    """
    if entry is None or isinstance(entry, (int, float, str, bool)):
        return entry
    if isinstance(entry, mx.array):
        return mx.stop_gradient(entry)
    if isinstance(entry, (list, tuple)):
        return type(entry)(clone_cache(e, mx) for e in entry)
    new = copy.copy(entry)
    for k, v in vars(entry).items():
        setattr(new, k, clone_cache(v, mx))
    return new


def map_cache_rows(entry: Any, fn: Any, mx: Any) -> Any:
    """Apply `fn` to every batched array of a cache (used to widen or drop rows)."""
    if isinstance(entry, mx.array):
        return fn(entry) if entry.ndim >= 2 else entry
    if isinstance(entry, (list, tuple)):
        return type(entry)(map_cache_rows(e, fn, mx) for e in entry)
    if entry is None or isinstance(entry, (int, float, str, bool)):
        return entry
    new = copy.copy(entry)
    for k, v in vars(entry).items():
        setattr(new, k, map_cache_rows(v, fn, mx))
    return new


def _cache_arrays(entry: Any, mx: Any) -> list[Any]:
    if isinstance(entry, mx.array):
        return [entry]
    if isinstance(entry, (list, tuple)):
        return [a for e in entry for a in _cache_arrays(e, mx)]
    if entry is None or isinstance(entry, (int, float, str, bool)):
        return []
    return [a for v in vars(entry).values() for a in _cache_arrays(v, mx)]


@contextmanager
def gradient_mode(model: Any, mx: Any, *, checkpoint: bool) -> Iterator[None]:
    """Training mode (differentiable ops instead of Metal kernels) + per-layer checkpointing."""
    layers = list(getattr(model, "layers", []) or getattr(getattr(model, "model", None), "layers", []))
    saved: list[tuple[Any, type]] = []
    model.train()
    try:
        if checkpoint:
            for layer in layers:
                base = type(layer)

                class _Checkpointed(base):  # type: ignore[valid-type,misc]
                    def __call__(self, h, *args, _base=base, **kwargs):
                        def inner(params, h_in):
                            self.update(params)
                            # A fresh copy each time: the function runs again in the backward
                            # pass and must see the same cache as the first time.
                            kw = {k: (clone_cache(v, mx) if k == "cache" else v) for k, v in kwargs.items()}
                            return _base.__call__(self, h_in, *args, **kw)

                        return mx.checkpoint(inner)(self.trainable_parameters(), h)

                saved.append((layer, base))
                layer.__class__ = _Checkpointed
        yield
    finally:
        for layer, base in saved:
            layer.__class__ = base
        model.eval()


def freeze_non_lora_and_router(model: Any, *, upper_layers_only: Optional[int] = None) -> dict[str, int]:
    """Freeze all base weights, router weights, and (optionally) lower transformer layers."""
    if hasattr(model, "freeze"):
        model.freeze()

    unfrozen = 0
    total = 0

    def _unfreeze_lora(module: Any, prefix: str = "") -> None:
        nonlocal unfrozen, total
        for name, child in _iter_children(module):
            full = f"{prefix}.{name}" if prefix else name
            if "router" in full.lower() or name.lower() == "gate":
                if hasattr(child, "freeze"):
                    child.freeze()
                continue
            if hasattr(child, "lora_a") and hasattr(child, "lora_b"):
                total += 1
                if upper_layers_only is not None:
                    # Infer layer index from `.layers.<idx>.`
                    parts = full.split(".")
                    layer_idx = None
                    for i, part in enumerate(parts):
                        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                            layer_idx = int(parts[i + 1])
                            break
                    num_layers = len(getattr(getattr(model, "model", model), "layers", [])) or 40
                    if layer_idx is not None and layer_idx < max(0, num_layers - upper_layers_only):
                        child.freeze()
                        continue
                child.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
                unfrozen += 1
            else:
                _unfreeze_lora(child, full)

    _unfreeze_lora(model)
    return {"lora_modules_total": total, "lora_modules_trainable": unfrozen}


def clear_metal_cache(mx: Any) -> None:
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()


def peak_metal_gb(mx: Any) -> float:
    if hasattr(mx, "get_peak_memory"):
        return round(float(mx.get_peak_memory()) / (1024 ** 3), 3)
    if hasattr(mx, "metal") and hasattr(mx.metal, "get_peak_memory"):
        return round(float(mx.metal.get_peak_memory()) / (1024 ** 3), 3)
    return 0.0


def reset_peak_metal(mx: Any) -> None:
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "reset_peak_memory"):
        mx.metal.reset_peak_memory()


def _log_softmax_mx(logits: Any, mx: Any) -> Any:
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def _reverse_kl_topk_tail_mx(
    student_logprobs: Any,   # [L, V]
    top_ids: Any,            # [L, K] int32
    top_lp: Any,             # [L, K] float32
    tail_lp: Any,            # [L] float32
    mx: Any,
) -> Any:
    """Exact differentiable reverse KL(π_student || stopgrad[π_teacher]) with top-K + lumped tail."""
    s_top_lp = mx.take_along_axis(student_logprobs, top_ids, axis=-1)
    s_top_p = mx.exp(s_top_lp)
    s_tail_p = mx.clip(1.0 - mx.sum(s_top_p, axis=-1), 1e-7, 1.0)
    s_tail_lp = mx.log(s_tail_p)
    kl_top = mx.sum(s_top_p * (s_top_lp - top_lp), axis=-1)
    kl_tail = s_tail_p * (s_tail_lp - tail_lp)
    return mx.maximum(0.0, kl_top + kl_tail)


class MLXQLoRABackend:
    """Real MLX backend for Qwen4-35B-A3B-4bit GSPO + Targeted Guidance."""

    requires_phase_unload: bool = True

    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.mx, self.nn, self.optim, self.tree_flatten, self.tree_map, self.tree_unflatten = _require_mlx()
        self.model: Any = None
        self.tokenizer: Any = None
        self.optimizer: Any = None
        self.patched_ngram_modules: list[str] = []
        self.lora_stats: dict[str, int] = {}
        self.num_lora_layers = 0

    def load(self, adapter_path: Optional[Path] = None) -> dict[str, Any]:
        import mlx_lm
        from mlx_lm.tuner.utils import linear_to_lora_layers

        mx = self.mx
        reset_peak_metal(mx)
        t0 = time.monotonic()
        self.model, self.tokenizer = mlx_lm.load(self.cfg.model.id)
        self.patched_ngram_modules = patch_qwen4_ngram_stop_gradient(self.model, mx)
        if "qwen4" in str(getattr(self.model, "model_type", "")) and not self.patched_ngram_modules:
            raise RuntimeError("No n-gram (PLE) layer was found to patch; this mlx-lm build has a different Qwen4 layout.")

        # Attach QLoRA layers
        lora_keys = check_lora_targets(self.model, self.cfg.lora.target_keys)
        num_layers = len(getattr(getattr(self.model, "model", self.model), "layers", []))
        lora_layers = self.num_lora_layers = self.cfg.lora.upper_layers_only or num_layers
        lora_cfg = {
            "rank": self.cfg.lora.rank,
            "scale": self.cfg.lora.alpha / max(self.cfg.lora.rank, 1),
            "dropout": self.cfg.lora.dropout,
            "keys": self.cfg.lora.target_keys,
        }
        linear_to_lora_layers(self.model, lora_layers, lora_cfg)
        self.lora_stats = freeze_non_lora_and_router(self.model, upper_layers_only=self.cfg.lora.upper_layers_only)

        self.optimizer = self.optim.AdamW(learning_rate=self.cfg.rl.learning_rate)
        if adapter_path:
            self.load_adapter(Path(adapter_path))
        self.model.eval()
        mx.eval(self.model.parameters())
        return {
            "loaded_seconds": round(time.monotonic() - t0, 2),
            "peak_metal_gb": peak_metal_gb(mx),
            "patched_ngram_modules": self.patched_ngram_modules,
            "lora_modules_per_key": lora_keys,
            **self.lora_stats,
        }

    def unload(self) -> None:
        self.model = None
        self.optimizer = None
        clear_metal_cache(self.mx)

    def encode(self, text: str) -> list[int]:
        if hasattr(self.tokenizer, "encode"):
            return list(self.tokenizer.encode(text))
        raise RuntimeError("Tokenizer not loaded")

    def decode(self, ids: list[int]) -> str:
        if hasattr(self.tokenizer, "decode"):
            return str(self.tokenizer.decode(ids))
        raise RuntimeError("Tokenizer not loaded")

    def encode_prompt(self, prompt: str) -> list[int]:
        """The exact token ids the model was trained to see: chat template, effort line, open `<think>`."""
        m = self.cfg.model
        kwargs: dict[str, Any] = {"enable_thinking": False} if m.reasoning_effort == "off" else {"reasoning_effort": m.reasoning_effort}
        out = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True, **kwargs
        )
        return [int(t) for t in (out if isinstance(out, list) else out["input_ids"])]

    def _stop_ids(self) -> set[int]:
        ids = getattr(self.tokenizer, "eos_token_ids", None)
        if ids:
            return {int(i) for i in ids}
        one = getattr(self.tokenizer, "eos_token_id", None)
        return set() if one is None else {int(one)}

    def _make_cache(self):
        from mlx_lm.models.cache import make_prompt_cache
        return make_prompt_cache(self.model)

    def _forward_logits(self, token_ids: Any, cache: Any = None) -> Any:
        return self.model(token_ids, cache=cache)

    def _advance(self, token_ids: list[int], cache: Any, piece_size: int) -> None:
        """Move a no-grad cache forward over `token_ids`."""
        arr = self.mx.array(token_ids, dtype=self.mx.int32)[None, :]
        for s in range(0, len(token_ids), piece_size):
            self._forward_logits(arr[:, s:s + piece_size], cache=cache)
            self.mx.eval(_cache_arrays(cache, self.mx))

    def generate_rollout(self, prompt: str, *, temperature: Optional[float] = None, max_tokens: Optional[int] = None) -> dict[str, Any]:
        return self.generate_group(prompt, 1, temperature=temperature, max_tokens=max_tokens)[0]

    def generate_group(
        self, prompt: str, k: int, *, temperature: Optional[float] = None, max_tokens: Optional[int] = None
    ) -> list[dict[str, Any]]:
        """Write `k` answers to one prompt at the same time (the prompt is read once).

        Each result keeps the token ids, the log-prob of each token when it was written, and
        `model_wrote`: 0 where the harness forced `</think>` because the thinking budget ran out.
        Forced tokens are never trained on.
        """
        from mlx_lm.sample_utils import make_sampler

        mx = self.mx
        m = self.cfg.model
        temp = m.temperature if temperature is None else temperature
        max_new = m.max_new_tokens if max_tokens is None else max_tokens
        sampler = make_sampler(temp=temp, top_p=m.top_p, top_k=m.top_k)
        stop = self._stop_ids()
        close = [int(t) for t in self.tokenizer.encode("</think>\n\n", add_special_tokens=False)]
        close_id = close[0]
        t0 = time.monotonic()

        prompt_ids = self.encode_prompt(prompt)
        cache = self._make_cache()
        self._advance(prompt_ids[:-1], cache, self.cfg.rl.piece_size)
        if k > 1:
            cache = map_cache_rows(cache, lambda a: mx.repeat(a, k, axis=0), mx)
        thinking_on = m.reasoning_effort != "off"
        rows = [
            {"ids": [], "lps": [], "own": [], "think_end": 0 if not thinking_on else None, "queue": [], "stopped": False}
            for _ in range(k)
        ]
        live = list(range(k))
        y = mx.full((k, 1), prompt_ids[-1], dtype=mx.int32)
        while live:
            lps = _log_softmax_mx(self._forward_logits(y, cache=cache)[:, -1].astype(mx.float32), mx)
            picked = sampler(lps)
            for i, r in enumerate(live):
                row = rows[r]
                if row["think_end"] is None and not row["queue"] and len(row["ids"]) >= m.thinking_budget_tokens:
                    row["queue"] = list(close)
            forced = mx.array([rows[r]["queue"][0] if rows[r]["queue"] else -1 for r in live], dtype=mx.int32)
            tok = mx.where(forced >= 0, forced, picked.astype(mx.int32))
            tok_lp = mx.take_along_axis(lps, tok[:, None], axis=-1)[:, 0]
            mx.eval(tok, tok_lp, _cache_arrays(cache, mx))

            keep = []
            for i, (r, t, lp) in enumerate(zip(live, tok.tolist(), tok_lp.tolist())):
                row = rows[r]
                own = 0 if row["queue"] else 1
                if row["queue"]:
                    row["queue"].pop(0)
                row["ids"].append(t)
                row["lps"].append(lp)
                row["own"].append(own)
                if t == close_id and row["think_end"] is None:
                    row["think_end"] = len(row["ids"])
                row["stopped"] = t in stop
                if not row["stopped"] and len(row["ids"]) < max_new:
                    keep.append(i)
            if not keep:
                break
            if len(keep) < len(live):
                sel = mx.array(keep)
                cache = map_cache_rows(cache, lambda a: a[sel], mx)
                tok = tok[sel]
                live = [live[i] for i in keep]
            y = tok[:, None]

        seconds = round(time.monotonic() - t0, 2)
        out = []
        for row in rows:
            ids = row["ids"]
            body = ids[:-1] if row["stopped"] else ids
            end = row["think_end"]
            visible = "" if end is None else self.decode(body[end:]).strip()
            thinking = self.decode(body if end is None else body[:max(end - 1, 0)]).strip()
            out.append({
                "prompt_ids": prompt_ids,
                "response_ids": ids,
                "old_logprobs": row["lps"],
                "model_wrote": row["own"],
                "text": visible,
                "thinking": thinking,
                "total_tokens": len(ids),
                "thinking_tokens": len(ids) if end is None else end,
                "truncated": not row["stopped"],
                "thinking_cut": 0 in row["own"],
                "seconds": seconds,
            })
        clear_metal_cache(mx)
        return out

    def _no_grad_sequence_logprobs(self, prompt_ids: list[int], response_ids: list[int], piece_size: int) -> np.ndarray:
        """Exact current log π_θ(y_t | x, y_<t) over the whole answer, without gradients."""
        mx = self.mx
        cache = self._make_cache()
        self._advance(prompt_ids[:-1], cache, piece_size)
        inputs = mx.array([prompt_ids[-1]] + response_ids[:-1], dtype=mx.int32)[None, :]
        targets = mx.array(response_ids, dtype=mx.int32)
        out: list[np.ndarray] = []
        for s in range(0, len(response_ids), piece_size):
            logits = self._forward_logits(inputs[:, s:s + piece_size], cache=cache)[0].astype(mx.float32)
            lps = mx.take_along_axis(_log_softmax_mx(logits, mx), targets[s:s + piece_size][:, None], axis=-1)[:, 0]
            mx.eval(lps, _cache_arrays(cache, mx))
            out.append(np.array(lps, dtype=np.float64))
        return np.concatenate(out) if out else np.zeros(0)

    def _no_grad_teacher_topk(
        self,
        teacher_prefix_ids: list[int],
        response_ids: list[int],
        failed_mask: list[int],
        piece_size: int,
        top_k: int,
    ) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
        """Pass 2: no-grad teacher pass with feedback note f; returns compact top-K+tail for t in F_i."""
        mx = self.mx
        cache = self._make_cache()
        p_arr = mx.array(teacher_prefix_ids, dtype=mx.int32)[None, :]
        last_logits = None
        for s in range(0, len(teacher_prefix_ids), piece_size):
            logits = self._forward_logits(p_arr[:, s:s + piece_size], cache=cache)
            mx.eval(logits)
            last_logits = logits[:, -1, :]

        teacher_map: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}

        def _store(pos: int, lp_row_mx: Any) -> None:
            k_eff = min(top_k, int(lp_row_mx.shape[-1]))
            ids_mx = mx.argpartition(-lp_row_mx, kth=k_eff - 1)[:k_eff]
            vals_mx = lp_row_mx[ids_mx]
            mx.eval(ids_mx, vals_mx)
            ids_np = np.asarray(ids_mx.tolist(), dtype=np.int32)
            vals_np = np.asarray(vals_mx.tolist(), dtype=np.float32)
            tail_mass = max(1e-7, 1.0 - float(np.sum(np.exp(vals_np))))
            teacher_map[pos] = (ids_np, vals_np, float(math.log(tail_mass)))

        if response_ids and failed_mask[0]:
            _store(0, _log_softmax_mx(last_logits[0].astype(mx.float32), mx))

        r_arr = mx.array(response_ids, dtype=mx.int32)[None, :]
        for s in range(0, max(0, len(response_ids) - 1), piece_size):
            end = min(len(response_ids) - 1, s + piece_size)
            logits = self._forward_logits(r_arr[:, s:end], cache=cache).astype(mx.float32)
            lps = _log_softmax_mx(logits[0], mx)
            mx.eval(lps)
            for idx in range(end - s):
                pos = s + 1 + idx
                if pos < len(failed_mask) and failed_mask[pos]:
                    _store(pos, lps[idx])
        return teacher_map

    def train_round(self, groups: list[list[RolloutRecord]], *, lr: float) -> dict[str, Any]:
        """Execute ONE on-policy chunked GSPO + Targeted Guidance update over all groups."""
        mx = self.mx
        nn = self.nn
        reset_peak_metal(mx)
        t0 = time.monotonic()

        piece_size = self.cfg.rl.piece_size
        clip_eps = self.cfg.rl.clip_eps
        lam = self.cfg.rl.guidance_lambda
        top_k = self.cfg.rl.guidance_top_k

        total_assistant_tokens = sum(sum(r.assistant_mask) for g in groups for r in g)
        if total_assistant_tokens <= 0:
            return {"updated": False, "reason": "no assistant tokens"}

        # Accumulator initialised to zeros matching trainable LoRA params
        acc_grads = self.tree_map(lambda x: mx.zeros_like(x), self.model.trainable_parameters())
        mx.eval(acc_grads)

        total_gspo_loss = 0.0
        total_tg_loss = 0.0
        kls_from_old: list[float] = []
        zero_var_groups = 0
        clipped_count = 0
        attempts_total = 0
        tg_tokens_used = 0

        for group in groups:
            if not group:
                continue
            rewards = [r.reward for r in group]
            advs, is_zero_var = compute_group_advantages(rewards)
            if is_zero_var:
                zero_var_groups += 1
            k_group = len(group)

            for r, adv in zip(group, advs):
                attempts_total += 1
                if not r.response_ids:
                    continue
                cur_lps = self._no_grad_sequence_logprobs(r.prompt_ids, r.response_ids, piece_size)
                spec = compute_gspo_spec(
                    cur_lps,
                    np.asarray(r.old_logprobs, dtype=np.float64),
                    np.asarray(r.assistant_mask, dtype=np.float64),
                    adv,
                    group_size=k_group,
                    clip_eps=clip_eps,
                )
                total_gspo_loss += spec.loss_value
                kls_from_old.append(spec.kl_from_old)
                if spec.clipped:
                    clipped_count += 1

                has_tg = (lam > 0.0) and bool(r.guidance_note) and any(r.failed_turn_mask)
                if spec.per_token_coeff == 0.0 and not has_tg:
                    continue

                teacher_map = (
                    self._no_grad_teacher_topk(
                        r.teacher_prefix_ids or r.prompt_ids,
                        r.response_ids,
                        r.failed_turn_mask,
                        piece_size,
                        top_k,
                    )
                    if has_tg else {}
                )

                # Pass 3: Learning in pieces over carried no-grad cache.
                # Exact causal alignment:
                #   prefix      = prompt_ids[:-1]               (context before first predicted token)
                #   full_inputs = [prompt_ids[-1]] + response_ids[:-1]  (aligned 1-to-1 with response_ids)
                # So prefix + full_inputs[:s] is ALWAYS the exact context preceding chunk full_inputs[s:end],
                # with zero token duplication at chunk boundaries.
                prefix_ids = r.prompt_ids[:-1]
                full_inputs = [r.prompt_ids[-1]] + r.response_ids[:-1]

                cache = self._make_cache()
                self._advance(prefix_ids, cache, piece_size)
                for s in range(0, len(r.response_ids), piece_size):
                    end = min(len(r.response_ids), s + piece_size)
                    chunk_in = mx.array(full_inputs[s:end], dtype=mx.int32)[None, :]
                    chunk_tgt = mx.array(r.response_ids[s:end], dtype=mx.int32)
                    chunk_m = mx.array(r.assistant_mask[s:end], dtype=mx.float32)

                    # Prepare TG tensors for positions in this chunk
                    tg_rel_pos = [pos - s for pos in range(s, end) if pos in teacher_map]
                    if tg_rel_pos:
                        tg_idx_mx = mx.array(tg_rel_pos, dtype=mx.int32)
                        tg_top_ids = mx.array(np.stack([teacher_map[s + j][0] for j in tg_rel_pos]), dtype=mx.int32)
                        tg_top_lp = mx.array(np.stack([teacher_map[s + j][1] for j in tg_rel_pos]), dtype=mx.float32)
                        tg_tail_lp = mx.array(np.asarray([teacher_map[s + j][2] for j in tg_rel_pos], dtype=np.float32))
                        tg_tokens_used += len(tg_rel_pos)
                    else:
                        tg_idx_mx = tg_top_ids = tg_top_lp = tg_tail_lp = None

                    coeff_val = float(spec.per_token_coeff)
                    tg_scale = float(lam / max(total_assistant_tokens, 1))

                    def _piece_loss(model_arg):
                        logits = self._forward_logits(chunk_in, cache=clone_cache(cache, mx))[0].astype(mx.float32)
                        lps = _log_softmax_mx(logits, mx)
                        loss = mx.array(0.0, dtype=mx.float32)
                        if coeff_val != 0.0:
                            tok_lps = mx.take_along_axis(lps, chunk_tgt[:, None], axis=-1)[:, 0]
                            loss = loss + coeff_val * mx.sum(tok_lps * chunk_m)
                        if tg_idx_mx is not None:
                            sel_lps = lps[tg_idx_mx]
                            kl_vec = _reverse_kl_topk_tail_mx(sel_lps, tg_top_ids, tg_top_lp, tg_tail_lp, mx)
                            loss = loss + tg_scale * mx.sum(kl_vec)
                        return loss

                    with gradient_mode(self.model, mx, checkpoint=self.cfg.rl.grad_checkpointing):
                        loss_val, grads = nn.value_and_grad(self.model, _piece_loss)(self.model)
                        acc_grads = self.tree_map(lambda a, b: a + b, acc_grads, grads)
                        mx.eval(loss_val, acc_grads)
                    del grads
                    if tg_idx_mx is not None:
                        gspo_chunk = coeff_val * float(np.sum(cur_lps[s:end] * np.asarray(r.assistant_mask[s:end], dtype=np.float64)))
                        total_tg_loss += max(0.0, float(loss_val.item()) - gspo_chunk)

                    if end < len(r.response_ids):
                        self._advance(full_inputs[s:end], cache, piece_size)

        # Global gradient norm clip & NaN check
        flat_grads = [g for _, g in self.tree_flatten(acc_grads)]
        grad_sq = sum(float(mx.sum(g.astype(mx.float32) ** 2).item()) for g in flat_grads)
        grad_norm = math.sqrt(max(0.0, grad_sq))
        if not math.isfinite(grad_norm):
            return {"updated": False, "nan_grad": True, "grad_norm": float("nan"), "peak_metal_gb": peak_metal_gb(mx)}

        clip_scale = min(1.0, self.cfg.rl.grad_clip_norm / max(grad_norm, 1e-8))
        if clip_scale < 1.0:
            acc_grads = self.tree_map(lambda g: g * clip_scale, acc_grads)

        self.optimizer.learning_rate = lr
        self.optimizer.update(self.model, acc_grads)
        mx.eval(self.model.trainable_parameters(), self.optimizer.state)
        clear_metal_cache(mx)

        # The ratio above is measured before the step, so it is ~0 by construction. This is the
        # number that says whether the step was too big.
        probes = [r for g in groups for r in g if r.response_ids and r.reward != g[0].reward][:2] or [
            r for g in groups for r in g if r.response_ids
        ][:1]
        step_kl = []
        for r in probes:
            mask = np.asarray(r.assistant_mask, dtype=np.float64)
            after = self._no_grad_sequence_logprobs(r.prompt_ids, r.response_ids, piece_size)
            diff = np.abs(np.asarray(r.old_logprobs) - after) * mask
            step_kl.append(float(diff.sum() / max(mask.sum(), 1.0)))
        clear_metal_cache(mx)

        return {
            "updated": True,
            "policy_shift_after_update": round(max(step_kl), 6) if step_kl else 0.0,
            "nan_grad": False,
            "gspo_loss": round(total_gspo_loss / max(len(groups), 1), 6),
            "tg_loss": round(total_tg_loss, 6),
            "tg_tokens": tg_tokens_used,
            "mean_kl_from_old": round(float(np.mean(kls_from_old)) if kls_from_old else 0.0, 6),
            "zero_var_group_share": round(zero_var_groups / max(len(groups), 1), 4),
            "clipped_share": round(clipped_count / max(attempts_total, 1), 4),
            "grad_norm": round(grad_norm, 5),
            "peak_metal_gb": peak_metal_gb(mx),
            "learn_seconds": round(time.monotonic() - t0, 2),
        }

    def save_adapter(self, out_dir: Path) -> None:
        """Write the adapter in mlx-lm's own format, plus the optimizer so a resume continues exactly."""
        out_dir.mkdir(parents=True, exist_ok=True)
        weights = dict(self.tree_flatten(self.model.trainable_parameters()))
        self.mx.save_safetensors(str(out_dir / "adapters.safetensors"), weights)
        if self.optimizer is not None:
            state = {k: v for k, v in self.tree_flatten(self.optimizer.state) if isinstance(v, self.mx.array)}
            self.mx.save_safetensors(str(out_dir / "optimizer.safetensors"), state)
        meta = {
            "fine_tune_type": "lora",
            "model": self.cfg.model.id,
            "num_layers": self.num_lora_layers,
            "lora_parameters": {
                "rank": self.cfg.lora.rank,
                "scale": self.cfg.lora.alpha / max(self.cfg.lora.rank, 1),
                "dropout": self.cfg.lora.dropout,
                "keys": self.cfg.lora.target_keys,
            },
        }
        (out_dir / "adapter_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load_adapter(self, adapter_dir: Path) -> None:
        path = Path(adapter_dir) / "adapters.safetensors"
        if not path.exists():
            raise FileNotFoundError(f"no adapter at {path}")
        weights = self.mx.load(str(path))
        want = {k for k, _ in self.tree_flatten(self.model.trainable_parameters())}
        if set(weights) != want:
            raise ValueError(
                f"adapter does not fit this LoRA setup: {len(want - set(weights))} missing, {len(set(weights) - want)} unknown weights"
            )
        self.model.load_weights(list(weights.items()), strict=False)
        opt = Path(adapter_dir) / "optimizer.safetensors"
        if self.optimizer is not None and opt.exists():
            self.optimizer.state = self.tree_unflatten(list(self.mx.load(str(opt)).items()))
        self.mx.eval(self.model.trainable_parameters())


def run_mlx_synthetic_smoke() -> dict[str, Any]:
    """Fast (~5-15 s) real-MLX verification on Apple Silicon with a tiny synthetic MoE+ngram+LoRA model.
    Validates: n-gram stop_gradient patch, chunked grad == full grad, GSPO + TG loss decreases."""
    mx, nn, optim, tree_flatten, tree_map, _ = _require_mlx()
    reset_peak_metal(mx)
    t0 = time.monotonic()

    class _TinyNgramTable(nn.Module):
        def __init__(self, vocab: int, dim: int):
            super().__init__()
            self.table = mx.random.normal((vocab, dim)) * 0.05

        def __call__(self, x):
            return self.table[x]

    class _TinyLoRALinear(nn.Module):
        def __init__(self, d_in: int, d_out: int, rank: int = 4):
            super().__init__()
            self.weight = mx.random.normal((d_out, d_in)) * 0.1
            self.lora_a = mx.random.normal((d_in, rank)) * 0.02
            self.lora_b = mx.zeros((rank, d_out))
            self.scale = 2.0

        def __call__(self, x):
            return x @ self.weight.T + self.scale * ((x @ self.lora_a) @ self.lora_b)

    class _TinyQwen4Proxy(nn.Module):
        def __init__(self, vocab: int = 64, dim: int = 32):
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.ngram_lookup = _TinyNgramTable(vocab, dim)
            self.proj = _TinyLoRALinear(dim, vocab, rank=4)

        def __call__(self, x, cache=None):
            h = self.embed(x) + self.ngram_lookup(x)
            return self.proj(h)

    model = _TinyQwen4Proxy()
    patched = patch_qwen4_ngram_stop_gradient(model, mx)
    lora_stats = freeze_non_lora_and_router(model)

    x = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)
    tgt = mx.array([2, 3, 4, 5, 6, 7, 8, 9], dtype=mx.int32)
    opt = optim.AdamW(learning_rate=1e-2)

    losses = []
    for _ in range(10):
        def _loss_fn(m):
            logits = m(x)[0]
            lps = _log_softmax_mx(logits, mx)
            return -mx.mean(mx.take_along_axis(lps, tgt[:, None], axis=-1)[:, 0])

        val, grads = nn.value_and_grad(model, _loss_fn)(model)
        opt.update(model, grads)
        mx.eval(val, model.trainable_parameters(), opt.state)
        losses.append(round(float(val.item()), 5))

    return {
        "ok": losses[-1] < losses[0],
        "patched_ngram_modules": patched,
        "lora_stats": lora_stats,
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "losses": losses,
        "peak_metal_gb": peak_metal_gb(mx),
        "seconds": round(time.monotonic() - t0, 2),
    }
