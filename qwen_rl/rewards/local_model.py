"""Runs an open model on this Mac for the judge or the simulated student. Loaded on first use."""

from __future__ import annotations

import gc
from typing import Any


class LocalChatModel:
    def __init__(self, model_id: str, *, max_tokens: int = 400):
        self.model_id = model_id
        self.max_tokens = max_tokens
        self._loaded: tuple[Any, Any] | None = None

    def __call__(self, prompt: str) -> str:
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        if self._loaded is None:
            self._loaded = load(self.model_id)
        model, tok = self._loaded
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True)
        return generate(model, tok, prompt=ids, max_tokens=self.max_tokens, sampler=make_sampler(temp=0.0), verbose=False)

    def unload(self) -> None:
        import mlx.core as mx

        self._loaded = None
        gc.collect()
        mx.clear_cache()
