"""Stage 0: how big a piece fits on this Mac, and does learning work at all.

`piece_size` is how many tokens are differentiated at once. An answer longer than one piece is
learned piece by piece, so the answer length changes the time, not the peak. The test therefore
raises the piece size until the memory cap is reached, then repeats the best size after a long
prompt. It also checks that a fresh adapter changes nothing and that 10 steps on one example help.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from qwen_rl.config import LoRAConfig, ModelConfig, RLConfig, TrainConfig
from qwen_rl.train.gspo import RolloutRecord
from qwen_rl.train.mlx_backend import MLXQLoRABackend, clear_metal_cache, peak_metal_gb, reset_peak_metal
from qwen_rl.train.watchdog import read_swap_used_mb


def run_stage0_memory_test(
    *,
    model_id: str = "mlx-community/Qwen4-35B-A3B-4bit",
    piece_sizes: list[int] | None = None,
    context_prefill: int = 6000,
    overfit_steps: int = 10,
    upper_layers_only: Optional[int] = None,
    max_metal_gb: float = 68.0,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    piece_sizes = sorted(piece_sizes or [256, 512, 1024, 2048, 4096])
    cfg = TrainConfig(
        name="stage0_memory_test",
        model=ModelConfig(id=model_id),
        lora=LoRAConfig(rank=16, alpha=32.0, upper_layers_only=upper_layers_only),
        rl=RLConfig(rollouts_per_task=2, piece_size=piece_sizes[0], guidance_lambda=0.05),
    )

    backend = MLXQLoRABackend(cfg)
    mx = backend.mx
    swap_start = read_swap_used_mb()
    load_info = backend.load()

    # Check untrained adapter parity before any updates (zero-init lora_b => identical logits!)
    test_ids = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)
    logits_before = backend._forward_logits(test_ids)
    mx.eval(logits_before)
    with tempfile.TemporaryDirectory(prefix="qwenrl-parity-") as td:
        backend.save_adapter(Path(td))
        backend.load_adapter(Path(td))
    logits_after = backend._forward_logits(test_ids)
    mx.eval(logits_after)
    max_parity_diff = float(mx.max(mx.abs(logits_before - logits_after)).item())

    def _bench_one(written_tokens: int, ctx_tokens: int, steps: int = 1) -> dict[str, Any]:
        cfg.rl.piece_size = written_tokens
        reset_peak_metal(mx)
        sw0 = read_swap_used_mb()
        t0 = time.monotonic()
        prompt_ids = [10 + (i % 500) for i in range(max(16, ctx_tokens))]
        resp_ids_a = [20 + (i % 500) for i in range(written_tokens)]
        resp_ids_b = [600 + (i % 500) for i in range(written_tokens)]
        nlls_a: list[float] = []
        try:
            for _ in range(steps):
                # Compute real on-policy log-probs so GSPO ratio s_i starts at 1.0 (no cancellation or zero-grad)
                lps_a = backend._no_grad_sequence_logprobs(prompt_ids, resp_ids_a, cfg.rl.piece_size)
                lps_b = backend._no_grad_sequence_logprobs(prompt_ids, resp_ids_b, cfg.rl.piece_size)
                nlls_a.append(round(float(-np.mean(lps_a)), 5))
                rec_a = RolloutRecord(
                    task_id="memtest",
                    family="core_skills",
                    job="memtest",
                    prompt_ids=prompt_ids,
                    response_ids=resp_ids_a,
                    assistant_mask=[1] * written_tokens,
                    old_logprobs=lps_a.tolist(),
                    failed_turn_mask=[0] * written_tokens,
                    reward=1.0,
                    gate=1,
                )
                rec_b = RolloutRecord(
                    task_id="memtest",
                    family="core_skills",
                    job="memtest",
                    prompt_ids=prompt_ids,
                    response_ids=resp_ids_b,
                    assistant_mask=[1] * written_tokens,
                    old_logprobs=lps_b.tolist(),
                    failed_turn_mask=[1] * min(256, written_tokens) + [0] * max(0, written_tokens - 256),
                    guidance_note="Run Python before stating any number.",
                    teacher_prefix_ids=prompt_ids[-256:] + [1, 2, 3],
                    reward=0.0,
                    gate=0,
                )
                stats = backend.train_round([[rec_a, rec_b]], lr=1e-4 if steps > 1 else 1e-5)
                if stats.get("nan_grad"):
                    return {"ok": False, "error": "NaN gradient", "written_tokens": written_tokens, "context_tokens": ctx_tokens}
            if steps > 1:
                lps_a_end = backend._no_grad_sequence_logprobs(prompt_ids, resp_ids_a, cfg.rl.piece_size)
                nlls_a.append(round(float(-np.mean(lps_a_end)), 5))
            peak = peak_metal_gb(mx)
            sw_delta = round(read_swap_used_mb() - sw0, 1)
            ok = peak <= max_metal_gb
            return {
                "ok": ok,
                "written_tokens": written_tokens,
                "context_tokens": ctx_tokens,
                "steps": steps,
                "peak_metal_gb": peak,
                "swap_growth_mb": sw_delta,
                "seconds_per_step": round((time.monotonic() - t0) / max(steps, 1), 2),
                "positive_nlls": nlls_a,
                "loss_fell": (len(nlls_a) >= 2 and nlls_a[-1] < nlls_a[0]) if steps > 1 else None,
            }
        except Exception as e:
            clear_metal_cache(mx)
            return {
                "ok": False,
                "written_tokens": written_tokens,
                "context_tokens": ctx_tokens,
                "error": str(e)[:240],
                "peak_metal_gb": peak_metal_gb(mx),
            }

    results: list[dict[str, Any]] = []
    largest_ok = 0
    for psz in piece_sizes:
        r = _bench_one(psz, ctx_tokens=0, steps=1)
        results.append(r)
        if not r.get("ok"):
            break  # bigger pieces need more; do not push the Mac into swap
        largest_ok = psz

    # Test 4: largest working piece + 30k context prefill
    if largest_ok > 0:
        results.append(_bench_one(largest_ok, ctx_tokens=context_prefill, steps=1))

    # 10-step overfit sanity test on a compact sequence
    overfit = _bench_one(min(512, largest_ok or 512), ctx_tokens=64, steps=overfit_steps)

    with_context = results[-1] if largest_ok else {}
    if largest_ok and not with_context.get("ok"):
        largest_ok //= 2  # fits alone but not behind a long prompt
    stop_rule_triggered = largest_ok < min(piece_sizes)
    report = {
        "model_id": model_id,
        "upper_layers_only": upper_layers_only,
        "load_info": load_info,
        "adapter_parity_max_diff": max_parity_diff,
        "adapter_parity_ok": max_parity_diff < 1e-4,
        "tests": results,
        "overfit_test": overfit,
        "largest_passing_piece": largest_ok,
        "swap_total_growth_mb": round(read_swap_used_mb() - swap_start, 1),
        "stop_rule_triggered": stop_rule_triggered,
        "recommendation": (
            f"Set rl.piece_size to {largest_ok}"
            if not stop_rule_triggered
            else "Nothing fits. Stop other models on this Mac, or retry with --upper-layers-only 20."
        ),
    }

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        lines = [
            f"# Stage 0 Memory Test Report (`{model_id}`)",
            "",
            f"- **Recommendation:** **{report['recommendation']}**",
            f"- **Adapter parity max diff:** `{max_parity_diff:.2e}` (ok=`{report['adapter_parity_ok']}`)",
            f"- **Patched n-gram modules:** `{load_info.get('patched_ngram_modules')}`",
            "",
            "| Piece | Context Prefill | OK | Peak Metal GB | Swap Δ MiB | Sec/Step | Error |",
            "|---|---|---|---|---|---|---|",
        ]
        for t in results:
            lines.append(
                f"| {t['written_tokens']} | {t['context_tokens']} | {t.get('ok')} | "
                f"{t.get('peak_metal_gb', '—')} | {t.get('swap_growth_mb', '—')} | "
                f"{t.get('seconds_per_step', '—')} | {t.get('error', '')} |"
            )
        out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    backend.unload()
    return report
