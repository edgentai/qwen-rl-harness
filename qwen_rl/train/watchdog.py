"""Remote Mac Studio safety watchdog (Section 20 & 24 of RL_FINETUNING_GUIDE.md).

Guards against remote outages:
- Never modifies `iogpu.wired_limit_mb` (avoids documented M3 Ultra kernel panics).
- Tracks macOS swap usage growth (`sysctl vm.swapusage`) and peak Metal memory.
- Enforces optional training hours window (e.g. `01:00-07:00`) around student TTS.
- Detects NaN gradients, KL blow-up, or diversity collapse -> recommends rollback.
- Optionally checks a service that shares the Mac (`ops.tts_health_url`).
"""

from __future__ import annotations

import datetime as dt
import re
import subprocess
from dataclasses import dataclass
from typing import Any, Optional

import httpx

from qwen_rl.config import OpsConfig


@dataclass
class GuardVerdict:
    ok: bool
    action: str           # "continue" | "pause_window" | "rollback" | "stop_memory"
    reason: str = ""


def read_swap_used_mb() -> float:
    """Read current macOS swap used in MiB from `sysctl vm.swapusage` (0.0 if unavailable)."""
    try:
        out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True, timeout=5)
        m = re.search(r"used\s*=\s*([\d.]+)([MGT])", out)
        if not m:
            return 0.0
        val = float(m.group(1))
        unit = m.group(2)
        if unit == "G":
            return round(val * 1024.0, 2)
        if unit == "T":
            return round(val * 1024.0 * 1024.0, 2)
        return round(val, 2)
    except Exception:
        return 0.0


def inside_training_window(window: Optional[str], now: Optional[dt.datetime] = None) -> bool:
    """Check if local time is inside `HH:MM-HH:MM` (supports overnight ranges like 23:00-07:00)."""
    if not window or not window.strip():
        return True
    m = re.match(r"^\s*(\d{2}):(\d{2})\s*-\s*(\d{2}):(\d{2})\s*$", window)
    if not m:
        raise ValueError(f"Invalid training_window format {window!r}; expected 'HH:MM-HH:MM'")
    sh, sm, eh, em = (int(x) for x in m.groups())
    cur = now or dt.datetime.now()
    cur_min = cur.hour * 60 + cur.minute
    start_min = sh * 60 + sm
    end_min = eh * 60 + em
    if start_min <= end_min:
        return start_min <= cur_min < end_min
    return cur_min >= start_min or cur_min < end_min


def check_tts_health(url: Optional[str], timeout_s: float = 5.0) -> dict[str, Any]:
    if not url:
        return {"checked": False, "ok": True, "detail": "no tts_health_url configured"}
    try:
        r = httpx.get(url, timeout=timeout_s, follow_redirects=True)
        return {"checked": True, "ok": r.status_code < 500, "status_code": r.status_code}
    except Exception as e:
        return {"checked": True, "ok": False, "detail": str(e)[:160]}


class StudioWatchdog:
    def __init__(self, ops: OpsConfig):
        self.ops = ops
        self.baseline_swap_mb = read_swap_used_mb()

    def check_before_round(self, now: Optional[dt.datetime] = None) -> GuardVerdict:
        if not inside_training_window(self.ops.training_window, now=now):
            return GuardVerdict(False, "pause_window", f"outside training window {self.ops.training_window}")
        swap_now = read_swap_used_mb()
        growth = swap_now - self.baseline_swap_mb
        if growth > self.ops.max_swap_growth_mb:
            return GuardVerdict(False, "stop_memory", f"swap grew by {growth:.1f} MiB (cap {self.ops.max_swap_growth_mb})")
        return GuardVerdict(True, "continue")

    def check_after_round(self, metrics: dict[str, Any]) -> GuardVerdict:
        if metrics.get("nan_grad"):
            return GuardVerdict(False, "rollback", "NaN/Inf gradient encountered")
        peak_gb = float(metrics.get("peak_metal_gb") or 0.0)
        if peak_gb > self.ops.max_metal_gb:
            return GuardVerdict(False, "stop_memory", f"peak Metal memory {peak_gb:.2f} GB exceeded safe cap {self.ops.max_metal_gb} GB")
        # Measured after the step. The ratio inside the step is ~0 by construction and warns of nothing.
        kl = abs(float(metrics.get("policy_shift_after_update") or 0.0))
        if kl > self.ops.max_kl_from_base:
            return GuardVerdict(False, "rollback", f"policy divergence KL {kl:.4f} exceeded {self.ops.max_kl_from_base}")
        div = float(metrics.get("answer_diversity", 1.0))
        if div < self.ops.min_answer_diversity:
            return GuardVerdict(False, "rollback", f"answer diversity collapsed to {div:.3f} (< {self.ops.min_answer_diversity})")
        return GuardVerdict(True, "continue")
