"""Mac Studio preflight diagnostic (`qwen-rl doctor`).

Checks hardware, Metal working-set cap, MLX & mlx-lm versions, Qwen4 support,
Node board linter, sandbox-exec, Chrome/Playwright, SymPy, and TTS status —
producing a compact JSON + Markdown report Claude Code can read in seconds.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from qwen_rl.rewards.board_check import lint_board_script
from qwen_rl.rewards.computed_checks import tool_status
from qwen_rl.train.watchdog import check_tts_health, read_swap_used_mb


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _sysctl(key: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True, timeout=5).strip()
    except Exception:
        return ""


def _check_mlx() -> dict[str, Any]:
    info: dict[str, Any] = {
        "available": False,
        "version": _pkg_version("mlx"),
        "mlx_lm_version": _pkg_version("mlx-lm"),
        "metal_working_set_gb": None,
        "qwen4_model_module": False,
    }
    try:
        import mlx.core as mx
        info["available"] = True
        if hasattr(mx, "metal") and hasattr(mx.metal, "device_info"):
            dev = mx.metal.device_info()
            ws = dev.get("max_recommended_working_set_size")
            if ws:
                info["metal_working_set_gb"] = round(float(ws) / (1024 ** 3), 2)
            info["device_name"] = dev.get("device_name") or dev.get("architecture")
    except Exception as e:
        info["error"] = str(e)[:160]

    try:
        import mlx_lm.models as m_pkg
        models_dir = Path(m_pkg.__file__).parent
        qwen_files = sorted(p.name for p in models_dir.glob("*qwen*"))
        info["mlx_lm_qwen_models"] = qwen_files
        import importlib.util
        info["qwen4_model_module"] = importlib.util.find_spec("mlx_lm.models.qwen4_exp") is not None
    except Exception:
        pass
    return info


def run_doctor(*, tts_url: str | None = None, output_path: str | Path | None = None) -> dict[str, Any]:
    ram_bytes = _sysctl("hw.memsize")
    ram_gb = round(int(ram_bytes) / (1024 ** 3), 1) if ram_bytes.isdigit() else None
    chrome_paths = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        os.environ.get("CHROME_PATH", ""),
    ]
    chrome = next((p for p in chrome_paths if p and Path(p).exists()), None)

    # Live board_lint sanity test
    demo_board = {
        "title": "Sanity check",
        "beats": [{"say": "Check one line on the board.", "draw": [{"write": "ok", "id": "k1", "at": "top-left"}]}],
    }
    board_probe = lint_board_script(demo_board)

    report: dict[str, Any] = {
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu": _sysctl("machdep.cpu.brand_string"),
            "ram_gb": ram_gb,
            "swap_used_mb": read_swap_used_mb(),
            "python": sys.version.split()[0],
        },
        "mlx": _check_mlx(),
        "tools": {
            "node": shutil.which("node"),
            "npm": shutil.which("npm"),
            "git": shutil.which("git"),
            "sandbox_exec": shutil.which("sandbox-exec"),
            "chrome": chrome,
            "sympy": _pkg_version("sympy"),
            "manim": _pkg_version("manim"),
        },
        "board_lint_smoke": {"ran": board_probe["ran"], "ok": board_probe["ok"], "problems": board_probe["problems"]},
        "tts": check_tts_health(tts_url),
        # Checks that run the answer. A task whose tool is false here is left out of training.
        "executed_checks": tool_status(),
        "ready_for_stage0_memory_test": False,
    }
    report["ready_for_stage0_memory_test"] = bool(
        report["mlx"]["available"] and report["mlx"]["qwen4_model_module"]
    )

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        md_lines = [
            "# Studio Preflight Doctor Report",
            "",
            f"- **Host:** {report['host']['cpu']} ({report['host']['ram_gb']} GB RAM, swap {report['host']['swap_used_mb']} MiB)",
            f"- **Python:** {report['host']['python']}",
            f"- **MLX:** available=`{report['mlx']['available']}` (mlx `{report['mlx']['version']}`, mlx-lm `{report['mlx']['mlx_lm_version']}`)",
            f"- **Metal working set cap:** `{report['mlx']['metal_working_set_gb']}` GiB",
            f"- **Qwen4 model module detected:** `{report['mlx']['qwen4_model_module']}`",
            f"- **Node board_lint smoke:** ran=`{board_probe['ran']}`, ok=`{board_probe['ok']}`",
            f"- **Chrome:** `{chrome}` | **SymPy:** `{report['tools']['sympy']}` | **sandbox-exec:** `{bool(report['tools']['sandbox_exec'])}`",
            f"- **Executed checks:** `{report['executed_checks']}`",
            f"- **Ready for Stage 0 memory test:** `{report['ready_for_stage0_memory_test']}`",
        ]
        out.with_suffix(".md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report
