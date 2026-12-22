"""Sandboxed Python execution for model-generated code and task verification.

Vendored and simplified from ai-tutor-v2's host_sandbox.py + code_check.py:
- On macOS, wraps execution in `sandbox-exec` (no network, no reading ~/.ssh or .env,
  writes only inside the ephemeral temp dir).
- Automatically detects nested sandboxes (when already running inside a sandboxed runner).
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

OUTPUT_LIMIT = 2500
_KEEP_ENV = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "USER", "LOGNAME", "SHELL", "TERM")
_SERVICES = (
    "com.apple.SecurityServer",
    "com.apple.securityd",
    "com.apple.pasteboard.1",
    "com.apple.coreservices.launchservicesd",
)


def _q(path: str) -> str:
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _readable_paths(python_bin: str) -> list[str]:
    paths = [Path(sys.prefix), Path(sys.base_prefix), Path(sys.executable).resolve().parent.parent,
             Path(python_bin).parent.parent, Path(python_bin).resolve().parent.parent]
    return [os.path.realpath(p) for p in paths if p.exists()]


def _sandbox_profile(writable: list[str], python_bin: str) -> str:
    home = os.path.realpath(Path.home())
    allow_read = " ".join(f"(subpath {_q(os.path.realpath(p))})" for p in (_readable_paths(python_bin) + list(writable)))
    allow_write = " ".join(f"(subpath {_q(os.path.realpath(p))})" for p in writable)
    return "".join([
        "(version 1)(allow default)",
        "(deny network*)",
        f"(deny file-read-data (subpath {_q(home)}))",
        f"(allow file-read-data {allow_read})",
        r'(deny file-read-data (regex #"/\.env(\.[^/]*)?$"))',
        "(deny file-write*)",
        f'(allow file-write* {allow_write} (subpath "/dev"))',
        "(deny lsopen)(deny appleevent-send)",
        "(deny mach-lookup " + " ".join(f"(global-name {_q(s)})" for s in _SERVICES) + ")",
        "(deny signal)(allow signal (target same-sandbox))",
    ])


@functools.lru_cache(maxsize=1)
def _nested_sandbox() -> bool:
    if not shutil.which("sandbox-exec"):
        return False
    try:
        r = subprocess.run(
            ["sandbox-exec", "-p", "(version 1)(allow default)", "/usr/bin/true"],
            capture_output=True, text=True, timeout=10,
        )
        return r.returncode != 0 and "Operation not permitted" in (r.stderr or "")
    except (OSError, subprocess.TimeoutExpired):
        return False


def _clip(text: str) -> str:
    text = (text or "").strip()
    if len(text) <= OUTPUT_LIMIT:
        return text
    half = OUTPUT_LIMIT // 2
    return text[:half] + "\n…\n" + text[-half:]


def run_python(code: str, *, timeout: int = 15, python_bin: str | None = None) -> dict:
    """Execute Python code in an isolated temp directory (and macOS sandbox-exec when available)."""
    workdir = tempfile.mkdtemp(prefix="qwenrl-py-")
    try:
        script = Path(workdir) / "snippet.py"
        script.write_text(code, encoding="utf-8")
        env = {k: os.environ[k] for k in _KEEP_ENV if k in os.environ}
        env.update({
            "HOME": workdir,
            "TMPDIR": workdir,
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": workdir,
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
        })
        py = python_bin or sys.executable
        cmd = [py, "-I", str(script)]
        use_sb = os.getenv("QWEN_RL_SANDBOX", "on").strip().lower() not in ("0", "off", "false", "no")
        if use_sb and shutil.which("sandbox-exec") and not _nested_sandbox():
            cmd = ["sandbox-exec", "-p", _sandbox_profile([workdir], py), *cmd]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            return {
                "status": "timeout",
                "stdout": _clip(e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")),
                "stderr": f"Timed out after {timeout}s",
                "seconds": round(time.monotonic() - t0, 2),
            }
        dt = round(time.monotonic() - t0, 2)
        stderr = proc.stderr or ""
        status = "ok" if proc.returncode == 0 else "failed"
        missing = re.search(r"ModuleNotFoundError: No module named '([\w.]+)'", stderr)
        if status == "failed" and missing:
            status = "skipped"
            stderr = f"missing module: {missing.group(1)}"
        return {
            "status": status,
            "stdout": _clip(proc.stdout),
            "stderr": _clip(stderr),
            "seconds": dt,
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
