"""Deterministic whiteboard script linter using vendored FlowBoard engine (`vendor/board/board_lint.js`)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
LINT_JS = _REPO_ROOT / "vendor" / "board" / "board_lint.js"


def lint_board_script(script: dict[str, Any], *, timeout: int = 15) -> dict[str, Any]:
    """Run the real FlowBoard layout engine in Node.js and return {ok, problems, warnings, elements}."""
    if not shutil.which("node"):
        return {"ok": False, "problems": ["node binary not found"], "warnings": [], "elements": [], "ran": False}
    if not LINT_JS.exists():
        return {"ok": False, "problems": [f"missing {LINT_JS}"], "warnings": [], "elements": [], "ran": False}
    payload = json.dumps({"script": script}, ensure_ascii=False)
    try:
        proc = subprocess.run(
            ["node", str(LINT_JS)],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "problems": ["board_lint timed out"], "warnings": [], "elements": [], "ran": False}
    if proc.returncode != 0 and not proc.stdout.strip():
        return {"ok": False, "problems": [f"board_lint exited {proc.returncode}: {proc.stderr[:200]}"],
                "warnings": [], "elements": [], "ran": False}
    try:
        out = json.loads(proc.stdout)
    except ValueError:
        return {"ok": False, "problems": ["board_lint returned non-JSON"], "warnings": [], "elements": [], "ran": False}
    problems = list(out.get("problems") or [])
    warnings = list(out.get("warnings") or [])
    return {
        "ok": len(problems) == 0,
        "problems": problems,
        "warnings": warnings,
        "elements": out.get("elements") or [],
        "ran": True,
    }
