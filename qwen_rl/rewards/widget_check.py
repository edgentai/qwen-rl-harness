"""Static + optional headless-Chrome widget checker (`vendor/pagelab/verify.js`)."""

from __future__ import annotations

import json
import re
import shutil
import os
import signal
import subprocess
from pathlib import Path
from typing import Any

from qwen_rl.rewards.trust import MissingToolError

_REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFY_JS = _REPO_ROOT / "vendor" / "pagelab" / "verify.js"
THEME_CSS = _REPO_ROOT / "vendor" / "pagelab" / "theme.css"


def static_widget_check(widget: dict[str, Any], *, prefix: str = "w0-", require_test: bool = True) -> tuple[bool, list[str]]:
    """Fast deterministic checks that run everywhere (even without Chrome)."""
    errors: list[str] = []
    for req in ("heading", "html", "script", "explanation") + (("test",) if require_test else ()):
        if not str(widget.get(req) or "").strip():
            errors.append(f"missing required field `{req}`")
    html = str(widget.get("html") or "")
    ids = re.findall(r'\bid=["\']([^"\']+)["\']', html)
    if not ids:
        errors.append("widget html defines no element ids")
    bad_ids = [i for i in ids if not i.startswith(prefix)]
    if bad_ids:
        errors.append(f"ids must start with {prefix!r}, got {bad_ids[:4]}")
    if not re.search(r"<(input|button|select)\b", html, re.I):
        errors.append("widget has no interactive control (<input>, <button>, or <select>)")
    if re.search(r"<script\b[^>]+src=[\"']https?://", html, re.I):
        errors.append("external third-party script URLs are forbidden inside widgets")
    return len(errors) == 0, errors


def run_widget_page(widget: dict[str, Any], tests: list[dict[str, str]], *, timeout: int = 60) -> dict[str, Any]:
    """Open the widget in headless Chrome, run `tests`, return {"tests": [...], "errors": [...]}.

    Raises MissingToolError when the browser cannot run here: that says nothing about the widget.
    """
    if not shutil.which("node") or not VERIFY_JS.exists():
        raise MissingToolError("node or vendor/pagelab/verify.js is missing")
    theme = THEME_CSS.read_text(encoding="utf-8") if THEME_CSS.exists() else ""
    page_html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        # A widget written by the model must not reach the network from this machine.
        "<meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; "
        "style-src 'unsafe-inline'; img-src data:\">"
        f"<style>{theme}\n{widget.get('css', '')}</style></head><body>"
        f"<main id='content'><div class='visualization-container' data-section='w0-figure'>"
        f"<h4>{widget.get('heading', '')}</h4>{widget.get('html', '')}</div></main>"
        f"<script>{widget.get('script', '')}</script></body></html>"
    )
    job = {"html": page_html, "width": 900, "height": 800, "settle_ms": 500, "tests": tests}
    proc = subprocess.Popen(["node", str(VERIFY_JS)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = proc.communicate(json.dumps(job), timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)  # verify.js closes its Chrome on SIGTERM
        proc.communicate()
        return {"tests": [{"name": t["name"], "ok": False, "detail": "the page never finished"} for t in tests], "errors": []}
    try:
        out = json.loads(stdout)
    except ValueError:
        raise MissingToolError(f"verify.js: {(stderr or stdout)[-200:]}") from None
    if out.get("fatal"):
        raise MissingToolError(str(out["fatal"]))
    return {"tests": out.get("tests") or [], "errors": list(out.get("errors") or []), "measure": out.get("measure") or {}}


def browser_widget_check(widget: dict[str, Any], *, prefix: str = "w0-") -> tuple[bool, list[str]]:
    """Run the widget with its own test, then again with its script removed.

    A test that still passes on the dead copy proves nothing about the widget.
    """
    test = [{"name": "own test", "js": str(widget.get("test") or "")}]
    live = run_widget_page(widget, test)
    errs = list(live["errors"]) + [t.get("detail") for t in live["tests"] if not t["ok"]]
    errs += [p.get("detail") or p.get("what") for p in (live["measure"].get("problems") or [])]
    if not errs and run_widget_page({**widget, "script": ""}, test)["tests"][0]["ok"]:
        errs.append("its own test passes even with the script removed")
    return not errs, [str(e) for e in errs if e]
