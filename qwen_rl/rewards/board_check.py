"""The whiteboard's own layout check (`vendor/board/board_lint.js`), kept running so that a check takes milliseconds."""

from __future__ import annotations

import atexit
import json
import queue
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
LINT_JS = _REPO_ROOT / "vendor" / "board" / "board_lint.js"


class _Server:
    """One Node process that lays out one script per line. A script that hangs or breaks it costs only that process."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self.lines: queue.Queue[str | None] = queue.Queue()

    def _start(self) -> None:
        self.proc = subprocess.Popen(["node", str(LINT_JS), "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
        self.lines = lines = queue.Queue()
        out = self.proc.stdout

        def read() -> None:
            for line in out:  # type: ignore[union-attr]
                lines.put(line)
            lines.put(None)
        threading.Thread(target=read, daemon=True).start()

    def stop(self) -> None:
        if self.proc:
            self.proc.kill()
            self.proc.wait()
            self.proc = None

    def ask(self, payload: str, timeout: float) -> str | None:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            try:
                self.proc.stdin.write(payload + "\n")  # type: ignore[union-attr]
                self.proc.stdin.flush()  # type: ignore[union-attr]
                line = self.lines.get(timeout=timeout)
            except (queue.Empty, OSError):
                line = None
            if line is None:
                self.stop()
            return line


_server = _Server()
atexit.register(_server.stop)


def lint_board_script(script: dict[str, Any], *, timeout: int = 15) -> dict[str, Any]:
    """Lay the script out and return {ok, problems, warnings, ran}. `ran` is False only when the check itself is not possible here."""
    if not shutil.which("node"):
        return {"ok": False, "problems": ["node binary not found"], "warnings": [], "ran": False}
    if not LINT_JS.exists():
        return {"ok": False, "problems": [f"missing {LINT_JS}"], "warnings": [], "ran": False}
    line = _server.ask(json.dumps({"script": script}, ensure_ascii=False), timeout)
    if line is None:
        return {"ok": False, "problems": ["the board could not be laid out in time"], "warnings": [], "ran": True}
    out = json.loads(line)
    problems = [str(p) for p in out.get("problems") or []]
    return {"ok": not problems, "problems": problems, "warnings": list(out.get("warnings") or []), "ran": True}
