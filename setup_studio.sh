#!/usr/bin/env bash
set -euo pipefail

# Sets up this folder on the Mac Studio: its own .venv, the checkers, the tests, and the doctor.
# Nothing outside this folder is changed and no model is downloaded.
# WITH_MANIM=1 ./setup_studio.sh also installs Manim (it needs `brew install cairo pango pkg-config`).

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
if command -v python3.12 >/dev/null 2>&1; then
  PYTHON="python3.12"
elif command -v python3.13 >/dev/null 2>&1; then
  PYTHON="python3.13"
elif command -v python3.11 >/dev/null 2>&1; then
  PYTHON="python3.11"
fi

echo "==> Using $PYTHON ($($PYTHON --version))"
if [ ! -d ".venv" ]; then
  "$PYTHON" -m venv .venv
fi

.venv/bin/pip install --upgrade pip wheel setuptools
.venv/bin/pip install -e ".[studio,dev]"
if [ "${WITH_MANIM:-0}" = "1" ]; then
  .venv/bin/pip install -e ".[manim]"
fi

if command -v npm >/dev/null 2>&1; then
  echo "==> Installing the browser checker's one dependency"
  (cd vendor/pagelab && npm ci --no-audit --no-fund)
else
  echo "!! Node is missing: widget and whiteboard tasks will be left out. Install it with: brew install node"
fi

echo "==> Running unit tests (no model download)"
.venv/bin/pytest

echo "==> Running studio preflight doctor"
.venv/bin/qwen-rl doctor --output results/doctor.json
echo "==> Done. Review results/doctor.json and REMOTE_RUNBOOK.md."
