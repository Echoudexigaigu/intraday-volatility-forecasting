#!/usr/bin/env bash
# The one check command: lint the whole tree (settings in pyproject.toml), then run every test. It needs no data. Any step that cannot run is a failure, never a skip.
#   bash scripts/check.sh
#   PYTHON=/path/to/python bash scripts/check.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PY" ]; then
  echo "FAIL: no Python at $PY. Create the environment (README.md) or set PYTHON." >&2
  exit 1
fi
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "FAIL: Python 3.10 or later is required")'

RUFF="${RUFF:-$(dirname "$PY")/ruff}"
if [ ! -x "$RUFF" ]; then RUFF="$(command -v ruff || true)"; fi
if [ -z "$RUFF" ]; then
  echo "FAIL: ruff not found. Install it in the environment (README.md)." >&2
  exit 1
fi

echo "== lint ($("$RUFF" --version))"
"$RUFF" check src tests tools .claude/hooks
"$RUFF" format --check src tests tools
echo "== tests ($("$PY" --version))"
"$PY" -m pytest -q tests
echo "== check passed"
