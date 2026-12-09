#!/usr/bin/env bash
# The one check command: lint the files added by the validation part, then run the whole test
# suite. It needs no data. Any step that cannot run is a failure, never a skip.
#   bash validation_part/check.sh
#   PYTHON=/path/to/python bash validation_part/check.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PY" ]; then
  echo "FAIL: no Python at $PY. Create the environment (validation_part/README.md) or set PYTHON." >&2
  exit 1
fi
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "FAIL: Python 3.10 or later is required")'

RUFF="${RUFF:-$(dirname "$PY")/ruff}"
if [ ! -x "$RUFF" ]; then RUFF="$(command -v ruff || true)"; fi
if [ -z "$RUFF" ]; then
  echo "FAIL: ruff not found. Install it in the environment (validation_part/README.md)." >&2
  exit 1
fi

LINTED=(
  .claude/hooks/guard_raw_data.py
  .claude/hooks/guard_july.py
  .claude/hooks/shellparse.py
  tests/test_validation_protocol.py
  tests/test_claude_hooks.py
  validation_part/build_preprocessing.py
  validation_part/protocol.py
  validation_part/verify_protocol.py
  validation_part/label_coverage.py
  validation_part/model_study.py
  validation_part/run_study.py
  validation_part/report_study.py
  validation_part/final_run.py
  validation_part/loao.py
  validation_part/run_loao.py
  validation_part/report_loao.py
  tests/test_loao.py
  validation_part/tracks.py
  validation_part/run_tracks.py
  validation_part/report_tracks.py
  validation_part/reconcile_rmse.py
  validation_part/baseline_support.py
  tests/test_tracks.py
  validation_part/extra_tracks.py
  validation_part/run_extra.py
  validation_part/report_extra.py
  tests/test_extra_tracks.py
  tests/test_protocol_module.py
  tests/test_final_period.py
  tools/compare_reference.py
  tests/test_compare_reference.py
)
echo "== lint ($("$RUFF" --version))"
"$RUFF" check --config validation_part/ruff.toml "${LINTED[@]}"
echo "== tests ($("$PY" --version))"
"$PY" -m pytest -q tests
echo "== check passed"
