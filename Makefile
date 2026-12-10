# Entry points of the repository. Run from the repository root.
PYTHON ?= python3
PY ?= .venv/bin/python
RUFF ?= .venv/bin/ruff

.PHONY: setup check

setup:            ## create .venv (Python 3.10 or later: make setup PYTHON=python3.12) and install the package
	$(PYTHON) -c 'import sys; sys.exit("Python 3.10 or later is required, got " + sys.version.split()[0] if sys.version_info < (3, 10) else 0)'
	$(PYTHON) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

check:            ## lint and every test, no data needed (about 20 seconds)
	$(RUFF) check src tests
	$(RUFF) format --check src tests
	$(PY) -m pytest -q tests
