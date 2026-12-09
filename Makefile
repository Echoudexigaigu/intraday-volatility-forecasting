# Entry points of the repository. Run from the repository root.
PYTHON ?= python3
PY ?= .venv/bin/python
RUFF ?= .venv/bin/ruff

.PHONY: setup check compare compare-full provenance

setup:            ## create .venv (Python 3.10 or later: make setup PYTHON=python3.12) and install the package
	$(PYTHON) -c 'import sys; sys.exit("Python 3.10 or later is required, got " + sys.version.split()[0] if sys.version_info < (3, 10) else 0)'
	$(PYTHON) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

check:            ## lint and every test, no data needed (about 20 seconds)
	$(RUFF) check src tests tools
	$(RUFF) format --check src tests tools
	$(PY) -m pytest -q tests

compare:          ## regenerate the cheap tables and compare them with the reference (about 1 minute)
	$(PY) tools/compare_reference.py --regenerate

compare-full:     ## as compare, plus the frozen path on development fold 4 (about 5 minutes)
	$(PY) tools/compare_reference.py --regenerate --dry-run

provenance:       ## rewrite docs/PROVENANCE.md (who wrote each moved file)
	$(PY) tools/provenance.py
