# Entry points of the repository. Run from the repository root.
PY ?= .venv/bin/python
RUFF ?= .venv/bin/ruff

.PHONY: setup check compare compare-full provenance

setup:            ## create .venv and install the package with its development tools
	python3 -m venv .venv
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
