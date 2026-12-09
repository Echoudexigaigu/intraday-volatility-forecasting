# Entry points of the submission. Run from the repository root.
PY ?= .venv/bin/python

.PHONY: check compare compare-full

check:            ## lint and every test, no data needed (about 20 seconds)
	bash validation_part/check.sh

compare:          ## regenerate the cheap tables and compare them with the reference (about 1 minute)
	$(PY) tools/compare_reference.py --regenerate

compare-full:     ## as compare, plus the frozen path on development fold 4 (about 5 minutes)
	$(PY) tools/compare_reference.py --regenerate --dry-run
