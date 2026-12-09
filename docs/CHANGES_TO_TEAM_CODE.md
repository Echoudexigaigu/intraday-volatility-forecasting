# Changes to the team's code

Every edit the submission branch made to a classmate's file, by chunk. "Mechanical" means no
change of behaviour. The classmates' original branches are untouched; `docs/PROVENANCE.md` maps each
moved file to its origin and its authors. `reference/CHANGES.md` lists the changes that moved a
reported number (none so far).

| Chunk | File (new path) | Owner | Change | Why |
|---|---|---|---|---|
| C1 | all of `src/`, `scripts/`, notebooks | all | moved into the package `intraday_vol`; imports absolute; `sys.path` and `ROOT` lines removed; `ruff format`; `zip(..., strict=False)` written out | one installable package, one style; mechanical |
| C2 | `data/build.py` (from cells 1, 3, 5 of `notebooks/02_preprocessing.ipynb`) | Faru | the build code moved out of the notebook into a module, split into `daily_coverage`, `scoring_coverage`, `load_asset`, `label_sensitivity`, `build`; same logic and the same outputs | a build that can be run, imported and tested without a notebook |
| C2 | `notebooks/02_preprocessing.ipynb` | Faru | calls `build()` and displays the audit tables (cells 6 and 7 unchanged) | no second copy of the build code |
| C2 | `data/target.py` (was `features/targets.py`) | Can / Faru | moved next to the code that builds the bars | labels are part of the data stage (section 3) |
| C2 | `docs/stages/02-data.md` (was `START_HERE.md`) | Faru | run section rewritten for the package; stage table added; the rest unchanged | hand-in documentation |
| C2 | `data/build_preprocessing.py` | Malo | deleted: it only executed the notebook cells that `build.py` now contains | no longer needed |
