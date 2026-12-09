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
| C3 | `validation/folds.py` (`inner_split`) | Haoxuan | one inner split: the last 20 % of the training trading days with a purge, as `models/fit.temporal_inner` already did; the calendar-month rule stays as `calendar_month_split` for the audit that compares the two | the selection code tuned on the last calendar month while the models tuned on the last 20 % of days (two rules for one protocol) |
| C3 | `models/fit.py` (`temporal_inner`) | Haoxuan | delegates to `inner_split`; same rows (the 53 reference tables are unchanged) | one implementation |
| C3 | `features/run_selection.py`, `features/selection.py` | Can | tunes with the unified split; loads the bars with a filter before the final period and uses the cached development table instead of building one from all bars | the final period is never read; one feature table for every study; the lists and tables are regenerated (`results/feature_selection/`, `configs/selected_features.yaml`), the originals kept under `legacy_calendar_month` |
| C3 | `features/build.py` | Can | gains `period_end`, `dev_bars`, `feature_cache` (moved from `studies/model_study.py`) | the helpers belong to the feature stage |
| C3 | `docs/stages/04-features.md` (was `FEATURE_ENGINEERING.md`) | Can | run section, validation design and inner split rewritten; results regenerated | hand-in documentation |
| C4 | `validation/folds.py` (was also `validation/protocol.py`) | Haoxuan, Malo | the whole of section 6 in one module: Haoxuan's purged folds and the inner split, Malo's development guard, coverage rule, audit and fingerprint | one place for the protocol |
| C4 | `models/run_regression.py` | Haoxuan | refuses the final-period flag after its own checks (the one locked entry point is `validation/final.py`) | the flag had no guard against a second run; the module goes in C6 |
| C4 | `configs/experiment.yaml` | all | nine keys nothing reads removed (`purge_minutes`, `n_folds`, `strategy`, `leave_one_asset_out`, `high_volatility_quantile`, `frequency`, `device`, `models`, `output`) | a config that only holds live settings; `modeling.yaml` is unchanged, so the frozen files stay valid |
| C6 | `models/run_regression.py`, `notebook_tools.run_regression` | Haoxuan | removed; `load_panel` moved to `studies/extra_experiments.py` unchanged | the first runner is replaced by the validated grid (`studies/run_study.py`); only `load_panel` was still used |
| C6 | `results/regression/`, `results/logs/`, `results/figures/modeling/` | Haoxuan | removed (1 039 files, 12 MB) | outputs of the removed runner, on the old protocol and the old selected features; the validated tables are in `validation_part/reports/` |
| C6 | `notebooks/` | Haoxuan, Faru, Can | notebooks 02 and 04 to 08 replaced by `3_models`, `4_validation`, `6_extras` (result viewers); 01 and 03 renamed `1_data`, `2_features`, re-executed | notebooks 04 to 08 no longer matched the code and could not be rerun |
