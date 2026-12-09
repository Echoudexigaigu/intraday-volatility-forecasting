# validation_part: the validation work of this project

> **Since chunk C1 the code lives in the package `src/intraday_vol/`** (install with
> `pip install -e .`; run modules with `python -m intraday_vol.<module>`). The file names in the
> table below are the old ones; `docs/PROVENANCE.md` maps each to its new path. Reports, frozen
> files and logs have not moved yet.


My part of the team project is validation (PDF section 6). Everything of mine that is not a test
or Claude Code configuration is here; classmates' files are never edited.

**Read first:** `STATUS.md`, then `REPORT_SECTION.md` (the results), `reports/00` to `06` (one per
stage), `DECISIONS.md` (why), `PROPOSALS.md` (for classmates), `DEFENCE_SHEET.md` (for the oral).

| File | What it is |
|---|---|
| `STATUS.md` | Where things stand, at most 100 words, rewritten at each stage |
| `REPORT_SECTION.md` | The validation section for the team report (at most 1,200 words plus tables, every number traced to a file) |
| `DEFENCE_SHEET.md` | Two-page sheet for the oral: choices, ten questions, definitions |
| `TEAM_MESSAGE.md` | The message for the team chat (at most 120 words) |
| `DECISIONS.md` | Decision log: what, why, alternatives |
| `EXPERIMENTS.md` | Everything run, including failures, with numbers and commits |
| `PROPOSALS.md` | Suggestions for classmates, grouped by owner, ranked |
| `reports/NN-<slug>.md` | One report per stage |
| `check.sh` | The one check command: lint + all tests, no data needed |
| `protocol.py` | The validation protocol (PDF section 6): folds, inner split, audit, coverage rule, fingerprint |
| `verify_protocol.py` | Runs the protocol on the active build (rows before the final split only) and writes the report tables |
| `build_preprocessing.py` | Regenerates the preprocessing build from notebook 02's own cells, notebook untouched |
| `model_study.py` | Stage 02 library: the team's models through the protocol, zero-RV policy, nested feature selection, selection rule |
| `run_study.py` | Stage 02 runs (policy probe, model grid, quote comparison); one CSV per task in `data/processed/stage02/` |
| `report_study.py` | Stage 02 tables, figures and frozen files, from those CSVs |
| `final_run.py` | Runs the frozen configurations once on the final period (`--dry-fold` tests the path on a development fold) |
| `tracks.py`, `run_tracks.py`, `report_tracks.py` | Stage 04: HAR-RV, ensemble, significance tests, SHAP; one task per horizon x fold in `data/processed/stage04/`, then tables and figures in `reports/04-*` |
| `loao.py`, `run_loao.py`, `report_loao.py` | Stage 03: leave-one-asset-out, one task per horizon x fold in `data/processed/stage03/`, then `reports/03-*` |
| `extra_tracks.py`, `run_extra.py`, `report_extra.py` | Stage 05: matrix-factorization imputation and time-of-day adjustment, outputs in `data/processed/stage05/`, then `reports/05-*` |
| `label_coverage.py` | Stage 01: why sparse assets lose most strict labels (`reports/01-label-coverage.csv`) |
| `baseline_support.py` | Stage 06: the frozen model scored on rows where the baseline is observed (`reports/06-baseline-support.csv`) |
| `reconcile_rmse.py` | Stage 04: scores the same rows under the models owner's and our epsilon and zero-RV rules (why 0.59 against 0.485 at H = 5) |
| `frozen/h{5,15,30}.json` | The frozen configuration per horizon |

Other places: `CLAUDE.md` (rules and workflow), `tests/test_validation_protocol.py`,
`tests/test_protocol_module.py` and `tests/test_claude_hooks.py`, `.claude/hooks/` and
`.claude/skills/stage-review/`. The assignment `intraday_project.pdf` sits at the repository root
but is kept out of Git (my `.git/info/exclude`); the docs cite it by name.

## Environment (Python 3.10 or later)

```bash
mamba create -y -p ./.venv -c conda-forge python=3.12 numpy pandas pyarrow scipy scikit-learn \
  xgboost matplotlib seaborn pyyaml pytest ruff exchange-calendars
```

Built this way in about 30 seconds (conda-forge ships the OpenMP runtime XGBoost needs). With pip:
`python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt ruff pytest`, and on a Mac
`brew install libomp` first. `./.venv` is ignored by Git. Versions used for the recorded results:
Python 3.12.16, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, xgboost 3.4.2, ruff 0.17.6,
pytest 9.2.0.

## Commands, from the repository root

```bash
bash scripts/check.sh                       # lint + all tests (25 to 90 s, no data)
.venv/bin/python -m intraday_vol.data.build_preprocessing  # regenerate the build (14 s), needs data/raw
.venv/bin/python -m intraday_vol.validation.verify      # protocol on the build, writes reports/01-*.csv
```

## Reproducing the numbers

Everything below runs from the repository root with `.venv/bin/python`. Each command is committed;
the logged time is on the machine of `EXPERIMENTS.md` (Apple silicon). Intermediate outputs go to
`data/processed/` (ignored by Git); the tables the reports quote are committed in `reports/`.
The cheap rows regenerate their tables byte for byte; the expensive ones are listed so a reader
can choose.

| Numbers | Command | Time | Check against |
|---|---|---:|---|
| Tests and lint | `bash scripts/check.sh` | 25 to 90 s | "check passed" |
| Build | `src/intraday_vol/data/build_preprocessing.py` | 14 s | 873,210 scheduled and 800,586 trade minutes |
| Folds, gap, audit | `src/intraday_vol/validation/verify.py` | 3 s | `reports/01-protocol-*.csv` (X-018) |
| Label coverage | `src/intraday_vol/studies/label_coverage.py` | seconds | `reports/01-label-coverage.csv` (X-019) |
| Frozen path on fold 4 (also checks that the rebuild has the frozen content) | `src/intraday_vol/validation/final.py --dry-fold fold_4` | 4 min | RMSE 0.5146 / 0.2812 / 0.2386 (X-045) |
| Model grid, tables, frozen files | `run_study.py prepare policy grid quotes`, then `report_study.py select` | 40 min | `reports/02-*` (X-028 to X-031) |
| Leave-one-asset-out | `run_loao.py prepare`, `run_loao.py run`, `report_loao.py` | 2 h | `reports/03-*` (X-034 to X-036) |
| HAR, ensemble, tests, SHAP | `run_tracks.py har_table`, `run_tracks.py run`, `report_tracks.py` | 12 min | `reports/04-*` (X-040 to X-044) |
| RMSE reconciliation | `reconcile_rmse.py` | 25 min | `reports/04-reconcile.csv` (X-039) |
| Baseline fall-back share, R² on observed rows | `baseline_support.py` (after `run_tracks.py run`) | 5 s | `reports/06-baseline-support.csv` (X-058) |
| Imputation, time of day | `run_extra.py anatomy recon fills`, `run_extra.py run mf mf_wide tod`, `report_extra.py` | 20 min | `reports/05-*` (X-048 to X-051) |

The task scripts skip a task whose output exists, so a stopped run resumes. The fitted values of
a re-run can differ in the last digits across library versions (versions at the top of this file).

## Using the frozen configurations

`frozen/h5.json`, `h15.json`, `h30.json` hold the chosen configuration per horizon (XGBoost,
pooled, all features at H = 5; the mean of the pooled ridge and the pooled XGBoost at H = 15 and 30).
They fix the procedure and the settings; the parameters are re-tuned inside the training part.
Do not edit them. `frozen/BUILD_CONTENT.json` records the content of the build they were chosen on
(a rebuild gets a new random id; the run accepts any build with that content). `frozen/COMMIT` names
the commit whose code runs them, and
`frozen/HOW_TO_RUN_FINAL.md` gives the single final run. Whoever reports final numbers
reads `results/final/metrics.csv` and states that the run used the frozen files unchanged.

## Guard hooks (optional, personal)

`.claude/hooks/` holds two Claude Code hooks: no writes under `data/raw`, no July or final-test
run. They are not wired in any committed settings. To use them, copy
`.claude/hooks/settings.local.example.json` to `.claude/settings.local.json` and keep that file out
of Git (for example with a line in `.git/info/exclude`). To run July on purpose, start Claude Code
with `ALLOW_FINAL_TEST=1`.

The hooks run with `python3` from the PATH, which must exist: a missing interpreter returns exit
code 127, which Claude Code does not treat as a block. They are guards against accidents, not a
sandbox (see the limits in `reports/00-setup.md`, section 4).
