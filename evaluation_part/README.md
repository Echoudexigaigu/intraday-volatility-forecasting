# evaluation_part: the evaluation work of this project

My part of the team project is evaluation (`intraday_project.pdf` section 7). Everything of mine
is in this folder and in `tests/test_evaluation_part.py`. No classmate's file is edited; folds,
purge, scored rows, baseline, HAR-RV and the paired tests are imported from `validation_part/`
and `src/`.

**Status (2026-12-09, after the final run).** Complete. The team's models are scored on the
development folds (`reports/stage04/`, forecasts regenerated here and matching the validation
owner's committed RMSE, `check_stage04.py`), the dedicated classifiers are in the same tables,
and **the single July run has been made** from the frozen commit (`results/final/`, lock
written; `reports/final/`). Results and their reading: `REPORT_SECTION.md`, sections 5 and 6.
The July run must not be repeated.

## What is here

| File | What it is |
|---|---|
| `metrics.py` | The measures of section 7 as pure functions: MAE, RMSE, R² against the baseline, QLIKE, rank correlation; PR-AUC, recall at a fixed alert rate, calibration |
| `regime.py` | A market-volatility regime known at the forecast origin (answers proposal E1) |
| `data.py` | Scored rows per fold from the validation protocol, forecast sources, labels and thresholds; the July loader, which refuses before the final run |
| `evaluate.py` | Tables: overall, by asset, half-hour and regime, with day-block intervals and paired tests; classification with probabilities (answers proposal E2) |
| `figures.py` | Five figures per source |
| `run_light.py` | Baseline and HAR-RV forecasts on the four folds, 15 seconds, no predictor table |
| `run_classifiers.py` | Logistic and XGBoost classifiers of the top-decile label, development folds (heavy) |
| `report.py` | Writes every table and figure of one source to `reports/<source>/` |
| `REPORT_SECTION.md` | The evaluation section for the team report: definitions, development results, July results |
| `reports/light/` | Tables and figures of the stand-in run (baseline and HAR-RV, development) |
| `reports/stage04/` | Tables and figures of the team's models on the development folds, with the dedicated classifiers |
| `reports/final/` | Tables and figures of the single July run |
| `check_stage04.py` | Compares regenerated development forecasts with the validation owner's committed RMSE |

## Commands, from the repository root

Environment and build as in `validation_part/README.md`.

```bash
.venv/bin/python -m pytest -q tests/test_evaluation_part.py    # 23 tests, 3 s, no data
.venv/bin/python evaluation_part/run_light.py                  # 15 s
.venv/bin/python evaluation_part/report.py light               # 30 s: reports/light/
```

The three heavy steps, in order:

```bash
# 1. the team's models on the development folds (12 minutes on the validation owner's machine)
.venv/bin/python validation_part/run_tracks.py har_table
.venv/bin/python validation_part/run_tracks.py run
.venv/bin/python evaluation_part/report.py stage04             # reports/stage04/

# 2. the dedicated classifiers (24 fits), then the same report again picks them up
.venv/bin/python evaluation_part/run_classifiers.py
.venv/bin/python evaluation_part/report.py stage04

# 3. July, once, exactly as validation_part/frozen/HOW_TO_RUN_FINAL.md says, then its tables
.venv/bin/python validation_part/final_run.py --final-test
.venv/bin/python evaluation_part/report.py final               # reports/final/
```

Step 1 can be skipped if the validation owner sends his twelve
`data/processed/stage04/pred_h*_fold_*.parquet` files: `report.py stage04` checks that they
cover exactly the protocol's scored rows and refuses otherwise.

## Choices, and why

- **One scale.** Scores use the frozen files' convention: y = log(RV + 1e-6), zero-RV rows
  dropped from training and kept in scoring (D-017).
- **Check of the support.** `run_light.py` reproduces the validation part's baseline and HAR
  numbers to four decimals (mean fold RMSE 0.6561 / 0.3750 / 0.3394 and 0.540 / 0.340 / 0.294),
  so my scored rows are his.
- **Breakdowns pool the folds.** By asset, half-hour and regime the four scored months are put
  together (every row is out of sample); the headline table also gives the mean over folds.
- **Intervals resample days.** Windows of one day overlap, so a row is not an independent
  observation; R² intervals and tests work on trading days (the validation part's functions).
- **Rank correlation inside assets.** Pooled over assets it is 0.73 to 0.86 for HAR-RV, inside
  an asset 0.55 to 0.69: the difference is knowing which asset is the volatile one.
- **R² also on observed baseline rows.** The baseline has no value for 5, 9, 14 % of rows and
  falls back to a training mean, which flatters any model (the validation part's X-058).
- **Regime.** Built from the last 30 minutes of all 17 assets, standardised per asset and
  half-hour; see `regime.py`. Two sets of cut points are reported: equal groups in the scored
  period, and the training terciles (which most later minutes fall below: 2021 calmed down).
- **Classification.** Label: RV above the asset's 90th training percentile. A forecast becomes a
  score by its distance to that threshold; alerts are the 10 % highest scores of each period;
  a probability comes from a one-variable logistic map fitted on earlier out-of-sample rows
  only. July is scored with what was frozen; the dedicated classifiers stay on development.

## For classmates

- E1 and E2 of `validation_part/PROPOSALS.md` are answered here, without touching
  `scripts/run_regression.py` or `src/extra_experiments.py`.
- Suggested, not done (not my files): add `evaluation_part/*.py` and
  `tests/test_evaluation_part.py` to the `LINTED` list of `validation_part/check.sh`; they pass
  `ruff check --config validation_part/ruff.toml` today.
