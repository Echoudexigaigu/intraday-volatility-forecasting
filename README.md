# Intraday Volatility Forecasting

IEOR 4500 course project: forecasting short-horizon intraday volatility from one-minute trade, bid and ask activity for 17 assets.

## Objectives
- Predict log future realized volatility for 5, 15 and 30 minute horizons.
- Compare historical-volatility persistence, Ridge, Lasso and XGBoost.
- Compare per-asset, pooled and pooled-with-asset-ID training strategies.
- Assess the incremental value of trade, quote, calendar and cross-asset predictors.
- Evaluate high-volatility classification and leave-one-asset-out generalization.

## Setup (local or GCP Compute Engine)
From the repository root, with Python 3.10+:
```bash
bash scripts/setup_env.sh
source .venv/bin/activate
```

## Data
Place the 17 original CSV files (or the source ZIP) under `data/raw/` if course data-sharing permissions permit. Do not redistribute restricted datasets. Raw files may be kept locally instead.
Trade, bid and ask blocks must be parsed independently and aligned by asset and timestamp, never by CSV row.
Generated Parquet files belong in `data/processed/` and `data/features/`; they are excluded from Git. GCS is optional for persistent copies.

## Experiment design
- Regular trading hours: America/New_York, 09:30–16:00; confirm timestamp/bar conventions and actual session dates before processing.
- Construct features using information available at the prediction timestamp. Exclude forward windows spanning session boundaries or missing minutes.
- Use expanding-window validation, a purge gap of at least the forecast horizon, and a final chronological holdout.
- Fit scaling, asset/time-of-day normalization, feature selection, high-volatility thresholds and hyperparameters on training data only.
- Report MAE, log-RV RMSE, out-of-sample R² vs persistence, QLIKE (on a consistent variance scale), and rank correlation; classification: PR-AUC, recall and calibration.

## Structure
- `configs/`: experiment configuration.
- `src/`: data parsing, features, targets, models, validation and evaluation.
- `scripts/`: environment setup and future CLI entry points.
- `notebooks/`: exploration, experiment orchestration and reporting.
- `tests/`: alignment, leakage and metric checks.
- `results/`: compact tables and plots; large models and predictions stay outside Git.
- `report/`: report source.

## Status
Scaffold only. CSV layout, timestamp convention, actual dates and model implementation are pending data inspection. No experiments have been run.
