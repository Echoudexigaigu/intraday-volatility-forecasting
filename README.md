# Intraday volatility forecasting

IEOR 4525 team project. Forecast the log realized volatility of the next 5, 15 and 30 minutes for 17
stocks from one-minute trade, bid and ask records (`intraday_project.pdf`, the assignment). January to
June 2021 is the development period (four expanding-window folds, March to June); July is the final
test, run once. On July the chosen models remove 45 %, 51 % and 57 % of the squared error of the
historical-volatility baseline (RMSE 0.511 / 0.269 / 0.223 against 0.690 / 0.385 / 0.341).

## Where to start

1. **[`docs/REPORT.md`](docs/REPORT.md)**: the report. The table at the top gives the answer; then one
   section per part of the assignment (data, features, models, validation, evaluation, extra studies)
   with what was done, the results, the decisions and the limits; the last section maps every
   assignment item to where it is done.
2. **[`docs/EVALUATION.md`](docs/EVALUATION.md)**: the evaluation measures, the development results and
   the July test in detail, with figures.
3. **`notebooks/`**: `1_data` to `6_extras` display the saved tables and figures of each part. They
   need no data and run in seconds.
4. **`results/`**: the tables and figures behind every number, one folder per part.
   [`docs/DECISIONS.md`](docs/DECISIONS.md) explains the identifiers `D-016`, ... cited in the code.

## Check the code

Python 3.10 or later.

```bash
make setup PYTHON=python3.12   # creates .venv with the package and its tools
source .venv/bin/activate
make check                     # lint and all tests, no data needed (about 1 minute)
```

## Reproduce the results

Run from the repository root with the environment active. Each step writes into `results/`
(intermediate files go to the ignored `data/processed/`); a step whose output exists is skipped, so a
stopped run resumes. About 4 hours in all on 10 cores. `git status` should then show no change in
`results/`.

```bash
# §2-3 data
python -m intraday_vol.data.build                      # 13 s     minute bars and labels
python -m intraday_vol.validation.verify               # 3 s      folds, gap, audit
python -m intraday_vol.validation.label_coverage       # 5 s     labels per asset

# §4 features
python -m intraday_vol.features.run_selection          # 45 min   windows and selection
python -m intraday_vol.features.report

# §5 models
python -m intraday_vol.models.run_study prepare        # 40 min   model grid
python -m intraday_vol.models.run_study policy
python -m intraday_vol.models.report_study policy      #          zero-volatility rows and epsilon
python -m intraday_vol.models.run_study grid
python -m intraday_vol.models.report_study select      #          ranking and configs/frozen/
python -m intraday_vol.models.run_study quotes
python -m intraday_vol.models.report_study tables
python -m intraday_vol.models.report_study inflation
python -m intraday_vol.models.report_study quotes

# §6 leave-one-asset-out
python -m intraday_vol.validation.run_loao prepare     # 2 h
python -m intraday_vol.validation.run_loao run
python -m intraday_vol.validation.run_loao run --model ridge
python -m intraday_vol.validation.report_loao --model xgboost
python -m intraday_vol.validation.report_loao --model ridge

# extra studies: HAR-RV, ensemble, SHAP, imputation, time of day
python -m intraday_vol.extras.run_tracks har_table     # 12 min
python -m intraday_vol.extras.run_tracks run
python -m intraday_vol.extras.report_tracks
python -m intraday_vol.extras.baseline_support
python -m intraday_vol.extras.run_imputation_tod anatomy   # 20 min
python -m intraday_vol.extras.run_imputation_tod recon
python -m intraday_vol.extras.run_imputation_tod fills
python -m intraday_vol.extras.run_imputation_tod run mf mf_wide tod
python -m intraday_vol.extras.report_imputation_tod

# §7 evaluation, development folds
python -m intraday_vol.evaluation.run_light            # 25 s    baseline and HAR-RV forecasts
python -m intraday_vol.evaluation.check_stage04        #         forecasts equal results/models/fold-metrics.csv
python -m intraday_vol.evaluation.run_classifiers      # 3 min   classifiers of the high-volatility label
python -m intraday_vol.evaluation.report stage04       # 1 min   results/evaluation/stage04/
python -m intraday_vol.evaluation.report light         # 1 min   results/evaluation/light/
```

**The final period** was run once, from the frozen models in `configs/frozen/`. `results/final/LOCK.json`
records the run and `validation/final.py` refuses a second one, a changed `configs/modeling.yaml` and a
changed build. The July tables in `results/evaluation/final/` and `results/final/` are its committed
outputs; the row-level July forecasts are not in the repository, so they cannot be regenerated here.

The numbers were produced with Python 3.12, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1, xgboost
3.4.2 and scipy 1.18.1; other versions may differ in the last digits.

## Layout

| Path | Content | Assignment |
|---|---|---|
| `src/intraday_vol/data/` | parsing, minute bars, labels, the build | §2–3 |
| `src/intraday_vol/features/` | predictors and feature selection | §4 |
| `src/intraday_vol/models/` | ridge, lasso, XGBoost, training strategies, model study | §5 |
| `src/intraday_vol/validation/` | folds, purge, leave-one-asset-out, the locked final run | §6 |
| `src/intraday_vol/evaluation/` | measures, significance tests, classification, breakdowns by asset, time of day and regime | §7 |
| `src/intraday_vol/extras/` | HAR-RV, ensemble, SHAP, imputation, time of day | beyond the PDF |
| `configs/` | settings, selected features, `frozen/`: the chosen model per horizon | |
| `results/` | tables and figures written by the code, one folder per part (`evaluation/{light,stage04,final}`: baseline and HAR-RV, the team's models on the development folds, July) | |
| `notebooks/` | viewers of the saved results | |
| `tests/` | unit and integration tests | |
| `data/raw/` | the course CSV files, never edited (private repository); builds go to the ignored `data/processed/` | |
