# Intraday volatility forecasting

IEOR 4525 team project: forecast the log realized volatility of the next 5, 15 and 30 minutes for
17 stocks from one-minute trade, bid and ask records (`intraday_project.pdf`, the assignment, kept out of the repository). January to June 2021
is development (four expanding-window folds); July is the final test, run once.

**Start with [`docs/REPORT.md`](docs/REPORT.md)**: one section per part of the assignment, with who
wrote it, the results, the decisions and the limits. The notebooks in `notebooks/` display the
saved results of each part.

## Layout

| Path | Content | PDF section |
|---|---|---|
| `src/intraday_vol/data/` | parsing, minute bars, labels, the build | §2–3 |
| `src/intraday_vol/features/` | predictors and feature selection | §4 |
| `src/intraday_vol/models/` | ridge, lasso, XGBoost, training strategies, model study | §5 |
| `src/intraday_vol/validation/` | folds, purge, leave-one-asset-out, the locked final run | §6 |
| `src/intraday_vol/evaluation/` | metrics, significance tests, classification, breakdowns by asset, time of day and regime | §7 |
| `src/intraday_vol/extras/` | HAR-RV, ensemble, SHAP, imputation, time of day | beyond the PDF |
| `configs/` | settings, selected features, `frozen/`: the chosen model per horizon | |
| `results/<stage>/` | tables and figures written by the code, one folder per part (`features/legacy_calendar_month/`: the first selection run, kept for comparison) | |
| `data/processed/` | ignored; intermediate files: `builds/`, and `stage02` to `stage05` for the model grid, leave-one-asset-out, extra studies and imputation | |
| `notebooks/` | `1_data` `2_features` `3_models` `4_validation` `5_evaluation` `6_extras`: they display the saved results | |
| `tests/`, `tools/` | tests; comparison with the reference numbers, authorship table | |
| `data/raw/` | the course CSV files (never edited; the repository is private); builds go to the ignored `data/processed/` | |

## Setup and checks

Python 3.10 or later (`PYTHON` names the interpreter, `python3` by default).

```bash
make setup PYTHON=python3.12   # .venv with the package and its tools
source .venv/bin/activate
make check                     # lint and all tests, no data needed (20 s)
```

## Reproduce

Run from the repository root with the environment active; each step writes into `results/`
(intermediate files go to the ignored `data/processed/`). A step whose output exists is skipped, so a
stopped run resumes. About 4 hours in all on 10 cores.

```bash
python -m intraday_vol.data.build                      # 13 s    §2-3 minute bars and labels
python -m intraday_vol.validation.verify               # 3 s     §6 folds, gap, audit
python -m intraday_vol.validation.label_coverage       # 5 s     §3 labels per asset

python -m intraday_vol.features.run_selection          # 45 min  §4 windows and selection
python -m intraday_vol.features.report

python -m intraday_vol.models.run_study prepare        # 40 min  §5 model grid
python -m intraday_vol.models.run_study policy
python -m intraday_vol.models.report_study policy      # zero-volatility rows and epsilon
python -m intraday_vol.models.run_study grid
python -m intraday_vol.models.report_study select      # ranking and configs/frozen/ (a choice replaced later by the ensemble is kept)
python -m intraday_vol.models.run_study quotes
python -m intraday_vol.models.report_study tables      # results/models/table-h*.md and figures
python -m intraday_vol.models.report_study inflation
python -m intraday_vol.models.report_study quotes

python -m intraday_vol.validation.run_loao prepare     # 2 h     §6 leave-one-asset-out
python -m intraday_vol.validation.run_loao run
python -m intraday_vol.validation.run_loao run --model ridge
python -m intraday_vol.validation.report_loao --model xgboost
python -m intraday_vol.validation.report_loao --model ridge

python -m intraday_vol.extras.run_tracks har_table     # 12 min  HAR, ensemble, SHAP
python -m intraday_vol.extras.run_tracks run
python -m intraday_vol.extras.report_tracks            # add --freeze to rewrite the ensemble choice in configs/frozen/
python -m intraday_vol.extras.baseline_support
python -m intraday_vol.extras.run_imputation_tod anatomy   # 20 min  imputation, time of day
python -m intraday_vol.extras.run_imputation_tod recon
python -m intraday_vol.extras.run_imputation_tod fills
python -m intraday_vol.extras.run_imputation_tod run mf mf_wide tod
python -m intraday_vol.extras.report_imputation_tod

python -m intraday_vol.evaluation.run_standin          # 10 s    §7 stand-in forecasts (baseline, HAR-RV)
python -m intraday_vol.evaluation.report standin
python -m intraday_vol.evaluation.check_development    # forecasts of the extra studies equal results/models/fold-metrics.csv
python -m intraday_vol.evaluation.run_classifiers      # classifiers of the high-volatility label
python -m intraday_vol.evaluation.report development   # 40 s    results/evaluation/development/

make compare        # after the steps above: 53 tables equal the reference (1 min); see below
make compare-full   # plus the frozen path on development fold 4 (5 min)
```

After these steps `git status` shows no change under `results/evaluation/standin` and
`results/evaluation/development`.

The final period was run once, by the evaluation owner, from the frozen commit `34333e8`;
`results/final/LOCK.json` records it and `validation/final.py` refuses a second run and a changed
`configs/modeling.yaml` or build. The run itself was made with the code of the branch `validation`;
its port `validation/final.py` has not been run on July. Its tables are in
`results/evaluation/final/`; they are not regenerated here, as the final forecasts are outside Git.

`make compare` checks the numbers against the tag `submission-base` (the validation branch as
handed over, commit 77f945f; `git fetch --tags` in a clone made without tags). The paths in
`tools/reference.json` that begin `validation_part/` are those of that branch.

The numbers were produced with Python 3.12, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1, xgboost
3.4.2 and scipy 1.18.1; other versions may differ in the last digits.

[`docs/PROVENANCE.md`](docs/PROVENANCE.md) lists who wrote each file (generated by `make provenance`);
[`docs/DECISIONS.md`](docs/DECISIONS.md) is the decision log, with the reason of every choice.
