# Intraday volatility forecasting: report

Forecast the log realized volatility of the next 5, 15 and 30 minutes (H) for 17 stocks from
one-minute trade, bid and ask records, January to July 2021 (`intraday_project.pdf`). January to
June is the development period (four expanding-window folds, March to June); July is the final test,
run once. Each section below follows the assignment (§2 to §7), says who wrote it, and gives the
numbers, the decisions and the limits.

**Headline (development folds, RMSE on log RV, lower is better).** The chosen models score
0.485 / 0.268 / 0.227 at H = 5 / 15 / 30 against 0.656 / 0.375 / 0.339 for the historical-volatility
baseline: 45 %, 49 % and 55 % of the baseline's squared error removed, and better than the baseline
in all four folds. Where the baseline has a forecast the gain is 0.45 / 0.38 / 0.39 (§5). Fold-to-fold standard deviations are in `results/models/table-h*.md` (the ensemble's fold values are in `results/extras/tracks-table-h*.md`); four overlapping
folds do not support a confidence interval, so none is claimed. On the final period (July 2021, one run)
the chosen models score 0.511 / 0.269 / 0.223 against 0.690 / 0.385 / 0.341 (§7).

| Part (PDF section) | Who | Code |
|---|---|---|
| Data and labels (§2, §3) | Faru | `src/intraday_vol/data/` |
| Features and selection (§4) | Can | `src/intraday_vol/features/` |
| Models (§5) | Haoxuan | `src/intraday_vol/models/` (training code), `evaluation/metrics.py`, `significance.py` (metrics, significance tests) |
| Model comparison, validation protocol, leave-one-asset-out (§5 to §6), extra studies, restructuring | Malo | `validation/`, `models/study.py`, `extras/`, `tools/` |
| Evaluation (§7): the final run, classification, breakdowns | Willard | `evaluation/` (measures, regime, classification, tables), `results/evaluation/`, `results/final/` |

`docs/PROVENANCE.md` gives the share of lines per author for every source file. The features
owner's commits are recorded in git as `Claude` (`noreply@anthropic.com`); the table credits them to Can. Decision identifiers
(`D-016`, ...) in the code refer to the decision log `docs/DECISIONS.md`.

---

## §2–3 Data and labels

**Goal.** One table per asset with a row for every regular-session minute, and the future realized
volatility of each minute as the target.

**What was done.** Each CSV holds three blocks (trades, bids, asks). They are parsed separately,
timestamps read as the start of the minute in New York time, aligned on a 09:30 to 16:00 grid, and
the target `y = log(RV + ε)` is built with RV the square root of the sum of the next H squared
one-minute returns.

**Results.** January to June: 746,460 scheduled minutes, 685,960 with a trade. Valid strict labels:
610,792, 559,736 and 512,544 at H = 5, 15, 30 (`results/data/label-coverage.csv`; the build also
holds July, which no result reads). BA, GS and UAL have no record on 3 and 4 June.

**Decisions and why.** A *strict* label needs a trade at the origin and at every minute of its
window (the assignment's definition); a carry-forward label is kept as a sensitivity check. A
missing trade bar means no trade, not a missing price. Quotes are carried for at most 3 minutes.
Invalid values are counted, never silently dropped.

**Limits.** Thin assets lose most strict labels: at H = 30, TGP keeps 7 and USX 390 labels out of
about 41,000 and 48,000 minutes (§6, label coverage).

**Code and authors.** `data/` (Faru; the build was moved out of a notebook into `data/build.py` by
Malo). `python -m intraday_vol.data.build`, 13 s. Tests: `tests/test_preprocessing_edges.py`.

---

## §4 Features and selection

**Goal.** Predictors known at the forecast origin, and a short list of the ones that matter.

**What was done.** 136 predictors in five groups: price and volatility (29), trading activity (34),
quotes and liquidity (46), calendar (19), cross-asset (8), over rolling windows of 5 to 240 minutes.
Selection runs inside each fold with forward stepwise, lasso, elastic net, ridge and random forest;
a feature is kept if the lasso keeps it in 3 of 4 folds (the random forest keeps the features that cover 95 % of its importance).

**Results.** Longer windows help (mean RMSE 0.321 with windows up to 30 minutes, 0.315 up to 240).
Every method removes 38 to 48 % of the baseline's squared error and selection costs nothing: the
lasso keeps a third of the features at the error of ridge on all 136. Recent volatility (`rv_30`)
dominates; quote variables are kept at every horizon. The lists (`configs/selected_features.yaml`)
hold 36 / 37 / 35 features (linear) and 43 / 28 / 27 (forest).

**Decisions and why.** Windows up to 240 minutes (better in 23 of 24 comparisons). Penalties by the
one-standard-error rule on daily errors, because neighbouring minutes overlap.
One inner split everywhere: the last 20 % of the training days. Zero-volatility rows are
left out of selection (their target would sit ten units below the rest).

**Limits.** Selection is pooled. The lists saw all four folds, so development scores with them are
slightly optimistic (§5 measures it: at most about 0.5 %).

**Code and authors.** `features/` (Can). `python -m intraday_vol.features.run_selection` (45
minutes), then `python -m intraday_vol.features.report`.

---

## §5 Models

**Goal.** Compare the baseline, ridge, lasso and XGBoost, three training strategies (one model per
asset, pooled, pooled with an asset identifier) and two feature modes (all features, or selected
inside the training fold), then choose one model per horizon.

**What was done.** Haoxuan wrote the models. Malo ran his code through the §6 protocol on the four folds (18 candidates plus a HAR-RV benchmark
and a ridge and XGBoost ensemble), with every fitted step on the training rows only.

| Mean fold RMSE | H = 5 | H = 15 | H = 30 |
|---|---:|---:|---:|
| Historical volatility (baseline) | 0.656 | 0.375 | 0.339 |
| HAR-RV, pooled | 0.540 | 0.340 | 0.294 |
| XGBoost, one model per asset | 0.495 | 0.292 | 0.258 |
| Ridge, pooled | 0.491 | 0.275 | 0.235 |
| XGBoost, pooled, all features | **0.485** | 0.269 | 0.229 |
| Mean of ridge and XGBoost, pooled | 0.485 | **0.268** | **0.227** |

**Decisions and why.** Rule written before any result (D-016): the lowest mean RMSE among models
that beat the baseline in at least 3 folds; a tie within one standard error goes to the simpler
model. Chosen (`configs/frozen/`): XGBoost, pooled, all features at H = 5; the mean of pooled ridge
and XGBoost at H = 15 and 30. Zero-volatility rows are dropped from training and ε = 10⁻⁶ (`results/models/policy-choice.json`;
`configs/modeling.yaml` still reads 10⁻⁸ because the frozen files store its hash). Quotes
help slightly (removing them costs 0.0008 to 0.0028 RMSE).

**Limits.** Scores are minima over 20 candidates, a little optimistic. Choosing features on all four
folds instead of inside each fold changes the RMSE by −0.47 to +0.51 %, with mixed signs; the largest
(ridge, H = 30) favours the all-folds lists (`results/models/inflation-summary.csv`). The baseline has no forecast
on 5, 9 and 14 % of rows and uses the training mean, which flatters R² (0.49 and 0.55 become 0.38
and 0.39 where it is observed). At H = 5 the error depends on ε: 0.485 with 10⁻⁶ against 0.588
with 10⁻⁸, because 588 zero-volatility rows carry half the squared error.

**Code and authors.** `models/` (Haoxuan), `models/study.py` and its runners (Malo). Tables:
`results/models/`.

---

## §6 Validation

**Goal.** Scores that can be trusted: no information from the scored period reaches the model.

**What was done.** Expanding windows scored one month at a time (training January to February for
March, up to January to May for June), never shuffled. Targets of neighbouring minutes share H − 1
of their H returns, so a random split would be optimistic; it is not used (its optimism is not
measured).

**Results.** A training row is used only if its target window ends before the scored month starts
(`t + H < start`); the audit finds no violation at any horizon. Leave-one-asset-out (XGBoost, the frozen model at H = 5 and half of the ensemble at 15 and 30, fitted
on 16 assets, scored on the 17th) gives 0.493 / 0.283 / 0.245, between one model per asset
(0.495 / 0.292 / 0.258) and pooled with the asset seen (0.485 / 0.269 / 0.229); every asset beats
the baseline, and an unseen asset beats its own model for 12 of 17, 12 of 17 and 10 of 16 assets. The ridge variant is in `results/validation/loao-*-ridge.*`.

**Decisions and why.** Scaling, imputation, selection, tuning and early stopping use the training
rows of each fold only, with one inner split (the last 20 % of training days). Assets with few
strict labels are flagged (†), not removed.

**Limits.** Four folds. TGP and USX are scored on very few rows (1,003 and 3,267 at H = 5).

**Code and authors.** `validation/folds.py` (the whole protocol: Haoxuan's purged folds, Malo's
guard, audit and coverage rule), `validation/loao.py`, `validation/final.py` (the locked final run).
Tests: `tests/test_validation_protocol.py`, `test_protocol_module.py`.

---

## §7 Evaluation

**Goal.** Score the chosen models with the assignment's measures, first on the development folds and
then once on July 2021, with a high-volatility classification and breakdowns by asset, time of day
and market regime.

**What was done.** Willard's code scores every forecast on the rows the protocol scores, beside the
baseline (and HAR-RV on the development folds): MAE and RMSE of log RV, R² against the baseline, QLIKE (excess over a perfect
forecast), rank correlation inside each asset, and the classification of intervals above the asset's
90th training percentile (PR-AUC, recall among the 10 % of intervals with the highest forecast,
calibration; terms in Definitions). Intervals resample whole trading days and "better" is tested
with a Diebold–Mariano test on daily mean losses, Holm-adjusted. The regime is market volatility at
the forecast origin, in three equal groups (the first minutes of a session have no index and are
reported as unclassified; `*-regime-fixed.csv` cuts at the terciles of the training minutes instead,
where most later minutes fall in the low group, as the market calmed after February). Two classifiers fitted on the same 136 predictors
(logistic, XGBoost) are compared on the development folds. The frozen models were fitted on all rows
ending before July and run once (`results/final/LOCK.json`, frozen commit `34333e8`); Willard reports
that beforehand he rebuilt the predictors from data cut off at three dates and found all 136 identical
to the full-data values (the script is not in this repository).

**Results, regression (July 2021, 21 trading days; brackets: 95 % interval).**

| H | rows | RMSE baseline → chosen | MAE baseline → chosen | R² against the baseline | R², baseline observed | QLIKE excess baseline → chosen | rank correlation baseline → chosen |
|---:|---:|---|---|---|---:|---|---|
| 5 | 82,371 | 0.690 → 0.511 | 0.466 → 0.335 | 0.453 [0.432, 0.471] | 0.451 | 0.962 → 0.382 | 0.469 → 0.656 |
| 15 | 73,350 | 0.385 → 0.269 | 0.296 → 0.208 | 0.512 [0.492, 0.530] | 0.407 | 0.377 → 0.168 | 0.598 → 0.777 |
| 30 | 65,119 | 0.341 → 0.223 | 0.264 → 0.172 | 0.572 [0.543, 0.597] | 0.407 | 0.286 → 0.122 | 0.630 → 0.840 |

**Results, classification (mean of the four folds, and July).** Alerts are the 10 % of intervals
with the highest forecast; the chosen model's score is mapped to a probability by a one-variable
logistic fit on development forecasts.

| H | share of high intervals, dev → July | PR-AUC baseline → chosen, July | recall at 10 % alerts, dev → July | recall among the extreme 1 %, July | calibration error, July |
|---:|---|---|---|---:|---:|
| 5 | 7.0 % → 6.3 % | 0.319 → 0.546 | 0.681 → 0.687 | 0.926 | 0.004 |
| 15 | 6.6 % → 5.9 % | 0.274 → 0.614 | 0.744 → 0.778 | 0.869 | 0.003 |
| 30 | 6.5 % → 5.4 % | 0.198 → 0.615 | 0.737 → 0.810 | 0.717 | 0.005 |

**Reading.**
- The development results hold on unseen data (§5: RMSE 0.485 / 0.268 / 0.227). The Diebold–Mariano
  tests against the baseline give p < 0.001 after the Holm correction at every horizon.
- On July, R² is positive in every half-hour (0.30 to 0.81; largest in the first, 0.61 / 0.77 / 0.81, where
  the baseline has the least history), in calm, middle and turbulent markets (0.43 to 0.60) and for
  every asset with enough rows.
- A dedicated classifier does not beat the ranking by the regression forecast on the development
  folds (PR-AUC 0.507 / 0.572 / 0.561 against 0.526 / 0.594 / 0.590), so one model serves both tasks.
- The variance forecasts are too low on average (realized over forecast variance 1.35, 1.14, 1.07 on
  July): the exponential of a log forecast is a median, not a mean. This costs QLIKE and nothing else.
- The share of high intervals moves because the threshold comes from the training window: 16 to 18 %
  in March, 2 to 6 % afterwards; PR-AUC is read beside it, and recall at a fixed alert rate is the
  measure compared across periods.

**Decisions and why.** The regime uses prices up to the origin, never the outcome, which would
condition each score on the quantity forecast. The headline R² is shown beside the one where the
baseline is observed, as its fall-back flatters it (§5). July is scored with what was frozen; nothing
is chosen there.

**Limits.** The files of 11 of the 17 assets end before the end of July (AMZN, NET, TSLA and USX on
13 July, NVDA on 15, BA, GS, NIO, UAL and ZNGA on 23, NKE on 26), so the pooled July scores weight
the complete assets more; `results/evaluation/final/regression-by-asset.csv` is the guard. TGP and
USX have few rows (USX 494 at H = 5, 12 at H = 30, TGP none at H = 30): their cells are shown, not
interpreted. July compares only the chosen model with the baseline; HAR-RV, ridge and XGBoost were
not scored on it. One month, one run.

**Provenance of the final run.** `LOCK.json` holds the commit and the user only. The final forecasts and
`results/final/metrics.csv` come from the branch `validation` at commit `34333e8`
(`validation_part/final_run.py`, of which `validation/final.py` is the port; the port has not been
run on July). The other tables of `results/evaluation/final/` were written from those forecasts by
Willard's evaluation code of his branch `eval/01-evaluation` (code commit `735e4a5`, results commit
`9d8458f`), of which `evaluation/` is the port. The frozen files of that commit and `configs/frozen/`
are byte-identical (SHA-256 begins 5e4098a3 for `h5.json`, d9fbf02c for `h15.json`, 9f11b972 for
`h30.json`). The final tables are Willard's committed outputs and are not regenerated here:
`evaluation.report final` needs the final forecasts (`results/final/predictions_h*.parquet`, ignored
by Git, kept by him), and a second run is refused.

**Code and authors.** `evaluation/` (Willard; `metrics.py` and `significance.py` are Haoxuan's);
tables and figures in `results/evaluation/{standin,development,final}/`; viewer
`notebooks/5_evaluation.ipynb`; tests `tests/test_evaluation.py`.

---

## Extra studies

**Goal.** Checks around the chosen models, all on the development folds; none changes them.

**What was done and results.** (1) HAR-RV benchmark: 0.540 / 0.340 / 0.294, beaten by XGBoost
(relative MSE −19 %, −37 %, −39 %, Holm p < 0.001); a variant on the team's own `rv_k` windows
(sensitivity row of `results/extras/tracks-table-h*.md`) scores 0.294 at H = 15, so it is no longer a simple benchmark. (2) Ensemble of ridge and XGBoost: better than
XGBoost by 0.9 % of MSE at H = 15 and 1.6 % at H = 30 (borderline at H = 15: better in 2 of 4
folds). (3) SHAP: trade features carry 72 / 70 / 68 % of the importance, quotes 15 / 17 / 18 %; no
volume × spread interaction. (4) Cross-asset imputation (Haoxuan's `CrossAssetMF`): almost nothing
to fill (99.7 % of missing cells are the first minute), differences within retraining noise.
(5) Time-of-day adjustment: worse by 0.4 to 1.0 % of RMSE.

**Decisions and why.** Each study was specified before its result and enters the choice only through
the rule of §5; only the ensemble did, so the frozen files at H = 15 and 30 were rewritten.

**Limits.** SHAP describes the model, not causes. Random hiding flatters the imputation test.

**Code and authors.** `extras/` (Malo; `extras/extra_experiments.py` is Haoxuan's). Tables:
`results/extras/`.

---

## Definitions

The assignment asks for these terms to be explained. Notation: `RV` is the realized volatility of the
next H minutes, `ŷ` the forecast of `y = log(RV + ε)`.

| Term | Meaning | Used in |
|---|---|---|
| Realized volatility | Square root of the sum of the squared one-minute log returns over a window | §2–3, §4 (`rv_k`: the past k minutes), the baseline |
| Rolling high–low range | The log of `log(highest high / lowest low)` over the last k minutes, plus a small floor | §4 (`hl_range_k`) |
| Pooled model | One model fitted on the rows of all assets together | §5 |
| Pooled with asset identifiers | The pooled model plus one indicator per asset and features standardized asset by asset on the training rows | §5 |
| QLIKE | Loss for variance forecasts, `log σ̂² + σ²/σ̂²` (lower is better); it punishes under-prediction of variance more than over-prediction. §5 tables give it raw, §7 tables its excess over a perfect forecast (0 is perfect) | §5, §7 |
| Rank correlation | Spearman correlation between forecast and realized volatility; insensitive to scale. §7 gives the mean of the correlations inside each asset; `results/final/metrics.csv` (raw output of the run) pools the assets | §5, §7 |
| PR-AUC | Area under the precision–recall curve of the high-volatility classifier; a forecast that knows nothing scores the share of positives | §7 |
| Recall at 10 % alerts | Share of the intervals above the asset's 90th training percentile that are among the 10 % of intervals with the highest forecast | §7 |
| Market regime | Market volatility at the forecast origin (the 17 assets' last 30 minutes, standardized by asset and half-hour), in three equal groups: calm, middle, turbulent | §7 |
| Calibration | Whether a stated probability of 0.3 is followed by a high-volatility interval 30 % of the time; summarised by the expected calibration error | §7 |
| Baseline R² | `1 − MSE(model) / MSE(baseline)`: the share of the baseline's squared error removed | §5 |
| Fall-back | The baseline's training mean, used where it has no forecast | §5 |
| Nested, consensus lists | Features chosen inside each training fold, against the lists chosen on all four folds (`configs/selected_features.yaml`) | §4, §5 |
| Policy | How zero-volatility rows and ε are treated in training (`results/models/policy-choice.json`) | §5 |
| Stage 02, 03, 04, 05 | In file names and tables: the model grid, leave-one-asset-out, the extra studies ("tracks" 1 to 4: HAR-RV, ensemble, SHAP, significance) and imputation with time of day | §5, §6, extras |
| D-016, D-025, … | Numbered entries of `docs/DECISIONS.md`, each with its reason and alternatives | all |
| Chosen, frozen | The model picked for each horizon before the final period; "frozen" in file names and tables (`configs/frozen/`) | §5, §7 |
| Final period, July | July 2021, scored once; "final test" is the same | §6, §7 |
| Stand-in | Baseline and HAR-RV forecasts that exercise every evaluation table in seconds, before the heavy forecasts exist (`results/evaluation/standin/`) | §7 |
| Trade and quote features (SHAP) | Predictors from the trade bars (price, volatility, activity) and from the quotes (quotes, liquidity) | extras |

---

## Requirement map

Every item of the assignment, where it is done and its status. *Done*: implemented, run on the
development folds and reported here. *Partial* and *Not done* say why. Final-period (July 2021) results come from the evaluation
owner's single run (§7).

| PDF | Item | Where | Status | Reason or next step |
|---|---|---|---|---|
| §1 | Central question | headline above; §5, §6, §7 | Done | Development folds, confirmed on July (§7); the July tables are committed outputs, not regenerable here |
| §2 | `y = log(RV + ε)`, H = 5, 15, 30 | `data/target.py`; §2–3 | Done | ε = 10⁻⁶ in the models, 10⁻⁸ in the label table; §5 shows the effect |
| §2 | Classification: top decile of the historical RV | `evaluation/`; §7 | Done | Label: above the asset's 90th training percentile; scored on the development folds and on July |
| §3 | Parse trade, bid, ask separately; common time zone; merge by asset and timestamp | `data/parse.py`, `data/clean.py` | Done | |
| §3 | Duplicates, missing minutes, bid not above ask | `data/build.py`; `results/data/` | Done | Crossed quotes are set to missing and flagged per bar (`crossed_quote`); the build asserts no duplicate rows; the counts are in the bar tables of `data/processed/`, not committed, and `notebooks/1_data.ipynb` shows examples |
| §3 | Features use information up to t only; targets crossing the close or a gap removed | `features/`, `data/target.py` | Done | Tested on synthetic data (`tests/test_features.py`: every input after a cutoff is changed and no earlier feature moves); Willard reports the same check on the real table before the final run, without a script in this repository |
| §4.1–4.4 | Price, activity, quote, calendar and cross-asset features | `features/` (136 predictors) | Done | |
| §4 | Experiment with the rolling-window size | `results/features/window_experiment.csv` | Done | 5 to 240 minutes; longest is best (§4) |
| §5 | Baseline, ridge, lasso, XGBoost | `models/` | Done | |
| §5 | Three pipelines: per asset, pooled, pooled with identifiers | `models/strategies.py`; `results/models/` | Done | |
| §5 | Hyperparameters chosen inside each training fold | `models/fit.py` | Done | |
| §6 | Expanding-window folds, gap of at least H, no random split | `validation/folds.py` | Done | |
| §6 | Selection, scaling, tuning on the training part only | `validation/folds.py`, `models/study.py` | Done | Nested selection compared with the consensus lists: −0.47 to +0.51 % of RMSE, mixed signs (§5) |
| §6 | July untouched until the end | `validation/final.py`, lock file | Done | Not read in the development work; one run by the evaluation owner, then locked |
| §6 | Leave-one-asset-out | `validation/loao.py`; `results/validation/` | Done | |
| §7 | MAE, RMSE of log RV, R² against the baseline, QLIKE, rank correlation | `results/evaluation/`, `results/models/table-h*.md` | Done | Development folds and July |
| §7 | Classification: PR-AUC, recall in the top decile, calibration | `results/evaluation/`; §7 | Done | Development folds and July; dedicated classifiers compared |
| §7 | Results by horizon | §7; `results/evaluation/` | Done | |
| §7 | Results by asset | `results/evaluation/*/regression-by-asset.csv` | Done | Chosen models, development and July; thin assets flagged, not interpreted |
| §7 | Results by time of day | `results/evaluation/*/regression-by-time-block.csv` | Done | Half-hour blocks |
| §7 | Results by market-volatility regime | `results/evaluation/*/regression-by-regime.csv` | Done | Regime known at the forecast origin; the first runner's split by the outcome is not used |
| §8 (1) | Boosted trees against baseline and linear models | §5, extra studies | Done | XGBoost: relative MSE −45 %, −49 %, −55 % against the baseline; −2.7 %, −4.5 %, −5.5 % against ridge |
| §8 (2) | Do quotes add value beyond trade data? | §5, extra studies | Done | Small gain: 0.0008 to 0.0028 RMSE, within about 1.4 standard errors of zero |
| §8 (3) | Pooled against independent models | §5, §6 | Done | Pooled 0.485 / 0.269 / 0.229 against per asset 0.495 / 0.292 / 0.258 |
| §8 (4) | Accuracy across assets, horizons, times of day | §5, §6, §7 | Done | The gain grows with the horizon, holds in every half-hour, and is unreliable for TGP and USX |

---

## Changes to the team's code

The classmates' branches are untouched. Steps C1 to C8 are the stages of the restructuring of this
branch (C5 and C8 import Willard's evaluation). Every edit made to their files:

| Step | File (new path) | Owner | Change | Why |
|---|---|---|---|---|
| C1 | all of `src/`, `scripts/`, notebooks | all | moved into the package `intraday_vol`; imports absolute; `sys.path` and `ROOT` lines removed; `ruff format`; `zip(..., strict=False)` written out | one installable package, one style; mechanical |
| C2 | `data/build.py` (from cells 1, 3, 5 of `notebooks/02_preprocessing.ipynb`) | Faru | the build code moved out of the notebook into a module, split into `daily_coverage`, `scoring_coverage`, `load_asset`, `label_sensitivity`, `build`; same logic and the same outputs | a build that can be run, imported and tested without a notebook |
| C2 | `notebooks/02_preprocessing.ipynb` | Faru | calls `build()` and displays the audit tables (cells 6 and 7 unchanged) | no second copy of the build code |
| C2 | `data/target.py` (was `features/targets.py`) | Can / Faru | moved next to the code that builds the bars | labels are part of the data stage (section 3) |
| C2 | `START_HERE.md` | Faru | run section rewritten for the package; stage table added; the rest unchanged | text merged into this report (§2–3, §4) |
| C2 | `data/build_preprocessing.py` | Malo | deleted: it only executed the notebook cells that `build.py` now contains | no longer needed |
| C3 | `validation/folds.py` (`inner_split`) | Haoxuan | one inner split: the last 20 % of the training trading days with a purge, as `models/fit.temporal_inner` already did; the calendar-month rule stays as `calendar_month_split` for the audit that compares the two | the selection code tuned on the last calendar month while the models tuned on the last 20 % of days (two rules for one protocol) |
| C3 | `models/fit.py` (`temporal_inner`) | Haoxuan | delegates to `inner_split`; same rows (the 53 reference tables are unchanged) | one implementation |
| C3 | `features/run_selection.py`, `features/selection.py` | Can | tunes with the unified split; loads the bars with a filter before the final period and uses the cached development table instead of building one from all bars | the final period is never read; one feature table for every study; the lists and tables are regenerated (`results/features/`, `configs/selected_features.yaml`), the originals kept under `legacy_calendar_month` |
| C3 | `features/build.py` | Can | gains `period_end`, `dev_bars`, `feature_cache`  | the helpers belong to the feature stage |
| C3 | `FEATURE_ENGINEERING.md` | Can | run section, validation design and inner split rewritten; results regenerated | text merged into this report (§2–3, §4) |
| C4 | `validation/folds.py` (was also `validation/protocol.py`) | Haoxuan, Malo | the whole of section 6 in one module: Haoxuan's purged folds and the inner split, Malo's development guard, coverage rule, audit and fingerprint | one place for the protocol |
| C4 | `models/run_regression.py` | Haoxuan | refused the final-period flag (the one locked entry point is `validation/final.py`) before its removal in C6 | the flag had no guard against a second run |
| C4 | `configs/experiment.yaml` | all | nine keys nothing reads removed (`purge_minutes`, `n_folds`, `strategy`, `leave_one_asset_out`, `high_volatility_quantile`, `frequency`, `device`, `models`, `output`) | a config that only holds live settings; `modeling.yaml` is unchanged, so the frozen files stay valid |
| C5 | `evaluation/` (`data`, `evaluate`, `measures`, `regime`, `figures`, `report`, `run_standin`, `run_classifiers`, `check_development`), `tests/test_evaluation.py` | Willard | from his branch `eval/01-evaluation`: package imports, `configs/frozen/` and `results/` paths, sources renamed `standin` and `development`; `metrics.py` renamed `measures.py` (Haoxuan's `evaluation/metrics.py` stays); `zip(..., strict=True)` | one package; the tables regenerate to his committed values (stand-in: identical files; development: same scored rows and RMSE, `check_development`) |
| C5 | `evaluation/breakdowns.py` | Haoxuan | removed | no run called it; `evaluation/evaluate.py` replaces it |
| C5 | `notebooks/09_final_evaluation.ipynb` | Haoxuan | removed; replaced by `notebooks/5_evaluation.ipynb` | broken imports; its run path is replaced by the locked `validation/final.py` |
| C6 | `results/regression/`, `results/logs/`, `results/figures/modeling/` | Haoxuan | removed (1 039 files, 12 MB) | outputs of the removed runner, on the old protocol and the old selected features; the validated tables are in `results/` |
| C6 | `notebooks/` | Haoxuan, Faru, Can | notebooks 02 and 04 to 08 replaced by `3_models`, `4_validation`, `6_extras` (result viewers); 01 and 03 renamed `1_data`, `2_features`, re-executed | notebooks 04 to 08 no longer matched the code and could not be rerun |
| C6 | `models/run_regression.py`, `notebook_tools.run_regression` | Haoxuan | removed; `load_panel` moved to `extras/extra_experiments.py` unchanged | the first runner is replaced by the validated grid (`models/run_study.py`); only `load_panel` was still used |
| C7 | `results/exploration/` (11 CSV of the first exploratory runs) | Haoxuan | removed | pilot tables on the old protocol, superseded by the validated tables in `results/models/`; the files stay in the `model-training` branch |
| C7 | `src/studies/` | Malo | split into `models/` (study, run, report), `validation/` (leave-one-asset-out, label coverage) and `extras/`; reports and frozen files moved to `results/<stage>/` and `configs/frozen/`, the `NN-` name prefixes dropped | one folder per stage of the assignment |
| C7 | `data/audit.py`, `MODELING.md`, `scripts/`, `requirements.txt`, `reference/`, `.claude/`, `CLAUDE.md`, `validation_part/` | all | removed from this branch (history kept on `validation` and the original branches); `scripts/check.sh` and the setup script became `make check` and `make setup`; the reference file is `tools/reference.json` | one README, one report, no process files |
| C8 | `results/evaluation/`, `results/final/` | Willard | his committed tables, figures, `LOCK.json` and `metrics.csv`, unchanged | the single final run was made by him from the frozen commit `34333e8`; the final forecasts are outside Git, so `report final` cannot be rerun |
| C8 | `docs/DECISIONS.md` | Malo | the decision log of the branch `validation` copied unchanged under a short header | the identifiers `D-016`, ... in the code and the reasons of the choices are then auditable from this repository |
| C8 | `features/selection.py` (`forward_path`) | Can | falls back to a minimum-norm least-squares solve when the solve reports a singular matrix; test added | found by the clean-clone run: the five day-of-week indicators sum to a constant, so the matrix is singular to machine precision once four have entered, and whether SciPy notices depends on rounding; where the solve succeeded nothing changes |
| C8 | `models/run_study.py` (`quotes`) | Haoxuan | the quote comparison uses the XGBoost member when the frozen configuration is the ensemble | found by the clean-clone run: the stage tried to tune an ensemble as one model and stopped; the committed table was made with pooled XGBoost at every horizon, which is what the run now does |
