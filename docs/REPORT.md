# Intraday volatility forecasting: report

**Question.** How well can the log realized volatility of the next 5, 15 and 30 minutes (H) be
forecast for 17 stocks from one-minute trade, bid and ask records (January to July 2021,
`intraday_project.pdf`)? January to June is the development period: four expanding-window folds,
March to June. July is the final test, run once.

**Answer in one table** (RMSE of log RV, lower is better; the baseline is the historical volatility
of the last H minutes).

| | H = 5 | H = 15 | H = 30 |
|---|---:|---:|---:|
| Baseline, development folds | 0.656 | 0.375 | 0.339 |
| Chosen model, development folds | 0.485 | 0.268 | 0.227 |
| Baseline, July (final test) | 0.690 | 0.385 | 0.341 |
| Chosen model, July (final test) | 0.511 | 0.269 | 0.223 |

The development figures are means of the four fold RMSEs (`docs/EVALUATION.md` pools the rows and
gets 0.340 and 0.492 where §5 has 0.339 and 0.491). The chosen models remove 45 %, 49 % and 55 % of the baseline's squared error on the development
folds (45 %, 51 % and 57 % on July) and beat it in all four folds. Where the baseline has a forecast
the gain is smaller: 0.45 / 0.38 / 0.39 on the development folds (§5). Four overlapping folds do not
support a confidence interval, so none is given for them; the July intervals are in §7.

**Who did what.**

| Part (assignment section) | Author | Code |
|---|---|---|
| Data and labels (§2, §3) | Faru | `src/intraday_vol/data/` |
| Features and selection (§4) | Can | `src/intraday_vol/features/` |
| Models (§5) | Haoxuan | `src/intraday_vol/models/` (training code), `evaluation/metrics.py`, `significance.py` |
| Model comparison, validation protocol, leave-one-asset-out, extra studies (§5, §6) | Malo | `validation/`, `models/study.py`, `extras/` |
| Evaluation and the final run (§7) | Willard | `evaluation/`, `results/evaluation/`, `results/final/`, `docs/EVALUATION.md` |

Each section below follows the assignment and gives the goal, what was done, the results, the
decisions and their reasons, and the limits. Identifiers such as `D-016` in the code point to the
short list of design decisions in `docs/DECISIONS.md`.

---

## §2–3 Data and labels

**Goal.** One table per asset with a row for every regular-session minute, and the future realized
volatility of each minute as the target.

**What was done.** Each CSV holds three blocks (trades, bids, asks). They are parsed separately,
timestamps read as the start of the minute in New York time, aligned on a 09:30 to 16:00 grid, and
the target `y = log(RV + ε)` is built with RV the square root of the sum of the next H squared
one-minute returns.

**Results.** January to June: 746,460 scheduled minutes, 685,960 with a trade. Valid strict labels:
610,792, 559,736 and 512,544 at H = 5, 15, 30 (`results/data/label-coverage.csv`). BA, GS and UAL
have no record on 3 and 4 June.

**Decisions and why.** A *strict* label needs a trade at the origin and at every minute of its
window (the assignment's definition); a carry-forward label is kept as a sensitivity check. A
missing trade bar means no trade, not a missing price. Quotes are carried for at most 3 minutes.
Crossed quotes (bid above ask) are set to missing and flagged. Invalid values are counted, never
silently dropped.

**Limits.** Thin assets lose most strict labels: at H = 30, TGP keeps 7 and USX 390 labels out of
about 41,000 and 48,000 minutes.

**Code.** `data/`; tests `tests/test_preprocessing_edges.py`; notebook `notebooks/1_data.ipynb`.

---

## §4 Features and selection

**Goal.** Predictors known at the forecast origin, and a short list of the ones that matter.

**What was done.** 136 predictors in five groups: price and volatility (29), trading activity (34),
quotes and liquidity (46), calendar (19), cross-asset (8), over rolling windows of 5 to 240 minutes.
Selection runs inside each fold with forward stepwise, lasso, elastic net, ridge and random forest;
a feature is kept if the lasso keeps it in 3 of 4 folds (the random forest keeps the features that
cover 95 % of its importance).

**Results.** Longer windows help (mean RMSE 0.321 with windows up to 30 minutes, 0.315 up to 240).
Every method removes 38 to 48 % of the baseline's squared error and selection costs nothing: the
lasso keeps a third of the features at the error of ridge on all 136. Recent volatility (`rv_30`)
dominates; quote variables are kept at every horizon. The lists (`configs/selected_features.yaml`)
hold 36 / 37 / 35 features (linear) and 43 / 28 / 27 (forest).

**Decisions and why.** Windows up to 240 minutes (better in 23 of 24 comparisons). Penalties by the
one-standard-error rule on daily errors, because neighbouring minutes overlap. One inner split
everywhere: the last 20 % of the training days. Zero-volatility rows are left out of selection (their
target would sit ten units below the rest).

**Limits.** Selection is pooled. The lists saw all four folds, so development scores with them are
slightly optimistic (§5 measures it: at most about 0.5 %).

**Code.** `features/`; tests `tests/test_features.py`; notebook `notebooks/2_features.ipynb`.

---

## §5 Models

**Goal.** Compare the baseline, ridge, lasso and XGBoost, three training strategies (one model per
asset, pooled, pooled with an asset identifier) and two feature modes (all features, or selected
inside the training fold), then choose one model per horizon.

**What was done.** Haoxuan wrote the models. They were run through the §6 protocol on the four
folds (18 candidates plus a HAR-RV benchmark and a ridge and XGBoost ensemble), with every fitted
step on the training rows only.

| Mean fold RMSE | H = 5 | H = 15 | H = 30 |
|---|---:|---:|---:|
| Historical volatility (baseline) | 0.656 | 0.375 | 0.339 |
| HAR-RV, pooled | 0.540 | 0.340 | 0.294 |
| XGBoost, one model per asset | 0.495 | 0.292 | 0.258 |
| Ridge, pooled | 0.491 | 0.275 | 0.235 |
| XGBoost, pooled, all features | **0.485** | 0.269 | 0.229 |
| Mean of ridge and XGBoost, pooled | 0.485 | **0.268** | **0.227** |

**Decisions and why.** The selection rule was written before any result (D-016): the lowest mean
RMSE among models that beat the baseline in at least 3 folds; a tie within one standard error goes
to the simpler model. Chosen (`configs/frozen/`): XGBoost, pooled, all features at H = 5; the mean
of pooled ridge and XGBoost at H = 15 and 30. Zero-volatility rows are dropped from training and
ε = 10⁻⁶ (`results/models/policy-choice.json`; `configs/modeling.yaml` still reads 10⁻⁸ because
the frozen files store its hash). Quotes help slightly: removing them costs 0.0008 to 0.0028 RMSE,
within about 1.4 standard errors of zero.

**Limits.** Scores are minima over 20 candidates, a little optimistic. Choosing features on all four
folds instead of inside each fold changes the RMSE by −0.47 to +0.51 %, with mixed signs
(`results/models/inflation-summary.csv`). The baseline has no forecast on 5, 9 and 14 % of rows (the
first minutes of a session) and uses the training mean, which flatters R² (0.49 and 0.55 become 0.38
and 0.39 where it is observed). At H = 5 the error depends on ε: 0.485 with 10⁻⁶ against 0.588 with
10⁻⁸, because 588 zero-volatility rows carry half the squared error.

**Code.** `models/`, `models/study.py` and its runners; tables in `results/models/`; notebook
`notebooks/3_models.ipynb`.

---

## §6 Validation

**Goal.** Scores that can be trusted: no information from the scored period reaches the model.

**What was done.** Expanding windows scored one month at a time (training January to February for
March, up to January to May for June), never shuffled. Targets of neighbouring minutes share H − 1
of their H returns, so a random split would be optimistic; it is not used.

**Results.** A training row is used only if its target window ends before the scored month starts
(`t + H < start`); the audit finds no violation at any horizon. Leave-one-asset-out (XGBoost, the
frozen model at H = 5 and half of the ensemble at 15 and 30, fitted on 16 assets, scored on the
17th) gives 0.493 / 0.283 / 0.245, between one model per asset (0.495 / 0.292 / 0.258) and pooled
with the asset seen (0.485 / 0.269 / 0.229); every asset beats the baseline, and an unseen asset
beats its own model for 12 of 17, 12 of 17 and 10 of 16 assets.

**Decisions and why.** Scaling, imputation, selection, tuning and early stopping use the training
rows of each fold only, with one inner split (the last 20 % of training days). Assets with few
strict labels are flagged (†), not removed.

**Limits.** Four folds. TGP and USX are scored on very few rows (1,003 and 3,267 at H = 5).

**Code.** `validation/folds.py` holds the whole protocol (purged folds, development guard, audit,
coverage rule), `validation/loao.py` the leave-one-asset-out study, `validation/final.py` the
locked final run. Tests: `tests/test_validation_protocol.py`, `tests/test_protocol_module.py`,
`tests/test_loao.py`; notebook `notebooks/4_validation.ipynb`.

---

## §7 Evaluation

**Goal.** Score the chosen models with the assignment's measures, first on the development folds and
then once on July 2021, with a high-volatility classification and breakdowns by asset, time of day
and market regime. `docs/EVALUATION.md` is the full write-up (definitions, tables, figures); this
section summarises it.

**What was done.** Every forecast is scored on the rows the protocol scores, beside the baseline:
MAE and RMSE of log RV, R² against the baseline, QLIKE (excess over a perfect forecast), rank
correlation inside each asset, and the classification of intervals above the asset's 90th training
percentile (PR-AUC, recall among the 10 % of intervals with the highest forecast, calibration).
Intervals resample whole trading days and "better" is tested with a Diebold–Mariano test on daily
mean losses, Holm-adjusted. The regime is market volatility at the forecast origin, in three equal
groups, cut at the terciles of the scored minutes (`regime-fixed` tables cut at the terciles of the
training minutes instead). Two classifiers fitted on the same 136 predictors (logistic, XGBoost) are compared on the
development folds. The frozen models were fitted on all rows ending before July and run once.

**Results, regression (July 2021, 21 trading days; brackets: 95 % interval).**

| H | rows | RMSE baseline → chosen | MAE baseline → chosen | R² against the baseline | R², baseline observed | QLIKE excess baseline → chosen | rank correlation baseline → chosen |
|---:|---:|---|---|---|---:|---|---|
| 5 | 82,371 | 0.690 → 0.511 | 0.466 → 0.335 | 0.453 [0.432, 0.471] | 0.451 | 0.962 → 0.382 | 0.469 → 0.656 |
| 15 | 73,350 | 0.385 → 0.269 | 0.296 → 0.208 | 0.512 [0.492, 0.530] | 0.407 | 0.377 → 0.168 | 0.598 → 0.777 |
| 30 | 65,119 | 0.341 → 0.223 | 0.264 → 0.172 | 0.572 [0.543, 0.597] | 0.407 | 0.286 → 0.122 | 0.630 → 0.840 |

**Results, classification (mean of the four folds, and July).** Alerts are the 10 % of intervals
with the highest forecast.

| H | share of high intervals, dev → July | PR-AUC baseline → chosen, July | recall at 10 % alerts, dev → July | recall among the extreme 1 %, July | calibration error, July |
|---:|---|---|---|---:|---:|
| 5 | 6.9 % → 6.3 % | 0.319 → 0.546 | 0.681 → 0.687 | 0.926 | 0.004 |
| 15 | 6.6 % → 5.9 % | 0.274 → 0.614 | 0.744 → 0.778 | 0.869 | 0.003 |
| 30 | 6.5 % → 5.4 % | 0.198 → 0.615 | 0.737 → 0.810 | 0.717 | 0.005 |

**Reading.**
- The development results hold on unseen data. The Diebold–Mariano tests against the baseline give
  p < 0.001 after the Holm correction at every horizon.
- On July, R² is positive in every half-hour (0.30 to 0.81; largest in the first, where the baseline
  has the least history), in calm, middle and turbulent markets (0.43 to 0.60) and for every asset
  with enough rows.
- A dedicated classifier does not beat the ranking by the regression forecast on the development
  folds (PR-AUC 0.507 / 0.572 / 0.561 against 0.526 / 0.594 / 0.590), so one model serves both tasks.
- The variance forecasts are too low on average (realized over forecast variance 1.35, 1.14, 1.07 on
  July): the exponential of a log forecast is a median, not a mean. This costs QLIKE and nothing else.

**Decisions and why.** The regime uses prices up to the origin, never the outcome, which would
condition each score on the quantity forecast. The headline R² is shown beside the one where the
baseline is observed, as its fall-back flatters it (§5). July is scored with what was frozen; nothing
is chosen there.

**Limits.** The files of 11 of the 17 assets end before the end of July (AMZN, NET, TSLA and USX on
13 July, NVDA on 15, BA, GS, NIO, UAL and ZNGA on 23, NKE on 26), so the pooled July scores weight
the complete assets more; `results/evaluation/final/regression-by-asset.csv` shows each asset. TGP and
USX have few rows (USX 494 at H = 5, 12 at H = 30, TGP none at H = 30): their cells are shown, not
interpreted. July compares only the chosen model with the baseline. One month, one run.

**The final run.** It was made once, on 2026-12-09, from the frozen files in `configs/frozen/`;
`results/final/LOCK.json` records it and `validation/final.py` refuses a second run and a
changed configuration or build. The July tables in `results/evaluation/final/` and
`results/final/` are the committed outputs of that run. The row-level July forecasts are not in the
repository (parquet files are ignored), so the July tables are not regenerated here; everything
before July is.

**Code.** `evaluation/`; tests `tests/test_evaluation.py`; notebook `notebooks/5_evaluation.ipynb`.

---

## Extra studies

**Goal.** Checks around the chosen models, all on the development folds; none changes them.

**What was done and results.** (1) HAR-RV benchmark: 0.540 / 0.340 / 0.294, beaten by XGBoost
(relative MSE −19 %, −37 %, −39 %, Holm p < 0.001); a variant on the team's own `rv_k` windows
scores 0.294 at H = 15, so it is no longer a simple benchmark. (2) Ensemble of ridge and XGBoost:
better than XGBoost by 0.9 % of MSE at H = 15 and 1.6 % at H = 30 (borderline at H = 15: better in
2 of 4 folds). (3) SHAP: trade features carry 72 / 70 / 68 % of the importance, quotes 15 / 17 /
18 %; no volume × spread interaction. (4) Cross-asset imputation (`CrossAssetMF`): almost nothing
to fill (99.7 % of missing cells are the first minute), differences within retraining noise.
(5) Time-of-day adjustment: worse by 0.4 to 1.0 % of RMSE.

**Decisions and why.** Each study was specified before its result and enters the choice only through
the rule of §5; only the ensemble did, so the frozen files at H = 15 and 30 name it.

**Limits.** SHAP describes the model, not causes. Random hiding flatters the imputation test.

**Code.** `extras/`; tables in `results/extras/`; notebook `notebooks/6_extras.ipynb`.

---

## Definitions

The assignment asks for these terms to be explained. `RV` is the realized volatility of the next H
minutes, `ŷ` the forecast of `y = log(RV + ε)`.

| Term | Meaning |
|---|---|
| Realized volatility | Square root of the sum of the squared one-minute log returns over a window (`rv_k`: the past k minutes) |
| Rolling high–low range | `hl_range_k`: the log of the highest minus the lowest log price of the last k minutes, plus a small floor |
| Distance from highs and lows | `dist_high_k`, `dist_low_k`: the current log price minus the highest, and minus the lowest, log price of the last k minutes |
| Baseline | Historical volatility: the realized volatility of the last H minutes, used as the forecast. Where the session has fewer than H minutes of history it has no forecast and the training mean is used (the *fall-back*) |
| Pooled model | One model fitted on the rows of all assets together; *with asset identifiers* it also gets one indicator per asset |
| Asset-specific normalization | Each feature standardized asset by asset, with the mean and spread of that asset's training rows, so that a high value means high for that stock |
| R² against the baseline | `1 − MSE(model) / MSE(baseline)`: the share of the baseline's squared error removed |
| QLIKE | Loss for variance forecasts, `log σ̂² + σ²/σ̂²` (lower is better); it punishes under-prediction more than over-prediction. §7 gives its excess over a perfect forecast (0 is perfect) |
| Rank correlation | Spearman correlation between forecast and realized volatility, averaged over the correlations inside each asset |
| PR-AUC | Area under the precision–recall curve of the high-volatility classifier; a forecast that knows nothing scores the share of positives |
| Recall at 10 % alerts | Share of the intervals above the asset's 90th training percentile that are among the 10 % of intervals with the highest forecast |
| Calibration | Whether a stated probability of 0.3 is followed by a high-volatility interval 30 % of the time; summarised by the expected calibration error |
| Market regime | Market volatility at the forecast origin (the 17 assets' last 30 minutes, standardized by asset and half-hour), in three equal groups: calm, middle, turbulent |
| Nested, consensus lists | Features chosen inside each training fold, against the lists chosen on all four folds (`configs/selected_features.yaml`) |
| Chosen, frozen | The model picked for each horizon before the final period (`configs/frozen/`). Chosen models: pooled XGBoost at H = 5, the mean of pooled ridge and XGBoost at H = 15 and 30 |

---

## Requirement map

Every item of the assignment, where it is done and its status. *Done*: implemented, run on the
development folds and reported here.

| PDF | Item | Where | Status | Note |
|---|---|---|---|---|
| §1 | Central question | table above; §5 to §7 | Done | Development folds, confirmed on July |
| §2 | `y = log(RV + ε)`, H = 5, 15, 30 | `data/target.py`; §2–3 | Done | ε = 10⁻⁶ in the models, 10⁻⁸ in the label table; §5 shows the effect |
| §2 | Classification: top decile of the historical RV | `evaluation/`; §7 | Done | Above the asset's 90th training percentile |
| §3 | Parse trade, bid, ask separately; common time zone; merge by asset and timestamp | `data/parse.py`, `data/clean.py` | Done | |
| §3 | Duplicates, missing minutes, bid not above ask | `data/build.py`; `results/data/` | Done | Crossed quotes set to missing and flagged; the build asserts no duplicate rows |
| §3 | Features use information up to t only; targets crossing the close or a gap removed | `features/`, `data/target.py` | Done | Tested on synthetic data: every input after a cutoff is changed and no earlier feature moves (`tests/test_features.py`) |
| §4 | Price, activity, quote, calendar and cross-asset features | `features/` (136 predictors) | Done | |
| §4 | Experiment with the rolling-window size | `results/features/window_experiment.csv` | Done | 5 to 240 minutes; longest is best |
| §5 | Baseline, ridge, lasso, XGBoost | `models/` | Done | |
| §5 | Three pipelines: per asset, pooled, pooled with identifiers | `models/strategies.py`; `results/models/` | Done | |
| §5 | Hyperparameters chosen inside each training fold | `models/fit.py` | Done | |
| §6 | Expanding-window folds, gap of at least H, no random split | `validation/folds.py` | Done | |
| §6 | Selection, scaling, tuning on the training part only | `validation/folds.py`, `models/study.py` | Done | Nested selection compared with the consensus lists: −0.47 to +0.51 % of RMSE |
| §6 | July untouched until the end | `validation/final.py`, lock file | Done | Not read in the development work; one run, then locked |
| §6 | Leave-one-asset-out | `validation/loao.py`; `results/validation/` | Done | |
| §7 | MAE, RMSE of log RV, R² against the baseline, QLIKE, rank correlation | `results/evaluation/`, `results/models/table-h*.md` | Done | Development folds and July |
| §7 | Classification: PR-AUC, recall in the top decile, calibration | `results/evaluation/` | Done | Development folds and July; dedicated classifiers compared |
| §7 | Results by horizon, asset, time of day, market-volatility regime | `results/evaluation/*/regression-by-*.csv` | Done | Thin assets flagged, not interpreted; the regime is known at the forecast origin |
| §8 (1) | Boosted trees against baseline and linear models | §5, extra studies | Done | XGBoost: relative MSE −45 %, −49 %, −55 % against the baseline; −2.7 %, −4.5 %, −5.5 % against ridge |
| §8 (2) | Do quotes add value beyond trade data? | §5, extra studies | Done | Small gain: 0.0008 to 0.0028 RMSE, within about 1.4 standard errors of zero |
| §8 (3) | Pooled against independent models | §5, §6 | Done | Pooled 0.485 / 0.269 / 0.229 against per asset 0.495 / 0.292 / 0.258 |
| §8 (4) | Accuracy across assets, horizons, times of day | §5, §6, §7 | Done | The gain grows with the horizon, holds in every half-hour, and is unreliable for TGP and USX |
