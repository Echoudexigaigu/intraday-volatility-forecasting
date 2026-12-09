# Intraday volatility forecasting: report

Forecast the log realized volatility of the next 5, 15 and 30 minutes (H) for 17 stocks from
one-minute trade, bid and ask records, January to July 2021 (`intraday_project.pdf`). January to
June is the development period (four expanding-window folds, March to June); July is the final test,
run once. Each section below follows the assignment (§2 to §7), says who wrote it, and gives the
numbers, the decisions and the limits.

**Headline (development folds, RMSE on log RV, lower is better).** The chosen models score
0.485 / 0.268 / 0.227 at H = 5 / 15 / 30 against 0.656 / 0.375 / 0.339 for the historical-volatility
baseline: 45 %, 49 % and 55 % of the baseline's squared error removed, and better than the baseline
in all four folds. Where the baseline has a forecast the gain is 0.45 / 0.38 / 0.39 (§5). The July
result is in §7.

| Part (PDF section) | Who | Code |
|---|---|---|
| Data and labels (§2, §3) | Faru | `src/intraday_vol/data/` |
| Features and selection (§4) | Can | `src/intraday_vol/features/` |
| Models (§5) | Haoxuan | `src/intraday_vol/models/` (training code), `evaluation/` (metrics) |
| Model comparison, validation protocol, leave-one-asset-out (§5 to §6), extra studies, restructuring | Malo | `validation/`, `models/study.py`, `extras/`, `tools/` |
| Evaluation (§7) | Willard | `src/intraday_vol/evaluation/` (with chunk C5) |

`docs/PROVENANCE.md` gives the share of lines per author for each moved file. Decision identifiers
(`D-016`, ...) in the code refer to the decision log of the branch `validation`
(`validation_part/DECISIONS.md`).

---

## §2–3 Data and labels

**Goal.** One table per asset with a row for every regular-session minute, and the future realized
volatility of each minute as the target.

**What was done.** Each CSV holds three blocks (trades, bids, asks). They are parsed separately,
timestamps read as the start of the minute in New York time, aligned on a 09:30 to 16:00 grid, and
the target `y = log(RV + ε)` is built with RV the square root of the sum of the next H squared
one-minute returns.

**Results.** 873,210 scheduled minutes, 800,586 with a trade. Valid strict labels: 707,874,
644,338 and 586,378 at H = 5, 15, 30. BA, GS and UAL have no record on 3 and 4 June.

**Decisions and why.** A *strict* label needs a trade at the origin and at every minute of its
window (the assignment's definition); a carry-forward label is kept as a sensitivity check. A
missing trade bar means no trade, not a missing price. Quotes are carried for at most 3 minutes.
Invalid values are counted, never silently dropped.

**Limits.** Thin assets lose most strict labels: TGP has none at H = 30 and USX almost none
(§6, label coverage).

**Code and authors.** `data/` (Faru; the build was moved out of a notebook into `data/build.py` by
Malo). `python -m intraday_vol.data.build`, 13 s. Tests: `tests/test_preprocessing_edges.py`.

---

## §4 Features and selection

**Goal.** Predictors known at the forecast origin, and a short list of the ones that matter.

**What was done.** 136 predictors in five groups: price and volatility (29), trading activity (34),
quotes and liquidity (46), calendar (19), cross-asset (8), over rolling windows of 5 to 240 minutes.
Selection runs inside each fold with forward stepwise, lasso, elastic net, ridge and random forest;
a feature is kept if the lasso keeps it in 3 of 4 folds.

**Results.** Longer windows help (mean RMSE 0.321 with windows up to 30 minutes, 0.315 up to 240).
Every method removes 38 to 48 % of the baseline's squared error and selection costs nothing: the
lasso keeps a third of the features at the error of ridge on all 136. Recent volatility (`rv_30`)
dominates; quote variables are kept at every horizon. The lists (`configs/selected_features.yaml`)
hold 36 / 37 / 35 features (linear) and 43 / 28 / 27 (forest).

**Decisions and why.** Windows up to 240 minutes (better in 23 of 24 comparisons). Penalties by the
one-standard-error rule on daily errors, because neighbouring minutes overlap. One inner split everywhere: the last 20 % of the training days. Zero-volatility rows are
left out of selection (their target would sit ten units below the rest).

**Limits.** Selection is pooled. The lists saw all four folds, so development scores with them are
slightly optimistic (§5 measures it).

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
and XGBoost at H = 15 and 30. Zero-volatility rows are dropped from training and ε = 10⁻⁶. Quotes
help slightly (removing them costs 0.0008 to 0.0028 RMSE).

**Limits.** Scores are minima over 21 candidates, a little optimistic. The baseline has no forecast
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
(`t + H < start`); the audit finds no violation at any horizon. Leave-one-asset-out (the frozen XGBoost fitted
on 16 assets, scored on the 17th) gives 0.493 / 0.283 / 0.245, between one model per asset
(0.495 / 0.292 / 0.258) and pooled with the asset seen (0.485 / 0.269 / 0.229); every asset beats
the baseline, and an unseen asset beats its own model for 12 of 17, 12 of 17 and 10 of 16 assets.

**Decisions and why.** Scaling, imputation, selection, tuning and early stopping use the training
rows of each fold only, with one inner split (the last 20 % of training days). Assets with few
strict labels are flagged (†), not removed.

**Limits.** Four folds. TGP and USX are scored on very few rows (1,003 and 3,267 at H = 5). 

**Code and authors.** `validation/folds.py` (the whole protocol: Haoxuan's purged folds, Malo's
guard, audit and coverage rule), `validation/loao.py`, `validation/final.py` (the locked final run).
Tests: `tests/test_validation_protocol.py`, `test_protocol_module.py`.

---

## §7 Evaluation

**Goal.** Score the chosen models once on July 2021, with the metrics, breakdowns, significance
tests and classification of the assignment.

**Status.** Written by Willard; added with chunk C5 and C8 when his branch is merged. The frozen
configuration is `configs/frozen/h{5,15,30}.json`. The final period is run once, by him, with
`python -m intraday_vol.validation.final --final-test`: the run refuses if `configs/modeling.yaml`
or the build differs from the frozen files, and `results/final/LOCK.json` refuses a second run.

---

## Extra studies

**Goal.** Checks around the chosen models, all on the development folds; none changes them.

**What was done and results.** (1) HAR-RV benchmark: 0.540 / 0.340 / 0.294, beaten by XGBoost
(relative MSE −19 %, −37 %, −39 %, Holm p < 0.001). (2) Ensemble of ridge and XGBoost: better than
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
| QLIKE | Loss for variance forecasts, `log σ̂² + σ²/σ̂²` (lower is better); it punishes under-prediction of variance more than over-prediction | §5 tables |
| Rank correlation | Spearman correlation between forecast and realized volatility; insensitive to scale | §5 tables |
| PR-AUC | Area under the precision–recall curve of the high-volatility classifier; its baseline is the share of positives | §7 |
| Recall in the top decile | Share of the highest-volatility intervals the classifier flags | §7 |
| Calibration | Whether a predicted probability of 0.3 is followed by a high-volatility interval 30 % of the time | §7 |
| Baseline R² | `1 − MSE(model) / MSE(baseline)`: the share of the baseline's squared error removed | §5 |

---

## Requirement map

Every item of the assignment, where it is done and its status. *Done*: implemented, run on the
development folds and reported here. *Partial* and *Not done* say why. Final-period (July) results
belong to the evaluation owner's single run and are listed as pending until it exists.

| PDF | Item | Where | Status | Reason or next step |
|---|---|---|---|---|
| §1 | Central question | headline above; §5, §6 | Done on development folds | July confirmation pending (§7) |
| §2 | `y = log(RV + ε)`, H = 5, 15, 30 | `data/target.py`; §2–3 | Done | ε = 10⁻⁶ in the models, 10⁻⁸ in the label table; §5 shows the effect |
| §2 | Classification: top decile of the historical RV | `extras/extra_experiments.py` (pilot) | Partial | Pilot code only, not run through the validation protocol, no reported result; to be done in §7 with the evaluation owner |
| §3 | Parse trade, bid, ask separately; common time zone; merge by asset and timestamp | `data/parse.py`, `data/clean.py` | Done | |
| §3 | Duplicates, missing minutes, bid not above ask | `data/build.py`; `results/data/` | Done | Crossed quotes are set to missing and counted |
| §3 | Features use information up to t only; targets crossing the close or a gap removed | `features/`, `data/target.py` | Done | Tested on synthetic data (`tests/test_features.py`), not on the real feature table |
| §4.1–4.4 | Price, activity, quote, calendar and cross-asset features | `features/` (136 predictors) | Done | |
| §4 | Experiment with the rolling-window size | `results/features/window_experiment.csv` | Done | 5 to 240 minutes; longest is best (§4) |
| §5 | Baseline, ridge, lasso, XGBoost | `models/` | Done | |
| §5 | Three pipelines: per asset, pooled, pooled with identifiers | `models/strategies.py`; `results/models/` | Done | |
| §5 | Hyperparameters chosen inside each training fold | `models/fit.py` | Done | |
| §6 | Expanding-window folds, gap of at least H, no random split | `validation/folds.py` | Done | |
| §6 | Selection, scaling, tuning on the training part only | `validation/folds.py`, `models/study.py` | Done | Nested selection compared with the consensus lists: no detectable inflation |
| §6 | July untouched until the end | `validation/final.py`, lock file | Done | Not read at any step; the single run is pending |
| §6 | Leave-one-asset-out | `validation/loao.py`; `results/validation/` | Done | |
| §7 | MAE, RMSE of log RV, R² against the baseline, QLIKE, rank correlation | `results/models/table-h*.md` | Done on development folds | July values pending |
| §7 | Classification: PR-AUC, recall in the top decile, calibration | not in the repository | Not done | Needs the evaluation owner's branch; definitions are above |
| §7 | Results by horizon | `results/models/` | Done | |
| §7 | Results by asset | `results/validation/loao-asset-*.csv` | Partial | Only the leave-one-asset-out fits are broken down by asset; the pooled fits are not |
| §7 | Results by time of day | `results/extras/tod-by-time.csv` | Partial | Only the time-of-day adjustment study; the chosen models are not broken down by time of day |
| §7 | Results by market-volatility regime | not in the repository | Not done | The ex-ante regime (cross-asset volatility above its training 90th percentile) is agreed but unbuilt; evaluation owner |
| §8.1 | Boosted trees against baseline and linear models | §5, extra studies | Done | XGBoost: relative MSE −45 %, −49 %, −55 % against the baseline; −2.7 %, −4.5 %, −5.5 % against ridge |
| §8.2 | Do quotes add value beyond trade data? | §5, extra studies | Done | Small gain: 0.0008 to 0.0028 RMSE, within about 1.4 standard errors of zero |
| §8.3 | Pooled against independent models | §5, §6 | Done | Pooled 0.485 / 0.269 / 0.229 against per asset 0.495 / 0.292 / 0.258 |
| §8.4 | Accuracy across assets, horizons, times of day | §5, §6, extra studies | Partial | By horizon and by held-out asset only; times of day pending as above |

---

## Changes to the team's code

The classmates' branches are untouched. Every edit made on this branch to their files:

| Chunk | File (new path) | Owner | Change | Why |
|---|---|---|---|---|
| Chunk | File (new path) | Owner | Change | Why |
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
| C6 | `results/regression/`, `results/logs/`, `results/figures/modeling/` | Haoxuan | removed (1 039 files, 12 MB) | outputs of the removed runner, on the old protocol and the old selected features; the validated tables are in `results/` |
| C6 | `notebooks/` | Haoxuan, Faru, Can | notebooks 02 and 04 to 08 replaced by `3_models`, `4_validation`, `6_extras` (result viewers); 01 and 03 renamed `1_data`, `2_features`, re-executed | notebooks 04 to 08 no longer matched the code and could not be rerun |
| C6 | `models/run_regression.py`, `notebook_tools.run_regression` | Haoxuan | removed; `load_panel` moved to `extras/extra_experiments.py` unchanged | the first runner is replaced by the validated grid (`models/run_study.py`); only `load_panel` was still used |
| C7 | `results/exploration/` (11 CSV of the first exploratory runs) | Haoxuan | removed | pilot tables on the old protocol, superseded by the validated tables in `results/models/`; the files stay in the `model-training` branch |
| C7 | `src/studies/` | Malo | split into `models/` (study, run, report), `validation/` (leave-one-asset-out, label coverage) and `extras/`; reports and frozen files moved to `results/<stage>/` and `configs/frozen/`, the `NN-` name prefixes dropped | one folder per stage of the assignment |
| C7 | `data/audit.py`, `MODELING.md`, `scripts/`, `requirements.txt`, `reference/`, `.claude/`, `CLAUDE.md`, `validation_part/` | all | removed from this branch (history kept on `validation` and the original branches); `scripts/check.sh` and the setup script became `make check` and `make setup`; the reference file is `tools/reference.json` | one README, one report, no process files |

