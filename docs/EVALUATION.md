# Evaluation (assignment section 7)

Written by Willard. Code: `src/intraday_vol/evaluation/` (`scores.py`, `regime.py`, `frames.py`,
`evaluate.py`, `figures.py`, `report.py`, `run_light.py`, `run_classifiers.py`,
`check_stage04.py`; the three earlier modules of that package are the models owner's). Tables
and figures: `results/evaluation/`. Sections 1 to 3 explain what is measured and how; section 4
checks the tables with a stand-in forecast (HAR-RV); section 5 gives the team's models on the
development months (March to June 2021); section 6 gives the final test on July 2021, one run of
the frozen models made after every choice was fixed; section 7 says how to reproduce.

## 1. What is scored

Every forecast is scored on the rows the validation protocol scores (`intraday_project.pdf`
section 6): the next H minutes, H = 5, 15, 30, for each asset and minute whose window is
complete. The target is y = log(RV + 1e-6). Two references are always shown beside a model:
the historical-volatility baseline (the realized volatility of the last H minutes), and HAR-RV,
the standard volatility benchmark (a linear model on seven past volatilities).

## 2. Regression measures

- **Mean absolute error (MAE)** of log RV: the typical size of the error. An MAE of 0.26 means
  the forecast is typically off by a factor of about e^0.26 = 1.3.
- **Root mean squared error (RMSE)** of log RV: like MAE, but large misses count more. This is
  the measure the model was chosen on.
- **Out-of-sample R² against the baseline**: 1 − MSE(model) / MSE(baseline), the share of the
  baseline's squared error the model removes. 0 is "no better than the last H minutes";
  negative is worse. The baseline has no value on 5 to 14 % of rows (too little history in the
  session) and then uses a training mean, an easy reference, so R² is also given on the rows
  where the baseline is observed.
- **QLIKE** (Patton, 2011): the mean of log(h) + RV²/h, where h is the forecast variance. It is
  the loss of a Gaussian likelihood, and it ranks volatility forecasts correctly even though RV
  is only a noisy measurement of the true volatility. It is not symmetric: a forecast that is
  too low by a factor of 2 costs 0.31, one that is too high by the same factor costs 0.19, which
  suits risk control, where underestimating volatility is the expensive mistake. Its raw value
  has no natural zero, so we report the **excess over a perfect forecast** (0 is perfect).
- **Rank correlation** (Spearman): the correlation between the ranks of forecast and realized
  volatility; 1 means the forecast orders the intervals perfectly, whatever its level. It answers
  "does the model know which intervals will be the volatile ones?", which is what position
  sizing and execution scheduling need. Pooled over assets it is flattered, because knowing
  that TSLA moves more than UBS already ranks well; we therefore report the **mean of the
  rank correlations inside each asset**.

Uncertainty: the windows of neighbouring minutes overlap, so rows are not independent. Intervals
resample whole trading days (day-block bootstrap), and "better" is tested with a Diebold-Mariano
test on daily mean loss differences, Holm-adjusted over the comparisons.

## 3. Classification measures

The task: flag in advance the intervals whose realized volatility will be in the top decile of
the asset's history (above the asset's 90th percentile in the training window).

- **Precision-recall area (PR-AUC).** Precision is the share of alerts that turn out right;
  recall is the share of high-volatility intervals that were flagged. Moving the alert
  threshold trades one for the other; PR-AUC is the area under that curve, one number for all
  thresholds. A model that knows nothing scores the share of positives, so PR-AUC is read against
  that share. It is preferred to the usual ROC area here because positives are rare: ROC rewards
  the easy task of clearing the many quiet intervals.
- **Recall among the highest-volatility intervals.** With a budget of alerts on 10 % of
  intervals (the 10 % with the highest score), the share of top-decile intervals caught. A fixed
  budget is needed: "probability above 0.5" almost never fires when one interval in ten is
  positive. We also give the recall, with the same alerts, among the most extreme intervals
  (above the asset's 99th training percentile).
- **Calibration.** Whether a stated probability means what it says: of the intervals given
  "20 %", about 20 % should turn out high. Shown as a reliability curve (forecast against
  observed frequency in ten groups) and summarised by the expected calibration error (mean gap
  between the two), the Brier skill score (improvement of the squared probability error over
  always saying 10 %), and a calibration slope (1 is right; below 1 the probabilities are too
  extreme).

## 4. Development check with the stand-in (HAR-RV against the baseline)

March to June 2021, four folds pooled, 86 trading days. Source: `results/evaluation/light/`.

| H | Scored rows | RMSE baseline | RMSE HAR | MAE baseline | MAE HAR | R² [95 % interval] | R², baseline observed | QLIKE excess baseline / HAR | Rank corr. inside assets baseline / HAR |
|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| 5 | 446,870 | 0.656 | 0.540 | 0.455 | 0.377 | 0.323 [0.315, 0.331] | 0.363 | 0.902 / 0.601 | 0.498 / 0.545 |
| 15 | 407,090 | 0.375 | 0.340 | 0.289 | 0.258 | 0.181 [0.172, 0.190] | 0.206 | 0.364 / 0.307 | 0.608 / 0.667 |
| 30 | 370,622 | 0.340 | 0.294 | 0.259 | 0.221 | 0.254 [0.237, 0.271] | 0.206 | 0.296 / 0.227 | 0.614 / 0.686 |

High-volatility classification, mean over the four folds:

| H | Share of positives | PR-AUC baseline / HAR | Recall at 10 % alerts baseline / HAR | Calibration error HAR |
|---:|---:|---|---|---:|
| 5 | 6.9 % | 0.317 / 0.277 | 0.448 / 0.430 | 0.003 |
| 15 | 6.6 % | 0.289 / 0.311 | 0.373 / 0.478 | 0.008 |
| 30 | 6.5 % | 0.214 / 0.316 | 0.234 / 0.490 | 0.012 |

What the breakdowns already show, whatever the model:

- **The "top decile" is not 10 % out of sample.** The threshold comes from the training window.
  January and February 2021 were unusually volatile, so the share of positives is 16 to 18 % in
  March and 2 to 6 % from April to June. PR-AUC must be read against each period's own share.
- **The open is different.** At H = 15 and 30 the error of the first half-hour is about twice
  that of the rest of the day; at H = 15 the baseline is observed on half of those rows only,
  and 36 % of the intervals are "high" against 1 to 3 % in the afternoon. In the first five minutes of a session HAR-RV
  is worse than the baseline (R² −0.15 to −0.22).
- **Two assets cannot be judged at long horizons.** TGP has no scored row at H = 30 and USX
  has 151 over 10 days; TGP has 145 at H = 15. They are marked and left out of conclusions.
- **Variance forecasts are too low on average.** The realized variance is 1.2 to 1.6 times the
  forecast variance, because the exponential of a forecast of the logarithm is a median, not a
  mean. This costs QLIKE and nothing else; it is the same for every model on the log scale.
- **Regime.** With equal-sized groups of market volatility at the origin, the gain over the
  baseline holds in every group (R² 0.32 to 0.37 at H = 5, 0.20 to 0.24 at H = 15) and at
  H = 30 is larger when the market is turbulent (0.34 against 0.24 when it is calm). The earlier split by the realized outcome (the first runner's "regime") is not
  used: it conditions each score on the quantity being forecast.

## 5. Development results of the team's models (March to June 2021, four folds)

Forecasts regenerated with the validation owner's script (`python -m intraday_vol.extras.run_tracks run`) and
checked against his committed results: for the baseline, ridge and XGBoost, every fold and
horizon has the same scored rows and the same RMSE (`results/evaluation/stage04/reproduction.csv`, largest
difference 0). "Frozen" is the choice fixed before July: pooled XGBoost at H = 5, the mean of
pooled ridge and XGBoost at H = 15 and 30. Tables and figures: `results/evaluation/stage04/`.

**Regression, four folds pooled (86 days).** Brackets: 95 % day-block bootstrap interval.

| H | rows | RMSE baseline | RMSE HAR-RV | RMSE ridge | RMSE XGBoost | RMSE frozen | MAE frozen | R² frozen vs baseline | same, rows with an observed baseline | QLIKE excess baseline → frozen | rank corr. within asset baseline → frozen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 446,870 | 0.656 | 0.540 | 0.492 | 0.485 | 0.485 | 0.330 | 0.454 [0.449, 0.460] | 0.450 | 0.902 → 0.373 | 0.498 → 0.681 |
| 15 | 407,090 | 0.375 | 0.340 | 0.275 | 0.269 | 0.268 | 0.207 | 0.491 [0.477, 0.505] | 0.384 | 0.364 → 0.166 | 0.608 → 0.801 |
| 30 | 370,622 | 0.340 | 0.294 | 0.235 | 0.229 | 0.227 | 0.173 | 0.555 [0.529, 0.579] | 0.391 | 0.296 → 0.121 | 0.614 → 0.826 |

- **The frozen model beats every reference at every horizon**, in every fold (R² 0.44 to 0.64
  by fold) and for every asset that can be judged. Against the baseline and against HAR-RV the
  Diebold-Mariano tests reject equal accuracy (p < 0.001 after the Holm correction).
- **Boosted trees against the linear model.** XGBoost removes 2.7 % (H = 5), 4.5 % (H = 15)
  and 5.5 % (H = 30) of ridge's squared error; all three differences are significant, and
  small beside the 44 to 52 % that either removes from the baseline.
- **The mean of ridge and XGBoost** improves on XGBoost alone by 0.9 % of squared error at
  H = 15 (Holm p = 0.027) and 1.6 % at H = 30 (p = 0.008): real but marginal.
- **The headline R² at H = 15 and 30 is flattered by the baseline.** Where no same-time-of-day
  history exists the baseline falls back to the asset's training mean. On the rows where the
  baseline is observed, R² is 0.38 (H = 15) and 0.39 (H = 30), not 0.49 and 0.56. Both are
  reported; the second is the fair comparison with a working baseline.
- **Time of day.** The largest gain is in the first half-hour (R² 0.59, 0.77, 0.84), which is
  exactly where the baseline falls back most (observed on 82 %, 49 % and 0 % of those rows).
  From 10:00 on, R² is 0.43 to 0.45 at H = 5 and 0.31 to 0.49 at H = 30 except 10:00 (0.68);
  the weakest half-hours are 11:30 to 12:30 and 13:30.
- **Market regime (known before the forecast).** The gain holds in calm, middle and turbulent
  markets: R² 0.43 to 0.45 at H = 5, 0.43 to 0.50 at H = 15, 0.48 to 0.58 at H = 30, largest
  when the market is turbulent at H = 15 and 30. The error itself is largest when the market
  is calm (RMSE 0.517 against 0.451 at H = 5).
- **Assets.** R² is between 0.41 and 0.48 for 16 of 17 assets at H = 5 (USX 0.35). TGP has no
  scored row at H = 30 and 145 at H = 15; USX has 151 at H = 30: these cells are reported and
  flagged, not interpreted. At H = 5 the error of USX, TGP, UBS and ZNGA (RMSE 0.76 to 1.05) is
  about twice that of the liquid names (0.38 to 0.42).
- **Level.** The variance forecasts are still too low on average (realised over forecast
  variance 1.34, 1.15, 1.09), less than the stand-in's (1.58, 1.29, 1.21).

**Classification: flagging the top decile (mean of four folds).** Alerts are the 10 % of
intervals with the highest forecast in each fold.

| H | prevalence | PR-AUC baseline → frozen | recall at 10 % alerts baseline → frozen | precision of the alerts, frozen | recall among extreme (99th pct) intervals baseline → frozen | Brier skill frozen | calibration error (ECE) frozen |
|---|---|---|---|---|---|---|---|
| 5 | 6.9 % | 0.317 → 0.526 | 0.448 → 0.681 | 0.404 | 0.449 → 0.874 | 0.344 | 0.009 |
| 15 | 6.6 % | 0.289 → 0.594 | 0.373 → 0.744 | 0.410 | 0.255 → 0.842 | 0.386 | 0.014 |
| 30 | 6.5 % | 0.214 → 0.590 | 0.234 → 0.737 | 0.391 | 0.173 → 0.879 | 0.372 | 0.017 |

- With alerts on 10 % of intervals the frozen model catches 68 to 74 % of the high-volatility
  intervals and 84 to 88 % of the extreme ones; four alerts in ten are right. The baseline
  catches 23 to 45 %.
- **Prevalence moves.** The threshold is each asset's 90th percentile in the training window:
  16 to 18 % of intervals exceed it in March, 2 to 6 % from April to June. PR-AUC follows
  prevalence (0.68 to 0.84 in March, 0.45 to 0.60 after), so it is read beside the prevalence
  of its fold, and recall at a fixed alert rate is the measure compared across folds.
- **Calibration.** Probabilities come from a one-variable logistic map fitted on earlier folds
  only (none for fold 1). The frozen model's probabilities are close at low values and too high
  at the top (the highest group forecasts 0.35 and observes 0.30, 0.27 and 0.23 at H = 5, 15,
  30; calibration slope 0.95, 0.81, 0.75): the map learnt in a more volatile period overstates
  risk afterwards.

**Dedicated classifiers against the regression forecast used as a ranking.** Two classifiers
were trained on the same 136 predictors to predict the label directly (`evaluation/run_classifiers.py`):
an L2 logistic regression and an XGBoost classifier, tuned on the inner validation days only.
Mean of four folds:

| H | PR-AUC: logistic / XGBoost classifier / frozen regression | recall at 10 % alerts: logistic / XGBoost classifier / frozen regression | recall among extreme intervals: same order |
|---|---|---|---|
| 5 | 0.465 / 0.508 / 0.526 | 0.644 / 0.673 / 0.681 | 0.835 / 0.868 / 0.874 |
| 15 | 0.528 / 0.572 / 0.594 | 0.705 / 0.744 / 0.744 | 0.816 / 0.839 / 0.842 |
| 30 | 0.513 / 0.561 / 0.590 | 0.702 / 0.745 / 0.737 | 0.861 / 0.884 / 0.879 |

- **A dedicated classifier does not beat the regression forecast.** Ranking intervals by the
  frozen regression forecast gives a higher PR-AUC than either classifier at every horizon
  (by 0.02 to 0.03 over the XGBoost classifier) and the same recall at 10 % alerts (within
  0.01). The logistic regression is behind both. So one model serves both tasks.
- **Calibration.** The XGBoost classifier's probabilities have the right spread (calibration
  slope 1.01 to 1.06 against 0.75 to 0.95 for the mapped regression forecast) but are too high
  on average outside March (calibration error 0.011 to 0.022 in folds 2 to 4, against 0.004 to
  0.024 for the regression forecast): the label's frequency fell after the training window,
  and neither approach can know that in advance.
- The four-fold means of Brier skill and calibration error are not comparable between the
  classifiers (four folds) and the mapped regression forecast (folds 2 to 4 only, since its
  map needs an earlier fold); `classification-by-fold.csv` gives the like-for-like folds.

**What this answers in section 8 of the assignment.** Boosted trees against the baseline and
the linear models: above. Quote variables against trade-only and pooled against per-asset
models: the validation owner's tables, summarised at the end of section 6.

## 6. Final test, July 2021 (one run)

The frozen models were fitted on all rows whose window ends before July and scored once on July
2021 (the final-run script at the frozen commit `34333e8`, today
`python -m intraday_vol.validation.final --final-test`, on 2026-12-09;
`results/final/LOCK.json`). Nothing was chosen or changed afterwards. Before the run, the
predictors were checked for use of future data: rebuilt from data cut off at three points in
time, all 136 predictors of every earlier minute are identical to the full-data values.
Tables and figures: `results/evaluation/final/`.

**Regression, July 2021 (21 trading days).** Brackets: 95 % day-block bootstrap interval.

| H | rows | RMSE baseline | RMSE frozen | MAE baseline | MAE frozen | R² frozen vs baseline | same, rows with an observed baseline | QLIKE excess baseline → frozen | rank corr. within asset baseline → frozen |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 82,371 | 0.690 | 0.511 | 0.466 | 0.335 | 0.453 [0.432, 0.472] | 0.451 | 0.962 → 0.382 | 0.469 → 0.656 |
| 15 | 73,350 | 0.385 | 0.269 | 0.296 | 0.208 | 0.512 [0.492, 0.530] | 0.407 | 0.377 → 0.169 | 0.598 → 0.777 |
| 30 | 65,119 | 0.341 | 0.223 | 0.264 | 0.172 | 0.572 [0.543, 0.597] | 0.407 | 0.286 → 0.122 | 0.630 → 0.840 |

**July against the development months (frozen model).**

| H | RMSE dev → July | R² vs baseline dev → July | R², observed baseline dev → July | recall at 10 % alerts dev → July |
|---|---|---|---|---|
| 5 | 0.485 → 0.511 | 0.454 → 0.453 | 0.450 → 0.451 | 0.681 → 0.687 |
| 15 | 0.268 → 0.269 | 0.491 → 0.512 | 0.384 → 0.407 | 0.744 → 0.778 |
| 30 | 0.227 → 0.223 | 0.555 → 0.572 | 0.391 → 0.407 | 0.737 → 0.810 |

- **The development results hold on unseen data.** On July the frozen model removes 45 %, 51 %
  and 57 % of the baseline's squared error at H = 5, 15 and 30, the same as or slightly more
  than on the development months. The Diebold-Mariano tests reject equal accuracy with the
  baseline at every horizon (p < 0.001 after the Holm correction).
- **Fair comparison.** On the rows where the baseline is observed, R² is 0.45, 0.41 and 0.41;
  the higher headline values at H = 15 and 30 come partly from rows where the baseline falls
  back to a training mean (11 % and 17 % of July rows).
- **Ranking and level.** Inside each asset the rank correlation between forecast and realized
  volatility is 0.66, 0.78 and 0.84 (baseline 0.47, 0.60, 0.63). The variance forecasts remain
  too low on average (realised over forecast variance 1.35, 1.14, 1.07).
- **Time of day.** As in development, the gain is largest in the first half-hour (R² 0.61,
  0.77, 0.81), where the baseline has the least history. In the rest of the day R² is 0.41 to
  0.48 at H = 5 except 13:30 (0.30), and 0.31 to 0.63 at H = 30.
- **Market regime.** The gain is present in calm, middle and turbulent markets: R² 0.43 to 0.45
  at H = 5, 0.46 to 0.52 at H = 15, 0.52 to 0.60 at H = 30, largest when the market is turbulent.
- **Assets.** For the 15 assets with enough rows R² is 0.43 to 0.51 at H = 5 and 0.42 to 0.67
  at H = 30, each interval clear of zero. USX (0.26) and TGP (0.31) are weaker at H = 5 on a
  few hundred rows; at H = 15 USX has 124 rows and an interval that includes zero, TGP 17 rows;
  at H = 30 USX has 12 rows and TGP none. These cells are shown, not interpreted.
- **Uneven coverage of July.** The files of the assets end on different dates: AMZN, NET, TSLA
  and USX on 13 July, NVDA on 15 July, BA, GS, NIO, UAL and ZNGA on 23 July, NKE on 26 July,
  the others on 29 or 30 July. Pooled July scores therefore weight the assets unequally; the
  by-asset table is the guard against that.

**Classification, July 2021.** Thresholds are each asset's 90th and 99th percentiles of the
training rows (January to June). Probabilities use the one-variable map fitted on the four
development folds.

| H | prevalence | PR-AUC baseline → frozen | recall at 10 % alerts baseline → frozen | precision of the alerts, frozen | recall among extreme (99th pct) intervals baseline → frozen | Brier skill frozen | calibration error (ECE) frozen |
|---|---|---|---|---|---|---|---|
| 5 | 6.3 % | 0.319 → 0.546 | 0.469 → 0.687 | 0.430 | 0.425 → 0.926 | 0.348 | 0.004 |
| 15 | 5.9 % | 0.274 → 0.614 | 0.431 → 0.778 | 0.456 | 0.217 → 0.869 | 0.416 | 0.003 |
| 30 | 5.4 % | 0.198 → 0.615 | 0.293 → 0.810 | 0.436 | 0.098 → 0.717 | 0.424 | 0.005 |

- With alerts on 10 % of intervals the frozen model catches 69 %, 78 % and 81 % of the
  top-decile intervals (baseline 47 %, 43 %, 29 %), and more than four alerts in ten are right
  where 5 to 6 % of intervals are positive.
- **Extreme intervals.** 93 % and 87 % of the extreme intervals are inside the alerts at H = 5
  and 15, and 72 % at H = 30 (173 extreme intervals in July at that horizon).
- **Calibration is good on July.** The stated probabilities match the observed frequencies
  (calibration error 0.003 to 0.005; the highest group forecasts 0.43, 0.46, 0.45 and observes
  0.43, 0.46, 0.44; calibration slope 0.99, 0.93, 0.91). The map fitted on all four development
  folds no longer overstates risk as the fold-by-fold maps did in section 5.
- **Where the alerts work.** High-volatility intervals concentrate at the open (33 to 40 % of
  first-half-hour intervals, 91 % of them caught) and in turbulent markets (recall 0.70 to
  0.83); in calm markets they are rare (1 to 2 %) and recall is lower (0.43 to 0.68).

**Answer to the four expected findings (assignment, section 8).**

1. *Do boosted trees materially outperform the baseline and the linear models?* Against the
   baseline, yes: about half of its squared error is removed, on development and on July.
   Against ridge, only slightly: 3 to 6 % of squared error on development (section 5).
2. *Do quote variables add to trade data?* A little (validation owner's study,
   `results/models/quotes-summary.csv`, development folds): removing the quote variables costs
   0.0008, 0.0025 and 0.0028 RMSE at H = 5, 15, 30, within about one and a half standard errors
   of zero.
3. *Does a pooled model beat per-asset models?* Yes (validation owner's study,
   `results/models/table-h*.md`, `results/validation/loao-table-xgboost.md`): pooled XGBoost
   0.485 / 0.269 / 0.229 against one model per asset 0.495 / 0.292 / 0.258 (RMSE, development);
   a model fitted on 16 assets and scored on the 17th gives 0.493 / 0.283 / 0.245.
4. *How does accuracy change across assets, horizons and times of day?* The gain over the
   baseline grows with the horizon (0.45, 0.51, 0.57 on July); it is similar across liquid
   assets and unreliable for the two thinly traded ones (TGP, USX); the first half-hour is the
   hardest period in absolute error and the one where the baseline is weakest.

## 7. How to reproduce

```
python -m intraday_vol.evaluation.run_light           # baseline and HAR-RV forecasts, 15 s
python -m intraday_vol.evaluation.report light        # results/evaluation/light/
python -m intraday_vol.extras.run_tracks har_table    # then: ... run_tracks run (9 to 12 min)
python -m intraday_vol.evaluation.check_stage04       # the forecasts equal results/models/fold-metrics.csv
python -m intraday_vol.evaluation.run_classifiers     # dedicated classifiers, 24 fits (2 min)
python -m intraday_vol.evaluation.report stage04      # results/evaluation/stage04/
python -m intraday_vol.evaluation.report final        # results/evaluation/final/, needs results/final/
```

The final period was run once (`results/final/LOCK.json`, `results/final/metrics.csv`) and must
not be run again. Its row-level forecasts (`results/final/predictions_h*.parquet`, outside Git
like every parquet file) are needed by `report final`; the evaluation owner holds them.

## References

Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies.
*Journal of Econometrics*, 160(1), 246–256. — Corsi, F. (2009). A simple approximate long-memory
model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174–196. — Diebold,
F. X., and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic
Statistics*, 13(3), 253–263. — Davis, J., and Goadrich, M. (2006). The relationship between
precision-recall and ROC curves. *ICML*. — Brier, G. W. (1950). Verification of forecasts
expressed in terms of probability. *Monthly Weather Review*, 78(1), 1–3.
