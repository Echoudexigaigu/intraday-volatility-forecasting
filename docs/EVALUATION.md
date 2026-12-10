# Evaluation (assignment section 7)

Author: Willard. The code for this section is in `src/intraday_vol/evaluation/` and the tables and figures are in `results/evaluation/`.

This section first explains the metrics, since the assignment asks us to research several of them. It then reports results on the four development folds (March to June 2021) and on the July test set, which was run a single time after the models were frozen.

## What is being scored

For each asset and each minute where the next H minutes lie fully inside the trading session, the model forecasts y = log(RV + 1e-6), with H = 5, 15 and 30 minutes. We score the same rows that the validation protocol scores (section 6), so the numbers below can be compared directly with the model-selection tables.

Every model is compared with two references. The first is the historical-volatility baseline from the assignment, which predicts that the next H minutes will be as volatile as the last H minutes. The second is HAR-RV (Corsi, 2009), a linear model on past volatilities over several windows. It is a standard benchmark in the volatility literature and we included it because the baseline turned out to be fairly easy to beat.

One detail about the baseline affects how the results should be read. Right after the open there are not yet H minutes of history in the session, so the baseline has nothing to predict with. On those rows it falls back to the asset's average log volatility over the training period. This happens on 5%, 9% and 14% of development rows at H = 5, 15 and 30.

## Regression metrics

**MAE and RMSE.** Both are computed on log volatility. Because of the log, an error can be read as a ratio: an MAE of 0.33 means the forecast is typically off by a factor of exp(0.33), which is about 1.4. RMSE squares the errors before averaging, so large misses count more. RMSE is the metric the models were selected on.

**Out-of-sample R² relative to the baseline.** This is 1 − MSE(model) / MSE(baseline), the fraction of the baseline's squared error that the model removes. Zero means the model is no better than the baseline and a negative value means it is worse. Because the baseline is weak on the rows where it falls back to an average, we report R² twice: on all scored rows, and only on the rows where the baseline has an actual forecast.

**QLIKE.** QLIKE is a loss function made for volatility forecasts (Patton, 2011). If h is the forecast variance, the loss for one interval is log(h) + RV²/h, which is the negative log-likelihood of a normal distribution up to a constant. It is widely used because realized volatility is only a noisy measurement of the true volatility, and Patton shows that QLIKE still ranks competing forecasts correctly in that situation. QLIKE is also asymmetric. Predicting half of the true variance costs about 0.31, while predicting double costs about 0.19, so underestimating risk is penalized more. The raw value depends on the level of volatility and has no natural zero, so we report the difference from the loss of a perfect forecast. Zero is perfect and lower is better.

**Rank correlation.** We use Spearman's rank correlation between forecast and realized volatility. It only looks at ordering, so a value of 1 means the model sorts the intervals from calm to volatile perfectly even if the levels are off. That is the relevant question for position sizing or scheduling trades. If all assets are pooled, the correlation is inflated because some stocks are simply more volatile than others, so we compute it within each asset and average over assets.

**Uncertainty.** Windows that start one minute apart share almost all of their returns, so the rows are far from independent. To get confidence intervals we resample whole trading days (a block bootstrap by day). To test whether one model beats another we use a Diebold-Mariano test (Diebold and Mariano, 1995) on the daily difference in squared error, with a Holm correction because we run several comparisons.

## Classification metrics

The secondary task is to flag, ahead of time, the intervals whose realized volatility will be in the top decile. We define "top decile" per asset, as RV above that asset's 90th percentile in the training data. The score used to rank intervals is simply the regression forecast.

**Precision-recall AUC.** Precision is the fraction of alerts that were correct. Recall is the fraction of high-volatility intervals that received an alert. Lowering the alert threshold raises recall and lowers precision, and the precision-recall curve traces that trade-off. PR-AUC is the area under the curve. A model with no skill gets a PR-AUC equal to the share of positives, so the number has to be read against that share. We use PR-AUC and not ROC-AUC because positives are rare here, and ROC-AUC gives a lot of credit for correctly ignoring the many quiet intervals (Davis and Goadrich, 2006).

**Recall among the highest-volatility intervals.** We fix an alert budget: the 10% of intervals with the highest forecast in each period. Recall at that budget is the share of top-decile intervals that were flagged. A fixed budget is easier to compare across horizons and months than a probability cutoff, and a cutoff like 0.5 would almost never fire when only about 6% of intervals are positive. We also report the same recall for the most extreme intervals, those above the asset's 99th percentile.

**Calibration.** A forecast probability is calibrated if it means what it says: among intervals given a 20% chance, about 20% should turn out to be high. To get probabilities we fit a one-variable logistic regression from the forecast (its distance to the threshold, in logs) to the outcome, using only earlier data. We show calibration with a reliability curve, which plots forecast probability against observed frequency in ten equal-sized groups. We summarize it with the expected calibration error (the average gap between the two), the Brier skill score (Brier, 1950; the improvement in squared probability error over always answering 10%), and the slope of a logistic regression of the outcome on the forecast, where 1 is ideal.

## Market-volatility regime

The assignment asks for results by market-volatility regime "as represented by the 17 assets". We wanted a regime that is known at the time of the forecast. Splitting on the realized volatility of the interval being forecast would condition each score on the outcome itself.

For each asset and minute we take the log volatility of the previous 30 minutes of the same session. We standardize it by asset and half-hour of the day using training data, so that "high" means high for that stock at that time of day. Otherwise every open would be classified as high and the regime would just repeat the time-of-day breakdown. Averaging the standardized values over the assets gives one market index per minute, and we split the scored minutes into three equal groups: calm, middle and turbulent. The first five minutes of each session have too little history to classify and are reported separately.

## Results on the development folds

The forecasts for this part were regenerated with the validation owner's script (`python -m intraday_vol.extras.run_tracks run`). For the baseline, ridge and XGBoost they reproduce his committed RMSE in every fold and horizon (`results/evaluation/stage04/reproduction.csv`). "Chosen model" below is the configuration frozen before July: pooled XGBoost at H = 5, and the average of pooled ridge and pooled XGBoost at H = 15 and 30.

Table 1. RMSE of log volatility, four development folds pooled (86 trading days).

| H | Scored rows | Baseline | HAR-RV | Ridge | XGBoost | Chosen model |
|---|---|---|---|---|---|---|
| 5 | 446,870 | 0.656 | 0.540 | 0.492 | 0.485 | 0.485 |
| 15 | 407,090 | 0.375 | 0.340 | 0.275 | 0.269 | 0.268 |
| 30 | 370,622 | 0.340 | 0.294 | 0.235 | 0.229 | 0.227 |

Table 2. Chosen model on the development folds. Brackets are 95% intervals from the day bootstrap.

| H | MAE | R² vs baseline | R², baseline available | QLIKE excess (baseline) | QLIKE excess (model) | Rank corr. (baseline) | Rank corr. (model) |
|---|---|---|---|---|---|---|---|
| 5 | 0.330 | 0.454 [0.448, 0.460] | 0.450 | 0.902 | 0.373 | 0.498 | 0.681 |
| 15 | 0.207 | 0.491 [0.477, 0.505] | 0.384 | 0.364 | 0.166 | 0.608 | 0.801 |
| 30 | 0.173 | 0.555 [0.529, 0.579] | 0.391 | 0.296 | 0.121 | 0.614 | 0.826 |

The chosen model beats both references at every horizon and in each of the four folds, where R² ranges from 0.44 to 0.64. The differences from the baseline and from HAR-RV are significant (Diebold-Mariano, p < 0.001 after the Holm correction).

XGBoost is better than ridge, but not by much. It removes 2.7%, 4.5% and 5.5% of ridge's squared error at H = 5, 15 and 30. These differences are statistically significant, but they are small next to the 44 to 55% that either model removes from the baseline. Averaging ridge and XGBoost improves on XGBoost alone by 0.9% at H = 15 and 1.6% at H = 30, which is real but marginal.

The headline R² at the two longer horizons needs a caveat. When we keep only the rows where the baseline has a forecast, R² drops from 0.49 to 0.38 at H = 15 and from 0.56 to 0.39 at H = 30. Part of the apparent gain comes from the open, where the baseline falls back to an average. This also shows up in the time-of-day breakdown. The first half-hour has by far the highest R² (0.59, 0.77 and 0.84), and it is exactly where the baseline is available least often (82%, 49% and 0% of rows).

Across market regimes the gain is stable: R² is between 0.43 and 0.45 at H = 5, between 0.43 and 0.50 at H = 15 and between 0.48 and 0.58 at H = 30, with the largest values in turbulent markets at the longer horizons. Across assets, R² at H = 5 is between 0.41 and 0.48 for 16 of the 17 stocks (USX is at 0.35). Two stocks trade too thinly to be evaluated at long horizons. TGP has no scored row at H = 30 and only 145 at H = 15, and USX has 151 at H = 30.

The level of the forecasts is a little low. Realized variance is on average 1.34, 1.15 and 1.09 times the forecast variance. This is expected: the model predicts the log, and exponentiating a log forecast gives something closer to a median than a mean. It affects QLIKE but not the other metrics.

Table 3. Flagging top-decile intervals on the development folds (average of the four folds).

| H | Share positive | PR-AUC (baseline) | PR-AUC (model) | Recall at 10% alerts (baseline) | Recall at 10% alerts (model) | Precision (model) | Recall, extreme intervals (model) |
|---|---|---|---|---|---|---|---|
| 5 | 6.9% | 0.317 | 0.526 | 0.448 | 0.681 | 0.404 | 0.874 |
| 15 | 6.6% | 0.289 | 0.594 | 0.373 | 0.744 | 0.410 | 0.842 |
| 30 | 6.5% | 0.214 | 0.590 | 0.234 | 0.737 | 0.391 | 0.879 |

With alerts on 10% of intervals the model catches about 70% of the high-volatility intervals and more than 84% of the extreme ones, and roughly four alerts in ten are correct. The baseline catches between 23% and 45%.

The share of positives is not 10%, and it moves a lot between folds. The threshold comes from the training window, which for the first fold is January and February 2021, an unusually volatile period. As a result 16 to 18% of March intervals count as high, against 2 to 6% from April to June. PR-AUC moves with that share (0.68 to 0.84 in March, 0.45 to 0.60 afterwards), which is why we rely on recall at a fixed alert rate to compare periods.

We also trained two dedicated classifiers on the same 136 predictors, a logistic regression and an XGBoost classifier, to see if predicting the label directly would work better than ranking by the regression forecast. It did not (Table 4). PR-AUC is lower for both classifiers at every horizon and recall at 10% alerts is the same to within 0.01, so we use one model for both tasks.

Table 4. Dedicated classifiers against the regression forecast (development folds).

| H | PR-AUC, logistic | PR-AUC, XGBoost classifier | PR-AUC, regression forecast | Recall at 10%, XGBoost classifier | Recall at 10%, regression forecast |
|---|---|---|---|---|---|
| 5 | 0.465 | 0.507 | 0.526 | 0.673 | 0.681 |
| 15 | 0.528 | 0.572 | 0.594 | 0.744 | 0.744 |
| 30 | 0.513 | 0.561 | 0.590 | 0.745 | 0.737 |

## Results on the July test set

The frozen models were refit on all data before July and scored once on July 2021, using the final-run script at the frozen commit `34333e8` (now `python -m intraday_vol.validation.final --final-test`). The run writes `results/final/LOCK.json` and refuses to run a second time. Nothing was changed after seeing the results. Before running it we also checked the predictors for look-ahead: we rebuilt the feature table from data truncated at three different points in time and confirmed that every feature value for earlier minutes was identical to the value computed from the full data.

Table 5. July 2021, 21 trading days.

| H | Scored rows | RMSE (baseline) | RMSE (model) | MAE (model) | R² vs baseline | R², baseline available | Rank corr. (model) |
|---|---|---|---|---|---|---|---|
| 5 | 82,371 | 0.690 | 0.511 | 0.335 | 0.453 [0.432, 0.471] | 0.451 | 0.656 |
| 15 | 73,350 | 0.385 | 0.269 | 0.208 | 0.512 [0.492, 0.530] | 0.407 | 0.777 |
| 30 | 65,119 | 0.341 | 0.223 | 0.172 | 0.572 [0.543, 0.597] | 0.407 | 0.840 |

Table 6. Chosen model, development folds compared with July.

| H | RMSE, development | RMSE, July | R², development | R², July | Recall at 10% alerts, development | Recall at 10% alerts, July |
|---|---|---|---|---|---|---|
| 5 | 0.485 | 0.511 | 0.454 | 0.453 | 0.681 | 0.687 |
| 15 | 0.268 | 0.269 | 0.491 | 0.512 | 0.744 | 0.778 |
| 30 | 0.227 | 0.223 | 0.555 | 0.572 | 0.737 | 0.810 |

The main result is that the development numbers carry over to data the models had never been tuned on. In July the model removes 45%, 51% and 57% of the baseline's squared error at the three horizons, which is the same as or slightly above the development folds. The difference from the baseline is significant at every horizon (p < 0.001). The QLIKE excess falls from 0.96 to 0.38 at H = 5, from 0.38 to 0.17 at H = 15 and from 0.29 to 0.12 at H = 30, and the within-asset rank correlation rises from 0.47, 0.60 and 0.63 for the baseline to 0.66, 0.78 and 0.84.

The same caveat applies as before. Restricted to rows where the baseline has a forecast, R² is 0.45, 0.41 and 0.41. In July the baseline falls back to an average on 6%, 11% and 17% of rows.

![Figure 1. R² against the baseline by asset, July 2021. Bars show 95% bootstrap intervals; hollow markers have fewer than five scored days.](../results/evaluation/final/fig-r2-by-asset.png)

By asset (Figure 1), the 15 stocks with enough data have R² between 0.43 and 0.51 at H = 5 and between 0.42 and 0.67 at H = 30, and all of their intervals exclude zero. USX and TGP are weaker at H = 5 (0.26 and 0.31, on a few hundred rows each) and cannot really be judged at longer horizons. At H = 15 USX has 124 rows and TGP 17, and at H = 30 USX has 12 and TGP none.

![Figure 2. RMSE by half-hour of the trading day, July 2021.](../results/evaluation/final/fig-error-by-time-of-day.png)

By time of day (Figure 2), the pattern from development repeats. The gain is largest in the first half-hour (R² of 0.61, 0.77 and 0.81) because the baseline is weakest there. For the rest of the day R² is between 0.41 and 0.48 at H = 5, apart from the 13:30 half-hour (0.30), and between 0.31 and 0.63 at H = 30. By market regime the model helps in all three groups: R² is 0.43 to 0.45 at H = 5, 0.46 to 0.52 at H = 15 and 0.52 to 0.60 at H = 30, and it is highest when markets are turbulent.

Table 7. Flagging top-decile intervals, July 2021.

| H | Share positive | PR-AUC (baseline) | PR-AUC (model) | Recall at 10% alerts (baseline) | Recall at 10% alerts (model) | Precision (model) | Recall, extreme intervals (model) |
|---|---|---|---|---|---|---|---|
| 5 | 6.3% | 0.319 | 0.546 | 0.469 | 0.687 | 0.430 | 0.926 |
| 15 | 5.9% | 0.274 | 0.614 | 0.431 | 0.778 | 0.456 | 0.869 |
| 30 | 5.4% | 0.198 | 0.615 | 0.293 | 0.810 | 0.436 | 0.717 |

For classification, alerts on 10% of intervals catch 69%, 78% and 81% of the top-decile intervals in July, compared with 47%, 43% and 29% for the baseline, and a bit more than four alerts in ten are correct (Table 7, Figure 3). Recall among the extreme intervals is 93% and 87% at H = 5 and 15. It is lower at H = 30 (72%), where there are only 173 extreme intervals in the month.

![Figure 3. Precision-recall curves for top-decile intervals, July 2021.](../results/evaluation/final/fig-precision-recall.png)

Most high-volatility intervals occur near the open. Between 33% and 40% of first-half-hour intervals are positive and 91% of those are caught, while in the afternoon about 1% are positive. Recall is also higher in turbulent markets (0.70 to 0.83) than in calm ones (0.43 to 0.68), where positives are rare.

![Figure 4. Reliability curves, July 2021.](../results/evaluation/final/fig-reliability.png)

The probabilities are well calibrated in July (Figure 4). The expected calibration error is between 0.003 and 0.005, and the group with the highest forecasts was given 43 to 46% on average and 43 to 46% of those intervals were in fact high. The calibration slope is 0.99, 0.93 and 0.91. This is better than what we saw fold by fold in development, where the mapping was fit on fewer and more volatile months and overstated the risk afterwards. For July it is fit on all four development folds. The Brier skill score is 0.35, 0.42 and 0.42.

## The four questions in section 8

1. Do boosted trees clearly outperform the baseline and the regularized linear models? Against the baseline, yes. About half of its squared error is removed, both in development and in July. Against ridge the gain is only 3 to 6% of squared error.
2. Do quote variables add value beyond trade data? Slightly. In the validation owner's study (`results/models/quotes-summary.csv`), dropping the quote features raises RMSE by 0.0008, 0.0025 and 0.0028 at H = 5, 15 and 30, which is within about one and a half standard errors of zero.
3. Does a pooled model outperform separately fitted models? Yes. Again from the validation owner's tables (in `results/models/` and `results/validation/`), pooled XGBoost has RMSE 0.485 / 0.269 / 0.229 against 0.495 / 0.292 / 0.258 for one model per asset. A model trained on 16 assets and tested on the 17th gets 0.493 / 0.283 / 0.245.
4. How does accuracy change across assets, horizons and times of day? The gain over the baseline grows with the horizon (0.45, 0.51 and 0.57 in July). It is similar across the liquid stocks and unreliable for the two thinly traded ones. The first half-hour has the largest errors in absolute terms and is also where the baseline is weakest.

## Limitations

The comparison with the baseline is generous at the open, so the R² computed on rows where the baseline is available (0.45, 0.41 and 0.41 in July) is the more conservative number. TGP and USX cannot be evaluated at H = 15 and 30. The July files do not end on the same date for every asset: AMZN, NET, TSLA and USX stop on July 13, NVDA on July 15, BA, GS, NIO, UAL and ZNGA on July 23 and NKE on July 26, so the pooled July numbers weight the assets unequally. The variance forecasts are somewhat low on average (ratio 1.35, 1.14 and 1.07 in July). Finally, the test set is a single month and all of the data is from 2021.

## Reproducing the results

```
python -m intraday_vol.evaluation.run_light           # baseline and HAR-RV forecasts (15 s)
python -m intraday_vol.evaluation.report light        # pipeline check on the two references
python -m intraday_vol.extras.run_tracks har_table    # then "run_tracks run" (about 10 min)
python -m intraday_vol.evaluation.check_stage04       # forecasts match the committed RMSE
python -m intraday_vol.evaluation.run_classifiers     # dedicated classifiers (about 2 min)
python -m intraday_vol.evaluation.report stage04      # development tables and figures
python -m intraday_vol.evaluation.report final        # July tables and figures
```

The July run has already been made and must not be repeated. `report final` needs the row-level July forecasts (`results/final/predictions_h*.parquet`), which, like the other parquet files, are not in Git.

## References

Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1–3.

Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174–196.

Davis, J., and Goadrich, M. (2006). The relationship between precision-recall and ROC curves. *ICML*.

Diebold, F. X., and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.

Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256.
