# Validation (section for the team report)

All scores are on the development months (January to June 2021); July was not read for any decision.
Errors are RMSE on log realized volatility (lower is better), averaged over the four folds unless
stated. The last table traces each number to a committed file; the README has the regenerating commands.

## 1. Why random splits fail here

The target at minute t is the realized volatility of the next H minutes (H = 5, 15, 30). The target
of the next minute covers almost the same window: it shares H − 1 of its H one-minute returns,
that is 80 %, 93 % and 97 % of the window at H = 5, 15, 30. The features are trailing windows that
overlap in the same way. With a random split, a scored row would have
neighbours in the training set whose answer is nearly its own, and the score would look better than
any forecast made at time t could be. `intraday_project.pdf` §6 forbids it for this reason. I did not measure that
optimism: the argument is arithmetic, and no random-split score is reported.

## 2. Folds, gap and inner split

The protocol is one module, `validation_part/protocol.py`; every later experiment imports it.

| Fold | Training | Scored | Training rows (H = 15) | Scored rows (H = 15) |
|---|---|---|---:|---:|
| 1 | January to February | March | 148,022 | 108,601 |
| 2 | January to March | April | 256,623 | 99,235 |
| 3 | January to April | May | 355,858 | 99,735 |
| 4 | January to May | June | 455,593 | 104,143 |
| Final | January to June | July | locked | locked |

- **Expanding windows**, scored one month at a time, never shuffled.
- **Gap.** A training row is used only if its target window ends before the scored period starts
  (t + H < start): the training label never overlaps the scored period. The nearest training label
  ends at least 17.5 hours before the first scored origin, far above H. An audit on the real build finds no window that leaves its session or skips
  a minute, and no violation, at all three horizons. No embargo is needed, because all training data
  precede the scored period.
- **Fitted on the training part of each fold only:** scaling, imputation, feature selection,
  hyperparameter tuning, early stopping, calibration. Tuning uses an inner split, the last 20 % of
  the training trading days, with the cut computed once per fold and shared by all assets.

## 3. Nested selection and its measured effect

The feature lists in the repository were chosen by keeping a feature that the lasso keeps in 3 of
the 4 folds. Later folds' selection steps had already seen March to May, which fold 1 scores, so it
is not nested. I re-ran the same lasso and forest steps inside each fold's training rows (**nested
selection**) and compared both lists on the same folds, pooled models, three model types, three
horizons (9 cells). The difference in RMSE is at most 0.5 % in either direction; the repository
lists are better in 3 cells and worse in 6, with no larger gap in the early folds. **No inflation is
detectable at this sample size.** The frozen models use all features, which beat the
nested lists (0.2690 against 0.2721 for XGBoost at H = 15), so they do not depend on selection.

## 4. Label coverage

A target needs a trade at the origin and at every one of the next H minutes: this holds exactly for
all 17 assets and horizons. The rule is one reading of the assignment, which does not say what the
price is in a minute without a trade. For a liquid asset it costs a few percent of minutes (TSLA: 8 %
at H = 30); for thinly traded ones it removes most of the data.

| Asset | Minutes with a trade | Minutes with a label, H = 30 |
|---|---:|---:|
| TSLA | 1.000 | 0.923 |
| UBS | 0.944 | 0.339 |
| ABR | 0.935 | 0.288 |
| ASML | 0.880 | 0.230 |
| USX | 0.543 | 0.008 |
| TGP | 0.381 | 0.000 |

TGP and USX are scored on 1,003 and 3,267 rows at H = 5 (against about 33,000 for the liquid assets),
and TGP is not scored at H = 30. Their scores carry a † in the leave-one-asset-out table. A label
also depends on future trades, which a forecaster at t cannot know (not measured). Proposal P4 asks
the preprocessing owner to decide what the price is in a quiet minute.

## 5. Model comparison and frozen choices

Selection rule, written before any result (D-016): the candidate with the lowest mean fold RMSE that
beats the baseline in at least 3 of 4 folds; a candidate within one standard error of the best (across
folds) is tied and the simpler one wins.

| Model | H = 5 | H = 15 | H = 30 |
|---|---:|---:|---:|
| Historical volatility (baseline) | 0.656 | 0.375 | 0.339 |
| HAR-RV, pooled | 0.540 | 0.340 | 0.294 |
| XGBoost, one model per asset | 0.495 | 0.292 | 0.258 |
| XGBoost, pooled with asset identifier | 0.487 | 0.274 | 0.236 |
| Ridge, pooled | 0.491 | 0.275 | 0.235 |
| XGBoost, pooled, all features | **0.485** | 0.269 | 0.229 |
| Mean of ridge and XGBoost, pooled | 0.485 | **0.268** | **0.227** |
| R² against the baseline, frozen model, all rows | 0.45 | 0.49 | 0.55 |
| R² against the baseline, rows where the baseline is observed | 0.45 | 0.38 | 0.39 |

- **Frozen:** XGBoost, pooled, all features at H = 5; the mean of the pooled ridge and the pooled
  XGBoost at H = 15 and 30. Zero-RV rows are dropped from training and the scoring epsilon is 10⁻⁶.
  Every frozen model beats the baseline in 4 of 4 folds.
- XGBoost against the baseline: relative MSE −45 %, −49 %, −55 % (day-block 95 % intervals exclude
  zero); against HAR-RV: −19 %, −37 %, −39 %. The ensemble is better than XGBoost alone by 0.9 % of
  MSE at H = 15 and 1.6 % at H = 30; at H = 15 this is borderline (better in 2 of 4 folds, adjusted
  p = 0.027, 0.054 with more lags).
- **The baseline is flattered.** It has no forecast on 5 %, 9 % and 14 % of rows (H = 5, 15, 30)
  and uses the asset's training mean there. Where it is observed, R² is 0.45, 0.38, 0.39 and the
  frozen model still wins on RMSE (0.477 against 0.642, 0.265 against 0.338, 0.225 against 0.289).
  The MSE reductions above use all rows.
- QLIKE, rank correlation and MAE are in the per-fold tables (`reports/02-table-h*.md`); rank
  correlation at H = 5 is 0.78 for the frozen XGBoost against 0.63 for the baseline.
- The reported minimum is over 21 candidates, so a little optimistic; the frozen files fix
  procedure and settings, not fitted parameters.

## 6. Leave-one-asset-out

For each fold, horizon and asset, the frozen XGBoost is fitted on the other 16 assets and scores
the held-out one; everything fitted (medians, scaling, tuning, the cross-asset features) uses
those 16 only.

| H | Baseline | Own asset only | Pooled, asset seen | Leave-one-asset-out |
|---|---:|---:|---:|---:|
| 5 | 0.656 | 0.495 | 0.485 | 0.493 |
| 15 | 0.375 | 0.292 | 0.269 | 0.283 |
| 30 | 0.340 | 0.258 | 0.229 | 0.245 |

A model that never saw an asset beats the baseline for every asset, and beats that asset's own model
for 12 of 17, 12 of 17 and 10 of 16 assets. The patterns therefore largely transfer. Having the
asset's own history in the pooled fit is better still. UBS and AMZN do not transfer: at H = 5 their
own model beats the leave-one-asset-out fit in all four folds. For ridge the own-asset model stays better. (Baselines here pool rows, section 5 averages folds.)

## 7. Limits

- Four folds and development months only; the final July run is the one untouched test and has not
  been run.
- "No detectable inflation" is not "none": nested selection is one fit per fold, noisier than a consensus.
- Overlapping windows are dependent: row counts are not effective sample sizes.
- The selection rule is a convention; its one-standard-error tie rule is rough with four folds.
- The H = 5 error depends on the scoring epsilon: the same fitted models score 0.588 with the models
  owner's 10⁻⁸ and 0.485 with 10⁻⁶; 588 zero-volatility rows (0.13 %) carry about half the squared
  error (proposal M8). H = 15 and 30 are unaffected.
- Feature causality is not tested here; QLIKE and short-history assets are lightly examined.

## Where each number comes from

| Section | Numbers | File | Log |
|---|---|---|---|
| 2 | fold rows, gap, audit | `reports/01-protocol-folds.csv`, `01-protocol.md` | X-018 |
| 3 | nested against consensus | `reports/02-inflation-summary.csv`, `02-ranking.csv` | X-030 |
| 4 | label coverage, row counts | `reports/01-label-coverage.csv`, `03-loao-table-xgboost.md` | X-019, X-036 |
| 5 | model table, R², rank correlation | `reports/02-ranking.csv`, `02-fold-metrics.csv`, `04-table-h*.md`, `04-selection.csv` | X-029, X-042 |
| 5 | baseline fall-back, R² on observed rows | `reports/06-baseline-support.csv` | X-058 |
| 5 | relative MSE, Holm | `reports/04-track3-significance.csv` | X-043 |
| 5 | quotes | `reports/02-quotes-summary.csv` | X-031 |
| 6 | leave-one-asset-out | `reports/03-loao-summary-xgboost.csv` | X-034, X-036 |
| 7 | 0.588 and 0.485 | `reports/04-reconcile.csv` | X-039 |
