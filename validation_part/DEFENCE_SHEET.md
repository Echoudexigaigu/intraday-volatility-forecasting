# Defence sheet: validation (two pages, for me)

Headline: the frozen model forecasts log volatility with an error of 0.485 / 0.268 / 0.227 (H = 5 / 15 / 30)
against 0.656 / 0.375 / 0.339 for "volatility of the last H minutes" (the baseline has no forecast on 5, 9, 14 % of rows
and uses the training mean there: R² is 0.45 / 0.38 / 0.39 where it is observed, 0.45 / 0.49 / 0.55 on all rows). No month after June was used.

## A. Each choice, its reason, the alternative I rejected

| Choice | Why | Rejected |
|---|---|---|
| Expanding windows, March to June, scored one month at a time | The assignment's Table 1; time order is respected | Random split (neighbouring minutes share 80 to 97 % of their window) |
| A training row counts only if its window ends before the scored month (t + H < start) | Stricter: no training label overlaps the scored period | A gap of H minutes between the last origin and the first scored one (lets one window overlap) |
| No embargo | All training data come before the scored month | Embargo (it protects data that follow a scored block; there are none) |
| Inner split = last 20 % of the training days, one cut per fold | Every model already tunes this way; it scales with history | Last calendar month: in fold 1 it holds out 88k of 148k rows |
| Feature selection redone inside each fold | The team's "kept in 3 of 4 folds" lists use later months | Consensus lists as candidates. Measured: at most 0.5 % of RMSE, both signs |
| Selection rule written before any result (lowest fold RMSE; one-standard-error ties go to the simpler model) | Stops me tuning the rule after seeing numbers | Ranking by QLIKE; "best" picked by eye |
| Drop zero-volatility rows from training, epsilon 10⁻⁶ in the log | Their log target is −18 (an artefact) | Keep them at 10⁻⁸ (the team's default): 0.001 of RMSE worse |
| Frozen: XGBoost pooled, all features (H = 5); mean of ridge and XGBoost (H = 15, 30) | Won the rule in 4 of 4 folds against the baseline | One model per asset; pooled with asset identifier (both worse) |
| Leave-one-asset-out recomputes the cross-asset features and retunes on 16 assets | Otherwise the held-out asset leaks into the others' rows | Re-using stage-02 parameters; one train/test split |
| Day-block bootstrap and Diebold-Mariano test | Minutes of one day are dependent | A bootstrap over rows (ignores the dependence) |
| Strict labels kept, count shown, change proposed (P4) | The labelling belongs to the preprocessing owner | Silently filling quiet minutes |

## B. Ten questions for the professor

1. **Why not split at random?** A minute's target shares 80 to 97 % of its window with the next minute's, so
   a random split lets the test rows' answers sit in training. I argued this; I did not measure it.
2. **What is the gap and why?** No training label may overlap the scored month. Here the gap is at least
   17.5 hours (overnight), far more than H, because sessions end at 16:00.
3. **Why expanding and not rolling windows?** The assignment prescribes it; more history each fold. A
   rolling window was not tested.
4. **Where could leakage still hide?** The team's feature lists use later months (measured small); the
   features' causality is not tested by me; the 21 candidates make the best score a little optimistic.
5. **How did you choose without looking at July?** A rule written first, applied to the March to June
   folds, then frozen. July is run once, by the evaluation owner, with a lock file.
6. **Is the gain real?** Against the baseline and HAR yes (day-block intervals exclude zero, 4 of 4 folds), but the R²
   against the baseline is flattered where the baseline falls back to the training mean (see the headline).
   Ensemble against XGBoost is small: 0.9 % of MSE at H = 15 (borderline), 1.6 % at H = 30.
7. **Why a mean of two models at 15 and 30 but not at 5?** At H = 5 it ties, and the simpler wins. At 15 and 30
   the rule picks it, so I followed the rule instead of judging after the fact.
8. **What does leave-one-asset-out show?** A model that never saw an asset still beats the baseline for every
   asset and often its own model: patterns transfer. Seeing the asset's own past is better again.
9. **Why do TGP and USX have so few rows?** A label needs a trade in every one of the next H minutes; TGP trades
   in 38 % of minutes. That is the labelling rule, flagged in P4; I changed no code.
10. **Why 0.588 in the models owner's notebook and 0.485 in yours at H = 5?** Same models: his scoring epsilon
    10⁻⁸ makes 588 zero-volatility rows (0.13 %) carry about half the squared error. H = 15 and 30 agree.

## C. Definitions to master

- **Expanding window:** train on all history up to a date, score the next month, then add that month to
  training and move on. The training set only grows.
- **Gap (purge):** a buffer so that no training target window reaches into the scored period.
- **Nested cross-validation:** an outer loop gives the honest score; inside each outer training part an inner
  split picks features and settings. Mine is one inner time split (last 20 % of days), not several folds.
- **Leave-one-asset-out:** fit on 16 assets, score the 17th, repeat for all; tests transfer to unseen assets.
- **Out-of-sample R² against the baseline:** 1 − (squared error of the model) / (squared error of the
  historical-volatility baseline), on held-out data. 0 = no better than the baseline, negative = worse. It is
  not "share of variance explained".
- **QLIKE:** a loss on variance forecasts, log(forecast variance) + realized variance / forecast variance; lower is better.
  It punishes under-forecasts more than over-forecasts and is robust to noise in the realized value. Its level is
  meaningless (here it is negative); compare models only.
- **Rank correlation (Spearman):** correlation between the ordering of forecasts and of realized values; it
  ignores scale and outliers, so it says whether the model ranks calm and wild minutes correctly.

## D. Numbers to know

Folds March to June, 17 assets; frozen RMSE 0.485 / 0.268 / 0.227; R² against baseline 0.45 / 0.49 / 0.55;
XGBoost against baseline in MSE −45 / −49 / −55 %; leave-one-asset-out 0.493 / 0.283 / 0.245; HAR-RV 0.540 /
0.340 / 0.294; 21 candidates.
