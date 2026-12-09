# Stage 03: leave-one-asset-out (PDF §6)

**Done.** For each fold (March to June), horizon and asset, the frozen pipeline (XGBoost, pooled, all
features) is fitted on the other 16 assets and scores the held-out asset on stage 02's rows (D-022).
Medians, scaling, tuning and early stopping use those 16 only; `xa_*` features are recomputed without
the held-out asset. A test changes its earlier rows and finds its forecasts unchanged. Ridge also ran.
July not read.

**Results** (RMSE on log RV; `03-loao-table-xgboost.md`, `03-fig-loao-xgboost.png`)

| H | baseline | per-asset | pooled, asset seen | LOAO |
|---|---|---|---|---|
| 5 | 0.656 | 0.4955 | 0.4849 | 0.4935 |
| 15 | 0.375 | 0.2917 | 0.2689 | 0.2833 |
| 30 | 0.340 | 0.2577 | 0.2287 | 0.2446 |

LOAO beats the baseline for every asset, and the per-asset model for 12 of 17, 12 of 17, 10 of 16
assets (day-block bootstrap: CI excludes 0 at H = 15, 30; touches 0 at H = 5). It loses to the seen
pooled fit. Ridge reverses it: LOAO is worse than per-asset ridge. Marked †: TGP, USX.

**Finding 3.** A pooled XGBoost that never saw an asset beats the baseline for all of them, and
that asset's own XGBoost at 15 and 30 minutes, so patterns transfer across assets. The pooled model
that has the asset's own past is clearly better still (UBS, AMZN, NKE lose most without it), so
pooling helps through other assets and own history. For ridge the own-asset model stays better.

**Decisions.** D-022, D-023. **Limits.** Development months, model chosen on these folds;
overlapping windows, four folds; per-asset XGBoost may be weak from short histories (not tested);
72 % of LOAO fits chose stage 02's pooled parameters; no QLIKE; Ridge took 20 minutes, twice my
estimate.
