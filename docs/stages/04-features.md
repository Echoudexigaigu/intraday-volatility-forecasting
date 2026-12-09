# Stage 4: feature engineering and selection (assignment section 4)

**Owner:** Can (features, selection; original text). The inner split and the development-rows-only
loading were changed by the submission restructuring (`docs/CHANGES_TO_TEAM_CODE.md`).

This stage builds the predictors described in Section 4 of the project
description and selects among them with methods from the course: forward
stepwise selection, the lasso, the elastic net, ridge regression and random
forests. It starts from the preprocessing build (see `docs/stages/02-data.md`)
and does not change any preprocessing code.

## Run it

From the repository root, after `python -m intraday_vol.data.build` has published a build:

~~~bash
python -m pytest -q tests/                  # includes the leakage tests in tests/test_features.py
python -m intraday_vol.features.run_selection   # features, selection, window experiment
~~~

`--stage build|select|windows` runs one stage. Then open `notebooks/03_feature_engineering.ipynb` to see the
results.

| Output | Contents |
|---|---|
| `data/features/builds/<build_id>/predictors_dev.parquet` | One row per asset and scheduled minute before the final period, 136 predictors (float32). Join to `features/targets.parquet` on `asset` and `timestamp`. Not in Git. |
| `data/features/builds/<build_id>/predictors_dev_groups.json` | Feature to group map. |
| `configs/selected_features.yaml` | Recommended feature lists per horizon: `linear` (ridge, lasso) and `tree` (XGBoost, forests). Consensus over the four folds, so scores of these lists on the development folds are optimistic (the model comparison selects inside each fold instead). |
| `configs/selected_features_calendar_month.yaml`, `results/feature_selection/legacy_calendar_month/` | The same outputs from the first version of the code (tuning held out the last calendar month). Kept because the leakage-inflation table of the validation part reads them. |
| `results/feature_selection/feature_list.csv` | Every predictor and its group. |
| `results/feature_selection/window_experiment.csv` | Rolling-window experiment, per window set, horizon, fold and model. |
| `results/feature_selection/fold_metrics.csv` | Validation-month accuracy of each selection method, per horizon and fold. |
| `results/feature_selection/fold_feature_scores.csv` | Per fold: ridge, lasso and elastic-net coefficients, forward-stepwise rank, random-forest importance. |
| `results/feature_selection/feature_summary.csv` | The four folds combined, the recommended sets, and VIFs. |
| `results/feature_selection/forward_heldout_curves.csv` | Forward stepwise: held-out error against the number of features. |
| `results/figures/fe_*.png` | Figures from notebook 03. |

To use the selected features in a model:

~~~python
from intraday_vol.features.build import feature_cache
X, groups = feature_cache(run_dir, cfg)   # development rows only
selected = yaml.safe_load((ROOT / "configs/selected_features.yaml").read_text())
cols = selected["horizons"][15]["tree"]          # or ["linear"]
data = X.merge(targets[["asset", "timestamp", "y_15"]], on=["asset", "timestamp"]).dropna(subset=["y_15"])
~~~

## Conventions

* **No look-ahead.** The value at minute t uses bars at or before t only. The
  target at t starts from the close of bar t (`src/intraday_vol/data/target.py`), so bar t
  itself is known. `tests/test_features.py` changes every input after a cutoff
  and checks that no feature at or before the cutoff moves.
* **Sessions.** Every rolling window stays inside the regular session
  (09:30-16:00). The first minute of a day has no one-minute return: the
  overnight move is not used.
* **Price.** The price at t is the last trade price in the session (previous
  tick). A minute without trades has a zero return.
* **Partial windows.** If fewer than w minutes have passed since the open, a
  w-minute feature uses the minutes available. Realized volatility is then
  rescaled by w / (minutes available) so it stays comparable with later in the day.
* **Missing trades mean zero activity.** The vendor writes a trade bar only when
  there are trades, so a scheduled minute without one counts as zero volume,
  value and ticks once the session has shown any record. Before the first record
  of a day (or on a day with no records, such as BA, GS and UAL on 3-4 June)
  activity stays missing.
* **Quotes.** Spreads use the validated `bid_close` / `ask_close` pair from
  preprocessing (carried at most 3 minutes, crossed pairs removed).
* **Logs.** Volatility, ranges and spreads are skewed, so they enter as
  `log(x + floor)`, with floor 1e-5 for return-based quantities and 1e-6 for the
  relative spread; activity enters as `log(1 + x)`.
* **Missing values** remain in the table. The selection code imputes the
  median of the training rows of each fold (XGBoost can take them as they are).

## The predictors

`k` runs over the windows in the project description, 1, 5, 15 and 30 minutes
(`features.windows`). `w` runs over the rolling windows chosen by the
experiment below, 5, 15, 30, 60, 120 and 240 minutes (`features.rolling_windows`). P is
the trade price, r the one-minute log return, A/B/M the ask, bid and midpoint,
S = (A - B) / M the relative spread.

### 4.1 Price and volatility (`price`, 29)

| Feature | Definition |
|---|---|
| `ret_k` | log(P_t / P_{t-k}), log return over the previous k minutes |
| `rv_k` | log realized volatility over the previous k minutes: log(sqrt(r_t² + ... + r_{t-k+1}²) + 1e-5). This is definition (2) of the project, looking backward instead of forward |
| `hl_range_1`, `hl_range_w` | rolling high-low range: log(max high / min low) over the window, then logged |
| `dist_high_w`, `dist_low_w` | distance from the recent high / low: log P_t - log(max high), log P_t - log(min low) |
| `vol_ratio_5_240`, `vol_ratio_15_240` | short/long volatility ratio per minute: log[(rv_5/√5) / (rv_240/√240)]; 0 means equal volatility |

### 4.2 Trading activity (`activity`, 34)

| Feature | Definition |
|---|---|
| `log_volume`, `log_value`, `log_ticks` | this minute's trade volume, dollar value and number of trades, log(1 + x) |
| `volume_ma_w`, `value_ma_w`, `ticks_ma_w` | log(1 + moving average over w minutes). A rolling total is the moving average times w, so after the log the two differ by a constant and only one is kept |
| `volume_accel_w` | volume acceleration: log(1 + volume_t) - log(1 + moving average over w) |
| `volume_tod_1`, `volume_tod_w` | volume relative to the asset's typical volume at this time of day: log volume (or its w-minute moving average) minus its average at the same minute over the previous 20 sessions (smoothed over ±2 minutes; needs 5 earlier sessions) |

### 4.3 Quotes and liquidity (`liquidity`, 46)

| Feature | Definition |
|---|---|
| `spread` | log(S_t + 1e-6) |
| `spread_chg_1`, `spread_chg_5` | change in the log spread over 1 and 5 minutes |
| `spread_mean_w`, `spread_std_w`, `spread_max_w` | rolling spread statistics over w minutes (logged) |
| `mid_ret_k` | midpoint log return log(M_t / M_{t-k}) |
| `imbalance_volume_1`, `imbalance_volume_w` | bid-versus-ask quoted volume over the window: (bid - ask) / (bid + ask), between -1 and 1 |
| `imbalance_ticks_1`, `imbalance_ticks_w` | the same for the number of quote updates |
| `quote_ticks_1`, `quote_ticks_w` | quote activity: log(1 + average bid + ask quote updates per minute) |

### 4.4 Calendar (`calendar`, 19) and cross-asset (`cross_asset`, 8)

| Feature | Definition |
|---|---|
| `minutes_since_open` | 0 at 09:30, 389 at 15:59 |
| `dow_mon` ... `dow_fri` | day-of-week indicators |
| `tod_0930` ... `tod_1530` | flexible time of day: one indicator per half hour, which can follow the U-shaped intraday volatility pattern |
| `xa_ret_k` | average `ret_k` of the other assets at the same minute |
| `xa_rv_k` | average `rv_k` of the other assets at the same minute |

The cross-asset averages leave the target asset out. Assets cover slightly
different dates, so each average uses the other assets with a value at that
minute (up to 16).

## Method

### Validation design

`intraday_vol.validation.folds` implements the expanding-window folds from
`configs/experiment.yaml`, with the same rules as the preprocessing notebook:

| Fold | Training origins | Validation month |
|---|---|---|
| 1 | target window ends before 1 March | March |
| 2 | ... before 1 April | April |
| 3 | ... before 1 May | May |
| 4 | ... before 1 June | June |

A training row's target window must end before the validation month starts
(t + H < start), so more than H minutes always separate training from
validation. The final period is never read here: the bars are loaded with a filter
that stops before 1 July.

### Selection inside each fold

All fitting uses the training months of the fold ("the right way to do
cross-validation"): median imputation, standardization, every penalty and the
number of forward steps. Hyperparameters are tuned on the **last 20 % of the
training trading days** (fit on the earlier days, score on those days, with the
purge gap inside the window), then the model is refitted on the whole training
window and scored once on the validation month. This is the one inner split of
the project, `intraday_vol.validation.folds.inner_split`; the first version of the
code held out the last calendar month, which in fold 1 left the assets that start on
1 February (ABR, ASML, NFLX, TGP, UBS) without any inner training row.

| Method | What it gives |
|---|---|
| Forward stepwise (least squares) | The order in which features enter; the number of steps is tuned |
| Lasso | A sparse set: features with nonzero coefficients; penalty tuned on a grid of 25 values |
| Elastic net | Lasso and ridge penalties mixed (l1 ratio 0.1, 0.5 or 0.9, tuned); keeps groups of correlated features together |
| Ridge | All features with shrunken coefficients; the benchmark for "no selection" |
| Random forest | Variable importance: decrease in RSS from splits on each feature, averaged over 100 trees (max_features = 1/3 of the features, min 50 rows per leaf, 50,000 rows per tree). Refitted on the features that carry 95% of the importance |

**One-standard-error rule.** With about 500,000 training rows, the held-out
error keeps falling very slowly as the penalty shrinks, so the minimum-error
lasso keeps almost every feature (99 of 108 in a trial with 60-minute windows). Penalties and the
number of forward steps are therefore chosen with the one-standard-error rule
(ISL §6.1.3): the sparsest candidate whose held-out error is within one standard
error of the best. Neighbouring minutes overlap heavily, so the standard error
comes from daily average errors (about 20 trading days), not individual rows.

### Recommended sets

Combining the four folds per horizon:

* **linear set**: features with a nonzero lasso coefficient in at least 3 of the 4 folds;
* **tree set**: the smallest set of features that carries 95% of the
  random-forest importance averaged over the folds.

### Target rows

Strict labels `y_H` are used. Windows with zero future realized volatility
(about 900 at H = 5, 1 at H = 15, none at H = 30, almost all in UBS, ZNGA, USX,
ABR and TGP) are dropped from selection. With epsilon = 1e-8 their target is
log(1e-8) = -18.4, ten units below every other value (the smallest nonzero RV
is 5.7e-6). Those 0.13% of rows would otherwise raise the H = 5 target variance
from 0.49 to 0.67 and dominate any squared-error criterion. This is a
target-definition question for the team (a larger epsilon, near the price-tick
level, would also fix it). Nothing else in the selection depends on it.

## Results

All numbers are validation-month averages over the four folds (March to
June). The July test was not used. `R² vs baseline` is the out-of-sample
R² relative to the historical-volatility baseline (past realized volatility
over the same horizon): 1 - MSE(model) / MSE(baseline).

### Rolling-window size

Ridge and random forest, mean validation RMSE of y_H (`window_experiment.csv`):

| Rolling windows (long window of the ratios) | H = 5 ridge / RF | H = 15 ridge / RF | H = 30 ridge / RF | Mean |
|---|---|---|---|---|
| 5/15/30 (long 30) | 0.4302 / 0.4240 | 0.2890 / 0.2851 | 0.2511 / 0.2484 | 0.3213 |
| 5/15/30/60 (long 60) | 0.4280 / 0.4224 | 0.2835 / 0.2827 | 0.2453 / 0.2458 | 0.3180 |
| 5/15/30/60/120 (long 120) | 0.4263 / 0.4221 | 0.2822 / 0.2819 | 0.2423 / 0.2447 | 0.3166 |
| 5/15/30/60/120/240 (long 240) | 0.4253 / 0.4215 | 0.2807 / 0.2807 | 0.2404 / 0.2425 | 0.3152 |

Longer windows help at every horizon and for both models. The 240-minute set
beats the 120-minute set in 23 of 24 fold × model × horizon comparisons, so it is
the setting in `configs/experiment.yaml`. The gain shrinks with each doubling
(about 1%, then 0.4%, then 0.5% of RMSE). 240 minutes is already most of the
390-minute session, so we stopped there.

### Accuracy of each selection method

`fold_metrics.csv`, mean over the four folds:

| Method | H = 5: features / RMSE / R² vs baseline | H = 15 | H = 30 |
|---|---|---|---|
| Baseline (past RV) | 1 / 0.586 / 0.000 | 1 / 0.357 / 0.000 | 1 / 0.323 / 0.000 |
| Ridge, all features | 136 / 0.425 / 0.474 | 136 / 0.281 / 0.381 | 136 / 0.240 / 0.445 |
| Lasso | 42 / 0.425 / 0.475 | 47 / 0.281 / 0.381 | 44 / 0.241 / 0.443 |
| Elastic net | 51 / 0.424 / 0.476 | 55 / 0.280 / 0.384 | 59 / 0.240 / 0.446 |
| Forward stepwise | 26 / 0.423 / 0.480 | 15 / 0.280 / 0.386 | 14 / 0.240 / 0.446 |
| Random forest, all features | 136 / 0.422 / 0.483 | 136 / 0.281 / 0.381 | 136 / 0.243 / 0.435 |
| Random forest, top 95% | 42 / 0.421 / 0.484 | 26 / 0.280 / 0.382 | 25 / 0.242 / 0.439 |

* Every method removes 38-48% of the baseline's squared error.
* Selection costs nothing. The lasso keeps about a third of the features
  with the same error as ridge on all 136. Forward stepwise, with 14-26
  features, is as good as or better than every other linear model at every horizon. The forest refitted on
  its top features is at least as good as the full forest.
* The fold-to-fold spread (notebook 03, `fe_selection_accuracy.png`) is
  larger than the differences between methods. These numbers are for choosing
  features; comparing models is the job of the modeling stage.

### Recommended feature sets (`configs/selected_features.yaml`)

The tables of this section are written by `python -m intraday_vol.features.report`
(`results/feature_selection/tables.md`). With the one inner split the linear sets
are a little larger at H = 15 and 30 than in the first version
(30 / 44 / 43 features became 36 / 37 / 35); the tree sets are identical, since the
forest does not tune on the inner split, and the accuracies move by at most 0.006 in R².

| Group (built) | Linear set H = 5 / 15 / 30 | Tree set H = 5 / 15 / 30 |
|---|---|---|
| price (29) | 14 / 15 / 13 | 16 / 12 / 11 |
| activity (34) | 3 / 4 / 6 | 7 / 7 / 8 |
| liquidity (46) | 9 / 8 / 9 | 15 / 8 / 7 |
| calendar (19) | 5 / 4 / 2 | 1 / 1 / 1 |
| cross_asset (8) | 5 / 6 / 5 | 4 / 0 / 0 |
| **total (136)** | **36 / 37 / 35** | **43 / 28 / 27** |

What the selection says:

* **Recent volatility dominates.** `rv_30` is first in the lasso and the
  random-forest rankings at every horizon, with `rv_15` and the high-low
  ranges (`hl_range_5` to `hl_range_240`) close behind. The forest gives
  `rv_30` alone about a third of its importance.
* **Quote variables are kept at every horizon.** Rolling spread means and
  standard deviations and quote-update counts (`quote_ticks_*`) make up 8-9
  of the linear set and 7-15 of the tree set. This is a first sign for the
  project's second question (do quotes add to trade data); the modeling stage
  should test it directly.
* **Activity** enters through the moving averages of volume and number of
  trades (`volume_ma_*`, `ticks_ma_*`).
* **Cross-asset averages** (`xa_rv_*`, `xa_ret_*`) are kept by the lasso at
  every horizon but by the forest only at H = 5.
* **Calendar:** mainly the open and close half-hours (`tod_0930`, `tod_1530`)
  and `minutes_since_open`; no day-of-week effect.
* **Never selected (67 of 136, at any horizon):** signed returns and
  midpoint returns (they give the direction of the move, not its size), all
  bid/ask imbalances, day of week, dollar value (duplicates volume), volume
  acceleration, time-of-day-standardized volume, 1-minute realized volatility,
  distance from the recent low, the current spread and spread changes.
* **Collinearity:** in the linear sets, the median VIF is 8-10, but the
  overlapping moving averages and spread statistics reach VIF 70-140. The lasso
  copes with this for prediction, but those individual coefficients should not
  be interpreted one by one.

## Notes for the modeling work

* The selection is done on the **pooled** data (all 17 assets together). Per-asset
  models (pipeline 1) can start from the same lists.
* Some predictors are exactly collinear: the two `vol_ratio_*` columns differ by
  `rv_5 - rv_15` plus a constant, and the day-of-week and half-hour indicators
  each sum to one. Many rolling features are nearly collinear (see the VIF
  column). This is harmless for penalized regression and trees, but makes
  individual linear coefficients unreliable, and plain least squares on all
  features would need one indicator per group dropped.
* Signed returns and imbalances have almost no linear relation to volatility,
  but trees can use their size, so they may appear in the tree set and not the linear one.
* The historical-volatility baseline is the feature `rv_H` itself (H = 5, 15, 30).

## Possible next steps (not done, pending agreement)

* Permutation importance on the validation months, which is less biased than
  the RSS-decrease importance when features are correlated.
* Selection per asset and for the high-volatility classification target
  (L1-penalized logistic regression).
* Asset-specific normalization of the features for the "pooled model with asset
  identifiers" pipeline (Section 5).
* Further features beyond Section 4 (overnight gap, previous-day volatility,
  time-of-day volatility profile).
