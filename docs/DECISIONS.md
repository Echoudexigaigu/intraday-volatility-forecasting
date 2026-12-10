# Design decisions cited in the code

The identifiers `D-009`, `D-016`, ... appear in code comments and in `configs/frozen/*.json`. Each
entry gives the choice and the reason; the results are in `docs/REPORT.md`.

**D-009 Gap between training and scoring.** A row at time t is usable for training only if
`t + H < start` of the scored period: its target window ends before the period starts. This is the
strict reading of "a gap of at least H minutes" (the usual purge of overlapping labels). On the real
data month boundaries fall between sessions, so the actual gap is at least the overnight or weekend
break.

**D-011 Coverage flags, not exclusions.** Every (fold, horizon, asset) cell is scored if it has at
least 30 training rows; cells with fewer than 5 scored days (`thin`) or fewer than 20 training days
(`short_history`) are flagged, not removed. The two numbers are conventions that only label cells.

**D-016 Model selection rule, written before any result.** Candidates per horizon: the baseline and
18 models (ridge, lasso, XGBoost × pooled, pooled with asset identifier, per asset × selected or
all features). The criterion is the mean fold RMSE of log RV. A model is eligible only if it beats the
baseline in at least 3 of 4 folds. Among models within one standard error of the best (paired fold
differences), the simplest wins: linear before XGBoost, fewer fitted models, selected features before
all, lasso before ridge. The rule is a convention, stated beforehand so that it cannot be tuned after
the fact.

**D-017 Zero volatility and ε.** Training rows with zero realized volatility are dropped and ε = 10⁻⁶
(scoring keeps them). Chosen on the folds with a pooled ridge among keeping the rows with ε of 10⁻⁸,
10⁻⁶, 10⁻⁵, 10⁻⁴ or dropping them, on a yardstick that does not depend on the policy.

**D-018 Nested selection; trade-only.** Inside each fold, on its training rows only: the linear set is
the nonzero lasso coefficients, the tree set the random-forest features covering 95 % of the
importance. This replaces the "3 of 4 folds" consensus, which cannot be nested. Trade-only means every
feature except the quote-derived `liquidity` group.

**D-022 Leave-one-asset-out.** Inside the four development folds, the frozen pipeline is fitted on 16
assets and scores the 17th. Everything fitted (medians, scaling, tuning grid, early stopping) uses the
16 assets only, and the cross-asset features of the training rows are recomputed without the held-out
asset, so none of its data reaches the model.

**D-023 Few-label mark.** An asset is marked when fewer than 10 % of its scheduled minutes have a
strict label at that horizon (TGP at every horizon, USX at H = 15 and 30). A convention taken from the
gap in the data.

**D-024 Extra candidates, written before any result.** HAR-RV (pooled, fixed set of 7 past-volatility
regressors) and the ensemble (mean of tuned pooled ridge and tuned pooled XGBoost) join the 18 models
and go through the same rule. A candidate becomes the frozen choice only if the rule picks it. Adding
candidates adds optimism to the minimum (21 models instead of 18).

**D-025 The ensemble replaces XGBoost at H = 15 and 30.** The rule of D-024 picks it: its mean fold
RMSE is 0.2677 and 0.2270 against 0.2690 and 0.2287, and XGBoost's paired difference is larger than
its standard error. At H = 5 the two are tied and the simpler XGBoost stays. The gain is small
(0.5 % and 0.8 % of RMSE) and borderline at H = 15 (better in 2 of 4 folds; Holm p = 0.027), but the
rule was written before the result so that this judgement is not made after it.

**D-026 Imputation and time-of-day studies.** Two checks beside the frozen pipeline, scored on the
development folds only and changing nothing in it. Imputation compares the training median with
`CrossAssetMF` (an asset with no training history is never filled); time of day removes a per-asset,
per-5-minute profile estimated on the training rows.
