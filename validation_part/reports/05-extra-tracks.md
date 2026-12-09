# Stage 05: imputation and time of day

Development folds only; reference: the frozen model (D-026).

| mean fold RMSE | H = 5 | H = 15 | H = 30 |
|---|---|---|---|
| frozen | 0.4847 | 0.2677 | 0.2270 |
| MF, his features | 0.4848 | 0.2674 | 0.2271 |
| MF, 28 features | 0.4845 | 0.2679 | 0.2270 |
| time-of-day adjusted | 0.4865 | 0.2692 | 0.2292 |

**Track 1, matrix factorization** (his `CrossAssetMF`, imported). Of 16,438 missing cells in his
candidate features, 99.7 % are the session's first
minute; 19 are fillable by peers. On 483,060 hidden cells, rank 3
rebuilds spreads well (RMSE 0.95 against 1.16 for the asset median, 1.88 for the pooled median the
pipeline uses) but not volatilities (1.00, 1.00, 0.94); only rank 1 beats both (0.87). Worse than
the asset median for TGP, USX. Refitted, 27, 4, 3 scored cells change, so the
differences (at most 0.25 % of MSE, mixed signs) look like retraining noise. The 28-feature variant
mostly fills early-January cells with the asset median. Cost: 2 s per fold. **No: there is almost nothing to fill.**

**Track 2, time of day.** Worse by 0.4, 0.5, 1.0 % of RMSE (MSE +0.7, +1.1, +2.0 %, intervals above
0). Largest at the open (first half hour +1.8, +3.2, +8.7 % of MSE), still above 0 in some later blocks
at H = 5 and 15, and for ASML (+9 % at H = 30). Ridge improves (−0.7, −0.4 %), XGBoost worsens (+0.9,
+1.3 %); trees may already read minutes since the open (not tested). **No: keep the frozen model.**

**Limits.** Random hiding flatters MF; the profile sees the tuning step's inner validation days;
retraining noise is not measured; block intervals are uncorrected.
