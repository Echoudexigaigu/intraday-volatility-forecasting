# Stage 05: imputation and time of day

Development folds only; reference: the frozen model (D-026).

| mean fold RMSE | H = 5 | H = 15 | H = 30 |
|---|---|---|---|
| frozen | 0.4847 | 0.2677 | 0.2270 |
| MF, his features | 0.4848 | 0.2674 | 0.2271 |
| MF, 28 features | 0.4845 | 0.2679 | 0.2270 |
| time-of-day adjusted | 0.4865 | 0.2692 | 0.2292 |

**Track 1, matrix factorization** (his `CrossAssetMF`, imported). Of 16,438 missing cells in his
candidate features, 99.7 % are the session's first minute, when all assets are missing together and no
peer helps; 19 are fillable. On 483,060 hidden cells it rebuilds with RMSE 0.97 (rank 3), against 1.10
for the asset median and 1.57 for the pooled median the pipeline uses; worse than the asset median for
TGP, USX and six assets' spreads. Refitted, only 27, 4, 3 scored cells change, so the differences (at
most 0.25 % of MSE, mixed signs) are retraining noise. Cost: 2 s per fold, plus a guard for assets without history. **No: it imputes well, but there is almost nothing to fill.**

**Track 2, time of day.** Worse by 0.4, 0.5, 1.0 % of RMSE (MSE +0.7, +1.1, +2.0 %, intervals above
0). It shows at the open (first half hour +1.8, +3.2, +8.7 % of MSE), fades by 11:30, and is largest
for USX (+18 % at H = 30) and ASML (+9 %). Ridge improves (−0.7, −0.4 %), XGBoost worsens (+0.9, +1.3 %),
consistent with trees already reading minutes since the open; mean errors are unchanged. **No: keep the frozen model.**

**Limits.** Random hiding flatters MF; the profile sees the tuning step's inner validation days;
retraining noise is inferred, not measured.
