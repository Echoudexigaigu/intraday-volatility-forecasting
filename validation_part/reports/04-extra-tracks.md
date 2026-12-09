# Stage 04: extra tracks

Development folds only; July not read; choices fixed first (D-024).

**Reconciliation (0.59 against 0.485, H = 5).** Same 446,870 scored rows. His convention (zero-RV rows kept,
epsilon 1e-8 in the target) gives 0.588 (baseline 0.794); scoring epsilon 1e-6 alone gives 0.485
(0.656). Cause: 588 zero-RV rows (0.13 %), target -18.4 against forecasts near -7; without them the
epsilons agree (0.418, 0.414). Training policy: 0.001 to 0.003; labels, rows: nothing.
At H = 15 and 30 his 0.2694, 0.2289 match ours (by hand).

**Tracks 1, 2: mean fold RMSE (log RV)**

| model | H = 5 | H = 15 | H = 30 |
|---|---|---|---|
| historical volatility | 0.656 | 0.375 | 0.339 |
| HAR-RV, pooled | 0.540 | 0.340 | 0.294 |
| HAR-RV, per asset | 0.539 | 0.339 | 0.296 |
| HAR-RV with the team's `rv_k` (sensitivity) | 0.502 | 0.294 | 0.252 |
| ridge | 0.491 | 0.275 | 0.235 |
| XGBoost (stage 02 choice) | 0.485 | 0.269 | 0.229 |
| ensemble (mean of ridge, XGBoost) | 0.485 | 0.268 | 0.227 |

HAR beats the baseline in 4 of 4 folds, not the tuned models. The ensemble ties at H = 5, and is better by
0.5 % of RMSE at H = 15 (2 of 4 folds; margin 0.0013 against a standard error of 0.0010: borderline)
and 0.8 % at H = 30 (4 of 4): under D-016 it replaces XGBoost there (**D-025**).

**Track 3: XGBoost against each, relative MSE, 95 % day-block interval**

| vs | H = 5 | H = 15 | H = 30 |
|---|---|---|---|
| HAR-RV | -19.4 [-20.4, -18.4] | -37.3 [-39.2, -35.4] | -39.4 [-42.2, -36.6] |
| HAR-RV, team's `rv_k` (not in the Holm family) | -6.8 [-7.4, -6.2] | -16.2 [-17.7, -14.8] | -17.4 [-19.8, -15.0] |
| baseline | -45.4 [-46.0, -44.9] | -48.6 [-50.1, -47.1] | -54.8 [-57.4, -52.2] |
| ensemble | -0.1 [-0.3, +0.1] | +0.9 [+0.4, +1.4] | +1.6 [+0.7, +2.4] |

XGBoost beats the HARs and the baseline (Holm p < 0.001). Against the ensemble: no clear difference at
H = 5; worse at H = 30 (Holm p 0.008) and H = 15 (0.027; 0.054 with 10 DM lags instead of 5).

**Track 4: SHAP.** Share of mean |SHAP|, H = 5 / 15 / 30: trade 72 / 70 / 68 %, quote 15 / 17 / 18 %,
calendar 6 / 7 / 8 %, cross-asset 6 %. The PDF's volume x spread interaction is not visible: 0.5 to
0.6 times the interaction mass the pair count implies, as for volume x other activity. Volume moves
the forecast by under 0.02 log points, if anything less when the spread is wide.

**Limits.** 21 models instead of 18 add optimism; SHAP describes the model, not causes.
