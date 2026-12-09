# Stage 04: extra tracks

Development folds only, stage 02 rows and policy; July not read; choices fixed first (D-024).

**Reconciliation (0.59 against 0.485, H = 5).** Notebook 05: 0.588 (baseline 0.794); stage 02: 0.485 (0.656), same
446,870 scored rows. Scoring one fit with his convention (zero-RV rows kept, epsilon 1e-8 in the
target) returns his numbers; only the scoring epsilon 1e-6 returns ours. Cause: 588 zero-RV scored
rows (0.13 %), target -18.4 against forecasts near -7; without them the epsilons agree (0.418, 0.414).
Training policy moves RMSE by 0.001 to 0.003, label rule and rows by nothing; at H = 15 and 30 both
give 0.269, 0.229 (`04-reconcile.csv`).

**Tracks 1 and 2: mean fold RMSE (log RV), H = 5 / 15 / 30**

| model | H = 5 | H = 15 | H = 30 |
|---|---|---|---|
| historical volatility | 0.656 | 0.375 | 0.339 |
| HAR-RV, pooled | 0.540 | 0.340 | 0.294 |
| HAR-RV, per asset | 0.539 | 0.339 | 0.296 |
| HAR-RV with the team's `rv_k` (sensitivity) | 0.502 | 0.294 | 0.252 |
| ridge | 0.491 | 0.275 | 0.235 |
| XGBoost (stage 02 choice) | 0.485 | 0.269 | 0.229 |
| ensemble (mean of ridge, XGBoost) | 0.485 | 0.268 | 0.227 |

HAR beats the baseline in 4 of 4 folds, not the tuned models (strict windows are missing for thin assets). The ensemble ties at H = 5 and is better by 0.5 % and 0.8 % of RMSE at H = 15 and 30: under
D-016 it replaces XGBoost there (**D-025**; frozen files and `frozen/NOTE_FOR_EVALUATION_OWNER.md`).

**Track 3: XGBoost against each, relative MSE, 95 % day-block interval** (`04-fig-significance.png`)

| vs | H = 5 | H = 15 | H = 30 |
|---|---|---|---|
| HAR-RV | -19.4 [-20.4, -18.4] | -37.3 [-39.2, -35.4] | -39.4 [-42.2, -36.6] |
| baseline | -45.4 [-46.0, -44.9] | -48.6 [-50.1, -47.1] | -54.8 [-57.4, -52.2] |
| ensemble | -0.1 [-0.3, +0.1] | +0.9 [+0.4, +1.4] | +1.6 [+0.7, +2.4] |

XGBoost beats HAR and the baseline everywhere (Holm p < 0.001); no clear difference from the
ensemble at H = 5, worse at H = 15 and 30 (Holm p 0.027, 0.008).

**Track 4: SHAP of the XGBoost** (`04-fig-shap-*.png`). Share of mean |SHAP|, H = 5 / 15 / 30: trade
72 / 70 / 68 %, quote 15 / 17 / 18 %, calendar 6 / 7 / 8 %, cross-asset 6 %; `rv_30` leads. The PDF's
volume x spread interaction is absent: that pair holds 0.5 to 0.6 times the interaction mass its
pair count implies (volume x price 0.7 to 0.8), and volume moves the forecast by under 0.02 log
points, less when the spread is wide, not more (`04-fig-volume-spread.png`).

**Limits.** 21 candidates add optimism. SHAP describes the model, not causes; interactions use 3,000 rows per fold.
