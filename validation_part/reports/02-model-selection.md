# Stage 02: leakage-free model comparison and selection

**Done.** The selection rule (D-016) and the policy rule (D-017) were committed before any result.
The models owner's code ran through `protocol.py` on folds 1 to 4 (March to June): ridge,
lasso, XGBoost x pooled, pooled_with_asset_id, per_asset x nested-selected or all features, plus the
historical-volatility baseline, at H = 5, 15, 30. Selection, scaling, tuning and stopping use the
training rows of each fold. No grid cut. July was not read.

**Results** (mean over 4 folds, spread in `reports/02-table-h*.md`, figures `02-fig-h*.png`)
- Policy: drop zero-RV rows from training, epsilon 1e-6 (719 zero rows, all at H = 5). The gain over
  the team's 1e-8 is 0.001 RMSE.
- Frozen at every horizon: XGBoost, pooled, all features. RMSE on log RV 0.485 / 0.269 / 0.229
  against the baseline 0.656 / 0.375 / 0.339; R2 against the baseline 0.45 / 0.48 / 0.54; below the
  baseline in 4 of 4 folds. No other candidate is tied with it.
- Non-nested selection: no detectable inflation. Consensus against nested lists differ by at most about
  0.5 % of RMSE (mean per cell), both signs (`02-inflation-summary.csv`). F1 becomes minor.
- Quotes: removing them costs 0.0008 / 0.0025 / 0.0028 RMSE, better with quotes in 3 of 4 folds.

**Decisions.** D-016 to D-021.

**Limits.** Four folds make the tie rule rough; folds share history. Nested
selection is one lasso or forest fit per fold, noisier than the team's consensus. Frozen files fix
the procedure and settings, not parameters: July refits selection and tuning on all rows before
July. The final-period branch of `final_run.py` was not run (dry run on fold 4 matches the grid
exactly). TGP and USX have almost no labels (P4). QLIKE is the `direct` variant. The window-size
choice is untested.
