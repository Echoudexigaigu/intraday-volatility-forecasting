# Stage 02: leakage-free model comparison and selection

**Done.** The selection rule (D-016) and the policy rule (D-017) were committed before any result.
The models owner's code ran through `protocol.py` on folds 1 to 4 (March to June): ridge, lasso,
XGBoost x pooled, pooled_with_asset_id, per_asset x nested-selected or all features, plus the
historical-volatility baseline, at H = 5, 15, 30. Selection, scaling, tuning and stopping use the
training rows of each fold. No grid cut. July was not read.

**Results** (4-fold means; per-fold tables `02-table-h*.md`, figures `02-fig-h*.png`)
- Policy: drop zero-RV rows from training, epsilon 1e-6 (719 zero rows, all at H = 5), chosen with
  a ridge probe; gain over 1e-8 is 0.001 RMSE.
- Frozen at every horizon: XGBoost, pooled, all features. RMSE on log RV 0.485 / 0.269 / 0.229
  against the baseline 0.656 / 0.375 / 0.339; R2 against the baseline 0.45 / 0.48 / 0.54; below the
  baseline in 4 of 4 folds; no other candidate tied.
- Non-nested selection: no inflation visible here (consensus and nested lists differ by at most
  about 0.5 % of RMSE, both signs), which does not show it harmless. F1 is minor.
- Quotes: removing them costs 0.0008 / 0.0025 / 0.0028 RMSE, better with quotes in 3 of 4 folds,
  within about 1.4 SE of zero.

**Decisions.** D-016 to D-021.

**Limits.** Four folds make the tie rule rough. The reported scores are minima over 18 candidates
(optimistic). The baseline falls back to the training mean on about 5 % of rows, flattering R2.
Nested selection is one fit per fold, noisier than the consensus. Frozen files fix procedure and
settings, not parameters. The final-period branch of `final_run.py` was not run (the dry run on
fold 4 matches the grid exactly). TGP and USX have almost no labels (P4).
