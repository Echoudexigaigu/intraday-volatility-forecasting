H = 5: per-fold metrics, folds 1 to 4 (March to June); sd = spread across folds. Frozen choice: xgboost, pooled, all features

| horizon | config | metric | fold_1 | fold_2 | fold_3 | fold_4 | mean | sd |
|---|---|---|---|---|---|---|---|---|
| 5 | historical volatility | RMSE (log RV) | 0.6092 | 0.6641 | 0.6541 | 0.6969 | 0.6561 | 0.0362 |
| 5 | historical volatility | MAE (log RV) | 0.437 | 0.4546 | 0.4562 | 0.4712 | 0.4548 | 0.014 |
| 5 | historical volatility | R2 vs baseline | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 5 | historical volatility | QLIKE | -10.4325 | -11.3309 | -10.9615 | -11.4428 | -11.0419 | 0.4554 |
| 5 | historical volatility | Rank correlation | 0.6527 | 0.6045 | 0.6535 | 0.6118 | 0.6306 | 0.0261 |
| 5 | **frozen** xgboost, pooled, all features | RMSE (log RV) | 0.4471 | 0.4923 | 0.4849 | 0.5146 | 0.4847 | 0.0281 |
| 5 | **frozen** xgboost, pooled, all features | MAE (log RV) | 0.3193 | 0.3316 | 0.3292 | 0.3403 | 0.3301 | 0.0086 |
| 5 | **frozen** xgboost, pooled, all features | R2 vs baseline | 0.4615 | 0.4504 | 0.4505 | 0.4547 | 0.4543 | 0.0052 |
| 5 | **frozen** xgboost, pooled, all features | QLIKE | -10.9907 | -11.8078 | -11.5162 | -11.9667 | -11.5704 | 0.4291 |
| 5 | **frozen** xgboost, pooled, all features | Rank correlation | 0.7933 | 0.7519 | 0.7952 | 0.7614 | 0.7755 | 0.022 |
| 5 | ridge, per_asset, all features | RMSE (log RV) | 0.4505 | 0.4954 | 0.4898 | 0.5171 | 0.4882 | 0.0278 |
| 5 | ridge, per_asset, all features | MAE (log RV) | 0.3223 | 0.3339 | 0.3342 | 0.3428 | 0.3333 | 0.0084 |
| 5 | ridge, per_asset, all features | R2 vs baseline | 0.4532 | 0.4435 | 0.4394 | 0.4494 | 0.4463 | 0.0061 |
| 5 | ridge, per_asset, all features | QLIKE | -10.9834 | -11.8072 | -11.4939 | -11.9549 | -11.5599 | 0.4297 |
| 5 | ridge, per_asset, all features | Rank correlation | 0.7895 | 0.7491 | 0.7895 | 0.7568 | 0.7712 | 0.0213 |
| 5 | lasso, per_asset, all features | RMSE (log RV) | 0.4529 | 0.4958 | 0.4884 | 0.5179 | 0.4888 | 0.027 |
| 5 | lasso, per_asset, all features | MAE (log RV) | 0.3234 | 0.3339 | 0.3324 | 0.3432 | 0.3332 | 0.0081 |
| 5 | lasso, per_asset, all features | R2 vs baseline | 0.4473 | 0.4426 | 0.4425 | 0.4477 | 0.445 | 0.0029 |
| 5 | lasso, per_asset, all features | QLIKE | -10.9697 | -11.8065 | -11.5028 | -11.9565 | -11.5589 | 0.4358 |
| 5 | lasso, per_asset, all features | Rank correlation | 0.7866 | 0.7492 | 0.7906 | 0.7563 | 0.7707 | 0.0209 |
