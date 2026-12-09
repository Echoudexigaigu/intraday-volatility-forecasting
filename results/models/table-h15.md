H = 15: per-fold metrics, folds 1 to 4 (March to June); sd = spread across folds. Frozen choice: xgboost, pooled, all features

| horizon | config | metric | fold_1 | fold_2 | fold_3 | fold_4 | mean | sd |
|---|---|---|---|---|---|---|---|---|
| 15 | historical volatility | RMSE (log RV) | 0.3725 | 0.3648 | 0.3751 | 0.3875 | 0.375 | 0.0094 |
| 15 | historical volatility | MAE (log RV) | 0.279 | 0.2842 | 0.2897 | 0.3014 | 0.2886 | 0.0096 |
| 15 | historical volatility | R2 vs baseline | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 15 | historical volatility | QLIKE | -9.6592 | -10.5799 | -10.2477 | -10.7081 | -10.2987 | 0.4684 |
| 15 | historical volatility | Rank correlation | 0.7865 | 0.7667 | 0.8032 | 0.7607 | 0.7793 | 0.0194 |
| 15 | **frozen** xgboost, pooled, all features | RMSE (log RV) | 0.2563 | 0.2762 | 0.2623 | 0.2811 | 0.269 | 0.0116 |
| 15 | **frozen** xgboost, pooled, all features | MAE (log RV) | 0.1987 | 0.2138 | 0.2035 | 0.2164 | 0.2081 | 0.0084 |
| 15 | **frozen** xgboost, pooled, all features | R2 vs baseline | 0.5265 | 0.4269 | 0.5109 | 0.4737 | 0.4845 | 0.0443 |
| 15 | **frozen** xgboost, pooled, all features | QLIKE | -9.9326 | -10.728 | -10.4449 | -10.8766 | -10.4955 | 0.4158 |
| 15 | **frozen** xgboost, pooled, all features | Rank correlation | 0.8908 | 0.8573 | 0.8953 | 0.8638 | 0.8768 | 0.019 |
| 15 | ridge, per_asset, selected | RMSE (log RV) | 0.2608 | 0.2811 | 0.2648 | 0.2841 | 0.2727 | 0.0116 |
| 15 | ridge, per_asset, selected | MAE (log RV) | 0.2019 | 0.2177 | 0.2049 | 0.2187 | 0.2108 | 0.0086 |
| 15 | ridge, per_asset, selected | R2 vs baseline | 0.5098 | 0.4064 | 0.5017 | 0.4623 | 0.47 | 0.0472 |
| 15 | ridge, per_asset, selected | QLIKE | -9.9294 | -10.727 | -10.4379 | -10.8756 | -10.4925 | 0.417 |
| 15 | ridge, per_asset, selected | Rank correlation | 0.8863 | 0.857 | 0.8928 | 0.8615 | 0.8744 | 0.0178 |
| 15 | lasso, per_asset, selected | RMSE (log RV) | 0.2622 | 0.2813 | 0.2665 | 0.2842 | 0.2736 | 0.0108 |
| 15 | lasso, per_asset, selected | MAE (log RV) | 0.2027 | 0.2181 | 0.2062 | 0.2184 | 0.2114 | 0.0081 |
| 15 | lasso, per_asset, selected | R2 vs baseline | 0.5044 | 0.4055 | 0.4953 | 0.4619 | 0.4668 | 0.0448 |
| 15 | lasso, per_asset, selected | QLIKE | -9.9276 | -10.7267 | -10.4382 | -10.8719 | -10.4911 | 0.4166 |
| 15 | lasso, per_asset, selected | Rank correlation | 0.8851 | 0.857 | 0.8911 | 0.861 | 0.8736 | 0.017 |
