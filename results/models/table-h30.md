H = 30: per-fold metrics, folds 1 to 4 (March to June); sd = spread across folds. Frozen choice: xgboost, pooled, all features

| horizon | config | metric | fold_1 | fold_2 | fold_3 | fold_4 | mean | sd |
|---|---|---|---|---|---|---|---|---|
| 30 | historical volatility | RMSE (log RV) | 0.3572 | 0.3224 | 0.3352 | 0.3426 | 0.3394 | 0.0145 |
| 30 | historical volatility | MAE (log RV) | 0.261 | 0.2488 | 0.2593 | 0.2657 | 0.2587 | 0.0071 |
| 30 | historical volatility | R2 vs baseline | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 30 | historical volatility | QLIKE | -8.92 | -9.9189 | -9.5782 | -10.0522 | -9.6173 | 0.5059 |
| 30 | historical volatility | Rank correlation | 0.7831 | 0.8031 | 0.8276 | 0.7945 | 0.8021 | 0.0189 |
| 30 | **frozen** xgboost, pooled, all features | RMSE (log RV) | 0.2168 | 0.2431 | 0.2162 | 0.2389 | 0.2287 | 0.0143 |
| 30 | **frozen** xgboost, pooled, all features | MAE (log RV) | 0.1652 | 0.1871 | 0.167 | 0.182 | 0.1753 | 0.0109 |
| 30 | **frozen** xgboost, pooled, all features | R2 vs baseline | 0.6317 | 0.4313 | 0.584 | 0.5138 | 0.5402 | 0.0873 |
| 30 | **frozen** xgboost, pooled, all features | QLIKE | -9.2296 | -10.0213 | -9.7395 | -10.168 | -9.7896 | 0.4135 |
| 30 | **frozen** xgboost, pooled, all features | Rank correlation | 0.9136 | 0.8815 | 0.9227 | 0.8927 | 0.9026 | 0.0189 |
| 30 | ridge, per_asset, selected | RMSE (log RV) | 0.2232 | 0.2457 | 0.2175 | 0.2397 | 0.2315 | 0.0133 |
| 30 | ridge, per_asset, selected | MAE (log RV) | 0.1702 | 0.1908 | 0.1668 | 0.1831 | 0.1777 | 0.0112 |
| 30 | ridge, per_asset, selected | R2 vs baseline | 0.6094 | 0.4192 | 0.579 | 0.5106 | 0.5296 | 0.0844 |
| 30 | ridge, per_asset, selected | QLIKE | -9.2199 | -10.0209 | -9.735 | -10.1698 | -9.7864 | 0.4186 |
| 30 | ridge, per_asset, selected | Rank correlation | 0.9077 | 0.8853 | 0.9207 | 0.8916 | 0.9013 | 0.016 |
| 30 | lasso, per_asset, selected | RMSE (log RV) | 0.2237 | 0.2559 | 0.2207 | 0.2399 | 0.235 | 0.0162 |
| 30 | lasso, per_asset, selected | MAE (log RV) | 0.1709 | 0.2011 | 0.1696 | 0.1827 | 0.1811 | 0.0146 |
| 30 | lasso, per_asset, selected | R2 vs baseline | 0.6077 | 0.37 | 0.5667 | 0.5098 | 0.5135 | 0.1038 |
| 30 | lasso, per_asset, selected | QLIKE | -9.2189 | -10.0174 | -9.7331 | -10.1668 | -9.7841 | 0.4175 |
| 30 | lasso, per_asset, selected | Rank correlation | 0.9078 | 0.8834 | 0.9182 | 0.8911 | 0.9001 | 0.0158 |
