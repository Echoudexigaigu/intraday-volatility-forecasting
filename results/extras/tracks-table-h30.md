| model | fold_1 | fold_2 | fold_3 | fold_4 | mean | below_baseline | r2_vs_baseline | qlike |
|---|---|---|---|---|---|---|---|---|
| historical volatility (baseline) | 0.3572 | 0.3224 | 0.3352 | 0.3426 | 0.3394 | 0 | 0.0000 | -9.6173 |
| HAR-RV, pooled | 0.2959 | 0.2860 | 0.2930 | 0.2994 | 0.2936 | 4 | 0.2499 | -9.6835 |
| HAR-RV, per asset | 0.3051 | 0.2854 | 0.2934 | 0.2993 | 0.2958 | 4 | 0.2392 | -9.6818 |
| HAR-RV, team's rv_k (sensitivity) | 0.2447 | 0.2515 | 0.2477 | 0.2626 | 0.2516 | 4 | 0.4472 | -9.7493 |
| ridge, pooled, all features | 0.2220 | 0.2484 | 0.2237 | 0.2472 | 0.2353 | 4 | 0.5135 | -9.7764 |
| XGBoost, pooled, all (stage 02 choice) | 0.2168 | 0.2431 | 0.2162 | 0.2389 | 0.2287 | 4 | 0.5402 | -9.7896 |
| ensemble: mean of ridge and XGBoost | 0.2144 | 0.2393 | 0.2156 | 0.2386 | 0.2270 | 4 | 0.5476 | -9.7890 |
