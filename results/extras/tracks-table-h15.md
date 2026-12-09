| model | fold_1 | fold_2 | fold_3 | fold_4 | mean | below_baseline | r2_vs_baseline | qlike |
|---|---|---|---|---|---|---|---|---|
| historical volatility (baseline) | 0.3725 | 0.3648 | 0.3751 | 0.3875 | 0.3750 | 0 | 0.0000 | -10.2987 |
| HAR-RV, pooled | 0.3365 | 0.3317 | 0.3410 | 0.3489 | 0.3395 | 4 | 0.1802 | -10.3540 |
| HAR-RV, per asset | 0.3397 | 0.3290 | 0.3400 | 0.3467 | 0.3389 | 4 | 0.1832 | -10.3587 |
| HAR-RV, team's rv_k (sensitivity) | 0.2840 | 0.2921 | 0.2920 | 0.3070 | 0.2938 | 4 | 0.3860 | -10.4383 |
| ridge, pooled, all features | 0.2621 | 0.2786 | 0.2708 | 0.2893 | 0.2752 | 4 | 0.4608 | -10.4782 |
| XGBoost, pooled, all (stage 02 choice) | 0.2563 | 0.2762 | 0.2623 | 0.2811 | 0.2690 | 4 | 0.4845 | -10.4955 |
| ensemble: mean of ridge and XGBoost | 0.2548 | 0.2723 | 0.2627 | 0.2812 | 0.2677 | 4 | 0.4896 | -10.4939 |
