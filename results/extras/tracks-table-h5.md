| model | fold_1 | fold_2 | fold_3 | fold_4 | mean | below_baseline | r2_vs_baseline | qlike |
|---|---|---|---|---|---|---|---|---|
| historical volatility (baseline) | 0.6092 | 0.6641 | 0.6541 | 0.6969 | 0.6561 | 0 | 0.0000 | -11.0419 |
| HAR-RV, pooled | 0.5084 | 0.5384 | 0.5429 | 0.5698 | 0.5399 | 4 | 0.3223 | -11.3429 |
| HAR-RV, per asset | 0.5101 | 0.5365 | 0.5415 | 0.5660 | 0.5385 | 4 | 0.3254 | -11.3602 |
| HAR-RV, team's rv_k (sensitivity) | 0.4672 | 0.5057 | 0.5031 | 0.5324 | 0.5021 | 4 | 0.4142 | -11.4611 |
| ridge, pooled, all features | 0.4582 | 0.4956 | 0.4909 | 0.5208 | 0.4914 | 4 | 0.4390 | -11.5231 |
| XGBoost, pooled, all (stage 02 choice) | 0.4471 | 0.4923 | 0.4849 | 0.5146 | 0.4847 | 4 | 0.4543 | -11.5704 |
| ensemble: mean of ridge and XGBoost | 0.4485 | 0.4905 | 0.4853 | 0.5151 | 0.4849 | 4 | 0.4539 | -11.5611 |
