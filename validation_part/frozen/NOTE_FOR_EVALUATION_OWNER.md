# Note for the evaluation owner: what changed in the frozen files (stage 04, D-025)

Not yet run on the final period: nothing about July has been read.

- `h5.json` is unchanged: XGBoost, pooled, all features.
- `h15.json` and `h30.json` now freeze **the mean of two forecasts** (log RV): the pooled ridge and
  the pooled XGBoost, all features, each tuned inside the training part as before. `spec.members`
  lists them; `replaces` keeps the earlier XGBoost entry.
- Why: the selection rule of D-016, run with two more candidates (HAR-RV and this ensemble), picks the
  ensemble at H = 15 and 30 (mean fold RMSE 0.2677 and 0.2270 against 0.2690 and 0.2287; better than
  XGBoost alone by 0.9 % and 1.6 % in MSE, interval and test in `reports/04-track3-significance.csv`).
  The gain is small (borderline at H = 15: 2 of 4 folds) and, as a minimum over 21 models, a little optimistic.
- How to run: unchanged (`HOW_TO_RUN_FINAL.md`); `final_run.py` fits both members and averages them. The
  commit named in `frozen/COMMIT` holds the files and the code. `results/final/metrics.csv` shows model
  `ensemble` at H = 15 and 30; `predictions_h*.parquet` holds the averaged forecast in `pred`.
- Not changed: settings file, build, zero-RV policy, epsilon, the lock.
