# Running the final period once (for the evaluation owner)

1. Check out the commit named in `validation_part/frozen/COMMIT` (it holds the frozen files and the code that runs them); `bash validation_part/check.sh` must pass.
2. Environment and data as in `validation_part/README.md`; `data/processed/CURRENT.json` must name build `8415a2cfd9424b4aa3d23c27729265a1` (the frozen files say so).
3. Run once: `.venv/bin/python validation_part/final_run.py --final-test` (about 10 to 15 minutes; at H = 15 and 30 the frozen choice is the mean of the pooled ridge and XGBoost, `NOTE_FOR_EVALUATION_OWNER.md`; builds the feature table up to the end of the final period, fits each horizon's frozen model on all rows whose window ends before the final period, scores it).
4. Results: `results/final/metrics.csv` (baseline and frozen model, per horizon) and `results/final/predictions_h*.parquet`. `results/final/LOCK.json` is written first and a second run in this checkout refuses (the lock is a local file, so keep one checkout for it); if the first run crashed, read the traceback before deleting it.
5. The run refuses to start if `configs/modeling.yaml` or the active build differs from the frozen files; do not change any frozen file; `--dry-fold fold_4` tests the same path on a development fold.
