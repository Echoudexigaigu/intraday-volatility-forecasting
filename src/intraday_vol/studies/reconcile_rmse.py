"""Why the models owner's notebook RMSE at H = 5 (about 0.59) differs from ours (0.485).

    .venv/bin/python -m intraday_vol.studies.reconcile_rmse [--jobs 4]

Same rows, same folds, same code (`model_study.fold_contexts`), XGBoost pooled, all features,
H = 5, folds 1 to 4. Only two things vary, in a 2 x 2 x 2 grid:
  training policy  keep_1e-8 (the models owner's default: zero-RV rows kept, y = log(rv + 1e-8))
                   or drop    (ours, D-017: zero-RV rows dropped, epsilon 1e-6)
  scoring epsilon  1e-8 or 1e-6 in y = log(rv + eps)
  zero-RV rows     kept in the scored rows or removed from them
A prediction made with training epsilon e is mapped to the scoring epsilon s by
log(max(exp(pred) - e, 0) + s); when e = s the prediction is used as it is. Fold RMSE, then the
mean over the four folds, as in both reports. Nothing here edits a classmate's file.
Writes reports/04-reconcile.csv (the grid) and reports/04-reconcile-rows.csv (row counts).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from intraday_vol.config import ROOT
from intraday_vol.studies import model_study as ms

OUT = ROOT / "validation_part" / "reports"
POLICIES = {"keep_1e-8": 1e-8, "drop": 1e-6}
HORIZON = 5


def to_scoring(pred, train_eps, score_eps):
    if train_eps == score_eps:
        return np.asarray(pred, float)
    return np.log(np.maximum(np.exp(np.asarray(pred, float)) - train_eps, 0.0) + score_eps)


def grid(rv, preds, train_eps):
    """RMSE of each prediction vector under each scoring variant."""
    rows = []
    for score_eps in (1e-8, 1e-6):
        y = np.log(rv + score_eps)
        for zeros in ("in", "out"):
            keep = np.ones(len(rv), bool) if zeros == "in" else rv > 0
            for name, pred in preds.items():
                err = y[keep] - to_scoring(pred, train_eps, score_eps)[keep]
                rows.append(
                    {
                        "model": name,
                        "scoring_eps": score_eps,
                        "zero_rv_rows": zeros,
                        "n": int(keep.sum()),
                        "rmse": float(np.sqrt(np.mean(err**2))),
                    }
                )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--jobs", type=int, default=4)
    jobs = parser.parse_args().jobs
    rows, counts = [], []
    for policy, train_eps in POLICIES.items():
        for fold, ctx in ms.fold_contexts(HORIZON, policy, jobs):
            row = ctx.candidate("xgboost", "pooled", "all")
            pred = ctx.last_result.pred.to_numpy()
            rv = ctx.score.rv.to_numpy(float)
            preds = {"xgboost_pooled_all": pred, "historical_volatility": ctx.base}
            for r in grid(rv, preds, train_eps):
                rows.append({"training_policy": policy, "fold": fold, **r})
            counts.append(
                {
                    "training_policy": policy,
                    "fold": fold,
                    "scored_rows": len(rv),
                    "zero_rv_scored_rows": int((rv == 0).sum()),
                    "train_rows": len(ctx.train),
                    "rmse_log_stage02": row["rmse_log"],
                }
            )
            print(policy, fold, f"{row['rmse_log']:.4f}", flush=True)
    folds = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    folds.to_csv(OUT / "04-reconcile-folds.csv", index=False)
    mean = (
        folds.groupby(["model", "training_policy", "scoring_eps", "zero_rv_rows"])
        .agg(rmse=("rmse", "mean"), n=("n", "sum"))
        .reset_index()
    )
    mean.to_csv(OUT / "04-reconcile.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "04-reconcile-rows.csv", index=False)
    print(mean.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
