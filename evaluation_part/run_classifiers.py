"""Dedicated high-volatility classifiers on the development folds (proposal E2).

    .venv/bin/python evaluation_part/run_classifiers.py            # 12 tasks: horizon x fold
    .venv/bin/python evaluation_part/run_classifiers.py --horizons 15 --folds fold_4 --jobs 2

The label is "realized volatility above the asset's 90th training percentile". Two classifiers
are fitted on the team's 136 predictors, with the team's pooled transform and inner split:

* logistic regression (L2), penalty chosen by the log loss of the inner validation days;
* XGBoost, one fixed tree shape (the middle candidate of `configs/modeling.yaml`), number of
  rounds by early stopping on the inner validation days, then refitted on all training rows.

Writes `data/processed/evaluation/classifiers/prob_h{h}_{fold}.parquet` (asset, timestamp,
logistic, xgboost_classifier: probabilities); a task whose file exists is skipped. `report.py`
adds them to the classification tables when the files are there. Development folds only: July
is scored with what was frozen (the frozen forecast compared with the threshold) and nothing
is chosen there. This is the heavy step of the evaluation part (a predictor table and 24 fits).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation_part import data as ed  # noqa: E402
from src.train import matrices  # noqa: E402
from validation_part import model_study as ms  # noqa: E402

OUT = ed.WORK / "classifiers"
NAMES = ("logistic", "xgboost_classifier")
LOGISTIC_C = (0.01, 0.1, 1.0)
XGB_CANDIDATE = 1          # max_depth 5, learning rate 0.05: fixed before any result was read


def labels(frame, thresholds):
    return (frame.rv > frame.asset.map(thresholds.high)).astype(int).to_numpy()


def fit_classifiers(train, inner_train, inner_valid, score, cols, settings):
    """Probabilities of the two classifiers on `score`, and what was chosen on the inner split.

    Thresholds come from `train` only; `inner_train` and `inner_valid` are parts of `train`.
    """
    from xgboost import XGBClassifier
    thresholds = ed.thresholds_of(train)
    y, yi, yv = (labels(f, thresholds) for f in (train, inner_train, inner_valid))
    out = score[ed.KEYS].copy()
    chosen = {}

    xi, xv = matrices(inner_train, inner_valid, cols, "pooled", "ridge", settings)
    losses = {}
    for c in LOGISTIC_C:
        model = LogisticRegression(C=c, max_iter=500).fit(xi, yi)
        losses[c] = log_loss(yv, model.predict_proba(xv)[:, 1], labels=[0, 1])
    chosen["logistic_C"] = min(losses, key=losses.get)
    x, z = matrices(train, score, cols, "pooled", "ridge", settings)
    out["logistic"] = (LogisticRegression(C=chosen["logistic_C"], max_iter=500).fit(x, y)
                       .predict_proba(z)[:, 1])

    params = settings["xgb_candidates"][XGB_CANDIDATE]
    common = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                  device=settings["device"], n_jobs=settings["n_jobs"],
                  random_state=settings["seed"], **params)
    xi, xv = matrices(inner_train, inner_valid, cols, "pooled", "xgboost", settings)
    stopped = XGBClassifier(n_estimators=settings["max_rounds"],
                            early_stopping_rounds=settings["early_stopping_rounds"], **common)
    stopped.fit(xi, yi, eval_set=[(xv, yv)], verbose=False)
    chosen["xgboost_rounds"] = int(stopped.best_iteration) + 1
    x, z = matrices(train, score, cols, "pooled", "xgboost", settings)
    out["xgboost_classifier"] = (XGBClassifier(n_estimators=chosen["xgboost_rounds"], **common)
                                 .fit(x, y).predict_proba(z)[:, 1])
    return out, chosen


def load(horizon, fold):
    """Probabilities of one task, or None when it has not been run."""
    path = OUT / f"prob_h{horizon}_{fold}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--horizons", nargs="+", type=int, default=list(ed.HORIZONS))
    p.add_argument("--folds", nargs="+", default=list(ed.FOLDS), choices=list(ed.FOLDS))
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for h in a.horizons:
        todo = [f for f in a.folds if not (OUT / f"prob_h{h}_{f}.parquet").exists()]
        if not todo:
            continue
        for fold, ctx in ms.fold_contexts(h, "drop", a.jobs, only=todo):   # never July
            started = time.perf_counter()
            cols = ms.all_features(ctx.groups)
            out, chosen = fit_classifiers(ctx.train, ctx.inner_train, ctx.inner_valid,
                                          ctx.score, cols, ctx.settings)
            assert np.isfinite(out[list(NAMES)].to_numpy()).all()
            tmp = OUT / f"prob_h{h}_{fold}.tmp"
            out.to_parquet(tmp, index=False)
            tmp.replace(OUT / f"prob_h{h}_{fold}.parquet")
            print(time.strftime("%H:%M:%S"), h, fold, len(out), "rows", chosen,
                  f"{time.perf_counter() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
