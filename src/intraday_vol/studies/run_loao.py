"""Stage 03 driver: the leave-one-asset-out experiment. Development folds only (never July).

    .venv/bin/python -m intraday_vol.studies.run_loao prepare           # xa_* without each asset
    .venv/bin/python -m intraday_vol.studies.run_loao run               # the frozen model
    .venv/bin/python -m intraday_vol.studies.run_loao run --model ridge  # second model
    .venv/bin/python -m intraday_vol.studies.report_loao                # table, figure, summary

Each (model, horizon, fold) task writes predictions and fit records to data/processed/stage03/ and
is skipped when they exist, so a stopped run resumes. The frozen files give the model, strategy,
feature mode and zero-RV policy; the tuning grid is re-run on the other assets (D-022).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from intraday_vol.config import ROOT
from intraday_vol.features.build import feature_config
from intraday_vol.studies import model_study as ms
from intraday_vol.validation import loao
from intraday_vol.validation.folds import protocol_folds

HORIZONS = [5, 15, 30]
FOLDS = ["fold_1", "fold_2", "fold_3", "fold_4"]
FROZEN = ROOT / "validation_part" / "frozen"
DEFAULT_WORK = loao.WORK  # where `prepare` writes the xa_* tables, whatever --work says


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def xa_path(asset):
    return DEFAULT_WORK / f"xa_without_{asset}.parquet"


def prepare():
    cfg, _ = ms.load_configs()
    run_dir = ms.active_build(ROOT, cfg)
    table, _ = ms.feature_cache(run_dir, cfg)  # development rows only (before July)
    fcfg = feature_config(cfg)
    loao.WORK.mkdir(parents=True, exist_ok=True)
    for asset in cfg["data"]["assets"]:
        if not xa_path(asset).exists():
            loao.xa_without(table, asset, fcfg).to_parquet(xa_path(asset), index=False)
            log("xa without", asset)


def load_xa(asset):
    return pd.read_parquet(xa_path(asset))


def task(model, h, fold_name, jobs):
    """One (model, horizon, fold): baseline, pooled, per-asset and leave-one-asset-out fits."""
    cfg, settings = ms.load_configs()
    frozen = json.loads((FROZEN / f"h{h}.json").read_text())
    spec = dict(frozen["spec"], model=model)
    data, groups = ms.load_panel(h, cfg)
    fold = next(f for f in protocol_folds(data[ms.KEYS], h, cfg, settings) if f.name == fold_name)
    pred, fits = loao.fold_predictions(
        data, fold, h, settings, ms.POLICIES[frozen["policy"]], groups, spec, load_xa, jobs, log=log
    )
    return pred.assign(horizon=h, fold=fold_name, model=model), fits.assign(
        horizon=h, fold=fold_name, model=model
    )


def run(model, horizons, folds, workers, jobs):
    loao.WORK.mkdir(parents=True, exist_ok=True)
    todo = []
    for fold in reversed(folds):  # the largest training sets first
        for h in horizons:
            stem = f"{model}_h{h}_{fold}"
            if not (loao.WORK / f"pred_{stem}.parquet").exists():
                todo.append((stem, (model, h, fold, jobs)))
    log(f"{len(todo)} tasks, {workers} workers x {jobs} threads")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [(stem, pool.submit(task, *args)) for stem, args in todo]
        for stem, future in futures:
            pred, fits = future.result()
            fits.to_csv(loao.WORK / f"fits_{stem}.csv", index=False)
            tmp = loao.WORK / f"pred_{stem}.tmp"
            pred.to_parquet(tmp, index=False)
            tmp.replace(loao.WORK / f"pred_{stem}.parquet")  # written last: marks the task done
            log("wrote", stem)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("stage", choices=["prepare", "run"])
    p.add_argument("--model", default="xgboost", choices=["xgboost", "ridge"])
    p.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    p.add_argument("--folds", nargs="+", default=FOLDS)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--work", help="directory for the results of `run` (default stage03)")
    a = p.parse_args()
    if a.work:
        loao.WORK = Path(a.work)
    if a.stage == "prepare":
        prepare()
    else:
        run(a.model, a.horizons, a.folds, a.workers, a.threads)


if __name__ == "__main__":
    main()
