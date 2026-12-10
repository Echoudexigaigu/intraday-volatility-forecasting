"""Model study driver: policy probe, model grid, quote comparison. Development folds only.

    .venv/bin/python -m intraday_vol.models.run_study prepare
    .venv/bin/python -m intraday_vol.models.run_study policy
    .venv/bin/python -m intraday_vol.models.run_study grid
    .venv/bin/python -m intraday_vol.models.run_study quotes
    .venv/bin/python -m intraday_vol.models.report_study          # tables, figures, frozen files

Each task writes one CSV in data/processed/stage02/ and is skipped when it exists, so a stopped
run resumes. Folds 1 to 4 only: `fold_contexts` never asks for the final fold.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from intraday_vol.models import study as ms

HORIZONS = [5, 15, 30]
FOLDS = ["fold_1", "fold_2", "fold_3", "fold_4"]


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def _context(stage, h, fold, policy, jobs):
    for _name, ctx in ms.fold_contexts(h, policy, jobs, only=[fold]):
        return ctx
    raise ValueError(fold)


def task_policy(h, fold, jobs):
    """D-017 probe: pooled ridge, all features, every policy, one fixed yardstick."""
    rows = []
    for policy in ms.POLICIES:
        ctx = _context("policy", h, fold, policy, jobs)
        row = ctx.candidate("ridge", "pooled", "all")
        rows.append({"policy": policy, "horizon": h, "fold": fold, **row})
    return pd.DataFrame(rows)


def task_grid(h, fold, jobs, policy, models, strategies):
    """D-016 grid for one (horizon, fold), plus the team's consensus set on the pooled strategy."""
    ctx = _context("grid", h, fold, policy, jobs)
    rows = [ctx.baseline_row()]
    consensus = ms.load_consensus()
    for kind in models:
        for mode in ["nested", "all"]:
            for strategy in strategies:
                rows.append(ctx.candidate(kind, strategy, mode))
                log(
                    "grid",
                    h,
                    fold,
                    kind,
                    mode,
                    strategy,
                    f"rmse {rows[-1]['rmse_log']:.4f}",
                    f"{rows[-1]['runtime_seconds']:.0f}s",
                )
        rows.append(ctx.candidate(kind, "pooled", "consensus", consensus=consensus))
    return pd.DataFrame(rows).assign(horizon=h, fold=fold, policy=policy)


def task_quotes(h, fold, jobs, policy, spec):
    """The grid's pooled XGBoost with the quote-derived group removed from the feature pool.

    The study predates the ensemble (D-024), so the comparison is made on the single model the
    grid chose at every horizon; for an ensemble spec, the XGBoost member is used.
    """
    ctx = _context("quotes", h, fold, policy, jobs)
    model = "xgboost" if spec["model"] == "ensemble" else spec["model"]
    row = ctx.candidate(model, spec["strategy"], spec["features"], pool="trade_only")
    return pd.DataFrame([row]).assign(horizon=h, fold=fold, policy=policy)


def run_tasks(stage, tasks, jobs_each, workers):
    ms.WORK.mkdir(parents=True, exist_ok=True)
    todo = []
    for name, fn, args in tasks:
        path = ms.WORK / f"{stage}_{name}.csv"
        if not path.exists():
            todo.append((path, fn, args))
    log(stage, f"{len(todo)} tasks to run, {workers} workers x {jobs_each} threads")
    ctx = mp.get_context("spawn")  # a fresh process per worker: no OpenMP state inherited
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = [(path, pool.submit(fn, *args)) for path, fn, args in todo]
        for path, future in futures:
            frame = future.result()
            frame.to_csv(path.with_suffix(".tmp"), index=False)
            path.with_suffix(".tmp").replace(path)
            log("wrote", path.name)


def collect(stage):
    files = sorted(ms.WORK.glob(f"{stage}_*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("stage", choices=["prepare", "policy", "grid", "quotes"])
    p.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    p.add_argument("--folds", nargs="+", default=FOLDS)
    p.add_argument("--models", nargs="+", default=ms.MODELS)
    p.add_argument("--strategies", nargs="+", default=ms.STRATEGIES)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--policy", help="policy for grid and quotes (default: the logged choice)")
    p.add_argument("--work", help="directory for the task files (default data/processed/stage02)")
    a = p.parse_args()
    if a.work:
        ms.WORK = Path(a.work)
    if a.stage == "prepare":
        cfg, _ = ms.load_configs()
        ms.load_panel(15, cfg)
        log("feature cache ready")
        return
    cells = [(h, f) for h in a.horizons for f in a.folds]
    if a.stage == "policy":
        tasks = [(f"h{h}_{f}", task_policy, (h, f, a.threads)) for h, f in cells]
    else:
        import json

        policy = (
            a.policy
            or json.loads((ms.ROOT / "results" / "models" / "policy-choice.json").read_text())[
                "policy"
            ]
        )
        if a.stage == "grid":
            tasks = [
                (f"h{h}_{f}", task_grid, (h, f, a.threads, policy, a.models, a.strategies))
                for h, f in cells
            ]
        else:
            frozen = {
                h: json.loads((ms.ROOT / "configs" / "frozen" / f"h{h}.json").read_text())["spec"]
                for h in a.horizons
            }
            tasks = [
                (f"h{h}_{f}", task_quotes, (h, f, a.threads, policy, frozen[h])) for h, f in cells
            ]
    run_tasks(a.stage, tasks, a.threads, a.workers)


if __name__ == "__main__":
    main()
