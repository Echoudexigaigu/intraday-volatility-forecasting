"""Imputation and time-of-day driver (matrix-factorization imputation, time-of-day adjustment).

    python -m intraday_vol.extras.run_imputation_tod anatomy   # where the missing cells are
    python -m intraday_vol.extras.run_imputation_tod recon     # MF against the median, hidden cells
    python -m intraday_vol.extras.run_imputation_tod fills     # MF values per fold (narrow, wide)
    python -m intraday_vol.extras.run_imputation_tod run mf mf_wide tod   # frozen pipeline
    python -m intraday_vol.extras.run_imputation_tod run control --horizons 5 --folds fold_4
    python -m intraday_vol.extras.report_imputation_tod        # tables, figures

A task is one (variant, horizon, fold); it writes
`data/processed/stage05/{variant}_h{h}_{fold}.parquet` (forecasts of the frozen members and of the
frozen model on the scored rows) and is skipped when that file exists. `control` refits the frozen
pipeline through the same code with nothing changed: it must reproduce extra-studies exactly.
Development folds 1 to 4 only; July is never read.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from intraday_vol.config import ROOT
from intraday_vol.data.ingest import active_build
from intraday_vol.extras import imputation_tod as et
from intraday_vol.models import study as ms

HORIZONS = [5, 15, 30]
FOLDS = ["fold_1", "fold_2", "fold_3", "fold_4"]
POLICY = "drop"
RANKS = (1, 3, 5)


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def fold_context(h, fold_name, jobs):
    """The model-grid and extra-studies context of one (horizon, fold) and its protocol fold."""
    cfg, settings = ms.load_configs()
    data, groups = ms.load_panel(h, cfg)
    fold = next(
        f for f in ms.protocol_folds(data[ms.KEYS], h, cfg, settings) if f.name == fold_name
    )
    ctx = ms.FoldContext(data, fold, h, cfg, settings, ms.POLICIES[POLICY], groups, jobs)
    return ctx, fold, cfg


def grid_and_flags(cfg):
    """Predictor table of every minute before the final period and the bar flags."""
    run_dir = active_build(ROOT, cfg)
    table, _ = ms.feature_cache(run_dir, cfg, False)
    assert table.timestamp.max() < ms._end(cfg, False), "a row from July was loaded"
    bars = ms._bars(run_dir, cfg, False, columns=et.FLAG_COLUMNS)
    return table, pd.concat(bars.values(), ignore_index=True)


def fill_path(kind, fold_name):
    return et.WORK / f"fill_{kind}_{fold_name}.parquet"


def make_fill(kind, fold_name):
    """MF values of the missing cells for one fold, computed once and read by the three horizons."""
    cfg, settings = ms.load_configs()
    data, groups = ms.load_panel(15, cfg)
    fold = next(
        f for f in ms.protocol_folds(data[ms.KEYS], 15, cfg, settings) if f.name == fold_name
    )
    table, flags = grid_and_flags(cfg)
    before = table.loc[table.timestamp < fold.start]
    features = et.mf_candidates(before, ms.all_features(groups), groups if kind == "wide" else None)
    fill, seconds = et.mf_fill(table, flags, features, fold.start, fold.end)
    fill.to_parquet(fill_path(kind, fold_name), index=False)
    log("fill", kind, fold_name, len(features), "features", f"{seconds:.0f}s")
    return {
        "kind": kind,
        "fold": fold_name,
        "n_features": len(features),
        "seconds": seconds,
        "features": features,
    }


def missing_cells(frame, features):
    return {
        a: int(g[features].replace([np.inf, -np.inf], np.nan).isna().to_numpy().sum())
        for a, g in frame.groupby("asset")
    }


def task(variant, h, fold_name, jobs):
    ctx, fold, cfg = fold_context(h, fold_name, jobs)
    cols = ms.all_features(ctx.groups)
    started = time.perf_counter()
    extra = {}
    if variant in ("mf", "mf_wide"):
        kind = "wide" if variant == "mf_wide" else "narrow"
        fill = pd.read_parquet(fill_path(kind, fold_name))
        features = [c for c in fill.columns if c not in ms.KEYS]
        info = fill_path(kind, fold_name).with_suffix(".json")
        mf_seconds = json.loads(info.read_text())["seconds"]
        before = {
            "train": missing_cells(ctx.train, features),
            "score": missing_cells(ctx.score, features),
        }
        ctx.train, filled_train = et.apply_fill(ctx.train, fill, features)
        ctx.score, filled_score = et.apply_fill(ctx.score, fill, features)
        rows = ctx.score.groupby("asset").size()
        extra = (
            pd.DataFrame(
                {
                    "rows_score": rows,
                    "missing_cells_train": pd.Series(before["train"]),
                    "filled_cells_train": filled_train,
                    "missing_cells_score": pd.Series(before["score"]),
                    "filled_cells_score": filled_score,
                }
            )
            .fillna(0)
            .rename_axis("asset")
            .reset_index()
        )
        extra = extra.assign(
            horizon=h, fold=fold_name, n_features=len(features), mf_seconds=mf_seconds
        )
        offset = 0.0
    elif variant == "tod":
        ctx.train, ctx.score, offset, target_profile = et.adjust(ctx.train, ctx.score, cols)
        shapes, _ = target_profile
        extra = pd.DataFrame(
            [
                {"asset": a, "bin": b, "shape": v, "horizon": h, "fold": fold_name}
                for a, s in shapes.items()
                for b, v in enumerate(s)
            ]
        )
    elif variant == "control":
        offset = 0.0
    else:
        raise ValueError(variant)
    preds, chosen = et.fit_members(ctx, cols, h)
    floor = np.log(ctx.settings["epsilon"])
    preds = {k: np.maximum(v + offset, floor) for k, v in preds.items()}
    out = ctx.score[["asset", "timestamp", "rv"]].reset_index(drop=True)
    out["y"] = np.log(out.rv + ctx.settings["epsilon"])
    for k, v in preds.items():
        out[k] = v
    out["frozen"] = et.frozen_forecast(preds)
    out["base"] = ctx.base
    seconds = time.perf_counter() - started
    log(
        h,
        fold_name,
        variant,
        f"frozen RMSE {np.sqrt(np.mean((out.y - out.frozen) ** 2)):.4f}",
        f"{seconds:.0f}s",
    )
    return (
        out.assign(
            horizon=h, fold=fold_name, variant=variant, seconds=seconds, chosen=json.dumps(chosen)
        ),
        extra,
    )


def run(variants, horizons, folds, workers, jobs):
    et.WORK.mkdir(parents=True, exist_ok=True)
    todo = [
        (v, h, f)
        for v in variants
        for f in reversed(folds)
        for h in horizons
        if not (et.WORK / f"{v}_h{h}_{f}.parquet").exists()
    ]
    log(f"{len(todo)} tasks, {workers} workers x {jobs} threads")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [(v, h, f, pool.submit(task, v, h, f, jobs)) for v, h, f in todo]
        for v, h, f, future in futures:
            pred, extra = future.result()
            if len(extra):
                extra.to_csv(et.WORK / f"{v}_extra_h{h}_{f}.csv", index=False)
            tmp = et.WORK / f"{v}_h{h}_{f}.tmp"
            pred.to_parquet(tmp, index=False)
            tmp.replace(et.WORK / f"{v}_h{h}_{f}.parquet")  # written last: marks it done
            log("wrote", v, h, f)


# ----- diagnostics that do not need the models ----------------------------------------------


def anatomy():
    """Every missing cell of the candidate features in the H = 15 development panel, by cause."""
    cfg, _settings = ms.load_configs()
    data, groups = ms.load_panel(15, cfg)
    table, flags = grid_and_flags(cfg)
    features = et.mf_candidates(table, ms.all_features(groups))
    grid = table[[*ms.KEYS, *features]].reset_index(drop=True)
    merged = et.with_flags(grid, flags)
    panel_index = pd.MultiIndex.from_frame(data[ms.KEYS])
    first = (et.minute_of_day(data.timestamp) == et.OPEN_MINUTE).to_numpy()
    rows = []
    for c in features:
        wide = grid.assign(v=grid[c].replace([np.inf, -np.inf], np.nan)).pivot(
            index="timestamp", columns="asset", values="v"
        )
        peers = wide.notna().sum(axis=1).reindex(data.timestamp).to_numpy()
        eligible = pd.Series(
            et.eligibility(merged, c), index=pd.MultiIndex.from_frame(grid[ms.KEYS])
        )
        ok = eligible.reindex(panel_index).fillna(False).to_numpy()
        missing = data[c].replace([np.inf, -np.inf], np.nan).isna().to_numpy()
        cause = np.select(
            [~missing, first, ~ok, peers >= et.MF_RANK],
            [
                "observed",
                "first minute of the session",
                "not eligible (no trade or quote at the origin, or window not yet filled)",
                "eligible, peers observed (MF fills)",
            ],
            default="eligible, peers also missing",
        )
        part = pd.DataFrame({"feature": c, "asset": data.asset.to_numpy(), "cause": cause})
        rows.append(
            part[part.cause != "observed"]
            .groupby(["feature", "asset", "cause"])
            .size()
            .rename("cells")
            .reset_index()
        )
    out = pd.concat(rows, ignore_index=True)
    out = out.assign(
        rows_in_panel=out.asset.map(data.groupby("asset").size()), n_features=len(features)
    )
    out.to_csv(et.WORK / "anatomy.csv", index=False)
    log("anatomy", len(features), "features", out.groupby("cause").cells.sum().to_dict())


def fills(workers):
    et.WORK.mkdir(parents=True, exist_ok=True)
    todo = [(k, f) for k in ("narrow", "wide") for f in FOLDS if not fill_path(k, f).exists()]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        for (k, f), future in [((k, f), pool.submit(make_fill, k, f)) for k, f in todo]:
            info = future.result()
            fill_path(k, f).with_suffix(".json").write_text(json.dumps(info))


def recon():
    et.WORK.mkdir(parents=True, exist_ok=True)
    frames = []
    for name in FOLDS:
        ctx, fold, cfg = fold_context(15, name, 2)
        table, flags = grid_and_flags(cfg)
        before = table.loc[table.timestamp < fold.start]
        features = et.mf_candidates(before, ms.all_features(ctx.groups))
        for rank in RANKS:
            cells = et.reconstruction(table, flags, features, fold.start, fold.end, rank=rank)
            cells = cells.assign(
                se_mf=(cells.truth - cells.mf) ** 2,
                se_asset=(cells.truth - cells.asset_median) ** 2,
                se_pooled=(cells.truth - cells.pooled_median) ** 2,
            )
            agg = cells.groupby(["feature", "asset"])[["se_mf", "se_asset", "se_pooled"]].agg(
                ["sum", "count"]
            )
            agg.columns = [f"{a}_{b}" for a, b in agg.columns]
            agg = agg.reset_index().rename(columns={"se_mf_count": "cells"})
            agg = agg.drop(columns=["se_asset_count", "se_pooled_count"])
            frames.append(agg.assign(fold=name, rank=rank))
            log("recon", name, "rank", rank, len(cells), "hidden cells")
    pd.concat(frames, ignore_index=True).to_csv(et.WORK / "recon.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("stage", choices=["anatomy", "recon", "fills", "run"])
    p.add_argument("variants", nargs="*", choices=["mf", "mf_wide", "tod", "control"])
    p.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    p.add_argument("--folds", nargs="+", default=FOLDS)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.stage == "anatomy":
        anatomy()
    elif a.stage == "recon":
        recon()
    elif a.stage == "fills":
        fills(a.workers)
    else:
        run(a.variants, a.horizons, a.folds, a.workers, a.threads)


if __name__ == "__main__":
    main()
