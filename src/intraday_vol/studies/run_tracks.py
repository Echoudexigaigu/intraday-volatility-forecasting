"""Stage 04 driver: HAR-RV, ensemble and SHAP inputs on the development folds.

    .venv/bin/python -m intraday_vol.studies.run_tracks har_table  # HAR regressors (July filtered)
    .venv/bin/python -m intraday_vol.studies.run_tracks run  # 12 tasks, one per horizon x fold
    .venv/bin/python -m intraday_vol.studies.report_tracks             # tables, figures, tests

Each task writes, in data/processed/stage04/, `pred_h{h}_{fold}.parquet` (forecasts of the baseline,
XGBoost, ridge, ensemble, HAR and per-asset HAR on the scored rows), `metrics_...csv` and
`shap_...npz`; it is skipped when its parquet exists. Folds 1 to 4 only, as in stage 02.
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
from intraday_vol.studies import model_study as ms
from intraday_vol.studies import tracks

HORIZONS = [5, 15, 30]
FOLDS = ["fold_1", "fold_2", "fold_3", "fold_4"]
POLICY = "drop"  # D-017, written in the frozen files
N_CONTRIB, N_INTERACT = 20_000, 3_000
SEED = 42


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def har_path(h):
    return tracks.WORK / f"har_h{h}.parquet"


def build_har_tables():
    cfg, _ = ms.load_configs()
    run_dir = active_build(ROOT, cfg)
    bars = ms._bars(run_dir, cfg, False, columns=tracks.BAR_COLUMNS)  # July filtered at read
    tracks.WORK.mkdir(parents=True, exist_ok=True)
    for h in HORIZONS:
        table = tracks.har_table(bars, h)
        assert table.timestamp.max() < ms._end(cfg, False)
        table.to_parquet(har_path(h), index=False)
        log(
            "har table",
            h,
            table.shape,
            "share of NaN per column:",
            table[tracks.HAR_COLUMNS].isna().mean().round(3).to_dict(),
        )


def task(h, fold_name, jobs):
    frozen = json.loads((ms.ROOT / "validation_part/frozen" / f"h{h}.json").read_text())
    stage02 = frozen.get("replaces", frozen)["spec"]  # D-025 replaced XGBoost at H = 15, 30
    assert stage02 == {"model": "xgboost", "strategy": "pooled", "features": "all"}
    ctx = next(c for _n, c in ms.fold_contexts(h, POLICY, jobs, only=[fold_name]))
    cols = ms.all_features(ctx.groups)
    table = pd.read_parquet(har_path(h))
    train_har = pd.concat(
        [ctx.train.reset_index(drop=True), tracks.join_har(ctx.train, table)], axis=1
    )
    score_har = pd.concat(
        [ctx.score.reset_index(drop=True), tracks.join_har(ctx.score, table)], axis=1
    )
    out = ctx.score[["asset", "timestamp", "rv", "y"]].reset_index(drop=True)
    out["base"] = ctx.base
    rows = [ctx.baseline_row()]
    for kind in ("xgboost", "ridge"):
        row = ctx.candidate(kind, "pooled", "all")
        rows.append(row)
        out[kind] = ctx.last_result.pred.to_numpy()
        if kind == "xgboost":
            chosen = json.loads(row["params"])
    out["ensemble"] = 0.5 * (out.xgboost + out.ridge)
    floor_eps = ctx.policy.epsilon
    out["har"] = tracks.fit_har(train_har, score_har, floor_eps)
    out["har_asset"] = tracks.fit_har(train_har, score_har, floor_eps, per_asset=True)
    out["har_team"] = tracks.fit_har(
        train_har, score_har, floor_eps, columns=tracks.HAR_TEAM_COLUMNS
    )  # sensitivity, not ranked
    rows += [
        {
            "model": "ensemble",
            "strategy": "pooled",
            "features": "all",
            "pool": "all",
            **ctx.metrics(out.ensemble.to_numpy()),
        },
        {
            "model": "har",
            "strategy": "pooled",
            "features": "fixed",
            "pool": "all",
            **ctx.metrics(out.har.to_numpy()),
        },
        {
            "model": "har",
            "strategy": "per_asset",
            "features": "fixed",
            "pool": "all",
            **ctx.metrics(out.har_asset.to_numpy()),
        },
        {
            "model": "har_team_windows",
            "strategy": "pooled",
            "features": "fixed",
            "pool": "all",
            **ctx.metrics(out.har_team.to_numpy()),
        },
    ]
    metrics = pd.DataFrame(rows).assign(horizon=h, fold=fold_name, policy=POLICY)
    for name in ("har", "har_asset", "ensemble"):
        log(
            h,
            fold_name,
            name,
            f"{np.sqrt(np.mean((out.y - out[name]) ** 2)):.4f}",
            "xgboost",
            f"{np.sqrt(np.mean((out.y - out.xgboost) ** 2)):.4f}",
        )

    # SHAP of the frozen XGBoost, refitted with the same parameters, rounds and seeds
    model, z = tracks.fit_frozen_xgboost(ctx, cols, chosen)
    refit = np.maximum(model.predict(z), np.log(ctx.settings["epsilon"]))
    gap = float(np.max(np.abs(refit - out.xgboost.to_numpy())))
    assert gap < 1e-3, f"refit differs from the stage 02 fit by {gap}"
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(len(z), size=min(N_CONTRIB, len(z)), replace=False))
    zs, assets = z[pick], out.asset.to_numpy()[pick]
    contrib = tracks.tree_shap(model, zs).astype(np.float32)
    volume = [i for i, c in enumerate(cols) if tracks.is_volume_feature(c)]
    delta = np.empty((len(zs), len(volume)), np.float32)
    for k, j in enumerate(volume):
        lo = tracks.asset_quantile_swap(zs, assets, j, 0.10)
        hi = tracks.asset_quantile_swap(zs, assets, j, 0.90)
        delta[:, k] = model.predict(hi) - model.predict(lo)
    sub = np.sort(rng.choice(len(zs), size=min(N_INTERACT, len(zs)), replace=False))
    total, count = np.zeros((len(cols) + 1,) * 2), 0
    for part in np.array_split(sub, max(1, len(sub) // 500)):
        inter = tracks.tree_shap(model, zs[part], interactions=True)
        total += np.abs(inter).sum(0)
        count += len(part)
    np.savez_compressed(
        tracks.WORK / f"shap_h{h}_{fold_name}.npz",
        columns=np.array(cols),
        pick=pick,
        asset=assets,
        timestamp=out.timestamp.to_numpy()[pick].astype("datetime64[ns]"),
        z=zs,
        contrib=contrib,
        volume_columns=np.array([cols[j] for j in volume]),
        delta=delta,
        interaction_abs_mean=total / count,
        n_interaction=count,
        refit_gap=gap,
        chosen=json.dumps(chosen),
    )
    metrics.to_csv(tracks.WORK / f"metrics_h{h}_{fold_name}.csv", index=False)
    return out.assign(horizon=h, fold=fold_name)


def run(horizons, folds, workers, jobs):
    todo = [
        (h, f)
        for f in reversed(folds)
        for h in horizons
        if not (tracks.WORK / f"pred_h{h}_{f}.parquet").exists()
    ]
    log(f"{len(todo)} tasks, {workers} workers x {jobs} threads")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [(h, f, pool.submit(task, h, f, jobs)) for h, f in todo]
        for h, f, future in futures:
            pred = future.result()
            tmp = tracks.WORK / f"pred_h{h}_{f}.tmp"
            pred.to_parquet(tmp, index=False)
            tmp.replace(tracks.WORK / f"pred_h{h}_{f}.parquet")  # written last: marks it done
            log("wrote", h, f)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("stage", choices=["har_table", "run"])
    p.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    p.add_argument("--folds", nargs="+", default=FOLDS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.stage == "har_table":
        build_har_tables()
    else:
        run(a.horizons, a.folds, a.workers, a.threads)


if __name__ == "__main__":
    main()
