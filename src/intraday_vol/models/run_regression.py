"""Run core regression experiments from the project root."""

import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
import yaml

from intraday_vol.config import ROOT
from intraday_vol.data.ingest import active_build
from intraday_vol.evaluation.breakdowns import evaluate_predictions
from intraday_vol.evaluation.metrics import (
    residual_calibration,
    variance_floor,
    variance_predictions,
)
from intraday_vol.features.build import feature_dir, load_feature_table
from intraday_vol.models.baseline import benchmark, historical_rv
from intraday_vol.models.fit import strategy_predictions, tune_pooled
from intraday_vol.validation.folds import expanding_window_folds


def load_panel(cfg, horizon, epsilon, table, run_dir, include_test):
    target = "rv_fwd_" + str(horizon)
    targets = pd.read_parquet(
        run_dir / "features" / "targets.parquet", columns=["asset", "timestamp", target]
    )
    past = pd.concat(
        [
            historical_rv(
                pd.read_parquet(
                    run_dir / "bars" / (a + ".parquet"),
                    columns=["asset", "timestamp", "trade_close", "has_trade", "excluded_interval"],
                ),
                horizon,
            )
            for a in cfg["data"]["assets"]
        ],
        ignore_index=True,
    )
    data = table.merge(targets, on=["asset", "timestamp"], validate="one_to_one")
    if len(data) != len(table) or len(data) != len(targets):
        raise ValueError("Predictor and target grids differ")
    data = data.merge(past, on=["asset", "timestamp"], validate="one_to_one")
    if len(data) != len(table):
        raise ValueError("Historical RV grid differs")
    data = data.rename(columns={target: "rv"})
    end = cfg["validation"]["final_test_end_exclusive" if include_test else "final_test_start"]
    end = pd.Timestamp(end, tz=cfg["data"]["timezone"])
    keep = (
        np.isfinite(data.rv)
        & data.rv.ge(0)
        & (data.timestamp + pd.Timedelta(minutes=horizon) < end)
    )
    data = data.loc[keep].reset_index(drop=True)
    data["y"] = np.log(data.rv + epsilon)
    return data


def save_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    df.to_csv(temp, index=False)
    temp.replace(path)


def attach_benchmarks(pred, score, base, mean, available, train):
    pred["baseline"] = base
    pred["mean_benchmark"] = mean
    pred["baseline_observed"] = available
    pred["time_block"] = score.timestamp.dt.floor("30min").dt.strftime("%H:%M").to_numpy()
    cut = score.asset.map(train.groupby("asset").rv.quantile(0.9)).fillna(train.rv.quantile(0.9))
    pred["regime"] = np.where(score.rv.to_numpy() > cut.to_numpy(), "high", "normal")
    return pred


def selected_columns(selected, h, kind, all_columns):
    family = "tree" if kind == "xgboost" else "linear"
    cols = selected["horizons"][h][family]
    if not cols or set(cols) - set(all_columns):
        raise ValueError("Selected feature schema mismatch")
    return cols


def run(args):
    cfg = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
    settings = yaml.safe_load((ROOT / "configs/modeling.yaml").read_text())
    for k in ("epsilon", "n_jobs", "device"):
        v = getattr(args, k)
        if v is not None:
            settings[k] = v
    if not np.isfinite(settings["epsilon"]) or settings["epsilon"] <= 0:
        raise ValueError("epsilon must be positive")
    if args.pilot:
        args.horizons, args.folds, args.strategies, args.features = (
            [15],
            ["fold_1"],
            ["pooled"],
            ["all"],
        )
        settings["xgb_candidates"] = settings["xgb_candidates"][:2]
        settings["max_rounds"] = min(settings["max_rounds"], 200)
    if args.final_test:
        raise SystemExit(
            "the final period is run once, by `python -m intraday_vol.validation.final`"
        )
    if args.final_test and (args.pilot or args.folds):
        raise ValueError("Final test is a separate explicit run")
    run_dir = active_build(ROOT, cfg)
    fdir = feature_dir(ROOT, cfg, run_dir.name)
    table, groups = load_feature_table(fdir)
    selected = yaml.safe_load((ROOT / "configs/selected_features.yaml").read_text())
    manifest = json.loads((fdir / "manifest.json").read_text())
    for k in ("windows", "rolling_windows", "long_window"):
        if manifest["config"][k] != selected["feature_config"][k]:
            raise ValueError("Feature configuration does not match selected feature list")
    columns = list(groups)
    if set(table.columns) != set(columns) | {"asset", "timestamp"}:
        raise ValueError("Unexpected predictor columns")
    if args.exclude_group:
        columns = [c for c in columns if groups[c] not in args.exclude_group]
        if "selected" in args.features:
            raise ValueError("Ablation currently requires all features")
    provenance = {
        "build_id": run_dir.name,
        "feature_manifest": manifest,
        "selected": selected,
        "settings": settings,
        "args": vars(args),
        "experiment_config": cfg,
    }
    key = hashlib.sha256(json.dumps(provenance, sort_keys=True, default=str).encode()).hexdigest()[
        :12
    ]
    out = ROOT / "results" / "regression" / key
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(json.dumps(provenance, indent=2, default=str))
    print("RUN", key, "BUILD", run_dir.name, "OUTPUT", out, flush=True)
    for h in args.horizons:
        data = load_panel(cfg, h, settings["epsilon"], table, run_dir, args.final_test)
        for fold in expanding_window_folds(data.timestamp, h, cfg, include_test=args.final_test):
            if args.final_test != (fold.name == "july_test"):
                continue
            if args.folds and fold.name not in args.folds:
                continue
            train, eligible = data.loc[fold.train], data.loc[fold.score]
            counts = train.groupby("asset").size()
            score = eligible.loc[eligible.asset.map(counts).fillna(0) >= settings["min_train_rows"]]
            if score.empty:
                raise ValueError("No common scoring support")
            coverage = pd.DataFrame({"asset": cfg["data"]["assets"]})
            coverage["train_rows"] = coverage.asset.map(counts).fillna(0).astype(int)
            coverage["eligible_rows"] = (
                coverage.asset.map(eligible.groupby("asset").size()).fillna(0).astype(int)
            )
            coverage["scored_rows"] = (
                coverage.asset.map(score.groupby("asset").size()).fillna(0).astype(int)
            )
            save_csv(coverage, out / f"{fold.name}_h{h}_coverage.csv")
            base, mean, available = benchmark(train, score, settings["epsilon"])
            floor = variance_floor(train.rv, settings["variance_floor_quantile"])

            def record(pred, stem, meta):
                pred = attach_benchmarks(pred, score, base, mean, available, train)
                rows = [
                    {
                        **meta,
                        "horizon": h,
                        "fold": fold.name,
                        "floor": floor,
                        "eligible_rows": len(eligible),
                        "common_rows": len(score),
                        **row,
                    }
                    for row in evaluate_predictions(
                        pred, settings["epsilon"], floor, settings["reference_epsilon"]
                    )
                ]
                if args.save_predictions:
                    p = ROOT / "results/predictions" / key / (stem + ".parquet")
                    p.parent.mkdir(parents=True, exist_ok=True)
                    pred.to_parquet(p, index=False)
                save_csv(pd.DataFrame(rows), out / (stem + "_metrics.csv"))

            bp = score[["asset", "timestamp", "rv", "y"]].copy()
            for name, p in [("historical_volatility", base), ("historical_mean", mean)]:
                bp["pred"] = p
                bp["variance_direct"] = variance_predictions(
                    p, settings["epsilon"], residual_calibration([])
                )["direct"]
                record(
                    bp.copy(),
                    f"{fold.name}_h{h}_{name}",
                    {
                        "model": name,
                        "strategy": "benchmark",
                        "features": "none",
                        "runtime_seconds": 0,
                    },
                )
            for mode in args.features:
                for kind in args.models:
                    cols = (
                        columns if mode == "all" else selected_columns(selected, h, kind, columns)
                    )
                    pending = [
                        s
                        for s in args.strategies
                        if not (out / f"{fold.name}_h{h}_{mode}_{kind}_{s}_metrics.csv").exists()
                    ]
                    if not pending:
                        continue
                    start = time.perf_counter()
                    chosen = tune_pooled(train, cols, kind, h, settings)
                    tune_seconds = time.perf_counter() - start
                    for strategy in pending:
                        start = time.perf_counter()
                        stem = f"{fold.name}_h{h}_{mode}_{kind}_{strategy}"
                        pred, details = strategy_predictions(
                            train, score, cols, strategy, kind, h, settings, chosen
                        )
                        meta = {
                            "model": kind,
                            "strategy": strategy,
                            "features": mode,
                            "n_features": len(cols),
                            "runtime_seconds": time.perf_counter() - start,
                            "pooled_tuning_seconds": tune_seconds,
                            "protocol": "development"
                            if mode == "selected" and not args.final_test
                            else (
                                "final_test" if args.final_test else "temporal_cv_fixed_features"
                            ),
                        }
                        save_csv(pd.DataFrame(details), out / (stem + "_fit_details.csv"))
                        (out / (stem + "_parameters.json")).write_text(json.dumps(chosen, indent=2))
                        record(pred, stem, meta)
                        print(stem, "done", round(meta["runtime_seconds"], 2), "s", flush=True)
    metric_files = sorted(out.glob("*_metrics.csv"))
    if metric_files:
        save_csv(
            pd.concat([pd.read_csv(p) for p in metric_files], ignore_index=True),
            out / "summary.csv",
        )
    print("Summary:", out / "summary.csv", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--final-test", action="store_true")
    p.add_argument("--horizons", nargs="+", type=int, choices=[5, 15, 30], default=[5, 15, 30])
    p.add_argument("--folds", nargs="+", choices=["fold_1", "fold_2", "fold_3", "fold_4"])
    p.add_argument(
        "--models",
        nargs="+",
        choices=["ridge", "lasso", "xgboost"],
        default=["ridge", "lasso", "xgboost"],
    )
    p.add_argument(
        "--strategies",
        nargs="+",
        choices=["per_asset", "pooled", "pooled_with_asset_id"],
        default=["per_asset", "pooled", "pooled_with_asset_id"],
    )
    p.add_argument(
        "--features", nargs="+", choices=["all", "selected"], default=["all", "selected"]
    )
    p.add_argument(
        "--exclude-group",
        nargs="+",
        choices=["price", "activity", "liquidity", "calendar", "cross_asset"],
    )
    p.add_argument("--epsilon", type=float)
    p.add_argument("--n-jobs", type=int)
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--save-predictions", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
