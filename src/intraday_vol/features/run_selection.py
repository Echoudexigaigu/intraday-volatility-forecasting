"""Build the Section 4 features and run the feature-selection experiments.

Run from the project root after notebooks/02_preprocessing.ipynb has
published a build:

    python -m intraday_vol.features.run_selection                 # all stages
    python -m intraday_vol.features.run_selection --stage build   # features only

Stages
  build    write data/features/builds/<build_id>/predictors.parquet
  windows  rolling-window size experiment  -> results/feature_selection/window_experiment.csv
  select   forward stepwise, lasso, elastic net, ridge and random forest on
           each fold and horizon            -> results/feature_selection/*.csv
                                               configs/selected_features.yaml

Only rows whose target window ends before the July test are used.
"""

import argparse
import time

import numpy as np
import pandas as pd
import yaml

from intraday_vol.config import ROOT
from intraday_vol.data.ingest import active_build
from intraday_vol.features import selection as sel
from intraday_vol.features.build import (
    build_feature_table,
    feature_config,
    feature_dir,
    load_bars,
    load_feature_table,
    save_feature_table,
)
from intraday_vol.validation.folds import expanding_window_folds, inner_split

OUT = ROOT / "results" / "feature_selection"


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def modeling_rows(table, targets, horizon, cfg):
    """Rows with a valid strict label whose window ends before the July test."""
    y_col, rv_col = f"y_{horizon}", f"rv_fwd_{horizon}"
    data = table.merge(
        targets[["asset", "timestamp", y_col, rv_col]],
        on=["asset", "timestamp"],
        validate="one_to_one",
    )
    keep = data[y_col].notna()
    if cfg["feature_selection"]["drop_zero_rv"]:
        keep &= data[rv_col].gt(0)
    test_start = pd.Timestamp(cfg["validation"]["final_test_start"], tz=cfg["data"]["timezone"])
    keep &= data.timestamp + pd.Timedelta(minutes=horizon) < test_start
    return data[keep].reset_index(drop=True)


def arrays(data, features, horizon):
    X = data[features].to_numpy(np.float64)
    return X, data[f"y_{horizon}"].to_numpy(), data[f"rv_{horizon}"].to_numpy(np.float64)


def stage_build(cfg, run_dir):
    fcfg = feature_config(cfg)
    table, groups = build_feature_table(load_bars(run_dir, cfg["data"]["assets"]), fcfg)
    out = feature_dir(ROOT, cfg, run_dir.name)
    save_feature_table(table, groups, fcfg, out)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"feature": list(groups), "group": list(groups.values())}).to_csv(
        OUT / "feature_list.csv", index=False
    )
    log(f"features: {table.shape[0]} rows x {len(groups)} predictors -> {out}")


def window_label(cand):
    return "/".join(map(str, cand["rolling_windows"])) + f" (long {cand['long_window']})"


def stage_windows(cfg, run_dir, targets, horizons, n_jobs, only=None):
    """Ridge and random forest on each window candidate, fold and horizon.

    `only` (candidate indices) reruns some candidates and keeps the others'
    earlier results.
    """
    bars = load_bars(run_dir, cfg["data"]["assets"])
    candidates = cfg["feature_selection"]["window_candidates"]
    rows = []
    for cand in [candidates[i] for i in (only or range(len(candidates)))]:
        label = window_label(cand)
        table, groups = build_feature_table(bars, feature_config(cfg, **cand))
        features = list(groups)
        for h in horizons:
            data = modeling_rows(table, targets, h, cfg)
            X, y, baseline = arrays(data, features, h)
            for fold in expanding_window_folds(data.timestamp, h, cfg):
                tr, va = fold.train, fold.score
                base = np.where(np.isnan(baseline[va]), y[tr].mean(), baseline[va])
                t_train = data.timestamp[tr].reset_index(drop=True)
                i_tr, i_va = inner_split(t_train, np.ones(len(t_train), bool), h)
                inner = sel.Standardized(X[tr][i_tr], y[tr][i_tr])
                alpha, _ = sel.tune_penalty(
                    "ridge", inner, X[tr][i_va], y[tr][i_va], t_train[i_va].dt.date.to_numpy()
                )
                full = sel.Standardized(X[tr], y[tr])
                coef = sel.fit_penalized("ridge", full, alpha)
                ridge_pred = full.y_mean + full.transform(X[va]) @ coef
                forest = sel.random_forest(X[tr], y[tr], n_jobs=n_jobs)
                for method, pred in [
                    ("ridge", ridge_pred),
                    ("random_forest", forest.predict(X[va])),
                ]:
                    rows.append(
                        {
                            "windows": label,
                            "n_features": len(features),
                            "horizon": h,
                            "fold": fold.name,
                            "method": method,
                            **sel.scores(y[va], pred, base),
                        }
                    )
                log(
                    "windows",
                    label,
                    h,
                    fold.name,
                    f"ridge rmse {rows[-2]['rmse']:.4f}",
                    f"rf rmse {rows[-1]['rmse']:.4f}",
                )
    result = pd.DataFrame(rows)
    path = OUT / "window_experiment.csv"
    if only and path.exists():
        earlier = pd.read_csv(path)
        result = pd.concat(
            [earlier[~earlier.windows.isin(result.windows)], result], ignore_index=True
        )
    order = {window_label(c): i for i, c in enumerate(candidates)}
    result = result.sort_values("windows", key=lambda s: s.map(order), kind="stable")
    result.to_csv(path, index=False)
    summary = result.groupby(["windows", "method", "horizon"]).rmse.mean().unstack()
    log("mean validation RMSE by window set\n" + summary.round(4).to_string())


def stage_select(cfg, run_dir, targets, horizons, n_jobs):
    table, groups = load_feature_table(feature_dir(ROOT, cfg, run_dir.name))
    features = list(groups)
    fs = cfg["feature_selection"]
    metrics, tables, curves, summaries = [], [], [], []
    for h in horizons:
        data = modeling_rows(table, targets, h, cfg)
        X, y, baseline = arrays(data, features, h)
        folds = expanding_window_folds(data.timestamp, h, cfg)
        horizon_tables = []
        for fold in folds:
            log(f"select h={h} {fold.name}: train {fold.train.sum()} valid {fold.score.sum()}")
            rows, part, curve = sel.run_fold(
                X,
                y,
                baseline,
                data.timestamp,
                fold,
                h,
                features,
                inner_split,
                n_jobs=n_jobs,
                seed=cfg["compute"]["random_seed"],
            )
            metrics.extend(rows)
            horizon_tables.append(part)
            curves.append(
                pd.DataFrame(
                    {
                        "fold": fold.name,
                        "horizon": h,
                        "step": np.arange(1, len(curve) + 1),
                        "heldout_mse": curve,
                    }
                )
            )
            log(
                pd.DataFrame(rows)[["method", "n_features", "rmse", "r2_vs_baseline"]]
                .round(4)
                .to_string()
            )
        horizon_tables = pd.concat(horizon_tables, ignore_index=True)
        summary = sel.consensus(
            horizon_tables, groups, fs["linear_min_folds"], fs["tree_importance_share"]
        )
        # Collinearity (VIF) of the recommended linear set on the last training window.
        chosen = summary.index[summary.linear_set]
        cols = [features.index(f) for f in summary.loc[chosen, "feature"]]
        Xtr = sel.preprocessor().fit_transform(X[folds[-1].train][:, cols])
        values = sel.variance_inflation(Xtr)
        summary["vif"] = np.nan
        if len(values) == len(cols):
            summary.loc[chosen, "vif"] = values
        tables.append(horizon_tables)
        summaries.append(summary)
    tables = pd.concat(tables, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)

    pd.DataFrame(metrics).to_csv(OUT / "fold_metrics.csv", index=False)
    tables.to_csv(OUT / "fold_feature_scores.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(OUT / "forward_heldout_curves.csv", index=False)
    summary.to_csv(OUT / "feature_summary.csv", index=False)

    selected = {
        "source_build": run_dir.name,
        "feature_config": {
            k: cfg["features"][k] for k in ("windows", "rolling_windows", "long_window")
        },
        "rule": {
            "linear": f"nonzero lasso coefficient in >= {fs['linear_min_folds']} of 4 folds",
            "tree": f"top random-forest features covering {fs['tree_importance_share']:.0%} "
            "of mean importance",
        },
        "horizons": {},
    }
    for h, part in summary.groupby("horizon"):
        selected["horizons"][int(h)] = {
            "linear": part.loc[part.linear_set]
            .sort_values("mean_abs_lasso", ascending=False)
            .feature.tolist(),
            "tree": part.loc[part.tree_set].sort_values("rf_rank").feature.tolist(),
        }
    header = "# Generated by src/intraday_vol/features/run_selection.py. Do not edit by hand.\n"
    (ROOT / "configs" / "selected_features.yaml").write_text(
        header + yaml.safe_dump(selected, sort_keys=False), encoding="utf-8"
    )
    log("summary written to", OUT)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--stage", choices=["build", "windows", "select", "all"], default="all")
    parser.add_argument("--horizons", type=int, nargs="+")
    parser.add_argument("--n-jobs", type=int)
    parser.add_argument(
        "--window-candidates",
        type=int,
        nargs="+",
        help="indices of window candidates to (re)run; others keep earlier results",
    )
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
    horizons = args.horizons or cfg["target"]["horizons"]
    n_jobs = args.n_jobs or cfg["compute"]["n_jobs"]
    run_dir = active_build(ROOT, cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    log("preprocessing build", run_dir.name)
    targets = pd.read_parquet(run_dir / "features" / "targets.parquet")
    if args.stage in ("build", "all"):
        stage_build(cfg, run_dir)
    if args.stage in ("windows", "all"):
        stage_windows(cfg, run_dir, targets, horizons, n_jobs, only=args.window_candidates)
    if args.stage in ("select", "all"):
        stage_select(cfg, run_dir, targets, horizons, n_jobs)


if __name__ == "__main__":
    main()
