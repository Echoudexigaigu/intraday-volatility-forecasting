"""Bounded development experiments for notebooks 06--08.

All fit statistics use outer training only. MF operates on unknown missing
derived predictors, never on raw prices, volume, or targets. Existing upstream
business rules are not silently altered.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, recall_score

from intraday_vol.config import ROOT, load_configs
from intraday_vol.data.ingest import active_build
from intraday_vol.evaluation.metrics import (
    regression_metrics,
    variance_floor,
    variance_predictions,
)
from intraday_vol.features.build import (
    build_feature_table,
    feature_config,
    feature_dir,
    load_bars,
    load_feature_table,
)
from intraday_vol.models.baseline import benchmark, historical_rv
from intraday_vol.models.fit import fit_predict, matrices, predict, tune_pooled
from intraday_vol.models.linear import make_linear
from intraday_vol.models.strategies import FeatureTransform
from intraday_vol.validation.folds import expanding_window_folds


def context():
    """(root, experiment settings, modeling settings, active build directory)."""
    cfg, settings = load_configs()
    return ROOT, cfg, settings, active_build(ROOT, cfg)


def load_panel(cfg, horizon, epsilon, table, run_dir, include_test):
    """Predictors, past RV and the strict target of one horizon; windows stay before the end."""
    target = f"rv_fwd_{horizon}"
    targets = pd.read_parquet(
        run_dir / "features" / "targets.parquet", columns=["asset", "timestamp", target]
    )
    past = pd.concat(
        [
            historical_rv(
                pd.read_parquet(
                    run_dir / "bars" / f"{a}.parquet",
                    columns=["asset", "timestamp", "trade_close", "has_trade", "excluded_interval"],
                ),
                horizon,
            )
            for a in cfg["data"]["assets"]
        ],
        ignore_index=True,
    )
    data = table.merge(targets, on=["asset", "timestamp"], validate="one_to_one")
    data = data.merge(past, on=["asset", "timestamp"], validate="one_to_one")
    if len(data) != len(table):
        raise ValueError("Predictor, target and historical RV grids differ")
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


def dev_split(h=15, fold_name="fold_2", epsilon=None, window=None):
    root, cfg, s, build = context()
    if epsilon is not None:
        s["epsilon"] = float(epsilon)
    if window is None:
        table, groups = load_feature_table(feature_dir(root, cfg, build.name))
    else:
        table, groups = build_feature_table(
            load_bars(build, cfg["data"]["assets"]), feature_config(cfg, **window)
        )
    d = load_panel(cfg, h, s["epsilon"], table, build, False)
    fold = next(f for f in expanding_window_folds(d.timestamp, h, cfg) if f.name == fold_name)
    tr, va = d.loc[fold.train].copy(), d.loc[fold.score].copy()
    counts = tr.groupby("asset").size()
    va = va.loc[va.asset.map(counts).fillna(0) >= s["min_train_rows"]].copy()
    return tr, va, groups, s


def score_regression(tr, va, cols, s, h, kind="ridge", chosen=None):
    chosen = chosen or tune_pooled(tr, cols, kind, h, s)
    pred, cal, _ = fit_predict(tr, va, cols, "pooled", kind, h, s, chosen)
    base, mean, _ = benchmark(tr, va, s["epsilon"])
    floor = variance_floor(tr.rv, s["variance_floor_quantile"])
    return regression_metrics(
        va.rv,
        pred,
        base,
        mean,
        s["epsilon"],
        floor,
        variance_predictions(pred, s["epsilon"], cal),
        s["reference_epsilon"],
    )


def window_comparison(h=15, fold_name="fold_2", epsilon=None):
    _, cfg, _, _ = context()
    rows = []
    for label, window in [
        (
            "short",
            {
                "windows": [1, 5],
                "rolling_windows": [5],
                "long_window": 5,
                "ratio_short_windows": [1],
            },
        ),
        ("full", None),
    ]:
        tr, va, g, s = dev_split(h, fold_name, epsilon, window)
        rows.append(
            {
                "window": label,
                "horizon": h,
                "fold": fold_name,
                "features": len(g),
                **score_regression(tr, va, list(g), s, h),
            }
        )
    return pd.DataFrame(rows)


class CrossAssetMF:
    """Regularized alternating least squares over observed cells.
    Transform each timestamp independently with frozen asset loadings.
    """

    def __init__(self, rank=3, reg=0.1, iterations=8, seed=42):
        self.rank, self.reg, self.iterations, self.seed = rank, reg, iterations, seed

    def _solve(self, x, v):
        m = np.isfinite(x)
        a = np.einsum("ti,ij,ik->tjk", m.astype(float), v, v, optimize=True)
        a += self.reg * np.eye(v.shape[1])[None, :, :]
        rhs = np.nan_to_num(x, nan=0.0) @ v
        return np.linalg.solve(a, rhs[..., None])[..., 0]

    def fit(self, wide):
        self.assets = list(wide.columns)
        x = wide.to_numpy(float)
        self.center = np.nanmedian(x, axis=0)
        self.center = np.where(np.isfinite(self.center), self.center, 0.0)
        self.scale = np.nanstd(x, axis=0)
        self.scale = np.where(np.isfinite(self.scale) & (self.scale > 1e-12), self.scale, 1.0)
        x = (x - self.center) / self.scale
        k = min(self.rank, len(self.assets))
        v = np.random.default_rng(self.seed).normal(0, 0.1, (len(self.assets), k))
        for _ in range(self.iterations):
            u = self._solve(x, v)
            v = self._solve(x.T, u)
        self.v = v
        return self

    def transform(self, wide):
        x = wide.reindex(columns=self.assets).to_numpy(float)
        z = (x - self.center) / self.scale
        guess = (self._solve(z, self.v) @ self.v.T) * self.scale + self.center
        # Few observed peers -> historical per-asset median.
        guess = np.where((np.isfinite(z).sum(1) >= self.rank)[:, None], guess, self.center[None, :])
        return pd.DataFrame(
            np.where(np.isfinite(x), x, guess), index=wide.index, columns=self.assets
        )


def mf_experiment(h=15, fold_name="fold_2", epsilon=None, rank=3):
    tr, va, groups, s = dev_split(h, fold_name, epsilon)
    cols = list(groups)
    candidates = [
        c
        for c in cols
        if (c.startswith("rv_") or c.startswith("spread_mean_") or c.startswith("spread_std_"))
        and 0.001 <= tr[c].isna().mean() <= 0.5
    ]
    if not candidates:
        return pd.DataFrame(), pd.DataFrame(), []
    # Peer availability must not depend on future label validity. Use the complete
    # scheduled predictor grid, not the subset with observed future RV.
    root, cfg, _, build = context()
    full, _ = load_feature_table(feature_dir(root, cfg, build.name))
    bounds = next(f for f in expanding_window_folds(full.timestamp, h, cfg) if f.name == fold_name)
    full = full.loc[full.timestamp < bounds.end, ["asset", "timestamp", *candidates]].copy()
    flags = []
    for asset in cfg["data"]["assets"]:
        raw = pd.read_parquet(
            build / "bars" / (asset + ".parquet"),
            columns=[
                "asset",
                "timestamp",
                "has_trade",
                "trade_close",
                "has_bid",
                "has_ask",
                "excluded_interval",
            ],
        )
        flags.append(raw.loc[raw.timestamp < bounds.end])
    full = full.merge(
        pd.concat(flags, ignore_index=True), on=["asset", "timestamp"], validate="one_to_one"
    )
    # Conservative eligibility proxy, not a claim of identified missingness cause.
    # Exclude open/cold-start rows, excluded intervals, and absent trade origins.
    minutes = full.timestamp.dt.hour * 60 + full.timestamp.dt.minute
    open_hour, open_min = map(int, cfg["data"]["session_open"].split(":"))
    eligible = full.has_trade & full.trade_close.gt(0) & ~full.excluded_interval
    a, b = tr.copy(), va.copy()
    rec = []
    rng = np.random.default_rng(s["seed"])
    for c in candidates:
        lag = int(c.rsplit("_", 1)[1])
        ok = eligible & (minutes >= open_hour * 60 + open_min + lag)
        if c.startswith("spread_"):
            ok &= full.has_bid | full.has_ask
        grid = full[["timestamp", "asset", c]].copy()
        grid[c] = grid[c].replace([np.inf, -np.inf], np.nan)
        fit_rows = grid.timestamp < bounds.start
        w = grid.loc[fit_rows].pivot(index="timestamp", columns="asset", values=c)
        z = grid.loc[~fit_rows].pivot(index="timestamp", columns="asset", values=c)
        mf = CrossAssetMF(rank=rank).fit(w)
        raw = z.reindex(columns=mf.assets).to_numpy(float)
        valid = full.assign(eligible=ok).pivot(
            index="timestamp", columns="asset", values="eligible"
        )
        valid_z = valid.reindex(index=z.index, columns=mf.assets).fillna(False).to_numpy(bool)
        mask = np.isfinite(raw) & valid_z & (rng.random(raw.shape) < 0.1)
        masked = pd.DataFrame(np.where(mask, np.nan, raw), index=z.index, columns=mf.assets)
        reconstructed = mf.transform(masked).to_numpy()
        if mask.any():
            rec.append(
                {
                    "feature": c,
                    "masked_cells": int(mask.sum()),
                    "mf_rmse": float(np.sqrt(np.mean((raw[mask] - reconstructed[mask]) ** 2))),
                    "median_rmse": float(
                        np.sqrt(
                            np.mean((raw[mask] - np.broadcast_to(mf.center, raw.shape)[mask]) ** 2)
                        )
                    ),
                }
            )
        for d, wide in [(a, w), (b, z)]:
            filled = mf.transform(wide).where(
                valid.reindex(index=wide.index, columns=mf.assets).fillna(False)
            )
            keys = pd.MultiIndex.from_frame(d[["timestamp", "asset"]])
            values = filled.stack(future_stack=True).reindex(keys).to_numpy()
            d[c] = d[c].fillna(pd.Series(values, index=d.index))
    # All methods use the same indicator columns when enabled.
    indicators = []
    for c in candidates:
        n = "missing__" + c
        indicators.append(n)
        for d, original in [(tr, tr), (va, va), (a, tr), (b, va)]:
            d[n] = original[c].isna().astype(float)
    chosen = tune_pooled(tr, cols, "ridge", h, s)
    rows = []
    for method, x, y, features in [
        ("median", tr, va, cols),
        ("median_indicator", tr, va, cols + indicators),
        ("mf", a, b, cols),
        ("mf_indicator", a, b, cols + indicators),
    ]:
        # Fixed penalty selected on original training data; avoid estimating inner
        # calibration on MF features fitted using the entire outer train.
        xx, zz = matrices(x, y, features, "pooled", "ridge", s)
        model = make_linear("ridge", chosen["alpha"], len(x)).fit(xx, x.y)
        pred = predict(model, zz, s["epsilon"])
        base, mean, _ = benchmark(tr, va, s["epsilon"])
        floor = variance_floor(tr.rv, s["variance_floor_quantile"])
        rows.append(
            {
                "method": method,
                "rank": rank,
                "fold": fold_name,
                "horizon": h,
                "epsilon": s["epsilon"],
                **regression_metrics(
                    va.rv,
                    pred,
                    base,
                    mean,
                    s["epsilon"],
                    floor,
                    reference_epsilon=s["reference_epsilon"],
                ),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(rec), candidates


def loao_experiment(h=15, fold_name="fold_2", epsilon=None, assets=None):
    tr, va, groups, s = dev_split(h, fold_name, epsilon)
    # Remove all cross-asset inputs to ensure held-out asset never enters train features.
    cols = [c for c in groups if groups[c] != "cross_asset"]
    rows = []
    for asset in assets or sorted(va.asset.unique()):
        a, b = tr.loc[tr.asset != asset], va.loc[va.asset == asset]
        if b.empty or len(a) < s["min_train_rows"]:
            continue
        # Same feature set, pooled Ridge, each protocol independently tuned on its train.
        seen = score_regression(tr, b, cols, s, h)
        unseen = score_regression(a, b, cols, s, h)
        for label, r in [("seen", seen), ("unseen", unseen)]:
            rows.append({"asset": asset, "protocol": label, "horizon": h, "fold": fold_name, **r})
        print("LOAO", asset, flush=True)
    return pd.DataFrame(rows)


def classification_experiment(h=15, fold_name="fold_2", epsilon=None):
    from xgboost import XGBClassifier

    tr, va, groups, s = dev_split(h, fold_name, epsilon)
    cols = list(groups)
    q = tr.groupby("asset").rv.quantile(0.9)
    y = (tr.rv > tr.asset.map(q)).astype(int)
    z = (va.rv > va.asset.map(q)).astype(int)
    prep = FeatureTransform("pooled", scale=True).fit(tr[cols], tr.asset)
    x = prep.transform(tr[cols], tr.asset)
    w = prep.transform(va[cols], va.asset)
    models = {
        "logistic_l2": LogisticRegression(C=1, max_iter=1000),
        "logistic_l1": LogisticRegression(C=1, penalty="l1", solver="liblinear", max_iter=1000),
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            tree_method="hist",
            device=s["device"],
            n_jobs=s["n_jobs"],
            random_state=s["seed"],
        ),
    }
    rows, probs = [], []
    for name, m in models.items():
        m.fit(x, y)
        p = m.predict_proba(w)[:, 1]
        rows.append(
            {
                "model": name,
                "pr_auc_ap": average_precision_score(z, p),
                "brier": brier_score_loss(z, p),
                "recall_at_0.5": recall_score(z, p >= 0.5, zero_division=0),
                "prevalence": z.mean(),
                "n": len(z),
            }
        )
        probs.append(
            va[["asset", "timestamp"]].assign(model=name, label=z.to_numpy(), probability=p)
        )
    return pd.DataFrame(rows), pd.concat(probs, ignore_index=True)
