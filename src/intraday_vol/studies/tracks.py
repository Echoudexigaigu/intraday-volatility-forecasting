"""Stage 04 library: HAR-RV, the ridge + XGBoost ensemble, significance tests, SHAP helpers.

Everything runs on the rows, folds and policy of stage 02 (`model_study.FoldContext`, D-017
policy "drop"); the team's code is imported, never edited. See D-024 for the choices made before
any result was read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.baseline import historical_rv  # noqa: E402
from src.models.boosted import make_boosted  # noqa: E402
from src.train import matrices, temporal_inner  # noqa: E402
from validation_part import model_study as ms  # noqa: E402

KEYS = ms.KEYS
WORK = ROOT / "data" / "processed" / "stage04"
WINDOWS = (5, 15, 30, 60)       # minutes of past realized volatility (same session, strict)
FEATURE_EPS = 1e-5              # the team's epsilon of its rv_k features
MIN_RETURNS = 30                # a session counts for the daily, weekly, monthly terms
HAR_COLUMNS = [f"har_rv_{k}" for k in WINDOWS] + ["har_day", "har_week", "har_month"]
# sensitivity (not ranked): the team's own rv_5, rv_15, rv_30 (missing minutes as zero returns)
# instead of the strict windows, which are missing for the thin assets (about 70 to 100 % NaN)
HAR_TEAM_COLUMNS = ["rv_5", "rv_15", "rv_30", "har_day", "har_week", "har_month"]
BAR_COLUMNS = ["asset", "timestamp", "trade_close", "has_trade", "excluded_interval"]


# ----- HAR-RV ------------------------------------------------------------------------------

def session_variance(bars):
    """Per-minute realized variance of each session (mean squared one-minute return).

    Only returns between two consecutive traded minutes of one session enter; a session with fewer
    than MIN_RETURNS returns is NaN. Indexed by the session's midnight.
    """
    b = bars.sort_values("timestamp").reset_index(drop=True)
    price = b.trade_close.where(b.has_trade & b.trade_close.gt(0) & ~b.excluded_interval)
    day = b.timestamp.dt.normalize()
    consecutive = b.timestamp.diff().eq(pd.Timedelta(minutes=1)) & day.eq(day.shift())
    r2 = (np.log(price).diff() ** 2).where(consecutive)
    grouped = r2.groupby(day)
    n, total = grouped.count(), grouped.sum()
    return (total / n).where(n >= MIN_RETURNS)


def har_features(bars, horizon):
    """HAR regressors of one asset: keys and HAR_COLUMNS, all known at the origin.

    Intraday terms: log(past RV over k minutes + 1e-5) with the team's `historical_rv` (same
    session, strict). Daily, weekly and monthly terms: the previous session, the mean of the
    previous 5 (at least 3) and of the previous 22 (at least 10) sessions' per-minute variance,
    as log(sqrt(variance * horizon) + 1e-5). A session's own value is never used on that day.
    """
    bars = bars.sort_values("timestamp").reset_index(drop=True)
    out = bars[KEYS].copy()
    for k in WINDOWS:
        rv = historical_rv(bars[BAR_COLUMNS], k).rv_past.to_numpy()
        out[f"har_rv_{k}"] = np.log(rv + FEATURE_EPS)
    v = session_variance(bars)
    past = v.shift(1)
    terms = {"har_day": past,
             "har_week": past.rolling(5, min_periods=3).mean(),
             "har_month": past.rolling(22, min_periods=10).mean()}
    day = bars.timestamp.dt.normalize()
    for name, series in terms.items():
        out[name] = np.log(np.sqrt(day.map(series).to_numpy(float) * horizon) + FEATURE_EPS)
    return out


def har_table(bars_by_asset, horizon):
    return pd.concat([har_features(b, horizon) for b in bars_by_asset.values()],
                     ignore_index=True)


def join_har(frame, table):
    """HAR columns for the rows of `frame`, in its order (NaN where the table has no row)."""
    index = pd.MultiIndex.from_frame(frame[KEYS])
    return table.set_index(KEYS).reindex(index)[HAR_COLUMNS].reset_index(drop=True)


def fit_har(train, score, floor_eps, per_asset=False, min_rows=30, columns=None):
    """OLS on the HAR regressors; medians from the training rows; returns log-RV forecasts.

    `train` and `score` carry HAR_COLUMNS (NaN allowed), y and asset. The forecast is floored at
    log(epsilon) as the team's `predict` does.
    """
    columns = columns or HAR_COLUMNS
    med = train[columns].median().fillna(0.0)

    def design(frame):
        x = frame[columns].replace([np.inf, -np.inf], np.nan).fillna(med).to_numpy(float)
        return np.column_stack([np.ones(len(x)), x])

    def one(a, b):
        beta, *_ = np.linalg.lstsq(design(a), a.y.to_numpy(float), rcond=None)
        return design(b) @ beta

    if not per_asset:
        pred = one(train, score)
    else:
        pred = np.full(len(score), np.nan)
        for name in score.asset.unique():
            a, mask = train[train.asset == name], (score.asset == name).to_numpy()
            if len(a) < min_rows:
                raise ValueError(f"too few training rows for {name}")
            pred[mask] = one(a, score[mask])
    return np.maximum(pred, np.log(floor_eps))


# ----- the XGBoost fit of the frozen choice, kept so that SHAP can use it -----------------

def fit_frozen_xgboost(ctx, cols, chosen):
    """The pooled XGBoost of `train.fit_predict` (same inner split, rounds, refit); returns the
    fitted model and the scored matrix, so that the trees can be explained."""
    tr, va = temporal_inner(ctx.train, ctx.h, ctx.settings["inner_fraction"])
    x, z = matrices(tr, va, cols, "pooled", "xgboost", ctx.settings)
    m = make_boosted(chosen["params"], ctx.settings["max_rounds"], ctx.settings, True)
    m.fit(x, tr.y, eval_set=[(z, va.y)], verbose=False)
    rounds = int(m.best_iteration) + 1
    x, z = matrices(ctx.train, ctx.score, cols, "pooled", "xgboost", ctx.settings)
    model = make_boosted(chosen["params"], rounds, ctx.settings)
    model.fit(x, ctx.train.y)
    return model, z


# ----- significance -------------------------------------------------------------------------

def day_table(frame, a, b):
    """Per trading day: sum and count of the loss difference (A minus B) and of B's loss.

    `frame` has timestamp, y and the log-RV forecasts in columns `a` and `b`; the loss is the
    squared error of log RV. A negative difference means A is better.
    """
    la, lb = (frame.y - frame[a]) ** 2, (frame.y - frame[b]) ** 2
    day = frame.timestamp.dt.normalize()
    grouped = pd.DataFrame({"d": la - lb, "lb": lb, "day": day}).groupby("day")
    return pd.DataFrame({"sum_d": grouped.d.sum(), "sum_b": grouped.lb.sum(),
                         "n": grouped.d.size()})


def day_bootstrap(days, draws=10_000, seed=42):
    """Day-block bootstrap of the mean loss difference and of its ratio to B's mean loss."""
    sum_d, sum_b, n = (days[c].to_numpy(float) for c in ("sum_d", "sum_b", "n"))
    idx = np.random.default_rng(seed).integers(0, len(days), (draws, len(days)))
    diff = sum_d[idx].sum(1) / n[idx].sum(1)
    rel = diff / (sum_b[idx].sum(1) / n[idx].sum(1))
    return {"mean_diff": float(sum_d.sum() / n.sum()),
            "rel_diff": float(sum_d.sum() / sum_b.sum()),
            "diff_low": float(np.quantile(diff, 0.025)),
            "diff_high": float(np.quantile(diff, 0.975)),
            "rel_low": float(np.quantile(rel, 0.025)), "rel_high": float(np.quantile(rel, 0.975)),
            "days": len(days), "rows": int(n.sum()), "draws": draws}


def diebold_mariano(daily, lags=5):
    """DM on a daily series of mean loss differences: Bartlett long-run variance with `lags`
    lags, Harvey-Leybourne-Newbold factor for a one-step forecast, t(n - 1) reference."""
    from scipy import stats
    d = np.asarray(daily, float)
    n = len(d)
    e = d - d.mean()
    lrv = e @ e / n
    for lag in range(1, lags + 1):
        lrv += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    if lrv <= 0:
        return {"dm": np.nan, "p": np.nan}
    stat = d.mean() / np.sqrt(lrv / n) * np.sqrt((n - 1) / n)
    return {"dm": float(stat), "p": float(2 * stats.t.sf(abs(stat), n - 1))}


def holm(p):
    """Holm step-down adjusted p-values, in the order of `p`."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


# ----- SHAP -----------------------------------------------------------------------------------

FAMILY_OF_GROUP = {"price": "trade", "activity": "trade", "liquidity": "quote",
                   "calendar": "calendar", "cross_asset": "cross_asset"}


def is_volume_feature(name):
    return name == "log_volume" or name.startswith(("volume_ma_", "volume_accel_", "volume_tod_"))


def is_spread_level_feature(name):
    return name == "spread" or name.startswith(("spread_mean_", "spread_std_", "spread_max_"))


def tree_shap(model, z, interactions=False):
    """Exact TreeSHAP of XGBoost: contributions (n, p + 1, bias last) or interactions
    (n, p + 1, p + 1), in the units of the model output (log RV)."""
    import xgboost as xgb
    booster = model.get_booster()
    booster.set_param({"nthread": 4})
    matrix = xgb.DMatrix(z)
    return booster.predict(matrix, pred_interactions=True) if interactions else \
        booster.predict(matrix, pred_contribs=True)


def asset_quantile_swap(z, assets, column, q):
    """Copy of `z` with one column set, row by row, to its asset's q-quantile in `z`."""
    out = z.copy()
    for name in np.unique(assets):
        mask = assets == name
        out[mask, column] = np.quantile(z[mask, column], q)
    return out
