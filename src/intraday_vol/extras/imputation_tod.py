"""Imputation and time-of-day library: matrix-factorization imputation, time-of-day adjustment.

Two tracks built beside the team's code, never inside it (D-026):

* Track 1 reuses the training owner's `CrossAssetMF` (`extras/extra_experiments.py`, imported, not
  edited). His notebook applies it to one fold and one horizon with ridge, on a feature table that
  reaches July; here it fills the development panel of every fold, with loadings fitted on the
  timestamps before the fold's scored period, and the frozen pipeline is refitted on top.
* Track 2 estimates a time-of-day profile of the log-RV target and of the volatility features on
  the training rows of a fold, removes it before the models see the data, and puts the target's
  profile back before scoring.

Nothing here reads a row of July: the panels come from `model_study.load_panel` and the bars from
`model_study._bars`, both cut before the final period.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from intraday_vol.config import ROOT
from intraday_vol.extras.extra_experiments import CrossAssetMF  # noqa: E402  (the training owner's class)
from intraday_vol.models import study as ms
from intraday_vol.models.fit import strategy_predictions

KEYS = ms.KEYS
WORK = ROOT / "data" / "processed" / "stage05"
OPEN_MINUTE = 9 * 60 + 30
SESSION_MINUTES = 390

# ----- track 1: matrix-factorization imputation ---------------------------------------------

MF_PREFIXES = ("rv_", "spread_mean_", "spread_std_")  # the training owner's candidate features
MF_MISSING_RANGE = (0.001, 0.5)  # ... and his missing-share window
MF_RANK = 3  # his default
FLAG_COLUMNS = [
    "asset",
    "timestamp",
    "has_trade",
    "trade_close",
    "has_bid",
    "has_ask",
    "excluded_interval",
]


def minute_of_day(timestamp):
    return timestamp.dt.hour * 60 + timestamp.dt.minute


def mf_candidates(frame, columns, groups=None):
    """His rule: derived rv and spread features whose missing share in `frame` (the grid before
    the fold's scored period) is in [0.1 %, 50 %]. With `groups` (feature -> group): the wide
    variant, every price, activity and liquidity feature with a missing share in that range."""
    lo, hi = MF_MISSING_RANGE
    if groups is None:
        columns = [c for c in columns if c.startswith(MF_PREFIXES)]
    else:
        columns = [c for c in columns if groups[c] in ("price", "activity", "liquidity")]
    share = frame[columns].replace([np.inf, -np.inf], np.nan).isna().mean()
    return [c for c in columns if lo <= share[c] <= hi]


def with_flags(table, flags):
    return table[KEYS].merge(flags, on=KEYS, how="left", validate="one_to_one")


def eligibility(f, feature):
    """His conservative proxy: a trade at the origin, no excluded interval, at least as many
    minutes since the open as the feature's window, and a quote for the spread features.
    `f` is `with_flags(table, flags)`."""
    tail = feature.rsplit("_", 1)[-1]
    lag = int(tail) if tail.isdigit() else 0
    ok = (
        f.has_trade.fillna(False).astype(bool)
        & f.trade_close.gt(0)
        & ~f.excluded_interval.fillna(True).astype(bool)
        & (minute_of_day(f.timestamp) >= OPEN_MINUTE + lag)
    )
    if feature.startswith("spread_"):
        ok &= f.has_bid.fillna(False).astype(bool) | f.has_ask.fillna(False).astype(bool)
    return ok.to_numpy()


def mf_fill(table, flags, features, fit_before, until, rank=MF_RANK, seed=42):
    """Value to put in the missing cells of `features` for every (asset, timestamp) of `table`.

    One CrossAssetMF per feature on the timestamp x asset grid of the rows before `fit_before`
    (the start of the fold's scored period: only past features enter the loadings), applied one
    timestamp at a time to the rows before `until`. Only cells that are missing and eligible get a
    value; the others stay NaN (the frozen pipeline's median then fills them, as before).
    Returns the filled table (keys and `features`, NaN where nothing is filled) and the seconds.
    """
    started = time.perf_counter()
    grid = table.loc[table.timestamp < until, [*KEYS, *features]].reset_index(drop=True)
    merged = with_flags(grid, flags)
    out = grid[KEYS].copy()
    for c in features:
        values = grid[c].replace([np.inf, -np.inf], np.nan)
        wide = grid.assign(v=values).pivot(index="timestamp", columns="asset", values="v")
        fit_rows = wide.index < fit_before
        mf = CrossAssetMF(rank=rank, seed=seed).fit(wide.loc[fit_rows])
        filled = mf.transform(wide)
        ok = (
            grid.assign(ok=eligibility(merged, c))
            .pivot(index="timestamp", columns="asset", values="ok")
            .reindex(index=wide.index, columns=wide.columns)
            .fillna(False)
            .astype(bool)
        )
        # his transform returns 0 (the centre of an all-NaN column) for an asset with no training
        # history: such an asset is never filled (COIN in the folds before its first month)
        seen = wide.loc[fit_rows].notna().any()
        ok = ok & seen.reindex(wide.columns).fillna(False).to_numpy()[None, :]
        filled = filled.where(ok & wide.isna())  # a value only where one is missing
        stacked = filled.stack(future_stack=True)
        keys = pd.MultiIndex.from_frame(grid[["timestamp", "asset"]])
        out[c] = stacked.reindex(keys).to_numpy()
    return out, time.perf_counter() - started


def apply_fill(frame, fill, features):
    """Fill the NaN cells of `frame[features]` from `fill` (same keys); returns the new frame and
    the number of cells filled per asset. Observed cells are never touched."""
    frame = frame.copy()
    lookup = fill.set_index(KEYS)
    rows = pd.MultiIndex.from_frame(frame[KEYS])
    counts = pd.Series(0, index=sorted(frame.asset.unique()), dtype=int)
    for c in features:
        values = lookup[c].reindex(rows).to_numpy()
        missing = frame[c].replace([np.inf, -np.inf], np.nan).isna().to_numpy()
        take = missing & np.isfinite(values)
        counts = counts.add(pd.Series(frame.asset.to_numpy()[take]).value_counts(), fill_value=0)
        frame[c] = np.where(take, values, frame[c])
    return frame, counts.astype(int)


def reconstruction(table, flags, features, fit_before, until, rank=MF_RANK, share=0.10, seed=42):
    """His reconstruction check, per fold: hide `share` of the observed eligible cells of the
    scored period, rebuild them from the other assets at the same minute with the loadings fitted
    before `fit_before`, and compare with the asset's median (what the pipeline uses today).
    Returns one row per hidden cell: feature, asset, truth, mf, median.
    """
    grid = table.loc[table.timestamp < until, [*KEYS, *features]].reset_index(drop=True)
    merged = with_flags(grid, flags)
    rng = np.random.default_rng(seed)
    rows = []
    for c in features:
        wide = grid.assign(v=grid[c].replace([np.inf, -np.inf], np.nan)).pivot(
            index="timestamp", columns="asset", values="v"
        )
        fit = wide.loc[wide.index < fit_before]
        mf = CrossAssetMF(rank=rank, seed=seed).fit(fit)
        scored = wide.loc[wide.index >= fit_before]
        ok = (
            grid.assign(ok=eligibility(merged, c))
            .pivot(index="timestamp", columns="asset", values="ok")
            .reindex(index=scored.index, columns=mf.assets)
            .fillna(False)
            .astype(bool)
        )
        raw = scored.reindex(columns=mf.assets).to_numpy(float)
        seen = fit.notna().any().reindex(mf.assets).fillna(False).to_numpy()
        hide = np.isfinite(raw) & ok.to_numpy() & seen[None, :] & (rng.random(raw.shape) < share)
        hidden = pd.DataFrame(np.where(hide, np.nan, raw), index=scored.index, columns=mf.assets)
        rebuilt = mf.transform(hidden).to_numpy()
        i, j = np.nonzero(hide)
        pooled = float(np.nanmedian(fit.to_numpy(float)))  # what the pipeline's median uses
        rows.append(
            pd.DataFrame(
                {
                    "feature": c,
                    "asset": np.asarray(mf.assets)[j],
                    "truth": raw[i, j],
                    "mf": rebuilt[i, j],
                    "asset_median": mf.center[j],
                    "pooled_median": pooled,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


# ----- track 2: time-of-day profile ---------------------------------------------------------

BIN_MINUTES = 5  # origin minutes per profile bin (78 bins over the session)
SHRINK = 50.0  # pseudo-observations pulling an asset's bin mean to the pooled shape
VOL_PREFIXES = ("rv_", "hl_range_", "xa_rv_")  # the log-scale volatility features
N_BINS = SESSION_MINUTES // BIN_MINUTES


def tod_bins(timestamp):
    """Profile bin of each origin (5-minute bins since the open)."""
    return ((minute_of_day(timestamp) - OPEN_MINUTE) // BIN_MINUTES).clip(0, N_BINS - 1).to_numpy()


def vol_columns(columns):
    return [c for c in columns if c.startswith(VOL_PREFIXES)]


def fit_profile(asset, bins, values, shrink=SHRINK):
    """Additive time-of-day shape of a log quantity, per asset, from training rows only.

    shape_a(b) = (sum of the residuals of asset a in bin b + shrink * pooled(b)) / (count + shrink)
    where the residual is the value minus the asset's mean and pooled(b) is the mean residual of
    all assets in bin b. The asset's level is left in the data (only the intraday shape is removed),
    and an asset with few rows in a bin gets the pooled shape. Returns {asset: array of N_BINS}
    and the pooled shape (used for an asset absent from the training rows).
    """
    df = pd.DataFrame(
        {"asset": np.asarray(asset), "bin": np.asarray(bins), "v": np.asarray(values, float)}
    )
    df = df[np.isfinite(df.v)]
    df["r"] = df.v - df.groupby("asset").v.transform("mean")
    pooled = df.groupby("bin").r.mean().reindex(range(N_BINS)).fillna(0.0).to_numpy()
    per = df.groupby(["asset", "bin"]).r.agg(["sum", "count"])
    shapes = {}
    for a in sorted(set(np.asarray(asset))):
        s = np.zeros(N_BINS)
        n = np.zeros(N_BINS)
        if a in per.index.get_level_values(0):
            part = per.loc[a]
            s[part.index.to_numpy()] = part["sum"].to_numpy()
            n[part.index.to_numpy()] = part["count"].to_numpy()
        shapes[a] = (s + shrink * pooled) / (n + shrink)
    return shapes, pooled


def lookup_profile(profile, asset, bins):
    shapes, pooled = profile
    asset, bins = np.asarray(asset), np.asarray(bins)
    out = pooled[bins].copy()
    for a, shape in shapes.items():
        m = asset == a
        out[m] = shape[bins[m]]
    return out


def adjust(train, score, columns):
    """Remove the time-of-day profile from the training target and from the volatility features
    of both frames; the profiles are fitted on `train` only. Returns the adjusted frames and the
    profile of the target at each scored origin (to add back to the forecasts)."""
    b_train, b_score = tod_bins(train.timestamp), tod_bins(score.timestamp)
    a_train, a_score = train.asset.to_numpy(), score.asset.to_numpy()
    target = fit_profile(a_train, b_train, train.y.to_numpy())
    train, score = train.copy(), score.copy()
    train["y"] = train.y.to_numpy() - lookup_profile(target, a_train, b_train)
    for c in vol_columns(columns):
        values = train[c].replace([np.inf, -np.inf], np.nan).to_numpy(float)
        profile = fit_profile(a_train, b_train, values)
        train[c] = train[c].to_numpy(float) - lookup_profile(profile, a_train, b_train)
        score[c] = score[c].to_numpy(float) - lookup_profile(profile, a_score, b_score)
    return train, score, lookup_profile(target, a_score, b_score), target


# ----- the frozen model on a modified panel -------------------------------------------------


def frozen_members(horizon):
    """Models of the frozen configuration: XGBoost at H = 5, ridge and XGBoost (mean) at 15, 30."""
    return ("xgboost",) if horizon == 5 else ms.ENSEMBLE_MEMBERS


def fit_members(ctx, cols, horizon):
    """Tune and fit each member on `ctx.train` and forecast `ctx.score`, as `FoldContext.candidate`
    does (same tuning and fit code), without scoring: the caller decides how to read the forecast.
    Returns {member: forecast array} and {member: chosen parameters}."""
    preds, chosen = {}, {}
    for kind in frozen_members(horizon):
        params, _ = ctx.tuned(kind, cols)
        result, _ = strategy_predictions(
            ctx.train, ctx.score, cols, "pooled", kind, horizon, ctx.settings, params
        )
        preds[kind] = result.pred.to_numpy()
        chosen[kind] = params
    return preds, chosen


def frozen_forecast(preds):
    return np.mean(list(preds.values()), axis=0)
