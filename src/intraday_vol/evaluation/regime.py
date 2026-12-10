"""A market-volatility regime that is known at the forecast origin.

The first runner of the team (removed from this repository) calls a row "high" when its own
realized volatility, the thing being forecast, is above a training quantile. Scores split that way
are conditional on the outcome. Here the regime of minute t is built only from prices up to t:

1. per asset, the volatility of the last 30 minutes of the same session (root mean squared
   one-minute log return over the traded minutes, at least 5 returns), in logs;
2. standardised per asset and half-hour of the day with the mean and standard deviation of the
   training minutes, so "high" means high for that asset at that time of day (otherwise the
   regime would mostly repeat the time-of-day breakdown: every open would be "high");
3. averaged over the assets that have a value at t (at least 5): the market index, one number
   per minute, "as represented by the 17 assets" (`intraday_project.pdf` section 7);
4. cut into low, mid and high at terciles.

Two sets of cut points, both reported:

* `regime` uses the terciles of the index over the scored rows of the period, so the three groups
  have the same number of rows. The cut points are then not known in real time, but they are
  made of origin-time values only, never of an outcome: this is a grouping for a table, like the
  asset or the half-hour, not a model input.
* `regime_fixed` uses the terciles of the index over the training minutes, which is known at the
  origin. In 2021 the market calmed after February, so most later minutes fall in its "low"
  group and its "high" group is small and concentrated in few days; the row counts say how far
  the scored month drifted from its training window.

Minutes without an index (the first minutes of a session) are "unclassified" and reported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = 30  # minutes of past returns
MIN_RETURNS = 5  # fewer observed returns in the window: no value
MIN_ASSETS = 5  # fewer assets with a value at a minute: no index
VOL_EPS = 1e-6  # log(vol + eps); the scoring epsilon of the frozen files
QUANTILES = (1 / 3, 2 / 3)
LABELS = ("low", "mid", "high")
UNCLASSIFIED = "unclassified"
SESSION_OPEN_MINUTE = 9 * 60 + 30
BLOCK_MINUTES = 30


def time_block(timestamp):
    """Half-hour of the session of each origin, as the "HH:MM" at which the half-hour starts."""
    return timestamp.dt.floor(f"{BLOCK_MINUTES}min").dt.strftime("%H:%M")


def trailing_log_vol(bars, window=WINDOW, min_returns=MIN_RETURNS):
    """Per minute of one asset: log volatility of the last `window` minutes, known at that minute.

    `bars` has asset, timestamp, trade_close, has_trade, excluded_interval (the build's bar
    table). A return needs a trade in two consecutive minutes of one session, as in
    `models.baseline.historical_rv`; the window never reaches the previous session.
    """
    b = bars.sort_values("timestamp").reset_index(drop=True)
    price = b.trade_close.where(b.has_trade & b.trade_close.gt(0) & ~b.excluded_interval)
    day = b.timestamp.dt.normalize()
    consecutive = b.timestamp.diff().eq(pd.Timedelta(minutes=1)) & day.eq(day.shift())
    r2 = (np.log(price).diff() ** 2).where(consecutive)
    mean_r2 = (
        r2.groupby(day, sort=False)
        .rolling(window, min_periods=min_returns)
        .mean()
        .droplevel(0)
        .sort_index()
    )
    return b[["asset", "timestamp"]].assign(log_vol=np.log(np.sqrt(mean_r2) + VOL_EPS))


def vol_table(bars_by_asset, window=WINDOW, min_returns=MIN_RETURNS):
    """`trailing_log_vol` of every asset, stacked, with the half-hour of the day."""
    table = pd.concat(
        [trailing_log_vol(b, window, min_returns) for b in bars_by_asset.values()],
        ignore_index=True,
    )
    minute = table.timestamp.dt.hour * 60 + table.timestamp.dt.minute
    table["block"] = (minute - SESSION_OPEN_MINUTE) // BLOCK_MINUTES
    return table


def market_index(table, stats, min_assets=MIN_ASSETS):
    """Mean over assets of the standardised log volatility; a Series indexed by timestamp."""
    joined = table.join(stats, on=["asset", "block"])
    z = (joined.log_vol - joined["mean"]) / joined["std"]
    z = z.where(np.isfinite(z))
    grouped = z.groupby(table.timestamp)
    return grouped.mean().where(grouped.count() >= min_assets)


def fit_regime(table, train_end, quantiles=QUANTILES, min_assets=MIN_ASSETS):
    """Standardisation and cut points from the minutes before `train_end` only."""
    train = table[table.timestamp < train_end]
    stats = train.groupby(["asset", "block"]).log_vol.agg(["mean", "std"])
    stats.loc[~(stats["std"] > 0), "std"] = np.nan
    index = market_index(train, stats, min_assets).dropna()
    if index.empty:
        raise ValueError("no training minute has a market index")
    return {
        "stats": stats,
        "cuts": tuple(float(index.quantile(q)) for q in quantiles),
        "train_minutes": int(len(index)),
        "min_assets": min_assets,
    }


def label_by_cuts(index, cuts):
    """low / mid / high for index values against two cut points; NaN is "unclassified"."""
    index = np.asarray(index, dtype=float)
    low, high = cuts
    return np.select(
        [np.isnan(index), index <= low, index <= high],
        [UNCLASSIFIED, LABELS[0], LABELS[1]],
        default=LABELS[2],
    )


def period_cuts(index, quantiles=QUANTILES):
    """Cut points from the index values of the scored rows themselves (equal-sized groups)."""
    index = np.asarray(index, dtype=float)
    index = index[np.isfinite(index)]
    if not len(index):
        return (np.nan, np.nan)
    return tuple(float(np.quantile(index, q)) for q in quantiles)


def regime_of(table, fitted):
    """Market index of every minute of `table` and its label under the training cut points:
    two Series indexed by timestamp."""
    index = market_index(table, fitted["stats"], fitted["min_assets"])
    label = label_by_cuts(index.to_numpy(), fitted["cuts"])
    return pd.Series(label, index=index.index, name="regime_fixed"), index.rename("market_index")
