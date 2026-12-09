"""Strict same-session historical RV; never use future values."""

import numpy as np
import pandas as pd


def historical_rv(bars, horizon):
    b = bars.sort_values(["asset", "timestamp"]).reset_index(drop=True)
    t = b.timestamp
    segment = (
        b.asset.ne(b.asset.shift())
        | t.dt.normalize().ne(t.dt.normalize().shift())
        | t.diff().ne(pd.Timedelta(minutes=1))
    ).cumsum()
    price = b.trade_close.where(b.has_trade & b.trade_close.gt(0) & ~b.excluded_interval)
    r2 = np.log(price).groupby(segment, sort=False).diff().pow(2)
    rv = (
        r2.groupby(segment, sort=False)
        .rolling(horizon, min_periods=horizon)
        .sum()
        .droplevel(0)
        .pow(0.5)
    )
    return b[["asset", "timestamp"]].assign(rv_past=rv)


def benchmark(train, score, epsilon):
    """Asset historical mean fallback, then pooled historical mean. Report coverage."""
    means = train.groupby("asset").y.mean()
    mean = score.asset.map(means).fillna(train.y.mean()).to_numpy(float)
    past = score.rv_past.to_numpy(float)
    available = np.isfinite(past)
    pred = np.where(available, np.log(past + epsilon), mean)
    return pred, mean, available
