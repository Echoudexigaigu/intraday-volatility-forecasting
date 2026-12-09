import numpy as np
import pandas as pd


def make_targets(bars, horizons, epsilon):
    """Use observed trade origins for BOTH label definitions. Future windows are in clock time."""
    if epsilon <= 0 or not horizons or any(not isinstance(h, int) or h < 1 for h in horizons):
        raise ValueError("Positive integer horizons and positive epsilon required")
    bars = bars.sort_values(["asset", "timestamp"]).reset_index(drop=True)
    if bars.duplicated(["asset", "timestamp"]).any():
        raise ValueError("Duplicate prediction origin")
    dates = bars.timestamp.dt.normalize()
    boundaries = (
        bars.asset.ne(bars.asset.shift())
        | dates.ne(dates.shift())
        | bars.timestamp.diff().ne(pd.Timedelta(minutes=1))
    )
    segment = boundaries.cumsum()
    out = bars[["asset", "timestamp"]].copy()
    origin = bars.has_trade & bars.trade_close.gt(0) & ~bars.excluded_interval
    for suffix, field in [("", "trade_close"), ("_limited", "price_for_limited_rv")]:
        price = bars[field].where(bars[field].gt(0) & ~bars.excluded_interval)
        squared = np.log(price).groupby(segment, sort=False).diff().pow(2)
        for h in horizons:
            trailing = (
                squared.groupby(segment, sort=False).rolling(h, min_periods=h).sum().droplevel(0)
            )
            future = trailing.groupby(segment, sort=False).shift(-h)
            rv = future.clip(lower=0).pow(0.5).where(origin)
            out[f"rv_fwd_{h}{suffix}"] = rv
            out[f"y_{h}{suffix}"] = np.log(rv + epsilon)
    return out
