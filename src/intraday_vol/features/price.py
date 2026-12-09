"""Section 4.1: price and volatility features.

The price at minute t is the last trade price observed in the same session at
or before t ("previous tick"). A minute without trades therefore has a zero
return. The first minute of each session has no return, because the
overnight move is not part of the regular-session data.

When fewer than w minutes have passed since the open, a w-minute feature is
computed from the minutes available so far. Realized volatility is then
rescaled to a w-minute window (multiplied by w / available), so values early
in the day are comparable with later ones.
"""

import numpy as np

from intraday_vol.features.panel import (
    ffill,
    lag,
    rolling_count,
    rolling_max,
    rolling_min,
    rolling_sum,
)


def log_returns(bars, panel):
    """Return (log price matrix, one-minute log return matrix)."""
    close = bars["trade_close"].where(~bars["excluded_interval"])
    logp = np.log(ffill(panel.matrix(close)))
    return logp, logp - lag(logp, 1)


def realized_vol(r, w):
    """sqrt(sum of squared one-minute returns over the last w minutes)."""
    n = rolling_count(r, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.sqrt(rolling_sum(r**2, w) * w / n), np.nan)


def price_features(bars, panel, cfg):
    floor = cfg["log_floor"]
    logp, r = log_returns(bars, panel)
    has_price = np.isfinite(logp)
    out, log_rv = {}, {}

    # Log returns and realized volatility over the previous 1, 5, 15, 30 minutes.
    rv_windows = sorted({*cfg["windows"], *cfg["ratio_short_windows"], cfg["long_window"]})
    for w in rv_windows:
        log_rv[w] = np.log(realized_vol(r, w) + floor)
    for w in cfg["windows"]:
        out[f"ret_{w}"] = np.where(has_price, rolling_sum(r, w), np.nan)
        out[f"rv_{w}"] = log_rv[w]

    # High-low ranges and distance from recent highs/lows. A minute without
    # trades contributes its carried price as both its high and its low.
    price = np.exp(logp)
    high = np.where(
        np.isnan(panel.matrix(bars["trade_high"])), price, panel.matrix(bars["trade_high"])
    )
    low = np.where(
        np.isnan(panel.matrix(bars["trade_low"])), price, panel.matrix(bars["trade_low"])
    )
    for w in [1, *cfg["rolling_windows"]]:
        top, bottom = np.log(rolling_max(high, w)), np.log(rolling_min(low, w))
        out[f"hl_range_{w}"] = np.log(top - bottom + floor)
        if w > 1:
            out[f"dist_high_{w}"] = logp - top
            out[f"dist_low_{w}"] = logp - bottom

    # Short- versus long-window volatility ratios, per minute:
    # log[(rv_s / sqrt(s)) / (rv_long / sqrt(long))]; 0 means equal volatility.
    long = cfg["long_window"]
    for s in cfg["ratio_short_windows"]:
        out[f"vol_ratio_{s}_{long}"] = log_rv[s] - log_rv[long] - 0.5 * np.log(s / long)

    return {name: panel.series(m) for name, m in out.items()}
