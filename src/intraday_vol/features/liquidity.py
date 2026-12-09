"""Section 4.3: quote and liquidity features.

Quotes use the validated closing pair `bid_close`/`ask_close` from
preprocessing: each side may be carried for up to three minutes, and crossed
pairs are already removed. With midpoint M = (A + B) / 2 the relative spread
is S = (A - B) / M. Spreads are used as log(S + floor) because a zero spread
can be genuine.

Bid-versus-ask imbalance compares the quote activity on each side over a
window: (bid - ask) / (bid + ask), for quoted volume and for the number of
quote updates (ticks). It lies in [-1, 1] and is missing when neither side has
activity in the window.
"""

import numpy as np

from intraday_vol.features.activity import activity_matrix, day_observed
from intraday_vol.features.panel import (
    ffill,
    lag,
    rolling_max,
    rolling_mean,
    rolling_std,
    rolling_sum,
)


def spread_and_mid(bars, panel):
    bid, ask = panel.matrix(bars["bid_close"]), panel.matrix(bars["ask_close"])
    mid = (bid + ask) / 2
    return (ask - bid) / mid, mid


def liquidity_features(bars, panel, cfg):
    floor = cfg["spread_floor"]
    spread, mid = spread_and_mid(bars, panel)
    log_spread = np.log(spread + floor)
    out = {"spread": log_spread}

    # Changes in the spread.
    for k in cfg["spread_change_lags"]:
        out[f"spread_chg_{k}"] = log_spread - lag(log_spread, k)

    # Rolling spread statistics.
    for w in cfg["rolling_windows"]:
        out[f"spread_mean_{w}"] = np.log(rolling_mean(spread, w) + floor)
        out[f"spread_std_{w}"] = np.log(rolling_std(spread, w) + floor)
        out[f"spread_max_{w}"] = np.log(rolling_max(spread, w) + floor)

    # Midpoint log returns over the same horizons as trade returns.
    log_mid = np.log(ffill(mid))
    mid_r = log_mid - lag(log_mid, 1)
    for w in cfg["windows"]:
        out[f"mid_ret_{w}"] = np.where(np.isfinite(log_mid), rolling_sum(mid_r, w), np.nan)

    # Bid-versus-ask activity imbalance and total quote activity.
    observed = day_observed(bars, panel)
    side = {
        (s, k): activity_matrix(bars, panel, f"{s}_{k}", observed)
        for s in ("bid", "ask")
        for k in ("volume", "ticks")
    }
    for w in [1, *cfg["rolling_windows"]]:
        for k in ("volume", "ticks"):
            b, a = rolling_sum(side["bid", k], w), rolling_sum(side["ask", k], w)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"imbalance_{k}_{w}"] = np.where(b + a > 0, (b - a) / (b + a), np.nan)
        quotes = side["bid", "ticks"] + side["ask", "ticks"]
        out[f"quote_ticks_{w}"] = np.log1p(rolling_mean(quotes, w))

    return {name: panel.series(m) for name, m in out.items()}
