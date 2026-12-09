"""Section 4.2: trading-activity features.

The vendor only writes a trade bar for minutes with trades, so a scheduled
minute without a trade record counts as zero volume, value and ticks once the
session has shown any record (trade, bid or ask). Before the first record of a
session a quiet market cannot be told apart from a data outage, so activity
stays missing there; on a day with no records at all it stays missing all day.

Activity is heavy-tailed, so every level is used as log(1 + x). For a fixed
window a rolling total is the moving average times w, so after the log the
two differ only by a constant; only the moving averages are kept.
"""

import numpy as np

from intraday_vol.features.panel import rolling_mean, trailing_profile


def day_observed(bars, panel):
    """Day x minute mask: True from the session's first record (any block) onward."""
    seen = np.nan_to_num(panel.matrix(bars[["has_trade", "has_bid", "has_ask"]].any(axis=1)))
    return panel.in_grid() & (np.maximum.accumulate(seen, axis=1) > 0)


def activity_matrix(bars, panel, column, observed):
    m = panel.matrix(bars[column])
    return np.where(observed & np.isnan(m), 0.0, m)


def activity_features(bars, panel, cfg):
    observed = day_observed(bars, panel)
    out = {}
    raw = {
        k: activity_matrix(bars, panel, f"trade_{k}", observed)
        for k in ("volume", "value", "ticks")
    }

    # Current-minute levels and rolling moving averages.
    for key, m in raw.items():
        out[f"log_{key}"] = np.log1p(m)
        for w in cfg["rolling_windows"]:
            out[f"{key}_ma_{w}"] = np.log1p(rolling_mean(m, w))

    # Volume acceleration: this minute's volume relative to its recent average.
    for w in cfg["rolling_windows"]:
        out[f"volume_accel_{w}"] = out["log_volume"] - out[f"volume_ma_{w}"]

    # Volume relative to the asset's typical volume at the same time of day,
    # taken from the previous `tod_lookback_days` sessions.
    profile_args = dict(
        days=cfg["tod_lookback_days"],
        min_days=cfg["tod_min_days"],
        smooth=cfg["tod_smooth_minutes"],
    )
    for name in ["log_volume", *[f"volume_ma_{w}" for w in cfg["rolling_windows"]]]:
        suffix = "1" if name == "log_volume" else name.rsplit("_", 1)[1]
        out[f"volume_tod_{suffix}"] = out[name] - trailing_profile(out[name], **profile_args)

    return {name: panel.series(m) for name, m in out.items()}
