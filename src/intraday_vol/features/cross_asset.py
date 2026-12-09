"""Section 4.4 (cross-asset part): what the other assets are doing at the same minute.

For a target asset a at minute t, `xa_ret_w` is the average of `ret_w` over the
other assets observed at t, and `xa_rv_w` is the average of their `rv_w` (log
realized volatility). Asset a's own value is left out of the average, so these
features describe broader market conditions rather than repeat a's own
features. Assets cover slightly different date ranges, so the average uses the
other assets that have a value at that minute (up to 16).

Both inputs are computed from bars that close at or before t, so the features
are available at time t.
"""

import pandas as pd


def leave_one_out_mean(table, column):
    """Average of `column` across the other assets at each timestamp."""
    wide = table.pivot(index="timestamp", columns="asset", values=column)
    total, count = wide.sum(axis=1), wide.notna().sum(axis=1)
    own_total = wide.fillna(0).rsub(total, axis=0)
    own_count = wide.notna().astype(int).rsub(count, axis=0)
    # Preserve undefined averages for real origin rows; do not invent asset-time keys.
    loo = (own_total / own_count.where(own_count > 0)).stack(future_stack=True)
    keys = pd.MultiIndex.from_frame(table[["timestamp", "asset"]])
    return loo.reindex(keys).rename(f"xa_{column}")


def cross_asset_features(table, cfg):
    """Return a frame with asset, timestamp, xa_ret_w and xa_rv_w columns."""
    columns = [f"{k}_{w}" for k in ("ret", "rv") for w in cfg["windows"]]
    parts = [leave_one_out_mean(table, c) for c in columns]
    return pd.concat(parts, axis=1).reset_index()
