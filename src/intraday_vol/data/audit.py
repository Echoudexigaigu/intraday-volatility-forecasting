"""Development-only data audit, including raw observation status."""

import numpy as np
import pandas as pd

from intraday_vol.models.baseline import historical_rv
from intraday_vol.notebook_tools import context, development_table


def audit():
    root, cfg, settings, build = context()
    table, groups = development_table()
    cutoff = pd.Timestamp(cfg["validation"]["final_test_start"], tz=cfg["data"]["timezone"])
    assert not table.duplicated(["asset", "timestamp"]).any()
    missing = table[list(groups)].isna()
    finite = np.isinf(table[list(groups)]).sum()
    missing_by_feature = pd.DataFrame(
        {
            "feature": list(groups),
            "group": list(groups.values()),
            "missing_rate": missing.mean().reindex(groups).to_numpy(),
            "infinite": finite.reindex(groups).to_numpy(),
        }
    )
    missing_by_asset = missing.groupby(table.asset).mean().T.groupby(pd.Series(groups)).mean().T
    targets = pd.read_parquet(build / "features/targets.parquet")
    target_stats, zero_asset, raw_stats, session_stats = [], [], [], []
    for h in cfg["target"]["horizons"]:
        rv = targets.loc[
            targets.timestamp + pd.Timedelta(minutes=h) < cutoff,
            ["asset", "timestamp", f"rv_fwd_{h}"],
        ].rename(columns={f"rv_fwd_{h}": "rv"})
        v = rv.rv.dropna()
        target_stats.append(
            {
                "horizon": h,
                "valid": len(v),
                "zero": int(v.eq(0).sum()),
                "negative": int(v.lt(0).sum()),
                "infinite": int(np.isinf(v).sum()),
                "p01": v.quantile(0.01),
                "median": v.median(),
                "p99": v.quantile(0.99),
            }
        )
        z = rv.groupby("asset").rv.agg(valid="count", zero=lambda x: x.eq(0).sum()).reset_index()
        zero_asset.append(z.assign(horizon=h, zero_rate=z.zero / z.valid.replace(0, np.nan)))
    for a in cfg["data"]["assets"]:
        b = pd.read_parquet(build / "bars" / (a + ".parquet"))
        b = b.loc[b.timestamp < cutoff].copy()
        if b.empty:
            continue
        observed = b.has_trade.astype(bool)
        raw_stats.append(
            {
                "asset": a,
                "rows": len(b),
                "missing_trade_record": int((~observed).sum()),
                "missing_all_records": int((~observed & ~b.has_bid & ~b.has_ask).sum()),
                "invalid_observed_trade_close": int((observed & b.trade_close.isna()).sum()),
                "observed_zero_volume": int((observed & b.trade_volume.eq(0)).sum()),
                "observed_invalid_volume": int((observed & b.trade_volume.isna()).sum()),
                "excluded": int(b.excluded_interval.sum()),
            }
        )
        first = b.timestamp.dt.normalize().ne(b.timestamp.dt.normalize().shift())
        p = historical_rv(b, 1)
        session_stats.append(
            {
                "asset": a,
                "sessions": int(first.sum()),
                "first_minute_baseline_nonmissing": int(
                    p.loc[first.to_numpy(), "rv_past"].notna().sum()
                ),
            }
        )
    return (
        table,
        groups,
        missing_by_feature,
        missing_by_asset,
        pd.DataFrame(target_stats),
        pd.concat(zero_asset),
        pd.DataFrame(raw_stats),
        pd.DataFrame(session_stats),
    )
