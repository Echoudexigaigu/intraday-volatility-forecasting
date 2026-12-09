"""Why do sparse assets lose most strict labels? Measure it on development rows.

    .venv/bin/python -m intraday_vol.studies.label_coverage        # from the repository root

For every asset and horizon H this reports the share of minutes that carry a label under
  strict    (the build's `rv_fwd_H`: origin and all H+1 prices are observed trades),
  limited   (the build's `rv_fwd_H_limited`: a quiet minute is filled only if bid and ask are
             both observed in that minute),
  carry     (not in the build: a quiet minute keeps the last trade price of the session, with no
             quote condition; the origin must have a trade),
and the check that strict == "origin and every minute of the window has a trade". Writes
validation_part/reports/01-label-coverage.csv. Rows from the final split are never loaded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from intraday_vol.config import ROOT
from intraday_vol.data.ingest import active_build
from intraday_vol.validation.protocol import load_configs
from intraday_vol.validation.verify import read_development


def longest_runs(has_trade, day):
    """Longest run of consecutive trade minutes in each session."""
    runs = []
    for _, flags in has_trade.groupby(day.values):
        best = cur = 0
        for flag in flags.to_numpy():
            cur = cur + 1 if flag else 0
            best = max(best, cur)
        runs.append(best)
    return np.array(runs)


def window_all_traded(has_trade, day, horizon):
    """True where the origin and the next `horizon` minutes of the session all have a trade."""

    def forward_sum(x):
        return x[::-1].rolling(horizon + 1, min_periods=horizon + 1).sum()[::-1]

    return has_trade.astype(int).groupby(day.values).transform(forward_sum) == horizon + 1


def carry_forward(bars, day, horizon):
    """Valid mask and RV when a quiet minute keeps the session's last trade price."""
    last = bars.trade_close.where(bars.has_trade).groupby(day.values).ffill()
    squared = np.log(last).groupby(day.values).diff().pow(2)
    total = squared.fillna(0).groupby(day.values).cumsum()
    missing = squared.isna().astype(int).groupby(day.values).cumsum()
    end_total = total.groupby(day.values).shift(-horizon)
    end_missing = missing.groupby(day.values).shift(-horizon)
    ok = bars.has_trade & end_total.notna() & ((end_missing - missing) == 0)
    return ok, np.sqrt((end_total - total)[ok])


def main():
    cfg, _ = load_configs()
    assets, horizons = cfg["data"]["assets"], cfg["target"]["horizons"]
    run_dir = active_build(ROOT, cfg)
    label_cols = [f"rv_fwd_{h}{s}" for h in horizons for s in ("", "_limited")]
    targets = read_development(run_dir, cfg, ["asset", "timestamp"] + label_cols, "targets", assets)
    bars = read_development(
        run_dir,
        cfg,
        ["asset", "timestamp", "has_trade", "has_bid", "has_ask", "trade_close"],
        "bars",
        assets,
    )
    assert (bars[["asset", "timestamp"]].values == targets[["asset", "timestamp"]].values).all()
    rows = []
    for asset, index in bars.groupby("asset", sort=False).groups.items():
        g, t = bars.loc[index], targets.loc[index]
        day = g.timestamp.dt.normalize()
        quiet = ~g.has_trade
        runs = longest_runs(g.has_trade, day)
        both_quotes = (quiet & g.has_bid & g.has_ask).sum() / quiet.sum() if quiet.any() else np.nan
        row = dict(
            asset=asset,
            minutes=len(g),
            trade_share=g.has_trade.mean(),
            quiet_minutes_with_both_quotes=float(both_quotes),
            longest_trade_run_median=np.median(runs),
            longest_trade_run_p90=np.percentile(runs, 90),
            days_with_run_of_31=int((runs >= 31).sum()),
            days=len(runs),
        )
        for h in horizons:
            all_traded = window_all_traded(g.has_trade, day, h)
            strict = t[f"rv_fwd_{h}"].notna()
            ok, rv = carry_forward(g, day, h)
            limited = t[f"rv_fwd_{h}_limited"].notna()
            same = bool((strict == (all_traded & g.has_trade)).all())
            row.update(
                {
                    f"strict_{h}": strict.mean(),
                    f"limited_{h}": limited.mean(),
                    f"carry_{h}": ok.mean(),
                    f"carry_zero_rv_{h}": float((rv == 0).mean()),
                    f"strict_is_all_trades_{h}": same,
                }
            )
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "validation_part" / "reports" / "01-label-coverage.csv", index=False)
    show = table[
        [
            "asset",
            "trade_share",
            "strict_30",
            "limited_30",
            "carry_30",
            "strict_15",
            "limited_15",
            "carry_15",
        ]
    ]
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200):
        print(show.to_string(index=False))
    print(
        "strict label == origin and every window minute traded:",
        bool(table.filter(like="strict_is_all_trades").all().all()),
    )


if __name__ == "__main__":
    main()
