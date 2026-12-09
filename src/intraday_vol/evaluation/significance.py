"""Paired day-block bootstrap of prediction loss differences."""

import numpy as np
import pandas as pd


def paired_day_bootstrap(a, b, draws=2000, seed=42):
    keys = ["asset", "timestamp"]
    d = a[keys + ["y", "pred"]].merge(
        b[keys + ["y", "pred"]], on=keys, suffixes=("_a", "_b"), validate="one_to_one"
    )
    if len(d) != len(a) or len(d) != len(b) or not np.allclose(d.y_a, d.y_b):
        raise ValueError("Predictions must use identical support and target")
    diff = (d.y_a - d.pred_a) ** 2 - (d.y_b - d.pred_b) ** 2
    daily = (
        pd.DataFrame({"day": d.timestamp.dt.date, "diff": diff})
        .groupby("day")["diff"]
        .agg(["sum", "count"])
    )
    n = len(daily)
    if n < 2:
        raise ValueError("At least two trading days required")
    idx = np.random.default_rng(seed).integers(0, n, (draws, n))
    boot = daily["sum"].to_numpy()[idx].sum(1) / daily["count"].to_numpy()[idx].sum(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "loss_difference_a_minus_b": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "trading_days": n,
        "rows": len(d),
        "draws": draws,
    }
