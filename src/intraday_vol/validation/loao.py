"""Leave-one-asset-out library: the leave-one-asset-out experiment of PDF section 6.

For each development fold (expanding window, gap of H minutes: `protocol.py`), each horizon and
each asset a, the frozen pooled pipeline is fitted on the other assets' training rows and scores
the rows of a that the other models of stage 02 score (common support, R7). Nothing fitted
sees a: the training rows exclude it, and so do the statistics computed from them (medians,
scaling, tuning, early stopping, variance floor). One more channel is closed: the cross-asset
features `xa_*` of a training row average the other assets at the same minute, so they would carry
a's data into every other asset's row. They are recomputed without a (`xa_without`).

The models owner's code is imported unchanged (`model_study.FoldContext`,
`intraday_vol.models.fit`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from intraday_vol.config import ROOT
from intraday_vol.evaluation.metrics import variance_floor
from intraday_vol.features.cross_asset import cross_asset_features
from intraday_vol.models import study as ms
from intraday_vol.models.fit import temporal_inner

KEYS = ms.KEYS
WORK = ROOT / "data" / "processed" / "stage03"


def xa_columns(columns):
    return [c for c in columns if c.startswith("xa_")]


def xa_without(table, asset, fcfg):
    """`xa_*` of every other asset with `asset` removed from the universe (keys + xa columns).

    `table` is the full predictor table (all rows, labelled or not: the average at a minute needs
    every asset observed then). The held-out asset keeps its own original `xa_*`, which already
    averages the 16 others and never contains its own value.
    """
    rest = table.loc[
        table.asset != asset, KEYS + [c for c in table.columns if c.startswith(("ret_", "rv_"))]
    ]
    return cross_asset_features(rest, fcfg)


def swap_xa(data, replacement, asset):
    """Rows of the other assets take the recomputed `xa_*`; the rows of `asset` are untouched."""
    cols = xa_columns(replacement.columns)
    merged = data[KEYS].merge(replacement, on=KEYS, how="left", validate="one_to_one")
    own = (data.asset == asset).to_numpy()
    out = data.copy()
    for c in cols:
        out[c] = np.where(own, data[c].to_numpy(), merged[c].to_numpy()).astype(data[c].dtype)
    return out


class LoaoContext(ms.FoldContext):
    """Training frame without the held-out asset; scored rows are its rows on the common support.

    The baseline arrays come from the stage-02 context of the same fold, so that every model is
    scored against the same baseline on the same rows.
    """

    def __init__(self, data, fold, horizon, settings, policy, groups, held_out, std_ctx, n_jobs=4):
        self.h, self.policy, self.groups, self.n_jobs = horizon, policy, groups, n_jobs
        self.held_out = held_out
        self.settings = {**settings, "epsilon": policy.epsilon, "n_jobs": n_jobs}
        data = data.assign(y=np.log(data.rv + policy.epsilon))
        other = (data.asset != held_out).to_numpy()
        use = fold.train & other & (data.rv.gt(0).to_numpy() if policy.zero_rv == "drop" else True)
        self.train = data.loc[use]
        mine = std_ctx.score.asset.eq(held_out).to_numpy()
        self.score = data.loc[std_ctx.score.index[mine]]
        if self.score.empty:
            raise ValueError(f"{held_out} has no scored rows in this fold")
        if self.train.asset.eq(held_out).any():
            raise AssertionError("the held-out asset is in the training rows")
        self.inner_train, self.inner_valid = temporal_inner(
            self.train, horizon, settings["inner_fraction"]
        )
        self.base, self.mean = std_ctx.base[mine], std_ctx.mean[mine]
        self.available = std_ctx.available[mine]
        self.floor = variance_floor(self.train.rv, settings["variance_floor_quantile"])
        self._selected, self._tuned = {}, {}


def fold_predictions(
    data, fold, horizon, settings, policy, groups, spec, xa_loader, n_jobs, log=print
):
    """One (horizon, fold): predictions of the baseline and, for model `spec`, of the three fits.

    Columns: asset, timestamp, rv, y, base, pooled (the frozen fit on all assets, the held-out
    asset's earlier rows included), per_asset (its own past only), loao (the other assets only).
    Also returns one row per fit with its tuned parameters and training size.
    """
    kind, features = spec["model"], spec["features"]
    std = ms.FoldContext(data, fold, horizon, None, settings, policy, groups, n_jobs)
    out = std.score[["asset", "timestamp", "rv"]].copy()
    out["y"] = np.log(out.rv + policy.epsilon)
    out["base"] = std.base
    fits = []
    for name, strategy in (("pooled", "pooled"), ("per_asset", "per_asset")):
        row = std.candidate(kind, strategy, features)
        out[name] = std.last_result.pred
        fits.append(
            {
                "fit": name,
                "asset": "",
                "train_rows": len(std.train),
                "params": row["params"],
                "rmse_log": row["rmse_log"],
            }
        )
    out["loao"] = np.nan
    for asset in sorted(std.score.asset.unique()):
        view = swap_xa(data, xa_loader(asset), asset)
        ctx = LoaoContext(view, fold, horizon, settings, policy, groups, asset, std, n_jobs)
        row = ctx.candidate(kind, "pooled", features)
        out.loc[ctx.last_result.index, "loao"] = ctx.last_result.pred
        fits.append(
            {
                "fit": "loao",
                "asset": asset,
                "train_rows": len(ctx.train),
                "params": row["params"],
                "rmse_log": row["rmse_log"],
            }
        )
        log(
            f"h{horizon} {fold.name} {kind} {asset} loao rmse {row['rmse_log']:.4f} "
            f"({row['runtime_seconds']:.0f}s)"
        )
    if out.loao.isna().any():
        raise AssertionError("a scored row has no leave-one-asset-out forecast")
    return out, pd.DataFrame(fits)
