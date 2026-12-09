"""Leave-one-asset-out: the held-out asset reaches no statistic used in training.

1. The cross-asset features of a training row are recomputed without the held-out asset.
2. The held-out asset's own earlier rows (features, labels, cross-asset inputs) change nothing in
   its leave-one-asset-out forecasts, while they do change the pooled fit that saw them.
3. The scored rows are the held-out asset's rows on the common support of the other models.
"""

import numpy as np
import pandas as pd

from intraday_vol.config import load_configs
from intraday_vol.features.build import feature_config
from intraday_vol.features.cross_asset import cross_asset_features
from intraday_vol.models import study as ms
from intraday_vol.validation import loao
from intraday_vol.validation.folds import protocol_folds

ASSETS = ["AAA", "BBB", "CCC", "DDD"]
WINDOWS = (1, 5, 15, 30)


def raw_table(seed=0):
    """Predictors incl. the inputs of the cross-asset features, labels and past RV."""
    rng = np.random.default_rng(seed)
    cfg, settings = load_configs()
    stamps = pd.date_range(
        "2021-01-04 09:30", "2021-03-31 15:30", freq="7min", tz=cfg["data"]["timezone"]
    )
    minutes = stamps.hour * 60 + stamps.minute
    stamps = stamps[(minutes >= 570) & (minutes < 930)]
    frames = []
    for asset in ASSETS:
        n = len(stamps)
        names = ["f0", "f1"] + [f"{k}_{w}" for k in ("ret", "rv") for w in WINDOWS]
        f = pd.DataFrame(rng.normal(size=(n, len(names))).astype("float32"), columns=names)
        f.insert(0, "timestamp", stamps)
        f.insert(0, "asset", asset)
        f["rv"] = np.exp(-6 + 0.5 * f.f0.to_numpy() + 0.1 * rng.normal(size=n))
        f["rv_past"] = np.exp(-6 + 0.3 * f.f0.to_numpy() + 0.2 * rng.normal(size=n))
        frames.append(f)
    return pd.concat(frames, ignore_index=True), cfg, settings


def with_xa(table, cfg):
    """The predictor table as the build makes it: xa_* averages the other assets (all four)."""
    cross = cross_asset_features(table, feature_config(cfg))
    out = table.merge(cross, on=loao.KEYS, how="left", validate="one_to_one")
    out = out.sort_values(loao.KEYS).reset_index(drop=True)
    groups = {c: "price" for c in out.columns if c not in loao.KEYS + ["rv", "rv_past"]}
    return out, groups


def test_xa_without_ignores_the_held_out_asset():
    table, cfg, _ = raw_table()
    fcfg = feature_config(cfg)
    base = loao.xa_without(table, "CCC", fcfg)
    assert "CCC" not in set(base.asset)
    changed = table.copy()
    mine = changed.asset == "CCC"
    changed.loc[mine, [c for c in changed if c.startswith(("ret_", "rv_"))]] += 100.0
    assert loao.xa_without(changed, "CCC", fcfg).equals(base)
    # and it is the mean of the remaining assets at the same minute
    at = table.timestamp.iloc[40]
    expected = table[(table.timestamp == at) & table.asset.isin(["BBB", "DDD"])].ret_5.mean()
    got = base[(base.timestamp == at) & (base.asset == "AAA")].xa_ret_5.iloc[0]
    assert np.isclose(got, expected, rtol=1e-5)


def test_swap_keeps_the_held_out_rows_and_replaces_the_others():
    table, cfg, _ = raw_table()
    data, _ = with_xa(table, cfg)
    replacement = loao.xa_without(table, "CCC", feature_config(cfg))
    swapped = loao.swap_xa(data, replacement, "CCC")
    own = (data.asset == "CCC").to_numpy()
    assert swapped.loc[own, "xa_rv_5"].equals(data.loc[own, "xa_rv_5"])
    assert not np.allclose(
        swapped.loc[~own, "xa_rv_5"].to_numpy(),
        data.loc[~own, "xa_rv_5"].to_numpy(),
        equal_nan=True,
    )
    assert swapped.drop(columns=loao.xa_columns(swapped)).equals(
        data.drop(columns=loao.xa_columns(data))
    )


def run(table, cfg, settings, groups_from, held_out="CCC"):
    data, groups = groups_from
    folds = protocol_folds(data[loao.KEYS], 5, cfg, settings)
    fold = next(f for f in folds if f.name == "fold_1")
    fcfg = feature_config(cfg)

    def loader(asset):
        return loao.xa_without(table, asset, fcfg)

    pred, fits = loao.fold_predictions(
        data,
        fold,
        5,
        settings,
        ms.POLICIES["drop"],
        groups,
        {"model": "ridge", "strategy": "pooled", "features": "all"},
        loader,
        1,
        log=lambda *a: None,
    )
    return fold, pred, fits


def test_the_held_out_asset_changes_nothing_it_is_not_scored_on():
    table, cfg, settings = raw_table()
    first = run(table, cfg, settings, with_xa(table, cfg))
    fold, pred, fits = first
    # change every earlier row of CCC (features, labels, the inputs of the cross-asset features)
    changed = table.copy()
    early = ((changed.asset == "CCC") & (changed.timestamp < fold.start)).to_numpy()
    rng = np.random.default_rng(5)
    for c in [c for c in changed if c not in ("asset", "timestamp", "rv", "rv_past")]:
        changed.loc[early, c] = (rng.normal(size=int(early.sum())) * 3).astype("float32")
    for c in ("rv", "rv_past"):
        changed.loc[early, c] = np.exp(rng.normal(-3, 1, size=int(early.sum())))
    second = run(changed, cfg, settings, with_xa(changed, cfg))
    a, b = first[1], second[1]
    ccc = a.asset == "CCC"
    assert ccc.any()
    assert np.array_equal(a.loc[ccc, "loao"].to_numpy(), b.loc[ccc, "loao"].to_numpy())
    # the pooled fit and the per-asset fit did see those rows, so the check can tell
    assert not np.allclose(a.loc[ccc, "pooled"], b.loc[ccc, "pooled"])
    assert not np.allclose(a.loc[ccc, "per_asset"], b.loc[ccc, "per_asset"])
    mine = "fit == 'loao' and asset == 'CCC'"  # the other assets' fits did train on those rows
    assert fits.query(mine).params.iloc[0] == second[2].query(mine).params.iloc[0]


def test_scored_rows_are_the_common_support_and_each_asset_once():
    table, cfg, settings = raw_table()
    data, groups = with_xa(table, cfg)
    fold, pred, fits = run(table, cfg, settings, (data, groups))
    std_rows = ms.FoldContext(data, fold, 5, cfg, settings, ms.POLICIES["drop"], groups, 1)
    assert pred.index.equals(std_rows.score.index)
    assert not pred.duplicated(loao.KEYS).any()
    assert sorted(fits.query("fit == 'loao'").asset) == sorted(pred.asset.unique())
    pooled_rows = fits.query("fit == 'pooled'").train_rows.iloc[0]
    assert (fits.query("fit == 'loao'").train_rows < pooled_rows).all()
