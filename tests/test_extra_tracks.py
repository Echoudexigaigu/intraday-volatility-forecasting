"""Extra studies (imputation): what is fitted for the two extra tracks uses training rows only,
observed cells are never overwritten, and the time-of-day adjustment is undone exactly."""

import numpy as np
import pandas as pd

from intraday_vol.extras import imputation_tod as et

TZ = "America/New_York"
ASSETS = ["A", "B", "C", "D", "E"]


def panel(days=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for day in pd.bdate_range("2021-03-01", periods=days):
        stamps = pd.date_range(f"{day.date()} 09:30", periods=390, freq="min", tz=TZ)
        common = rng.normal(0, 1, 390)
        for k, a in enumerate(ASSETS):
            minute = np.arange(390)
            shape = 1.0 * np.exp(-minute / 60) + 0.3 * (minute / 390) ** 2  # U-shaped level
            rows.append(
                pd.DataFrame(
                    {
                        "asset": a,
                        "timestamp": stamps,
                        "rv_15": shape + 0.2 * k + 0.5 * common + rng.normal(0, 0.1, 390),
                        "hl_range_5": shape + rng.normal(0, 0.1, 390),
                        "other": rng.normal(0, 1, 390),
                        "y": shape + 0.2 * k + rng.normal(0, 0.1, 390),
                    }
                )
            )
    return (
        pd.concat(rows, ignore_index=True)
        .sort_values(["asset", "timestamp"])
        .reset_index(drop=True)
    )


def flags(table):
    return table[["asset", "timestamp"]].assign(
        has_trade=True, trade_close=100.0, has_bid=True, has_ask=True, excluded_interval=False
    )


def test_profile_is_fitted_on_training_rows_only():
    data = panel()
    cut = data.timestamp.dt.normalize().unique()[4]
    train, score = data[data.timestamp < cut], data[data.timestamp >= cut]
    cols = ["rv_15", "hl_range_5", "other"]
    a_train, a_score, a_offset, _ = et.adjust(train, score, cols)
    changed = score.assign(y=score.y + 5.0, rv_15=score.rv_15 * 3, hl_range_5=score.hl_range_5 - 2)
    b_train, _, b_offset, _ = et.adjust(train, changed, cols)
    pd.testing.assert_frame_equal(a_train, b_train)  # nothing of the scored rows entered
    np.testing.assert_array_equal(a_offset, b_offset)
    moved = train.assign(y=train.y + 1.0 * (train.timestamp.dt.hour < 11))
    assert not np.allclose(et.adjust(moved, score, cols)[2], a_offset)  # the training rows do
    assert (a_score["other"] == score["other"]).all()  # features that are not volatility stay


def test_adjustment_is_undone_exactly_and_removes_the_shape():
    data = panel()
    cut = data.timestamp.dt.normalize().unique()[4]
    train, score = data[data.timestamp < cut], data[data.timestamp >= cut]
    adj_train, _, offset, (shapes, _) = et.adjust(train, score, ["rv_15"])
    shift = et.lookup_profile((shapes, _), train.asset, et.tod_bins(train.timestamp))
    np.testing.assert_allclose(adj_train.y.to_numpy() + shift, train.y.to_numpy())
    # the intraday shape of the target is mostly gone, the asset level is kept
    by_bin = adj_train.groupby(et.tod_bins(adj_train.timestamp)).y.mean()
    raw_bin = train.groupby(et.tod_bins(train.timestamp)).y.mean()
    assert by_bin.std() < 0.2 * raw_bin.std()
    assert abs(adj_train.y.mean() - train.y.mean()) < 1e-6
    assert len(offset) == len(score)


def test_asset_without_rows_in_a_bin_gets_the_pooled_shape():
    rng = np.random.default_rng(1)
    asset = np.array(["A"] * 200 + ["B"] * 3)
    bins = np.concatenate([rng.integers(0, et.N_BINS, 200), [5, 5, 5]])
    shapes, pooled = et.fit_profile(asset, bins, rng.normal(size=203))
    free = [b for b in range(et.N_BINS) if b not in set(bins[200:])]
    # B has three rows in bin 5 only: everywhere else B follows the pooled shape exactly
    np.testing.assert_allclose(shapes["B"][free], pooled[free])


def test_mf_fill_touches_missing_cells_only_and_ignores_later_rows():
    data = panel()
    table = data[["asset", "timestamp", "rv_15"]].copy()
    cut = table.timestamp.dt.normalize().unique()[4]
    hole = (table.asset == "C") & (table.timestamp == cut + pd.Timedelta(hours=11))
    table.loc[hole, "rv_15"] = np.nan
    until = table.timestamp.max() + pd.Timedelta(minutes=1)
    fill, _ = et.mf_fill(table, flags(table), ["rv_15"], cut, until)
    filled = fill.loc[fill.rv_15.notna()]
    assert len(filled) == 1 and filled.asset.iloc[0] == "C"  # only the missing cell
    other = table.assign(
        rv_15=np.where(table.timestamp > cut + pd.Timedelta(hours=12), table.rv_15 + 9, table.rv_15)
    )  # later minutes only
    again, _ = et.mf_fill(other, flags(other), ["rv_15"], cut, until)
    assert np.isclose(again.rv_15.dropna().iloc[0], filled.rv_15.iloc[0])  # loadings: past only
    out, counts = et.apply_fill(table, fill, ["rv_15"])
    observed = table.rv_15.notna()
    np.testing.assert_array_equal(out.rv_15[observed], table.rv_15[observed])
    assert counts.sum() == 1 and out.rv_15.notna().all()


def test_mf_never_fills_an_asset_without_training_history():
    data = panel()
    table = data[["asset", "timestamp", "rv_15"]].copy()
    cut = table.timestamp.dt.normalize().unique()[4]
    late = (table.asset == "E") & (table.timestamp < cut)
    table = table.loc[~late]  # E starts in the scored period
    table.loc[(table.asset == "E") & (table.timestamp == cut + pd.Timedelta(hours=11)), "rv_15"] = (
        np.nan
    )
    fill, _ = et.mf_fill(
        table, flags(table), ["rv_15"], cut, table.timestamp.max() + pd.Timedelta(minutes=1)
    )
    assert fill.rv_15.isna().all()


def test_reconstruction_hides_scored_cells_only_and_centres_on_the_fit_window():
    data = panel()
    table = data[["asset", "timestamp", "rv_15"]].copy()
    cut = table.timestamp.dt.normalize().unique()[4]
    until = table.timestamp.max() + pd.Timedelta(minutes=1)
    cells = et.reconstruction(table, flags(table), ["rv_15"], cut, until, share=0.2)
    assert len(cells) > 0 and cells.feature.eq("rv_15").all()
    fit = table[table.timestamp < cut].pivot(index="timestamp", columns="asset", values="rv_15")
    for asset, part in cells.groupby("asset"):
        assert np.isclose(part.asset_median.iloc[0], np.nanmedian(fit[asset]))
    assert np.isclose(cells.pooled_median.iloc[0], np.nanmedian(fit.to_numpy()))
    scored_truth = table[table.timestamp >= cut].rv_15
    assert cells.truth.between(scored_truth.min(), scored_truth.max()).all()  # scored period
    assert 0.1 < len(cells) / len(scored_truth) < 0.3  # about 20 % hidden
