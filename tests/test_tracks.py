"""Stage 04: the HAR regressors use only what is known at the origin; the tests behind the
significance numbers behave on cases with a known answer."""

import numpy as np
import pandas as pd
import pytest

from intraday_vol.studies import tracks

TZ = "America/New_York"


def bars(seed=0, days=40, asset="AAA"):
    """One asset, `days` weekday sessions of 390 one-minute bars, every minute traded."""
    rng = np.random.default_rng(seed)
    frames = []
    for day in pd.bdate_range("2021-02-01", periods=days):
        stamps = pd.date_range(f"{day.date()} 09:30", periods=390, freq="min", tz=TZ)
        price = 100 * np.exp(np.cumsum(rng.normal(0, 3e-4, 390)))
        frames.append(
            pd.DataFrame(
                {
                    "asset": asset,
                    "timestamp": stamps,
                    "trade_close": price,
                    "has_trade": True,
                    "excluded_interval": False,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_har_features_ignore_the_future():
    b = bars()
    origin = b.timestamp.iloc[25 * 390 + 200]
    changed = b.copy()
    later = changed.timestamp > origin
    changed.loc[later, "trade_close"] = changed.loc[later, "trade_close"] * 1.5
    a, c = tracks.har_features(b, 15), tracks.har_features(changed, 15)
    upto = b.timestamp <= origin
    pd.testing.assert_frame_equal(a[upto], c[upto])
    assert not a[~upto].equals(c[~upto])  # the perturbation is visible after the origin


def test_daily_weekly_monthly_terms_never_use_the_same_session():
    b = bars()
    day = b.timestamp.dt.normalize()
    target = day.unique()[30]
    changed = b.copy()
    rows = day == target
    changed.loc[rows, "trade_close"] = changed.loc[rows, "trade_close"] * np.exp(
        np.random.default_rng(1).normal(0, 0.01, rows.sum())
    )
    a, c = tracks.har_features(b, 15), tracks.har_features(changed, 15)
    for col in ("har_day", "har_week", "har_month"):
        np.testing.assert_array_equal(a.loc[rows, col].to_numpy(), c.loc[rows, col].to_numpy())
    next_day = day.unique()[31]
    assert not np.allclose(a.loc[day == next_day, "har_day"], c.loc[day == next_day, "har_day"])


def test_first_session_has_no_daily_term_and_weekly_needs_three():
    f = tracks.har_features(bars(), 15)
    day = f.timestamp.dt.normalize()
    first, fourth = day.unique()[0], day.unique()[3]
    assert np.isnan(f.loc[day == first, "har_day"]).all()
    assert np.isnan(f.loc[day == day.unique()[2], "har_week"]).all()  # 2 earlier sessions
    assert np.isfinite(f.loc[day == fourth, "har_week"]).all()  # 3 earlier sessions


def frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(n, len(tracks.HAR_COLUMNS))), columns=tracks.HAR_COLUMNS)
    beta = np.array([0.4, 0.2, 0.1, 0.0, 0.1, 0.05, 0.05])
    x["y"] = -1.0 + x[tracks.HAR_COLUMNS].to_numpy() @ beta + rng.normal(0, 0.01, n)
    x["asset"] = np.where(np.arange(n) % 2, "AAA", "BBB")
    return x, beta


def test_har_ols_recovers_coefficients_and_ignores_the_scored_rows():
    train, beta = frame()
    score, _ = frame(200, seed=1)
    score_nan = score.copy()
    score_nan.loc[:50, "har_day"] = np.nan
    pred = tracks.fit_har(train, score, 1e-6)
    assert np.sqrt(np.mean((pred - score.y) ** 2)) < 0.03
    other = tracks.fit_har(train, score_nan, 1e-6)
    np.testing.assert_allclose(pred[51:], other[51:])  # NaN in scored rows touches only them
    shifted = score.copy()
    shifted["y"] += 100.0  # the scored outcome is never used
    np.testing.assert_array_equal(pred, tracks.fit_har(train, shifted, 1e-6))


def test_har_per_asset_fits_each_asset_alone():
    train, _ = frame()
    score, _ = frame(100, seed=2)
    moved = train.copy()
    moved.loc[moved.asset == "BBB", "y"] += 5.0  # only BBB's history changes
    a = tracks.fit_har(train, score, 1e-6, per_asset=True)
    b = tracks.fit_har(moved, score, 1e-6, per_asset=True)
    mine = (score.asset == "AAA").to_numpy()
    np.testing.assert_allclose(a[mine], b[mine])
    assert not np.allclose(a[~mine], b[~mine])


def losses(better, seed=0, days=60, per_day=50):
    rng = np.random.default_rng(seed)
    n = days * per_day
    stamps = pd.date_range("2021-03-01", periods=days, freq="D", tz=TZ).repeat(per_day)
    y = rng.normal(size=n)
    noise = rng.normal(size=n)
    return pd.DataFrame(
        {
            "timestamp": stamps,
            "y": y,
            "a": y + (0.5 if better else 1.0) * noise,
            "b": y + 1.0 * noise,
        }
    )


def test_bootstrap_and_dm_find_a_clear_difference_and_not_a_null_one():
    clear = tracks.day_table(losses(True), "a", "b")
    boot = tracks.day_bootstrap(clear, draws=2000)
    assert boot["diff_high"] < 0 and boot["rel_high"] < 0 and boot["days"] == 60
    dm = tracks.diebold_mariano((clear.sum_d / clear.n).to_numpy())
    assert dm["dm"] < -5 and dm["p"] < 1e-3
    null = tracks.day_table(losses(False), "a", "b")
    boot0 = tracks.day_bootstrap(null, draws=2000)
    assert boot0["mean_diff"] == 0.0 and boot0["diff_low"] == boot0["diff_high"] == 0.0
    rng = np.random.default_rng(3)
    noise = pd.Series(rng.normal(size=60))
    assert tracks.diebold_mariano(noise)["p"] > 0.01


def test_day_table_sums_over_assets_and_folds_of_a_day():
    f = losses(True)
    t = tracks.day_table(f, "a", "b")
    assert t.n.sum() == len(f) and (t.n == 50).all()
    np.testing.assert_allclose(t.sum_d.sum(), (((f.y - f.a) ** 2) - ((f.y - f.b) ** 2)).sum())


def test_holm_adjustment():
    p = np.array([0.01, 0.04, 0.03])
    np.testing.assert_allclose(tracks.holm(p), [0.03, 0.06, 0.06])
    adjusted = tracks.holm(np.array([0.5, 0.9, 0.001]))
    assert (adjusted >= np.array([0.5, 0.9, 0.001])).all() and (adjusted <= 1).all()


def test_asset_quantile_swap_keeps_other_columns_and_assets_apart():
    z = np.arange(24, dtype=np.float32).reshape(8, 3)
    assets = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    out = tracks.asset_quantile_swap(z, assets, 1, 0.5)
    np.testing.assert_array_equal(out[:, [0, 2]], z[:, [0, 2]])
    assert set(out[:4, 1]) == {np.median(z[:4, 1])} and set(out[4:, 1]) == {np.median(z[4:, 1])}


def test_dm_rejects_nothing_on_constant_zero_series():
    out = tracks.diebold_mariano(np.zeros(30))
    assert np.isnan(out["dm"])
    with pytest.raises(ValueError):
        tracks.fit_har(frame()[0], frame(10)[0].assign(asset="ZZZ"), 1e-6, per_asset=True)


# ----- the ensemble in the frozen path (D-025) ------------------------------------------------


class StubContext:
    """Just enough of FoldContext for `ensemble`: two members with known forecasts."""

    def __init__(self):
        self.frame = pd.DataFrame(
            {"asset": ["A", "A"], "timestamp": [1, 2], "rv": [1.0, 2.0], "y": [0.0, 1.0]}
        )
        self.forecasts = {"ridge": [1.0, 3.0], "xgboost": [3.0, 5.0]}
        self.seen = []

    def candidate(self, kind, strategy, mode):
        self.seen.append(kind)
        self.last_result = self.frame.assign(pred=self.forecasts[kind])
        return {"model": kind, "n_features": 4, "runtime_seconds": 1.0, "params": "{}"}

    def metrics(self, pred):
        return {"mean_pred": float(np.mean(pred))}


def test_ensemble_is_the_plain_mean_of_the_two_tuned_members():
    from intraday_vol.studies import model_study as ms

    ctx = StubContext()
    row = ms.FoldContext.ensemble(ctx, "pooled", "all")
    np.testing.assert_allclose(ctx.last_result.pred, [2.0, 4.0])
    assert row["model"] == "ensemble" and row["mean_pred"] == 3.0
    assert ctx.seen == ["ridge", "xgboost"] and row["runtime_seconds"] == 2.0
    assert list(ctx.last_result.columns) == ["asset", "timestamp", "rv", "y", "pred"]


def test_frozen_files_hold_the_stage_04_choice():
    """h5 stays XGBoost; h15 and h30 hold the ensemble, with the mean RMSE of the selection table
    and the replaced stage 02 entry (D-025). A rerun of stage 02 must not revert them."""
    import json

    import pandas as pd

    from intraday_vol.studies import model_study as ms
    from intraday_vol.studies import report_study as rs
    from intraday_vol.validation import final as fr

    chosen = pd.read_csv(fr.ROOT / "validation_part/reports/04-selection.csv")
    chosen = chosen[(chosen.candidate_set == "with HAR and ensemble") & chosen.chosen]
    xgboost = {"model": "xgboost", "strategy": "pooled", "features": "all"}
    for h in (5, 15, 30):
        frozen = json.loads((fr.FROZEN / f"h{h}.json").read_text())
        row = chosen[chosen.horizon == h].iloc[0]
        assert frozen["spec"]["model"] == row.model
        assert abs(frozen["mean_fold_rmse_log"] - row.mean_rmse) < 1e-9
        assert rs.stage02_spec(frozen) == xgboost  # the stage 02 tables read this
        if h == 5:
            assert frozen["spec"] == xgboost and "replaces" not in frozen
        else:
            assert tuple(frozen["spec"]["members"]) == ms.ENSEMBLE_MEMBERS
            assert frozen["replaces"]["spec"] == xgboost


def test_stage02_spec_prefers_the_replaced_entry():
    from intraday_vol.studies import report_study as rs

    assert rs.stage02_spec({"spec": {"model": "a"}}) == {"model": "a"}
    assert rs.stage02_spec(
        {"spec": {"model": "ensemble"}, "replaces": {"spec": {"model": "xgboost"}}}
    ) == {"model": "xgboost"}


def test_complexity_order_of_the_stage_04_candidates():
    from intraday_vol.studies import model_study as ms

    c = ms.complexity
    assert c("xgboost", "pooled", "all") == (1, 0, 1, 1)  # unchanged from stage 02
    assert c("har", "pooled", "fixed") < c("lasso", "pooled", "nested")
    assert c("har", "per_asset", "fixed") > c("lasso", "pooled", "nested")  # D-016 strategy order
    assert c("ensemble", "pooled", "all") > c("xgboost", "pooled", "all")
    assert c("ensemble", "pooled", "all") < c("xgboost", "per_asset", "nested")


def test_frozen_files_name_a_spec_the_final_run_can_execute():
    import json

    from intraday_vol.studies import model_study as ms
    from intraday_vol.validation import final as fr

    for h in (5, 15, 30):
        frozen = json.loads((fr.FROZEN / f"h{h}.json").read_text())
        spec = frozen["spec"]
        assert frozen["choice"] == "model" and frozen["horizon"] == h
        assert spec["strategy"] == "pooled" and spec["features"] == "all"
        if spec["model"] == "ensemble":
            assert tuple(spec["members"]) == ms.ENSEMBLE_MEMBERS
        else:
            assert spec["model"] in ms.MODELS
