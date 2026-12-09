import numpy as np
import pandas as pd

from intraday_vol.evaluation.metrics import (
    regression_metrics,
    residual_calibration,
    variance_predictions,
)
from intraday_vol.models.baseline import historical_rv
from intraday_vol.models.fit import fit_predict, temporal_inner
from intraday_vol.models.strategies import FeatureTransform


def test_strict_baseline_no_overnight_or_future():
    t = pd.to_datetime(
        [
            "2021-01-04 15:58",
            "2021-01-04 15:59",
            "2021-01-05 09:30",
            "2021-01-05 09:31",
            "2021-01-05 09:32",
        ]
    )
    b = pd.DataFrame(
        dict(
            asset="A",
            timestamp=t,
            trade_close=[100, 101, 200, 202, 204],
            has_trade=True,
            excluded_interval=False,
        )
    )
    p = historical_rv(b, 1).rv_past
    assert np.isnan(p.iloc[0]) and np.isnan(p.iloc[2])
    assert np.isclose(p.iloc[3], np.log(202 / 200))
    b.loc[4, "trade_close"] = 1000
    np.testing.assert_allclose(p.iloc[:4], historical_rv(b, 1).rv_past.iloc[:4], equal_nan=True)


def test_train_only_transform():
    x = pd.DataFrame({"x": [1.0, 3.0, np.nan], "empty": [np.nan] * 3})
    a = pd.Series(["A", "A", "B"])
    f = FeatureTransform("pooled_with_asset_id").fit(x, a)
    z = f.transform(pd.DataFrame({"x": [np.nan, 1000.0], "empty": [np.nan, np.nan]}), ["A", "B"])
    assert np.isfinite(z).all()
    assert z[0, 0] == 0 and z[0, 2] == 1 and z[1, 3] == 1


def test_purge():
    t = pd.date_range("2021-01-01", periods=6 * 24 * 60, freq="min")
    tr, va = temporal_inner(pd.DataFrame({"timestamp": t}), 30)
    assert tr.timestamp.max() + pd.Timedelta(minutes=30) < va.timestamp.min()


def test_metrics_zero_safe_and_benchmark():
    rv = np.array([0.0, 0.001, 0.002])
    y = np.log(rv + 1e-8)
    b = np.full(3, -7.0)
    v = variance_predictions(y, 1e-8, residual_calibration([]))
    m = regression_metrics(rv, y, b, b, 1e-8, 1e-10, v)
    assert m["rmse_log"] == 0
    assert m["r2_vs_base"] == 1
    assert np.isfinite(m["qlike_direct"])
    assert m["clip_rate_direct"] > 0


def test_linear_fit():
    t = pd.date_range("2021-01-01", periods=200, freq="h")
    x = np.linspace(0, 1, 200)
    d = pd.DataFrame({"timestamp": t, "asset": "A", "x": x, "y": -7 + x})
    settings = dict(inner_fraction=0.2, min_train_rows=10, epsilon=1e-8)
    for k in ["ridge", "lasso"]:
        p, cal, _ = fit_predict(
            d.iloc[:150], d.iloc[150:], ["x"], "pooled", k, 5, settings, {"alpha": 0.001}
        )
        assert np.isfinite(p).all()
        assert np.mean((p - d.y.iloc[150:]) ** 2) < 0.01


def test_boosted_fit():
    t = pd.date_range("2021-01-01", periods=200, freq="h")
    x = np.linspace(0, 1, 200)
    d = pd.DataFrame({"timestamp": t, "asset": "A", "x": x, "y": -7 + x})
    settings = dict(
        inner_fraction=0.2,
        min_train_rows=10,
        epsilon=1e-8,
        max_rounds=10,
        early_stopping_rounds=3,
        device="cpu",
        n_jobs=1,
        seed=42,
    )
    chosen = {"params": {"max_depth": 2, "learning_rate": 0.1}, "rounds": 10}
    p, cal, rounds = fit_predict(
        d.iloc[:150], d.iloc[150:], ["x"], "pooled", "xgboost", 5, settings, chosen
    )
    assert np.isfinite(p).all() and 1 <= rounds <= 10
