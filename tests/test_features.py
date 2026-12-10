"""Leakage and construction checks for the Section 4 features and the fold splits."""

import numpy as np
import pandas as pd
import pytest

from intraday_vol.features.build import KEYS, build_feature_table
from intraday_vol.features.cross_asset import leave_one_out_mean
from intraday_vol.features.panel import SessionPanel, rolling_mean, trailing_profile
from intraday_vol.features.price import realized_vol
from intraday_vol.features.selection import cumulative_top, forward_path, one_standard_error
from intraday_vol.validation.folds import (
    calendar_month_split,
    expanding_window_folds,
    inner_split,
)

ZONE = "America/New_York"
CFG = dict(
    windows=[1, 5, 15, 30],
    rolling_windows=[5, 15, 30, 60],
    long_window=60,
    ratio_short_windows=[5, 15],
    spread_change_lags=[1, 5],
    tod_lookback_days=3,
    tod_min_days=1,
    tod_smooth_minutes=5,
    tod_block_minutes=30,
    log_floor=1e-5,
    spread_floor=1e-6,
    session_open="09:30",
)


def synthetic_bars(asset, days=("2021-03-01", "2021-03-02", "2021-03-03"), seed=0):
    """Full regular sessions with random trades and quotes."""
    rng = np.random.default_rng(seed)
    stamps = pd.DatetimeIndex(
        np.concatenate(
            [pd.date_range(f"{d} 09:30", f"{d} 15:59", freq="min", tz=ZONE) for d in days]
        )
    )
    n = len(stamps)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    spread = close * rng.uniform(1e-4, 5e-4, n)
    trades = (rng.random(n) > 0.1) | (
        stamps.hour * 60 + stamps.minute == 570
    )  # always trade at 09:30
    bars = pd.DataFrame(
        {
            "timestamp": stamps,
            "asset": asset,
            "has_trade": trades,
            "has_bid": True,
            "has_ask": True,
            "excluded_interval": False,
        }
    )
    bars["trade_close"] = close
    bars["trade_high"] = close * (1 + rng.uniform(0, 1e-3, n))
    bars["trade_low"] = close * (1 - rng.uniform(0, 1e-3, n))
    for k, scale in [("volume", 1e4), ("value", 1e6), ("ticks", 50)]:
        bars[f"trade_{k}"] = rng.exponential(scale, n)
    for side in ("bid", "ask"):
        bars[f"{side}_volume"] = rng.integers(1, 1000, n)
        bars[f"{side}_ticks"] = rng.integers(1, 100, n)
    bars["bid_close"], bars["ask_close"] = close - spread / 2, close + spread / 2
    trade_cols = [c for c in bars if c.startswith("trade_")]
    bars.loc[~bars.has_trade, trade_cols] = np.nan
    return bars


def build(bars_by_asset):
    table, groups = build_feature_table(bars_by_asset, CFG)
    return table.set_index(KEYS).sort_index(), groups


def test_features_do_not_use_future_information():
    """Changing everything after minute t must leave every feature at t unchanged."""
    bars = {a: synthetic_bars(a, seed=i) for i, a in enumerate(("A", "B", "C"))}
    before, groups = build(bars)
    cut = pd.Timestamp("2021-03-02 11:00", tz=ZONE)
    rng = np.random.default_rng(99)
    changed = {}
    for a, frame in bars.items():
        frame = frame.copy()
        future = frame.timestamp > cut
        # One factor per minute for all prices keeps high >= low and bid < ask;
        # activity columns get their own factors.
        price_move = rng.uniform(0.9, 1.1, future.sum())
        for col in [c for c in frame if c.startswith(("trade_", "bid_", "ask_"))]:
            is_price = col.endswith(("close", "high", "low"))
            factor = price_move if is_price else rng.uniform(0.5, 2.0, future.sum())
            frame[col] = frame[col].astype(float)
            frame.loc[future, col] = frame.loc[future, col] * factor
        changed[a] = frame
    after, _ = build(changed)
    past = before.index.get_level_values("timestamp") <= cut
    pd.testing.assert_frame_equal(before[past], after[past])
    assert not before[~past].equals(after[~past])  # the perturbation did reach later rows
    assert len(groups) == before.shape[1]


def test_rolling_windows_stay_inside_the_session():
    bars = synthetic_bars("A")
    panel = SessionPanel(bars.timestamp)
    m = panel.matrix(np.ones(len(bars)))
    assert np.all(rolling_mean(m, 30)[:, 0] == 1)  # the open sees only itself
    table, _ = build({"A": bars})
    first = table.xs("A").loc[pd.Timestamp("2021-03-02 09:30", tz=ZONE)]
    assert np.isnan(first["rv_1"])  # no return at the open (no overnight move)
    assert first["ret_30"] == 0  # return since the session's first price


def test_realized_volatility_matches_definition():
    r = np.array([[np.nan, 0.01, -0.02, 0.03, 0.0]])
    full = realized_vol(r, 3)[0, 4]
    assert full == pytest.approx(np.sqrt(0.02**2 + 0.03**2 + 0.0))
    # Two of three minutes available: rescale to a three-minute window.
    assert realized_vol(r, 3)[0, 2] == pytest.approx(np.sqrt((0.01**2 + 0.02**2) * 3 / 2))


def test_time_of_day_profile_uses_earlier_sessions_only():
    m = np.arange(4 * 390, dtype=float).reshape(4, 390)
    profile = trailing_profile(m, days=2, min_days=1, smooth=1)
    assert np.isnan(profile[0]).all()
    np.testing.assert_allclose(profile[1], m[0])
    np.testing.assert_allclose(profile[3], m[1:3].mean(axis=0))


def test_cross_asset_average_excludes_the_target_asset():
    stamp = pd.Timestamp("2021-03-01 10:00", tz=ZONE)
    table = pd.DataFrame(
        {
            "asset": ["A", "B", "C", "A", "B"],
            "timestamp": [stamp] * 3 + [stamp + pd.Timedelta(minutes=1)] * 2,
            "ret_1": [1.0, 2.0, 6.0, 5.0, np.nan],
        }
    )
    loo = leave_one_out_mean(table, "ret_1")
    assert loo[(stamp, "A")] == 4.0 and loo[(stamp, "B")] == 3.5 and loo[(stamp, "C")] == 1.5
    later = stamp + pd.Timedelta(minutes=1)
    assert np.isnan(loo[(later, "A")])  # no other asset observed
    assert loo[(later, "B")] == 5.0  # B itself is missing; A is the only other asset
    assert (later, "C") not in loo.index  # no origin for C at this timestamp
    assert len(loo) == len(table)


def fold_config(start, end):
    return {
        "data": {"timezone": ZONE},
        "validation": {
            "fold_boundaries": [[start, end]],
            "final_test_start": "2021-07-01",
            "final_test_end_exclusive": "2021-08-01",
        },
    }


def test_folds_purge_overlapping_targets_and_skip_july():
    # A boundary inside the session shows the purge: the 09:45 origin's
    # 15-minute window reaches 10:00, so it is neither trained on nor scored.
    cfg = fold_config("2021-03-01 10:00", "2021-03-01 11:00")
    t = pd.Series(
        pd.to_datetime(
            [
                "2021-03-01 09:44",
                "2021-03-01 09:45",
                "2021-03-01 10:00",
                "2021-03-01 10:44",
                "2021-03-01 10:45",
                "2021-07-02 10:00",
            ]
        ).tz_localize(ZONE)
    )
    (fold,) = expanding_window_folds(t, 15, cfg)
    assert fold.train.tolist() == [True, False, False, False, False, False]
    assert fold.score.tolist() == [False, False, True, True, False, False]
    assert not any(f.name == "july_test" for f in expanding_window_folds(t, 15, cfg))
    assert expanding_window_folds(t, 15, cfg, include_test=True)[-1].score[-1]


def test_calendar_month_split_holds_out_the_last_training_month():
    t = pd.Series(
        pd.to_datetime(
            ["2021-01-29 15:50", "2021-01-31 23:58", "2021-02-01 09:30", "2021-02-26 15:00"]
        ).tz_localize(ZONE)
    )
    inner_train, inner_valid = calendar_month_split(t, np.ones(4, bool), 5)
    assert inner_train.tolist() == [True, False, False, False]  # 23:58 + 5 min ends in February
    assert inner_valid.tolist() == [False, False, True, True]


def test_inner_split_holds_out_the_last_fifth_of_the_training_days_with_a_purge():
    days = pd.bdate_range("2021-01-04", periods=10, tz=ZONE)  # 10 trading days
    t = pd.Series(days.repeat(2) + pd.to_timedelta([0, 15 * 60 + 58] * 10, unit="min"))
    train = np.ones(len(t), bool)
    train[0] = False  # a row outside the training window stays in neither part
    inner_train, inner_valid = inner_split(t, train, 5)
    cut = days[8]  # the last 20 % = the last 2 of 10 days
    assert inner_valid.tolist() == (t >= cut).tolist()
    # the 15:58 origin of day 8 ends at 16:03, still before the cut (day 9 starts at 00:00)
    assert not (inner_train & inner_valid).any()
    assert not inner_train[0] and not inner_valid[0]
    assert (t[inner_train] + pd.Timedelta(minutes=5) < cut).all()
    assert inner_train.sum() == 15  # days 0 to 7 (16 rows) minus the excluded first row


def test_inner_split_with_too_few_days_is_empty():
    t = pd.Series(pd.date_range("2021-01-04 09:30", periods=3, freq="min", tz=ZONE))
    inner_train, inner_valid = inner_split(t, np.ones(3, bool), 5)
    assert not inner_train.any() and not inner_valid.any()


def test_selection_helpers():
    assert one_standard_error(np.array([5.0, 3.2, 3.0, 3.1]), np.array([0.1, 0.1, 0.3, 0.1])) == 1
    importance = pd.Series({"a": 0.6, "b": 0.3, "c": 0.06, "d": 0.04})
    assert cumulative_top(importance, 0.95) == ["a", "b", "c"]
    assert cumulative_top(importance, 0.85) == ["a", "b"]


def test_forward_path_survives_indicators_that_sum_to_a_constant():
    """Five day-of-week indicators, centred, are exactly dependent: the path must still complete."""
    rng = np.random.default_rng(0)
    day = rng.integers(0, 5, size=4000)
    dummies = (day[:, None] == np.arange(5)).astype(float)
    X = np.column_stack([rng.normal(size=(4000, 3)), dummies])
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    y = X[:, 0] + 0.5 * X[:, 3] + rng.normal(size=4000)
    y = y - y.mean()
    order, betas = forward_path(X.T @ X * 100.0, X.T @ y * 100.0)
    assert sorted(order) == list(range(8))
    assert order[0] == 0 and all(np.isfinite(b).all() for b in betas)
