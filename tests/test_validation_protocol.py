"""Protocol tests for src/intraday_vol/validation/folds.py and the July lock (PDF section 6).

They use the real `configs/experiment.yaml` and synthetic one-minute origins, so no data
is needed. `tests/test_features.py` already checks one 15-minute purge around a custom
boundary; these tests check the configured folds, every horizon and the July lock.
"""

from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from intraday_vol.models.run_regression import load_panel, run
from intraday_vol.validation.folds import expanding_window_folds, period_bounds

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
ZONE = CFG["data"]["timezone"]
HORIZONS = CFG["target"]["horizons"]
JULY = pd.Timestamp("2021-07-01", tz=ZONE)
AUGUST = pd.Timestamp("2021-08-01", tz=ZONE)
MINUTE = pd.Timedelta(minutes=1)


@pytest.fixture(scope="module")
def origins():
    """Every minute from 2021-01-04 to 2021-08-02, as one origin per minute."""
    return pd.Series(
        pd.date_range("2021-01-04", "2021-08-03", freq="min", tz=ZONE, inclusive="left")
    )


def all_folds(origins, horizon, include_test=True):
    return expanding_window_folds(origins, horizon, CFG, include_test=include_test)


def test_configured_periods_follow_the_pdf_table():
    bounds = CFG["validation"]["fold_boundaries"]
    assert bounds == [
        ["2021-03-01", "2021-04-01"],
        ["2021-04-01", "2021-05-01"],
        ["2021-05-01", "2021-06-01"],
        ["2021-06-01", "2021-07-01"],
    ]
    assert CFG["validation"]["final_test_start"] == "2021-07-01"
    assert CFG["validation"]["final_test_end_exclusive"] == "2021-08-01"
    assert len(CFG["validation"]["fold_boundaries"]) == len(bounds)
    assert CFG["target"]["horizons"] == [5, 15, 30]


def test_default_folds_are_the_four_months_and_never_the_july_test():
    names_and_bounds = [(n, s, e) for n, s, e in period_bounds(CFG)]
    assert [n for n, _, _ in names_and_bounds] == ["fold_1", "fold_2", "fold_3", "fold_4"]
    assert names_and_bounds[-1][2] == JULY
    t = pd.Series(pd.date_range("2021-01-04", periods=5, freq="D", tz=ZONE))
    assert [f.name for f in expanding_window_folds(t, 5, CFG)] == [
        "fold_1",
        "fold_2",
        "fold_3",
        "fold_4",
    ]


def test_the_july_fold_exists_only_on_request_and_comes_last(origins):
    folds = all_folds(origins, 15)
    assert [f.name for f in folds] == ["fold_1", "fold_2", "fold_3", "fold_4", "july_test"]
    assert (folds[-1].start, folds[-1].end) == (JULY, AUGUST)


def test_period_boundaries_are_local_midnights_across_the_march_dst_change():
    # New York moves to summer time on 2021-03-14, inside fold_1's month. A boundary built
    # as a fixed UTC offset would be an hour off for every later period.
    hours = {
        name: start.utcoffset() / pd.Timedelta(hours=1)
        for name, start, _ in period_bounds(CFG, include_test=True)
    }
    assert hours == {
        "fold_1": -5.0,
        "fold_2": -4.0,
        "fold_3": -4.0,
        "fold_4": -4.0,
        "july_test": -4.0,
    }
    for _, start, end in period_bounds(CFG, include_test=True):
        assert (start.hour, start.minute) == (0, 0) and (end.hour, end.minute) == (0, 0)


@pytest.mark.parametrize("horizon", HORIZONS)
def test_h_minute_gap_separates_training_from_every_scored_origin(origins, horizon):
    for fold in all_folds(origins, horizon):
        last_train, first_scored = origins[fold.train].max(), origins[fold.score].min()
        assert first_scored == fold.start
        # On a continuous grid the rule `t + H < start` leaves exactly H + 1 minutes between the
        # last training origin and the first scored origin, so the gap is at least H.
        assert first_scored - last_train == (horizon + 1) * MINUTE
        # The purged origins are exactly the `horizon` minutes before the period starts.
        purged = (origins >= fold.start - horizon * MINUTE) & (origins < fold.start)
        assert purged.sum() == horizon
        assert not (fold.train[purged.to_numpy()]).any()
        assert not (fold.score[purged.to_numpy()]).any()


@pytest.mark.parametrize("horizon", HORIZONS)
def test_gap_also_holds_on_a_session_shaped_grid(origins, horizon):
    # Real origins exist only in the regular session (09:30 to 15:59, weekdays), so month
    # boundaries fall between sessions and nothing near them is purged; the gap is then longer.
    minute_of_day = origins.dt.hour * 60 + origins.dt.minute
    sessions = origins[minute_of_day.between(570, 959) & (origins.dt.day_of_week < 5)]
    sessions = sessions.reset_index(drop=True)
    for fold in all_folds(sessions, horizon):
        assert sessions[fold.score].min() - sessions[fold.train].max() >= horizon * MINUTE
        assert sessions[fold.train].max() + horizon * MINUTE < fold.start


@pytest.mark.parametrize("horizon", HORIZONS)
def test_no_target_window_reaches_into_or_past_its_period(origins, horizon):
    finish = origins + horizon * MINUTE
    for fold in all_folds(origins, horizon):
        assert (finish[fold.train] < fold.start).all()
        assert (origins[fold.score] >= fold.start).all()
        assert (finish[fold.score] < fold.end).all()


@pytest.mark.parametrize("horizon", HORIZONS)
def test_boundary_origins_are_excluded_exactly(origins, horizon):
    fold = all_folds(origins, horizon)[1]  # fold_2, April
    at = {t: i for i, t in enumerate(origins)}
    just_in = at[fold.start - (horizon + 1) * MINUTE]
    just_out = at[fold.start - horizon * MINUTE]
    assert fold.train[just_in] and not fold.train[just_out]
    last_scored = at[fold.end - (horizon + 1) * MINUTE]
    window_ends_at_end = at[fold.end - horizon * MINUTE]
    assert fold.score[last_scored] and not fold.score[window_ends_at_end]


@pytest.mark.parametrize("horizon", HORIZONS)
def test_training_windows_expand_and_scored_periods_never_overlap(origins, horizon):
    folds = all_folds(origins, horizon)
    for earlier, later in zip(folds, folds[1:], strict=False):
        assert (earlier.train <= later.train).all() and later.train.sum() > earlier.train.sum()
        assert not (earlier.score & later.score).any()
        assert earlier.end == later.start
    for fold in folds:
        assert not (fold.train & fold.score).any()
        assert origins[fold.train].max() < origins[fold.score].min()


@pytest.mark.parametrize("horizon", HORIZONS)
def test_development_folds_never_touch_july(origins, horizon):
    finish = origins + horizon * MINUTE
    # Called without `include_test`, as the notebook experiments do.
    for fold in expanding_window_folds(origins, horizon, CFG):
        used = fold.train | fold.score
        assert (origins[used] < JULY).all() and (finish[used] < JULY).all()
    july = all_folds(origins, horizon)[-1]
    assert (finish[july.train] < JULY).all()
    assert (origins[july.score] >= JULY).all() and (finish[july.score] < AUGUST).all()


def test_naive_timestamps_are_rejected_rather_than_compared_in_the_wrong_zone():
    naive = pd.Series(pd.date_range("2021-03-01", periods=3, freq="min"))
    with pytest.raises(TypeError):
        expanding_window_folds(naive, 5, CFG)


def synthetic_build(tmp_path, stamps):
    """A one-asset build directory in the layout `load_panel` reads."""
    (tmp_path / "bars").mkdir()
    (tmp_path / "features").mkdir()
    keys = pd.DataFrame({"asset": "A", "timestamp": stamps})
    bars = keys.assign(
        trade_close=100.0 + np.arange(len(stamps)) * 0.01, has_trade=True, excluded_interval=False
    )
    bars.to_parquet(tmp_path / "bars/A.parquet", index=False)
    keys.assign(rv_fwd_5=0.01).to_parquet(tmp_path / "features/targets.parquet", index=False)
    return keys.assign(f=1.0)


def test_development_panel_drops_windows_that_reach_july_and_final_test_keeps_them(tmp_path):
    stamps = pd.date_range("2021-06-30 23:50", "2021-07-01 00:09", freq="min", tz=ZONE)
    table = synthetic_build(tmp_path, stamps)
    cfg = {"data": {"assets": ["A"], "timezone": ZONE}, "validation": CFG["validation"]}
    dev = load_panel(cfg, 5, 1e-8, table, tmp_path, include_test=False)
    assert dev.timestamp.max() == pd.Timestamp("2021-06-30 23:54", tz=ZONE)
    assert (dev.timestamp + 5 * MINUTE < JULY).all()
    final = load_panel(cfg, 5, 1e-8, table, tmp_path, include_test=True)
    assert len(final) == len(stamps) and final.timestamp.max() >= JULY


def test_final_test_run_refuses_development_options_before_reading_any_data():
    options = dict(pilot=False, folds=None, epsilon=None, n_jobs=None, device=None)
    with pytest.raises(ValueError, match="separate explicit run"):
        run(Namespace(final_test=True, **{**options, "folds": ["fold_1"]}))
    with pytest.raises(ValueError, match="separate explicit run"):
        run(Namespace(final_test=True, **{**options, "pilot": True}))
