"""Tests of src/intraday_vol/validation/protocol.py: the single implementation of PDF section 6.

They need no data. The panel is synthetic but shaped like the real one: regular sessions only
(09:30 to 15:59, weekdays), four assets with uneven coverage (one complete; one that starts on
2021-02-01; one that starts on 2021-04-14; one nearly empty), and July present so that the final
fold exists. `tests/test_validation_protocol.py` checks the underlying folds on a continuous grid.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from intraday_vol.data.target import make_targets
from intraday_vol.models.fit import temporal_inner
from intraday_vol.validation.folds import calendar_month_split
from intraday_vol.validation.protocol import (
    THIN_SCORE_DAYS,
    audit,
    common_scoring,
    development_guard,
    fold_fingerprint,
    protocol_folds,
    support_table,
    window_violations,
)

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
SETTINGS = yaml.safe_load((ROOT / "configs/modeling.yaml").read_text())
ZONE = CFG["data"]["timezone"]
HORIZONS = CFG["target"]["horizons"]
JULY = pd.Timestamp("2021-07-01", tz=ZONE)
MINUTE = pd.Timedelta(minutes=1)
ASSETS = ["FULL", "FEB", "APR", "THIN"]


def sessions(first, last, only=None):
    days = pd.bdate_range(first, last)
    if only is not None:
        days = days[days.isin(pd.to_datetime(only))]
    minutes = pd.to_timedelta(np.arange(570, 960), unit="min")  # 09:30 to 15:59
    naive = (days.values[:, None] + minutes.values[None, :]).ravel()
    return pd.DatetimeIndex(naive).tz_localize(ZONE)


@pytest.fixture(scope="module")
def full_panel():
    starts = {"FULL": "2021-01-04", "FEB": "2021-02-01", "APR": "2021-04-14"}
    parts = [
        pd.DataFrame({"asset": a, "timestamp": sessions(s, "2021-07-30")})
        for a, s in starts.items()
    ]
    thin_days = ["2021-06-08", "2021-06-09", "2021-07-08"]
    parts.append(
        pd.DataFrame(
            {"asset": "THIN", "timestamp": sessions("2021-06-08", "2021-07-08", only=thin_days)}
        )
    )
    return pd.concat(parts, ignore_index=True)


def dev_panel(full_panel, horizon):
    """The development panel: windows that reach July are dropped, as load_panel does."""
    keep = full_panel.timestamp + horizon * MINUTE < JULY
    return full_panel.loc[keep].reset_index(drop=True)


@pytest.fixture(scope="module")
def dev(full_panel):
    return {h: dev_panel(full_panel, h) for h in HORIZONS}


@pytest.fixture(scope="module")
def dev_folds(dev):
    return {h: protocol_folds(dev[h], h, CFG, SETTINGS) for h in HORIZONS}


def keys(data, mask):
    return set(zip(data.asset[mask], data.timestamp[mask], strict=False))


# --- R1: the folds of Table 1 and the final split --------------------------------------------


def test_four_folds_and_the_final_split_follow_the_pdf_table(full_panel):
    folds = protocol_folds(full_panel, 15, CFG, SETTINGS, include_test=True)
    assert [f.name for f in folds] == ["fold_1", "fold_2", "fold_3", "fold_4", "july_test"]
    starts = [f.start.strftime("%Y-%m-%d") for f in folds]
    ends = [f.end.strftime("%Y-%m-%d") for f in folds]
    assert starts == ["2021-03-01", "2021-04-01", "2021-05-01", "2021-06-01", "2021-07-01"]
    assert ends == ["2021-04-01", "2021-05-01", "2021-06-01", "2021-07-01", "2021-08-01"]
    final = folds[-1]
    t = full_panel.timestamp
    assert (t[final.train] + 15 * MINUTE < JULY).all() and final.train.sum() > folds[3].train.sum()
    assert (t[final.score] >= JULY).all()


def test_development_folds_have_no_final_split(dev_folds):
    for folds in dev_folds.values():
        assert [f.name for f in folds] == ["fold_1", "fold_2", "fold_3", "fold_4"]


# --- R2, R3, R5, R6: every rule, on the synthetic panel, for each horizon ---------------------


@pytest.mark.parametrize("horizon", HORIZONS)
def test_audit_finds_nothing_for_each_horizon(dev, dev_folds, horizon):
    assert audit(dev[horizon], dev_folds[horizon], horizon, CFG) == []


@pytest.mark.parametrize("horizon", HORIZONS)
def test_audit_finds_nothing_in_the_final_run(full_panel, horizon):
    folds = protocol_folds(full_panel, horizon, CFG, SETTINGS, include_test=True)
    assert audit(full_panel, folds, horizon, CFG, include_test=True) == []


@pytest.mark.parametrize("horizon", HORIZONS)
def test_gap_between_training_and_validation_is_at_least_h_minutes(dev, dev_folds, horizon):
    data = dev[horizon]
    for f in dev_folds[horizon]:
        assert data.timestamp[f.score].min() - data.timestamp[f.train].max() >= horizon * MINUTE
        assert not (f.train & f.score).any()
        # also inside the inner split
        assert (
            data.timestamp[f.inner_valid].min() - data.timestamp[f.inner_train].max()
            >= horizon * MINUTE
        )


LEAKS = [
    (
        "a training window reaches the period start",
        lambda f, t, folds: setattr(
            f, "train", f.train | ((t >= f.start) & (t < f.start + pd.Timedelta(days=3))).to_numpy()
        ),
    ),
    (
        "training and scored rows overlap",
        lambda f, t, folds: setattr(f, "train", f.train | f.score),
    ),
    (
        "the inner split touches the outer validation rows",
        lambda f, t, folds: setattr(f, "inner_valid", f.inner_valid | f.score),
    ),
    (
        "inner training and validation overlap",
        lambda f, t, folds: setattr(f, "inner_train", f.inner_train | f.inner_valid),
    ),
    (
        "an inner row lies outside the training rows",
        lambda f, t, folds: setattr(f, "inner_valid", f.inner_valid | folds[2].score),
    ),
    (
        "a scored window leaves its period",
        lambda f, t, folds: setattr(f, "score", f.score | folds[2].score),
    ),
    (
        "an inner validation row precedes the cut",
        lambda f, t, folds: setattr(
            f, "inner_valid", f.inner_valid | (f.train & (t < f.inner_cut).to_numpy())
        ),
    ),
]


@pytest.mark.parametrize("message,corrupt", LEAKS, ids=[m[:30] for m, _ in LEAKS])
def test_audit_names_each_kind_of_leak(dev, message, corrupt):
    data, h = dev[15], 15
    folds = protocol_folds(data, h, CFG, SETTINGS)
    corrupt(folds[1], data.timestamp, folds)
    assert any(message in problem for problem in audit(data, folds, h, CFG)), message


def test_audit_names_a_gap_below_h_minutes_and_an_inner_block_that_reaches_its_cut():
    stamps = pd.date_range("2021-02-20", "2021-04-05", freq="min", tz=ZONE)
    data = pd.DataFrame({"asset": "X", "timestamp": stamps})
    folds = protocol_folds(data, 15, CFG, SETTINGS)
    assert audit(data, folds, 15, CFG) == []
    f = folds[0]
    f.train = (
        f.train | ((data.timestamp >= f.start - 5 * MINUTE) & (data.timestamp < f.start)).to_numpy()
    )
    found = audit(data, folds, 15, CFG)
    assert any("gap between training and scoring is below H" in p for p in found)
    assert any("a per-asset gap is below H" in p for p in found)
    folds = protocol_folds(data, 15, CFG, SETTINGS)
    g = folds[0]
    g.inner_train = (
        g.inner_train
        | ((data.timestamp >= g.inner_cut - 5 * MINUTE) & (data.timestamp < g.inner_cut)).to_numpy()
        & g.train
    )
    assert any("reaches the inner validation block" in p for p in audit(data, folds, 15, CFG))


def test_a_gap_of_exactly_h_minutes_is_not_a_gap_violation():
    stamps = pd.date_range("2021-02-20", "2021-04-05", freq="min", tz=ZONE)
    data = pd.DataFrame({"asset": "X", "timestamp": stamps})
    folds = protocol_folds(data, 15, CFG, SETTINGS)
    f = folds[0]
    # one origin exactly H minutes before the period: its window ends on the period start
    f.train = f.train | (data.timestamp == f.start - 15 * MINUTE).to_numpy()
    found = audit(data, folds, 15, CFG)
    assert any("a training window reaches the period start" in p for p in found)
    assert not any("gap" in p for p in found)


def test_audit_flags_windows_that_reach_july_unless_the_final_run_is_declared(full_panel):
    folds = protocol_folds(full_panel, 15, CFG, SETTINGS, include_test=True)
    assert any("reaches July in development" in p for p in audit(full_panel, folds, 15, CFG))
    assert audit(full_panel, folds, 15, CFG, include_test=True) == []


def test_audit_uses_new_york_time_for_the_start_of_the_final_split():
    # 21:15 in New York on the last day of June is already July in UTC, but not in New York.
    stamps = pd.date_range("2021-06-30 20:00", "2021-06-30 21:00", freq="min", tz=ZONE)
    data = pd.DataFrame({"asset": "X", "timestamp": stamps})
    assert audit(data, protocol_folds(data, 15, CFG, SETTINGS), 15, CFG) == []


def small_panel(train_rows, score_days):
    """One asset: `train_rows` origins on 2021-02-22, then `score_days` sessions from 2021-03-01."""
    train = sessions("2021-02-22", "2021-02-22")[:train_rows]
    score = sessions("2021-03-01", "2021-03-31")[: score_days * 390]
    return pd.DataFrame({"asset": "X", "timestamp": train.append(score)})


@pytest.mark.parametrize(
    "train_rows,score_days,status",
    [
        (30, 5, "evaluable"),  # exactly the minimum of training rows and of scored days
        (29, 5, "unevaluable_train"),  # one training row short
        (30, 4, "thin"),  # one scored day short
    ],
)
def test_support_thresholds_are_pinned_at_their_edges(train_rows, score_days, status):
    data = small_panel(train_rows, score_days)
    folds = protocol_folds(data, 15, CFG, SETTINGS)
    cell = support_table(data, folds, 15, ["X"], SETTINGS["min_train_rows"]).iloc[0]
    assert cell.fold == "fold_1" and cell.train_rows == train_rows
    assert cell.score_days == score_days and cell.status == status
    scored = common_scoring(data, folds[0], SETTINGS["min_train_rows"])
    assert scored.sum() == (folds[0].score.sum() if train_rows >= 30 else 0)


def test_common_scoring_equals_the_inline_rule_of_the_regression_runner(dev, dev_folds):
    """models/run_regression.py keeps scored rows of assets with enough training rows."""
    data = dev[15]
    for f in dev_folds[15]:
        train, eligible = data.loc[f.train], data.loc[f.score]
        counts = train.groupby("asset").size()
        enough = eligible.asset.map(counts).fillna(0) >= SETTINGS["min_train_rows"]
        script_rule = eligible.loc[enough]
        mine = common_scoring(data, f, SETTINGS["min_train_rows"])
        assert set(script_rule.index) == set(np.flatnonzero(mine))


@pytest.mark.parametrize("horizon", HORIZONS)
def test_no_july_row_anywhere_in_development(dev, dev_folds, horizon):
    data = dev[horizon]
    finish = data.timestamp + horizon * MINUTE
    for f in dev_folds[horizon]:
        used = f.train | f.score | f.inner_train | f.inner_valid
        assert (data.timestamp[used] < JULY).all() and (finish[used] < JULY).all()


def test_guard_refuses_a_development_panel_that_reaches_july(full_panel):
    with pytest.raises(ValueError, match="reaching July"):
        protocol_folds(full_panel, 15, CFG, SETTINGS)
    with pytest.raises(ValueError, match="reaching July"):
        development_guard(full_panel, 5, CFG)
    # exactly at the edge: a window that ends the minute before July is allowed
    edge = pd.DataFrame({"asset": "X", "timestamp": [JULY - 6 * MINUTE]})
    development_guard(edge, 5, CFG)
    with pytest.raises(ValueError):
        development_guard(pd.DataFrame({"asset": "X", "timestamp": [JULY - 5 * MINUTE]}), 5, CFG)


def test_naive_timestamps_and_duplicate_rows_are_refused(dev):
    naive = dev[5].assign(timestamp=dev[5].timestamp.dt.tz_localize(None))
    with pytest.raises(TypeError):
        protocol_folds(naive, 5, CFG, SETTINGS)
    with pytest.raises(ValueError, match="duplicate"):
        protocol_folds(pd.concat([dev[5], dev[5].iloc[:3]]), 5, CFG, SETTINGS)


# --- R5: one inner split, argued from the existing code ---------------------------------------


@pytest.mark.parametrize("horizon", HORIZONS)
def test_inner_split_is_temporal_inner_on_the_pooled_training_rows(dev, dev_folds, horizon):
    data = dev[horizon]
    for f in dev_folds[horizon]:
        tr, va = temporal_inner(data.loc[f.train], horizon, SETTINGS["inner_fraction"])
        assert set(tr.index) == set(np.flatnonzero(f.inner_train))
        assert set(va.index) == set(np.flatnonzero(f.inner_valid))


@pytest.mark.parametrize("horizon", HORIZONS)
def test_inner_holdout_is_the_last_fifth_of_the_training_days(dev, dev_folds, horizon):
    data = dev[horizon]
    day = data.timestamp.dt.normalize()
    for f in dev_folds[horizon]:
        days = day[f.train].nunique()
        held = day[f.inner_valid].nunique()
        assert held == int(np.ceil(days * SETTINGS["inner_fraction"]))
        assert day[f.inner_valid].min() == f.inner_cut
        assert day[f.train & (day < f.inner_cut).to_numpy()].nunique() == days - held


@pytest.mark.parametrize("horizon", HORIZONS)
def test_the_inner_cut_is_shared_by_every_asset(dev, dev_folds, horizon):
    data = dev[horizon]
    for f in dev_folds[horizon]:
        for rows in data.groupby("asset").groups.values():
            mine = np.zeros(len(data), dtype=bool)
            mine[np.asarray(rows)] = True
            if (f.inner_train & mine).any():
                assert (data.timestamp[f.inner_train & mine] + horizon * MINUTE < f.inner_cut).all()
            if (f.inner_valid & mine).any():
                assert (data.timestamp[f.inner_valid & mine] >= f.inner_cut).all()


@pytest.mark.parametrize("horizon", HORIZONS)
def test_inner_split_never_sees_the_outer_validation_month(dev, dev_folds, horizon):
    data = dev[horizon]
    for f in dev_folds[horizon]:
        assert (data.timestamp[f.inner_train | f.inner_valid] + horizon * MINUTE < f.start).all()
        assert not ((f.inner_train | f.inner_valid) & f.score).any()
        # Remove every row from the start of the validation month on: nothing may change.
        before = (data.timestamp < f.start).to_numpy()
        again = protocol_folds(data.loc[before], horizon, CFG, SETTINGS)
        same = next(g for g in again if g.name == f.name)
        small = data.loc[before].reset_index(drop=True)
        assert keys(small, same.train) == keys(data, f.train)
        assert keys(small, same.inner_train) == keys(data, f.inner_train)
        assert keys(small, same.inner_valid) == keys(data, f.inner_valid)
        assert same.inner_cut == f.inner_cut


def test_calendar_month_inner_split_leaves_late_assets_without_inner_training(dev, dev_folds):
    """The measurement behind decision D-011: why the last calendar month is not the protocol."""
    data, h = dev[15], 15
    fold_1 = dev_folds[h][0]
    month_train, month_valid = calendar_month_split(data.timestamp, fold_1.train, h)
    feb = (data.asset == "FEB").to_numpy()
    assert (fold_1.train & feb).sum() > 0  # FEB has February training rows
    assert (month_train & feb).sum() == 0  # but no inner training row (all held out)
    assert (fold_1.inner_train & feb).sum() > 0  # the protocol keeps some
    assert (fold_1.inner_valid & feb).sum() > 0


# --- B6: identical folds across runs, row orders and models -----------------------------------


@pytest.mark.parametrize("horizon", HORIZONS)
def test_folds_are_identical_across_runs_row_orders_and_models(dev, dev_folds, horizon):
    data = dev[horizon]
    reference = fold_fingerprint(data, dev_folds[horizon])
    np.random.seed(1)
    again = fold_fingerprint(data, protocol_folds(data, horizon, CFG, SETTINGS))
    assert again == reference
    shuffled = data.sample(frac=1.0, random_state=7).reset_index(drop=True)
    shuffled_folds = protocol_folds(shuffled, horizon, CFG, SETTINGS)
    assert fold_fingerprint(shuffled, shuffled_folds) == reference
    # A frame carrying features, targets and a model's predictions folds the same way.
    rich = data.assign(y=np.random.default_rng(3).normal(size=len(data)), f1=1.0, pred=np.nan)
    assert fold_fingerprint(rich, protocol_folds(rich, horizon, CFG, SETTINGS)) == reference


def test_fingerprint_changes_when_the_protocol_changes(dev, dev_folds):
    data = dev[15]
    reference = fold_fingerprint(data, dev_folds[15])
    moved = {
        **CFG,
        "validation": {
            **CFG["validation"],
            "fold_boundaries": [
                ["2021-03-02", "2021-04-01"],
                *CFG["validation"]["fold_boundaries"][1:],
            ],
        },
    }
    assert fold_fingerprint(data, protocol_folds(data, 15, moved, SETTINGS)) != reference
    wider = {**SETTINGS, "inner_fraction": 0.4}
    assert fold_fingerprint(data, protocol_folds(data, 15, CFG, wider)) != reference
    # the same timestamps held by other assets are other rows: the asset is part of the key
    swap = {"FULL": "FEB", "FEB": "FULL"}
    swapped = data.assign(asset=data.asset.map(swap).fillna(data.asset))
    assert fold_fingerprint(swapped, protocol_folds(swapped, 15, CFG, SETTINGS)) != reference


# --- R4: windows never cross a session, a missing minute or an excluded interval -------------


def toy_bars(drop=(), excluded=()):
    stamps = []
    for day in ("2021-03-01", "2021-03-02"):
        stamps += list(pd.date_range(f"{day} 09:30", periods=10, freq="min", tz=ZONE))
    stamps = [s for i, s in enumerate(stamps) if i not in drop]
    bars = pd.DataFrame({"asset": "T", "timestamp": stamps})
    bars["has_trade"] = True
    bars["trade_close"] = 100 + np.sin(np.arange(len(bars))) + np.arange(len(bars)) * 0.01
    bars["price_for_limited_rv"] = bars.trade_close
    bars["excluded_interval"] = [i in excluded for i in range(len(bars))]
    return bars


@pytest.mark.parametrize("horizon", HORIZONS)
def test_real_labels_never_cross_the_close_a_missing_minute_or_an_exclusion(horizon):
    bars = toy_bars(drop=(4, 5), excluded=(13,))
    labels = make_targets(bars, [horizon], 1e-8)
    valid = labels[f"rv_fwd_{horizon}"].notna()
    assert window_violations(bars, valid, horizon).empty
    # and the rule is not vacuous: with labels everywhere the same bars do violate it
    assert not window_violations(bars, np.ones(len(bars), bool), horizon).empty


def test_window_violations_name_the_reason_for_each_origin():
    bars = toy_bars()
    found = window_violations(bars, np.ones(len(bars), bool), 3)
    day_one_tail = found[found.timestamp.dt.day == 1]
    assert len(day_one_tail) == 3 and day_one_tail.crosses_day.all()
    assert found[found.timestamp.dt.day == 2].missing_end.all()
    skipped = window_violations(toy_bars(drop=(4,)), np.ones(19, bool), 3)
    assert skipped.skips_a_minute.any()
    flagged = window_violations(toy_bars(excluded=(2,)), np.ones(20, bool), 3)
    assert flagged.excluded.sum() == 3  # origins 0, 1, 2 have the excluded minute inside [t, t+3]
    # a window that ends exactly at the last minute of the session is allowed
    last_ok = window_violations(bars, pd.Series(np.arange(len(bars)) == 6), 3)
    assert last_ok.empty


def test_unsorted_bars_are_refused():
    bars = toy_bars().iloc[::-1]
    with pytest.raises(ValueError, match="sorted"):
        window_violations(bars, np.ones(len(bars), bool), 3)


# --- R7: assets that start late or are nearly empty -------------------------------------------


@pytest.mark.parametrize("horizon", HORIZONS)
def test_uneven_coverage_gets_a_status_in_every_fold(dev, dev_folds, horizon):
    table = support_table(
        dev[horizon], dev_folds[horizon], horizon, ASSETS, SETTINGS["min_train_rows"]
    )
    status = table.pivot(index="asset", columns="fold", values="status")
    assert status.loc["FULL"].tolist() == ["evaluable"] * 4
    assert status.loc["FEB"].tolist() == ["evaluable"] * 4  # starts 2021-02-01
    # starts 2021-04-14: nothing to train on before March or April, then enough from May
    assert status.loc["APR"].tolist() == [
        "unevaluable_train",
        "unevaluable_train",
        "evaluable",
        "evaluable",
    ]
    # two June days only: it trains on nothing before June and is scored thinly in June
    assert status.loc["THIN"].tolist() == ["unevaluable_train"] * 4
    short = table.pivot(index="asset", columns="fold", values="short_history")
    assert short.loc["FULL"].tolist() == [False] * 4
    assert short.loc["FEB"].tolist() == [False] * 4  # 20 February sessions: not short
    assert bool(short.loc["APR", "fold_3"])  # 13 sessions of history in April


def test_an_asset_with_history_but_few_scored_days_is_thin_not_dropped():
    # Training days all through February, then only two days of March: scored, but flagged thin.
    parts = [sessions("2021-01-04", "2021-02-26"), sessions("2021-03-01", "2021-03-02")]
    data = pd.DataFrame({"asset": "X", "timestamp": parts[0].append(parts[1])})
    folds = protocol_folds(data, 15, CFG, SETTINGS)
    cell = support_table(data, folds, 15, ["X"], SETTINGS["min_train_rows"]).iloc[0]
    assert cell.fold == "fold_1" and cell.train_rows > SETTINGS["min_train_rows"]
    assert cell.score_days == 2 < THIN_SCORE_DAYS and cell.status == "thin"
    # an asset with no scored row at all is unevaluable, whatever its history
    no_score = data[data.timestamp < pd.Timestamp("2021-03-01", tz=ZONE)].reset_index(drop=True)
    cell = support_table(
        no_score, protocol_folds(no_score, 15, CFG, SETTINGS), 15, ["X"], SETTINGS["min_train_rows"]
    ).iloc[0]
    assert cell.status == "unevaluable_score"


def test_common_scoring_removes_assets_without_training_rows(dev, dev_folds):
    data = dev[15].reset_index(drop=True)
    fold_2 = dev_folds[15][1]
    mask = common_scoring(data, fold_2, SETTINGS["min_train_rows"])
    scored = set(data.asset[mask])
    assert "APR" in set(data.asset[fold_2.score])  # APR has April rows to score...
    assert scored == {"FULL", "FEB"}  # ...but no training rows, so it is dropped
    assert not (mask & ~fold_2.score).any()


@pytest.mark.parametrize("horizon", HORIZONS)
def test_on_session_only_origins_the_purge_removes_no_row(full_panel, horizon):
    """Windows never cross the close and period starts are midnights, so the purge is inactive.

    The H-minute gap then holds because of the overnight break, not because rows were removed.
    It still matters for any origin that could reach a boundary (see the continuous-grid tests in
    tests/test_validation_protocol.py), which is why the rule stays in the protocol.
    """
    data = dev_panel(full_panel, horizon)
    folds = protocol_folds(data, horizon, CFG, SETTINGS)
    before = data.timestamp
    for f in folds:
        assert (f.train == (before < f.start).to_numpy()).all()
