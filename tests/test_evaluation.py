"""Evaluation part: the measures give known answers on constructed cases, and nothing that
describes a scored row (regime, probability map, thresholds) uses what comes after it."""

import numpy as np
import pandas as pd
import pytest

from intraday_vol.evaluation import data as ed
from intraday_vol.evaluation import evaluate as ev
from intraday_vol.evaluation import measures as em
from intraday_vol.evaluation import regime as rg

TZ = "America/New_York"
EPS = 1e-6


# ----- regression measures -------------------------------------------------------------------


def test_qlike_excess_is_zero_for_a_perfect_forecast_and_positive_otherwise():
    rv = np.array([1e-3, 2e-3, 5e-4])
    assert em.qlike_excess(rv, rv**2, 1e-12) == pytest.approx(0.0, abs=1e-12)
    assert em.qlike_excess(rv, 2 * rv**2, 1e-12) > 0
    assert em.qlike_excess(rv, 0.5 * rv**2, 1e-12) > 0


def test_qlike_excess_equals_the_normalised_form_and_punishes_low_forecasts_more():
    rv = np.array([1e-3, 2e-3, 5e-4])
    for factor in (0.5, 2.0):
        ratio = 1 / factor  # RV^2 / h
        assert em.qlike_excess(rv, factor * rv**2, 1e-12) == pytest.approx(
            ratio - np.log(ratio) - 1
        )
    assert em.qlike_excess(rv, 0.5 * rv**2, 1e-12) > em.qlike_excess(rv, 2 * rv**2, 1e-12)


def test_qlike_is_finite_when_realized_volatility_is_zero():
    rv = np.array([0.0, 1e-3])
    assert np.isfinite(em.qlike(rv, np.array([0.0, 1e-6]), 1e-10))
    assert em.qlike_excess(rv, np.array([1e-10, 1e-6]), 1e-10) == pytest.approx(0.0, abs=1e-12)


def scores(y, pred, base, observed=None, asset=None):
    rv = np.exp(y) - EPS
    observed = np.ones(len(y), bool) if observed is None else observed
    asset = np.repeat("A", len(y)) if asset is None else asset
    return em.regression_scores(rv, y, pred, base, observed, asset, EPS, 1e-14)


def test_r2_against_the_baseline_has_the_known_value():
    y = np.log(np.linspace(1e-3, 3e-3, 60))
    out = scores(y, y + 0.1, y + 0.2)
    assert out["rmse_log"] == pytest.approx(0.1)
    assert out["mae_log"] == pytest.approx(0.1)
    assert out["base_rmse_log"] == pytest.approx(0.2)
    assert out["r2_vs_base"] == pytest.approx(1 - 0.01 / 0.04)
    assert out["bias_log"] == pytest.approx(0.1)


def test_r2_on_observed_baseline_rows_ignores_the_fall_back_rows():
    y = np.log(np.linspace(1e-3, 3e-3, 60))
    observed = np.arange(60) < 40
    base = np.where(observed, y + 0.2, y + 2.0)  # the fall-back rows are an easy reference
    out = scores(y, y + 0.1, base, observed)
    assert out["r2_vs_base_observed"] == pytest.approx(0.75)
    assert out["r2_vs_base"] > 0.95
    assert out["base_observed_share"] == pytest.approx(40 / 60)


def test_rank_correlation_inside_assets_removes_the_level_difference():
    rng = np.random.default_rng(0)
    asset = np.repeat(["calm", "wild"], 200)
    level = np.repeat([1e-3, 1e-2], 200)
    rv = level * np.exp(rng.normal(0, 0.3, 400))
    forecast = level * np.exp(rng.normal(0, 0.3, 400))  # knows the asset, not the timing
    assert em.spearman(rv, forecast) > 0.7
    assert abs(em.spearman_within(asset, rv, forecast)) < 0.15


def test_scoring_refuses_missing_values():
    y = np.log(np.linspace(1e-3, 3e-3, 40))
    pred = y.copy()
    pred[3] = np.nan
    with pytest.raises(ValueError):
        scores(y, pred, y)


# ----- classification measures ---------------------------------------------------------------


def test_alerts_flag_exactly_the_alert_rate():
    score = np.arange(100.0)
    flagged = em.alerts(score, 0.10)
    assert flagged.sum() == 10 and flagged[90:].all()
    assert em.alerts(np.zeros(100), 0.10).sum() == 10  # ties do not inflate the budget


def test_recall_at_alert_rate_known_answer():
    score = np.arange(100.0)
    label = np.zeros(100, int)
    label[[99, 98, 97, 96, 95, 50, 40, 30, 20, 10]] = 1  # 5 of 10 positives in the top 10
    out = em.recall_at_alert_rate(label, score, 0.10)
    assert out == {"recall": 0.5, "precision": 0.5}


def test_pr_auc_of_an_uninformative_score_is_the_prevalence():
    rng = np.random.default_rng(1)
    label = (rng.random(20_000) < 0.1).astype(int)
    assert em.pr_auc(label, rng.random(20_000)) == pytest.approx(label.mean(), abs=0.02)
    assert em.pr_auc(label, label + rng.random(20_000) * 0.1) == pytest.approx(1.0)


def test_calibration_measures_on_a_calibrated_and_on_an_overconfident_forecast():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.02, 0.6, 40_000)
    label = (rng.random(40_000) < p).astype(int)
    line = em.calibration_line(label, p)
    assert line["slope"] == pytest.approx(1.0, abs=0.05)
    assert line["intercept"] == pytest.approx(0.0, abs=0.07)
    assert em.expected_calibration_error(label, p) < 0.01
    logit = np.log(p / (1 - p))
    extreme = 1 / (1 + np.exp(-2 * logit))  # twice the log-odds
    assert em.calibration_line(label, extreme)["slope"] == pytest.approx(0.5, abs=0.05)
    assert em.expected_calibration_error(label, extreme) > 0.03
    assert em.brier_skill(label, p, label.mean()) > em.brier_skill(label, extreme, label.mean())


def test_reliability_table_has_equal_counts_and_all_rows():
    rng = np.random.default_rng(3)
    p = rng.random(1000)
    table = em.reliability_table((rng.random(1000) < p).astype(int), p)
    assert table.n.tolist() == [100] * 10
    assert table.mean_forecast.is_monotonic_increasing


# ----- the regime uses only the past ---------------------------------------------------------


def bars(asset, seed, days=12, scale=3e-4):
    rng = np.random.default_rng(seed)
    frames = []
    for day in pd.bdate_range("2021-03-01", periods=days):
        stamps = pd.date_range(f"{day.date()} 09:30", periods=390, freq="min", tz=TZ)
        price = 100 * np.exp(np.cumsum(rng.normal(0, scale, 390)))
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


def market(n=6):
    return {f"A{i}": bars(f"A{i}", i) for i in range(n)}


def test_trailing_volatility_ignores_the_future_and_the_previous_session():
    b = bars("AAA", 0)
    origin = b.timestamp.iloc[5 * 390 + 200]
    changed = b.copy()
    later = changed.timestamp > origin
    changed.loc[later, "trade_close"] *= np.exp(
        np.random.default_rng(9).normal(0, 0.01, later.sum())
    )
    a, c = rg.trailing_log_vol(b), rg.trailing_log_vol(changed)
    upto = (b.timestamp <= origin).to_numpy()
    pd.testing.assert_frame_equal(a[upto], c[upto])
    assert not np.allclose(a.log_vol[~upto], c.log_vol[~upto], equal_nan=True)
    first_minutes = a.groupby(a.timestamp.dt.normalize()).head(rg.MIN_RETURNS)
    assert first_minutes.log_vol.isna().all()  # nothing carried over from the day before


def test_regime_fit_uses_only_minutes_before_the_period():
    assets = market()
    table = rg.vol_table(assets)
    start = pd.Timestamp("2021-03-10", tz=TZ)
    fitted = rg.fit_regime(table, start)
    changed = table.copy()
    after = changed.timestamp >= start
    changed.loc[after, "log_vol"] += 3.0
    again = rg.fit_regime(changed, start)
    pd.testing.assert_frame_equal(fitted["stats"], again["stats"])
    assert fitted["cuts"] == again["cuts"]
    label, index = rg.regime_of(changed[after], again)
    classified = index.notna()
    assert (label[classified] == "high").all()  # a much more volatile period
    assert (label[~classified] == "unclassified").all()
    assert (~classified).sum() == rg.MIN_RETURNS * 5  # the first minutes of 5 sessions


def test_regime_needs_enough_assets_and_marks_the_rest_unclassified():
    table = rg.vol_table(market(3))  # fewer than MIN_ASSETS
    with pytest.raises(ValueError):
        rg.fit_regime(table, pd.Timestamp("2021-03-10", tz=TZ))
    labels = rg.label_by_cuts(np.array([np.nan, -1.0, 0.0, 1.0]), (-0.5, 0.5))
    assert labels.tolist() == ["unclassified", "low", "mid", "high"]


def test_period_cuts_give_equal_groups():
    index = np.random.default_rng(4).normal(size=3000)
    labels = rg.label_by_cuts(index, rg.period_cuts(index))
    counts = pd.Series(labels).value_counts()
    assert counts.max() - counts.min() <= 2


# ----- the probability of a fold never sees that fold or a later one ------------------------


def scored(seed=0, folds=("fold_1", "fold_2", "fold_3")):
    rng = np.random.default_rng(seed)
    parts = []
    for k, fold in enumerate(folds):
        n = 400
        stamps = pd.date_range(f"2021-0{3 + k}-01 09:30", periods=n, freq="min", tz=TZ)
        y = rng.normal(-7, 0.5, n)
        parts.append(
            pd.DataFrame(
                {
                    "asset": "AAA",
                    "timestamp": stamps,
                    "y": y,
                    "rv": np.exp(y),
                    "base": y + rng.normal(0, 0.4, n),
                    "model": y + rng.normal(0, 0.2, n),
                    "log_threshold": -6.4,
                    "fold": fold,
                }
            )
        )
    frame = pd.concat(parts, ignore_index=True)
    frame["time_block"] = rg.time_block(frame.timestamp)
    frame["regime"] = frame["regime_fixed"] = np.where(frame.index % 2, "low", "high")
    frame["label_high"] = (frame.y > frame.log_threshold).astype(int)
    frame["label_extreme"] = (frame.y > -5.9).astype(int)
    return frame


def training_rows(frame):
    out = {}
    for fold in frame.fold.unique():
        rng = np.random.default_rng(len(fold))
        y = rng.normal(-7, 0.5, 600)
        out[(15, fold)] = pd.DataFrame(
            {
                "base": y + rng.normal(0, 0.4, 600),
                "log_threshold": -6.4,
                "label_high": (y > -6.4).astype(int),
            }
        )
    return out


def test_model_probability_uses_earlier_folds_only():
    frame = scored()
    train = training_rows(frame)
    first = ev.add_classification({15: frame}, {15: ["model"]}, train)[15]
    assert first.loc[first.fold == "fold_1", "prob_model"].isna().all()
    assert first.loc[first.fold != "fold_1", "prob_model"].notna().all()
    assert first.prob_baseline.notna().all()  # the baseline map is fitted on train
    changed = frame.copy()
    late = changed.fold == "fold_3"
    changed.loc[late, "label_high"] = 1 - changed.loc[late, "label_high"]
    second = ev.add_classification({15: changed}, {15: ["model"]}, train)[15]
    np.testing.assert_array_equal(first.prob_model.to_numpy(), second.prob_model.to_numpy())
    np.testing.assert_array_equal(first.prob_baseline.to_numpy(), second.prob_baseline.to_numpy())


def test_alerts_are_ten_percent_of_each_fold():
    frame = scored()
    out = ev.add_classification({15: frame}, {15: ["model"]}, training_rows(frame))[15]
    assert out.groupby("fold").alert_model.mean().tolist() == [0.1, 0.1, 0.1]


def test_a_better_forecast_scores_better_on_every_classification_measure():
    frame = scored()
    out = ev.add_classification({15: frame}, {15: ["model"]}, training_rows(frame))
    by_fold, summary, _groups, reliability = ev.classification_tables(out, {15: ["model"]})
    s = summary.set_index("model")
    assert s.loc["model", "pr_auc"] > s.loc["baseline", "pr_auc"] > s.loc["model", "prevalence"]
    assert s.loc["model", "recall_at_alert_rate"] > s.loc["baseline", "recall_at_alert_rate"]
    assert s.loc["model", "folds_with_probability"] == 2
    assert set(reliability.model) == {"baseline", "model"}


# ----- sources -------------------------------------------------------------------------------


def test_a_forecast_file_on_another_support_is_refused():
    frame = scored(folds=("fold_1",))
    frames = ed.FoldFrames(15, "fold_1", frame.timestamp.min(), frame, frame, 1e-12, None)
    good = ed.attach(frames, frame[ed.KEYS + ["y", "model"]].rename(columns={"model": "m"}), ["m"])
    assert len(good) == len(frame)
    with pytest.raises(ValueError, match="scored rows"):
        ed.attach(frames, frame.iloc[5:][ed.KEYS + ["y", "model"]], ["model"])
    other = frame[ed.KEYS + ["y", "model"]].assign(y=frame.y + 0.5)
    with pytest.raises(ValueError, match="another target"):
        ed.attach(frames, other, ["model"])


def test_the_final_period_is_not_read_before_the_final_run(tmp_path, monkeypatch):
    monkeypatch.setattr(ed, "FINAL", tmp_path)
    with pytest.raises(RuntimeError, match="final run has not happened"):
        ed.final_frames(15)


# ----- dedicated classifiers -----------------------------------------------------------------


def feature_frame(n, seed, start):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    rv = np.exp(-7 + 0.8 * signal + rng.normal(0, 0.3, n))
    stamps = pd.date_range(start, periods=n, freq="min", tz=TZ)
    return pd.DataFrame(
        {
            "asset": np.where(np.arange(n) % 2, "AAA", "BBB"),
            "timestamp": stamps,
            "rv": rv,
            "f_signal": signal,
            "f_noise": rng.normal(size=n),
        }
    )


def test_dedicated_classifiers_learn_a_planted_signal_and_take_thresholds_from_training():
    from intraday_vol.evaluation import run_classifiers as rc

    settings = {
        "xgb_candidates": [{}, {"max_depth": 3, "learning_rate": 0.1}],
        "device": "cpu",
        "n_jobs": 1,
        "seed": 0,
        "max_rounds": 60,
        "early_stopping_rounds": 10,
    }
    train = feature_frame(1500, 0, "2021-03-01 09:30")
    score = feature_frame(600, 1, "2021-04-01 09:30")
    inner_train, inner_valid = train.iloc[:1100], train.iloc[1200:]
    out, chosen = rc.fit_classifiers(
        train, inner_train, inner_valid, score, ["f_signal", "f_noise"], settings
    )
    label = rc.labels(score, ed.thresholds_of(train))
    for name in rc.NAMES:
        assert out[name].between(0, 1).all()
        assert em.pr_auc(label, out[name]) > 3 * label.mean()
    assert chosen["logistic_C"] in rc.LOGISTIC_C and 1 <= chosen["xgboost_rounds"] <= 60
    louder = score.assign(rv=score.rv * 100)  # scored outcomes change nothing
    again, _ = rc.fit_classifiers(
        train, inner_train, inner_valid, louder, ["f_signal", "f_noise"], settings
    )
    pd.testing.assert_frame_equal(out, again)


def test_classifier_probabilities_are_used_as_they_are():
    frame = scored()
    probs = frame[ed.KEYS + ["fold"]].assign(
        clf=np.clip(1 / (1 + np.exp(-(frame.model + 6.4) * 4)), 0.001, 0.999)
    )

    def loader(h, fold):
        return probs[probs.fold == fold]

    frames, models = ev.add_classifier_probabilities({15: frame}, {15: ["model"]}, loader, ["clf"])
    assert models[15] == ["model", "clf"]
    out = ev.add_classification(frames, models, training_rows(frame))[15]
    np.testing.assert_allclose(out.prob_clf, probs.clf)
    assert out.groupby("fold").alert_clf.mean().tolist() == [0.1, 0.1, 0.1]
    frames, models = ev.add_classifier_probabilities(
        {15: frame}, {15: ["model"]}, lambda h, f: None, ["clf"]
    )
    assert models[15] == ["model"]  # not run: nothing is added
