"""Stage 02: the rules that would silently corrupt a reported number.

1. The selection rule of D-016 (gate against the baseline, tie goes to the simpler model).
2. Nothing fitted in a fold sees a scored row: selection and tuning do not move when every row from
   the fold's start onward is changed.
3. The zero-RV policy changes training rows only: the scored rows are the same under every policy.
"""

import numpy as np
import pandas as pd
import pytest

from intraday_vol.config import load_configs
from intraday_vol.studies import model_study as ms
from intraday_vol.validation.folds import protocol_folds

BASE = ("historical_volatility", "benchmark", "none")


def table(rows):
    """rows: {(model, strategy, features): [rmse per fold]} -> long metrics table."""
    out = []
    for (model, strategy, features), values in rows.items():
        for k, v in enumerate(values, start=1):
            out.append(
                dict(
                    model=model, strategy=strategy, features=features, fold=f"fold_{k}", rmse_log=v
                )
            )
    return pd.DataFrame(out)


def test_rule_ties_go_to_the_simpler_model():
    rows = {
        BASE: [1.0] * 4,
        ("ridge", "pooled", "nested"): [0.80, 0.82, 0.78, 0.80],
        ("xgboost", "per_asset", "all"): [0.77, 0.84, 0.76, 0.80],
    }  # slightly better, within noise
    _, chosen = ms.apply_selection_rule(table(rows))
    assert chosen == ("ridge", "pooled", "nested")


def test_rule_keeps_a_clearly_better_complex_model():
    rows = {
        BASE: [1.0] * 4,
        ("ridge", "pooled", "nested"): [0.80, 0.82, 0.78, 0.80],
        ("xgboost", "pooled", "all"): [0.70, 0.71, 0.69, 0.70],
    }  # consistent, large gain
    _, chosen = ms.apply_selection_rule(table(rows))
    assert chosen == ("xgboost", "pooled", "all")


def test_rule_gate_needs_three_folds_below_the_baseline():
    rows = {
        BASE: [1.0] * 4,
        ("ridge", "pooled", "nested"): [0.50, 0.50, 1.10, 1.10],  # mean 0.80, 2 folds below
        ("lasso", "pooled", "nested"): [0.99, 0.99, 0.99, 1.2],
    }  # 3 folds below, mean 1.04
    result, chosen = ms.apply_selection_rule(table(rows))
    assert chosen == BASE and not result.eligible.any()


def test_rule_needs_every_fold():
    rows = {BASE: [1.0] * 4, ("ridge", "pooled", "nested"): [0.5, 0.5, 0.5]}
    with pytest.raises(ValueError):
        ms.apply_selection_rule(table(rows))


# ----- a small synthetic panel for the leakage checks -------------------------------------------


def panel(seed=0):
    rng = np.random.default_rng(seed)
    cfg, settings = load_configs()
    zone = cfg["data"]["timezone"]
    stamps = pd.date_range("2021-01-04 09:30", "2021-03-31 15:30", freq="7min", tz=zone)
    stamps = stamps[
        (stamps.hour * 60 + stamps.minute >= 570) & (stamps.hour * 60 + stamps.minute < 930)
    ]
    frames = []
    for asset in ["AAA", "BBB", "CCC"]:
        n = len(stamps)
        f = pd.DataFrame(
            rng.normal(size=(n, 6)).astype("float32"), columns=[f"f{i}" for i in range(6)]
        )
        f.insert(0, "timestamp", stamps)
        f.insert(0, "asset", asset)
        f["rv"] = np.exp(-6 + 0.5 * f.f0.to_numpy() + 0.1 * rng.normal(size=n))
        f["rv_past"] = np.exp(-6 + 0.3 * f.f0.to_numpy() + 0.2 * rng.normal(size=n))
        frames.append(f)
    data = pd.concat(frames, ignore_index=True).sort_values(["asset", "timestamp"])
    groups = {f"f{i}": "price" for i in range(6)}
    groups["f5"] = "liquidity"
    return data.reset_index(drop=True), groups, cfg, settings


def context(data, groups, cfg, settings, policy="keep_1e-8", fold="fold_1"):
    folds = protocol_folds(data[["asset", "timestamp"]], 5, cfg, settings)
    fold = next(f for f in folds if f.name == fold)
    return fold, ms.FoldContext(data, fold, 5, cfg, settings, ms.POLICIES[policy], groups, 1)


def test_nothing_fitted_in_a_fold_sees_a_scored_row():
    data, groups, cfg, settings = panel()
    fold, ctx = context(data, groups, cfg, settings)
    assert fold.score.any() and fold.train.any()
    changed = data.copy()
    later = changed.timestamp >= fold.start  # every row of the scored period and after
    rng = np.random.default_rng(1)
    changed.loc[later, "rv"] = np.exp(rng.normal(-3, 1, size=int(later.sum())))
    changed.loc[later, [f"f{i}" for i in range(6)]] = rng.normal(size=(int(later.sum()), 6)).astype(
        "float32"
    )
    _, other = context(changed, groups, cfg, settings)
    for kind in ["lasso", "xgboost"]:
        a, b = ctx.columns("nested", kind), other.columns("nested", kind)
        assert a == b
        assert ctx.tuned(kind, a)[0] == other.tuned(kind, b)[0]
    assert ctx.train.index.equals(other.train.index)
    assert np.allclose(ctx.mean, other.mean)  # the fallback mean is a training statistic


def test_policy_changes_training_rows_only():
    data, groups, cfg, settings = panel()
    data.loc[data.index[::50], "rv"] = 0.0
    _, keep = context(data, groups, cfg, settings, "keep_1e-8")
    _, drop = context(data, groups, cfg, settings, "drop")
    assert keep.score.index.equals(drop.score.index)
    assert (keep.train.rv == 0).any() and not (drop.train.rv == 0).any()
    assert len(drop.train) < len(keep.train)


def test_selection_never_returns_the_excluded_group():
    data, groups, cfg, settings = panel()
    _, ctx = context(data, groups, cfg, settings)
    assert "f5" not in ms.all_features(groups, "trade_only")
    assert "f5" not in ctx.columns("nested", "lasso", pool="trade_only")


def test_rule_tie_order_nested_before_all_and_pooled_before_per_asset():
    noisy = [0.80, 0.82, 0.78, 0.80]
    near = [0.80, 0.83, 0.77, 0.80]  # same mean, within noise of every other
    rows = {
        BASE: [1.0] * 4,
        ("ridge", "per_asset", "all"): noisy,
        ("ridge", "pooled", "all"): near,
        ("ridge", "pooled", "nested"): near,
    }
    _, chosen = ms.apply_selection_rule(table(rows))
    assert chosen == ("ridge", "pooled", "nested")


def test_rule_tie_order_lasso_before_ridge():
    rows = {
        BASE: [1.0] * 4,
        ("ridge", "pooled", "nested"): [0.80, 0.82, 0.78, 0.80],
        ("lasso", "pooled", "nested"): [0.80, 0.82, 0.78, 0.80],
    }
    _, chosen = ms.apply_selection_rule(table(rows))
    assert chosen == ("lasso", "pooled", "nested")


def test_rule_refuses_consensus_rows():
    rows = {BASE: [1.0] * 4, ("ridge", "pooled", "consensus"): [0.5] * 4}
    with pytest.raises(ValueError):
        ms.apply_selection_rule(table(rows))
