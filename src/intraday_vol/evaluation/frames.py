"""Rows to evaluate: the protocol's folds, the forecasts of a source, and what is known at the
origin about each scored row (half-hour of the day, market regime, high-volatility threshold).

Nothing is re-derived: the folds, the purge and the scored support come from
`intraday_vol.validation.folds` and `intraday_vol.models.study.FoldContext`, the baseline from
`intraday_vol.models.baseline`. Development loads read rows before July only (a parquet filter, as
everywhere in the validation part). The final period is read by `final_frames` alone, and only
after the single final run has written `results/final/LOCK.json`.

Forecast sources (log realized volatility per scored row):

* "light"   `data/processed/evaluation/light/`  the baseline and HAR-RV, refitted here in seconds
            (`run_light.py`); a stand-in that exercises every table without a heavy model fit;
* "stage04" `data/processed/stage04/`           the validation owner's stage 04 forecasts: XGBoost,
            ridge, their mean (the frozen choice at H = 15, 30) and HAR (`run_tracks.py run`);
* "final"   `results/final/`                    the frozen model on July (`final_run.py`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from intraday_vol.config import ROOT, load_configs
from intraday_vol.data.ingest import active_build
from intraday_vol.evaluation import regime as rg
from intraday_vol.evaluation.metrics import variance_floor
from intraday_vol.features.build import dev_bars as load_bars
from intraday_vol.features.build import period_end
from intraday_vol.models import study as ms
from intraday_vol.models.baseline import benchmark, historical_rv
from intraday_vol.validation.folds import common_scoring, protocol_folds

KEYS = ["asset", "timestamp"]
HORIZONS = (5, 15, 30)
FOLDS = ("fold_1", "fold_2", "fold_3", "fold_4")
FINAL_FOLD = "july_test"
POLICY = ms.POLICIES["drop"]  # D-017, written in the frozen files: epsilon 1e-6
BAR_COLUMNS = ["asset", "timestamp", "trade_close", "has_trade", "excluded_interval"]
WORK = ROOT / "data" / "processed" / "evaluation"
SOURCES = {"light": WORK / "light", "stage04": ROOT / "data" / "processed" / "stage04"}
FINAL = ROOT / "results" / "final"
MODELS = {"light": ["har"], "stage04": ["xgboost", "ridge", "ensemble", "har"]}
HIGH_QUANTILE, EXTREME_QUANTILE = 0.90, 0.99  # section 2: "the highest decile"; the top 1 %


def frozen_model(horizon):
    """Name of the frozen choice of one horizon, as a column of the stage 04 forecasts."""
    spec = json.loads((ROOT / "configs" / "frozen" / f"h{horizon}.json").read_text())
    return spec["spec"]["model"]


@dataclass
class FoldFrames:
    """One (horizon, fold): training rows, scored rows and what the training rows fix."""

    horizon: int
    fold: str
    start: pd.Timestamp
    train: pd.DataFrame  # asset, timestamp, rv, y, base (log baseline with its fall-back)
    score: pd.DataFrame  # the same, plus base_observed, time_block, regime, regime_fixed,
    floor: float  # market_index, label_high, label_extreme, log_threshold
    thresholds: pd.DataFrame


def dev_bars(cfg=None):
    cfg = cfg or load_configs()[0]
    return load_bars(active_build(ROOT, cfg), cfg, False, columns=BAR_COLUMNS)


def light_panel(horizon, cfg, bars):
    """Strict label and past realized volatility of one horizon, rows before July, no features.

    The same rows as `intraday_vol.models.study.load_panel` without the predictor table (the
    predictor grid equals the target grid).
    """
    run_dir = active_build(ROOT, cfg)
    end = period_end(cfg, False)
    target = f"rv_fwd_{horizon}"
    targets = pd.read_parquet(
        run_dir / "features" / "targets.parquet",
        columns=KEYS + [target],
        filters=[("timestamp", "<", end)],
    )
    past = pd.concat([historical_rv(b, horizon) for b in bars.values()], ignore_index=True)
    data = targets.merge(past, on=KEYS, validate="one_to_one").rename(columns={target: "rv"})
    keep = (
        np.isfinite(data.rv)
        & data.rv.ge(0)
        & (data.timestamp + pd.Timedelta(minutes=horizon) < end)
    )
    data = data.loc[keep].sort_values(KEYS).reset_index(drop=True)
    assert data.timestamp.max() < end, "a row from July was loaded"
    return data


def thresholds_of(train):
    """Per asset, the training quantiles of realized volatility that define the two labels."""
    grouped = train.groupby("asset").rv
    return pd.DataFrame(
        {
            "high": grouped.quantile(HIGH_QUANTILE),
            "extreme": grouped.quantile(EXTREME_QUANTILE),
            "train_rows": grouped.size(),
        }
    )


def describe(score, thresholds, regime, index, epsilon):
    """Add to scored rows what is known at the origin, and the two labels."""
    out = score.copy()
    out["time_block"] = rg.time_block(out.timestamp).to_numpy()
    out["regime_fixed"] = out.timestamp.map(regime).fillna(rg.UNCLASSIFIED).to_numpy()
    out["market_index"] = out.timestamp.map(index).to_numpy()
    out["regime"] = rg.label_by_cuts(out.market_index, rg.period_cuts(out.market_index))
    high, extreme = out.asset.map(thresholds.high), out.asset.map(thresholds.extreme)
    out["label_high"] = (out.rv > high).astype(int).to_numpy()
    out["label_extreme"] = (out.rv > extreme).astype(int).to_numpy()
    out["log_threshold"] = np.log(high + epsilon).to_numpy()
    return out


def fold_frames(horizon, folds=FOLDS, bars=None, vol=None):
    """Yield a `FoldFrames` per development fold. `bars`, `vol` can be passed to share the load."""
    cfg, settings = load_configs()
    bars = bars if bars is not None else dev_bars(cfg)
    vol = vol if vol is not None else rg.vol_table(bars)
    data = light_panel(horizon, cfg, bars)
    eps = POLICY.epsilon
    data = data.assign(y=np.log(data.rv + eps))
    for fold in protocol_folds(data[KEYS], horizon, cfg, settings):
        if fold.name not in folds:
            continue
        train = data.loc[fold.train & data.rv.gt(0).to_numpy()]  # policy "drop" (D-017)
        score = data.loc[common_scoring(data, fold, settings["min_train_rows"])]
        base, _mean, observed = benchmark(train, score, eps)
        train_base, _m, _o = benchmark(train, train, eps)
        fitted = rg.fit_regime(vol, fold.start)
        regime, index = rg.regime_of(vol[vol.timestamp >= fold.start], fitted)
        thresholds = thresholds_of(train)
        score = score[KEYS + ["rv", "y"]].assign(base=base, base_observed=observed)
        score = describe(score, thresholds, regime, index, eps).reset_index(drop=True)
        train = train[KEYS + ["rv", "y"]].assign(base=train_base).reset_index(drop=True)
        train["label_high"] = (train.rv > train.asset.map(thresholds.high)).astype(int)
        train["log_threshold"] = np.log(train.asset.map(thresholds.high) + eps).to_numpy()
        yield FoldFrames(
            horizon,
            fold.name,
            fold.start,
            train,
            score,
            variance_floor(train.rv, settings["variance_floor_quantile"]),
            thresholds,
        )


def forecasts(source, horizon, fold):
    """Forecast columns of one source for one (horizon, fold), keyed by asset and timestamp."""
    path = SOURCES[source] / f"pred_h{horizon}_{fold}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: run python -m intraday_vol.evaluation.run_light (source light) or "
            "python -m intraday_vol.extras.run_tracks run (source stage04)"
        )
    return pd.read_parquet(path)


def attach(frames, pred, models):
    """Scored rows with the forecast columns; refuses a forecast file on another support."""
    merged = frames.score.merge(
        pred[KEYS + ["y"] + models],
        on=KEYS,
        how="outer",
        suffixes=("", "_file"),
        indicator=True,
        validate="one_to_one",
    )
    if not merged["_merge"].eq("both").all():
        counts = merged["_merge"].value_counts().to_dict()
        raise ValueError(f"forecast file and protocol disagree on the scored rows: {counts}")
    if not np.allclose(merged.y, merged.y_file):
        raise ValueError("forecast file was scored against another target (epsilon or label)")
    return merged.drop(columns=["y_file", "_merge"])


def evaluation_frames(source, horizons=HORIZONS, folds=FOLDS):
    """Yield (FoldFrames, scored rows with forecasts, model names) for a development source."""
    cfg, _ = load_configs()
    bars = dev_bars(cfg)
    vol = rg.vol_table(bars)
    for h in horizons:
        for frames in fold_frames(h, folds, bars, vol):
            models = MODELS[source]
            yield frames, attach(frames, forecasts(source, h, frames.fold), models), models


def final_frames(horizon):
    """The July rows of the single final run with everything the tables need.

    Refuses until `results/final/LOCK.json` exists: before the run nothing here may read July.
    Everything fitted (regime standardisation and cuts, thresholds, variance floor, the asset
    means that reveal a baseline fall-back) uses rows before July.
    """
    if not (FINAL / "LOCK.json").exists():
        raise RuntimeError(
            "the final run has not happened (no results/final/LOCK.json); "
            "see README.md: python -m intraday_vol.validation.final --final-test"
        )
    cfg, settings = load_configs()
    eps = POLICY.epsilon
    bars = dev_bars(cfg)
    data = light_panel(horizon, cfg, bars)
    data = data.assign(y=np.log(data.rv + eps))
    train = data.loc[data.rv.gt(0)]
    start = period_end(cfg, False)
    pred = pd.read_parquet(FINAL / f"predictions_h{horizon}.parquet")
    pred = pred.rename(columns={"baseline": "base", "pred": "frozen"})
    means = pred.asset.map(train.groupby("asset").y.mean())
    pred["base_observed"] = ~np.isclose(pred.base, means)
    all_bars = load_bars(active_build(ROOT, cfg), cfg, True, columns=BAR_COLUMNS)
    vol = rg.vol_table(all_bars)
    fitted = rg.fit_regime(vol, start)
    regime, index = rg.regime_of(vol[vol.timestamp >= start], fitted)
    thresholds = thresholds_of(train)
    score = describe(
        pred[KEYS + ["rv", "y", "base", "base_observed", "frozen"]], thresholds, regime, index, eps
    )
    train_base, _m, _o = benchmark(train, train, eps)
    train = train[KEYS + ["rv", "y"]].assign(base=train_base).reset_index(drop=True)
    train["label_high"] = (train.rv > train.asset.map(thresholds.high)).astype(int)
    train["log_threshold"] = np.log(train.asset.map(thresholds.high) + eps).to_numpy()
    frames = FoldFrames(
        horizon,
        FINAL_FOLD,
        start,
        train,
        score.drop(columns="frozen"),
        variance_floor(train.rv, settings["variance_floor_quantile"]),
        thresholds,
    )
    return frames, score.reset_index(drop=True), ["frozen"]
