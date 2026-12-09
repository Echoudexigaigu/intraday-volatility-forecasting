"""The validation protocol of `intraday_project.pdf` section 6, in one place.

Everything in the validation part (and, if the owners adopt it, the models and the feature
selection) takes its folds, its inner split and its coverage rule from here. Nothing is
re-implemented: the outer folds and the purge come from
`intraday_vol.validation.folds.expanding_window_folds`, the inner split from
`intraday_vol.models.fit.temporal_inner`. This module adds what was missing: one inner
split with a cut shared by all assets, a refusal to build a development panel that reaches July,
an audit of every rule, a coverage rule for uneven assets, and a fingerprint of the folds.

Rules (each is tested in tests/test_protocol_module.py; sources in reports/01-protocol.md):

R1  Outer folds: expanding window, training from the start of the data to the month before, the
    next month scored, folds March to June, then the final July test (PDF section 6, Table 1).
R2  Purge: an origin t is usable for training before a period starting at `start` only if its
    target window has ended, t + H < start, so more than H minutes separate the last training
    origin from the first scored origin (PDF section 6, "a gap of at least H minutes"). All
    training data precede the scored period, so there is nothing to embargo.
R3  Scoring: origin and whole window inside the period, t >= start and t + H < end.
R4  Windows: a label exists only if its H one-minute returns lie in one session, with no missing
    minute and no excluded interval (PDF section 3, item 7; enforced by `make_targets`, checked
    here by `window_violations`).
R5  Inner split: inside the training rows of each fold, the last `inner_fraction` of the trading
    days is held out for tuning, stopping and calibration; inner training rows are purged with the
    same rule. The cut is computed once per fold and horizon from the pooled training days and
    shared by every asset and model. Feature selection, scaling, imputation and tuning are fitted
    on the training rows of the fold only (PDF section 6).
R6  July: development panels may not contain a window that reaches July (`development_guard`).
R7  Coverage: an asset is scored in a fold only if it has at least `min_train_rows` training rows
    (the rule of models/run_regression.py). It is flagged `thin` when it has fewer than
    THIN_SCORE_DAYS scored trading days and `short_history` when it trained on fewer than
    SHORT_TRAIN_DAYS days. Flags report; they do not change which rows are scored, so results
    stay comparable with the models owner's runs.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from intraday_vol.config import ROOT
from intraday_vol.models.fit import temporal_inner
from intraday_vol.validation.folds import expanding_window_folds

THIN_SCORE_DAYS = 5  # about one trading week; my choice, recorded as D-011
SHORT_TRAIN_DAYS = 20  # about one trading month of training history; same record


def load_configs(root=ROOT):
    cfg = yaml.safe_load((Path(root) / "configs/experiment.yaml").read_text(encoding="utf-8"))
    settings = yaml.safe_load((Path(root) / "configs/modeling.yaml").read_text(encoding="utf-8"))
    return cfg, settings


@dataclass
class ProtocolFold:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    train: np.ndarray  # boolean masks over the rows of `data`
    score: np.ndarray
    inner_train: np.ndarray
    inner_valid: np.ndarray
    inner_cut: pd.Timestamp | None  # first day of the inner validation block


def _frame(data):
    if not {"asset", "timestamp"} <= set(data.columns):
        raise ValueError("data needs the columns asset and timestamp")
    if data.timestamp.dt.tz is None:
        raise TypeError("timestamps must be timezone-aware (America/New_York)")
    data = data.reset_index(drop=True)
    if data.duplicated(["asset", "timestamp"]).any():
        raise ValueError("duplicate (asset, timestamp) rows")
    return data


def development_guard(data, horizon, cfg):
    """R6: refuse a development panel holding a window that reaches July."""
    july = pd.Timestamp(cfg["validation"]["final_test_start"], tz=cfg["data"]["timezone"])
    reaching = (data.timestamp + pd.Timedelta(minutes=horizon) >= july).sum()
    if reaching:
        raise ValueError(
            f"{int(reaching)} rows have a target window reaching July; "
            "development panels must drop them (intraday_vol.models.run_regression.load_panel)"
        )


def protocol_folds(data, horizon, cfg, settings, include_test=False):
    """Folds with their inner split. `include_test=True` is the one final July run only."""
    data = _frame(data)
    if not include_test:
        development_guard(data, horizon, cfg)
    fraction = settings["inner_fraction"]
    outer = expanding_window_folds(data.timestamp, horizon, cfg, include_test=include_test)
    folds = []
    for fold in outer:
        inner_train = np.zeros(len(data), dtype=bool)
        inner_valid = np.zeros(len(data), dtype=bool)
        cut = None
        if fold.train.any():
            tr, va = temporal_inner(data.loc[fold.train], horizon, fraction)
            inner_train[tr.index.to_numpy()] = True
            inner_valid[va.index.to_numpy()] = True
            if len(va):
                cut = va.timestamp.min().normalize()
        folds.append(
            ProtocolFold(
                fold.name,
                fold.start,
                fold.end,
                fold.train,
                fold.score,
                inner_train,
                inner_valid,
                cut,
            )
        )
    return folds


def common_scoring(data, fold, min_train_rows):
    """R7: score rows of assets with enough training rows (models/run_regression.py rule)."""
    data = data.reset_index(drop=True)
    counts = data.loc[fold.train].groupby("asset").size()
    enough = data.asset.map(counts).fillna(0).to_numpy() >= min_train_rows
    return fold.score & enough


def support_table(
    data,
    folds,
    horizon,
    assets,
    min_train_rows,
    thin_days=THIN_SCORE_DAYS,
    short_days=SHORT_TRAIN_DAYS,
):
    """Rows and days per fold and asset, with the status that R7 gives each cell."""
    data = _frame(data)
    day = data.timestamp.dt.normalize()
    rows = []
    for fold in folds:
        for asset in assets:
            mine = (data.asset == asset).to_numpy()
            n_train, n_score = int((fold.train & mine).sum()), int((fold.score & mine).sum())
            days = int(day[fold.score & mine].nunique())
            train_days = int(day[fold.train & mine].nunique())
            if n_train < min_train_rows:
                status = "unevaluable_train"
            elif n_score == 0:
                status = "unevaluable_score"
            elif days < thin_days:
                status = "thin"
            else:
                status = "evaluable"
            rows.append(
                dict(
                    fold=fold.name,
                    horizon=horizon,
                    asset=asset,
                    train_rows=n_train,
                    train_days=train_days,
                    short_history=train_days < short_days,
                    score_rows=n_score,
                    score_days=days,
                    status=status,
                )
            )
    return pd.DataFrame(rows)


def window_violations(bars, label_valid, horizon):
    """R4: valid labels whose window leaves its session, skips a minute or meets an exclusion.

    `bars` has asset, timestamp, excluded_interval (one row per scheduled minute, as in the
    build); `label_valid` says which origins carry a label. Returns the offending rows.
    """
    bars = bars.reset_index(drop=True)
    valid = pd.Series(np.asarray(label_valid, dtype=bool))
    order = bars.sort_values(["asset", "timestamp"]).index
    if not (order == bars.index).all():
        raise ValueError("bars must be sorted by asset and timestamp")
    by_asset = bars.groupby("asset", sort=False)
    end = by_asset.timestamp.shift(-horizon)
    day = bars.timestamp.dt.normalize()
    flag = bars.excluded_interval.astype(int)
    cum = flag.groupby(bars.asset).cumsum()
    inside = cum.groupby(bars.asset).shift(-horizon) - cum + flag  # excluded minutes in [t, t+H]
    out = pd.DataFrame(
        {
            "missing_end": end.isna(),
            "skips_a_minute": end.notna()
            & ((end - bars.timestamp) != pd.Timedelta(minutes=horizon)),
            "crosses_day": end.notna() & (end.dt.normalize() != day),
            "excluded": inside.fillna(0) > 0,
        }
    )
    bad = valid & out.any(axis=1)
    return pd.concat([bars.loc[bad, ["asset", "timestamp"]], out.loc[bad]], axis=1)


def audit(data, folds, horizon, cfg, include_test=False):
    """Every rule R1 to R6 checked on real or synthetic rows; returns a list of problems."""
    data = _frame(data)
    t, gap = data.timestamp, pd.Timedelta(minutes=horizon)
    finish = t + gap
    july = pd.Timestamp(cfg["validation"]["final_test_start"], tz=cfg["data"]["timezone"])
    problems = []
    for f in folds:

        def bad(msg, name=f.name):
            problems.append(f"{name}: {msg}")

        if (f.train & f.score).any():
            bad("training and scored rows overlap")
        if not (finish[f.train] < f.start).all():
            bad("a training window reaches the period start")
        if not (t[f.score] >= f.start).all() or not (finish[f.score] < f.end).all():
            bad("a scored window leaves its period")
        if f.train.any() and f.score.any():
            if t[f.score].min() - t[f.train].max() < gap:
                bad("gap between training and scoring is below H minutes")
            last = t[f.train].groupby(data.asset[f.train]).max()
            first = t[f.score].groupby(data.asset[f.score]).min()
            if ((first - last).dropna() < gap).any():
                bad("a per-asset gap is below H minutes")
        if (f.inner_train & f.inner_valid).any():
            bad("inner training and validation overlap")
        if not (f.train | ~(f.inner_train | f.inner_valid)).all():
            bad("an inner row lies outside the training rows")
        if (f.inner_train & f.score).any() or (f.inner_valid & f.score).any():
            bad("the inner split touches the outer validation rows")
        if f.inner_valid.any():
            if f.inner_cut is None or not (t[f.inner_valid] >= f.inner_cut).all():
                bad("an inner validation row precedes the cut")
            if f.inner_train.any() and not (finish[f.inner_train] < f.inner_cut).all():
                bad("an inner training window reaches the inner validation block")
        if not include_test:
            used = f.train | f.score
            if not (finish[used] < july).all():
                bad("a window reaches July in development")
    return problems


def fold_fingerprint(data, folds):
    """Hash of the row keys in every mask of every fold; independent of row order."""
    data = _frame(data)
    hashes = pd.util.hash_pandas_object(data[["asset", "timestamp"]], index=False).to_numpy()
    digest = hashlib.sha256()
    for f in folds:
        digest.update(f.name.encode())
        for mask in (f.train, f.score, f.inner_train, f.inner_valid):
            digest.update(np.sort(hashes[mask]).tobytes())
            digest.update(b"|")
    return digest.hexdigest()
