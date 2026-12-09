"""Purged expanding-window splits (Section 6 of the project description).

The rules match `scoring_coverage` in notebooks/02_preprocessing.ipynb. For an
origin t and horizon h:

* a row may be used to train for a period starting at `start` only if its
  whole target window has ended: t + h < start;
* a row is scored in the period [start, end) if t >= start and t + h < end.

Training targets therefore end before `start` and scored origins begin at
`start`, so more than h minutes separate the last training origin from the
first scored origin. Rows are never split at random.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Fold:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    train: np.ndarray  # boolean mask over the rows passed in
    score: np.ndarray


def period_bounds(cfg, include_test=False):
    """[(name, start, end)] for the four validation months and, optionally, July."""
    v, tz = cfg["validation"], cfg["data"]["timezone"]
    bounds = [(f"fold_{i}", s, e) for i, (s, e) in enumerate(v["fold_boundaries"], start=1)]
    if include_test:
        bounds.append(("july_test", v["final_test_start"], v["final_test_end_exclusive"]))
    return [(name, pd.Timestamp(s, tz=tz), pd.Timestamp(e, tz=tz)) for name, s, e in bounds]


def expanding_window_folds(timestamps, horizon, cfg, include_test=False):
    """Folds for the given origins. The July test is excluded unless asked for."""
    t = pd.Series(timestamps).reset_index(drop=True)
    finish = t + pd.Timedelta(minutes=horizon)
    folds = []
    for name, start, end in period_bounds(cfg, include_test):
        train = (finish < start).to_numpy()
        score = ((t >= start) & (finish < end)).to_numpy()
        folds.append(Fold(name, start, end, train, score))
    return folds


def inner_split(timestamps, train, horizon, fraction=0.20):
    """The one inner split: the last `fraction` of the training trading days is held out.

    Used for every tuning and selection step inside a training window (feature selection,
    penalties, boosting rounds). The same purge rule applies inside the window, so an inner
    training row's label ends before the first held-out day. Returns two boolean masks over
    `timestamps`. Fewer than three training days give two empty masks.
    """
    t = pd.Series(timestamps).reset_index(drop=True)
    train = np.asarray(train, dtype=bool)
    days = pd.Index(t[train].dt.normalize().unique()).sort_values()
    if len(days) < 3:
        return np.zeros(len(t), bool), np.zeros(len(t), bool)
    cut = days[max(1, len(days) - max(1, int(np.ceil(len(days) * fraction))))]
    finish = t + pd.Timedelta(minutes=horizon)
    return train & (finish < cut).to_numpy(), train & (t >= cut).to_numpy()


def calendar_month_split(timestamps, train, horizon):
    """The earlier rule of the feature-selection code: the last calendar month is held out.

    Kept for the audit that compares it with `inner_split` (`validation.verify`); nothing is
    tuned with it any more. It leaves assets that start late without inner training rows.
    """
    t = pd.Series(timestamps).reset_index(drop=True)
    month_start = t[train].max().normalize().replace(day=1)
    finish = t + pd.Timedelta(minutes=horizon)
    inner_train = train & (finish < month_start).to_numpy()
    inner_valid = train & (t >= month_start).to_numpy()
    return inner_train, inner_valid
