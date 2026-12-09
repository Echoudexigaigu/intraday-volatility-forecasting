"""Day-by-minute layout shared by all rolling features.

Each asset's regular-session grid (one row per scheduled minute) is reshaped
into a matrix with one row per trading day and one column per minute since
the open. Rolling windows run along a row, so they never reach back into the
previous session. Time-of-day profiles run down a column and use earlier
days only. Every function here looks backward in time, so a value at minute t
depends only on minutes at or before t.
"""

import numpy as np
import pandas as pd

SESSION_MINUTES = 390


class SessionPanel:
    """Maps rows of one asset's bars to (day, minute-of-session) cells."""

    def __init__(self, timestamps, session_open="09:30"):
        ts = pd.Series(timestamps).reset_index(drop=True)
        hour, minute = (int(x) for x in session_open.split(":"))
        col = (ts.dt.hour * 60 + ts.dt.minute - (hour * 60 + minute)).to_numpy()
        if len(col) == 0 or col.min() < 0 or col.max() >= SESSION_MINUTES:
            raise ValueError("Timestamps must lie inside the regular session")
        row, days = pd.factorize(ts.dt.normalize(), sort=True)
        if np.unique(row * SESSION_MINUTES + col).size != len(col):
            raise ValueError("Duplicate minutes for one asset")
        self.row, self.col, self.days = row, col, days
        self.shape = (len(days), SESSION_MINUTES)

    def matrix(self, values):
        """Place a per-row array into the day x minute grid (NaN elsewhere)."""
        out = np.full(self.shape, np.nan)
        out[self.row, self.col] = pd.Series(values).astype("float64").to_numpy()
        return out

    def series(self, matrix):
        """Read a day x minute matrix back in the original row order."""
        return matrix[self.row, self.col]

    def in_grid(self):
        mask = np.zeros(self.shape, dtype=bool)
        mask[self.row, self.col] = True
        return mask


def rolling_sum(m, w):
    """Sum over the last w minutes of the same session; NaN counts as 0."""
    c = np.cumsum(np.nan_to_num(m), axis=1)
    out = c.copy()
    out[:, w:] -= c[:, :-w]
    return out


def rolling_count(m, w):
    return rolling_sum(np.isfinite(m).astype(float), w)


def rolling_mean(m, w):
    """Mean of the available values among the last w minutes (partial at the open)."""
    n = rolling_count(m, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, rolling_sum(m, w) / n, np.nan)


def _pandas_rolling(m, w, how, min_periods=1):
    frame = pd.DataFrame(m.T).rolling(w, min_periods=min_periods)
    return getattr(frame, how)().to_numpy().T


def rolling_max(m, w):
    return _pandas_rolling(m, w, "max")


def rolling_min(m, w):
    return _pandas_rolling(m, w, "min")


def rolling_std(m, w):
    return _pandas_rolling(m, w, "std", min_periods=2)


def lag(m, k):
    """Value k minutes earlier in the same session (NaN before the open)."""
    out = np.full(m.shape, np.nan)
    if k < m.shape[1]:
        out[:, k:] = m[:, :-k] if k else m
    return out


def ffill(m):
    """Carry the last observed value forward within each session only."""
    return pd.DataFrame(m.T).ffill().to_numpy().T


def trailing_profile(m, days=20, min_days=5, smooth=5):
    """Average value at the same minute over the previous `days` sessions.

    The current session is excluded (shift by one day), so the profile is known
    before the session starts. A centred moving average across neighbouring
    minutes of those earlier sessions reduces noise.
    """
    profile = pd.DataFrame(m).rolling(days, min_periods=min_days).mean().shift(1)
    if smooth > 1:
        profile = profile.T.rolling(smooth, center=True, min_periods=1).mean().T
    return profile.to_numpy()
