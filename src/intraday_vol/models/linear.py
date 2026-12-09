"""Regularized linear models; penalties are on a per-sample loss scale."""

import numpy as np
from sklearn.linear_model import Lasso, Ridge


def make_linear(kind, alpha, n):
    if kind == "ridge":
        return Ridge(alpha=float(alpha) * n, solver="cholesky")
    if kind == "lasso":
        return Lasso(alpha=float(alpha), max_iter=10000, tol=1e-4)
    raise ValueError(kind)


def choose_one_se(losses, days):
    """Candidates ordered strongest regularization first; SE over trading days."""
    import pandas as pd

    daily = pd.DataFrame(np.column_stack(losses)).groupby(np.asarray(days)).mean()
    mean = daily.mean().to_numpy()
    se = daily.sem().fillna(0).to_numpy()
    best = int(np.argmin(mean))
    return int(np.flatnonzero(mean <= mean[best] + se[best])[0])
