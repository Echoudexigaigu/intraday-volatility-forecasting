"""Feature selection on the training portion of each fold.

The methods are the ones covered in the course:

* forward stepwise selection with least squares (regularization lecture);
* lasso, elastic net and ridge regression on standardized features;
* random forest variable importance: the total decrease in RSS from splits on
  a feature, averaged over the trees (trees and boosting lecture).

Following "the right way to do cross-validation", everything that is fitted
(median imputation, standardization, the penalty, the number of forward steps,
the forest) uses the training window of the fold only. Tuning holds out the
last 20 % of the training trading days (`intraday_vol.validation.folds.inner_split`, the one inner
split of the project): each candidate is fitted on the earlier days and scored on the
held-out days. The fold's own
validation month is used only to report out-of-sample accuracy, and the July
test is never touched.

With several hundred thousand training rows the held-out error keeps falling,
very slowly, as the penalty shrinks, so the minimum-error penalty keeps almost
every feature. Penalties and the number of forward steps are therefore chosen
with the one-standard-error rule (ISL 6.1.3): the most parsimonious candidate
whose held-out error is within one standard error of the best. Neighbouring
minutes are strongly dependent, so the standard error is computed from daily
average errors (number of trading days, not number of rows).
"""

import warnings

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, enet_path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LASSO_ALPHAS = np.logspace(-1, -5, 25)  # largest first: path order
ENET_L1_RATIOS = [0.1, 0.5, 0.9]
RIDGE_ALPHAS = np.logspace(3, -3, 25)  # on the mean-squared-error scale
RF_PARAMS = dict(n_estimators=100, max_features=1 / 3, min_samples_leaf=50, max_samples=50_000)


def preprocessor():
    """Median imputation and standardization, both fitted on training rows."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]
    )


def scores(y, pred, baseline):
    """RMSE and MAE on log volatility, and R^2 relative to the baseline forecast."""
    err = y - pred
    mse, mse_base = np.mean(err**2), np.mean((y - baseline) ** 2)
    return {
        "rmse": np.sqrt(mse),
        "mae": np.mean(np.abs(err)),
        "r2_vs_baseline": 1 - mse / mse_base,
        "r2": 1 - mse / np.var(y),
    }


def daily_error(y, preds, days):
    """Mean and standard error of the MSE across trading days, per candidate.

    `preds` has one column per candidate model.
    """
    sq = pd.DataFrame((y[:, None] - preds) ** 2).groupby(np.asarray(days)).mean()
    return sq.mean().to_numpy(), (sq.std(ddof=1) / np.sqrt(len(sq))).to_numpy()


def one_standard_error(mean, se):
    """Index of the first (most parsimonious) candidate within 1 SE of the best.

    Candidates must be ordered from most to least regularized.
    """
    best = int(np.argmin(mean))
    return int(np.flatnonzero(mean <= mean[best] + se[best])[0])


class Standardized:
    """Training-window preprocessing plus the centred target."""

    def __init__(self, X, y):
        self.prep = preprocessor().fit(X)
        self.X = self.prep.transform(X)
        self.y_mean = y.mean()
        self.y = y - self.y_mean
        self.gram = self.X.T @ self.X
        self.xy = self.X.T @ self.y

    def transform(self, X):
        return self.prep.transform(X)


# ----- penalized regressions -------------------------------------------------


def lasso_coefs(data, l1_ratio, alphas):
    """Coefficients along the lasso / elastic-net path (one column per alpha).

    Some predictors are exactly collinear (the day-of-week and half-hour
    indicators each sum to one; the two volatility ratios differ by rv_5 - rv_15),
    so coordinate descent converges slowly at the very smallest penalties
    (1.5e-4 and below in our runs). Those penalties are far below any chosen by
    the one-standard-error rule (0.003 or more), and the final refit at the
    chosen penalty (`fit_penalized`) keeps its convergence warning, so the
    warning is silenced on the path only.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        _, coefs, _ = enet_path(
            data.X,
            data.y,
            l1_ratio=l1_ratio,
            alphas=alphas,
            precompute=data.gram,
            Xy=data.xy,
            max_iter=20_000,
            tol=1e-6,
        )
    return coefs


def ridge_coefs(data, alphas):
    """Ridge solution beta = (X'X + n*alpha*I)^{-1} X'y for every alpha."""
    n = len(data.y)
    evals, evecs = linalg.eigh(data.gram / n)
    rotated = evecs.T @ (data.xy / n)
    return np.column_stack([evecs @ (rotated / (evals + a)) for a in alphas])


def tune_penalty(kind, inner, Xv, yv, days_v, l1_ratio=1.0):
    """Choose a penalty on the held-out month with the one-standard-error rule.

    For the elastic net the grid is divided by the l1 ratio, so the l1 part of
    the penalty (alpha * l1_ratio) spans the same range as for the lasso.
    """
    alphas = RIDGE_ALPHAS if kind == "ridge" else LASSO_ALPHAS / l1_ratio
    coefs = ridge_coefs(inner, alphas) if kind == "ridge" else lasso_coefs(inner, l1_ratio, alphas)
    preds = inner.y_mean + inner.transform(Xv) @ coefs
    mean, se = daily_error(yv, preds, days_v)
    return alphas[one_standard_error(mean, se)], mean.min()


def fit_penalized(kind, full, alpha, l1_ratio=1.0):
    if kind == "ridge":
        return ridge_coefs(full, [alpha])[:, 0]
    model = (Lasso if l1_ratio == 1.0 else ElasticNet)(
        alpha=alpha,
        fit_intercept=False,
        precompute=full.gram,
        max_iter=20_000,
        tol=1e-6,
        **({} if l1_ratio == 1.0 else {"l1_ratio": l1_ratio}),
    )
    return model.fit(full.X, full.y).coef_


# ----- forward stepwise ------------------------------------------------------


def forward_path(gram, xy):
    """Forward stepwise selection by training RSS, from the Gram matrix X'X.

    Returns the order in which features enter and the least-squares
    coefficients after each step.
    """
    order, betas, remaining = [], [], list(range(len(xy)))
    while remaining:
        best = None
        for j in remaining:
            subset = order + [j]
            g = gram[np.ix_(subset, subset)] + 1e-8 * np.eye(len(subset))
            try:
                beta = linalg.solve(g, xy[subset], assume_a="pos")
            except linalg.LinAlgError:
                # The five day-of-week indicators sum to a constant, so once four of them have
                # entered the matrix is singular to machine precision; whether SciPy notices
                # depends on rounding. The minimum-norm solution is the same model.
                beta = linalg.lstsq(g, xy[subset])[0]
            gain = xy[subset] @ beta  # RSS = y'y - gain
            if best is None or gain > best[0]:
                best = (gain, j, beta)
        order.append(best[1])
        remaining.remove(best[1])
        betas.append(best[2])
    return order, betas


def tune_forward(inner, Xv, yv, days_v):
    """Number of forward steps chosen on the held-out month (one-SE rule)."""
    order, betas = forward_path(inner.gram, inner.xy)
    xv = inner.transform(Xv)
    preds = np.column_stack([inner.y_mean + xv[:, order[: k + 1]] @ b for k, b in enumerate(betas)])
    mean, se = daily_error(yv, preds, days_v)
    return one_standard_error(mean, se) + 1, mean


# ----- random forest ---------------------------------------------------------


def random_forest(X, y, seed=42, n_jobs=4, **overrides):
    model = RandomForestRegressor(random_state=seed, n_jobs=n_jobs, **{**RF_PARAMS, **overrides})
    return Pipeline(
        [("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("model", model)]
    ).fit(X, y)


def cumulative_top(importance, share=0.95):
    """Smallest set of features whose importances add up to `share` of the total."""
    ranked = importance.sort_values(ascending=False)
    n = int(np.searchsorted(ranked.cumsum().to_numpy() / ranked.sum(), share)) + 1
    return ranked.index[:n].tolist()


# ----- one fold --------------------------------------------------------------


def run_fold(X, y, baseline, timestamps, fold, horizon, features, inner_split, n_jobs=4, seed=42):
    """Fit every method on the fold's training rows and score its validation month.

    Returns (metric rows, per-feature table, forward-stepwise held-out curve).
    """
    tr, va = fold.train, fold.score
    t_train = timestamps[tr].reset_index(drop=True)
    inner_tr, inner_va = inner_split(t_train, np.ones(len(t_train), bool), horizon)
    Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]
    days_v = t_train[inner_va].dt.date.to_numpy()
    inner = Standardized(Xtr[inner_tr], ytr[inner_tr])
    full = Standardized(Xtr, ytr)
    held = (Xtr[inner_va], ytr[inner_va], days_v)

    rows, table = [], pd.DataFrame(index=pd.Index(features, name="feature"))
    tag = {
        "fold": fold.name,
        "horizon": horizon,
        "train_rows": int(tr.sum()),
        "valid_rows": int(va.sum()),
    }
    # Past realized volatility is missing in the first minute of a session;
    # the baseline then predicts the training mean.
    base = np.where(np.isnan(baseline[va]), ytr.mean(), baseline[va])

    def record(method, pred, n_features, **extra):
        rows.append(
            {
                **tag,
                "method": method,
                "n_features": int(n_features),
                **scores(yva, pred, base),
                **extra,
            }
        )

    def predict(coef):
        return full.y_mean + full.transform(Xva) @ coef

    record("baseline_rv", base, 1)

    alpha, _ = tune_penalty("ridge", inner, *held)
    coef = fit_penalized("ridge", full, alpha)
    table["ridge_coef"] = coef
    record("ridge", predict(coef), len(features), alpha=alpha)

    alpha, _ = tune_penalty("lasso", inner, *held)
    coef = fit_penalized("lasso", full, alpha)
    table["lasso_coef"] = coef
    record("lasso", predict(coef), np.sum(coef != 0), alpha=alpha)

    best = min(
        ((tune_penalty("lasso", inner, *held, l1_ratio=r), r) for r in ENET_L1_RATIOS),
        key=lambda item: item[0][1],
    )
    (alpha, _), ratio = best
    coef = fit_penalized("lasso", full, alpha, l1_ratio=ratio)
    table["elastic_net_coef"] = coef
    record("elastic_net", predict(coef), np.sum(coef != 0), alpha=alpha, l1_ratio=ratio)

    k, curve = tune_forward(inner, *held)
    order, betas = forward_path(full.gram, full.xy)
    rank = np.empty(len(features))
    rank[order] = np.arange(1, len(features) + 1)
    table["forward_rank"] = rank
    table["forward_selected"] = rank <= k
    coef = np.zeros(len(features))
    coef[order[:k]] = betas[k - 1]
    record("forward_stepwise", predict(coef), k)

    forest = random_forest(Xtr, ytr, seed=seed, n_jobs=n_jobs)
    importance = pd.Series(forest.named_steps["model"].feature_importances_, index=features)
    table["rf_importance"] = importance
    record("random_forest", forest.predict(Xva), len(features))
    top = cumulative_top(importance)
    cols = [features.index(f) for f in top]
    reduced = random_forest(Xtr[:, cols], ytr, seed=seed, n_jobs=n_jobs)
    table["rf_top95"] = table.index.isin(top)
    record("random_forest_top95", reduced.predict(Xva[:, cols]), len(top))

    table = table.reset_index()
    table.insert(0, "horizon", horizon)
    table.insert(0, "fold", fold.name)
    return rows, table, curve


# ----- across folds ----------------------------------------------------------


def consensus(tables, groups, min_folds=3, share=0.95):
    """Recommended feature sets per horizon from the per-fold tables.

    * linear: nonzero lasso coefficient in at least `min_folds` of the folds;
    * tree: smallest set reaching `share` of the fold-averaged forest importance.
    """
    summary = (
        tables.assign(
            lasso_selected=tables.lasso_coef.ne(0),
            enet_selected=tables.elastic_net_coef.ne(0),
            abs_ridge=tables.ridge_coef.abs(),
            abs_lasso=tables.lasso_coef.abs(),
        )
        .groupby(["horizon", "feature"], sort=False)
        .agg(
            lasso_folds=("lasso_selected", "sum"),
            enet_folds=("enet_selected", "sum"),
            forward_folds=("forward_selected", "sum"),
            forward_rank=("forward_rank", "mean"),
            mean_abs_lasso=("abs_lasso", "mean"),
            mean_abs_ridge=("abs_ridge", "mean"),
            rf_importance=("rf_importance", "mean"),
        )
        .reset_index()
    )
    summary.insert(2, "group", summary.feature.map(groups))
    summary["linear_set"] = summary.lasso_folds >= min_folds
    summary["tree_set"] = False
    for _, part in summary.groupby("horizon"):
        top = cumulative_top(part.set_index("feature").rf_importance, share)
        summary.loc[part.index, "tree_set"] = part.feature.isin(top).to_numpy()
    summary["rf_rank"] = summary.groupby("horizon").rf_importance.rank(ascending=False)
    return summary


def variance_inflation(X):
    """VIF_j = 1 / (1 - R_j^2): the diagonal of the inverse correlation matrix."""
    X = X[:, np.nanstd(X, axis=0) > 0]
    return np.diag(linalg.pinvh(np.corrcoef(X, rowvar=False)))
