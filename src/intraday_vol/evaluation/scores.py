"""The measures of `intraday_project.pdf` section 7, as pure functions on arrays.

Regression (log realized volatility): mean absolute error, root mean squared error, R2 against the
historical-volatility baseline, QLIKE, rank correlation. Classification (is the realized
volatility in its top decile): precision-recall area, recall at a fixed alert rate, calibration.

Nothing here reads a file or fits a model, so every function is tested on cases with a known
answer (tests/test_evaluation.py). The regression scale and the variance floor are the team's
(`intraday_vol.evaluation.metrics`): y = log(RV + epsilon), variance forecast =
(exp(prediction) - epsilon)^2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

MIN_GROUP_ROWS = 30  # a rank correlation on fewer rows is not reported


# ----- regression ----------------------------------------------------------------------------


def rv_from_log(pred, epsilon):
    """Realized-volatility forecast from a log forecast (as `evaluation.metrics.rv_from_log`)."""
    return np.maximum(np.exp(np.asarray(pred, dtype=float)) - epsilon, 0.0)


def qlike(rv, variance, floor):
    """Mean of log(h) + RV^2 / h, with the variance forecast h floored (Patton 2011).

    Lower is better. The value itself has no natural zero (it depends on the level of the
    volatility), so `qlike_excess` is the one to read.
    """
    rv = np.asarray(rv, dtype=float)
    h = np.maximum(np.asarray(variance, dtype=float), floor)
    return float(np.mean(np.log(h) + rv**2 / h))


def qlike_excess(rv, variance, floor):
    """QLIKE above that of a perfect forecast (h = realized variance, same floor).

    Always >= 0 and 0 for a perfect forecast; where RV^2 is above the floor it equals the usual
    normalised form RV^2/h - log(RV^2/h) - 1. A forecast that is too low costs more than one that
    is too high by the same factor.
    """
    rv = np.asarray(rv, dtype=float)
    oracle = np.maximum(rv**2, floor)
    return qlike(rv, variance, floor) - qlike(rv, oracle, floor)


def spearman(a, b):
    """Spearman rank correlation; NaN when it is not defined (constant input, too few rows)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < MIN_GROUP_ROWS or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def spearman_within(groups, a, b):
    """Mean over the groups (assets) of the rank correlation inside each group.

    Pooled over assets, a rank correlation is flattered by level differences between assets (a
    forecast that only knows which asset is the volatile one already ranks well). Inside an asset
    only the timing counts.
    """
    frame = pd.DataFrame(
        {"g": np.asarray(groups), "a": np.asarray(a, dtype=float), "b": np.asarray(b, dtype=float)}
    )
    values = [spearman(part.a, part.b) for _, part in frame.groupby("g", observed=True)]
    values = [v for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else np.nan


def regression_scores(rv, y, pred, base, base_observed, asset, epsilon, floor):
    """Every regression measure of section 7 for one forecast on one set of rows.

    rv: realized volatility; y = log(rv + epsilon); pred, base: log forecasts of the model and of
    the historical-volatility baseline; base_observed: False where the baseline had no past
    window and fell back to the asset's training mean; asset: the asset of each row.
    """
    rv, y, pred, base = (np.asarray(x, dtype=float) for x in (rv, y, pred, base))
    observed = np.asarray(base_observed, dtype=bool)
    if not len(rv):
        raise ValueError("no rows to score")
    if not all(np.isfinite(x).all() for x in (rv, y, pred, base)):
        raise ValueError("scoring needs finite values on every row")
    err, err_base = y - pred, y - base
    mse, mse_base = np.mean(err**2), np.mean(err_base**2)
    est, est_base = rv_from_log(pred, epsilon), rv_from_log(base, epsilon)
    var, var_base = est**2, est_base**2
    out = {
        "n": len(rv),
        "mae_log": float(np.mean(np.abs(err))),
        "rmse_log": float(np.sqrt(mse)),
        "mae_rv": float(np.mean(np.abs(rv - est))),
        "bias_log": float(np.mean(pred - y)),
        "r2_vs_base": float(1 - mse / mse_base) if mse_base > 0 else np.nan,
        "qlike": qlike(rv, var, floor),
        "qlike_excess": qlike_excess(rv, var, floor),
        "variance_ratio": float(np.mean(rv**2 / np.maximum(var, floor))),
        "spearman": spearman(rv, est),
        "spearman_within_asset": spearman_within(asset, rv, est),
        "base_mae_log": float(np.mean(np.abs(err_base))),
        "base_rmse_log": float(np.sqrt(mse_base)),
        "base_qlike_excess": qlike_excess(rv, var_base, floor),
        "base_spearman": spearman(rv, est_base),
        "base_spearman_within_asset": spearman_within(asset, rv, est_base),
        "base_observed_share": float(observed.mean()),
    }
    if observed.any():
        den = np.mean(err_base[observed] ** 2)
        out["r2_vs_base_observed"] = (
            float(1 - np.mean(err[observed] ** 2) / den) if den > 0 else np.nan
        )
    else:
        out["r2_vs_base_observed"] = np.nan
    return out


# ----- classification ------------------------------------------------------------------------


def pr_auc(label, score):
    """Area under the precision-recall curve (average precision). A score that carries no
    information gets the share of positives, so read it against `prevalence`."""
    label = np.asarray(label, dtype=int)
    if label.min() == label.max():
        return np.nan
    return float(average_precision_score(label, np.asarray(score, dtype=float)))


def roc_auc(label, score):
    label = np.asarray(label, dtype=int)
    if label.min() == label.max():
        return np.nan
    return float(roc_auc_score(label, np.asarray(score, dtype=float)))


def alerts(score, rate):
    """True for the `rate` share of rows with the highest score (ties broken by row order)."""
    score = np.asarray(score, dtype=float)
    k = int(np.ceil(rate * len(score)))
    flagged = np.zeros(len(score), dtype=bool)
    if k:
        flagged[np.argsort(-score, kind="stable")[:k]] = True
    return flagged


def recall_at_alert_rate(label, score, rate=0.10):
    """Recall and precision when the `rate` share of intervals with the highest score is flagged.

    A fixed alert budget makes models comparable: recall at "probability >= 0.5" is close to
    zero for any model when one interval in ten is positive.
    """
    label = np.asarray(label, dtype=bool)
    flagged = alerts(score, rate)
    hits = (flagged & label).sum()
    return {
        "recall": float(hits / label.sum()) if label.any() else np.nan,
        "precision": float(hits / flagged.sum()) if flagged.any() else np.nan,
    }


def brier(label, prob):
    return float(np.mean((np.asarray(prob, dtype=float) - np.asarray(label, dtype=float)) ** 2))


def brier_skill(label, prob, reference):
    """1 - Brier / Brier of the constant forecast `reference` (the training base rate)."""
    label = np.asarray(label, dtype=float)
    ref = np.mean((reference - label) ** 2)
    return float(1 - brier(label, prob) / ref) if ref > 0 else np.nan


def reliability_table(label, prob, bins=10):
    """Equal-count bins of the forecast probability: mean forecast against observed frequency."""
    frame = pd.DataFrame(
        {"label": np.asarray(label, dtype=float), "prob": np.asarray(prob, dtype=float)}
    )
    order = frame.prob.rank(method="first")
    frame["bin"] = pd.qcut(order, min(bins, len(frame)), labels=False)
    grouped = frame.groupby("bin")
    return pd.DataFrame(
        {
            "n": grouped.size(),
            "mean_forecast": grouped.prob.mean(),
            "observed_rate": grouped.label.mean(),
        }
    ).reset_index()


def expected_calibration_error(label, prob, bins=10):
    """Mean distance between forecast and observed frequency over the reliability bins."""
    table = reliability_table(label, prob, bins)
    return float(
        (table.n * (table.mean_forecast - table.observed_rate).abs()).sum() / table.n.sum()
    )


def calibration_line(label, prob, clip=1e-6):
    """Intercept and slope of a logistic regression of the outcome on the forecast's log-odds.

    A calibrated forecast has intercept 0 and slope 1; a slope below 1 means the probabilities
    are too extreme.
    """
    label = np.asarray(label, dtype=int)
    if label.min() == label.max():
        return {"intercept": np.nan, "slope": np.nan}
    p = np.clip(np.asarray(prob, dtype=float), clip, 1 - clip)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    if np.ptp(logit) == 0:
        return {"intercept": np.nan, "slope": np.nan}
    model = LogisticRegression(C=1e6, max_iter=1000).fit(logit, label)
    return {"intercept": float(model.intercept_[0]), "slope": float(model.coef_[0, 0])}


def classification_scores(label, score, prob=None, extreme=None, rate=0.10, reference=0.10):
    """The classification measures of section 7 for one score on one set of rows.

    label: 1 where the realized volatility is above its asset's training 90th percentile;
    score: any number that is higher for more worrying intervals (ranking measures);
    prob: a probability, if the model gives one (calibration measures);
    extreme: 1 where the realized volatility is above its asset's training 99th percentile.
    """
    label = np.asarray(label, dtype=int)
    at = recall_at_alert_rate(label, score, rate)
    out = {
        "n": len(label),
        "positives": int(label.sum()),
        "prevalence": float(label.mean()),
        "pr_auc": pr_auc(label, score),
        "roc_auc": roc_auc(label, score),
        "recall_at_alert_rate": at["recall"],
        "precision_at_alert_rate": at["precision"],
    }
    out["pr_auc_lift"] = out["pr_auc"] / out["prevalence"] if out["prevalence"] > 0 else np.nan
    if extreme is not None:
        extreme = np.asarray(extreme, dtype=bool)
        flagged = alerts(score, rate)
        out["extreme_positives"] = int(extreme.sum())
        out["recall_extreme_at_alert_rate"] = (
            float((flagged & extreme).sum() / extreme.sum()) if extreme.any() else np.nan
        )
    if prob is not None:
        line = calibration_line(label, prob)
        out.update(
            {
                "brier": brier(label, prob),
                "brier_skill": brier_skill(label, prob, reference),
                "ece": expected_calibration_error(label, prob),
                "mean_forecast": float(np.mean(prob)),
                "calibration_intercept": line["intercept"],
                "calibration_slope": line["slope"],
            }
        )
    return out
