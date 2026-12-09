"""Identical scoring support, dual benchmark R2 and zero-safe QLIKE."""

import numpy as np
from scipy.stats import spearmanr


def rv_from_log(y, epsilon):
    return np.maximum(np.exp(np.asarray(y, dtype=float)) - epsilon, 0.0)


def variance_floor(rv, quantile=0.01):
    positive = np.asarray(rv, dtype=float)
    positive = positive[np.isfinite(positive) & (positive > 0)]
    if not len(positive):
        raise ValueError("No positive training RV for variance floor")
    return float(np.quantile(positive**2, quantile))


def residual_calibration(residual):
    e = np.asarray(residual, dtype=float)
    if not len(e):
        return {"s2": 0.0, "s1": 1.0, "smear2": 1.0, "n_calibration": 0}
    return {
        "s2": float(np.var(e)),
        "s1": float(np.exp(e).mean()),
        "smear2": float(np.exp(2 * e).mean()),
        "n_calibration": len(e),
    }


def variance_predictions(y, epsilon, cal):
    y = np.asarray(y, dtype=float)
    a = np.exp(y)
    s2 = cal["s2"]
    return {
        "direct": rv_from_log(y, epsilon) ** 2,
        "gaussian": a * a * np.exp(2 * s2) - 2 * epsilon * a * np.exp(s2 / 2) + epsilon**2,
        "smearing": a * a * cal["smear2"] - 2 * epsilon * a * cal["s1"] + epsilon**2,
    }


def regression_metrics(
    rv, pred, base, mean, epsilon, floor, variances=None, reference_epsilon=1e-6
):
    rv, pred, base, mean = map(lambda x: np.asarray(x, dtype=float), (rv, pred, base, mean))
    if not len(rv) or not all(np.isfinite(x).all() for x in (rv, pred, base, mean)):
        raise ValueError("Scoring requires finite predictions on a common nonempty support")
    y = np.log(rv + epsilon)
    est = rv_from_log(pred, epsilon)
    mse = np.mean((y - pred) ** 2)

    def r2(b):
        den = np.mean((y - b) ** 2)
        return 1 - mse / den if den > 0 else np.nan

    result = dict(
        n=len(rv),
        rmse_log=np.sqrt(mse),
        mae_log=np.mean(abs(y - pred)),
        mae_rv=np.mean(abs(rv - est)),
        rmse_rv=np.sqrt(np.mean((rv - est) ** 2)),
        rmse_log_reference=np.sqrt(
            np.mean((np.log(rv + reference_epsilon) - np.log(est + reference_epsilon)) ** 2)
        ),
        r2_vs_base=r2(base),
        r2_oos=r2(mean),
        spearman=float(spearmanr(rv, est).statistic)
        if len(rv) > 1 and np.ptp(rv) > 0 and np.ptp(est) > 0
        else np.nan,
    )
    if variances is None:
        variances = {"direct": est**2}
    for name, v in variances.items():
        v = np.asarray(v, dtype=float)
        if not np.isfinite(v).all():
            raise ValueError("Nonfinite variance forecast")
        clipped = np.maximum(v, floor)
        result["qlike_" + name] = np.mean(np.log(clipped) + rv**2 / clipped)
        result["clip_rate_" + name] = np.mean(v < floor)
    return result
