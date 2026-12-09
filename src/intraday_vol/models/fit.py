"""Core model fitting with purged inner validation and full-window refit."""

import numpy as np
import pandas as pd

from intraday_vol.evaluation.metrics import residual_calibration
from intraday_vol.models.boosted import make_boosted
from intraday_vol.models.linear import choose_one_se, make_linear
from intraday_vol.models.strategies import FeatureTransform


def temporal_inner(data, horizon, fraction=0.20):
    days = pd.Index(data.timestamp.dt.normalize().unique()).sort_values()
    if len(days) < 3:
        return data.iloc[:0], data.iloc[:0]
    cut = days[max(1, len(days) - max(1, int(np.ceil(len(days) * fraction))))]
    return (
        data.loc[data.timestamp + pd.Timedelta(minutes=horizon) < cut],
        data.loc[data.timestamp >= cut],
    )


def matrices(train, score, cols, strategy, kind, settings):
    prep = FeatureTransform(
        strategy,
        scale=kind != "xgboost",
        native_nan=kind == "xgboost" and settings.get("native_nan", False),
    )
    prep.fit(train[cols], train.asset)
    return prep.transform(train[cols], train.asset), prep.transform(score[cols], score.asset)


def predict(model, x, epsilon):
    p = np.maximum(np.asarray(model.predict(x), dtype=float), np.log(epsilon))
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite log forecast")
    return p


def tune_pooled(train, cols, kind, horizon, settings):
    """One pooled search per outer fold/horizon/feature mode; no outer labels."""
    tr, va = temporal_inner(train, horizon, settings["inner_fraction"])
    if len(tr) < settings["min_train_rows"] or not len(va):
        raise ValueError("Insufficient pooled inner training or validation")
    x, z = matrices(tr, va, cols, "pooled", kind, settings)
    y, target = tr.y.to_numpy(), va.y.to_numpy()
    losses = []
    if kind != "xgboost":
        candidates = settings[kind + "_alphas"]
        for alpha in candidates:
            m = make_linear(kind, alpha, len(tr)).fit(x, y)
            losses.append((target - predict(m, z, settings["epsilon"])) ** 2)
        best = choose_one_se(losses, va.timestamp.dt.date)
        return {"alpha": candidates[best]}
    candidates = settings["xgb_candidates"]
    best = None
    for params in candidates:
        m = make_boosted(params, settings["max_rounds"], settings, True)
        m.fit(x, y, eval_set=[(z, target)], verbose=False)
        p = predict(m, z, settings["epsilon"])
        score = np.mean((target - p) ** 2)
        if best is None or score < best[0]:
            best = (score, {"params": params, "rounds": int(m.best_iteration) + 1})
    return best[1]


def fit_predict(train, score, cols, strategy, kind, horizon, settings, chosen):
    """Calibration and stopping use inner rows only; final model refits all train rows."""
    tr, va = temporal_inner(train, horizon, settings["inner_fraction"])
    rounds = chosen.get("rounds")
    cal = residual_calibration([])
    if len(tr) >= settings["min_train_rows"] and len(va):
        x, z = matrices(tr, va, cols, strategy, kind, settings)
        if kind == "xgboost":
            m = make_boosted(chosen["params"], settings["max_rounds"], settings, True)
            m.fit(x, tr.y, eval_set=[(z, va.y)], verbose=False)
            rounds = int(m.best_iteration) + 1
        else:
            m = make_linear(kind, chosen["alpha"], len(tr)).fit(x, tr.y)
        cal = residual_calibration(va.y.to_numpy() - predict(m, z, settings["epsilon"]))
    x, z = matrices(train, score, cols, strategy, kind, settings)
    if kind == "xgboost":
        m = make_boosted(chosen["params"], rounds, settings)
    else:
        m = make_linear(kind, chosen["alpha"], len(train))
    m.fit(x, train.y)
    p = predict(m, z, settings["epsilon"])
    return p, cal, rounds


def strategy_predictions(train, score, cols, strategy, kind, horizon, settings, chosen):
    """Common scoring support supplied by caller. Per-asset models never share rows."""
    from intraday_vol.evaluation.metrics import variance_predictions

    result = score[["asset", "timestamp", "rv", "y"]].copy()
    result["pred"] = np.nan
    details = []
    names = sorted(score.asset.unique()) if strategy == "per_asset" else [None]
    for name in names:
        a = train if name is None else train.loc[train.asset == name]
        b = score if name is None else score.loc[score.asset == name]
        if len(a) < settings["min_train_rows"]:
            raise ValueError(f"Insufficient training rows: {name}")
        p, cal, rounds = fit_predict(a, b, cols, strategy, kind, horizon, settings, chosen)
        result.loc[b.index, "pred"] = p
        for k, v in variance_predictions(p, settings["epsilon"], cal).items():
            result.loc[b.index, "variance_" + k] = v
        details.append(
            {
                "asset": name or "__pooled__",
                "train_rows": len(a),
                "score_rows": len(b),
                "rounds": rounds,
                **cal,
            }
        )
    return result, details
