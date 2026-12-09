"""CPU histogram boosting by default; XGBoost >= 2.0."""

from xgboost import XGBRegressor


def make_boosted(params, rounds, settings, early_stop=False):
    return XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        device=settings["device"],
        n_jobs=settings["n_jobs"],
        random_state=settings["seed"],
        n_estimators=int(rounds),
        early_stopping_rounds=settings["early_stopping_rounds"] if early_stop else None,
        **params,
    )
