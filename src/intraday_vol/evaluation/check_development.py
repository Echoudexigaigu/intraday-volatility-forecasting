"""Are the development forecasts on this machine the ones the model comparison committed?

    .venv/bin/python -m intraday_vol.evaluation.check_development

The forecast files (`data/processed/stage04/pred_h{h}_{fold}.parquet`) are outside Git, so a
regenerated copy is compared with the committed table: for the baseline, the pooled ridge and the
pooled XGBoost, the scored rows and the RMSE of log RV of every horizon and fold in
`results/models/fold-metrics.csv`. Exits with an error if a row count differs or an
RMSE differs by more than 5e-4.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from intraday_vol.config import ROOT
from intraday_vol.evaluation import data as ed

TOLERANCE = 5e-4
COLUMNS = {
    "base": ("historical_volatility", "benchmark", "none"),
    "ridge": ("ridge", "pooled", "all"),
    "xgboost": ("xgboost", "pooled", "all"),
}


def main():
    theirs = pd.read_csv(ROOT / "results" / "models" / "fold-metrics.csv")
    theirs = theirs[theirs.policy == "drop"].set_index(
        ["horizon", "fold", "model", "strategy", "features"]
    )
    rows = []
    for h in ed.HORIZONS:
        for fold in ed.FOLDS:
            pred = ed.forecasts("development", h, fold)
            for column, key in COLUMNS.items():
                ref = theirs.loc[(h, fold, *key)]
                rmse = float(np.sqrt(np.mean((pred.y - pred[column]) ** 2)))
                rows.append(
                    {
                        "horizon": h,
                        "fold": fold,
                        "forecast": column,
                        "rows": len(pred),
                        "rows_committed": int(ref.n),
                        "rmse": rmse,
                        "rmse_committed": float(ref.rmse_log),
                        "difference": rmse - float(ref.rmse_log),
                    }
                )
    table = pd.DataFrame(rows)
    out = ROOT / "results" / "evaluation" / "development" / "reproduction.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.8g")
    worst = table.loc[table.difference.abs().idxmax()]
    print(
        table.groupby("forecast")
        .difference.agg(lambda d: d.abs().max())
        .rename("largest absolute RMSE difference")
        .to_string()
    )
    print("rows equal in every cell:", bool((table.rows == table.rows_committed).all()))
    print(
        f"worst cell: H = {worst.horizon}, {worst.fold}, {worst.forecast}: "
        f"{worst.rmse:.6f} here against {worst.rmse_committed:.6f} committed"
    )
    if not (table.rows == table.rows_committed).all() or abs(worst.difference) > TOLERANCE:
        sys.exit("the regenerated forecasts are not the committed ones")
    print("the regenerated forecasts match the committed numbers")


if __name__ == "__main__":
    main()
