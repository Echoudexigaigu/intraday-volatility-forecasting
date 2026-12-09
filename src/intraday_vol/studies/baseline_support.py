"""How much does the baseline's fall-back to the training mean flatter the comparison? (stage 06)

    .venv/bin/python -m intraday_vol.studies.baseline_support        # after run_tracks.py run

The historical-volatility baseline has no forecast where the last H minutes have no volatility;
the protocol then uses the asset's training mean, so those rows (5, 9, 14 % at H = 5, 15, 30) are
an easy reference for the models. A fall-back row is recognised as a row whose baseline equals the
asset's most common baseline value in the fold; the share found is checked against
`baseline_coverage` of `results/models/fold-metrics.csv`. For the frozen model (XGBoost at H = 5, the
ridge + XGBoost mean at H = 15, 30) the script reports the mean fold RMSE of the baseline and of
the model, and R2 against the baseline, on all rows and on the rows where the baseline is
observed. Reads the stage 04 forecasts (`data/processed/stage04/`, development folds only).
Writes `results/extras/baseline-support.csv`.
"""

import numpy as np
import pandas as pd

from intraday_vol.config import ROOT

STAGE04 = ROOT / "data" / "processed" / "stage04"
REPORTS = ROOT / "results" / "extras"
FROZEN_COLUMN = {5: "xgboost", 15: "ensemble", 30: "ensemble"}


def fallback_rows(pred):
    """True where the baseline equals the asset's most common baseline value (training mean)."""
    base = pred.base.round(10)
    mode = base.groupby(pred.asset).transform(lambda s: s.value_counts().index[0])
    return (base == mode).to_numpy()


def score(pred, column, mask):
    y, b, m = (pred.loc[mask, c].to_numpy() for c in ("y", "base", column))
    mse_b, mse_m = np.mean((y - b) ** 2), np.mean((y - m) ** 2)
    return np.sqrt(mse_b), np.sqrt(mse_m), 1 - mse_m / mse_b


def main():
    coverage = pd.read_csv(ROOT / "results" / "models" / "fold-metrics.csv")
    coverage = coverage[coverage.model == "historical_volatility"].set_index(["horizon", "fold"])
    rows = []
    for h, column in FROZEN_COLUMN.items():
        parts = {"all rows": [], "baseline observed": [], "baseline fall-back": []}
        shares = []
        for fold in ("fold_1", "fold_2", "fold_3", "fold_4"):
            pred = pd.read_parquet(STAGE04 / f"pred_h{h}_{fold}.parquet")
            fb = fallback_rows(pred)
            shares.append(fb.mean())
            expected = 1 - coverage.loc[(h, fold), "baseline_coverage"]
            assert abs(fb.mean() - expected) < 0.005, (h, fold, fb.mean(), expected)
            parts["all rows"].append(score(pred, column, np.ones(len(pred), bool)))
            parts["baseline observed"].append(score(pred, column, ~fb))
            parts["baseline fall-back"].append(score(pred, column, fb))
        for name, vals in parts.items():
            base, model, r2 = np.mean(vals, axis=0)
            rows.append(
                {
                    "horizon": h,
                    "model": column,
                    "rows": name,
                    "fallback_share": round(float(np.mean(shares)), 3),
                    "rmse_baseline": round(base, 4),
                    "rmse_model": round(model, 4),
                    "r2_vs_baseline": round(r2, 3),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "baseline-support.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
