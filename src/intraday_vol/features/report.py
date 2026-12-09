"""Markdown tables of the feature-selection results, written from the CSV files.

    .venv/bin/python -m intraday_vol.features.report

Writes `results/feature_selection/tables.md`. The tables in `docs/stages/04-features.md` are
pasted from it, so no number of that document is typed by hand.
"""

import pandas as pd

from intraday_vol.config import ROOT

OUT = ROOT / "results" / "feature_selection"
HORIZONS = [5, 15, 30]
METHODS = [
    ("baseline_rv", "Baseline (past RV)"),
    ("ridge", "Ridge, all features"),
    ("lasso", "Lasso"),
    ("elastic_net", "Elastic net"),
    ("forward_stepwise", "Forward stepwise"),
    ("random_forest", "Random forest, all features"),
    ("random_forest_top95", "Random forest, top 95%"),
]


def window_table(path=OUT / "window_experiment.csv"):
    """Mean validation RMSE per window set: ridge / random forest at each horizon, and the mean."""
    w = pd.read_csv(path)
    mean = w.groupby(["windows", "method", "horizon"], sort=False).rmse.mean().unstack()
    lines = [
        "| Rolling windows (long window of the ratios) | H = 5 ridge / RF | "
        "H = 15 ridge / RF | H = 30 ridge / RF | Mean |",
        "|---|---|---|---|---|",
    ]
    for name in w.windows.drop_duplicates():
        cells = [
            f"{mean.loc[(name, 'ridge'), h]:.4f} / {mean.loc[(name, 'random_forest'), h]:.4f}"
            for h in HORIZONS
        ]
        lines.append(
            f"| {name} | " + " | ".join(cells) + f" | {mean.loc[name].to_numpy().mean():.4f} |"
        )
    return "\n".join(lines)


def accuracy_table(path=OUT / "fold_metrics.csv"):
    """Features kept, RMSE on log RV and R2 against the baseline, mean over the four folds."""
    m = pd.read_csv(path)
    mean = m.groupby(["method", "horizon"])[["n_features", "rmse", "r2_vs_baseline"]].mean()
    lines = [
        "| Method | H = 5: features / RMSE / R² vs baseline | H = 15 | H = 30 |",
        "|---|---|---|---|",
    ]
    for key, label in METHODS:
        cells = []
        for h in HORIZONS:
            r = mean.loc[(key, h)]
            cells.append(f"{r.n_features:.0f} / {r.rmse:.3f} / {r.r2_vs_baseline:.3f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def sets_table(path=OUT / "feature_summary.csv"):
    """Size of the linear and tree sets by feature group and horizon."""
    s = pd.read_csv(path)
    groups = s.drop_duplicates("feature").group.value_counts()
    lines = [
        "| Group (built) | Linear set H = 5 / 15 / 30 | Tree set H = 5 / 15 / 30 |",
        "|---|---|---|",
    ]
    for group in ["price", "activity", "liquidity", "calendar", "cross_asset"]:
        part = s[s.group == group]
        lin = [int(part[part.horizon == h].linear_set.sum()) for h in HORIZONS]
        tree = [int(part[part.horizon == h].tree_set.sum()) for h in HORIZONS]
        lines.append(
            f"| {group} ({groups[group]}) | {' / '.join(map(str, lin))} | "
            f"{' / '.join(map(str, tree))} |"
        )
    lin = [int(s[s.horizon == h].linear_set.sum()) for h in HORIZONS]
    tree = [int(s[s.horizon == h].tree_set.sum()) for h in HORIZONS]
    lines.append(
        f"| **total ({s.feature.nunique()})** | **{' / '.join(map(str, lin))}** | "
        f"**{' / '.join(map(str, tree))}** |"
    )
    return "\n".join(lines)


def main():
    text = "\n\n".join(
        [
            "### Rolling-window size\n\n" + window_table(),
            "### Accuracy of each selection method\n\n" + accuracy_table(),
            "### Recommended feature sets\n\n" + sets_table(),
        ]
    )
    (OUT / "tables.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
