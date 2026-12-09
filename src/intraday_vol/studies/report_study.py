"""Stage 02 tables, figures and frozen files, from the CSVs that run_study.py wrote.

.venv/bin/python -m intraday_vol.studies.report_study policy   # D-017: choose the policy
.venv/bin/python -m intraday_vol.studies.report_study select  # D-016, tables, figures, frozen files
.venv/bin/python -m intraday_vol.studies.report_study tables | inflation | quotes
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import pandas as pd

from intraday_vol.config import ROOT
from intraday_vol.studies import model_study as ms
from intraday_vol.studies.run_study import collect

OUT = ROOT / "validation_part" / "reports"
FROZEN = ROOT / "validation_part" / "frozen"
HORIZONS = [5, 15, 30]


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def stage_policy():
    probe = collect("policy")
    choice, mean, tied = ms.choose_policy(probe)
    table = (
        probe.groupby("policy")
        .agg(
            rmse_log_reference=("rmse_log_reference", "mean"),
            rmse_log_reference_sd=("rmse_log_reference", "std"),
            qlike_direct=("qlike_direct", "mean"),
            n_cells=("fold", "size"),
        )
        .reindex(list(ms.POLICIES))
    )
    table["tied_with_best"] = table.index.isin(tied)
    table.round(6).to_csv(OUT / "02-policy.csv")
    (OUT / "02-policy-choice.json").write_text(
        json.dumps(
            {
                "policy": choice,
                "zero_rv": ms.POLICIES[choice].zero_rv,
                "epsilon": ms.POLICIES[choice].epsilon,
                "tied": tied,
                "rule": "D-017",
                "code_commit": git("rev-parse", "HEAD"),
            },
            indent=2,
        )
        + "\n"
    )
    print(table.round(5).to_string())
    print("chosen", choice, "tied", tied)


def stage02_spec(frozen):
    """The stage 02 choice of a frozen file: its own spec, or the one stage 04 replaced (D-025).

    The stage 02 tables and the quote comparison read the stage 02 grid, which holds no ensemble.
    """
    return frozen.get("replaces", frozen)["spec"]


def stage_select():
    grid = collect("grid")
    grid.to_csv(OUT / "02-fold-metrics.csv", index=False)
    FROZEN.mkdir(exist_ok=True)
    policy = json.loads((OUT / "02-policy-choice.json").read_text())
    ranking = []
    for h in HORIZONS:
        part = grid[(grid.horizon == h) & grid.features.isin(["nested", "all", "none"])]
        table, chosen = ms.apply_selection_rule(part)
        ranking.append(table.assign(horizon=h))
        indexed = table.set_index(["model", "strategy", "features"])
        gate = chosen != ms.BASELINE
        # with no eligible model the frozen choice is the baseline; the quote comparison still
        # needs a model, so it runs on the best-scoring one and says so
        key = chosen if gate else indexed.drop(ms.BASELINE).mean_rmse.idxmin()
        spec = {"model": key[0], "strategy": key[1], "features": key[2]}
        row = indexed.loc[key]
        frozen = {
            "horizon": h,
            "choice": "model" if gate else "historical_volatility",
            "spec": spec,
            "policy": policy["policy"],
            "zero_rv": policy["zero_rv"],
            "epsilon": policy["epsilon"],
            "mean_fold_rmse_log": float(row.mean_rmse),
            "rule": "D-016",
            "selection_code_commit": git("rev-parse", "HEAD"),
            "settings_file": "configs/modeling.yaml",
            "settings_sha256": hashlib.sha256(
                (ROOT / "configs/modeling.yaml").read_bytes()
            ).hexdigest(),
            "build_id": json.loads((ROOT / "data/processed/CURRENT.json").read_text())["build_id"],
        }
        path = FROZEN / f"h{h}.json"
        if path.exists() and "replaces" in json.loads(path.read_text()):
            print(
                h,
                "kept: replaced in stage 04 (D-025), not overwritten; stage 02 would freeze",
                spec,
            )  # rerunning stage 02 must not revert a later decision
            continue
        path.write_text(json.dumps(frozen, indent=2) + "\n")
        print(h, "frozen", frozen["choice"], spec, round(float(row.mean_rmse), 5))
    pd.concat(ranking).to_csv(OUT / "02-ranking.csv", index=False)


COLORS = {
    "ridge": "#257de0",
    "lasso": "#f47230",
    "xgboost": "#00b894",
    "historical_volatility": "#666666",
}  # reference palette slots 1 to 3, text-secondary
METRICS = [
    ("rmse_log", "RMSE (log RV)"),
    ("mae_log", "MAE (log RV)"),
    ("r2_vs_base", "R2 vs baseline"),
    ("qlike_direct", "QLIKE"),
    ("spearman", "Rank correlation"),
]


def markdown(frame):
    head = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def label(r):
    if r.model == "historical_volatility":
        return "historical volatility"
    feats = {"nested": "selected", "all": "all features"}[r.features]
    return f"{r.model}, {r.strategy}, {feats}"


def stage_tables():
    """Per horizon: one table of per-fold metrics (mean and spread) and one figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = pd.read_csv(OUT / "02-fold-metrics.csv")
    grid = grid[grid.features.isin(["nested", "all", "none"])]
    for h in HORIZONS:
        part = grid[grid.horizon == h]
        frozen = json.loads((FROZEN / f"h{h}.json").read_text())
        spec = stage02_spec(frozen)
        keys = ["model", "strategy", "features"]
        mean = part.groupby(keys).rmse_log.mean()
        shown = [ms.BASELINE]
        if frozen["choice"] == "model":
            shown.append((spec["model"], spec["strategy"], spec["features"]))
        for kind in ms.MODELS:  # best of each model family, for context
            best = mean[mean.index.get_level_values(0) == kind].idxmin()
            if best not in shown:
                shown.append(best)
        lines, rows = [], []
        for key in shown:
            sub = part.set_index(keys).loc[key].sort_values("fold")
            tag = (
                "**frozen** "
                if key == (spec["model"], spec["strategy"], spec["features"])
                and frozen["choice"] == "model"
                else ""
            )
            name = tag + label(pd.Series(dict(zip(keys, key, strict=False))))
            for metric, title in METRICS:
                v = sub[metric].to_numpy()
                rows.append(
                    dict(
                        horizon=h,
                        config=name,
                        metric=title,
                        **{f"fold_{i}": x for i, x in enumerate(v, start=1)},
                        mean=v.mean(),
                        sd=v.std(ddof=1),
                    )
                )
        table = pd.DataFrame(rows)
        table.round(5).to_csv(OUT / f"02-table-h{h}.csv", index=False)
        lines.append(
            f"H = {h}: per-fold metrics, folds 1 to 4 (March to June); sd = spread "
            "across folds. Frozen choice: "
            + (
                label(pd.Series({**spec, "model": spec["model"]}))
                if frozen["choice"] == "model"
                else "the historical-volatility baseline"
            )
            + "\n"
        )
        lines.append(markdown(table.round(4)))
        (OUT / f"02-table-h{h}.md").write_text("\n".join(lines) + "\n")

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
        for key in shown:
            sub = part.set_index(keys).loc[key].sort_values("fold")
            color = COLORS[key[0]]
            chosen = frozen["choice"] == "model" and key == (
                spec["model"],
                spec["strategy"],
                spec["features"],
            )
            for ax, metric in zip(axes, ["rmse_log", "r2_vs_base"], strict=False):
                if metric == "r2_vs_base" and key[0] == "historical_volatility":
                    continue
                ax.plot(
                    range(1, 5),
                    sub[metric],
                    color=color,
                    lw=2.5 if chosen else 1.5,
                    ls="--" if key[0] == "historical_volatility" else "-",
                    marker="o" if chosen else None,
                    ms=5,
                    label=label(pd.Series(dict(zip(keys, key, strict=False))))
                    + (" (frozen)" if chosen else ""),
                )
        for ax, title in zip(
            axes,
            ["RMSE on log RV (lower is better)", "R2 against the baseline (higher is better)"],
            strict=False,
        ):
            ax.set_title(title, fontsize=10, loc="left")
            ax.set_xticks(range(1, 5), ["Mar", "Apr", "May", "Jun"])
            ax.set_xlabel("scored month (fold 1 to 4)")
            ax.grid(axis="y", color="#efefef", lw=1)
            ax.spines[["top", "right"]].set_visible(False)
        axes[1].axhline(0, color="#666666", lw=0.8)
        axes[0].legend(fontsize=7, frameon=False, loc="best")
        fig.suptitle(
            f"H = {h} minutes: per-fold accuracy, expanding window, development folds",
            fontsize=11,
            x=0.01,
            ha="left",
        )
        fig.tight_layout()
        fig.savefig(OUT / f"02-fig-h{h}.png", dpi=150)
        plt.close(fig)
        print("wrote tables and figure for", h)


def stage_inflation():
    """Consensus selection (uses all four folds) against nested selection, pooled strategy."""
    grid = pd.read_csv(OUT / "02-fold-metrics.csv")
    part = grid[(grid.strategy == "pooled") & grid.features.isin(["nested", "consensus"])]
    wide = part.pivot_table(
        index=["horizon", "model", "fold"],
        columns="features",
        values=["rmse_log", "r2_vs_base", "qlike_direct"],
    )
    wide.columns = [f"{m}_{f}" for m, f in wide.columns]
    wide = wide.reset_index()
    wide["rmse_inflation"] = wide.rmse_log_nested - wide.rmse_log_consensus
    wide["rmse_inflation_pct"] = 100 * wide.rmse_inflation / wide.rmse_log_nested
    wide["r2_inflation"] = wide.r2_vs_base_consensus - wide.r2_vs_base_nested
    # labels of the scored month were inside the training window of the later selection fits
    wide["selection_fits_that_saw_the_month"] = wide.fold.map(
        {"fold_1": 3, "fold_2": 2, "fold_3": 1, "fold_4": 0}
    )
    wide.round(5).to_csv(OUT / "02-inflation.csv", index=False)
    summary = wide.groupby(["horizon", "model"]).agg(
        rmse_nested=("rmse_log_nested", "mean"),
        rmse_consensus=("rmse_log_consensus", "mean"),
        rmse_inflation=("rmse_inflation", "mean"),
        rmse_inflation_pct=("rmse_inflation_pct", "mean"),
        r2_nested=("r2_vs_base_nested", "mean"),
        r2_consensus=("r2_vs_base_consensus", "mean"),
        r2_inflation=("r2_inflation", "mean"),
        folds_inflated=("rmse_inflation", lambda x: int((x > 0).sum())),
    )
    summary.round(5).to_csv(OUT / "02-inflation-summary.csv")
    print(summary.round(4).to_string())


def stage_quotes():
    """The frozen configuration with and without the quote-derived features."""
    grid = pd.read_csv(OUT / "02-fold-metrics.csv")
    quotes = collect("quotes")
    rows = []
    for h in HORIZONS:
        spec = stage02_spec(json.loads((FROZEN / f"h{h}.json").read_text()))
        both = grid[
            (grid.horizon == h)
            & (grid.model == spec["model"])
            & (grid.strategy == spec["strategy"])
            & (grid.features == spec["features"])
        ]
        trade = quotes[quotes.horizon == h]
        for fold in sorted(both.fold.unique()):
            a, b = both[both.fold == fold].iloc[0], trade[trade.fold == fold].iloc[0]
            rows.append(
                dict(
                    horizon=h,
                    fold=fold,
                    **spec,
                    rmse_trade_plus_quote=a.rmse_log,
                    rmse_trade_only=b.rmse_log,
                    r2_trade_plus_quote=a.r2_vs_base,
                    r2_trade_only=b.r2_vs_base,
                    qlike_trade_plus_quote=a.qlike_direct,
                    qlike_trade_only=b.qlike_direct,
                    n_features_trade_plus_quote=a.n_features,
                    n_features_trade_only=b.n_features,
                )
            )
    table = pd.DataFrame(rows)
    table["rmse_cost_of_dropping_quotes"] = table.rmse_trade_only - table.rmse_trade_plus_quote
    table.round(5).to_csv(OUT / "02-quotes.csv", index=False)
    summary = table.groupby("horizon").agg(
        rmse_trade_plus_quote=("rmse_trade_plus_quote", "mean"),
        rmse_trade_only=("rmse_trade_only", "mean"),
        cost=("rmse_cost_of_dropping_quotes", "mean"),
        cost_sd=("rmse_cost_of_dropping_quotes", "std"),
        folds_quotes_help=("rmse_cost_of_dropping_quotes", lambda x: (x > 0).sum()),
    )
    summary.round(5).to_csv(OUT / "02-quotes-summary.csv")
    print(summary.round(5).to_string())


if __name__ == "__main__":
    {
        "policy": stage_policy,
        "select": stage_select,
        "tables": stage_tables,
        "inflation": stage_inflation,
        "quotes": stage_quotes,
    }[sys.argv[1]]()
