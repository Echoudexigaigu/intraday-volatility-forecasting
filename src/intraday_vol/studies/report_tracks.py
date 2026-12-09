"""Stage 04 report: tables, figures and tests of the four extra tracks.

    .venv/bin/python -m intraday_vol.studies.report_tracks

Reads what run_tracks.py wrote (data/processed/stage04/) and the stage 02 fold metrics. Writes
`reports/04-*.csv`, `04-*.md` and `04-fig-*.png`, and prints the numbers quoted in
`reports/04-extra-tracks.md`. Nothing is fitted here except the day-block bootstrap draws.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

from intraday_vol.config import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from intraday_vol.data.ingest import active_build
from intraday_vol.evaluation.significance import paired_day_bootstrap
from intraday_vol.features.build import feature_dir
from intraday_vol.studies import model_study as ms
from intraday_vol.studies import tracks

OUT = ROOT / "validation_part" / "reports"
HORIZONS, FOLDS = [5, 15, 30], ["fold_1", "fold_2", "fold_3", "fold_4"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
FAMILY_COLOR = {"trade": BLUE, "quote": ORANGE, "calendar": AQUA, "cross_asset": YELLOW}
LABEL = {
    "historical_volatility": "historical volatility (baseline)",
    "har": "HAR-RV, pooled",
    "har_asset": "HAR-RV, per asset",
    "har_team": "HAR-RV, team's rv_k (sensitivity)",
    "ridge": "ridge, pooled, all features",
    "xgboost": "XGBoost, pooled, all (stage 02 choice)",
    "ensemble": "ensemble: mean of ridge and XGBoost",
}
FORECAST = {"historical_volatility": "base"}  # column of the prediction table


def style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def md(frame, path, floatfmt=4):
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in frame.iterrows():
        cells = [
            f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v) for v in row
        ]
        lines.append("| " + " | ".join(cells) + " |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def load():
    pred_files = sorted(tracks.WORK.glob("pred_h*_fold_*.parquet"))
    metric_files = sorted(tracks.WORK.glob("metrics_h*_fold_*.csv"))
    preds = pd.concat([pd.read_parquet(p) for p in pred_files], ignore_index=True)
    metrics = pd.concat([pd.read_csv(p) for p in metric_files], ignore_index=True)
    if preds.groupby("horizon").fold.nunique().ne(4).any():
        raise SystemExit("run_tracks.py has not finished: every horizon needs four folds")
    return preds, metrics


def rmse(frame, column):
    return float(np.sqrt(np.mean((frame.y - frame[column]) ** 2)))


# ----- reproduction of stage 02 ------------------------------------------------------------


def reproduction(metrics):
    old = pd.read_csv(OUT / "02-fold-metrics.csv")
    old = old[(old.policy == "drop") & old.pool.isin(["all", "none"])]
    keys = [
        ("xgboost", "pooled", "all"),
        ("ridge", "pooled", "all"),
        ("historical_volatility", "benchmark", "none"),
    ]
    rows = []
    for model, strategy, features in keys:
        a = old[(old.model == model) & (old.strategy == strategy) & (old.features == features)]
        b = metrics[
            (metrics.model == model)
            & (metrics.strategy == strategy)
            & (metrics.features == features)
        ]
        m = a.merge(b, on=["horizon", "fold"], suffixes=("_02", "_04"))
        rows.append(
            {
                "model": model,
                "cells": len(m),
                "max_abs_diff_rmse": float((m.rmse_log_02 - m.rmse_log_04).abs().max()),
                "same_rows": bool((m.n_02 == m.n_04).all()),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "04-reproduction.csv", index=False)
    return table


# ----- tracks 1 and 2 -----------------------------------------------------------------------

MODELS = [
    ("historical_volatility", "benchmark", "none"),
    ("har", "pooled", "fixed"),
    ("har", "per_asset", "fixed"),
    ("har_team_windows", "pooled", "fixed"),
    ("ridge", "pooled", "all"),
    ("xgboost", "pooled", "all"),
    ("ensemble", "pooled", "all"),
]
NAME = {
    ("historical_volatility", "benchmark", "none"): "historical_volatility",
    ("har", "pooled", "fixed"): "har",
    ("har", "per_asset", "fixed"): "har_asset",
    ("har_team_windows", "pooled", "fixed"): "har_team",
    ("ridge", "pooled", "all"): "ridge",
    ("xgboost", "pooled", "all"): "xgboost",
    ("ensemble", "pooled", "all"): "ensemble",
}


def model_table(metrics):
    rows = []
    for h in HORIZONS:
        base = (
            metrics[(metrics.horizon == h) & (metrics.model == "historical_volatility")]
            .set_index("fold")
            .rmse_log
        )
        for key in MODELS:
            m = (
                metrics[
                    (metrics.horizon == h)
                    & (metrics.model == key[0])
                    & (metrics.strategy == key[1])
                    & (metrics.features == key[2])
                ]
                .set_index("fold")
                .loc[FOLDS]
            )
            rows.append(
                {
                    "horizon": h,
                    "model": LABEL[NAME[key]],
                    **{f: m.rmse_log[f] for f in FOLDS},
                    "mean": m.rmse_log.mean(),
                    "below_baseline": int((m.rmse_log < base.loc[FOLDS]).sum()),
                    "r2_vs_baseline": m.r2_vs_base.mean(),
                    "qlike": m.qlike_direct.mean(),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "04-track1-2-models.csv", index=False)
    for h in HORIZONS:
        md(table[table.horizon == h].drop(columns="horizon"), OUT / f"04-table-h{h}.md")
    return table


def ensemble_table(metrics):
    rows = []
    for h in HORIZONS:
        pooled = metrics[
            (metrics.horizon == h) & (metrics.strategy == "pooled") & (metrics.features == "all")
        ]
        e, x, r = (
            pooled[pooled.model == m].set_index("fold").rmse_log.loc[FOLDS]
            for m in ("ensemble", "xgboost", "ridge")
        )
        for name, other in (("XGBoost", x), ("ridge", r)):
            d = e - other
            rows.append(
                {
                    "horizon": h,
                    "ensemble_vs": name,
                    "mean_rmse_difference": d.mean(),
                    "relative_percent": 100 * d.mean() / other.mean(),
                    "folds_ensemble_better": int((d < 0).sum()),
                    "one_se": d.std(ddof=1) / 2,
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "04-track2-ensemble.csv", index=False)
    return table


def selection(metrics):
    old = pd.read_csv(OUT / "02-fold-metrics.csv")
    old = old[
        (old.policy == "drop") & (old.features != "consensus") & old.pool.isin(["all", "none"])
    ]
    key = ["horizon", "fold", "model", "strategy", "features", "rmse_log"]
    new = metrics[metrics.model.isin(["har", "ensemble"])][key]
    rows, chosen = [], {}
    for h in HORIZONS:
        for label, frame in (
            ("stage 02 candidates", old[old.horizon == h][key]),
            (
                "with HAR and ensemble",
                pd.concat([old[old.horizon == h][key], new[new.horizon == h]]),
            ),
        ):
            table, pick = ms.apply_selection_rule(frame)
            chosen[(h, label)] = pick
            ranked = table[table.eligible].sort_values("mean_rmse").head(6)
            for _, r in ranked.iterrows():
                rows.append(
                    {
                        "horizon": h,
                        "candidate_set": label,
                        "model": r.model,
                        "strategy": r.strategy,
                        "features": r.features,
                        "mean_rmse": r.mean_rmse,
                        "folds_below_baseline": r.folds_below_baseline,
                        "tied_with_best": bool(r.tied_with_best),
                        "chosen": bool(r.chosen),
                    }
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "04-selection.csv", index=False)
    return table, chosen


# ----- track 3 ---------------------------------------------------------------------------------


def significance(preds):
    rows = []
    others = [
        ("har", "HAR-RV, pooled", True),
        ("historical_volatility", "historical baseline", True),
        ("ensemble", "ridge + XGBoost ensemble", True),
    ]
    extra = [
        ("har_asset", "HAR-RV, per asset", False),
        ("ridge", "ridge, pooled", False),
        ("har_team", "HAR-RV, team's rv_k (sensitivity)", False),
    ]
    for h in HORIZONS:
        frame = preds[preds.horizon == h]
        for name, label, family in others + extra:
            column = FORECAST.get(name, name)
            days = tracks.day_table(frame, "xgboost", column)
            boot = tracks.day_bootstrap(days)
            daily = (days.sum_d / days.n).to_numpy()
            dm = tracks.diebold_mariano(daily)
            dm10 = tracks.diebold_mariano(daily, lags=10)  # sensitivity to the 5 lags of D-024
            per_fold = [
                (((g.y - g.xgboost) ** 2) - ((g.y - g[column]) ** 2)).mean()
                for _, g in frame.groupby("fold")
            ]
            rows.append(
                {
                    "horizon": h,
                    "xgboost_vs": label,
                    "in_holm_family": family,
                    "mse_diff": boot["mean_diff"],
                    "ci_low": boot["diff_low"],
                    "ci_high": boot["diff_high"],
                    "relative_mse_percent": 100 * boot["rel_diff"],
                    "rel_low_percent": 100 * boot["rel_low"],
                    "rel_high_percent": 100 * boot["rel_high"],
                    "dm": dm["dm"],
                    "p": dm["p"],
                    "p_lag10": dm10["p"],
                    "folds_xgboost_better": int(sum(d < 0 for d in per_fold)),
                    "days": boot["days"],
                    "rows": boot["rows"],
                }
            )
    table = pd.DataFrame(rows)
    mask = table.in_holm_family
    table["p_holm"] = np.nan
    table.loc[mask, "p_holm"] = tracks.holm(table.loc[mask, "p"].to_numpy())
    table["p_holm_lag10"] = np.nan
    table.loc[mask, "p_holm_lag10"] = tracks.holm(table.loc[mask, "p_lag10"].to_numpy())

    def verdict(r):
        if not r.in_holm_family:
            return "(not tested in the family)"
        if r.ci_high < 0 and r.p_holm < 0.05:
            return "XGBoost better"
        if r.ci_low > 0 and r.p_holm < 0.05:
            return "XGBoost worse"
        return "no clear difference"

    table["verdict"] = table.apply(verdict, axis=1)
    table.to_csv(OUT / "04-track3-significance.csv", index=False)
    md(table.drop(columns=["in_holm_family", "rows"]), OUT / "04-track3-significance.md", 5)

    # cross-check of my bootstrap against the team's own function on one pair
    check = []
    for h in HORIZONS:
        frame = preds[preds.horizon == h]
        a = frame.assign(pred=frame.xgboost)[["asset", "timestamp", "y", "pred"]]
        b = frame.assign(pred=frame.har)[["asset", "timestamp", "y", "pred"]]
        theirs = paired_day_bootstrap(a, b, draws=2000)
        mine = table[(table.horizon == h) & (table.xgboost_vs == "HAR-RV, pooled")].iloc[0]
        check.append(
            {
                "horizon": h,
                "team_mean_diff": theirs["loss_difference_a_minus_b"],
                "my_mean_diff": mine.mse_diff,
                "team_ci": (theirs["ci_low"], theirs["ci_high"]),
                "my_ci": (mine.ci_low, mine.ci_high),
            }
        )
    pd.DataFrame(check).to_csv(OUT / "04-track3-crosscheck.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    fam = table[table.in_holm_family]
    for ax, h in zip(axes, HORIZONS, strict=False):
        part = fam[fam.horizon == h].reset_index(drop=True)
        style(ax)
        y = np.arange(len(part))[::-1]
        ax.axvline(0, color=MUTED, linewidth=0.8)
        for yi, (_, r) in zip(y, part.iterrows(), strict=False):
            ax.plot([r.rel_low_percent, r.rel_high_percent], [yi, yi], color=BLUE, linewidth=2)
            ax.plot(
                r.relative_mse_percent,
                yi,
                "o",
                color=BLUE,
                markersize=8,
                markeredgecolor="white",
                markeredgewidth=2,
            )
        ax.set_yticks(y)
        ax.set_yticklabels([""] * len(part))
        ax.set_title(f"H = {h} min", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("MSE of XGBoost relative to the other, %", color=MUTED, fontsize=9)
    axes[0].set_yticklabels(fam[fam.horizon == 5].xgboost_vs.tolist(), color=INK, fontsize=9)
    fig.suptitle(
        "Loss difference of the stage 02 XGBoost against each comparator, 95 % day-block "
        "interval (left of 0: XGBoost better)",
        color=INK,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(OUT / "04-fig-significance.png", dpi=160, facecolor="white")
    plt.close(fig)
    return table, pd.DataFrame(check)


# ----- track 4 ---------------------------------------------------------------------------------


def feature_groups():
    cfg, _ = ms.load_configs()
    run_dir = active_build(ROOT, cfg)
    path = feature_dir(ROOT, cfg, run_dir.name) / "predictors_dev_groups.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_shap(h):
    # our own files from run_tracks.py (the asset names are an object array): trusted
    return [np.load(tracks.WORK / f"shap_h{h}_{f}.npz", allow_pickle=True) for f in FOLDS]


def shap_tables(groups):
    imp_rows, fam_rows = [], []
    for h in HORIZONS:
        parts = load_shap(h)
        cols = list(parts[0]["columns"])
        per_fold = np.array([np.abs(p["contrib"][:, :-1]).mean(0) for p in parts])
        imp = per_fold.mean(0)
        for c, v in zip(cols, imp, strict=False):
            imp_rows.append(
                {
                    "horizon": h,
                    "feature": c,
                    "group": groups[c],
                    "family": tracks.FAMILY_OF_GROUP[groups[c]],
                    "mean_abs_shap": v,
                }
            )
        for k, fold in enumerate(FOLDS):
            for f in FAMILY_COLOR:
                idx = [i for i, c in enumerate(cols) if tracks.FAMILY_OF_GROUP[groups[c]] == f]
                fam_rows.append(
                    {
                        "horizon": h,
                        "fold": fold,
                        "family": f,
                        "share": per_fold[k, idx].sum() / per_fold[k].sum(),
                        "n_features": len(idx),
                    }
                )
    imp = pd.DataFrame(imp_rows)
    fam = pd.DataFrame(fam_rows)
    imp.to_csv(OUT / "04-track4-importance.csv", index=False)
    fam.to_csv(OUT / "04-track4-families-by-fold.csv", index=False)
    summary = (
        fam.groupby(["horizon", "family"])
        .agg(
            share=("share", "mean"),
            min_fold=("share", "min"),
            max_fold=("share", "max"),
            n_features=("n_features", "first"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "04-track4-families.csv", index=False)
    md(summary, OUT / "04-track4-families.md")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True)
    for ax, h in zip(axes, HORIZONS, strict=False):
        part = imp[imp.horizon == h].nlargest(12, "mean_abs_shap").iloc[::-1]
        style(ax)
        ax.barh(
            part.feature,
            part.mean_abs_shap,
            color=[FAMILY_COLOR[f] for f in part.family],
            height=0.7,
            edgecolor="white",
            linewidth=1,
        )
        ax.set_title(f"H = {h} min", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("mean |SHAP|, log RV", color=MUTED, fontsize=9)
        ax.tick_params(axis="y", labelcolor=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOR.values()]
    fig.legend(
        handles,
        [k.replace("_", "-") for k in FAMILY_COLOR],
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "04-fig-shap-top.png", dpi=160, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    style(ax)
    ax.grid(axis="x", visible=False)
    for yi, h in enumerate(HORIZONS[::-1]):
        left = 0.0
        for f, color in FAMILY_COLOR.items():
            share = float(summary[(summary.horizon == h) & (summary.family == f)].share.iloc[0])
            ax.barh(yi, share, left=left, color=color, height=0.55, edgecolor="white", linewidth=2)
            if share > 0.05:
                ax.text(
                    left + share / 2,
                    yi,
                    f"{100 * share:.0f}%",
                    ha="center",
                    va="center",
                    color="white" if f != "cross_asset" else INK,
                    fontsize=9,
                )
            left += share
    ax.set_yticks(range(3))
    ax.set_yticklabels([f"H = {h}" for h in HORIZONS[::-1]], color=INK)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of mean |SHAP|", color=MUTED, fontsize=9)
    ax.legend(
        handles,
        [k.replace("_", "-") for k in FAMILY_COLOR],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.28),
        ncol=4,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
    )
    fig.tight_layout()
    fig.savefig(OUT / "04-fig-shap-families.png", dpi=160, facecolor="white")
    plt.close(fig)
    return imp, summary


def interaction_tables(groups, imp):
    rows = []
    for h in HORIZONS:
        parts = load_shap(h)
        cols = list(parts[0]["columns"])
        p = len(cols)
        fam_of = np.array([groups[c] for c in cols])
        vol = np.array([tracks.is_volume_feature(c) for c in cols])
        lvl = np.array([tracks.is_spread_level_feature(c) for c in cols])
        chg = np.array([c in ("spread_chg_1", "spread_chg_5") for c in cols])
        other_liq = (fam_of == "liquidity") & ~lvl & ~chg
        sets = {
            "spread level (spread, spread_mean/std/max)": lvl,
            "spread change (spread_chg_1, 5)": chg,
            "other quote features (imbalance, quote ticks, mid return)": other_liq,
            "price": fam_of == "price",
            "other activity": (fam_of == "activity") & ~vol,
            "calendar": fam_of == "calendar",
            "cross_asset": fam_of == "cross_asset",
        }

        def enrichment(mat, vol=vol, sets=sets, p=p):
            off = mat.copy()
            np.fill_diagonal(off, 0)
            total = off.sum()
            out = {}
            for name, mask in sets.items():
                mass = off[np.ix_(vol, mask)].sum() + off[np.ix_(mask, vol)].sum()
                pairs = 2 * vol.sum() * mask.sum()
                out[name] = (mass / total, pairs / (p * (p - 1)))
            return out, total

        mats = [pp["interaction_abs_mean"][:p, :p] for pp in parts]
        pooled, total = enrichment(np.mean(mats, axis=0))
        per_fold = [enrichment(m)[0] for m in mats]
        mean_main = np.mean([np.diag(m).sum() for m in mats])
        for name, (share, pair_share) in pooled.items():
            folds = [f[name][0] / f[name][1] for f in per_fold]
            rows.append(
                {
                    "horizon": h,
                    "volume_features_with": name,
                    "mass_share": share,
                    "pair_share": pair_share,
                    "enrichment": share / pair_share,
                    "enrichment_min_fold": min(folds),
                    "enrichment_max_fold": max(folds),
                    "off_diagonal_over_total": total / (total + mean_main),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "04-track4-interaction-enrichment.csv", index=False)
    md(table, OUT / "04-track4-interaction-enrichment.md")

    # top individual pairs
    tops = []
    for h in HORIZONS:
        parts = load_shap(h)
        cols = list(parts[0]["columns"])
        mat = np.mean(
            [pp["interaction_abs_mean"][: len(cols), : len(cols)] for pp in parts], axis=0
        )
        upper = np.triu(mat * 2, 1)  # an off-diagonal cell is half of a pair's interaction
        for flat in np.argsort(upper, axis=None)[::-1][:8]:
            i, j = np.unravel_index(flat, upper.shape)
            tops.append(
                {
                    "horizon": h,
                    "feature_a": cols[i],
                    "feature_b": cols[j],
                    "mean_abs_interaction": upper[i, j],
                }
            )
    pd.DataFrame(tops).to_csv(OUT / "04-track4-top-pairs.csv", index=False)
    return table


def dependence_tables(imp):
    rows = []
    for h in HORIZONS:
        parts = load_shap(h)
        cols = list(parts[0]["columns"])
        volume = list(parts[0]["volume_columns"])
        part = imp[imp.horizon == h].set_index("feature").mean_abs_shap
        vm = max(volume, key=part.get)
        sm = max((c for c in cols if tracks.is_spread_level_feature(c)), key=part.get)
        asset = np.concatenate([p["asset"] for p in parts])
        stamp = pd.to_datetime(np.concatenate([p["timestamp"] for p in parts]))
        delta = np.concatenate([p["delta"][:, volume.index(vm)] for p in parts])
        level = np.concatenate([p["z"][:, cols.index(sm)] for p in parts])
        change = np.concatenate([p["z"][:, cols.index("spread_chg_5")] for p in parts])
        frame = pd.DataFrame(
            {
                "asset": asset,
                "day": stamp.normalize(),
                "delta": delta,
                "level": level,
                "change": change,
            }
        )
        rank = frame.groupby("asset")["level"].rank(pct=True)
        frame["level_group"] = np.select(
            [rank <= 1 / 3, rank > 2 / 3], ["narrow", "wide"], "middle"
        )
        frame["change_group"] = np.select(
            [frame.change < 0, frame.change > 0], ["narrowing", "widening"], "unchanged"
        )
        views = (
            ("spread level (asset terciles)", "level_group", "narrow", "wide"),
            ("spread change over 5 min", "change_group", "narrowing", "widening"),
        )
        for view, col, low, high in views:
            for g in frame[col].unique():
                s = frame[frame[col] == g]
                rows.append(
                    {
                        "horizon": h,
                        "volume_feature": vm,
                        "spread_feature": sm,
                        "view": view,
                        "group": g,
                        "rows": len(s),
                        "mean_effect": s.delta.mean(),
                        "mean_abs_effect": s.delta.abs().mean(),
                    }
                )
            diff = day_difference(frame, col, low, high)
            rows.append(
                {
                    "horizon": h,
                    "volume_feature": vm,
                    "spread_feature": sm,
                    "view": view,
                    "group": f"{high} minus {low}",
                    "rows": np.nan,
                    "mean_effect": diff[0],
                    "mean_abs_effect": np.nan,
                    "ci_low": diff[1],
                    "ci_high": diff[2],
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "04-track4-dependence.csv", index=False)
    md(table, OUT / "04-track4-dependence.md")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    order = {
        "spread level (asset terciles)": ["narrow", "middle", "wide"],
        "spread change over 5 min": ["narrowing", "unchanged", "widening"],
    }
    colors = {5: BLUE, 15: ORANGE, 30: AQUA}
    for ax, (view, groups_) in zip(axes, order.items(), strict=False):
        style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.grid(axis="x", visible=False)
        width = 0.26
        for k, h in enumerate(HORIZONS):
            vals = [
                float(
                    table[
                        (table.horizon == h) & (table.view == view) & (table.group == g)
                    ].mean_effect.iloc[0]
                )
                for g in groups_
            ]
            ax.bar(
                np.arange(3) + (k - 1) * (width + 0.02),
                vals,
                width,
                color=colors[h],
                label=f"H = {h}",
                edgecolor="white",
                linewidth=1.5,
            )
        ax.set_xticks(range(3))
        ax.set_xticklabels(groups_, color=INK, fontsize=9)
        ax.set_title(view, color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel(
        "effect of volume (10th to 90th percentile)\non predicted log RV", color=MUTED, fontsize=9
    )
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / "04-fig-volume-spread.png", dpi=160, facecolor="white")
    plt.close(fig)
    return table


def day_difference(frame, col, low, high, draws=2000, seed=42):
    """Day-block bootstrap of mean(effect | high) - mean(effect | low)."""
    codes, days = pd.factorize(frame.day)
    n_days = len(days)
    out = {}
    for name in (low, high):
        s = frame[frame[col] == name]
        out[name] = (
            np.bincount(pd.factorize(frame.day)[0][frame[col] == name], s.delta.to_numpy(), n_days),
            np.bincount(codes[frame[col] == name], minlength=n_days).astype(float),
        )
    idx = np.random.default_rng(seed).integers(0, n_days, (draws, n_days))
    mean = {k: out[k][0][idx].sum(1) / out[k][1][idx].sum(1) for k in out}
    boot = mean[high] - mean[low]
    point = out[high][0].sum() / out[high][1].sum() - out[low][0].sum() / out[low][1].sum()
    return float(point), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def freeze(chosen, selected):
    """D-025: rewrite the frozen file of every horizon where the rule, run with the stage 04
    candidates, picks something other than the file's model. Development rows only; the July run
    has not happened."""
    frozen_dir = ROOT / "validation_part" / "frozen"
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    for h in HORIZONS:
        model, strategy, features = chosen[(h, "with HAR and ensemble")]
        path = frozen_dir / f"h{h}.json"
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["spec"]["model"] == model:
            print(f"h{h}: unchanged ({model})")
            continue
        if model != "ensemble":
            raise SystemExit(f"h{h}: the rule picked {model}, only the ensemble is wired in")
        mean = float(
            selected[
                (selected.horizon == h)
                & (selected.candidate_set == "with HAR and ensemble")
                & (selected.model == model)
            ].mean_rmse.iloc[0]
        )
        new = dict(
            old,
            spec={
                "model": "ensemble",
                "members": list(ms.ENSEMBLE_MEMBERS),
                "strategy": strategy,
                "features": features,
            },
            mean_fold_rmse_log=mean,
            rule="D-016 with the stage 04 candidates (D-024, D-025)",
            selection_code_commit=commit,
            replaces={
                "spec": old["spec"],
                "mean_fold_rmse_log": old["mean_fold_rmse_log"],
                "rule": old["rule"],
                "selection_code_commit": old["selection_code_commit"],
            },
        )
        path.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
        print(
            f"h{h}: frozen file rewritten, {old['spec']['model']} -> ensemble, "
            f"mean fold RMSE {old['mean_fold_rmse_log']:.4f} -> {mean:.4f}"
        )


def main():
    freezing = "--freeze" in sys.argv
    OUT.mkdir(exist_ok=True)
    preds, metrics = load()
    print("== reproduction of stage 02\n", reproduction(metrics).to_string(index=False))
    print("== tracks 1 and 2\n", model_table(metrics).round(4).to_string(index=False))
    print("== ensemble\n", ensemble_table(metrics).round(4).to_string(index=False))
    table, chosen = selection(metrics)
    print("== selection rule\n", table.round(4).to_string(index=False))
    print("chosen:", chosen)
    if freezing:
        freeze(chosen, table)
    sig, check = significance(preds)
    print("== significance\n", sig.round(4).to_string(index=False))
    print(
        "== cross-check against intraday_vol.evaluation.significance\n",
        check.to_string(index=False),
    )
    groups = feature_groups()
    imp, fam = shap_tables(groups)
    print("== families\n", fam.round(3).to_string(index=False))
    print(
        "== top features\n",
        imp.groupby("horizon")
        .apply(lambda g: g.nlargest(8, "mean_abs_shap")[["feature", "family", "mean_abs_shap"]])
        .round(4),
    )
    enrichment = interaction_tables(groups, imp)
    print("== interaction enrichment\n", enrichment.round(3).to_string(index=False))
    print("== dependence\n", dependence_tables(imp).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
