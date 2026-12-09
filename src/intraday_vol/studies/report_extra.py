"""Stage 05 report: tables and figures of the two extra tracks (D-026), from `run_extra.py` output.

    .venv/bin/python -m intraday_vol.studies.report_extra

Reference = the frozen model's stage 04 forecasts (`data/processed/stage04/pred_h*_fold_*.parquet`:
XGBoost at H = 5, the ridge + XGBoost mean at H = 15, 30). Variant = the same pipeline refitted on
the modified panel. Negative differences mean the variant is better.
"""

from __future__ import annotations

import json

import matplotlib

from intraday_vol.config import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from intraday_vol.studies import extra_tracks as et
from intraday_vol.studies import tracks
from intraday_vol.studies.report_tracks import BLUE, GRID, INK, MUTED, ORANGE, md, style

OUT = ROOT / "validation_part" / "reports"
HORIZONS, FOLDS = [5, 15, 30], ["fold_1", "fold_2", "fold_3", "fold_4"]
REFERENCE = {5: "xgboost", 15: "ensemble", 30: "ensemble"}
KEYS = et.KEYS
LABEL = {
    "mf": "MF imputation (his features)",
    "mf_wide": "MF imputation (wide)",
    "tod": "time-of-day adjusted",
}


def load(variant):
    frames = []
    for h in HORIZONS:
        for f in FOLDS:
            v = pd.read_parquet(et.WORK / f"{variant}_h{h}_{f}.parquet")
            s = pd.read_parquet(tracks.WORK / f"pred_h{h}_{f}.parquet")
            m = v.merge(
                s[[*KEYS, "y", REFERENCE[h]]].rename(columns={"y": "y_ref", REFERENCE[h]: "ref"}),
                on=KEYS,
                validate="one_to_one",
            )
            if len(m) != len(v) or len(m) != len(s) or not np.allclose(m.y, m.y_ref):
                raise SystemExit(f"{variant} {h} {f}: rows or target differ from stage 04")
            frames.append(m.drop(columns="y_ref"))
    return pd.concat(frames, ignore_index=True)


def reproduction():
    rows = []
    for path in sorted(et.WORK.glob("control_h*_fold_*.parquet")):
        c = pd.read_parquet(path)
        h, f = int(c.horizon.iloc[0]), c.fold.iloc[0]
        s = pd.read_parquet(tracks.WORK / f"pred_h{h}_{f}.parquet")
        m = c.merge(s, on=KEYS, suffixes=("", "_s"), validate="one_to_one")
        rows.append(
            {
                "horizon": h,
                "fold": f,
                "rows": len(m),
                "rows_stage04": len(s),
                "max_abs_difference": float(np.abs(m.frozen - m[REFERENCE[h]]).max()),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "05-reproduction.csv", index=False)
    return table


def compare(frame, label):
    """Mean fold RMSE, folds better, day-block interval and DM, per horizon."""
    rows = []
    for h in HORIZONS:
        part = frame[frame.horizon == h]
        per_fold = part.groupby("fold").apply(
            lambda g: pd.Series(
                {
                    "ref": np.sqrt(np.mean((g.y - g.ref) ** 2)),
                    "var": np.sqrt(np.mean((g.y - g.frozen) ** 2)),
                }
            ),
            include_groups=False,
        )
        d = per_fold["var"] - per_fold["ref"]
        days = tracks.day_table(part.assign(var=part.frozen), "var", "ref")
        boot = tracks.day_bootstrap(days, draws=5000)
        dm = tracks.diebold_mariano((days.sum_d / days.n).to_numpy())
        rows.append(
            {
                "variant": label,
                "horizon": h,
                "rmse_frozen": per_fold["ref"].mean(),
                "rmse_variant": per_fold["var"].mean(),
                "diff": d.mean(),
                "relative_rmse_percent": 100 * d.mean() / per_fold["ref"].mean(),
                "folds_variant_better": int((d < 0).sum()),
                "relative_mse_percent": 100 * boot["rel_diff"],
                "rel_low_percent": 100 * boot["rel_low"],
                "rel_high_percent": 100 * boot["rel_high"],
                "dm_p": dm["p"],
                "days": boot["days"],
                "rows": boot["rows"],
            }
        )
    return pd.DataFrame(rows)


def by_asset(frame, label):
    rows = []
    for (h, a), g in frame.groupby(["horizon", "asset"]):
        mse_ref, mse_var = ((g.y - g.ref) ** 2).mean(), ((g.y - g.frozen) ** 2).mean()
        rows.append(
            {
                "variant": label,
                "horizon": h,
                "asset": a,
                "rows": len(g),
                "rmse_frozen": np.sqrt(mse_ref),
                "rmse_variant": np.sqrt(mse_var),
                "relative_mse_percent": 100 * (mse_var - mse_ref) / mse_ref,
            }
        )
    return pd.DataFrame(rows)


# ----- track 1 ------------------------------------------------------------------------------


def track1():
    anatomy = pd.read_csv(et.WORK / "anatomy.csv")
    total = anatomy.groupby("cause").cells.sum().rename("cells").reset_index()
    total["share_percent"] = 100 * total.cells / total.cells.sum()
    total.to_csv(OUT / "05-mf-anatomy.csv", index=False)
    md(total, OUT / "05-mf-anatomy.md", 2)
    per_asset = anatomy.pivot_table(
        index="asset", columns="cause", values="cells", aggfunc="sum", fill_value=0
    )
    per_asset["rows_in_panel"] = anatomy.groupby("asset").rows_in_panel.first()
    per_asset.to_csv(OUT / "05-mf-anatomy-by-asset.csv")

    recon = pd.read_csv(et.WORK / "recon.csv")
    sums = recon.groupby("rank")[["se_mf_sum", "se_asset_sum", "se_pooled_sum", "cells"]].sum()
    overall = pd.DataFrame(
        {
            "hidden_cells": sums.cells,
            "rmse_mf": np.sqrt(sums.se_mf_sum / sums.cells),
            "rmse_asset_median": np.sqrt(sums.se_asset_sum / sums.cells),
            "rmse_pooled_median": np.sqrt(sums.se_pooled_sum / sums.cells),
        }
    )
    overall.reset_index().to_csv(OUT / "05-mf-recon.csv", index=False)
    kinds = recon.assign(kind=np.where(recon.feature.str.startswith("rv_"), "rv", "spread"))
    k = kinds.groupby(["rank", "kind"])[
        ["se_mf_sum", "se_asset_sum", "se_pooled_sum", "cells"]
    ].sum()
    pd.DataFrame(
        {
            "hidden_cells": k.cells,
            "rmse_mf": np.sqrt(k.se_mf_sum / k.cells),
            "rmse_asset_median": np.sqrt(k.se_asset_sum / k.cells),
            "rmse_pooled_median": np.sqrt(k.se_pooled_sum / k.cells),
        }
    ).reset_index().to_csv(OUT / "05-mf-recon-by-kind.csv", index=False)
    r3 = recon[recon["rank"] == et.MF_RANK].assign(
        kind=lambda d: np.where(d.feature.str.startswith("rv_"), "rv", "spread")
    )
    by = r3.groupby(["kind", "asset"])[
        ["se_mf_sum", "se_asset_sum", "se_pooled_sum", "cells"]
    ].sum()
    by = pd.DataFrame(
        {
            "hidden_cells": by.cells,
            "rmse_mf": np.sqrt(by.se_mf_sum / by.cells),
            "rmse_asset_median": np.sqrt(by.se_asset_sum / by.cells),
            "rmse_pooled_median": np.sqrt(by.se_pooled_sum / by.cells),
        }
    ).reset_index()
    by.to_csv(OUT / "05-mf-recon-by-asset.csv", index=False)

    tables, assets, fills = [], [], []
    for variant in ("mf", "mf_wide"):
        frame = load(variant)
        tables.append(compare(frame, LABEL[variant]))
        assets.append(by_asset(frame, LABEL[variant]))
        extra = pd.concat([pd.read_csv(p) for p in sorted(et.WORK.glob(f"{variant}_extra_*.csv"))])
        extra["variant"] = LABEL[variant]
        fills.append(extra)
        secs = frame.groupby(["horizon", "fold"]).seconds.first()
        tables[-1]["pipeline_seconds_mean_task"] = [secs.loc[h].mean() for h in HORIZONS]
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(OUT / "05-mf-downstream.csv", index=False)
    md(table.drop(columns=["rows", "days"]), OUT / "05-mf-downstream.md", 4)
    pd.concat(assets).to_csv(OUT / "05-mf-by-asset.csv", index=False)
    fill = pd.concat(fills)
    cells = (
        fill.groupby(["variant", "horizon"])[
            [
                "missing_cells_train",
                "filled_cells_train",
                "missing_cells_score",
                "filled_cells_score",
                "rows_score",
            ]
        ]
        .sum()
        .reset_index()
    )
    seconds = {
        k: np.mean(
            [json.loads((et.WORK / f"fill_{k}_{f}.json").read_text())["seconds"] for f in FOLDS]
        )
        for k in ("narrow", "wide")
    }
    cells["mf_seconds_per_fold"] = cells.variant.map(
        {LABEL["mf"]: seconds["narrow"], LABEL["mf_wide"]: seconds["wide"]}
    )
    cells["features"] = fill.groupby(["variant", "horizon"]).n_features.mean().to_numpy()
    cells.to_csv(OUT / "05-mf-filled-cells.csv", index=False)
    fill.to_csv(OUT / "05-mf-filled-by-asset.csv", index=False)
    return table, cells, overall


# ----- track 2 ------------------------------------------------------------------------------


def tod_blocks(frame):
    minutes = et.minute_of_day(frame.timestamp) - et.OPEN_MINUTE
    return (minutes // 30).clip(0, 12)


def members():
    """Where the change comes from: each member of the frozen model, adjusted against raw. The last
    row is post hoc (chosen after seeing this table): adjusted ridge with the raw XGBoost."""
    rows, bias = [], []
    for h in HORIZONS:
        frames = []
        for f in FOLDS:
            v = pd.read_parquet(et.WORK / f"tod_h{h}_{f}.parquet")
            s = pd.read_parquet(tracks.WORK / f"pred_h{h}_{f}.parquet")
            s = s.assign(ensemble_raw=s.ensemble, xgboost_raw=s.xgboost, ridge_raw=s.ridge)
            frames.append(
                v.merge(
                    s[[*KEYS, "ensemble_raw", "xgboost_raw", "ridge_raw"]],
                    on=KEYS,
                    validate="one_to_one",
                )
            )
        m = pd.concat(frames, ignore_index=True)

        def fold_mean(column, m=m):
            return float(
                np.mean([np.sqrt(np.mean((g.y - g[column]) ** 2)) for _, g in m.groupby("fold")])
            )

        rows.append(
            {
                "horizon": h,
                "forecast": "XGBoost",
                "raw": fold_mean("xgboost_raw"),
                "adjusted": fold_mean("xgboost"),
            }
        )
        if h != 5:
            rows.append(
                {
                    "horizon": h,
                    "forecast": "ridge",
                    "raw": fold_mean("ridge_raw"),
                    "adjusted": fold_mean("ridge"),
                }
            )
            m["mix"] = 0.5 * (m.ridge + m.xgboost_raw)
            rows.append(
                {
                    "horizon": h,
                    "forecast": "post hoc: adjusted ridge + raw XGBoost",
                    "raw": fold_mean("ensemble_raw"),
                    "adjusted": fold_mean("mix"),
                }
            )
        bias.append(
            {
                "horizon": h,
                "mean_error_adjusted": (m.y - m.frozen).mean(),
                "mean_error_raw": (m.y - m[REFERENCE[h] + "_raw"]).mean(),
            }
        )  # shift check
    pd.DataFrame(bias).to_csv(OUT / "05-tod-bias.csv", index=False)
    table = pd.DataFrame(rows)
    table["relative_percent"] = 100 * (table.adjusted - table.raw) / table.raw
    table.to_csv(OUT / "05-tod-members.csv", index=False)
    md(table, OUT / "05-tod-members.md", 4)
    return table


def track2():
    members()
    frame = load("tod")
    table = compare(frame, LABEL["tod"])
    table.to_csv(OUT / "05-tod-downstream.csv", index=False)
    md(table.drop(columns=["rows", "days"]), OUT / "05-tod-downstream.md", 4)
    by_asset(frame, LABEL["tod"]).to_csv(OUT / "05-tod-by-asset.csv", index=False)
    frame = frame.assign(block=tod_blocks(frame))
    rows = []
    for (h, b), g in frame.groupby(["horizon", "block"]):
        days = tracks.day_table(g.assign(var=g.frozen), "var", "ref")
        boot = tracks.day_bootstrap(days, draws=2000)
        start = pd.Timestamp("2021-01-01 09:30") + pd.Timedelta(minutes=30 * int(b))
        rows.append(
            {
                "horizon": h,
                "block": start.strftime("%H:%M"),
                "rows": len(g),
                "mse_frozen": ((g.y - g.ref) ** 2).mean(),
                "mse_variant": ((g.y - g.frozen) ** 2).mean(),
                "relative_mse_percent": 100 * boot["rel_diff"],
                "rel_low_percent": 100 * boot["rel_low"],
                "rel_high_percent": 100 * boot["rel_high"],
            }
        )
    blocks = pd.DataFrame(rows)
    blocks.to_csv(OUT / "05-tod-by-time.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), sharey=True)
    for ax, h in zip(axes, HORIZONS, strict=False):
        part = blocks[blocks.horizon == h].reset_index(drop=True)
        style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        x = np.arange(len(part))
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.fill_between(
            x, part.rel_low_percent, part.rel_high_percent, color=BLUE, alpha=0.18, linewidth=0
        )
        ax.plot(
            x,
            part.relative_mse_percent,
            color=BLUE,
            linewidth=2,
            marker="o",
            markersize=4,
            markeredgecolor="white",
        )
        ax.set_xticks(x[::2])
        ax.set_xticklabels(part.block[::2], rotation=45, fontsize=8)
        ax.set_title(f"H = {h} min", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("origin, 30-minute block", color=MUTED, fontsize=9)
    axes[0].set_ylabel("MSE change, % (below 0: adjusted better)", color=MUTED, fontsize=9)
    fig.suptitle(
        "Time-of-day adjusted model against the frozen model, by time of the origin "
        "(95 % day-block band, folds 1 to 4 pooled)",
        color=INK,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(OUT / "05-fig-tod.png", dpi=160, facecolor="white")
    plt.close(fig)

    # how strong is the daily pattern: the fitted shape of the target, fold 4, mean over assets
    shape = pd.concat([pd.read_csv(p) for p in sorted(et.WORK.glob("tod_extra_h*_fold_4.csv"))])
    mean = shape.groupby(["horizon", "bin"])["shape"].mean().reset_index()
    mean.to_csv(OUT / "05-tod-profile.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    for h, color in zip(HORIZONS, (ORANGE, BLUE, INK), strict=False):
        part = mean[mean.horizon == h]
        ax.plot(
            part["bin"] * et.BIN_MINUTES, part["shape"], color=color, linewidth=2, label=f"H = {h}"
        )
    ax.set_xlabel("minutes since the open", color=MUTED, fontsize=9)
    ax.set_ylabel("log RV minus asset mean", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(
        "Time-of-day profile of the target (training rows of fold 4, mean over assets)",
        color=INK,
        fontsize=10,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(OUT / "05-fig-tod-profile.png", dpi=160, facecolor="white")
    plt.close(fig)
    return table, blocks, mean


def main():
    repro = reproduction()
    print(repro.to_string(index=False))
    t1 = track1()
    print(t1[0].round(4).to_string(index=False))
    print(t1[1].to_string(index=False))
    print(t1[2].round(4).to_string())
    t2 = track2()
    print(t2[0].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
