"""Leave-one-asset-out report: tables, figure and summary of the leave-one-asset-out experiment.

    .venv/bin/python -m intraday_vol.validation.report_loao            # selected model (xgboost)
    .venv/bin/python -m intraday_vol.validation.report_loao --model ridge

Reads the predictions written by run_loao.py (data/processed/stage03/) and the label-coverage
label-coverage table. Metrics are computed on y = log(rv + 1e-6) over every scored row of an asset
(the four development folds together); `loao` rows are scored against the same baseline and on the
same rows as the pooled and per-asset fits.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from intraday_vol.config import ROOT
from intraday_vol.evaluation.significance import paired_day_bootstrap
from intraday_vol.validation import loao

OUT = ROOT / "results" / "validation"
FEW_LABELS = 0.10  # strict-label share below this marks an asset (a convention, D-023)
FITS = ["per_asset", "pooled", "loao"]
LABEL = {"per_asset": "per-asset", "pooled": "pooled, asset seen", "loao": "leave-one-asset-out"}
COLOR = {"per_asset": "#257de0", "pooled": "#00b894", "loao": "#f47230"}
MARK = {"per_asset": "s", "pooled": "o", "loao": "D"}


def load(model):
    files = sorted(loao.WORK.glob(f"pred_{model}_h*_fold_*.parquet"))
    if not files:
        raise SystemExit(f"no predictions for {model}: run run_loao.py first")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def score(frame):
    """RMSE, MAE (log RV), R2 against the baseline and rank correlation of the four forecasts."""
    out = {"n": len(frame), "days": frame.timestamp.dt.normalize().nunique()}
    mse_base = np.mean((frame.y - frame.base) ** 2)
    out["rmse_base"] = np.sqrt(mse_base)
    for name in FITS:
        err = frame.y - frame[name]
        out[f"rmse_{name}"] = np.sqrt(np.mean(err**2))
        out[f"mae_{name}"] = np.mean(np.abs(err))
        out[f"r2_{name}"] = 1 - np.mean(err**2) / mse_base
        out[f"rank_{name}"] = frame[name].corr(frame.y, method="spearman")
    return pd.Series(out)


def coverage():
    cov = pd.read_csv(ROOT / "results" / "data" / "label-coverage.csv").set_index("asset")
    return {h: cov[f"strict_{h}"] for h in (5, 15, 30)}


def by_asset(preds, cover):
    rows = []
    for (h, asset), g in preds.groupby(["horizon", "asset"]):
        folds = g.groupby("fold").apply(score, include_groups=False)
        row = score(g).to_dict()
        row.update(
            horizon=h,
            asset=asset,
            folds=len(folds),
            loao_beats_per_asset_folds=int((folds.rmse_loao < folds.rmse_per_asset).sum()),
            strict_share=cover[h][asset],
            few_labels=bool(cover[h][asset] < FEW_LABELS),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def summary(preds, table):
    rows = []
    for h, g in preds.groupby("horizon"):
        t = table[table.horizon == h]
        for label, tt, keep in (
            ("all assets", t, lambda a: True),
            (
                "without few-label assets",
                t[~t.few_labels],
                lambda a, ok=set(t[~t.few_labels].asset): a in ok,
            ),
        ):
            sub = g[g.asset.map(keep)]
            row = {"horizon": h, "assets": label, "n_assets": len(tt), "rows": len(sub)}
            for name in FITS:  # pooled over rows, and the mean over assets of RMSE / baseline
                row[f"rmse_{name}"] = np.sqrt(np.mean((sub.y - sub[name]) ** 2))
                row[f"mean_ratio_{name}"] = (tt[f"rmse_{name}"] / tt.rmse_base).mean()
                row[f"assets_below_baseline_{name}"] = int(
                    (tt[f"rmse_{name}"] < tt.rmse_base).sum()
                )
            row["rmse_base"] = np.sqrt(np.mean((sub.y - sub.base) ** 2))
            row["assets_loao_beats_per_asset"] = int((tt.rmse_loao < tt.rmse_per_asset).sum())
            row["assets_loao_beats_pooled"] = int((tt.rmse_loao < tt.rmse_pooled).sum())
            for other in ("per_asset", "pooled"):
                a = sub[loao.KEYS + ["y"]].assign(pred=sub.loao)
                b = sub[loao.KEYS + ["y"]].assign(pred=sub[other])
                boot = paired_day_bootstrap(a, b)
                row[f"mse_diff_loao_minus_{other}"] = boot["loss_difference_a_minus_b"]
                row[f"ci_low_{other}"], row[f"ci_high_{other}"] = boot["ci_low"], boot["ci_high"]
            rows.append(row)
    return pd.DataFrame(rows)


def params_agreement(model):
    """Share of leave-one-asset-out fits whose tuned parameters equal those of the pooled fit.

    The pooled fit is the model-grid one of the same horizon and fold (the early-stopping rounds are
    not compared). Written to loao-params-<model>.csv.
    """
    files = sorted(loao.WORK.glob(f"fits_{model}_h*_fold_*.csv"))
    fits = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    def chosen(text):
        value = json.loads(text)
        return json.dumps(value.get("params", value), sort_keys=True)

    fits["chosen"] = fits.params.map(chosen)
    pooled = fits[fits.fit == "pooled"].set_index(["horizon", "fold"]).chosen
    own = fits[fits.fit == "loao"].copy()
    keys = zip(own.horizon, own.fold, own.chosen, strict=False)
    own["same"] = [pooled[(h, f)] == c for h, f, c in keys]
    out = own.groupby("horizon").same.agg(fits="size", same="sum").reset_index()
    total = pd.DataFrame([{"horizon": "all", "fits": len(own), "same": int(own.same.sum())}])
    out = pd.concat([out, total], ignore_index=True).assign(share=lambda d: d.same / d.fits)
    out.to_csv(OUT / f"loao-params-{model}.csv", index=False)
    return out


def markdown(table, model):
    lines = [
        f"Leave-one-asset-out, {model}: RMSE on log RV over the four development folds "
        "(March to June), pooled over each asset's scored rows. `per-asset` = own past only; "
        "`pooled` = all assets incl. its own past; `LOAO` = the other 16 assets only. "
        "† = few labels (strict-label share below "
        f"{FEW_LABELS:.0%} of minutes). R2 against the historical-volatility baseline. "
        "`folds` = folds where LOAO has the lower RMSE than the per-asset fit / folds scored.",
        "",
    ]
    for h, t in table.groupby("horizon"):
        lines += [
            f"**H = {h}**",
            "",
            "| asset | rows | strict labels | baseline | per-asset | pooled | LOAO | "
            "R2 per-asset | R2 pooled | R2 LOAO | LOAO − per-asset | folds |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for _, r in t.iterrows():
            mark = " †" if r.few_labels else ""
            lines.append(
                f"| {r.asset}{mark} | {int(r.n)} | {r.strict_share:.1%} | {r.rmse_base:.4f} | "
                f"{r.rmse_per_asset:.4f} | {r.rmse_pooled:.4f} | {r.rmse_loao:.4f} | "
                f"{r.r2_per_asset:.3f} | {r.r2_pooled:.3f} | {r.r2_loao:.3f} | "
                f"{r.rmse_loao - r.rmse_per_asset:+.4f} | "
                f"{int(r.loao_beats_per_asset_folds)}/{int(r.folds)} |"
            )
        lines.append("")
    return "\n".join(lines)


def figure(table, model, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    assets = sorted(table.asset.unique())
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.5), sharey=True)
    for ax, (h, t) in zip(axes, table.groupby("horizon"), strict=False):
        t = t.set_index("asset").reindex(assets)
        y = np.arange(len(assets))
        ax.axvline(1.0, color="#666666", lw=1)
        for name in FITS:
            ratio = (t[f"rmse_{name}"] / t.rmse_base).to_numpy()
            few = t.few_labels.to_numpy(dtype=bool)
            for hollow in (False, True):
                keep = few == hollow
                ax.scatter(
                    ratio[keep],
                    y[keep],
                    marker=MARK[name],
                    s=38 if name != "loao" else 46,
                    facecolor="none" if hollow else COLOR[name],
                    edgecolor=COLOR[name],
                    linewidth=1.3,
                    label=LABEL[name] if not hollow else None,
                    zorder=3,
                )
        ax.set_yticks(y)
        marks = zip(assets, t.few_labels, strict=False)
        ax.set_yticklabels([a + (" †" if f else "") for a, f in marks])
        ax.invert_yaxis()
        ax.set_title(f"H = {h} minutes")
        ax.set_xlim(0.5, 1.02)
        ax.grid(axis="x", color="#efefef", lw=1)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.supxlabel(
        "RMSE of log RV divided by the baseline's RMSE (the grey line is the baseline; "
        "lower is better)",
        y=0.08,
        fontsize=10,
    )
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(
        f"Leave-one-asset-out, {model}: each asset against its per-asset model and the "
        "baseline (hollow † = few labels)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", default="xgboost", choices=["xgboost", "ridge"])
    a = p.parse_args()
    preds = load(a.model)
    cover = coverage()
    table = by_asset(preds, cover)
    table.to_csv(OUT / f"loao-asset-{a.model}.csv", index=False)
    (OUT / f"loao-table-{a.model}.md").write_text(markdown(table, a.model) + "\n", encoding="utf-8")
    summ = summary(preds, table)
    summ.to_csv(OUT / f"loao-summary-{a.model}.csv", index=False)
    figure(table, a.model, OUT / f"fig-loao-{a.model}.png")
    print(params_agreement(a.model).round(3).to_string(index=False))
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(summ.round(4).T.to_string())


if __name__ == "__main__":
    main()
