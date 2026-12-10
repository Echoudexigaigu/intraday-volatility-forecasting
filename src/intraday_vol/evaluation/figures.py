"""Figures of the evaluation section, drawn from the tables `report.py` has just written.

One panel per horizon, the same reading order in every figure. Colours are fixed per forecast
(the model blue, the baseline orange, HAR aqua: three hues that stay apart for colour-blind
readers); every line is also named at its end, so no reading depends on colour alone.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
COLOR = {"model": "#257de0", "baseline": "#f47230", "har": "#00b894"}
REGIME_ORDER = ["low", "mid", "high", "unclassified"]
NAMES = {
    "frozen": "frozen model",
    "har": "HAR-RV",
    "baseline": "baseline",
    "base": "baseline",
    "xgboost": "XGBoost",
    "ridge": "ridge",
    "ensemble": "ridge + XGBoost",
}

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": MUTED,
        "ytick.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "legend.frameon": False,
    }
)


def primary(models):
    return "frozen" if "frozen" in models else models[0]


def panels(horizons, width=3.6, height=3.3, **kwargs):
    fig, axes = plt.subplots(
        1, len(horizons), figsize=(width * len(horizons), height), squeeze=False, **kwargs
    )
    return fig, axes[0]


def finish(fig, path, title, note):
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.text(0.01, 0.005, note, ha="left", va="bottom", fontsize=8, color=MUTED, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("wrote", path.name, flush=True)


def dots(ax, x, y, low, high, color, hollow=None):
    """Dot with a whisker for its interval; `hollow` marks the points not to rely on."""
    hollow = np.zeros(len(x), bool) if hollow is None else np.asarray(hollow, bool)
    ax.hlines(y, low, high, color=color, linewidth=1.6, alpha=0.55, zorder=2)
    ax.scatter(
        np.asarray(x)[~hollow],
        np.asarray(y)[~hollow],
        s=44,
        color=color,
        edgecolor=SURFACE,
        linewidth=1.5,
        zorder=3,
    )
    ax.scatter(
        np.asarray(x)[hollow],
        np.asarray(y)[hollow],
        s=44,
        facecolor=SURFACE,
        edgecolor=color,
        linewidth=1.5,
        zorder=3,
    )


def r2_by_asset(out, model, label):
    table = pd.read_csv(out / "regression-by-asset.csv")
    table = table[table.model == model]
    horizons = sorted(table.horizon.unique())
    order = (
        table[table.horizon == horizons[len(horizons) // 2]]
        .sort_values("r2_vs_base")
        .level.tolist()
    )
    order = [a for a in sorted(table.level.unique()) if a not in order] + order
    fig, axes = panels(horizons, height=4.6, sharey=True, sharex=True)
    floor = -0.5
    for ax, h in zip(axes, horizons, strict=False):
        part = table[table.horizon == h].set_index("level").reindex(order)
        y = np.arange(len(order))
        seen = part.r2_vs_base.notna().to_numpy()
        clipped = part.r2_vs_base.clip(lower=floor)
        dots(
            ax,
            clipped[seen],
            y[seen],
            part.r2_low.clip(lower=floor)[seen],
            part.r2_high.clip(lower=floor)[seen],
            COLOR["model"],
            part.thin.fillna(True).astype(bool)[seen],
        )
        for i in np.flatnonzero(~seen):
            ax.text(0.0, i, "no scored row", va="center", ha="left", fontsize=7.5, color=MUTED)
        for i in np.flatnonzero(seen & (part.r2_vs_base.to_numpy() < floor)):
            ax.text(
                floor,
                i + 0.32,
                f"{part.r2_vs_base.iloc[i]:.1f}",
                fontsize=7.5,
                color=MUTED,
                ha="left",
            )
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_yticks(y, order)
        ax.set_title(f"{h} minutes")
        ax.set_xlabel("R² against the baseline")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(floor - 0.03, 0.75)
    finish(
        fig,
        out / "fig-r2-by-asset.png",
        f"Share of the baseline's squared error removed by the {label}, by asset",
        "Whiskers: 95 % day-block bootstrap interval. Hollow: fewer than 5 scored days per "
        "period (not reliable). Right of 0: better than the baseline.",
    )


def by_time(out, model, label):
    table = pd.read_csv(out / "regression-by-time-block.csv")
    table = table[table.model == model]
    horizons = sorted(table.horizon.unique())
    fig, axes = panels(horizons, sharey=False)
    for ax, h in zip(axes, horizons, strict=False):
        part = table[table.horizon == h].sort_values("level")
        x = np.arange(len(part))
        for column, key, name in (
            ("base_rmse_log", "baseline", "baseline"),
            ("rmse_log", "model", label),
        ):
            ax.plot(
                x,
                part[column],
                color=COLOR[key],
                marker="o",
                markeredgecolor=SURFACE,
                markeredgewidth=1.2,
                label=name,
            )
            ax.annotate(
                name,
                (x[-1], part[column].iloc[-1]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK,
            )
        ax.set_xticks(x[::3], part.level.iloc[::3], rotation=0)
        ax.set_xlim(-0.4, len(x) + 3.2)
        ax.set_ylim(0, None)
        ax.set_title(f"{h} minutes")
        ax.set_xlabel("half-hour of the forecast origin")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("RMSE of log realized volatility")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=2, fontsize=8, bbox_to_anchor=(0.995, 0.995))
    finish(
        fig,
        out / "fig-error-by-time-of-day.png",
        "Forecast error through the trading day",
        "Lower is better. The first half-hour is the hardest: the session has little history "
        "of its own yet, and the baseline often has none.",
    )


def by_regime(out, model, label):
    table = pd.read_csv(out / "regression-by-regime.csv")
    table = table[table.model == model]
    horizons = sorted(table.horizon.unique())
    fig, axes = panels(horizons, sharey=True)
    for ax, h in zip(axes, horizons, strict=False):
        part = (
            table[table.horizon == h].set_index("level").reindex(REGIME_ORDER).dropna(subset=["n"])
        )
        x = np.arange(len(part))
        ax.vlines(x, part.r2_low, part.r2_high, color=COLOR["model"], linewidth=1.6, alpha=0.55)
        ax.scatter(
            x,
            part.r2_vs_base,
            s=44,
            color=COLOR["model"],
            edgecolor=SURFACE,
            linewidth=1.5,
            zorder=3,
        )
        for i, value in enumerate(part.r2_vs_base):
            ax.annotate(
                f"{value:.2f}",
                (i, value),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK,
            )
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_xticks(x, part.index)
        ax.set_xlim(-0.5, len(x) - 0.3)
        ax.set_title(f"{h} minutes")
        ax.set_xlabel("market volatility at the origin")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("R² against the baseline")
    finish(
        fig,
        out / "fig-r2-by-regime.png",
        f"Gain of the {label} over the baseline, by market-volatility regime",
        "Regime: terciles of the 17-asset volatility index of the last 30 minutes, known at "
        "the origin. Unclassified: the first minutes of a session. Whiskers: 95 % interval.",
    )


def reliability(out, model, label):
    table = pd.read_csv(out / "classification-reliability.csv")
    if table.empty:
        return
    horizons = sorted(table.horizon.unique())
    fig, axes = panels(horizons)
    for ax, h in zip(axes, horizons, strict=False):
        part = table[table.horizon == h]
        top = max(part.mean_forecast.max(), part.observed_rate.max()) * 1.08
        ax.plot([0, top], [0, top], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(
            "perfect",
            (top * 0.72, top * 0.72),
            xytext=(4, -10),
            textcoords="offset points",
            fontsize=8,
            color=MUTED,
        )
        for name, key, text in ((BASELINE, "baseline", "baseline"), (model, "model", label)):
            sub = part[part.model == name].sort_values("mean_forecast")
            if sub.empty:
                continue
            ax.plot(
                sub.mean_forecast,
                sub.observed_rate,
                color=COLOR[key],
                marker="o",
                markeredgecolor=SURFACE,
                markeredgewidth=1.2,
                label=text,
            )
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_title(f"{h} minutes")
        ax.set_xlabel("forecast probability of a top-decile interval")
    axes[0].set_ylabel("observed frequency")
    axes[0].legend(loc="upper left", fontsize=8)
    finish(
        fig,
        out / "fig-reliability.png",
        "Calibration: are the forecast probabilities right?",
        "Ten equal-count groups of intervals by forecast probability. On the dashed line, "
        "forecast and observed frequency agree; below it the forecast is too high.",
    )


def precision_recall(out, frames_by_h, model, label):
    horizons = sorted(frames_by_h)
    fig, axes = panels(horizons, sharey=True)
    for ax, h in zip(axes, horizons, strict=False):
        frame = frames_by_h[h]
        rate = frame.label_high.mean()
        ax.axhline(rate, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(
            f"no skill ({rate:.1%} of intervals)",
            (0.02, rate),
            xytext=(0, 4),
            textcoords="offset points",
            ha="left",
            fontsize=8,
            color=MUTED,
        )
        for name, key, text in ((BASELINE, "baseline", "baseline"), (model, "model", label)):
            precision, recall, _ = precision_recall_curve(frame.label_high, frame[f"score_{name}"])
            step = max(1, len(recall) // 2000)
            ax.plot(recall[::step], precision[::step], color=COLOR[key], label=text)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"{h} minutes")
        ax.set_xlabel("recall (share of top-decile intervals caught)")
    axes[0].set_ylabel("precision (share of alerts that are right)")
    axes[0].legend(loc="upper right", fontsize=8)
    finish(
        fig,
        out / "fig-precision-recall.png",
        "Detecting high-volatility intervals: precision against recall",
        "A curve further up and to the right is better; the area under it is the PR-AUC. "
        "Scored rows of all periods together.",
    )


BASELINE = "baseline"


def draw(source, out, frames_by_h, models_by_h):
    model = primary(next(iter(models_by_h.values())))
    label = NAMES.get(model, model)
    r2_by_asset(out, model, label)
    by_time(out, model, label)
    by_regime(out, model, label)
    reliability(out, model, label)
    precision_recall(out, frames_by_h, model, label)
