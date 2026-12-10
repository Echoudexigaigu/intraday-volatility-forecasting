"""Tables of `intraday_project.pdf` section 7 from scored rows: regression measures overall and by
asset, half-hour of the day and market regime, with a day-block interval for R2 and paired tests;
the high-volatility classification with its probabilities.

Input: one frame per horizon holding the scored rows of every fold (`pooled`), with the forecast
columns of a source. Breakdowns pool the folds (every row is out of sample); the headline table
also gives the mean over folds, the validation part's convention.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from intraday_vol.evaluation import data as ed
from intraday_vol.evaluation import measures as em
from intraday_vol.extras import tracks
from intraday_vol.validation.folds import THIN_SCORE_DAYS

EPS = ed.POLICY.epsilon
GROUPS = ("asset", "time_block", "regime", "regime_fixed")
ALERT_RATE = 0.10
MIN_DAYS_FOR_INTERVAL = 5
BASELINE = "baseline"


def pooled(source, horizons=ed.HORIZONS):
    """{horizon: scored rows of all folds with forecasts}, {horizon: models}, {(h, fold): train}."""
    frames_by_h, models_by_h, train = {}, {}, {}
    if source == "final":
        for h in horizons:
            frames, scored, models = ed.final_frames(h)
            frames_by_h[h] = scored.assign(fold=frames.fold, floor=frames.floor, horizon=h)
            models_by_h[h], train[(h, frames.fold)] = models, frames.train
        return frames_by_h, models_by_h, train
    parts = {h: [] for h in horizons}
    for frames, scored, models in ed.evaluation_frames(source, horizons):
        h = frames.horizon
        parts[h].append(scored.assign(fold=frames.fold, floor=frames.floor, horizon=h))
        models_by_h[h], train[(h, frames.fold)] = list(models), frames.train
    for h in horizons:
        frames_by_h[h] = pd.concat(parts[h], ignore_index=True)
        if source == "development":  # the frozen choice under its own name, for the headline rows
            frames_by_h[h]["frozen"] = frames_by_h[h][ed.frozen_model(h)]
            models_by_h[h] = ["frozen"] + models_by_h[h]
    return frames_by_h, models_by_h, train


# ----- regression ----------------------------------------------------------------------------


def r2_interval(part, model, draws=2000):
    """Day-block bootstrap interval of R2 against the baseline (days resampled with replacement:
    the overlapping windows of one day are not independent observations)."""
    days = tracks.day_table(part, model, "base")
    if len(days) < MIN_DAYS_FOR_INTERVAL:
        return np.nan, np.nan
    boot = tracks.day_bootstrap(days, draws=draws)
    return -boot["rel_high"], -boot["rel_low"]


def regression_rows(frame, models, group=None, interval=True):
    """One row per (group level, model) with every regression measure."""
    parts = [("all", frame)] if group is None else frame.groupby(group, observed=True)
    rows = []
    for level, part in parts:
        days = int(part.timestamp.dt.normalize().nunique())
        thin = days < THIN_SCORE_DAYS * part.fold.nunique()
        for model in models:
            scores = em.regression_scores(
                part.rv,
                part.y,
                part[model],
                part.base,
                part.base_observed,
                part.asset,
                EPS,
                part.floor.to_numpy(),
            )
            low, high = r2_interval(part, model) if interval else (np.nan, np.nan)
            rows.append(
                {
                    "group": group or "overall",
                    "level": str(level),
                    "model": model,
                    "days": days,
                    "thin": thin,
                    **scores,
                    "r2_low": low,
                    "r2_high": high,
                }
            )
    return rows


def regression_tables(frames_by_h, models_by_h):
    """(per fold, mean over folds and pooled, breakdowns) as three frames."""
    by_fold, overall, groups = [], [], []
    for h, frame in frames_by_h.items():
        models = models_by_h[h]
        for fold, part in frame.groupby("fold"):
            by_fold += [
                {"horizon": h, "fold": fold, **r}
                for r in regression_rows(part, models, interval=False)
            ]
        overall += [{"horizon": h, **r} for r in regression_rows(frame, models)]
        for group in GROUPS:
            groups += [{"horizon": h, **r} for r in regression_rows(frame, models, group)]
    by_fold, overall, groups = map(pd.DataFrame, (by_fold, overall, groups))
    numeric = [
        c
        for c in by_fold.select_dtypes("number").columns
        if c not in ("horizon", "n", "days", "r2_low", "r2_high")
    ]
    means = (
        by_fold.groupby(["horizon", "model"])[numeric].mean().add_prefix("fold_mean_").reset_index()
    )
    means["folds"] = by_fold.groupby(["horizon", "model"]).fold.nunique().to_numpy()
    overall = overall.merge(means, on=["horizon", "model"], validate="one_to_one")
    return by_fold, overall, groups


def significance_table(frames_by_h, pairs, draws=10_000):
    """Paired comparisons on the squared error of log RV, by trading day.

    `pairs` lists (a, b) forecast columns; a negative difference means a is better. Day-block
    bootstrap interval, Diebold-Mariano test on the daily mean differences (the validation part's
    functions), Holm adjustment over all rows of the table.
    """
    rows = []
    for h, frame in frames_by_h.items():
        for a, b in pairs:
            if a not in frame or b not in frame:
                continue
            days = tracks.day_table(frame, a, b)
            boot = tracks.day_bootstrap(days, draws=draws)
            dm = tracks.diebold_mariano((days.sum_d / days.n).to_numpy())
            rows.append(
                {
                    "horizon": h,
                    "a": a,
                    "b": b,
                    "days": boot["days"],
                    "rows": boot["rows"],
                    "mse_difference": boot["mean_diff"],
                    "relative_mse_difference": boot["rel_diff"],
                    "ci_low": boot["rel_low"],
                    "ci_high": boot["rel_high"],
                    "dm": dm["dm"],
                    "p": dm["p"],
                }
            )
    table = pd.DataFrame(rows)
    if len(table):
        table["p_holm"] = tracks.holm(table.p.fillna(1.0).to_numpy())
    return table


# ----- high-volatility classification --------------------------------------------------------


def platt(margin, label):
    """Logistic map from a margin (log forecast minus log threshold) to a probability."""
    label = np.asarray(label, dtype=int)
    if label.min() == label.max():
        return None
    return LogisticRegression(C=1e6, max_iter=1000).fit(
        np.asarray(margin, dtype=float).reshape(-1, 1), label
    )


def add_classifier_probabilities(frames_by_h, models_by_h, loader, names):
    """Join the dedicated classifiers' probabilities, when every fold of a horizon has them.

    `loader(horizon, fold)` returns a frame keyed by asset and timestamp with one probability
    column per name, or None. The columns are stored as `direct_<name>`; `add_classification`
    then uses the probability itself (its log-odds as the score), with no further mapping.
    """
    frames_by_h, models_by_h = dict(frames_by_h), dict(models_by_h)
    for h, frame in frames_by_h.items():
        parts = [loader(h, fold) for fold in sorted(frame.fold.unique())]
        if any(part is None for part in parts):
            continue
        probs = pd.concat(parts, ignore_index=True)[ed.KEYS + list(names)]
        merged = frame.merge(
            probs.rename(columns={n: f"direct_{n}" for n in names}),
            on=ed.KEYS,
            how="left",
            validate="one_to_one",
        )
        if merged[[f"direct_{n}" for n in names]].isna().any().any():
            raise ValueError(f"classifier probabilities do not cover the scored rows (H = {h})")
        frames_by_h[h] = merged
        models_by_h[h] = list(models_by_h[h]) + list(names)
    return frames_by_h, models_by_h


def add_classification(frames_by_h, models_by_h, train, calibration=None):
    """Add to every scored row, per forecast: `score_<m>` (how far the log forecast is above the
    asset's log threshold), `alert_<m>` (the 10 % highest scores of its fold) and `prob_<m>`.

    The label is "realized volatility above the asset's 90th training percentile", so a forecast
    is turned into a score by comparing it with that same threshold. Probabilities come from a
    one-variable logistic map fitted on rows that are out of sample for the forecast and earlier
    than the scored fold: for the baseline (nothing is fitted) the fold's own training rows; for
    a model the scored rows of the earlier folds, so the first fold has no probability.
    `calibration` gives those earlier rows when they are not in `frames_by_h` (the final run:
    {horizon: frame with score_<m> and label_high}).
    """
    out = {}
    for h, frame in frames_by_h.items():
        frame = frame.copy()
        names = [BASELINE] + list(models_by_h[h])
        direct = [n for n in names if f"direct_{n}" in frame]
        for name in names:
            if name in direct:
                p = frame[f"direct_{name}"].clip(1e-9, 1 - 1e-9)
                frame[f"score_{name}"] = np.log(p / (1 - p))
            else:
                column = "base" if name == BASELINE else name
                frame[f"score_{name}"] = frame[column] - frame.log_threshold
            frame[f"alert_{name}"] = False
            frame[f"prob_{name}"] = frame[f"direct_{name}"] if name in direct else np.nan
        folds = sorted(frame.fold.unique())
        for i, fold in enumerate(folds):
            rows = (frame.fold == fold).to_numpy()
            for name in names:
                frame.loc[rows, f"alert_{name}"] = em.alerts(
                    frame.loc[rows, f"score_{name}"].to_numpy(), ALERT_RATE
                )
                if name in direct:
                    continue
                if name == BASELINE:
                    tr = train[(h, fold)]
                    fitted = platt(tr.base - tr.log_threshold, tr.label_high)
                elif calibration is not None and name in calibration.get(h, {}):
                    earlier = calibration[h][name]
                    fitted = platt(earlier.score, earlier.label_high)
                else:
                    earlier = frame[frame.fold.isin(folds[:i])]
                    fitted = (
                        platt(earlier[f"score_{name}"], earlier.label_high)
                        if len(earlier)
                        else None
                    )
                if fitted is not None:
                    frame.loc[rows, f"prob_{name}"] = fitted.predict_proba(
                        frame.loc[rows, [f"score_{name}"]].to_numpy()
                    )[:, 1]
        out[h] = frame
    return out


def classification_rows(part, name):
    prob = part[f"prob_{name}"]
    with_prob = prob.notna().to_numpy()
    scores = em.classification_scores(
        part.label_high, part[f"score_{name}"], extreme=part.label_extreme, rate=ALERT_RATE
    )
    row = {"model": name, **scores}
    if with_prob.any():
        sub = part[with_prob]
        cal = em.classification_scores(
            sub.label_high, sub[f"score_{name}"], prob=sub[f"prob_{name}"]
        )
        row.update(
            {
                k: cal[k]
                for k in (
                    "brier",
                    "brier_skill",
                    "ece",
                    "mean_forecast",
                    "calibration_intercept",
                    "calibration_slope",
                )
            }
        )
        row["prevalence_calibrated_rows"] = cal["prevalence"]
        row["n_calibrated_rows"] = cal["n"]
    return row


def classification_tables(frames_by_h, models_by_h):
    """(per fold, mean over folds, breakdowns pooled over folds, reliability bins)."""
    by_fold, groups, reliability = [], [], []
    for h, frame in frames_by_h.items():
        names = [BASELINE] + list(models_by_h[h])
        for fold, part in frame.groupby("fold"):
            by_fold += [{"horizon": h, "fold": fold, **classification_rows(part, n)} for n in names]
        for group in GROUPS:
            for level, part in frame.groupby(group, observed=True):
                for name in names:
                    label = part.label_high.to_numpy(bool)
                    flagged = part[f"alert_{name}"].to_numpy(bool)
                    score = part[f"score_{name}"]
                    groups.append(
                        {
                            "horizon": h,
                            "group": group,
                            "level": str(level),
                            "model": name,
                            "n": len(part),
                            "positives": int(label.sum()),
                            "prevalence": float(label.mean()),
                            "pr_auc": em.pr_auc(label, score) if label.sum() >= 10 else np.nan,
                            "alert_share": float(flagged.mean()),
                            "recall_at_alert_rate": (
                                float(flagged[label].mean()) if label.any() else np.nan
                            ),
                            "precision_at_alert_rate": (
                                float(label[flagged].mean()) if flagged.any() else np.nan
                            ),
                        }
                    )
        for name in names:
            sub = frame[frame[f"prob_{name}"].notna()]
            if len(sub):
                table = em.reliability_table(sub.label_high, sub[f"prob_{name}"])
                reliability.append(table.assign(horizon=h, model=name, folds=sub.fold.nunique()))
    by_fold = pd.DataFrame(by_fold)
    numeric = [c for c in by_fold.select_dtypes("number").columns if c not in ("horizon",)]
    summary = by_fold.groupby(["horizon", "model"])[numeric].mean().reset_index()
    summary["folds"] = by_fold.groupby(["horizon", "model"]).fold.nunique().to_numpy()
    if "brier" in by_fold:
        summary["folds_with_probability"] = (
            by_fold.groupby(["horizon", "model"]).brier.count().to_numpy()
        )
    reliability = pd.concat(reliability, ignore_index=True) if reliability else pd.DataFrame()
    return by_fold, summary, pd.DataFrame(groups), reliability


def coverage_table(frames_by_h, assets):
    """Scored rows and trading days per asset and horizon, and whether the asset is readable:
    "unevaluable" without a scored row, "thin" below THIN_SCORE_DAYS scored days per fold."""
    rows = []
    for h, frame in frames_by_h.items():
        folds = frame.fold.nunique()
        for asset in assets:
            part = frame[frame.asset == asset]
            days = int(part.timestamp.dt.normalize().nunique())
            status = (
                "unevaluable"
                if part.empty
                else "thin"
                if days < THIN_SCORE_DAYS * folds
                else "evaluable"
            )
            rows.append(
                {
                    "horizon": h,
                    "asset": asset,
                    "scored_rows": len(part),
                    "scored_days": days,
                    "positives": int(part.label_high.sum()),
                    "base_observed_share": (
                        float(part.base_observed.mean()) if len(part) else np.nan
                    ),
                    "status": status,
                }
            )
    return pd.DataFrame(rows)
