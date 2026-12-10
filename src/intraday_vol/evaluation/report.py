"""Write the evaluation tables (and figures) of one forecast source.

    python -m intraday_vol.evaluation.run_standin       # once: cheap forecasts
    python -m intraday_vol.evaluation.report standin    # every table, on baseline and HAR
    python -m intraday_vol.evaluation.report development  # the team's models, development
    python -m intraday_vol.evaluation.report final      # July, after the single final run

Tables go to `results/evaluation/<source>/` and figures beside them. "standin" and "development"
read rows before July only. "final" refuses to start before `results/final/LOCK.json` exists.
"""

from __future__ import annotations

import argparse

import pandas as pd

from intraday_vol.config import ROOT, load_configs
from intraday_vol.evaluation import data as ed
from intraday_vol.evaluation import evaluate as ev
from intraday_vol.evaluation import run_classifiers as rc

OUT = ROOT / "results" / "evaluation"
PAIRS = {
    "standin": [("har", "base")],
    "development": [
        ("frozen", "base"),
        ("frozen", "har"),
        ("xgboost", "ridge"),
        ("frozen", "xgboost"),
    ],
    "final": [("frozen", "base")],
}


def final_calibration(horizons):
    """Out-of-sample development rows of the frozen model, to map its July score to a
    probability; empty when the development forecasts are not on this machine."""
    try:
        frames_by_h, models_by_h, train = ev.pooled("development", horizons)
    except FileNotFoundError:
        return {}
    scored = ev.add_classification(frames_by_h, models_by_h, train)
    return {
        h: {"frozen": f[["label_high"]].assign(score=f["score_frozen"])} for h, f in scored.items()
    }


def write(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.6g")
    print("wrote", path.relative_to(ROOT), table.shape, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("source", choices=["standin", "development", "final"])
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args()
    out = OUT / a.source
    cfg, _ = load_configs()
    frames_by_h, models_by_h, train = ev.pooled(a.source)
    calibration = final_calibration(ed.HORIZONS) if a.source == "final" else None
    regression_models = dict(models_by_h)
    if a.source != "final":  # dedicated classifiers, development only, when they were run
        frames_by_h, models_by_h = ev.add_classifier_probabilities(
            frames_by_h, models_by_h, rc.load, rc.NAMES
        )
    frames_by_h = ev.add_classification(frames_by_h, models_by_h, train, calibration)

    write(ev.coverage_table(frames_by_h, cfg["data"]["assets"]), out / "coverage.csv")
    by_fold, overall, groups = ev.regression_tables(frames_by_h, regression_models)
    write(by_fold, out / "regression-by-fold.csv")
    write(overall, out / "regression-overall.csv")
    for group in ev.GROUPS:
        write(
            groups[groups.group == group].drop(columns="group"),
            out / f"regression-by-{group.replace('_', '-')}.csv",
        )
    write(ev.significance_table(frames_by_h, PAIRS[a.source]), out / "significance.csv")
    c_fold, c_summary, c_groups, reliability = ev.classification_tables(frames_by_h, models_by_h)
    write(c_fold, out / "classification-by-fold.csv")
    write(c_summary, out / "classification-overall.csv")
    for group in ev.GROUPS:
        write(
            c_groups[c_groups.group == group].drop(columns="group"),
            out / f"classification-by-{group.replace('_', '-')}.csv",
        )
    write(reliability, out / "classification-reliability.csv")
    regimes = pd.concat(
        [
            f.groupby(["fold", "regime", "regime_fixed"])
            .agg(rows=("rv", "size"), days=("timestamp", lambda s: s.dt.normalize().nunique()))
            .reset_index()
            .assign(horizon=h)
            for h, f in frames_by_h.items()
        ]
    )
    write(regimes, out / "regime-rows.csv")
    if not a.no_figures:
        from intraday_vol.evaluation import figures

        figures.draw(a.source, out, frames_by_h, regression_models)


if __name__ == "__main__":
    main()
