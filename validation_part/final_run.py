"""Run the frozen configurations once on the final period (or, to test the path, on a fold).

    # the one final run (evaluation owner; refuses a second run):
    .venv/bin/python validation_part/final_run.py --final-test
    # the same code path on a development fold, nothing locked, for a check:
    .venv/bin/python validation_part/final_run.py --dry-fold fold_4

Reads validation_part/frozen/h{5,15,30}.json (written by report_study.py select), fits each
frozen model on all rows whose window ends before the final period (feature selection, scaling,
tuning and early stopping inside that training part, as in every development fold), scores the
final period on the common support, and writes metrics and predictions to results/final/.
The final run needs the raw data and a feature table that reaches the final period; it builds
both from the current preprocessing build. `results/final/LOCK.json` records the first run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from validation_part import model_study as ms  # noqa: E402

FROZEN = ROOT / "validation_part" / "frozen"
OUT = ROOT / "results" / "final"
FINAL_FOLD = "july_test"


def check_frozen_inputs():
    """The frozen files name the settings file (hash) and the build they were chosen on."""
    build = json.loads((ROOT / "data/processed/CURRENT.json").read_text())["build_id"]
    digest = hashlib.sha256((ROOT / "configs/modeling.yaml").read_bytes()).hexdigest()
    for h in (5, 15, 30):
        frozen = json.loads((FROZEN / f"h{h}.json").read_text())
        if frozen["settings_sha256"] != digest:
            sys.exit(f"refused: configs/modeling.yaml changed since h{h}.json was frozen")
        if frozen["build_id"] != build:
            sys.exit(f"refused: the active build is {build}, h{h}.json was frozen on "
                     f"{frozen['build_id']}")


def run_horizon(h, fold, final, jobs):
    frozen = json.loads((FROZEN / f"h{h}.json").read_text())
    spec = frozen["spec"]
    for _name, ctx in ms.fold_contexts(h, frozen["policy"], jobs, include_test=final,
                                       only=[fold]):
        rows = [ctx.baseline_row()]
        pred = None
        if frozen["choice"] == "model":
            if spec["model"] == "ensemble":   # frozen in stage 04 (D-025): mean of ridge, XGBoost
                assert tuple(spec["members"]) == ms.ENSEMBLE_MEMBERS
                rows.append(ctx.ensemble(spec["strategy"], spec["features"]))
            else:
                rows.append(ctx.candidate(spec["model"], spec["strategy"], spec["features"]))
            pred = ctx.last_result
        out = pd.DataFrame(rows).assign(horizon=h, fold=fold, frozen_choice=frozen["choice"])
        return out, pred, ctx


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--final-test", action="store_true", help="the one final run")
    p.add_argument("--dry-fold", choices=["fold_1", "fold_2", "fold_3", "fold_4"])
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.final_test == bool(a.dry_fold):
        p.error("give exactly one of --final-test or --dry-fold")
    final = a.final_test
    out_dir = OUT if final else ROOT / "data" / "processed" / "stage02" / "dry_run"
    lock = OUT / "LOCK.json"
    if final and lock.exists():
        sys.exit(f"refused: the final run already happened, see {lock}")
    check_frozen_inputs()  # before the lock: a mismatch must not use up the one run
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    if final:  # written first, so an interrupted run cannot be silently repeated
        lock.write_text(json.dumps({"commit": commit, "user": os.environ.get("USER")}) + "\n")
    fold = FINAL_FOLD if final else a.dry_fold
    frames = []
    for h in (5, 15, 30):
        metrics, pred, ctx = run_horizon(h, fold, final, a.jobs)
        frames.append(metrics)
        if pred is not None:
            pred.assign(horizon=h, baseline=ctx.base).to_parquet(
                out_dir / f"predictions_h{h}.parquet", index=False)
        print(metrics[["horizon", "model", "strategy", "features", "rmse_log", "r2_vs_base",
                       "qlike_direct", "spearman"]].round(4).to_string(index=False), flush=True)
    pd.concat(frames).to_csv(out_dir / "metrics.csv", index=False)
    print("wrote", out_dir / "metrics.csv")


if __name__ == "__main__":
    main()
