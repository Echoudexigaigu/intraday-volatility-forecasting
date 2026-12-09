"""Stage 02 tables, figures and frozen files, from the CSVs that run_study.py wrote.

    .venv/bin/python validation_part/report_study.py policy   # D-017: choose the policy
    .venv/bin/python validation_part/report_study.py select   # D-016, tables, figures, frozen files
    .venv/bin/python validation_part/report_study.py quotes   # trade-only against trade-plus-quote
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from validation_part import model_study as ms  # noqa: E402
from validation_part.run_study import collect  # noqa: E402

OUT = ROOT / "validation_part" / "reports"
FROZEN = ROOT / "validation_part" / "frozen"
HORIZONS = [5, 15, 30]


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def stage_policy():
    probe = collect("policy")
    choice, mean, tied = ms.choose_policy(probe)
    table = probe.groupby("policy").agg(
        rmse_log_reference=("rmse_log_reference", "mean"),
        rmse_log_reference_sd=("rmse_log_reference", "std"),
        qlike_direct=("qlike_direct", "mean"), n_cells=("fold", "size")).reindex(list(ms.POLICIES))
    table["tied_with_best"] = table.index.isin(tied)
    table.round(6).to_csv(OUT / "02-policy.csv")
    (OUT / "02-policy-choice.json").write_text(json.dumps(
        {"policy": choice, "zero_rv": ms.POLICIES[choice].zero_rv,
         "epsilon": ms.POLICIES[choice].epsilon, "tied": tied, "rule": "D-017",
         "code_commit": git("rev-parse", "HEAD")}, indent=2) + "\n")
    print(table.round(5).to_string())
    print("chosen", choice, "tied", tied)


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
        model, strategy, features = chosen
        spec = {"model": model, "strategy": strategy, "features": features}
        row = table.set_index(["model", "strategy", "features"]).loc[chosen]
        frozen = {"horizon": h, "spec": spec, "policy": policy["policy"],
                  "zero_rv": policy["zero_rv"], "epsilon": policy["epsilon"],
                  "mean_fold_rmse_log": float(row.mean_rmse),
                  "rule": "D-016", "selection_code_commit": git("rev-parse", "HEAD"),
                  "settings_file": "configs/modeling.yaml", "build_id":
                  json.loads((ROOT / "data/processed/CURRENT.json").read_text())["build_id"]}
        (FROZEN / f"h{h}.json").write_text(json.dumps(frozen, indent=2) + "\n")
        print(h, "frozen", spec, round(float(row.mean_rmse), 5))
    pd.concat(ranking).to_csv(OUT / "02-ranking.csv", index=False)


if __name__ == "__main__":
    {"policy": stage_policy, "select": stage_select}[sys.argv[1]]()
