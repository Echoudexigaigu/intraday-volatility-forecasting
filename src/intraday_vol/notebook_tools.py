"""Helpers the notebooks share: they display saved tables and figures from `results/`."""

import json
from pathlib import Path

import pandas as pd


def project_root():
    for p in (Path.cwd(), *Path.cwd().parents):
        if (p / "configs/experiment.yaml").is_file() and (p / "src").is_dir():
            return p
    raise RuntimeError("Start Jupyter from the repository or notebooks directory")


def results_dir():
    return project_root() / "results"


def show_table(name, index=True, columns=None, digits=4):
    """Display a results table, `results/<stage>/<name>.csv` (written by the report scripts)."""
    from IPython.display import display

    table = pd.read_csv(results_dir() / f"{name}.csv")
    if columns:
        table = table[columns]
    styled = table.style.format(precision=digits)
    display(styled if index else styled.hide(axis="index"))


def show_figure(name):
    """Display a results figure, `results/<stage>/<name>.png`."""
    from IPython.display import Image, display

    display(Image(filename=str(results_dir() / f"{name}.png")))


def show_frozen():
    """The model chosen for each horizon before the final period (`configs/frozen/`)."""
    from IPython.display import display

    rows = []
    for h in (5, 15, 30):
        frozen = json.loads((project_root() / "configs" / "frozen" / f"h{h}.json").read_text())
        spec = frozen["spec"]
        rows.append(
            {
                "horizon": h,
                "model": spec["model"],
                "members": ", ".join(spec.get("members", [])),
                "strategy": spec["strategy"],
                "features": spec["features"],
                "zero_rv": frozen["zero_rv"],
                "epsilon": frozen["epsilon"],
                "mean_fold_rmse_log": frozen["mean_fold_rmse_log"],
            }
        )
    display(pd.DataFrame(rows))
