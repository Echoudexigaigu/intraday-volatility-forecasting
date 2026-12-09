"""Helpers the notebooks share: repository root, active build, figures, tables."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

from intraday_vol.data.ingest import active_build
from intraday_vol.features.build import feature_dir, load_feature_table


def project_root():
    for p in (Path.cwd(), *Path.cwd().parents):
        if (p / "configs/experiment.yaml").is_file() and (p / "src").is_dir():
            return p
    raise RuntimeError("Start Jupyter from the repository or notebooks directory")


def context():
    root = project_root()
    cfg = yaml.safe_load((root / "configs/experiment.yaml").read_text())
    settings = yaml.safe_load((root / "configs/modeling.yaml").read_text())
    build = active_build(root, cfg)
    return root, cfg, settings, build


def development_table():
    root, cfg, settings, build = context()
    table, groups = load_feature_table(feature_dir(root, cfg, build.name))
    cutoff = pd.Timestamp(cfg["validation"]["final_test_start"], tz=cfg["data"]["timezone"])
    return table.loc[table.timestamp < cutoff].reset_index(drop=True), groups


def figure(fig, name):
    root = project_root()
    folder = root / "results/figures/modeling"
    folder.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(folder / (name + ".png"), dpi=170, bbox_inches="tight")
    plt.show()


def save_table(d, name):
    path = project_root() / "results/notebooks" / (name + ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(path, index=False)
    return path


def reports_dir():
    return project_root() / "validation_part" / "reports"


def show_table(name, index=True, columns=None, digits=4):
    """Display a results table (a CSV written by the report scripts)."""
    from IPython.display import display

    table = pd.read_csv(reports_dir() / f"{name}.csv")
    if columns:
        table = table[columns]
    styled = table.style.format(precision=digits)
    display(styled if index else styled.hide(axis="index"))


def show_figure(name):
    """Display a results figure (a PNG written by the report scripts)."""
    from IPython.display import Image, display

    display(Image(filename=str(reports_dir() / f"{name}.png")))


def show_frozen():
    """The model chosen for each horizon before the final period (the frozen files)."""
    from IPython.display import display

    rows = []
    for h in (5, 15, 30):
        frozen = json.loads((reports_dir().parent / "frozen" / f"h{h}.json").read_text())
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
