"""Notebook-facing experiment interface. No work at import time."""

import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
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


def run_regression(label, enabled=False, **options):
    """Launch exact CLI, stream logs, store explicit result pointer for this notebook.
    Reopening a notebook loads only a matching build and requested arguments.
    """
    root, cfg, settings, build = context()
    if not label.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid run label")
    pointer = root / "results/logs/notebook_runs" / (label + ".json")
    argv = []
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            argv.append(flag)
        elif value is not None and value is not False:
            argv.extend([flag, *map(str, value if isinstance(value, (list, tuple)) else [value])])
    signature = {
        "build": build.name,
        "argv": argv,
        "settings": settings,
        "experiment_config": cfg,
        "selected": yaml.safe_load((root / "configs/selected_features.yaml").read_text()),
    }
    # JSON converts numeric YAML mapping keys (e.g. horizon 5) to strings.
    # Compare the same JSON representation when writing and reloading pointers.
    signature = json.loads(json.dumps(signature))
    if enabled:
        env = dict(
            os.environ,
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS=str(options.get("n_jobs", settings["n_jobs"])),
            NUMEXPR_NUM_THREADS=str(options.get("n_jobs", settings["n_jobs"])),
            PYTHONUNBUFFERED="1",
        )
        pointer.parent.mkdir(parents=True, exist_ok=True)
        log = pointer.with_suffix(".log")
        with (
            log.open("w") as handle,
            subprocess.Popen(
                [sys.executable, "-u", "-m", "intraday_vol.models.run_regression", *argv],
                cwd=root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            ) as proc,
        ):
            key = None
            for line in proc.stdout:
                print(line, end="", flush=True)
                handle.write(line)
                handle.flush()
                if line.startswith("RUN "):
                    key = line.split()[1]
            if proc.wait() != 0 or key is None:
                raise RuntimeError(f"Regression failed; see {log}")
        pointer.write_text(json.dumps({"signature": signature, "key": key}, indent=2))
    if not pointer.exists():
        print(f"No saved run for {label}; enable its run switch first.")
        return None
    info = json.loads(pointer.read_text())
    if info["signature"] != signature:
        print(f"Saved run {label} does not match active build/configuration/options.")
        return None
    out = root / "results/regression" / info["key"]
    if not (out / "summary.csv").exists():
        print("Missing completed summary:", out)
        return None
    return out


def metrics(out, group="overall"):
    if out is None:
        return pd.DataFrame()
    d = pd.read_csv(Path(out) / "summary.csv")
    return d if group is None else d.loc[d.group == group].copy()


def prediction(out, fold, horizon, features, model, strategy):
    if out is None:
        return None
    path = (
        project_root()
        / "results/predictions"
        / Path(out).name
        / (f"{fold}_h{horizon}_{features}_{model}_{strategy}.parquet")
    )
    if not path.exists():
        print("Prediction file unavailable:", path)
        return None
    return pd.read_parquet(path)


def model_bars(d, metric="rmse_log", name="model_comparison"):
    d = d.loc[d.strategy != "benchmark"]
    if d.empty:
        return
    g = sns.catplot(
        data=d,
        x="model",
        y=metric,
        hue="strategy",
        col="horizon",
        row="features",
        kind="bar",
        errorbar=None,
        sharey=False,
        height=3,
        aspect=1.05,
    )
    g.set_axis_labels("", metric)
    g.figure.suptitle(
        "Mean of development folds" if not (d.fold == "july_test").all() else "July test", y=1.01
    )
    figure(g.figure, name)


def save_table(d, name):
    path = project_root() / "results/notebooks" / (name + ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(path, index=False)
    return path
