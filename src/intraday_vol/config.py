"""Paths and configuration files, in one place (replaces per-script `sys.path` and ROOT lines)."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_configs(root=ROOT):
    """(experiment settings, modeling settings) as plain dictionaries."""
    root = Path(root)
    return (
        yaml.safe_load((root / "configs" / "experiment.yaml").read_text(encoding="utf-8")),
        yaml.safe_load((root / "configs" / "modeling.yaml").read_text(encoding="utf-8")),
    )
