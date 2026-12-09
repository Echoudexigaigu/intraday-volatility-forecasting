"""Paths and configuration files, in one place (replaces per-script `sys.path` and ROOT lines)."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "experiment.yaml"
MODELING = ROOT / "configs" / "modeling.yaml"


def load_configs():
    """(experiment settings, modeling settings) as plain dictionaries."""
    return (
        yaml.safe_load(CONFIG.read_text(encoding="utf-8")),
        yaml.safe_load(MODELING.read_text(encoding="utf-8")),
    )
