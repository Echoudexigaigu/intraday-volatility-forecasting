import json
from pathlib import Path


def discover_files(raw_dir, assets):
    if not assets or isinstance(assets, str):
        raise ValueError("Configure a non-empty list of assets")
    if any(not isinstance(a, str) or not a or a != Path(a).name for a in assets):
        raise ValueError("Invalid asset name")
    if len(set(assets)) != len(assets):
        raise ValueError("Duplicate assets in configuration")
    paths = [Path(raw_dir) / f"{a}.csv" for a in assets]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing input CSVs: {missing}")
    return paths


def active_build(root, config):
    """Resolve the published snapshot once at the beginning of a consumer run."""
    directory = Path(root) / config["data"]["processed_dir"]
    manifest = json.loads((directory / "CURRENT.json").read_text(encoding="utf-8"))
    return directory / "builds" / manifest["build_id"]
