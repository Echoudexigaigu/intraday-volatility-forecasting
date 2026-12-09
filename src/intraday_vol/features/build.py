"""Assemble the Section 4 predictor table for all assets.

One row per (asset, timestamp) on the regular-session grid of the published
preprocessing build. Every value is computed from bars at or before that
minute. Join to `features/targets.parquet` on both keys; rows whose strict
label is missing (no forecast origin) are dropped at modeling time.
"""

import json
from pathlib import Path

import pandas as pd

from intraday_vol.features.activity import activity_features
from intraday_vol.features.calendar import calendar_features
from intraday_vol.features.cross_asset import cross_asset_features
from intraday_vol.features.liquidity import liquidity_features
from intraday_vol.features.panel import SessionPanel
from intraday_vol.features.price import price_features

KEYS = ["asset", "timestamp"]
BUILDERS = {
    "price": price_features,
    "activity": activity_features,
    "liquidity": liquidity_features,
    "calendar": calendar_features,
}


def feature_config(cfg, **overrides):
    """Feature settings from experiment.yaml, plus the session open time."""
    fcfg = {**cfg["features"], "session_open": cfg["data"]["session_open"]}
    fcfg.update(overrides)
    return fcfg


def asset_features(bars, fcfg):
    """Own-asset features (price, activity, liquidity, calendar) for one asset."""
    bars = bars.sort_values("timestamp").reset_index(drop=True)
    panel = SessionPanel(bars["timestamp"], fcfg["session_open"])
    columns, groups = {}, {}
    for group, builder in BUILDERS.items():
        for name, values in builder(bars, panel, fcfg).items():
            columns[name] = values
            groups[name] = group
    return pd.concat([bars[KEYS], pd.DataFrame(columns)], axis=1), groups


def build_feature_table(bars_by_asset, fcfg):
    """Return (table, groups): the predictor table and a feature -> group map."""
    frames = []
    for bars in bars_by_asset.values():
        frame, groups = asset_features(bars, fcfg)
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    cross = cross_asset_features(table, fcfg)
    table = table.merge(cross, on=KEYS, how="left", validate="one_to_one")
    groups.update({c: "cross_asset" for c in cross.columns if c not in KEYS})
    names = [c for c in table.columns if c not in KEYS]
    table[names] = table[names].astype("float32")
    return table, groups


def load_bars(run_dir, assets):
    return {a: pd.read_parquet(Path(run_dir) / "bars" / f"{a}.parquet") for a in assets}


def feature_dir(root, cfg, build_id):
    """Feature tables are stored per preprocessing build, outside Git."""
    return Path(root) / cfg["data"]["feature_dir"] / "builds" / build_id


def save_feature_table(table, groups, fcfg, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_dir / "predictors.parquet", index=False)
    manifest = {"rows": len(table), "groups": groups, "config": {k: v for k, v in fcfg.items()}}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_feature_table(out_dir):
    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    return pd.read_parquet(out_dir / "predictors.parquet"), manifest["groups"]


# ----- development rows only: no row of the final period is ever read ----------------------------


def period_end(cfg, include_test):
    """End of the rows an analysis may read: the start of the final period, or its end."""
    key = "final_test_end_exclusive" if include_test else "final_test_start"
    return pd.Timestamp(cfg["validation"][key], tz=cfg["data"]["timezone"])


def dev_bars(run_dir, cfg, include_test=False, columns=None):
    """Bars per asset up to `period_end`; the parquet filter keeps later rows out of memory."""
    end = period_end(cfg, include_test)
    out = {}
    for asset in cfg["data"]["assets"]:
        out[asset] = pd.read_parquet(
            Path(run_dir) / "bars" / f"{asset}.parquet",
            columns=columns,
            filters=[("timestamp", "<", end)],
        )
        assert out[asset].timestamp.max() < end
    return out


def feature_cache(run_dir, cfg, include_test=False, root=None):
    """The predictor table of the development rows, cached beside the feature directory.

    One table for every study and for the feature selection, built once per preprocessing build
    from the bars before the final period (outside Git). Features use only past minutes, so these
    rows equal the same rows of a table built on all the bars.
    """
    from intraday_vol.config import ROOT

    directory = feature_dir(root or ROOT, cfg, Path(run_dir).name)
    stem = "predictors_final" if include_test else "predictors_dev"
    path, groups_path = directory / f"{stem}.parquet", directory / f"{stem}_groups.json"
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        table, groups = build_feature_table(
            dev_bars(run_dir, cfg, include_test), feature_config(cfg)
        )
        table.to_parquet(path, index=False)
        groups_path.write_text(json.dumps(groups), encoding="utf-8")
    return pd.read_parquet(path), json.loads(groups_path.read_text(encoding="utf-8"))
