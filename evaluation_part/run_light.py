"""Cheap development forecasts: the baseline and HAR-RV on the protocol's folds, in seconds.

    .venv/bin/python evaluation_part/run_light.py

Writes `data/processed/evaluation/light/pred_h{h}_{fold}.parquet` (asset, timestamp, rv, y, base,
har), the layout of the validation owner's stage 04 files. HAR-RV is his benchmark
(`validation_part.tracks.har_table`, `fit_har`: ordinary least squares on seven past-volatility
terms), refitted here on each fold's training rows. It needs no predictor table and no boosted
model, so it lets every evaluation table and figure be produced and checked on real development
rows before the heavy forecasts exist. July is never read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation_part import data as ed  # noqa: E402
from evaluation_part import regime as rg  # noqa: E402
from validation_part import tracks  # noqa: E402
from validation_part.protocol import load_configs  # noqa: E402


def main():
    cfg, _ = load_configs()
    bars = ed.dev_bars(cfg)
    vol = rg.vol_table(bars)
    out_dir = ed.SOURCES["light"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for h in ed.HORIZONS:
        table = tracks.har_table(bars, h)
        for frames in ed.fold_frames(h, bars=bars, vol=vol):
            train = pd.concat([frames.train, tracks.join_har(frames.train, table)], axis=1)
            score = pd.concat([frames.score, tracks.join_har(frames.score, table)], axis=1)
            out = frames.score[ed.KEYS + ["rv", "y", "base"]].copy()
            out["har"] = tracks.fit_har(train, score, ed.POLICY.epsilon)
            out.to_parquet(out_dir / f"pred_h{h}_{frames.fold}.parquet", index=False)
            rmse = {c: round(float(np.sqrt(np.mean((out.y - out[c]) ** 2))), 4)
                    for c in ("base", "har")}
            print(h, frames.fold, len(out), "rows, RMSE of log RV:", rmse, flush=True)


if __name__ == "__main__":
    main()
