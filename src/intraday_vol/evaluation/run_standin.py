"""Cheap development forecasts: the baseline and HAR-RV on the protocol's folds, in seconds.

    .venv/bin/python -m intraday_vol.evaluation.run_standin

Writes `data/processed/evaluation/standin/pred_h{h}_{fold}.parquet` (asset, timestamp, rv, y, base,
har), the layout of the extra studies' forecast files. HAR-RV is the benchmark of the extra studies
(`extras.tracks.har_table`, `fit_har`: ordinary least squares on seven past-volatility
terms), refitted here on each fold's training rows. It needs no predictor table and no boosted
model, so it lets every evaluation table and figure be produced and checked on real development
rows before the heavy forecasts exist. July is never read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from intraday_vol.config import load_configs
from intraday_vol.evaluation import data as ed
from intraday_vol.evaluation import regime as rg
from intraday_vol.extras import tracks


def main():
    cfg, _ = load_configs()
    bars = ed.dev_bars(cfg)
    vol = rg.vol_table(bars)
    out_dir = ed.SOURCES["standin"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for h in ed.HORIZONS:
        table = tracks.har_table(bars, h)
        for frames in ed.fold_frames(h, bars=bars, vol=vol):
            train = pd.concat([frames.train, tracks.join_har(frames.train, table)], axis=1)
            score = pd.concat([frames.score, tracks.join_har(frames.score, table)], axis=1)
            out = frames.score[ed.KEYS + ["rv", "y", "base"]].copy()
            out["har"] = tracks.fit_har(train, score, ed.POLICY.epsilon)
            out.to_parquet(out_dir / f"pred_h{h}_{frames.fold}.parquet", index=False)
            rmse = {
                c: round(float(np.sqrt(np.mean((out.y - out[c]) ** 2))), 4) for c in ("base", "har")
            }
            print(h, frames.fold, len(out), "rows, RMSE of log RV:", rmse, flush=True)


if __name__ == "__main__":
    main()
