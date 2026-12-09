import csv
from itertools import islice

import numpy as np
import pandas as pd

BLOCKS = {"trade": 0, "bid": 9, "ask": 18}
FIELDS = ["Dates", "Open", "Close", "High", "Low", "Value", "Volume", "Number Ticks"]
NAMES = ["open", "close", "high", "low", "value", "volume", "ticks"]


def parse_csv(path, timezone):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        metadata = list(islice(csv.reader(stream), 4))
    if len(metadata) != 4 or any(len(metadata[i]) < 26 for i in (0, 2, 3)):
        raise ValueError(f"{path.name}: incomplete four-row CSV header")
    header, _, tickers, fields = metadata
    for name, start in BLOCKS.items():
        if header[start + 1].strip().lower() != name or fields[start : start + 8] != FIELDS:
            raise ValueError(f"{path.name}: unexpected {name} columns")
        if tickers[start].strip().split()[:1] != [path.stem]:
            raise ValueError(f"{path.name}: mismatched {name} ticker {tickers[start]!r}")
    raw = pd.read_csv(path, skiprows=4, header=None, dtype=str, keep_default_na=False)
    if raw.shape[1] < 26:
        raise ValueError(f"{path.name}: expected at least 26 data columns")
    blocks, quality = {}, {}
    for name, start in BLOCKS.items():
        frame = raw.iloc[:, start : start + 8].copy()
        frame.columns = ["timestamp", *[f"{name}_{k}" for k in NAMES]]
        frame = frame.replace(r"^\s*$", pd.NA, regex=True).dropna(how="all")
        dates = frame.pop("timestamp").astype("string").str.strip()
        iso = pd.to_datetime(dates, format="%Y-%m-%d %H:%M:%S", errors="coerce")
        us = pd.to_datetime(dates.where(iso.isna()), format="%m/%d/%y %H:%M", errors="coerce")
        local = iso.fillna(us)
        times = local.dt.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
        quality[f"{name}_invalid_timestamp"] = int(times.isna().sum())
        quality[f"{name}_dst_invalid"] = int((local.notna() & times.isna()).sum())
        quality[f"{name}_subminute_rows"] = int(times.dt.second.fillna(0).ne(0).sum())
        numbers = frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        failed = frame.notna() & numbers.isna()
        quality[f"{name}_bad_numeric_cells"] = int(failed.sum().sum())
        quality[f"{name}_bad_numeric_rows"] = int(failed.any(axis=1).sum())
        unknown_time = times.isna() & ~dates.eq("#NAME?").fillna(False)
        quality[f"{name}_unexpected_bad_time"] = int(unknown_time.sum())
        numbers["timestamp"] = times.dt.tz_convert("UTC").dt.floor("min").dt.tz_convert(timezone)
        numbers = numbers.dropna(subset=["timestamp"])
        before = len(numbers)
        numbers = numbers.drop_duplicates()
        quality[f"{name}_identical_duplicates"] = before - len(numbers)
        if numbers["timestamp"].duplicated().any():
            raise ValueError(f"{path.name}: conflicting {name} bars within one minute")
        blocks[name] = numbers.set_index("timestamp").sort_index()
    return blocks, quality
