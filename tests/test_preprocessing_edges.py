"""Regression cases for boundaries and the distinction between observation and a proxy."""

import csv

import numpy as np
import pandas as pd
import pytest

from intraday_vol.data.clean import clean_bars
from intraday_vol.data.ingest import discover_files
from intraday_vol.data.parse import BLOCKS, FIELDS, NAMES, parse_csv
from intraday_vol.features.targets import make_targets


def test_clock_windows_do_not_cross_missing_minute_close_or_asset():
    rows = []
    for asset in ("A", "B"):
        for day, times in [
            ("2021-01-04", ["15:56", "15:57", "15:58", "15:59"]),
            ("2021-01-05", ["09:30", "09:32", "09:33"]),
        ]:
            for i, time in enumerate(times):
                rows.append((asset, pd.Timestamp(f"{day} {time}", tz="America/New_York"), 10 + i))
    bars = pd.DataFrame(rows, columns=["asset", "timestamp", "trade_close"])
    bars["has_trade"] = True
    bars["excluded_interval"] = False
    bars["price_for_limited_rv"] = bars.trade_close
    labels = make_targets(bars, [2], 1e-8)
    assert labels.groupby("asset").y_2.count().to_dict() == {"A": 2, "B": 2}
    direct = np.sqrt(np.square(np.diff(np.log([10, 11, 12]))).sum())
    np.testing.assert_allclose(
        labels.iloc[0][["rv_fwd_2", "rv_fwd_2_limited"]].astype(float), direct
    )


def test_asset_config_and_parser_layout(tmp_path):
    for assets in ([], ["A", "A"]):
        with pytest.raises(ValueError):
            discover_files(tmp_path, assets)
    path = tmp_path / "A.csv"
    path.write_text("short\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        parse_csv(path, "America/New_York")
    header, tickers, fields = ([""] * 26 for _ in range(3))
    for name, start in BLOCKS.items():
        header[start + 1] = name
        tickers[start] = "A US Equity"
        fields[start : start + 8] = FIELDS
    bad = [""] * 26
    bad[0:8] = ["2021-03-14 02:10:00", "bad", 10, 10, 10, 1, 1, 1]
    with path.open("w", newline="") as f:
        csv.writer(f).writerows([header, [], tickers, fields, bad])
    _, quality = parse_csv(path, "America/New_York")
    assert quality["trade_dst_invalid"] == quality["trade_bad_numeric_cells"] == 1
    other = path.rename(tmp_path / "B.csv")
    with pytest.raises(ValueError, match="ticker"):
        parse_csv(other, "America/New_York")


def test_carry_requires_recent_trade_and_same_minute_quotes():
    zone = "America/New_York"
    grid = pd.date_range("2021-01-04 09:30", periods=7, freq="min", tz=zone)
    blocks = {}
    for side, indices, price in [
        ("trade", [0, 5, 6], 100),
        ("bid", [0, 1, 3, 4, 5, 6], 99),
        ("ask", list(range(7)), 101),
    ]:
        blocks[side] = pd.DataFrame(
            {f"{side}_{n}": float(price) for n in NAMES}, index=grid[indices].rename("timestamp")
        )
    cfg = dict(timezone=zone, session_open="09:30", session_close="16:00")
    bars, _ = clean_bars("A", blocks, cfg)
    assert bars.trade_price_carried.iloc[:7].tolist() == [
        False,
        True,
        False,
        True,
        False,
        False,
        False,
    ]
    assert pd.isna(bars.loc[1, "trade_volume"])
    assert bars.loc[2, "bid_age_min"] == 1 and bars.loc[2, "bid_close"] == 99
    cfg["trade_fill_minutes"] = None
    uncapped, _ = clean_bars("A", blocks, cfg)
    assert uncapped.loc[4, "price_for_limited_rv"] == 100
    assert uncapped.loc[4, "trade_age_min"] == 4
    assert pd.isna(uncapped.loc[2, "price_for_limited_rv"])  # only a carried bid at 09:32
    cfg["excluded_intervals"] = {"A": [["2021-01-04 09:31", "2021-01-04 09:33"]]}
    stopped, _ = clean_bars("A", blocks, cfg)
    assert stopped.loc[1:4, "price_for_limited_rv"].isna().all()
