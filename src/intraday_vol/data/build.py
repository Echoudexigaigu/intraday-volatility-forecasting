"""Build the minute-bar and label tables for every asset (assignment sections 2 and 3).

    .venv/bin/python -m intraday_vol.data.build

For each raw CSV: parse the three blocks (`parse.py`), build the minute grid with its trade and
quote flags (`clean.py`), attach the forward realized-volatility labels (`target.py`), and
record the coverage tables that document what was kept and what was lost. Everything is written
to `data/processed/builds/<build_id>/`; the pointer `data/processed/CURRENT.json` is replaced only
after the whole batch has succeeded, so a failed or interrupted build leaves the published data
untouched.

The code was written by the preprocessing owner (Faru) as cells of
`notebooks/02_preprocessing.ipynb` and moved here unchanged in logic; the notebook now calls
`build()` and displays the audit tables.
The build parses every raw file in full, July included, because the data stage does not know about
the evaluation split; code that trains or tunes reads the rows before July only
(`tests/test_validation_protocol.py`).
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime
from uuid import uuid4

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import yaml

from intraday_vol.config import ROOT, load_configs
from intraday_vol.data.clean import clean_bars
from intraday_vol.data.ingest import discover_files
from intraday_vol.data.parse import parse_csv
from intraday_vol.data.target import make_targets


def daily_coverage(bars, labels, horizons):
    """Per asset and trading day: minutes with a trade, a quote, a carried price, valid labels."""
    stats = pd.DataFrame(
        {
            "scheduled_minutes": 1,
            "trade_minutes": bars.has_trade.astype(int),
            "bid_minutes": bars.has_bid.astype(int),
            "ask_minutes": bars.has_ask.astype(int),
            "quote_only_minutes": ((~bars.has_trade) & (bars.has_bid | bars.has_ask)).astype(int),
            "missing_all_blocks": (~(bars.has_trade | bars.has_bid | bars.has_ask)).astype(int),
            "trade_price_carried": bars.trade_price_carried.astype(int),
            "excluded_minutes": bars.excluded_interval.astype(int),
            "raw_crossed": bars.crossed_quote.astype(int),
        }
    )
    for h in horizons:
        for suffix in ("", "_limited"):
            key = f"y_{h}{suffix}"
            stats[f"valid_{key}"] = labels[key].notna().astype(int)
    result = stats.groupby(bars.timestamp.dt.date).sum().rename_axis("date").reset_index()
    result.insert(0, "asset", bars.asset.iloc[0])
    result["no_trade_all_day"] = result.trade_minutes.eq(0)
    result["all_blocks_absent"] = result.missing_all_blocks.eq(result.scheduled_minutes)
    return result


def scoring_coverage(asset, labels, cfg):
    """Training and scoring rows per fold and horizon, with the purge gap (label end < start)."""
    validation = cfg["validation"]
    horizons = cfg["target"]["horizons"]
    zone = cfg["data"]["timezone"]
    bounds = [
        (f"fold_{i}", start, end)
        for i, (start, end) in enumerate(validation["fold_boundaries"], start=1)
    ]
    bounds.append(
        ("july_test", validation["final_test_start"], validation["final_test_end_exclusive"])
    )
    t = labels.timestamp
    day = t.dt.normalize()
    rows = []
    for name, start, end in bounds:
        start = pd.Timestamp(start, tz=zone)
        end = pd.Timestamp(end, tz=zone)
        for h in horizons:
            finish = t + pd.Timedelta(minutes=h)
            train = finish < start
            score = (t >= start) & (finish < end)
            for method, suffix in [("strict", ""), ("limited", "_limited")]:
                valid = labels[f"y_{h}{suffix}"].notna()
                rows.append(
                    dict(
                        asset=asset,
                        period=name,
                        start=start.date(),
                        end_exclusive=end.date(),
                        horizon=h,
                        method=method,
                        train_rows=int((train & valid).sum()),
                        train_days=day[train & valid].nunique(),
                        score_rows=int((score & valid).sum()),
                        score_days=day[score & valid].nunique(),
                    )
                )
    return rows


def load_asset(path, cfg, calendar):
    """Parse one raw file and return (blocks, minute bars, labels, quality and parser counts)."""
    data = cfg["data"]
    blocks, diagnostics = parse_csv(path, data["timezone"])
    bars, quality = clean_bars(path.stem, blocks, data, calendar)
    labels = make_targets(bars, cfg["target"]["horizons"], cfg["target"]["epsilon"])
    return blocks, bars, labels, {**quality, **diagnostics}


def label_sensitivity(asset, labels, bars, quality, horizons):
    """Compare the strict label with the carry-forward one; fill the zero-RV counts in `quality`.

    Strict: a trade at the origin and at every minute of the window. Limited: the last price is
    carried over a gap. The two agree wherever both exist; the rows only the limited label has are
    split into windows whose last minute is a carried price (`endpoint filled`) and the rest.
    """
    carried_by_time = bars.set_index("timestamp")["trade_price_carried"]
    comparisons = []
    for h in horizons:
        strict = labels[f"rv_fwd_{h}"]
        limited = labels[f"rv_fwd_{h}_limited"]
        present = strict.notna()
        np.testing.assert_allclose(strict[present], limited[present], atol=1e-9)
        limited_valid = limited.notna()
        added = limited_valid & ~present
        ends = labels.timestamp + pd.Timedelta(minutes=h)
        endpoint_carried = ends.map(carried_by_time).eq(True)
        at_end = added & endpoint_carried
        inside_only = added & ~endpoint_carried
        assert not (present & endpoint_carried).any()
        assert int(present.sum()) + int(inside_only.sum()) + int(at_end.sum()) == int(
            limited_valid.sum()
        )

        for suffix, rv in [("", strict), ("_limited", limited)]:
            valid_count = int(rv.count())
            zero_count = int(rv.eq(0).sum())
            quality[f"valid_y_{h}{suffix}"] = valid_count
            quality[f"zero_rv_count_{h}{suffix}"] = zero_count
            quality[f"zero_rv_share_{h}{suffix}"] = (
                zero_count / valid_count if valid_count else np.nan
            )

        limited_rows = int(limited_valid.sum())
        comparisons.append(
            {
                "asset": asset,
                "horizon": h,
                "strict_rows": int(present.sum()),
                "limited_rows": limited_rows,
                "added_rows": int(added.sum()),
                "strict_median_rv": strict[present].median() if present.any() else np.nan,
                "added_median_rv": limited[added].median() if added.any() else np.nan,
                "interior_only_rows": int(inside_only.sum()),
                "interior_only_median_rv": limited[inside_only].median()
                if inside_only.any()
                else np.nan,
                "endpoint_filled_rows": int(at_end.sum()),
                "endpoint_filled_median_rv": limited[at_end].median() if at_end.any() else np.nan,
                "endpoint_filled_share_of_limited": int(at_end.sum()) / limited_rows
                if limited_rows
                else np.nan,
            }
        )
    return comparisons


def build(cfg=None, root=ROOT, verbose=True):
    """Build and publish every asset. Returns the tables, the snapshot path and the build id."""
    cfg = cfg or load_configs()[0]
    data = cfg["data"]
    horizons = cfg["target"]["horizons"]
    calendar = xcals.get_calendar(data["calendar"])
    paths = discover_files(root / data["raw_dir"], data["assets"])

    published = root / data["processed_dir"]
    build_id = uuid4().hex
    snapshot = published / "builds" / build_id
    pointer_tmp = published / f".CURRENT-{build_id}.tmp"
    for folder in ("bars", "features", "metrics"):
        (snapshot / folder).mkdir(parents=True, exist_ok=False)
    daily_tables, summaries, periods, comparisons, label_tables = [], [], [], [], []
    try:
        for path in paths:
            _, bars, labels, q = load_asset(path, cfg, calendar)
            assert not bars.duplicated(["asset", "timestamp"]).any()
            pd.testing.assert_frame_equal(
                bars[["asset", "timestamp"]], labels[["asset", "timestamp"]]
            )
            expected = data.get("known_invalid_timestamps", {}).get(path.stem, [0, 0, 0])
            counts = [q[f"{side}_invalid_timestamp"] for side in ("trade", "bid", "ask")]
            q["timestamp_count_changed"] = counts != expected
            unexpected = any(q[f"{side}_unexpected_bad_time"] for side in ("trade", "bid", "ask"))
            if verbose and (q["timestamp_count_changed"] or unexpected):
                print(
                    "Timestamp diagnostic differs from source baseline:",
                    path.stem,
                    counts,
                    "expected",
                    expected,
                )
            daily = daily_coverage(bars, labels, horizons)
            assert daily.trade_minutes.sum() == q["trade_minutes"]
            daily_tables.append(daily)
            periods.extend(scoring_coverage(path.stem, labels, cfg))
            comparisons.extend(label_sensitivity(path.stem, labels, bars, q, horizons))
            assert labels.loc[~bars.has_trade].filter(regex="^(rv_|y_)").isna().all().all()
            bars.to_parquet(snapshot / "bars" / f"{path.stem}.parquet", index=False)
            summaries.append(q)
            label_tables.append(labels)
            if verbose:
                print(path.stem, q["trade_minutes"], "observed trade minutes")
        targets = pd.concat(label_tables, ignore_index=True)
        del label_tables
        summary = pd.DataFrame(summaries)
        daily = pd.concat(daily_tables, ignore_index=True)
        coverage = pd.DataFrame(periods)
        sensitivity = pd.DataFrame(comparisons)
        assert not targets.duplicated(["asset", "timestamp"]).any()
        assert len(targets) == summary.scheduled_minutes.sum()
        assert set(coverage.asset) == set(data["assets"])
        targets.to_parquet(snapshot / "features/targets.parquet", index=False)
        for name, table in [
            ("data_quality_summary", summary),
            ("daily_coverage", daily),
            ("fold_coverage", coverage),
            ("label_sensitivity", sensitivity),
        ]:
            table.to_csv(snapshot / "metrics" / f"{name}.csv", index=False)
        (snapshot / "experiment.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
        )
        manifest = {
            "build_id": build_id,
            "assets": data["assets"],
            "scheduled_minutes": len(targets),
            "observed_trade_minutes": int(summary.trade_minutes.sum()),
        }
        pointer_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(pointer_tmp, published / "CURRENT.json")
    except BaseException:
        pointer_tmp.unlink(missing_ok=True)
        # Leave already-published data untouched, including if interrupted just after replace.
        pointer = published / "CURRENT.json"
        if (
            not pointer.exists()
            or json.loads(pointer.read_text(encoding="utf-8"))["build_id"] != build_id
        ):
            shutil.rmtree(snapshot, ignore_errors=True)
        raise
    if verbose:
        print("Published snapshot:", snapshot)
    return {
        "snapshot": snapshot,
        "build_id": build_id,
        "summary": summary,
        "daily": daily,
        "coverage": coverage,
        "sensitivity": sensitivity,
    }


def main():
    started = time.time()
    print(f"start    {datetime.now().astimezone().isoformat(timespec='seconds')}")
    print(f"command  {sys.executable} -m intraday_vol.data.build")
    print(f"python   {platform.python_version()} on {platform.platform()}")
    sys.stdout.flush()
    build()
    seconds = time.time() - started
    print(f"duration {seconds:.0f} s ({seconds / 60:.1f} min)")


if __name__ == "__main__":
    main()
