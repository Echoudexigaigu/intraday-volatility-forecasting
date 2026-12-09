"""Run the validation protocol on the active preprocessing build and write the report tables.

    .venv/bin/python -m intraday_vol.validation.verify        # from the repository root

Reads data/processed/CURRENT.json and, for every asset, the strict labels and the bar keys of the
rows BEFORE 2021-07-01 only: a parquet filter keeps July out of memory, and the script asserts it.
Checks every rule on the real rows (audit, windows), then writes three tables to
validation_part/reports/ : fold table (B8), support per asset (R7) and the inner-split comparison.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from intraday_vol.config import ROOT
from intraday_vol.data.ingest import active_build
from intraday_vol.validation.folds import calendar_month_split
from intraday_vol.validation.protocol import (
    audit,
    common_scoring,
    fold_fingerprint,
    load_configs,
    protocol_folds,
    support_table,
    window_violations,
)

OUT = ROOT / "validation_part" / "reports"


def read_development(run_dir, cfg, columns, kind, assets):
    """One table for all assets, rows before July only."""
    july = pd.Timestamp(cfg["validation"]["final_test_start"], tz=cfg["data"]["timezone"])
    flt = [("timestamp", "<", july)]
    if kind == "targets":
        frame = pd.read_parquet(
            run_dir / "features" / "targets.parquet", columns=columns, filters=flt
        )
        frame = frame[frame.asset.isin(assets)]
    else:
        frame = pd.concat(
            [
                pd.read_parquet(run_dir / "bars" / f"{a}.parquet", columns=columns, filters=flt)
                for a in assets
            ],
            ignore_index=True,
        )
    assert frame.timestamp.max() < july, "a row from July was loaded"
    return frame.sort_values(["asset", "timestamp"]).reset_index(drop=True)


def main():
    started = time.time()
    cfg, settings = load_configs()
    assets, horizons = cfg["data"]["assets"], cfg["target"]["horizons"]
    run_dir = active_build(ROOT, cfg)
    print("build", run_dir.name)
    label_columns = [f"rv_fwd_{h}" for h in horizons]
    targets = read_development(
        run_dir, cfg, ["asset", "timestamp"] + label_columns, "targets", assets
    )
    bars = read_development(
        run_dir, cfg, ["asset", "timestamp", "excluded_interval"], "bars", assets
    )
    assert (bars[["asset", "timestamp"]].values == targets[["asset", "timestamp"]].values).all()
    zone = cfg["data"]["timezone"]
    july = pd.Timestamp(cfg["validation"]["final_test_start"], tz=zone)
    min_rows = settings["min_train_rows"]

    fold_rows, support_rows, inner_rows, fingerprints = [], [], [], {}
    for h in horizons:
        rv = targets[f"rv_fwd_{h}"]
        valid = rv.notna() & np.isfinite(rv) & rv.ge(0)  # the keep rule of load_panel
        violations = window_violations(bars, valid, h)
        data = targets.loc[
            valid & (targets.timestamp + pd.Timedelta(minutes=h) < july), ["asset", "timestamp"]
        ].reset_index(drop=True)
        folds = protocol_folds(data, h, cfg, settings)
        problems = audit(data, folds, h, cfg)
        fingerprints[h] = fold_fingerprint(data, folds)
        print(
            f"H={h}: {len(data):,} labelled rows, window violations {len(violations)}, "
            f"audit problems {len(problems)}, fingerprint {fingerprints[h][:12]}"
        )
        assert violations.empty and not problems, (violations.head(), problems)

        support = support_table(data, folds, h, assets, min_rows)
        support_rows.append(support)
        day = data.timestamp.dt.normalize()
        for f in folds:
            scored = common_scoring(data, f, min_rows)
            # the stricter reading of "a gap of at least H minutes" (D-009): from the end of the
            # last training window to the first scored origin
            label_gap = (
                data.timestamp[f.score].min()
                - (data.timestamp[f.train] + pd.Timedelta(minutes=h)).max()
            )
            assert label_gap >= pd.Timedelta(minutes=h), (f.name, h, label_gap)
            ok = support[(support.fold == f.name)]
            fold_rows.append(
                dict(
                    fold=f.name,
                    horizon=h,
                    train_start=data.timestamp[f.train].min().date(),
                    train_last_origin=data.timestamp[f.train].max().date(),
                    valid_start=f.start.date(),
                    valid_end_exclusive=f.end.date(),
                    train_rows=int(f.train.sum()),
                    train_assets=int(ok.train_rows.gt(0).sum()),
                    score_rows=int(f.score.sum()),
                    score_assets=int(ok.score_rows.gt(0).sum()),
                    scored_rows_after_support_rule=int(scored.sum()),
                    evaluable_assets=int(ok.status.isin(["evaluable", "thin"]).sum()),
                    thin_assets=int(ok.status.eq("thin").sum()),
                    short_history_assets=int(ok.short_history.sum()),
                    inner_cut=f.inner_cut.date(),
                    inner_train_rows=int(f.inner_train.sum()),
                    inner_valid_rows=int(f.inner_valid.sum()),
                    inner_valid_days=int(day[f.inner_valid].nunique()),
                    label_end_to_first_score_hours=round(label_gap / pd.Timedelta(hours=1), 1),
                )
            )
            # the other existing inner split, for the comparison behind the decision
            m_tr, m_va = calendar_month_split(data.timestamp, f.train, h)
            for rule, tr, va in [
                ("last_20pct_days", f.inner_train, f.inner_valid),
                ("last_calendar_month", m_tr, m_va),
            ]:
                per = pd.DataFrame({"asset": data.asset, "tr": tr, "va": va}).groupby("asset").sum()
                per = per.reindex(assets).fillna(0)
                has_train = ok.set_index("asset").train_rows.reindex(assets).gt(0)
                inner_rows.append(
                    dict(
                        fold=f.name,
                        horizon=h,
                        rule=rule,
                        inner_train_rows=int(tr.sum()),
                        inner_valid_rows=int(va.sum()),
                        assets_with_training_rows=int(has_train.sum()),
                        assets_tunable=int(((per.tr >= min_rows) & (per.va > 0)).sum()),
                    )
                )
    pd.DataFrame(fold_rows).to_csv(OUT / "01-protocol-folds.csv", index=False)
    pd.concat(support_rows).to_csv(OUT / "01-protocol-support.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(OUT / "01-protocol-inner.csv", index=False)
    print("fingerprints", fingerprints)
    print(f"duration {time.time() - started:.0f} s")
    print(
        "wrote",
        *(
            OUT / n
            for n in ("01-protocol-folds.csv", "01-protocol-support.csv", "01-protocol-inner.csv")
        ),
        sep="\n  ",
    )


if __name__ == "__main__":
    main()
