"""Stage 02: the July lock, on synthetic data (no raw data, no real build).

1. `load_panel` without `include_test` never returns a row from July, even if the cached feature
   table, the targets and the bars all contain July rows; a row whose window crosses the cut is
   dropped; with `include_test` the same rows are available.
2. `final_run.py` refuses a second final run, and a settings or build mismatch refuses before the
   lock is written (so a mismatch does not use up the one run).
3. A rebuild with a new random build id is accepted only if its development rows have the content
   recorded in `frozen/BUILD_CONTENT.json`; rows from the final period are never read for it.
"""
import json

import numpy as np
import pandas as pd
import pytest

from intraday_vol.studies import model_study as ms
from intraday_vol.validation import final as fr
from intraday_vol.validation.protocol import load_configs

TZ = "America/New_York"
BUILD = "synthetic"


def minutes(day, start, end):
    return pd.date_range(f"{day} {start}", f"{day} {end}", freq="min", tz=TZ)


@pytest.fixture
def cfg():
    return load_configs()[0]


@pytest.fixture
def fake_build(tmp_path, monkeypatch, cfg):
    """One asset, bars from 2021-06-30 and 2021-07-01, with a feature cache and targets."""
    asset = "AAA"
    cfg = {**cfg, "data": {**cfg["data"], "assets": [asset]}}
    stamps = (list(minutes("2021-06-30", "10:00", "10:30"))
              + list(minutes("2021-06-30", "23:50", "23:59"))
              + list(minutes("2021-07-01", "10:00", "10:30")))
    ts = pd.DatetimeIndex(stamps)
    rng = np.random.default_rng(0)
    bars = pd.DataFrame({"asset": asset, "timestamp": ts,
                         "trade_close": 100 + rng.normal(0, 0.1, len(ts)).cumsum(),
                         "has_trade": True, "excluded_interval": False})
    run_dir = tmp_path / "build" / BUILD
    (run_dir / "bars").mkdir(parents=True)
    (run_dir / "features").mkdir()
    bars.to_parquet(run_dir / "bars" / f"{asset}.parquet", index=False)
    keys = pd.DataFrame({"asset": asset, "timestamp": ts})
    keys.assign(rv_fwd_5=0.01).to_parquet(run_dir / "features" / "targets.parquet",
                                          index=False)
    features = tmp_path / cfg["data"]["feature_dir"] / "builds" / BUILD
    features.mkdir(parents=True)
    # the development cache holds July rows too: the panel must still cut them
    keys.assign(f1=1.0).to_parquet(features / "predictors_dev.parquet", index=False)
    keys.assign(f1=1.0).to_parquet(features / "predictors_final.parquet", index=False)
    for stem in ("predictors_dev", "predictors_final"):
        (features / f"{stem}_groups.json").write_text(json.dumps({"f1": "g"}))
    monkeypatch.setattr(ms, "ROOT", tmp_path)
    return cfg, run_dir


def test_development_panel_never_holds_july(fake_build):
    cfg, run_dir = fake_build
    data, _ = ms.load_panel(5, cfg, include_test=False, run_dir=run_dir)
    july = pd.Timestamp("2021-07-01", tz=TZ)
    assert len(data) > 0
    assert data.timestamp.max() < july
    # the window of the 23:58 row ends in July: dropped; the 23:54 row stays
    assert pd.Timestamp("2021-06-30 23:54", tz=TZ) in set(data.timestamp)
    assert pd.Timestamp("2021-06-30 23:58", tz=TZ) not in set(data.timestamp)


def test_final_panel_reaches_july(fake_build):
    cfg, run_dir = fake_build
    data, _ = ms.load_panel(5, cfg, include_test=True, run_dir=run_dir)
    assert data.timestamp.max() >= pd.Timestamp("2021-07-01", tz=TZ)


@pytest.fixture
def frozen_dir(tmp_path, monkeypatch):
    """A repository root with matching settings, build id and three frozen files."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "data" / "processed").mkdir(parents=True)
    settings = tmp_path / "configs" / "modeling.yaml"
    settings.write_text("validation: {}\n")
    (tmp_path / "data" / "processed" / "CURRENT.json").write_text(json.dumps({"build_id": BUILD}))
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    import hashlib
    digest = hashlib.sha256(settings.read_bytes()).hexdigest()
    for h in (5, 15, 30):
        (frozen / f"h{h}.json").write_text(json.dumps({"settings_sha256": digest,
                                                       "build_id": BUILD}))
    monkeypatch.setattr(fr, "ROOT", tmp_path)
    monkeypatch.setattr(fr, "FROZEN", frozen)
    monkeypatch.setattr(fr, "OUT", tmp_path / "results" / "final")
    return tmp_path


def run_final(monkeypatch):
    monkeypatch.setattr("sys.argv", ["final_run.py", "--final-test"])
    fr.main()


def test_mismatch_refuses_before_the_lock(frozen_dir, monkeypatch):
    (frozen_dir / "configs" / "modeling.yaml").write_text("validation: {changed: true}\n")
    with pytest.raises(SystemExit, match="changed since"):
        run_final(monkeypatch)
    assert not (fr.OUT / "LOCK.json").exists()
    (frozen_dir / "configs" / "modeling.yaml").write_text("validation: {}\n")  # matches again
    current = frozen_dir / "data" / "processed" / "CURRENT.json"
    current.write_text(json.dumps({"build_id": "other"}))
    with pytest.raises(SystemExit, match="active build"):
        run_final(monkeypatch)
    assert not (fr.OUT / "LOCK.json").exists()


def test_second_final_run_is_refused(frozen_dir, monkeypatch):
    def interrupted(*args, **kwargs):
        raise RuntimeError("interrupted after the lock")
    monkeypatch.setattr(fr, "run_horizon", interrupted)
    with pytest.raises(RuntimeError):  # first run: lock written, then it fails
        run_final(monkeypatch)
    assert (fr.OUT / "LOCK.json").exists()
    with pytest.raises(SystemExit, match="already happened"):
        run_final(monkeypatch)


def write_bars(directory, values, extra_late_row=True):
    """A one-asset bar file; a row after the cut is added unless told not to."""
    ts = list(minutes("2021-06-30", "10:00", "10:02"))
    close = list(values)
    if extra_late_row:
        ts += list(minutes("2021-07-01", "10:00", "10:00"))
        close += [999.0]
    (directory / "bars").mkdir(parents=True)
    pd.DataFrame({"asset": "AAA", "timestamp": pd.DatetimeIndex(ts), "trade_close": close,
                  "has_trade": True}).to_parquet(directory / "bars" / "AAA.parquet", index=False)


def test_build_content_ignores_the_final_period_and_sees_changes(tmp_path):
    write_bars(tmp_path / "a", [1.0, 2.0, 3.0])
    write_bars(tmp_path / "b", [1.0, 2.0, 3.0], extra_late_row=False)
    write_bars(tmp_path / "c", [1.0, 2.0, 3.5])
    content = fr.build_content(tmp_path / "a")
    assert content["AAA"]["rows"] == 3 and content["AAA"]["trade_close"] == 6.0
    assert fr.build_content(tmp_path / "b") == content   # the late row was never read
    assert fr.same_content(tmp_path / "b", content)
    assert not fr.same_content(tmp_path / "c", content)
    assert not fr.same_content(tmp_path / "missing", content)


def test_rebuilt_build_with_a_new_id_is_accepted_only_with_the_same_content(frozen_dir,
                                                                           monkeypatch):
    recorded = frozen_dir / "frozen" / "BUILD_CONTENT.json"
    write_bars(frozen_dir / "data" / "processed" / "builds" / "rebuilt", [1.0, 2.0, 3.0])
    recorded.write_text(json.dumps(
        fr.build_content(frozen_dir / "data" / "processed" / "builds" / "rebuilt")))
    monkeypatch.setattr(fr, "CONTENT", recorded)
    current = frozen_dir / "data" / "processed" / "CURRENT.json"
    current.write_text(json.dumps({"build_id": "rebuilt"}))
    fr.check_frozen_inputs()                                  # same content: accepted
    recorded.write_text(json.dumps({"AAA": {"rows": 3, "trade_close": 7.0}}))
    with pytest.raises(SystemExit, match="active build"):     # other content: refused
        fr.check_frozen_inputs()
