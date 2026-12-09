"""Compare the numbers of this repository with the reference taken at the tag `submission-base`.

    python tools/compare_reference.py --regenerate            # tables and build (about 1 minute)
    python tools/compare_reference.py --regenerate --dry-run  # plus the frozen path on fold 4
    python tools/compare_reference.py --init                  # (re)write reference/expected.json

The reference is the tag itself: every table listed in `reference/expected.json` is read from the
tag (`git show submission-base:<path>`) and compared with the file now at `path`. Identical bytes
pass. A CSV that differs passes only if every numeric cell agrees to a relative 1e-9 and every
other cell is equal. Intentional changes are logged in `reference/CHANGES.md` and edit
`expected.json`. Nothing here reads a row of the final period: the build check cuts at July.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ROOT / "reference" / "expected.json"
BASE_TAG = "submission-base"
RTOL = 1e-9
DRY_RTOL = 1e-8  # the frozen path runs threaded XGBoost; sums may differ in the last digits


def git_show(path: str) -> bytes:
    """The bytes of `path` at the reference tag."""
    return subprocess.run(
        ["git", "show", f"{BASE_TAG}:{path}"], cwd=ROOT, capture_output=True, check=True
    ).stdout


def csv_difference(reference: bytes, current: bytes, rtol: float = RTOL) -> str | None:
    """None if two CSV files agree (numeric cells to `rtol`), else a one-line reason."""
    a, b = pd.read_csv(io.BytesIO(reference)), pd.read_csv(io.BytesIO(current))
    if list(a.columns) != list(b.columns):
        return f"columns differ: {list(a.columns)} against {list(b.columns)}"
    if len(a) != len(b):
        return f"{len(a)} rows against {len(b)}"
    for column in a.columns:
        x, y = a[column], b[column]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.allclose(
                x.to_numpy(float), y.to_numpy(float), rtol=rtol, atol=1e-12, equal_nan=True
            ):
                worst = float(np.nanmax(np.abs(x.to_numpy(float) - y.to_numpy(float))))
                return f"column {column} differs (largest absolute difference {worst:.3g})"
        elif not x.fillna("").astype(str).equals(y.fillna("").astype(str)):
            return f"column {column} differs"
    return None


def compare_table(entry: dict) -> str | None:
    """None if the table now at entry['path'] matches the reference, else the reason."""
    path = ROOT / entry["path"]
    if not path.exists():
        return f"missing: {entry['path']}"
    current = path.read_bytes()
    reference = git_show(entry["base_path"])
    if hashlib.sha256(current).hexdigest() == entry["sha256"] or current == reference:
        return None
    if path.suffix == ".csv":
        return csv_difference(reference, current)
    return "bytes differ"


def run(argv: list[str]) -> None:
    command = [sys.executable if a == "python" else a for a in argv]
    print("run:", " ".join(argv), flush=True)
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"FAIL: {' '.join(argv)} exited {done.returncode}\n{done.stderr[-1500:]}")


def check_build(spec: dict) -> str | None:
    """The build in data/processed has the recorded content (rows before July only)."""
    if not (ROOT / "data/processed/CURRENT.json").exists():
        return "no build: run the build step first"
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    module, function = spec["check"].split(":")
    same = getattr(importlib.import_module(module), function)
    build = json.loads((ROOT / "data/processed/CURRENT.json").read_text())["build_id"]
    recorded = json.loads((ROOT / spec["content_file"]).read_text())
    ok = same(ROOT / "data/processed/builds" / build, recorded)
    return None if ok else "build content differs from the recorded content"


def check_dry_run(spec: dict) -> str | None:
    """The frozen models on development fold 4 give the recorded errors."""
    run(spec["command"])
    got = pd.read_csv(ROOT / spec["output"])
    problems = []
    for row in spec["rmse_log"]:
        hit = got[(got.horizon == row["horizon"]) & (got.model == row["model"])]
        if hit.empty:
            problems.append(f"no row for H={row['horizon']} {row['model']}")
        elif not np.isclose(hit.rmse_log.iloc[0], row["value"], rtol=DRY_RTOL, atol=0):
            problems.append(
                f"H={row['horizon']} {row['model']}: {hit.rmse_log.iloc[0]!r} "
                f"against {row['value']!r}"
            )
    return "; ".join(problems) or None


GRID_IGNORE = {"runtime_seconds", "tune_seconds"}


def check_grid(spec: dict, work: str) -> str | None:
    """A grid rerun (written to `work`) equals the stored grid, cell by cell, apart from timings."""
    reference, rerun = ROOT / spec["reference_dir"], ROOT / work
    names = sorted(p.name for p in reference.glob(spec["pattern"]))
    if not names:
        return f"no stored grid files in {reference}"
    problems = []
    for name in names:
        if not (rerun / name).exists():
            problems.append(f"{name}: not rerun")
            continue
        old = pd.read_csv(reference / name).drop(columns=GRID_IGNORE, errors="ignore")
        new = pd.read_csv(rerun / name).drop(columns=GRID_IGNORE, errors="ignore")
        try:
            pd.testing.assert_frame_equal(old, new, rtol=DRY_RTOL, atol=0)
        except AssertionError as error:
            problems.append(f"{name}: {str(error).splitlines()[0]}")
    print(f"grid: {len(names) - len(problems)} of {len(names)} files equal")
    return "; ".join(problems) or None


def check_loao(spec: dict, work: str) -> str | None:
    """Leave-one-asset-out predictions rerun in `work` equal the stored ones (the cells present)."""
    reference, rerun = ROOT / spec["reference_dir"], ROOT / work
    names = sorted(p.name for p in rerun.glob("pred_*.parquet"))
    if not names:
        return f"no rerun predictions in {rerun}"
    problems = []
    for name in names:
        old, new = pd.read_parquet(reference / name), pd.read_parquet(rerun / name)
        try:
            pd.testing.assert_frame_equal(old, new, rtol=DRY_RTOL, atol=0)
        except AssertionError as error:
            problems.append(f"{name}: {str(error).splitlines()[0]}")
    print(f"loao: {len(names) - len(problems)} of {len(names)} cells equal")
    return "; ".join(problems) or None


def init() -> None:
    """Record every generated table of the reference tag; keeps the other keys if present."""
    old = json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}
    listing = ["git", "ls-tree", "-r", "--name-only", BASE_TAG, "validation_part/reports"]
    names = subprocess.run(
        listing, cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    tables = [
        {"base_path": n, "path": n, "sha256": hashlib.sha256(git_show(n)).hexdigest()}
        for n in names
        if n.endswith((".csv", ".json"))
    ]
    EXPECTED.parent.mkdir(exist_ok=True)
    EXPECTED.write_text(json.dumps({**old, "tag": BASE_TAG, "tables": tables}, indent=1) + "\n")
    print("wrote", EXPECTED, len(tables), "tables")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--regenerate", action="store_true", help="run the cheap table commands first")
    p.add_argument("--dry-run", action="store_true", help="also run the frozen path on fold 4")
    p.add_argument("--init", action="store_true", help="write reference/expected.json")
    p.add_argument("--grid", metavar="DIR", help="compare a grid rerun in DIR with the stored grid")
    p.add_argument("--loao", metavar="DIR", help="compare leave-one-asset-out cells rerun in DIR")
    a = p.parse_args()
    if a.init:
        return init()
    expected = json.loads(EXPECTED.read_text())
    if a.loao:
        why = check_loao(expected["loao"], a.loao)
        print("loao:", why or "same predictions as the reference")
        sys.exit(1 if why else 0)
    if a.grid:
        why = check_grid(expected["grid"], a.grid)
        print("grid:", why or "same cells as the reference")
        sys.exit(1 if why else 0)
    if a.regenerate:
        for argv in expected["regenerate"]:
            run(argv)
    failures = []
    for entry in expected["tables"]:
        why = compare_table(entry)
        if why:
            failures.append(f"{entry['path']}: {why}")
    print(f"tables: {len(expected['tables']) - len(failures)} of {len(expected['tables'])} agree")
    why = check_build(expected["build"])
    print("build:", why or "same content as the reference")
    if why:
        failures.append(f"build: {why}")
    if a.dry_run:
        why = check_dry_run(expected["dry_run"])
        print("dry run (frozen path, fold 4):", why or "same errors as the reference")
        if why:
            failures.append(f"dry run: {why}")
    for line in failures:
        print("DIFFERENT:", line)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
