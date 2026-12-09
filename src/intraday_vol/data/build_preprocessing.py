"""Regenerate the preprocessing build with the team's own code, without editing it.

The build logic lives in notebooks/02_preprocessing.ipynb (preprocessing owner). This runner
executes that notebook's code cells verbatim: the setup cell (1), the coverage functions (3) and
the build-and-publish cell (5). It skips cell 7, which only displays diagnostics, among them the
July coverage table. Nothing is copied, so the build cannot drift from the notebook.

The build parses every raw file in full, as the team's code does, and writes
data/processed/builds/<build_id>/ plus the pointer data/processed/CURRENT.json. The July rows it
contains are not inspected here; development code excludes them (tests/test_validation_protocol.py).

    .venv/bin/python -m intraday_vol.data.build_preprocessing            # from the repository root
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from intraday_vol.config import ROOT

NOTEBOOK = ROOT / "notebooks" / "02_preprocessing.ipynb"
# (cell index, text the cell must contain): setup, coverage functions, build and publish.
# If a classmate inserts or reorders cells, the run stops instead of executing the wrong code.
BUILD_CELLS = ((1, "def load_asset"), (3, "def daily_coverage"), (5, "build_id = uuid4().hex"))


def build_cell_sources(notebook=NOTEBOOK, cells=BUILD_CELLS):
    cells_json = json.loads(Path(notebook).read_text(encoding="utf-8"))["cells"]
    sources = []
    for index, marker in cells:
        cell = cells_json[index]
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or marker not in source:
            raise RuntimeError(
                f"cell {index} of {Path(notebook).name} is not the expected "
                f"build cell (looking for {marker!r})"
            )
        sources.append(source)
    return sources


def main():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    started = time.time()
    print(f"start    {datetime.now().astimezone().isoformat(timespec='seconds')}")
    print(f"command  {sys.executable} src/intraday_vol/data/build_preprocessing.py")
    print(f"commit   {head.stdout.strip()}")
    print(f"python   {platform.python_version()} on {platform.platform()}")
    sys.stdout.flush()
    # The notebook finds the repository root from the working directory.
    os.chdir(ROOT)
    namespace = {"__name__": "__main__"}
    for source in build_cell_sources():
        exec(compile(source, str(NOTEBOOK), "exec"), namespace)  # noqa: S102
    seconds = time.time() - started
    print(f"duration {seconds:.0f} s ({seconds / 60:.1f} min)")
    print(f"end      {datetime.now().astimezone().isoformat(timespec='seconds')}")


if __name__ == "__main__":
    main()
