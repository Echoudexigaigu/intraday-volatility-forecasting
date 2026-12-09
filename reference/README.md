# Reference numbers

The reference is the git tag `submission-base` (the `validation` branch as handed over, `77f945f`).
`expected.json` lists what is compared with it:

| Key | What |
|---|---|
| `tables` | every generated table of `validation_part/reports/` (53): its path at the tag, its path now, its SHA-256 |
| `regenerate` | the cheap commands that rewrite those tables from the saved stage outputs (about 30 s) |
| `build` | the preprocessing build must have the content recorded in `frozen/BUILD_CONTENT.json` |
| `dry_run` | the frozen models on development fold 4 give the recorded log-RMSE (4 minutes) |
| `grid`, `loao` | a rerun of the 12 grid tasks (36 minutes) or of leave-one-asset-out cells equals the stored results to a relative 1e-8, timings aside |

```bash
make compare        # regenerate the cheap tables, compare them and the build (about 1 minute)
make compare-full   # plus the frozen path on fold 4 (about 5 minutes)
```

The two slow checks write to a separate folder, then compare it with the stored results:

```bash
.venv/bin/python -m intraday_vol.studies.run_study grid --work data/processed/stage02_rerun
.venv/bin/python tools/compare_reference.py --grid data/processed/stage02_rerun
.venv/bin/python -m intraday_vol.studies.run_loao run --model ridge --horizons 15 --folds fold_1 --work data/processed/stage03_rerun
.venv/bin/python tools/compare_reference.py --loao data/processed/stage03_rerun
```

A table passes if its bytes are identical, or if it is a CSV whose numeric cells agree to a relative
1e-9 and whose other cells are equal. Every chunk of the restructuring ends with `make check` and
`make compare`; the chunks that move training code also run the full grid (`CHANGES.md` records it).

Changing a reference number on purpose is allowed only with a line in `CHANGES.md` (table, chunk,
reason, size of the change) and the matching edit of `expected.json`.
