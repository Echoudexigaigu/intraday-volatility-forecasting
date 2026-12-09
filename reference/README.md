# Reference numbers

The reference is the git tag `submission-base` (the `validation` branch as handed over, `77f945f`).
`expected.json` lists what is compared with it:

| Key | What |
|---|---|
| `tables` | every generated table of `validation_part/reports/` (53): its path at the tag, its path now, its SHA-256 |
| `regenerate` | the cheap commands that rewrite those tables from the saved stage outputs (about 30 s) |
| `build` | the preprocessing build must have the content recorded in `frozen/BUILD_CONTENT.json` |
| `dry_run` | the frozen models on development fold 4 give the recorded log-RMSE (4 minutes) |

```bash
make compare        # regenerate the cheap tables, compare them and the build (about 1 minute)
make compare-full   # plus the frozen path on fold 4 (about 5 minutes)
```

A table passes if its bytes are identical, or if it is a CSV whose numeric cells agree to a relative
1e-9 and whose other cells are equal. Every chunk of the restructuring ends with `make check` and
`make compare`; the chunks that move training code also run the full grid (`CHANGES.md` records it).

Changing a reference number on purpose is allowed only with a line in `CHANGES.md` (table, chunk,
reason, size of the change) and the matching edit of `expected.json`.
