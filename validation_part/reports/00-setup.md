# Stage 00: setup (merged, PR #2)

**Done.** Everything added beside the team's code, no classmate file edited: `CLAUDE.md`, this
folder (status, decision and experiment logs, proposals), `bash validation_part/check.sh` (lint and
all tests, no data needed), 25 tests of the existing folds (`tests/test_validation_protocol.py`: the
four months of PDF Table 1, a gap of at least H minutes for H = 5, 15, 30, no window past its
period, no July in development, the final-test run refusing `--pilot` and `--folds`), two guard hooks
with 217 tests (raw data and July), and the `stage-review` skill. An optional mutation script
(`mutation_check.py`) shows the tests fail when the guarded behaviour is broken; nothing requires it.

**Results.** Lint clean, 262 tests pass in 8 s without data. Stage 00 measured nothing about models.

**Decisions** (`DECISIONS.md`): the `validation` branch starts from the team's `model-training` at
`0874dc9` (D-001); Python 3.10 or later, built with conda-forge because pip's XGBoost needs the
OpenMP runtime (D-003); the hooks are wired only in my personal `settings.local.json`, since shared
hooks would stop the evaluation owner from running July (D-006); the purge keeps the team's rule
`t + H < start`, the stricter reading of "a gap of at least H minutes" (D-009).

**Limits.** The hooks are guards against accidents, not a sandbox (shell variables, aliases and
paths built at run time are not seen). The purge removes no row on real session-only data: month
starts follow an overnight or weekend break, which is what makes the gap at least H. The final-test
run still accepts `--horizons`, `--strategies`, `--features` and `--epsilon` (proposal M1). Research
and review history of this stage are in `git log` and `EXPERIMENTS.md` X-001 to X-014.
