# STATUS

Rewritten in full at each stage. Last updated: stage 01 (protocol), 2026-12-09.

**Done.** Stage 00 (`val/00-setup`): `CLAUDE.md`, logs, check command, guard hooks, review skill.
Stage 01 (`val/01-protocol`, from `val/00-setup`): preprocessing build regenerated (`8415a2cf`, 14 s,
matches `START_HERE.md`); one protocol, `validation_part/protocol.py`, importing the existing
`expanding_window_folds` and `temporal_inner` (nothing of a classmate's edited): folds, purge, one
inner split (last 20 % of the training days, one cut per fold shared by all assets), development
guard, `audit`, coverage flags, fold fingerprint. On the real build, 0 window violations and 0 audit
problems for H = 5, 15, 30. `check.sh`: lint clean, 315 tests pass in 14 s without data. 21 new
mutants killed; the 72 older ones were not re-run, and the mutation check stays as it is.
`intraday_project.pdf` is kept out of Git (`.git/info/exclude`) and cited by name.

**Next (stage 02).** Measure the leakage risks as validation experiments: nested versus consensus
feature selection (F1), zero RV and epsilon (M2), with the folds and inner split of this protocol.

**Open.** Proposal P4 (major, preprocessing owner): a quiet minute removes the whole target window,
so TGP has almost no labels at H = 30 and USX, ASML, ABR, UBS lose 66 to 99 % of them; PDF section 3
does not ask for that. Proposals M3, M6, M7 (inner cut, a day-based support rule, fingerprint in each
run) for the models owner. E1 and E2 for the evaluation owner before the final run.

**Minors.** Thresholds of 5 scored days and 20 training days are conventions (D-011). Hooks are
guards, not a sandbox. The purge reads "gap" as label overlap (D-009) and removes no row on
session-only origins. Hyndman's page was read through a summary; the purging book was not opened.
The final run refuses only `--pilot` and `--folds` (M1). Classmates' code emits pandas warnings.
