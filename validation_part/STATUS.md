# STATUS

Rewritten in full at each stage. Last updated: stage 01 (protocol), 2026-12-09.

**Done.** Stage 00 (`val/00-setup`): `CLAUDE.md`, logs, check command, guard hooks, review skill.
Stage 01 (`val/01-protocol`, from `val/00-setup`): preprocessing build regenerated (14 s, totals match
`START_HERE.md`); one protocol, `validation_part/protocol.py`, importing the existing
`expanding_window_folds` and `temporal_inner` (no classmate file edited): folds, purge, one inner
split (last 20 % of the training days, one cut per fold), development guard, `audit`, coverage
flags, fold fingerprint. Real build: 0 window violations, 0 audit problems for H = 5, 15, 30.
`check.sh`: lint clean, 323 tests pass in 15 s without data. 21 new mutants killed; M14 to M72 not
re-run at this commit; the mutation check is not extended further.

**Next (stage 02).** Measure the leakage risks as validation experiments: nested versus consensus
feature selection (F1), zero RV and epsilon (M2), using this protocol.

**Open.** P4 (major, preprocessing owner): one quiet minute removes the whole target window, so at
H = 30 strict labels cover 0 % of TGP's minutes and 1 to 34 % of USX, ASML, ABR, UBS (92 % for
TSLA); the PDF does not say what the price is at a quiet minute. M3, M6, M7 (inner cut, a rule in
days, fingerprint in each run) for the models owner. E1, E2 for the evaluation owner.

**Minors.** Thresholds of 5 scored days and 20 training days are conventions (D-011). Inner-split
evidence is coverage from fold 1 only. Hooks are guards, not a sandbox. The purge reads "gap" as
label overlap (D-009); the stricter reading also holds on the real build. Fingerprints are valid for
pandas 3.1.2; the build id is random.
