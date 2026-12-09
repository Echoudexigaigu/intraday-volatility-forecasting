# STATUS

Rewritten in full at each stage. Last updated: stage 00 (setup), 2026-12-09.

**Done.** Branches: `validation` (= team `model-training` at `0874dc9`, pushed to the team
repository) and `val/00-setup`. Added beside classmates' files, none edited: `CLAUDE.md`, this
folder, 25 protocol tests (folds, H-minute gap, July lock), 217 hook tests, two guard hooks with a
shared shell tokenizer (wired only in my personal `settings.local.json`), the `stage-review`
skill, the check command and a mutation check. `bash validation_part/check.sh`: lint clean, 262
tests pass in 8 s without data. 72 mutants are caught (optional check, 3 minutes).

**Next (stage 01).** Regenerate the preprocessing build locally from the raw data with the
existing code, recording command and duration; then measure the leakage risks (nested versus
consensus feature selection, zero RV and epsilon) as validation experiments.

**Open.** The team has been asked whether a preprocessing build exists. Epsilon and zero-RV policy
is the models owner's call; I will measure it and propose it. Proposals E1 (regime defined from
the outcome) and E2 (classification pilot) are for the evaluation owner before the July run.

**Minors from reviews.** Hooks are guards, not a sandbox (variables, aliases, runtime-built paths
are not seen). They block, with a workaround, one-liners that read raw and write elsewhere in one
expression, and `find -exec cp` from raw. The purge reads "gap" as label overlap (D-009). The
final-test run refuses only `--pilot` and `--folds` (proposal M1). Classmates' code emits pandas
deprecation warnings.
