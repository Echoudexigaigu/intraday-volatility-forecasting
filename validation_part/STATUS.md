# STATUS

Rewritten in full at each stage. Last updated: stage 00 (setup), 2026-12-08.

**Done.** Branches: `validation` (= team `model-training` at `0874dc9`, pushed to the team
repository) and `val/00-setup`. Added beside classmates' files, none edited: `CLAUDE.md`, this
folder, 22 protocol tests for the folds, the H-minute gap and the July lock, 48 hook tests, two
guard hooks (wired only in my personal `settings.local.json`), the `stage-review` skill, the check
command and a mutation check. `bash validation_part/check.sh`: lint clean, 90 tests pass in 5 s
without data. 13 of 13 mutants are caught.

**Next (stage 01).** Regenerate the preprocessing build locally from the raw data with the
existing code, recording command and duration; then measure the leakage risks (nested versus
consensus feature selection, zero RV and epsilon) as validation experiments.

**Open.** The team has been asked whether a preprocessing build exists. Epsilon and zero-RV policy
is the models owner's call; I will measure it and propose it. Proposals E1 (regime defined from
the outcome) and E2 (classification pilot) are for the evaluation owner before the July run.

**Minors from reviews.** None yet.
