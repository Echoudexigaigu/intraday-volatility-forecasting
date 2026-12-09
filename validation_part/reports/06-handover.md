# Stage 06: write-up, defence sheet and handover

**Done.** Branch `val/06-handover`, cut from `validation` at `5d13fd2` (stages 01 to 05 are merged
there). Added: `REPORT_SECTION.md` (the validation section: 1,176 words of text plus tables, every
number traced in its last table), `DEFENCE_SHEET.md` (choices with the rejected alternative, ten
questions, seven definitions), `TEAM_MESSAGE.md` (108 words), a final ranked `PROPOSALS.md` with one
line per owner on top, and a reproduction table in `README.md`. No code, no test and no result was
changed; no classmate file was touched. July was not read.

**Results.** Proposals were re-checked on `validation` against the classmates' current code
(`src/`, `scripts/`, `configs/` unchanged since `0874dc9`; every cited line holds). Four labels
were downgraded after measurement (M2, M3, M6, F2). Fresh clone, environment from the README recipe:
FRESH_CLONE_RESULT. Global review: GLOBAL_REVIEW_RESULT.

**Decisions** (D-028). The section argues against random splits from window overlap (arithmetic) and
says no random-split score was measured. The fresh-clone check uses a clone of this branch, which is
`validation` plus this stage, because the merge has not happened.

**Limits.** The slow runs (grid 40 min, leave-one-asset-out 2 h, extras 20 min) were not repeated in
the clone; only the build, protocol, coverage and the fold-4 dry run were. The two-page length of the
defence sheet was counted in words (about 1,000), not printed. The prose-word limit of the section
excludes tables and the provenance table.
