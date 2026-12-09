# Stage 06: write-up, defence sheet and handover

**Done.** Branch `val/06-handover`, cut from `validation` at `5d13fd2` (stages 01 to 05 are merged
there). Added: `REPORT_SECTION.md` (the validation section: 1,176 words plus tables, every number
traced in its last table), `DEFENCE_SHEET.md` (about 970 words: choices with the rejected alternative,
ten questions, definitions), `TEAM_MESSAGE.md` (108 words), a final ranked `PROPOSALS.md` with one line
per owner on top, a reproduction table in `README.md`, and one code fix (below). No classmate file was
touched. July was not read.

**Results.** Proposals re-checked on `validation`: classmates' `src/`, `scripts/`, `configs/` are
unchanged since `0874dc9` and every cited line holds; M2, M3, M6, F2 were downgraded after
measurement. **Fresh clone** (environment from the README recipe): `check.sh` passes (364 tests), the
build, protocol tables and label coverage regenerate byte for byte, and the frozen path on fold 4
gives the logged RMSE (0.5146 / 0.2812 / 0.2386). It also found a blocker, fixed: `final_run.py`
refused any rebuilt build because the build id is random, so only I could run the final period. It
now accepts a build with the recorded content (`frozen/BUILD_CONTENT.json`, development rows only;
two tests). Global review: GLOBAL_REVIEW_RESULT.

**Decisions** (D-028). Random splits are argued from window overlap (arithmetic), not measured. The
fix keeps the frozen configurations untouched and moves `frozen/COMMIT` to the fix commit.

**Limits.** The slow runs (grid 40 min, leave-one-asset-out 2 h, extras 20 min) were not repeated in
the clone. Defence-sheet length counted in words, not printed. The content check assumes the same raw
files and the preprocessing code of this branch.
