# Stage 06: write-up, defence sheet and handover

**Done.** Branch `val/06-handover`, cut from `validation` at `5d13fd2` (stages 01 to 05 merged).
Added: `REPORT_SECTION.md` (about 1,190 words plus tables, every number traced), `DEFENCE_SHEET.md`
(about 970 words), `TEAM_MESSAGE.md` (108 words), a final ranked `PROPOSALS.md`, a reproduction table
in `README.md`, `baseline_support.py`, and one code fix. No classmate file was touched. No July result
was read or used (one draft loaded July bars in memory, X-056).

**Results.** Proposals re-checked: classmates' `src/`, `scripts/`, `configs/` are unchanged since
`0874dc9`; M2, M3, M6, F2 downgraded after measurement. **Fresh clone** (README recipe): `check.sh`
passes (364 tests); build, protocol tables and label coverage regenerate byte for byte; the frozen
path on fold 4 gives 0.5146 / 0.2812 / 0.2386. It found a blocker, fixed: `final_run.py` refused any
rebuild (random build id). It now accepts a build with the recorded content
(`frozen/BUILD_CONTENT.json`, development rows only; two tests). **Global review** (fresh context):
no blocker, one major, fixed: the baseline falls back to the training mean on 5, 9, 14 % of rows,
which flattered R² at H = 15, 30 (0.49, 0.55 against 0.38, 0.39 where it is observed; the model still
wins on RMSE). Now stated in the section, with a script and table (X-058). Cheap minors fixed; the
rest are in `STATUS.md`.

**Decisions** (D-028). Random splits are argued from window overlap, not measured. The fix keeps the
frozen configurations untouched; `frozen/COMMIT` names the fix commit.

**Limits.** Slow runs (grid, leave-one-asset-out, extras) were not repeated in the clone.
Defence-sheet length counted in words, not printed.
