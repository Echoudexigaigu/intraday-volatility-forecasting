# STATUS

Stage 05 done, 2026-12-09: matrix-factorization imputation (fills 19 of 16,438 missing cells, no gain) and a time-of-day adjustment (worse, 0.4 to 1.0 % RMSE); frozen model unchanged (D-027); July not read.

**Next:** pull request (stages 04, 05); evaluation owner runs the final period once; global review.

**Open:** P4; M3, M6, M7, M8, M10; E1, E2; F1, F5 minor.

**Minors:** frozen scores optimistic; ensemble borderline at H = 15; strict HAR windows handicap thin assets; LOAO XGBoost path, QLIKE, short histories untested; rough tie rule; feature causality, final-period branch untested; retraining noise inferred, random hiding flatters MF.
