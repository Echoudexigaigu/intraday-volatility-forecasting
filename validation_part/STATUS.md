# STATUS

Stage 03 done, 2026-12-09: leave-one-asset-out for XGBoost and Ridge (`reports/03-*`); 341 tests pass; July not read. Stage 02's frozen XGBoost, pooled, all features unchanged.

**Next:** review of stage 03, pull request; the evaluation owner runs the final period once (`frozen/HOW_TO_RUN_FINAL.md`); global review.

**Open:** P4; M3, M6, M7; E1, E2; F1 minor.

**Minors:** `report_loao.py`, LOAO XGBoost path untested (recomputed instead); per-asset XGBoost weakness from short histories untested; LOAO has no QLIKE; frozen scores optimistic; tie rule rough with 4 folds; thresholds are conventions (incl. the 10 % few-label mark); feature causality and final-period branch untested.
