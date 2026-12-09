# STATUS

Stage 02 done, 2026-12-09: frozen XGBoost, pooled, all features at every horizon (`validation_part/frozen/`, run by `final_run.py`); 337 tests pass; July not read. `model-training` c4e4d6e (notebooks, results only) merged into `validation` locally, not pushed.

**Next:** the evaluation owner runs the final period once (`frozen/HOW_TO_RUN_FINAL.md`); global review.

**Open:** P4; M3, M6, M7; E1, E2; F1 now minor.

**Minors:** feature causality and final-period scoring branch untested; policy probe ridge only; frozen scores optimistic; tie rule rough with 4 folds; inner-split evidence is fold 1 only; thresholds are conventions; TGP/USX counts from `START_HERE.md`.
