# STATUS

Stage 02 (model selection) done, 2026-12-09: frozen at every horizon XGBoost, pooled, all features (`validation_part/frozen/`, run by `final_run.py`); 330 tests pass; July not read.

**Next:** the evaluation owner runs the final period once (`frozen/HOW_TO_RUN_FINAL.md`); the global review.

**Open:** P4 (TGP/USX nearly empty at H = 30); M3, M6, M7; E1, E2; F1 is now minor.

**Minors:** four folds make the tie rule rough; nested selection is one fit per fold; final-period branch of `final_run.py` untested; window-size choice untested; thresholds (5, 20 days) are conventions.
