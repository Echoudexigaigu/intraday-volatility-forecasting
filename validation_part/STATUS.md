# STATUS

Stage 04 done, 2026-12-09: HAR-RV, ensemble, significance, SHAP (`reports/04-*`); the rule now freezes the ridge + XGBoost mean at H = 15 and 30 (D-025; H = 5 XGBoost); 353 tests pass; July not read. H = 5 RMSE 0.59 against 0.485 is the scoring epsilon (zero-RV rows).

**Next:** review of stages 03 and 04, pull request; the evaluation owner runs the final period once (`frozen/NOTE_FOR_EVALUATION_OWNER.md`); global review.

**Open:** P4; M3, M6, M7, M8; E1, E2; F1 minor.

**Minors:** frozen scores optimistic (21 candidates); strict HAR windows handicap thin assets; interactions on 3,000 rows; LOAO untested paths; final-period branch untested.
