# Core regression handoff

This branch implements the model stage without replacing preprocessing or feature selection.

## Run from the repository root

Use Python with scikit-learn >= 1.2 and XGBoost >= 2.0.
Run the existing preprocessing notebook and build predictors first, as documented in docs/stages/02-data.md and FEATURE_ENGINEERING.md.

    python -m pytest -q tests/
    python scripts/run_regression.py --pilot --n-jobs 4
    python scripts/run_regression.py --horizons 5 --folds fold_1 --features all --models ridge --strategies pooled --epsilon 1e-6

Repeat the epsilon pilot with 1e-8, 1e-7, 1e-6, 1e-5; compare MAE_RV,
RMSE_RV, rmse_log_reference and QLIKE on the same support before selecting epsilon.
All strict zero RV labels remain in the sample.

Full development run (both feature modes, three models and three strategies):

    python scripts/run_regression.py --n-jobs 4 --save-predictions

For quote / cross-asset ablations (liquidity group is the quote proxy):

    python scripts/run_regression.py --features all --models ridge --strategies pooled --exclude-group liquidity
    python scripts/run_regression.py --features all --models ridge --strategies pooled --exclude-group cross_asset

After reviewing development results, freeze the configuration and epsilon before
explicitly running July:

    python scripts/run_regression.py --final-test --n-jobs 4 --save-predictions

The runner retunes within Jan-Jun using a purged inner split; it never tunes on July.
Do not run July repeatedly to choose models. Default epsilon is provisional.

## Protocol

- Strict same-session past H-minute RV baseline; missing history falls back to
  the asset's training log-RV mean (pooled mean only if absent). Report observed
  historical baseline coverage. All models use the same score support, including
  zero RV; assets with fewer than 30 training rows are excluded from common scoring
  and listed in the coverage CSV.
- Outer splits reuse src/validation.py. Inner holdout is last 20% of trading days,
  purged by H. Pooled hyperparameter search shared across strategies; XGBoost
  stopping and calibration estimated per strategy/asset where sufficient inner
  rows exist. Refit on full outer training. A short-history asset can fall back
  to pooled stopping rounds and identity calibration.
- Train-only median and standardization; XGBoost uses median in the primary
  controlled comparison and does not scale pooled raw features. Asset-aware
  normalization applies to all three models, with asset ID one-hot.
- Existing 136-feature window configuration and consensus lists were developed
  on March-June. Treat both modes as development comparisons, especially the
  selected mode. July is the independent held-out period. Selected lists were
  generated under the previous zero-RV protocol; no claim of fresh selection.
- Metrics: RMSE/MAE on log RV and RV, fixed-reference log RMSE, benchmark-relative
  R2, Spearman, zero-safe QLIKE (log predicted variance + realized variance /
  predicted variance). All models use the same training-derived 1% positive
  variance floor. Gaussian and empirical smearing variants use inner validation
  residuals; they are approximate unconditional residual corrections, not
  conditional variance models. Baselines report direct QLIKE only.
- Predictions are bounded below by log(epsilon); observed values are not altered.
- Results are saved per configuration in results/regression/<run hash>, and
  identical command reruns skip completed model configurations. Change arguments
  or configuration to create a new run. Optional row predictions are ignored by Git.
- No MF, high-volatility classification, LOAO or block bootstrap implementation
  in this initial core modeling stage. Missingness assumptions in upstream
  features are unchanged pending audit. Run audit and tests before making claims.

## Interactive notebook workflow

Open JupyterLab on the VM using loopback and an SSH tunnel. Start at 04_model_pilot.ipynb, then 05_regression.ipynb, 06_feature_ablation.ipynb, 07_imputation.ipynb, 08_generalization.ipynb, and 09_final_evaluation.ipynb. All expensive run switches are False by default. Run cells top to bottom; enable one experiment at a time. Set the switch back to False to reload saved core results without retraining. Update modeling.yaml after the epsilon pilot and keep the chosen epsilon consistent.

Figures are saved to results/figures/modeling and tables to results/notebooks. Core CLI outputs and pointers retain build/configuration provenance; extra exploratory CSVs use fixed filenames and should be regenerated when changing settings. No July run until the final protocol is explicitly frozen in notebook 09. MF uses a conservative eligibility proxy and full-grid peer features; the random-mask and downstream Ridge experiments are pilots, not evidence that missingness is MNAR. LOAO uses no cross-asset predictors and pooled Ridge. Classification uses fixed provisional hyperparameters. Feature importances of fitted core models, block masking and full structural-missingness policy remain extensions.
