# Notebook plan

1. `00_setup.ipynb` — environment and paths.
2. `01_data_inspection.ipynb` — inspect CSV blocks and asset coverage.
3. `02_preprocessing.ipynb` — run ingestion and preprocessing.
4. `03_feature_engineering.ipynb` — inspect features and targets.
5. `04_training.ipynb` — orchestrate experiments.
6. `05_evaluation.ipynb` — metrics and figures.

Notebooks should call reusable functions from `src/`, rather than duplicate model or preprocessing code. Actual notebooks are not created yet.
