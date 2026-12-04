# Data

- `raw/`: immutable source CSVs or ZIP. Only commit original data if authorized by the course/data provider.
- `processed/`: aligned, cleaned per-asset Parquet tables.
- `features/`: causal predictors and forward targets; fold-fitted transformations are not computed globally.

Never align trade, bid and ask by CSV row. Record source filenames, timestamp conventions, observed coverage and data-quality checks before preprocessing.
