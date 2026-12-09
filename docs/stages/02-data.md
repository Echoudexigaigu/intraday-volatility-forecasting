# Stage 2: minute bars and volatility labels (assignment sections 2 and 3)

**Owner:** Faru (preprocessing, parsing, labels; original text of this document). Moved into the
package and the build made a module by the submission restructuring (see
`docs/CHANGES_TO_TEAM_CODE.md`).

## What this stage does

Each raw CSV holds three blocks (trades, bid quotes, ask quotes) of minute records. The stage
turns the 17 files into one table per asset with a row for every regular-session minute (09:30 to
16:00 America/New_York, calendar `XNYS`), flags for which blocks have a record, the cleaned
prices and spreads, and then attaches the future realized-volatility labels.

| Step | Module | What it decides |
|---|---|---|
| Parse | `intraday_vol.data.parse` | The three blocks, timestamps in Eastern time (DST-safe), invalid timestamps counted not dropped silently |
| Clean | `intraday_vol.data.clean` | The minute grid, the has-trade and has-quote flags, crossed quotes set to missing, carried prices (limited) |
| Label | `intraday_vol.data.target` | `rv_fwd_H` and `y_H = log(rv_fwd_H + epsilon)` for H = 5, 15, 30; strict and carry-forward (`_limited`) versions |
| Audit | `intraday_vol.data.audit` | Diagnostics tables used by the validation part |
| Build | `intraday_vol.data.build` | Runs the above for all assets, writes the coverage tables, publishes `CURRENT.json` atomically |

`notebooks/01_data_inspection.ipynb` checks the labels independently from raw TSLA prices, and
`notebooks/02_preprocessing.ipynb` runs the build and shows the audit tables.

## Run

~~~bash
.venv/bin/python -m pip install -r requirements.txt && .venv/bin/python -m pip install -e .
.venv/bin/python -m intraday_vol.data.build        # about 15 s, needs data/raw, writes data/processed
.venv/bin/python -m pytest -q tests/test_preprocessing_edges.py
~~~

Each build gets a random `build_id`, so two builds from the same raw files differ in name but not in
content (`tests/test_validation_protocol.py` and `make compare` check the content). The rebuild
after the restructuring was compared with the build it replaced: the 17 bar tables, the target
table and the four coverage tables are identical (development rows).

## Find and read the results

Each successful build writes its files to `data/processed/builds/<build_id>/`. At the start of an analysis, use `CURRENT.json` to resolve the active build once, then read every asset and table from that directory. Older files such as `data/processed/TSLA.parquet` and `data/features/targets.parquet` may still exist at fixed paths. Those files are no longer refreshed, so update any team notebooks or scripts that read them.

Previous builds remain available. Reading from one published build keeps all assets on the same version and avoids picking up assets removed from the configuration. If a build is interrupted, readers can continue using the previous published build. The pointer switches only after the full build succeeds, so processes on the same machine can read a complete batch. On Windows, if another application has locked `CURRENT.json`, close that application and rerun the build. Each build uses disk space. Remove an old build manually only after confirming that nobody is reading it.

Read the active build as follows.

~~~python
import pandas as pd
from intraday_vol.config import ROOT, load_configs
from intraday_vol.data.ingest import active_build

run_dir = active_build(ROOT, load_configs()[0])
bars = pd.read_parquet(run_dir / "bars/TSLA.parquet")
targets = pd.read_parquet(run_dir / "features/targets.parquet")
daily = pd.read_csv(run_dir / "metrics/daily_coverage.csv")
folds = pd.read_csv(run_dir / "metrics/fold_coverage.csv")
~~~

| File within the build | Contents |
|---|---|
| `bars/<asset>.parquet` | One row per scheduled trading minute between the asset's first and last covered dates. Each asset and timestamp pair is unique. |
| `features/targets.parquet` | Strict and carry-forward labels at each forecast origin. Join to bars on both `asset` and `timestamp`. Both labels are missing when the origin has no observed trade. |
| `metrics/data_quality_summary.csv` | Per-asset totals, parsing diagnostics, invalid numeric entries, prices and activity values, out-of-session and 16:00 records and volumes, crossed quotes, and valid label counts. |
| `metrics/daily_coverage.csv` | For each asset and trading day, the expected minute count, observed minutes in each of the trade, bid, and ask blocks, minutes missing from all three, a full-day missing-data flag, and label counts by horizon. Dates outside the asset's coverage have no row. |
| `metrics/fold_coverage.csv` | Valid training and scoring row counts and distinct trading-day counts for each asset, evaluation period (four validation periods and the July test), horizon, and label definition. Includes combinations with zero samples. |
| `metrics/label_sensitivity.csv` | For each asset and horizon, counts of strict windows, carry-forward windows, and windows added by allowing carry-forward. Also reports median realized volatility (RV) for strict windows and for the added windows. |

## Time, prices, and training conventions

- **Timestamps and sessions.** Interpret timestamps in U.S. Eastern local time. Treat each timestamp as the start of the minute, a working assumption given incomplete vendor documentation. A normal session covers `[09:30, 16:00)`. The exchange calendar supplies the close on shortened trading days. Assign records with seconds to the minute containing the timestamp. Count and discard local times that cannot be resolved at a daylight saving transition. The configuration records seven known `#NAME?` entries. Diagnostics show any new timestamp parsing issues. Conflicting records for the same minute raise an error. Invalid numeric values are counted and stored as missing.
- **Observed records.** The flags `has_trade`, `has_bid`, and `has_ask` indicate whether the corresponding source block contains a record for that minute. When a record is absent, its volume, tick count, and value remain missing. `trade_close` is an observed price that passed the open, high, low, and close (OHLC) checks. For the carry-forward label, `price_for_limited_rv` can also contain an estimated price, with a flag identifying the fill. Negative activity values become missing. A nonpositive price or inconsistent high or low invalidates the bar's OHLC values. The raw CSV files are retained.
- **Strict and carry-forward labels.** Strict labels `rv_fwd_H` and `y_H` require `H` consecutive future one-minute returns, with `y_H = log(rv_fwd_H + epsilon)`. The carry-forward versions have the suffix `_limited`. If a minute has no trade record but has valid bid and ask quotes observed in that minute, use the most recent valid trade price from the same session. The trade price has no age cap under `trade_fill_minutes: null`. A separate setting controls quote age. Both label definitions require a valid observed trade at the forecast origin. Windows cannot cross the session boundary, a fully missing trading day, or a configured halt or outage. Quotes alone do not establish that a missing trade record means zero trading volume.
- **Quotes and spreads.** Trade and quote OHLC fields summarize each minute. `bid_close_raw` and `ask_close_raw` are the source closing quotes. Use the validated pair `bid_close` and `ask_close` to calculate the spread. Each side may carry forward for up to three minutes within the session. `bid_age_min` and `ask_age_min` record the age of each source quote. Quotes older than the limit are invalid. An observed crossed quote, an invalid bar, or an explicitly excluded interval blocks carry-forward for the affected prices. If the pair is crossed after carry-forward, both validated closing quotes are missing for that minute. Other quote activity columns contain observed values only. A zero spread can be genuine, so define how to handle it before taking logarithms.
- **Forecast origins and model inputs.** The dataset retains all 17 assets. On COIN's first day, grid rows between the session open and the first observed trade have no forecast origin. The strict labels follow the original assignment definition. The carry-forward labels support sensitivity analysis. Exclude future RV, future `y`, and indicators of whether a future label is available from the model inputs.
- **Validation and testing.** All assets share the same period boundaries. A row qualifies for training only if its target window ends before the evaluation period starts. For scoring, both the origin and the entire future window must fall within the evaluation period. Validate one month at a time from March through June. The final test covers July 1, 2021 (inclusive), through August 1, 2021 (exclusive). August can be used to describe coverage and is excluded from pre-July training and the final test. Mark combinations with zero scoring rows as unevaluable. Overlapping windows are dependent observations.
- **Comparing definitions and recording gaps.** Use the daily coverage table for team handoffs and data-quality checks. When comparing predictive performance across the two definitions, also evaluate them on the same scorable rows. Report the additional row counts and number of eligible trading days for each definition. Record confirmed exchange halts or data outages by asset in `excluded_intervals`, using Eastern time with an inclusive start and exclusive end. Leave isolated gaps of unconfirmed origin classified as unknown.

## Reference results for the full build

Across the 17 assets, the grid contains 873,210 regular-session minutes between each asset's first and last raw trade dates. Of those, 800,586 have an observed trade. The strict labels were checked asset by asset against the previous version for both numerical values and the locations of missing labels. Selected windows were also calculated by hand for both RV definitions. Counts can change if raw data coverage or configuration changes. Full summaries are in `verified_results/`.

| Forecast horizon | Valid strict labels | Valid carry-forward labels |
|---|---:|---:|
| 5 minutes | 707,874 | 751,819 |
| 15 minutes | 644,338 | 716,076 |
| 30 minutes | 586,378 | 677,187 |

In the July test at the 30-minute horizon, TGP has zero valid labels under either definition. USX has 12 strict labels on one trading day and 58 carry-forward labels across four trading days. On June 3 and 4, 2021, BA, GS, and UAL have no regular-session records in any of the three source blocks. All six asset-day combinations have zero valid labels.
