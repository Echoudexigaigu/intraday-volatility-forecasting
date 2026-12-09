# Proposals for classmates (final)

Nothing here has been changed in anyone's file. Each entry is a suggestion for its owner. Evidence
was verified on `model-training` at `0874dc9` and re-checked on `validation` at `5d13fd2`
(2026-12-09): `src/`, `scripts/` and `configs/` have not changed since, and the line numbers below
still hold; the models owner's `c4e4d6e` (executed notebooks, results) is in `validation` too. Ranked inside each owner's section: first what could change a reported number or the
validity of the final run, then what clarifies it, then housekeeping. Labels: blocker, major, minor,
note; "was major" marks a proposal downgraded after I measured it.

## One line per owner (the top proposal)

| Owner | Top proposal | In one line |
|---|---|---|
| Evaluation (Willard) | **E1** | Define the volatility regime from information known at the origin, not from the outcome `rv`. |
| Models (Haoxuan) | **M1** | Make the final run impossible to repeat: write a lock file on the first one, refuse a second run and every development option. |
| Features (Can) | **F1** | Select features inside each outer fold (one lasso and forest fit per fold): hygiene, no bias found (within 0.5 % of RMSE). |
| Preprocessing (Faru) | **P4** | Decide and write down what the price is in a quiet minute: a strict label empties TGP and USX and thins ASML, ABR, UBS. |
| Whole team | **T1** | Never make the repository public: `data/raw/` is course data. |

## Evaluation owner (Willard): read before the final run

**E1 [blocker for the regime breakdown only] The "market regime" is defined from the outcome.**
`scripts/run_regression.py:59` sets `regime = "high"` when the realized `rv` exceeds a training
quantile, so every per-regime metric is conditional on the outcome. Suggested: a regime known at
the origin (for example the cross-asset average of past realized volatility, the `xa_rv_*`
features), thresholds fitted on each fold's training window.

**E2 [major] The high-volatility classification is a pilot.** `src/extra_experiments.py:195-214`:
one fold and horizon, recall at `p >= 0.5` (close to zero at a 10 % positive rate), average
precision and Brier score, no baseline. PDF §7 asks for PR-AUC (average precision is present),
recall among the highest-volatility intervals and calibration (both missing). Suggested: all folds and horizons, a recall at a fixed alert rate, a reliability
curve, a historical-volatility baseline.

**E5 [note] Significance of "better".** `src/statistical_tests.py` has the paired day-block bootstrap;
stage 04 added a Diebold-Mariano test on daily mean differences (Bartlett variance, 5 lags,
Harvey-Leybourne-Newbold factor) and Holm adjustment over the comparisons (`tracks.py`,
`reports/04-track3-significance.csv`); the two agree on every comparison and my bootstrap
reproduces your function's mean difference exactly. Suggested for the July table: the same
interval and test for the frozen model against the baseline and HAR, per horizon.

**E3 [minor]** `report/` holds only `.gitkeep`. **E4 [note]** The day-block bootstrap
(`src/statistical_tests.py`) is used only in notebook 09; per-fold means and spread would show how
stable a comparison is before July.

## Models owner (Haoxuan)

**M1 [major] Nothing prevents running July twice.** `scripts/run_regression.py:84` only refuses
`--final-test` with `--pilot` or `--folds`; `--horizons`, `--strategies`, `--features` and
`--epsilon` are still accepted. Suggested: write the run hash and commit to a lock file on the
first final run and refuse a second one and every development option.

**M8 [major, for reading the H = 5 numbers] The H = 5 RMSE is mostly the scoring epsilon.** Notebook 05
reports XGBoost 0.588 and a baseline of 0.794 at H = 5; the same fits scored with epsilon 1e-6 give
0.485 and 0.656. The 588 zero-RV scored rows (0.13 %) have a target of log(1e-8) = -18.4 and carry
about half of the squared error; without them the two epsilons agree (`reports/04-extra-tracks.md`,
`04-reconcile.csv`, `reconcile_rmse.py`). At H = 15 and 30 nothing differs. Suggested: report
`rmse_log_reference` (already computed, fixed epsilon) beside `rmse_log`, or RMSE with and without
zero-RV rows, and name the epsilon in every table; no model changes.

**M3 [minor, evidence is coverage only] Two inner splits.** `src/validation.py:50` holds out the last calendar month (feature
selection); `src/train.py:10` the last 20 % of trading days (tuning, early stopping, calibration).
The protocol uses the second (D-012). In fold 1 at H = 15 the month rule holds out 88k rows and
trains on 60k, and 11 of 16 assets have the 30 inner rows per-asset early stopping needs, against
15 (X-018). Suggested: both stages call `validation_part.protocol.protocol_folds`, or take the cut
from the pooled training days once per fold (`src/train.py:62` uses each asset's own days).

**M6 [minor] `min_train_rows: 30` does not protect against a tiny training set.** It scores TGP in
fold 1 at H = 15 with 40 training rows over 6 days, and at H = 30 removes one row (99,315 scored
rows become 99,314, TGP's). Suggested: a threshold in trading days (for example 20).

**M2 [minor, was major] Zero RV and epsilon.** Selection drops zero-RV rows (`configs/experiment.yaml:35`);
modelling keeps them with `y = log(1e-8) = -18.4`, epsilon provisional (`configs/modeling.yaml:1-2`,
`MODELING.md:33`). The pilot described there is not run. **Measured (stage 02, D-017):** zero-RV
labels are rare (719 rows at H = 5, 0.12 %; none at H = 15 and 30), and dropping them from training
with epsilon 1e-6 for scoring is best on a policy-free yardstick, tied with keeping them at 1e-4;
the team's 1e-8 is not tied. The gain is 0.001 on an RMSE of 0.335, so the choice is minor.
Suggested: set `epsilon: 1.0e-6` and drop zero-RV rows from training in `run_regression.py`.

**M9 [note] A HAR-RV benchmark and a ridge + XGBoost mean were scored in stage 04** (reimplemented in
`validation_part/tracks.py`, nothing of yours edited). HAR (7 past-volatility regressors, OLS) is
the usual volatility benchmark and is far behind the tuned models (0.540 / 0.340 / 0.294 against
0.485 / 0.269 / 0.229); the mean of your ridge and XGBoost is 0.5 to 0.8 % better in RMSE at
H = 15 and 30 (`04-track3-significance.csv`). Suggested: add both as rows of the model comparison;
`HAR_TEAM_COLUMNS` in `tracks.py` shows the same HAR on your `rv_5, rv_15, rv_30`, which is
stronger than my strict-window version (0.502 / 0.294 / 0.252).

**M10 [note] Matrix-factorization imputation (`src/extra_experiments.py`) was compared with the
median on the frozen pipeline (stage 05, nothing of yours edited).** It reconstructs hidden spreads better than the median (RMSE 0.95 against 1.16 for the asset median
and 1.88 for the pooled median the pipeline uses) but not hidden volatilities (1.00 against 1.00 and
0.94; rank 1 gets 0.87, rank 5 is worse than the medians). However 99.7 % of the missing
cells are the first minute of the session, where every asset is missing at once, so only 19 of 16,438
cells in your candidate features can be filled and the downstream change is retraining noise
(`reports/05-extra-tracks.md`, `05-mf-*.csv`). Two things to know if you keep it: `CrossAssetMF.transform`
returns the centre 0 for an asset with no training history (a log RV of 0, far off; `extra_tracks.mf_fill`
skips such assets), and `mf_experiment` reads a feature table that reaches July (`dev_split`) and one fold.
Suggested: keep the median; if the idea stays in the report, show the cell count next to the result.

**M7 [minor]** Write `validation_part.protocol.fold_fingerprint` in `run_config.json` so that "same
folds for every model" is checkable. **M4 [minor]** `src/extra_experiments.py:20` imports from
`scripts/run_regression.py`; move `load_panel` into `src/`. **M5 [done]** Executed notebooks 04 to 09 and
result files are now committed (`c4e4d6e`); nothing to do.

## Features owner (Can)

**F1 [minor, was major] The selected feature lists are not nested inside the folds**, and selection uses the
calendar-month inner split. `configs/selected_features.yaml` comes from `consensus`
(`src/features/selection.py:266`): a feature stays if the lasso keeps it in 3 of the 4 folds, so
later folds' training windows contain earlier folds' validation months, and rolling windows were
chosen on March to June. Suggested: select inside each outer fold
(`validation_part/model_study.py:nested_select` does it with the same lasso and forest steps).
**Measured (stage 02, `reports/02-inflation-summary.csv`):** on the same folds, pooled strategy,
the team's consensus lists score within 0.5 % of RMSE of nested lists, with both signs (consensus
better in 3 of 9 horizon-model cells, worse in 6), and no larger gap in the early folds. So the
optimism is not detectable at this sample size; the change is hygiene, not a correction of a
visible bias, so the severity is minor. Not tested: the rolling-window choice. Nested selection is
one lasso fit per fold, noisier than a 3-of-4 consensus.

**F2 [minor, was major]** Zero-RV handling differs between selection and modelling (M2). **F3 [minor]**
`FEATURE_ENGINEERING.md:59` treats a minute without a trade as zero activity; `START_HERE.md:44-45`
says it stays missing; say which layer each covers. **F4 [minor]** Four commits on
`feature-engineering` are authored as `Claude <noreply@anthropic.com>`; set `git config user.name`
and `user.email`.

**F5 [note] A time-of-day profile of the target and of the volatility features does not help the frozen
model (stage 05, nothing of yours edited).** Removing a per-asset, 5-minute profile of `rv_*`, `hl_range_*`,
`xa_rv_*` and of the target (fitted on the training rows, added back to the forecast) makes the
ridge + XGBoost forecast worse by 0.4, 0.5, 1.0 % of RMSE at H = 5, 15, 30, mostly in the first
half hour; ridge alone improves (-0.7, -0.4 %), XGBoost worsens (+0.9, +1.3 %). Your calendar features
(`minutes_since_open`, half-hour dummies, `volume_tod_*`) already carry the pattern for the trees
(`reports/05-extra-tracks.md`, `05-tod-*.csv`). Suggested: none; if a linear model is reported alone, an
explicit profile is a cheap gain for it.

## Preprocessing owner (Faru)

**P4 [major] A single quiet minute removes the whole target window, and it empties the sparse
assets.** Measured on development rows (`reports/01-label-coverage.csv`, regenerated by
`validation_part/label_coverage.py`): a strict label `rv_fwd_H` exists exactly when the origin and
every one of the next H minutes has a trade (the identity holds for all 17 assets and the three
horizons). What `intraday_project.pdf` says: §2 defines the return from "the trade price at minute t"
and does not say what that price is when a minute has no trade; §3 item 7 removes targets that
"cross the market close or a nontrading interval" without defining the second term, and §3 itself
notes that the trade block is sparse and asks to "diagnose missing minutes". So the strict rule (no
trade, no price, no return, no label) is one reading, and `START_HERE.md` calls it the original
definition; a quiet minute inside an open session is not obviously a close or a non-trading interval,
and the PDF does not settle it. The consequence is large for the sparse assets. Share of minutes that
carry a label at H = 30 (strict; the build's carry-forward `_limited`, which needs both quotes in the
quiet minute; and a last-trade carry with no quote condition, not in the build): TGP 0.000 / 0.002 /
0.329, USX 0.008 / 0.018 / 0.479, ASML 0.230 / 0.739 / 0.805, ABR 0.288 / 0.631 / 0.858, UBS 0.339 /
0.840 / 0.868, against 0.92 for TSLA. The build's carry-forward does not rescue TGP because only 20 %
of its quiet minutes have both quotes (USX 33 %). TGP trades in 38 % of its minutes and has a median
longest run of 11 consecutive trade minutes per day (3 of 105 days reach 31), so at H = 30 it has 0 or
1 training rows in every development fold. A second effect: whether a label exists depends on trades
in the future minutes, which a forecaster at time t cannot know, so for these assets training and
scoring condition on a future event; I have not measured how the labelled minutes differ in volume or
volatility from the others. Suggested (I changed no code): decide explicitly what the price is at a
quiet minute, for example carry the last trade price of the session with no quote condition (the
build's own carry with the quote gate removed; zero RV then stays rare at H = 30, 0.1 % for TGP, but
is 16 % for TGP at H = 5), and write the choice in `START_HERE.md`; at least print the strict label
count per asset next to every per-asset score.

**P3 [note] Uneven coverage.** First valid trade in the build (stage 00 had NFLX on 2021-01-04
because its first raw row is `#NAME?`): COIN 2021-04-14; ABR, ASML, NFLX, TGP, UBS 2021-02-01; BA,
GS, NIO, UAL, ZNGA, NKE 2021-01-11; AMZN, NET, NVDA, TSLA, USX 2021-01-04. Suggested: put this in
`data/README.md`.

**P1 [minor]** `notebooks/02_preprocessing.ipynb` lines 144 and 2637 contain `C:\Users\Koishi\...`.
**P2 [minor]** `START_HERE.md` is a Windows PowerShell hand-off (line 6); give cross-platform
commands. **P5 [minor]** The build command and its duration (14 s) are written nowhere but in
`validation_part/build_preprocessing.py`; a script in `scripts/` or a line in `START_HERE.md` would
spare the notebook.

## Whole team

**T1 [note] Never make the repository public:** `data/raw/` (214 MB, committed in `7473eec`) is
course data and `README.md:20` says restricted datasets are not to be redistributed. **T2 [minor]**
`README.md:41` is stale ("Scaffold only"); `validation.purge_minutes` is never read. **T3 [minor]**
No CI, no PR template, unpinned `requirements.txt`; `bash validation_part/check.sh` needs no data and
runs in under 2 minutes. **T4 [note]** `exchange-calendars` and the README need Python 3.10 or later:
confirm with the teacher.
