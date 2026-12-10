# Decision log

Copied unchanged from the branch `validation` (`validation_part/DECISIONS.md`); the paths it names
(`validation_part/`, `src/`, `scripts/`) are those of that branch, and the new paths are in the table
"Changes to the team's code" of `docs/REPORT.md`. The identifiers `D-016`, ... appear in the code.
One entry per decision: what, why, the alternatives, and where it was recorded. Newest last.

## D-001 (stage 00) Working branches
`validation` is created from the team repository's `model-training` (commit `0874dc9`), which
already holds preprocessing, features and training. Stage branches are `val/NN-<slug>`, each with
one pull request into `validation`. Pushed to the team repository (`upstream`,
`Echoudexigaigu/intraday-volatility-forecasting`) because the account has write access.
Alternatives: branch from `main` (it is still the empty scaffold); work on my fork (not needed).
Merging into `main` is a team decision and is not prepared.

## D-002 (stage 00) Raw data and privacy
The repository is private and shared only by team members who all have the course data, so the raw
files in Git are a note, not a blocker. Nothing is untracked or purged. Proposal T1 asks the team
never to make the repository public.

## D-003 (stage 00) Python and environment
Python 3.10 or later, stated in `CLAUDE.md` and `validation_part/README.md`. Built locally with
conda-forge Python 3.12 in `./.venv` because the pip wheel of XGBoost needs the OpenMP runtime
that is not installed on this Mac (`brew install libomp` would change the system). The existing
`columbia` conda environment was left untouched (Python 3.14, no `exchange-calendars`).

## D-004 (stage 00) Layout of my additions
Added beside classmates' work, never inside it: `validation_part/` (logs, reports, check command),
`tests/` (two new files), `.claude/` (hooks, skill), `CLAUDE.md`. No change to `.gitignore`,
`requirements.txt` or any existing file.

## D-005 (stage 00) What the check command lints
Lint covers only the files my part adds; the test suite covers the whole repository. Linting
classmates' files would create findings I am told not to act on. The check needs no data.

## D-006 (stage 00) Hooks, and where they are wired
Two hooks, both `PreToolUse`, both fail closed (an unreadable call is blocked, because the
documentation says a hook that crashes lets the call through):
(1) block writes under `data/raw` by file tools and common shell writes;
(2) block July / final-test runs in Bash; `ALLOW_FINAL_TEST=1` in the environment of Claude Code
lets a deliberate run through (the hook reads its own process environment, so a command cannot
set it). They are guards against accidents, not a sandbox, as the documentation itself says of
Bash matching.
**Wiring (corrected on the user's instruction, same stage).** First committed in the shared
`.claude/settings.json`; moved to my personal, uncommitted `.claude/settings.local.json`, excluded
through `.git/info/exclude` (not `.gitignore`, which is a team file). Committed hooks would apply
to every classmate using Claude Code here and would stop the evaluation owner from running July.
The scripts and their tests stay in the repository and `.claude/hooks/settings.local.example.json`
shows the wiring; a test asserts that the shared settings never wire hooks. Other alternatives
rejected: a read-only `chmod` on `data/raw` (changes classmates' files' permissions).

## D-007 (stage 00) Zero RV and epsilon (policy deferred)
The choice belongs to the training owner. It will be measured as a validation experiment, one
policy applied consistently in my runs and recorded here, and proposed to the owner (M2, F2).
Nothing is decided yet.

## D-008 (stage 00) Preprocessing build
To be regenerated locally from the raw data with the existing preprocessing code in a later stage,
recording the command and how long it took. The team has been asked whether a build already exists.

## D-009 (stage 00) What "gap" means in the purge
The protocol keeps the existing rule in `src/validation.py`: an origin t is usable for training iff
`t + H < start` (its target window ends before the period starts). Alternatives: (a) a gap of H
minutes between the last training origin and the first scored origin, which allows a training
target window to end one minute before the period starts; (b) the reading where "end of training"
is the end of the last target window, which is what this rule implements and is the standard
label-overlap purge. PDF section 6 does not say which, so (b) is kept: it is the stricter one
against leakage, and the code and the team's results already use it. On the real data month
boundaries fall between sessions, so the actual gap is at least the overnight or weekend break.

## D-010 (stage 01) Preprocessing build regenerated (closes D-008)
Built locally with `validation_part/build_preprocessing.py`, which executes cells 1, 3 and 5 of
`notebooks/02_preprocessing.ipynb` verbatim (the notebook stays unedited; the display cell 7 is
skipped because it shows the final-split coverage). Build `8415a2cfd9424b4aa3d23c27729265a1`, 14 s,
873,210 scheduled minutes and 800,586 observed trades, equal to the reference in `START_HERE.md`.
Alternatives: run the notebook with nbconvert (would execute cell 7 and write outputs into a
classmate's file); copy the build code (would drift from the notebook).

## D-011 (stage 01) Coverage flags, not exclusions
`support_table` gives each (fold, horizon, asset) cell a status. The scored set stays exactly the
one `scripts/run_regression.py` produces (an asset is scored if it has at least `min_train_rows` =
30 training rows), so my results stay comparable with the models owner's. On top of that the table
flags `thin` (fewer than `THIN_SCORE_DAYS` = 5 scored trading days, about a week) and
`short_history` (fewer than `SHORT_TRAIN_DAYS` = 20 training days, about a month). Both numbers are
conventions of mine, not derived from the data; they only label cells in the report. Alternatives:
raise `min_train_rows` (changes the models owner's scored set; proposal M6); drop thin assets from
per-asset averages (hides them; the report shows them instead).

## D-012 (stage 01) One inner split: the last 20 % of the training trading days
The protocol uses `src.train.temporal_inner`'s rule: the last `inner_fraction` (0.20, from
`configs/modeling.yaml`) of the training trading days is held out, inner training windows are
purged at the cut, and the cut is computed once per fold and horizon on the pooled training days
and shared by every asset and model. Why: (1) every model fit already uses this rule, so the
pooled fits are unchanged by adopting it (per-asset fits compute their own cut today, so a shared
cut would change them: M3); (2) it scales with the history: in fold 1 at H = 15 the last calendar
month (`src.validation.inner_split`) holds out 88k of 148k rows (more than it trains on: 60k) and
gives 11 of 16 assets the 30 inner training rows that per-asset early stopping and calibration
need, against 15 for the 20 % rule (X-018). Hyperparameter tuning itself is pooled, and both rules
leave it workable. The evidence is coverage only, from fold 1 alone (later folds tie), and shows
nothing about which rule tunes better. The cost of the chosen rule is a short fold-1 holdout (8
trading days). Alternatives: the last calendar month (feature selection's rule); a nested
scheme with several inner folds (more compute and not what any code does). The calendar-month rule
becomes proposals F1 and M3 for its owners.

## D-013 (stage 01) Where the protocol lives
`validation_part/protocol.py`, importing `src.validation` and `src.train` and editing neither.
Alternatives: edit `src/validation.py` (a classmate's file); a new module under `src/` (outside my
folder). Classmates adopt it by importing `validation_part.protocol.protocol_folds`; until then my
runs use it and theirs use their own code, and `audit` can check either.

## D-014 (stage 01) No embargo
Purging removes training samples whose labels overlap the scored period; an embargo removes
training samples that follow a scored block. Here all training data precede the scored period, so
there is nothing to embargo and the protocol has no embargo parameter (source: skfolio
documentation, report section 2). The purge is `t + H < start` (D-009).

## D-015 (stage 01) Late-period rows of the build are not loaded
The build holds rows after June (the team's code builds the whole raw history).
`verify_protocol.py` reads the strict labels and bar keys with a parquet filter that keeps only
rows before the final-split start and asserts that none got through. The fold table's final-split
row is built from development rows only; its scored side is not computed.

## D-016 (stage 02) Selection rule, written before any result was read
Candidates per horizon H: the historical-volatility baseline, and model (ridge, lasso, xgboost) x
strategy (pooled, pooled_with_asset_id, per_asset) x features (nested-selected, all): 18 models.
The team's consensus feature set is never a candidate (it uses later folds); it appears only in the
inflation table. Scored on folds 1 to 4 of `protocol.py`, common support (R7), pooled over assets.
- Criterion: fold RMSE on log-RV, `sqrt(mean((log(rv + eps) - pred)^2))`, with the policy of D-017;
  QLIKE (the `direct` variance forecast of `src.metrics`) is reported beside it, not ranked on.
- Gate: a model is eligible only if its mean fold RMSE is below the baseline's and it is below the
  baseline in at least 3 of 4 folds. If none is eligible the frozen configuration is the baseline.
- Best: the eligible model with the lowest mean fold RMSE. Noise: for each model, the 4 paired
  fold differences d_k against the best, SE = sd(d) / 2. The model is tied with the best if
  mean(d) <= SE (one-standard-error rule across folds).
- Among tied models the simplest wins, by this order: linear before xgboost; fewer fitted models
  (pooled, then pooled_with_asset_id, then per_asset); nested-selected before all features; lasso
  before ridge; then the lowest mean RMSE.
Alternatives: rank by QLIKE (hard to read, dominated by quiet minutes); one rule per metric (no
single answer); tie width of two SE (always ties everything with 4 folds). Four folds make the SE
itself rough; the rule is a convention, stated so it cannot be tuned after the fact.

## D-017 (stage 02) Zero-RV and epsilon policy, chosen on the folds
Policies for training rows: keep zero-RV rows with y = log(rv + eps) for eps in 1e-8 (the team's
default), 1e-6, 1e-5, 1e-4; or drop them from training (scoring eps 1e-6). Probe model: pooled
ridge, all features, tuned inside each fold, folds 1 to 4, H = 5, 15, 30. Yardstick that does not
depend on the policy: `rmse_log_reference` of `src.metrics` (log(rv + 1e-6) against the forecast
mapped back to RV), on all scored rows including zeros. Best = lowest mean over the 12
(fold, horizon) cells; policies within one SE of paired differences (sd / sqrt(12)) tie, and a tie
goes to the team's default. The chosen policy applies to selection, tuning, fitting and scoring
everywhere in the stage. Alternatives: drop zeros from scoring too (hides the rows the target
definition keeps); choose eps on the final models (the tuning would then depend on the test).

## D-018 (stage 02) Nested feature selection, and what trade-only means
Inside each outer fold and horizon, on its training rows only: linear set = nonzero lasso
coefficients (penalty by the one-SE rule on the protocol's inner split, as in
`src.features.selection`); tree set = the random-forest features covering 95 % of importance (same
settings). One fit per fold replaces the team's "3 of 4 folds" consensus, which cannot be nested;
it is noisier, which counts against the nested scheme in the inflation table. Trade-only = every
feature except the `liquidity` group (spread, midpoint returns, quote imbalance and counts, which
are the only quote-derived ones, FEATURE_ENGINEERING.md 4.1 to 4.4); trade-plus-quote = all.
Selection inside the fold is redone on the restricted pool for the trade-only comparison.

## D-019 (stage 02) Compute cuts, if any, are logged where they happen
The full grid is run first on a timing probe. If its projection exceeds 90 minutes, cuts follow
this order and each is written in EXPERIMENTS.md: xgboost per_asset, then xgboost
pooled_with_asset_id, then a 25 % subsample of the training rows for the xgboost tuning search.

## D-020 (stage 02) What the frozen file freezes
`validation_part/frozen/h{5,15,30}.json`: model, strategy, feature mode, the policy, the SHA-256 of
`configs/modeling.yaml` (tuning grids, seed, epsilon fields), the build id and the commit of the
code that applied the rule. Not frozen: fitted parameters, the selected feature subset and the
penalties. Why: every development fold re-tunes inside its training rows, and the final run is one
more fold with a longer training window; freezing numbers fitted on development rows would be
a different, weaker protocol. `final_run.py` runs exactly this. Alternative: freeze fitted models
(rejected: they would be trained on less data than a July refit allows).

## D-021 (stage 02) Outcomes of D-016 and D-017
D-017 chose "drop zero-RV rows from training, epsilon 1e-6": the default (keep, 1e-8) was not tied
with the best. Zero-RV labels exist only at H = 5 (719 rows), so the policy matters little (X-028).
D-016 chose XGBoost, pooled, all features at every horizon; no other candidate was tied with it, so
the tie order (simpler first) never decided (X-030).

## D-022 (stage 03) Leave-one-asset-out design (PDF §6)
Run inside the four development folds of `protocol.py` (same gap, same scored rows as stage 02):
for each fold, horizon and asset a, the frozen pipeline (XGBoost, pooled, all features, drop
zero-RV, epsilon 1e-6) is fitted on the other 16 assets' training rows and scores a's rows on the
common support (R7). Everything fitted uses those rows only: medians, scaling, the tuning grid
(re-run on the 16 assets), early stopping, variance floor. The frozen files fix the procedure, not
parameters (D-020), so "the hyperparameters chosen in stage 02" means that grid and rule, not the
numbers. Reusing the stage-02 numbers would use parameters picked on inner validation rows that
include a. The cross-asset features `xa_*` of a training row average the other assets at the same
minute, so they would carry a's data into every other asset's rows: they are recomputed without a
(`loao.xa_without`); a's own rows keep the original average of the 16 others. Baseline: stage 02's
(its fallback uses the asset's own training mean: a reference, not a competitor). Alternatives
rejected: one train/test split over January to June (the other assets' same-minute market moves
would sit in training, PDF §6 forbids this kind of leak); reusing the stage-02 parameters (above).
Two companions are scored on the same rows: the stage-02 pooled fit (a's past seen) and the
per-asset fit (own past only), with the same tuned parameters as pooled (the models owner's
`strategy_predictions`).

## D-023 (stage 03) Few-label mark
An asset is marked when its strict-label share (`01-label-coverage.csv`, share of scheduled minutes
with a label) is below 10 % at that horizon. A convention, chosen from the gap in the data
(TGP at every horizon, USX at H = 15 and 30; USX at H = 5 has 11 % and is not marked; the next
lowest asset at H = 30 has 23 %), not a tested threshold; the table also gives the share.

## D-024 (stage 04) Extra tracks: how they enter the selection, written before any result
Same rows, folds, policy (drop zero-RV, epsilon 1e-6) and fits as stage 02: `FoldContext`.
- **Selection.** HAR-RV (pooled OLS, a fixed set of 7 past-volatility regressors) and its per-asset
  version, and the simple ensemble (mean of the tuned pooled ridge and the tuned pooled XGBoost,
  all features, in log RV), join the 18 models of D-016 (written "19 candidates" before the review: the baseline is the 19th row) and go through the same rule, with the
  same four fold scores, gate and one-SE tie. Complexity order for ties (D-016's key, extended): pooled HAR sorts before every
  other candidate (fewest parameters, no tuning, fixed features), per-asset HAR sorts by D-016's strategy
  order; the ensemble counts as XGBoost with more fits, so it sorts after XGBoost pooled. A track becomes the frozen choice only if the rule
  picks it; it then replaces the frozen file of that horizon, with a note for the evaluation owner.
  Adding candidates adds optimism to the minimum (21 models instead of 18): said in the report.
- **HAR regressors** (all causal, from the build bars, July filtered at read time): log of the past
  realized volatility over 5, 15, 30 and 60 minutes of the same session (`historical_rv`, epsilon
  1e-5 as the team's `rv_k`), and log of the previous session's, the previous 5 sessions' and the
  previous 22 sessions' per-minute realized volatility (sessions with at least 30 valid returns;
  weekly needs 3 sessions, monthly 10), the daily ones scaled to the H-minute unit. Missing values are
  filled with the training-fold median. Fixed before results; no search over windows. The strict
  windows are missing for the thin assets (TGP, USX, ASML, ABR, UBS: 66 to 100 % of rows), so one
  sensitivity variant, not ranked, takes the team's `rv_5`, `rv_15`, `rv_30` instead.
- **Significance.** Loss: squared error of log RV (the criterion of D-016). Unit: the trading day
  (all assets and folds of a day form one block). Per horizon, XGBoost against HAR, the baseline and
  the ensemble: (a) day-block bootstrap of the mean loss difference, 10,000 draws, seed 42, 95 %
  percentile interval; (b) Diebold-Mariano on the daily mean differences, Bartlett (Newey-West) long-run
  variance with 5 lags, Harvey-Leybourne-Newbold factor, t reference with n-1 degrees of freedom;
  (c) folds in which XGBoost is better. "Better" is stated only if the interval excludes zero and
  the Holm-adjusted DM p-value over the 9 tests is below 0.05; otherwise "no clear difference".
  Alternatives rejected: per-row tests (rows of one minute are strongly dependent), a bootstrap
  over assets (17 blocks, same-minute market moves shared).
- **Interactions.** XGBoost's own exact TreeSHAP (`pred_contribs`, `pred_interactions`; the `shap`
  package is not installed and adds nothing), on a random sample of scored rows per fold (seed 42:
  20,000 for contributions, 3,000 for interactions). Families: trade = price + activity groups,
  quote = liquidity group (the only quote-derived one, D-018), calendar, cross-asset. The PDF §5
  interaction is measured two ways: (i) the share of off-diagonal interaction mass on volume x spread
  feature pairs against the share of such pairs among all pairs (enrichment); (ii) a partial
  dependence of the prediction on the volume feature with the volume feature set to its asset-wise 10th and
  90th percentile, per tercile of the spread feature, the terciles taken within each asset. The volume
  and spread features shown are the volume-type and spread-level features with the largest mean
  |SHAP| (chosen from importance, not from the interaction), and "widening" is shown by the level
  and, second, by the 5-minute change of the spread. No other pair is searched.

## D-025 (stage 04) The ensemble replaces XGBoost at H = 15 and H = 30
D-024's rule, run on the 21 models (`reports/04-selection.csv`): at H = 15 and 30 the best mean
fold RMSE is the mean of the tuned ridge and the tuned XGBoost (0.2677 and 0.2270 against XGBoost's
0.2690 and 0.2287); XGBoost's paired difference to it (0.0013 and 0.0018) is larger than its
standard error (0.0010 and 0.0008), so XGBoost is not tied and the ensemble is chosen. At H = 5
the ensemble is tied (0.4849 against 0.4847) and the simpler XGBoost stays. The size is small
(0.5 % and 0.8 % of RMSE; the ensemble is better in 2 of 4 folds at H = 15 and 4 of 4 at H = 30; the
day-block interval and the DM test in `04-track3-significance.csv` favour it at both, but at H = 15 the
Holm p-value is 0.027 with the 5 DM lags of D-024 and 0.054 with 10: borderline), and it is a minimum over 21 models instead of
18, so the gain is optimistic by an amount I have not measured. Because July has not been run, the
rule says to update the frozen files: `frozen/h15.json` and `h30.json` now name the ensemble
(`replaces` keeps the earlier entry), `final_run.py` fits both members with the frozen settings
and averages them (`FoldContext.ensemble`), and `frozen/NOTE_FOR_EVALUATION_OWNER.md` says what
changed. The dry run on fold 4 reproduces the stage 04 ensemble forecasts exactly (X-045). Stage 02's
reports stay as the history. Alternative kept out: leaving XGBoost frozen because the gain is
small (the rule was written before the result so that this judgement is not made after it).

## D-026 (stage 05) Two extra tracks, choices fixed before any result (2026-12-09)
Both tracks touch other owners' parts (imputation: models owner; target and features: preprocessing
and features owners), so each is a track beside the frozen pipeline in `validation_part/extra_tracks.py`,
scored on the development folds only, with nothing of theirs edited; improvements go to PROPOSALS.md.
Nothing here changes the frozen files: the frozen model (XGBoost at H = 5, ridge + XGBoost mean at
H = 15 and 30, policy "drop", all features) is the reference, and its forecasts are the stage 04 ones.
**Track 1, imputation.** Compared: today's handling (the training median of each feature, pooled over
assets, fitted on the training rows) against the training owner's `CrossAssetMF` (imported, not
edited), his candidate features (`rv_*`, `spread_mean_*`, `spread_std_*` with a training missing share
between 0.1 and 50 %), his eligibility proxy, rank 3, 8 iterations. Loadings are fitted on the
timestamp x asset grid before each fold's scored period; each timestamp is then filled from its own
peers. Cells MF does not fill stay NaN and go to the median as before. One addition of mine: an asset
with no training history is never filled (his transform returns the centre 0 for it, which for a log
RV is far off). Same tuning and fit code as the frozen models, refitted on the filled panel. Also
reported: the anatomy of the missing cells, and his reconstruction check (10 % of observed eligible
cells hidden, MF against the asset median and the pooled median) at ranks 1, 3, 5. Downstream only at
rank 3, his default.
**Track 2, time of day.** A profile per asset of the training target `y` and of the log-scale
volatility features (`rv_*`, `hl_range_*`, `xa_rv_*`), by 5-minute bin of the origin, estimated on the
training rows of the fold only: asset mean removed, bin mean of the residual shrunk toward the
all-asset shape with 50 pseudo-observations (thin assets get the common shape). Only the intraday
shape is removed (the asset level stays in the data); the profile of `y` is added back to the
forecast, which is then floored at log epsilon as before. The calendar dummies, `volume_tod_*` and the
other features are left as they are, so the question is whether an explicit adjustment adds
something beyond them. Same models, same tuning code, refitted on the adjusted panel. Known limit:
the profile is fitted on the whole training part, so the tuning step's inner validation days enter it
(it changes the hyperparameter choice at most, never a scored row).
**Reading.** Per horizon: mean fold RMSE, folds better, 95 % day-block interval of the relative MSE
difference and a Diebold-Mariano test (`tracks.py`), by asset; track 2 also by 30-minute block of the
origin. A change under its interval is "no clear difference". Not part of the Holm family of stage 04.

## D-027 (stage 05) Neither extra track changes the frozen configuration
Results in `reports/05-extra-tracks.md`: matrix-factorization imputation leaves the frozen model
unchanged within retraining noise (it can fill 19 of 16,438 missing cells), and the time-of-day
adjustment makes it worse by 0.4 to 1.0 % of RMSE with intervals above zero. The rule of D-016 needs
an improvement to replace a frozen choice and there is none, so the frozen files and
`frozen/NOTE_FOR_EVALUATION_OWNER.md` stay as they are. Both are recorded as proposals M10 and F5.
Alternative kept out: freezing the adjusted ridge with the raw XGBoost (-0.18 % and 0.00 % of RMSE),
a combination chosen after seeing the member table, with no gain beyond noise.

## D-028 (stage 06) Handover: what is written, and how far it was checked (2026-12-09)
- The branch is cut from `upstream/validation` (`5d13fd2`), where stages 01 to 05 are merged, so
  the pull request holds only this stage. The earlier STATUS line "pull request (stages 04, 05)" was
  stale.
- The team section says random splits fail because neighbouring targets share H − 1 of H returns
  (80, 93, 97 %). That is arithmetic, not a result: I ran no random-split comparison, and the
  section says so. Alternative: run a random-split ridge to show the optimism; not done, the PDF
  already forbids it and the time box was one hour.
- Proposals are ranked by what could change a reported number or the validity of the final run.
  M2 and F2 (measured 0.001 of RMSE), M3 (coverage evidence only) and M6 (one asset) are minor.
  Alternative: keep the first labels, which overstated what was measured.
- "Fresh clone of `validation`" is checked on a clone of this branch, which equals `validation` plus
  this stage; the slow runs are listed in the README with their logged times and not repeated.
- The fresh clone showed that `final_run.py` refused every rebuild (random build id). Decision: keep
  the id check and also accept a build whose rows before the final period have the content in
  `frozen/BUILD_CONTENT.json` (rows and column sums per asset). Alternatives: hand the evaluation
  owner my 65 MB build (outside Git, fragile); drop the check (it guards against a changed
  preprocessing). The frozen configurations are untouched; `frozen/COMMIT` names the new code commit.
- `PRESENTATION_GUIDE.md` (French, personal) is not committed. `DEFENCE_SHEET.md` is committed.
