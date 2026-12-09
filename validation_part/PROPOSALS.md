# Proposals for classmates

Nothing here has been changed in anyone's file. Each entry is a suggestion for its owner to adopt
or not, with the evidence I verified on `model-training` at commit `0874dc9`. Grouped by owner,
most severe first. Grades: blocker (a result is wrong or unusable), major, minor, note.

## For the evaluation owner (Willard) - read before the July run

**E1 [blocker for the regime breakdown only] The "market regime" is defined from the outcome.**
`scripts/run_regression.py:59` sets `regime = "high"` when the realized `rv` exceeds a training
quantile. A regime that depends on the value being predicted makes every per-regime metric
conditional on the outcome, so errors by regime are biased by construction. PDF section 7 asks for
regimes "as represented by the 17 assets". Suggested: a regime known at the forecast origin, for
example the cross-asset average of past realized volatility at time t (the `xa_rv_*` features),
with thresholds fitted on the training window of each fold.

**E2 [major] The high-volatility classification is a pilot.** `src/extra_experiments.py:195-214`:
one fold and one horizon by default (`h=15`, `fold_2`), fixed hyperparameters, recall measured at
`p >= 0.5` (with a 10% positive rate this is close to zero and says little), calibration only as
a Brier score, no baseline classifier. PDF section 7 asks for precision-recall AUC, recall among
the highest-volatility intervals and calibration. Suggested: all folds and horizons; the alert
threshold chosen on training data or recall reported at a fixed alert rate; a reliability curve
and expected calibration error; a historical-volatility baseline classifier; PR-AUC next to the
prevalence.

**E3 [minor] The report does not exist yet.** `report/` holds only `.gitkeep`. PDF section 7
asks to research and report what QLIKE, rank correlation, PR-AUC, recall and calibration are.

**E4 [note] The paired day-block bootstrap (`src/statistical_tests.py`) is used only in
`notebooks/09_final_evaluation.ipynb`.** Per-fold means and spread across the four development
folds would show how stable a comparison is before July.

## For the models owner (Haoxuan)

**M1 [major] Nothing prevents running July twice.** `scripts/run_regression.py:84` only refuses to
combine `--final-test` with `--pilot` or `--folds`; it still accepts `--horizons`, `--strategies`,
`--features` and `--epsilon`, so a reduced July run, or one with a changed epsilon (a modelling
decision taken at the final run), is possible. Suggested: write the run hash and commit to a lock
file on the first final run, refuse a second one, and refuse every development option.

**M2 [major] Zero realized volatility and epsilon.** Feature selection drops zero-RV rows
(`configs/experiment.yaml:35`, `scripts/run_feature_selection.py:49`); modelling keeps them with
`y = log(1e-8) = -18.4` and epsilon is provisional (`configs/modeling.yaml:1-2` says "confirm epsilon via pilot before July";
`MODELING.md:33` calls it provisional).
The epsilon pilot described in `MODELING.md` is not run. I will measure this as a validation
experiment and apply one policy in my runs; I suggest you adopt the same one.

**M3 [major] Two different inner splits.** `src/validation.py:50` holds out the last calendar
month (used by feature selection); `src/train.py:10` holds out the last 20% of trading days (used
by tuning, early stopping and calibration). Stage 01 chose the second as the protocol (D-012) and
measured the first: in fold 1 at H = 15 the calendar-month rule holds out 88k rows and trains on
60k, and leaves 11 of 16 assets with enough rows to tune, against 15 (EXPERIMENTS X-018). Suggested:
both stages call `validation_part.protocol.protocol_folds`, or at least take the inner cut from the
pooled training days once per fold, so that per-asset fits do not each pick their own cut date
(`src/train.py:62` computes it on the asset's own days, so an asset that starts late gets a
different cut from the others).

**M6 [major] `min_train_rows: 30` does not protect against a tiny training set.** It lets TGP be
scored in fold 1 at H = 15 with 40 training rows over 6 days, while at H = 30 it removes one row
(99,315 scored rows become 99,314 in fold 1, and that row is TGP's; EXPERIMENTS X-018,
`reports/01-protocol-support.csv`). A threshold in days (for example 20 trading days of history)
says what is meant; the protocol reports `short_history` and `thin` flags meanwhile (D-011).

**M4 [minor] `src/extra_experiments.py:20` imports from `scripts/run_regression.py`** (library code
depending on a script, so everything must run from the repository root). Suggested: move
`load_panel` into `src/`.

**M5 [minor] Notebooks 04 to 09 are committed without outputs** and no result files are in the
repository. Suggested: commit compact result tables (`results/notebooks/*.csv`) so numbers can be
read without rerunning.

**M7 [minor] Record the fold fingerprint in each run.** `validation_part.protocol.fold_fingerprint`
hashes the row keys of every mask; writing it in `run_config.json` makes "same folds for every
model" checkable from the results.

## For the features owner (Can)

**F1 [major] The selected feature lists are not nested inside the folds, and selection uses the
other inner split** (last calendar month, `inner_split`; the protocol's is the last 20 % of the
training days, see M3 and D-012). The lists in
`configs/selected_features.yaml` come from `consensus` (`src/features/selection.py:266`, called at
`scripts/run_feature_selection.py:142`): a feature stays if the lasso keeps it in at least 3 of the
4 folds. The later folds' training windows contain earlier folds' validation months, and the
rolling windows were chosen on March to June. So the "selected" scores on folds 1 to 4 are
optimistic; July is unaffected. `MODELING.md` says as much. Suggested: select inside each outer
fold, using only that fold's training window. I will measure the size of the optimism in a later
validation stage and report it.

**F2 [major] Zero-RV handling differs between selection and modelling** (see M2).

**F3 [minor] Two documents disagree about missing trades.** `FEATURE_ENGINEERING.md:59` treats a
minute without a trade as zero activity once the session has shown any record; `START_HERE.md:44-45`
says activity stays missing and that quotes alone do not show zero volume. They may describe
different layers (features versus the bar table); if so, say which layer each one covers, and
otherwise state one convention in both.

**F4 [minor] Authorship.** Four commits on `feature-engineering` are authored as
`Claude <noreply@anthropic.com>` (`git shortlog -sne --all`). Suggested: set `git config user.name`
and `user.email` before further commits so each person's work is attributed to them.

## For the preprocessing owner (Faru)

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

**P1 [minor] Local path in committed outputs.** `notebooks/02_preprocessing.ipynb` lines 144 and 2637
contain `C:\Users\Koishi\...`. Suggested: clear outputs or print paths relative to the project.

**P2 [minor] `START_HERE.md` is a hand-off for a Windows PowerShell session** (line 6) and refers to
an archive to extract; it cannot serve as the project's entry document. Suggested: cross-platform
commands, and the build command with how long it took.

**P3 [note] Uneven coverage.** First valid trade timestamp in the build (stage 01 corrected this
list: stage 00 had put NFLX on 2021-01-04 because its first raw row is a `#NAME?` timestamp): COIN
2021-04-14; ABR, ASML, NFLX, TGP, UBS 2021-02-01; BA, GS, NIO, UAL, ZNGA, NKE 2021-01-11; AMZN, NET,
NVDA, TSLA, USX 2021-01-04. Fold 1 therefore trains on January and February with few assets.
Suggested: put this table in `data/README.md`.

**P5 [minor] The build command and its duration are not written anywhere.** The notebook is the only
entry point. `validation_part/build_preprocessing.py` runs its cells 1, 3 and 5 in 14 s; a script in
`scripts/` or a line in `START_HERE.md` would spare the next person the notebook.

## For the whole team

**T1 [note] Never make the repository public.** `data/raw/` holds the course data (214 MB, committed
in `7473eec`), and the repository's own README says restricted datasets are not to be
redistributed (`README.md:20`).

**T2 [minor] `README.md:41` is stale** ("Scaffold only ... No experiments have been run"). The
config key `validation.purge_minutes` (`configs/experiment.yaml:52`) is never read; the purge comes
from the horizon in `src/validation.py`.

**T3 [minor] No continuous integration, no pull request template, unpinned `requirements.txt`.**
The tests need no data (`bash validation_part/check.sh` runs them in about 15 seconds), so a CI job
is cheap if the team wants one.

**T4 [note] Python version.** `exchange-calendars` and the README need Python 3.10 or later;
worth confirming with the teacher that this is acceptable for grading.
