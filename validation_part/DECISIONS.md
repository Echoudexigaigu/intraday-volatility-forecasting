# Decision log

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
