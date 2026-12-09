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
