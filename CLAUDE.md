# Intraday volatility forecasting: the validation part

IEOR 4525 team project (forecast log realized volatility over the next 5, 15 and 30 minutes for
17 assets). **My part is validation (`intraday_project.pdf` section 6).** The assignment PDF sits at
the repository root, kept out of Git (my `.git/info/exclude`): cite it by name, never `git add` it.
My additions live beside classmates' work: `validation_part/`, `tests/`, `.claude/`. This file is
first person, for my own sessions. Current state, read first: @validation_part/STATUS.md

## Commands (repository root; always `.venv/bin/python`, Python 3.10 or later)

```bash
bash validation_part/check.sh                            # lint + all tests, no data needed
.venv/bin/python validation_part/build_preprocessing.py  # regenerate the build (14 s), needs data/raw
.venv/bin/python validation_part/verify_protocol.py      # the protocol on the build, writes tables
```

Environment recipe: `validation_part/README.md`. The one protocol (folds, inner split, audit,
coverage flags) is `validation_part/protocol.py`: import it, never re-derive folds.

## Data rules

- `data/raw/` is the course data: never edit, move or delete it. The repository is private; never
  make it public. `data/processed/` is regenerated; `data/processed/CURRENT.json` names the build.
- **July 2021 is never read** in my work: development uses January to June. The single final run
  belongs to the evaluation owner. (The build step parses every raw file, so the build holds later
  rows; analysis code loads only earlier ones, see `verify_protocol.py`.)
- PDF section 6: expanding windows, folds March to June, a gap of at least H minutes between
  training and scoring, no random splits; scaling, imputation, selection and tuning are fitted on
  the training part of each fold only.
- Two hooks (`.claude/hooks/`) guard raw data and July. They are wired only in my uncommitted
  `.claude/settings.local.json` (example: `settings.local.example.json`); `ALLOW_FINAL_TEST=1` lets
  a deliberate July run through. Guards against accidents, not a sandbox.

## Stage workflow (one stage per session, branch `val/NN-<slug>`)

1. Orient from CLAUDE.md, STATUS.md and the previous stage report, not from an earlier chat.
2. Research only when a choice depends on it: one or two primary sources, read directly, no
   subagents; cite URL and date. Send no data or repository content out.
3. Work within the stage's time box. Reuse the team's code by import. Never edit a classmate's file
   without asking me; improvements go to `validation_part/PROPOSALS.md`, by owner.
4. Tests only where a bug would silently corrupt a reported number: folds and gap, leakage, the
   July lock. No mutation testing. Never weaken a test to make work pass.
5. Every reported number comes from a committed script and is logged in one line, with its commit,
   in `validation_part/EXPERIMENTS.md`. Decisions go in `DECISIONS.md` with their reason.
6. Stage report `validation_part/reports/NN-<slug>.md`: at most 300 words (what was done, results,
   decisions and why, limits). `STATUS.md`: at most 100 words, rewritten in full.
7. One fresh-context review per stage, technical and methodology together, one round (skill
   `stage-review`). Fix blockers and majors; each minor becomes one line in STATUS.md. The global
   review runs once, at the end of my part.
8. Push, open one pull request into `validation`, hand off in five lines (done, files, how to
   verify, next, open questions). I merge.

Ask before anything irreversible or outside the repository, and after three failed attempts.

## Classmates

Owners: preprocessing Faru, features Can, models Haoxuan (`Echoudexigaigu`), evaluation Willard.
Read their code before relying on it; do not delete, move or restructure it. Merging into `main`
is a team decision.

## Gotchas (verified on `model-training` at 0874dc9)

- The purge is `t + H < start` (`src/validation.py`); `validation.purge_minutes` is never read.
- Two inner splits: `inner_split` (last calendar month, feature selection) and `temporal_inner`
  (last 20 % of trading days, models). The protocol uses the second (D-012).
- `configs/selected_features.yaml` is a consensus over all folds, so "selected" scores on the
  development folds are optimistic. `run_regression.py:59` defines "regime" from the outcome `rv`.
- Zero-RV rows are dropped for selection, kept for modelling (epsilon 1e-8, provisional).
- `--final-test` has no guard against a second run.
- A strict label needs a trade at the origin and at every minute of its window, so TGP and USX have
  almost no labels at H = 30 (proposal P4). COIN starts 2021-04-14; ABR, ASML, NFLX, TGP, UBS start
  2021-02-01.
- Timestamps are timezone-aware America/New_York; naive ones raise `TypeError`.
