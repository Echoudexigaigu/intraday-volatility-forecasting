# Intraday volatility forecasting: the validation part

IEOR 4525 team project (forecast log realized volatility over the next 5, 15 and 30 minutes for
17 assets). The team repository holds everyone's work; **my part is validation (PDF section 6)**.
Everything I add lives beside classmates' work: `validation_part/` (logs and reports), `tests/`,
`.claude/`. This file is written for the validation owner's own sessions (it is first person);
classmates' sessions can ignore its workflow. Current state, always read first:
@validation_part/STATUS.md

## Commands (run from the repository root)

```bash
bash validation_part/check.sh                           # lint + all tests; needs no data
.venv/bin/python -m pytest -q tests                      # tests only
.venv/bin/python validation_part/mutation_check.py M73   # optional and slow (93 mutants): pass ids; not extended further
.venv/bin/python validation_part/build_preprocessing.py  # regenerate the build (14 s); needs data/raw
.venv/bin/python validation_part/verify_protocol.py      # the protocol on the build; writes report tables
```

The one protocol (folds, inner split, audit, coverage flags) is `validation_part/protocol.py`; use
it, never re-derive folds. The assignment is `intraday_project.pdf` at the repository root, kept out
of Git (my `.git/info/exclude`); cite it by name and never `git add` it.

Environment: Python 3.10 or later (built with 3.12 in `./.venv`, ignored by Git). The recipe is in
`validation_part/README.md`. XGBoost needs the OpenMP runtime: conda-forge brings it, with pip on a
Mac run `brew install libomp`. Always call `.venv/bin/python`, never a bare `python`.

## Data rules

- `data/raw/` is the course data. Never edit, move or delete it. The repository is private and for
  team members only; never make it public.
- `data/processed/` and `data/features/` are regenerated, not versioned. The active preprocessing
  build is named in `data/processed/CURRENT.json`; read all assets from that one build.
- **July 2021 is never read** in my work. The single final run belongs to the evaluation owner,
  after the protocol is frozen. Development uses January to June only.
- Validation follows PDF section 6: expanding windows (train January to the month before, score
  the next month, folds March to June), a gap of at least H minutes between the end of training
  and the start of scoring, no random row splits. Scaling, imputation, feature selection and
  tuning are fitted on the training part of each fold only.
- Raw data and July are guarded by two hooks (`.claude/hooks/`). They are wired only in my personal,
  uncommitted `.claude/settings.local.json`, never in the shared settings, so they do not affect
  classmates or the evaluation owner. Wiring to copy: `.claude/hooks/settings.local.example.json`.
  To run July on purpose, start Claude Code with `ALLOW_FINAL_TEST=1`. The hooks are guards
  against accidents, not a sandbox: a flag hidden in a shell variable, a path built at run time or
  a script that writes are not seen. They call `python3`, which must exist on the PATH.

## Stage workflow (one stage per session, branch `val/NN-<slug>`, one pull request into `validation`)

1. **Orient from the repository**, never from an earlier chat: this file, STATUS.md, the PDF, the
   previous stage report, `git log`.
2. **Research** the stage's practice and pitfalls online. Open and read the official or primary
   pages you cite, not only search snippets; cite URL and date. Send no data, repository content
   or names out.
3. **Plan first**: write the plan, acceptance criteria and compute budget in
   `validation_part/reports/NN-<slug>.md` before any code.
4. **Work in small Conventional Commits.** Reuse before creating. Never weaken, skip or edit a
   test to make work pass.
5. **Verify** with `bash validation_part/check.sh` and show its output. A check that did not run
   has failed.
6. **Record**: the stage report (question, research, everything tried including failures, results
   with numbers and the commit that produced them, decisions with alternatives, limits), the logs
   (`DECISIONS.md`, `EXPERIMENTS.md`), `STATUS.md` (at most 300 words, rewritten in full) and
   `PROPOSALS.md`. Every number must be regenerable from the repository.
7. **Review in fresh contexts** with the `stage-review` skill: technical, methodology, global.
   Reviewers receive the diff, the criteria and the report, never my reasoning. Fix blockers and
   majors, re-run only the reviews that were not clean, minors go to STATUS.md. After three
   rounds, stop and ask.
8. **Deliver**: push, open one pull request into `validation` with the review verdicts, hand off
   in five lines (done, files, how to verify, next, open questions). The user merges.

Stop and ask before anything irreversible or outside the repository, before changing a
classmate's file beyond the smallest fix, and after three failed attempts at the same thing.

## Classmates' work

Read and understand their code before relying on it. Do not delete, move, rename or rewrite their
files, and do not restructure the repository (no package move, no `pyproject`, no `.mailmap`, no
history rewrite). Add my work beside theirs and import their code. Edit one of their files only if
nothing else works, with the smallest diff and the reason in the pull request. Every other
improvement goes into `validation_part/PROPOSALS.md`, grouped by owner, ranked, with evidence.
Owners: preprocessing Faru, features Can, models Haoxuan (GitHub `Echoudexigaigu`), evaluation
Willard, validation me. Merging into `main` is a team decision; do not prepare it.

## Gotchas found in the code (verified on `model-training` at 0874dc9)

- Purge is `target window ends before the period starts`, computed in `src/validation.py` from the
  horizon. The config key `validation.purge_minutes` is never read.
- Two different inner splits: `src.validation.inner_split` (last calendar month, used by feature
  selection) and `src.train.temporal_inner` (last 20% of trading days, used by the models).
- `configs/selected_features.yaml` is a consensus over all four folds (not nested), so the
  "selected" feature scores on those folds are optimistic. Windows were also chosen on March to June.
- `scripts/run_regression.py:59` defines the "regime" from the realized `rv` (the outcome).
- Zero-RV rows are dropped for feature selection but kept for modelling, with epsilon 1e-8 so
  `y = log(1e-8) = -18.4`. Epsilon is provisional (`configs/modeling.yaml:1-2`).
- `--final-test` has no guard against being run twice.
- `src/extra_experiments.py` imports from `scripts/`; scripts use `sys.path` edits. Run from the
  repository root with `python -m pytest`.
- Folds have uneven coverage: COIN starts 2021-04-14; ABR, ASML, NFLX, TGP, UBS start 2021-02-01.
- A strict label needs a trade at the origin and at every minute of the window, so TGP and USX
  have almost no labels at H = 30 (proposal P4). The protocol's inner split is the last 20 % of the
  training days; the calendar-month one is feature selection's (D-012).
- The build step parses every raw file, so the build holds rows from the final-split period;
  analysis code loads only earlier rows (parquet filter, see `verify_protocol.py`).
- Timestamps are timezone-aware America/New_York; naive timestamps raise `TypeError`.
- Notebooks 04 to 09 are committed without outputs and every run switch is off.
