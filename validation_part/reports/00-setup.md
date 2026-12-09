# Stage 00: setup

Branch `val/00-setup`, one pull request into `validation`. Files are only added; no classmate file is touched.

## 1. Plan (written before any code)

**Question.** What must exist before the validation work starts so that every later stage is
orientable, checkable and safe? The answer is a short `CLAUDE.md`, logs, a check command, tests for
the existing validation code that has none, two guard hooks and a review procedure.

**Scope boundary.** The validation protocol itself (PDF §6), the CV comparison, leave-one-asset-out
and the write-up belong to later stages. This stage only prepares them and measures nothing about
the models.

**Acceptance criteria.**

| # | Criterion | How it is shown |
|---|---|---|
| A1 | The diff against `validation` contains only added files | `git diff --name-status validation...val/00-setup` |
| A2 | One command runs lint and the whole test suite without the data and passes | `bash validation_part/check.sh` on an export that has no `data/raw`, output shown |
| A3 | Each new validation test fails when the behaviour it guards is broken | `validation_part/mutation_check.py`, output shown |
| A4 | The two hooks block what they should and allow ordinary work | `tests/test_claude_hooks.py` plus one live probe |
| A5 | `CLAUDE.md` is short and holds commands, data rules, July rule, fold rules, workflow, classmate rule, gotchas | read it |
| A6 | `STATUS.md` has at most 300 words; decision log, experiment log and proposals file exist; proposals are grouped by owner and ranked | read them |
| A7 | A review skill exists and was applied to this stage in fresh contexts | `.claude/skills/stage-review/`, verdicts in section 5 |
| A8 | Pull request into `validation` opened with the review verdicts | PR description |

**Compute budget.** Under 10 minutes of compute: the whole test suite runs in a few seconds and
each mutation run in a few seconds. No raw data is read.

**Out of scope, deliberately.** No `pyproject`, no package move, no `.mailmap`, no history rewrite,
no change to `.gitignore` or `requirements.txt`, no merge preparation for `main`.
