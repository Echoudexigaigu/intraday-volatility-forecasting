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

## 2. Research (read 2026-12-08)

Pages were opened and read in full by fetch subagents, not only searched. No page shows a
publication date; scikit-learn's page is the 1.9.1 documentation. Sections the fetchers could only
summarise are flagged.

| Page | Used for |
|---|---|
| https://code.claude.com/docs/en/hooks, `/hooks-guide`, `/settings`, `/permissions` | Hook schema, stdin fields, blocking by exit code 2, matcher syntax, `CLAUDE_PROJECT_DIR`, project versus local settings |
| https://code.claude.com/docs/en/skills | `.claude/skills/<name>/SKILL.md`, frontmatter, `/name` invocation |
| https://code.claude.com/docs/en/memory | What belongs in `CLAUDE.md`, under 200 lines, `@path` imports, context not enforcement |
| https://code.claude.com/docs/en/best-practices | Verification with commands that pass or fail, fresh-context review |
| https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html | Meaning of `gap` (samples excluded between train and test), expanding window |

What changed the work:

- A hook that exits with any code other than 0 or 2 lets the call through, and a timeout does too.
  So both hooks catch every error and exit 2 (fail closed). The first test run found two cases
  where my first version did not (X-005).
- `CLAUDE.md` is context, not enforcement: hard rules (raw data, July) need hooks, and procedures
  belong in a skill. `CLAUDE.md` stays at 90 lines and imports `STATUS.md` with `@`.
- Hook matchers are regular expressions on the tool name; the documented `tool_input` fields cover
  `Write`, `Edit` and `Bash`. **`MultiEdit` and `NotebookEdit` payloads are not documented on the
  hooks page** (only `notebook_path` appears on the permissions page), so the raw-data hook checks
  every `*path` field of any file tool and blocks unreadable input.
- Bash matching is not a sandbox, as the permissions page says; the hooks are documented here as
  guards against accidents.
- Project hooks in `.claude/settings.json` are shared by everyone who opens the repository;
  `settings.local.json` is the personal, uncommitted alternative. The user chose the latter.
- scikit-learn's `gap` counts samples removed between train and test; here the purge is in
  minutes of the target window (`t + H < start`), which for one-minute origins is H+1 minutes
  between the last training origin and the first scored origin. The tests state this exactly.
- Not read: the last ~20k characters of the hooks page and parts of the permissions page that the
  fetcher summarised. Nothing in them is relied on.

## 3. What was done, tried and measured

Commits on `val/00-setup`: `615d79a` plan, `65fd1e4` protocol tests, `40b9f08` hooks (first wired
in the shared settings), `25fafd5` check command and mutation check, `f953c7f` review skill,
`7f82d6e` hooks moved to personal settings. Failures and fixes are in `EXPERIMENTS.md`.

**Tests for existing validation code that had none** (`tests/test_validation_protocol.py`, 22
tests). They use the real `configs/experiment.yaml` and one origin per minute from 2021-01-04 to
2021-08-02. They check: the configured folds equal PDF Table 1; the default folds are the four
months and never July; the July fold exists only on request and last; boundaries are local
midnights across the 14 March DST change; the gap between the last training origin and the first
scored origin is at least H minutes for H = 5, 15, 30 and exactly H origins are purged; no target
window reaches into or past its period; the exact boundary origins are in or out; training windows
expand and scored periods never overlap; development folds never touch July; naive timestamps are
rejected; the development panel drops windows that reach July (`load_panel`); the final-test run
refuses development options before reading any data. Existing tests (`tests/test_features.py`)
already covered a 15-minute purge at a custom boundary and `inner_split`; they were not duplicated.

**Mutation check** (`validation_part/mutation_check.py`, commit `7f82d6e`): the unmodified copy
passes and 13 of 13 mutants are killed.

| Mutant | Broken behaviour | Killed by |
|---|---|---|
| M1 | no H-minute gap | gap, window and boundary tests |
| M2 | scored windows run past the period end | window and overlap tests |
| M3 | July fold produced by default | default-folds and July tests |
| M4 | boundaries in UTC instead of New York | DST test |
| M5 | sliding instead of expanding window | expansion test |
| M6 | development panel keeps windows reaching July | `load_panel` test |
| M7 | final test accepted with development options | final-test option test |
| M8 | a fold boundary moved in the config | config test |
| M9 to M12 | raw guard blind; raw guard fails open; July guard blind; July guard over-blocks | hook tests |
| M13 | hooks wired in the shared settings | shared-settings test |

**Check command** (`bash validation_part/check.sh`), on a clean export of `HEAD` with no
`data/raw`: lint clean, **90 passed in 4.8 s** (20 existing and 70 new), "check passed". The same
on the working tree: 90 passed in 4.6 s. A live probe confirmed the July hook fires in a session
(X-008). Compute: under 2 minutes in total.

## 4. Decisions and limits

Decisions are in `DECISIONS.md` (D-001 to D-008). Limits: the hooks are best-effort guards against
accidents and a Python script that writes to `data/raw` by a path built at run time is not caught;
the raw-data hook was tested only by unit tests; no model, fold score or data was touched in this
stage, so nothing here says anything about the models yet; the pandas 3.1 deprecation warning in
`tests/test_preprocessing_edges.py` belongs to a classmate's code and is left alone.

## 5. Reviews

(To be filled with the verdicts of the three fresh-context reviews.)

