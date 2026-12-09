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
| A2 | One command runs lint and the whole test suite without the data and passes | `bash validation_part/check.sh` on the working tree and on an export of `HEAD` with `data/raw` removed, output shown |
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

Pages were opened and read by fetch subagents, not only searched (exceptions listed at the end
of this section; their summaries could not be checked from the repository). No page shows a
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
  belong in a skill. `CLAUDE.md` stays under 100 lines and imports `STATUS.md` with `@`.
- Hook matchers are regular expressions on the tool name; the documented `tool_input` fields cover
  `Write`, `Edit` and `Bash`. **`MultiEdit` and `NotebookEdit` payloads are not documented on the
  hooks page** (only `notebook_path` appears on the permissions page), so the raw-data hook checks
  every `*path` field of any file tool and blocks unreadable input.
- Bash matching is not a sandbox, as the permissions page says; the hooks are documented here as
  guards against accidents.
- Project hooks in `.claude/settings.json` are shared by everyone who opens the repository;
  `settings.local.json` is the personal, uncommitted alternative. The user chose the latter.
- scikit-learn's `gap` counts samples removed between train and test; here the purge is in
  minutes of the target window (`t + H < start`): a label-overlap rule. On a continuous
  one-minute grid it leaves H+1 minutes between the last training origin and the first scored
  origin, and the tests assert exactly that. It is one reading of PDF section 6 ("a gap of at least
  H minutes between the end of training and the start of validation"): if "end of training" meant
  the end of the last training target window, the gap would be 1 minute. I keep the standard
  label-overlap reading (decision D-009). On the real data origins exist only in the regular
  session and targets do not cross the close, so month boundaries fall between sessions and the
  actual gap is at least the overnight or weekend break; a test on a session-shaped grid checks
  the gap is at least H there too.
- Not read: the last ~20k characters of the hooks page and parts of the permissions page that the
  fetcher summarised. Nothing in them is relied on.

## 3. What was done, tried and measured

Commits on `val/00-setup` (this list leaves out the commits that add the documents and the review
fixes, which cannot name themselves; `git log` has them): `615d79a` plan, `65fd1e4` protocol
tests, `40b9f08` hooks (first wired in the shared settings), `25fafd5` check command and mutation
check, `f953c7f` review skill, `7f82d6e` hooks moved to personal settings, `c90ef99` documents.
Failures and fixes are in `EXPERIMENTS.md`. The numbers below are those of the final state after
review round 2 (X-013); the earlier states are X-010 to X-012.

**Tests for existing validation code that had none** (`tests/test_validation_protocol.py`, 25
tests). They use the real `configs/experiment.yaml` and one origin per minute from 2021-01-04 to
2021-08-02. They check: the configured folds equal PDF Table 1; the default folds are the four
months and never July; the July fold exists only on request and last; boundaries are local
midnights across the 14 March DST change; the gap between the last training origin and the first
scored origin is exactly H+1 minutes for H = 5, 15, 30 on a continuous grid and at least H on a
session-shaped grid; exactly H origins are purged; no target
window reaches into or past its period; the exact boundary origins are in or out; training windows
expand and scored periods never overlap; development folds never touch July; naive timestamps are
rejected; the development panel drops windows that reach July (`load_panel`); the final-test run
refuses `--pilot` and `--folds` before reading any data (the only two options the code refuses;
`--horizons`, `--strategies`, `--features` and `--epsilon` are accepted, see proposal M1). Existing tests (`tests/test_features.py`)
already covered a 15-minute purge at a custom boundary and `inner_split`; they were not duplicated.

**Mutation check** (`validation_part/mutation_check.py`): the unmodified copy passes and 72 of 72
mutants are killed ("killed" means a named test function fails). The script is **optional**: it is not part of
`check.sh`, takes about 3 minutes and heats the machine; run it by hand after changing the
protocol or the hooks, or only some mutants (`mutation_check.py M32 M72`). M1 to M13 are the first set. Review round 1 showed that M9 to M12 broke each hook
wholesale and said little about its branches (six branch-level hook mutants survived), and round 2
showed that many branches still had no case, so M14 to M71 mutate one branch or one regular-
expression alternative each; the table groups them.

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
| M14 to M16 | `<=` instead of `<` at the training boundary or the period end; first minute of a period not scored | boundary and gap tests |
| M17 to M23 | raw guard: `cd` ignored; `dd of=`; `sed --in-place`; `find -delete`; `find -exec` of a writer; parent directory removed recursively; `xargs` | one hook test case each |
| M24 to M30 | raw guard: `git clean`; `truncate`; `mkdir`; `unlink`/`shred`; `--target-directory`; `rsync`/`install`/`ln`/`scp`; a directory listing raw files | one hook test case each |
| M31 to M38 | raw guard blocks `grep`/`echo`, `gzip -c`, harmless `find`, `git --dry-run`; misses `tar -C`/`curl -o`; mv of the parent directory; symlinked cwd; globs | allowed and blocked cases, symlink test |
| M39 to M46 | script one-liners: `open(...,'w')`, method calls (`write_text`, `to_csv`), `os.*`, `rmtree`, `shutil`, `subprocess`, `np.save`, other interpreters | one case each |
| M47 to M50 | `bash -c`, `eval`, substitutions, heredoc fed to a shell | one case each |
| M51 to M59 | tokenizer: quotes, redirections, newline, substitutions (plain and quoted), heredoc bodies, comments, backslash, assignments | hook tests |
| M60 to M72 | July guard: dates, `final_test`, wrappers, git/echo, `./script`, `*.sh`, substitutions, heredoc bodies, `RUN_JULY`, the final notebook, abbreviations, `july_test` | one case each |

**Check command** (`bash validation_part/check.sh`): after review round 2, on the working tree,
lint clean and **262 passed in 7.9 s** (20 existing, 25 protocol, 217 hook tests), "check passed"
(X-013, X-014). Before the fixes, on `git archive HEAD` of `c90ef99` with `data/raw` removed by hand
(a plain export contains the 214 MB of raw data), 90 passed in 4.3 s (X-010); the check needs no
data either way. A live probe confirmed the July hook fires in a session (X-008, and again when it
blocked one of my own commands that contained the flag). Compute: under 5 minutes in total.

## 4. Decisions and limits

Decisions are in `DECISIONS.md` (D-001 to D-009). Limits: the hooks are best-effort guards against
accidents, not a sandbox. They share a small shell tokenizer (`.claude/hooks/shellparse.py`) that
sees quotes, separators, redirections, `cd`/`pushd`, wrappers, `bash -c`, `eval`, `$(...)` also in
double quotes, heredoc bodies and globs; plain mentions of a path in `echo`, `grep` or commit
messages are allowed. The list of writers is closed. Not caught (round 2 found these and they are
accepted): a path or flag held in a shell variable, an alias, a script whose contents do the
writing, a symlink created in one command and used in the next, `(cd x && ...)` scoping, perl or
ruby code that does not use the listed calls, tools other than Bash and the file tools (an MCP
terminal tool, computer use), and editing the notebook switch `RUN_JULY` with an editor tool. The hooks call `python3`, which must exist
(a missing interpreter returns 127, which Claude Code lets through). The raw-data hook was tested
only by unit tests (a live probe would write under `data/raw`); no model, fold score or data was touched in this
stage, so nothing here says anything about the models yet; the pandas 3.1 deprecation warning in
`tests/test_preprocessing_edges.py` belongs to a classmate's code and is left alone.

## 5. Reviews

Each reviewer ran in a fresh context with the diff, these criteria and this report, not my
reasoning, and could run the check command and probe the hooks.

| Round | Review | Verdict | Findings and what was done |
|---|---|---|---|
| 1 | Technical (commit `c90ef99`) | findings | 2 majors (raw guard: `cd` not applied to redirections; July guard: wrappers such as `timeout`, `sudo -u`) and 6 surviving hook mutants. Fixed in `6997d08`. |
| 1 | Methodology | findings | Minors only: H+1 versus H gap wording (now D-009), grid is 24/7 (session-shaped test added), gap assertion made exact, final-test guard refuses only two options (stated, proposal M1), unsourced syllabus claim (removed). |
| 1 | Global | findings | Minors only: export wording (`data/raw` removed by hand), first-person `CLAUDE.md` (note added), `python3` must exist (documented), line pointer for epsilon (fixed). |
| 2 | Technical (commit `f1929af`) | findings | Majors: `bash -c`/`eval`, substitutions in double quotes, arguments after a substitution, globs, notebook switch `RUN_JULY`, untested branches. Fixed in `dd4864c`; remaining bypasses declared in section 4. |
| 3 | Technical (commit `9ada486`) | findings | No blocker, no major. Minors: two argparse abbreviations (fixed), `gzip -dc` (fixed), `ALLOW_FINAL_TEST` values other than 1 (test and mutant added), Python 3.9 syntax never exercised (test added), line count (fixed). Left as minors in `STATUS.md`: read-then-write one-liners and `find -exec cp` from raw are blocked (false positives with a workaround), quadratic scan on commands of tens of thousands of words, ancestor rule not tested for each of rmdir, chmod, chown, unlink, shred, trash. |

Round 3 is the last round (CLAUDE.md, step 7: stop after three rounds). Methodology and global
reviews were not re-run because they had no blocker or major.

