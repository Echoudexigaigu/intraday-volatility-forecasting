# Experiment log

Everything run, successes and failures, newest last. Commits are on `val/00-setup` unless stated.
Environment for all numbers: Python 3.12.16, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1,
xgboost 3.4.2, pytest 9.2.0, ruff 0.17.6, macOS (Apple silicon). No raw data was read.

## Stage 00

| # | What | Result |
|---|---|---|
| X-001 | Environment with `uv venv --python 3.12` and `uv pip install -r requirements.txt` | **Failed**: `import xgboost` raised `libomp.dylib` not found (the OpenMP runtime is not installed on this Mac). Not fixed by `brew install` because that changes the system. |
| X-002 | Environment with conda-forge (`mamba create -p ./.venv ...`, recipe in `README.md`) | Worked in 27 s. All imports succeed. |
| X-003 | Existing test suite on `model-training` (`0874dc9`), before any addition: `.venv/bin/python -m pytest -q tests` | 20 passed, 3.6 s. Only a pandas deprecation warning. |
| X-004 | First run of `tests/test_validation_protocol.py` (commit `65fd1e4`) | 22 passed on the first run, 6 s. A test that never failed proves nothing, so see X-006. |
| X-005 | First run of `tests/test_claude_hooks.py` (commit `40b9f08`) | 2 failed, 45 passed. Both failures were real bugs in my hooks: the raw-data guard blocked the `Read` tool, and the July guard let the empty event `{}` through (it must fail closed). Fixed in the hooks, tests unchanged. |
| X-006 | `validation_part/mutation_check.py`, first run | 12 mutants, 11 killed. M3 survived: the July test passed `include_test=False` explicitly, so changing the default went unnoticed. The test now calls the function without the argument, as the notebook experiments do. |
| X-007 | `mutation_check.py` (commit `7f82d6e`, 13 mutants, about 50 s) | Unmodified copy passes; 13 of 13 mutants killed. Superseded by X-013. |
| X-008 | Live probe of the July hook in a Claude Code session: a harmless `python3 -c "include_test=True"` | Blocked with the hook's message, first with the shared settings, again after the wiring moved to `settings.local.json`. The raw-data hook was not probed live (a probe would write under `data/raw`); it is covered by 16 blocking cases in the tests. |
| X-009 | `bash validation_part/check.sh` on the working tree (commit `7f82d6e`) | Lint clean; 90 passed (20 existing + 70 new), 4.6 s. Superseded by X-013. |
| X-010 | `check.sh` on `git archive HEAD` with `data/raw` removed by hand (a plain export contains it, 214 MB) | Lint clean, 90 passed in 4.28 s, "check passed" (commit `c90ef99`). |
| X-011 | Review round 1 (three fresh contexts, commit `c90ef99`) | Methodology and global: minors only. Technical: two majors in the hooks. The raw-data guard applied `cd` to commands but not to redirections (`cd data/raw && echo x > f` passed). The July guard missed wrappers (`timeout`, `nice`, `sudo -u`, `nohup`, an assignment with a quoted value). Six hook mutants survived the 48 hook tests. |
| X-012 | Fix of X-011: new tokenizer `.claude/hooks/shellparse.py` shared by both hooks, per-segment working directory for redirections, wrappers, `find -delete`, `perl -i`, `cp -t`, `>\|`, quoted paths; 53 new hook cases; 16 new mutants M14 to M29 (one per branch) | After the fix: lint clean, **146 passed** (20 existing, 25 protocol, 101 hooks), 5.0 s; **29 of 29 mutants killed**. M12 first survived (no allowed case for a non-runner command naming the flag); two allowed cases were added. |
| X-013 | Review round 2 (technical only, commit `f1929af`), then fix (commit `dd4864c`) | Round 2 found majors: `bash -c`/`eval`, substitutions inside double quotes, arguments after a substitution, globs, the notebook switch `RUN_JULY`, and 18 branches without a test (mutation by hand). Fixed: tokenizer returns nested commands and heredoc bodies; globs matched part by part; case-insensitive; symlinked cwd resolved; July guard knows `RUN_JULY`, `09_final_evaluation`, abbreviations. Accepted and written as limits: variables, aliases, symlinks across commands, MCP terminal tools. After the fix: lint clean, **257 passed** (20 existing, 25 protocol, 212 hooks), 8.0 s; **71 of 71 mutants killed** (first run, no survivor). |
| X-014 | Review round 3 (technical only, commit `9ada486`), minors fixed, final numbers | No blocker or major. After the fixes: lint clean, **262 passed** (20 existing, 25 protocol, 217 hooks), 7.9 s; the 71 mutants of X-013 were killed on the full run, then the five mutants touched afterwards (M32, M62, M70, M72, M73 was merged into M70) were re-run alone: all killed. The full 72-mutant run was not repeated because it takes 3 minutes of CPU. |
