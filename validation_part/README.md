# validation_part: the validation work of this project

My part of the team project is validation (PDF section 6). Everything of mine that is not a test
or Claude Code configuration is here; classmates' files are never edited.

| File | What it is |
|---|---|
| `STATUS.md` | Where things stand, at most 300 words, rewritten at each stage |
| `DECISIONS.md` | Decision log: what, why, alternatives |
| `EXPERIMENTS.md` | Everything run, including failures, with numbers and commits |
| `PROPOSALS.md` | Suggestions for classmates, grouped by owner, ranked |
| `reports/NN-<slug>.md` | One report per stage |
| `check.sh` | The one check command: lint + all tests, no data needed |
| `protocol.py` | The validation protocol (PDF section 6): folds, inner split, audit, coverage rule, fingerprint |
| `verify_protocol.py` | Runs the protocol on the active build (rows before the final split only) and writes the report tables |
| `build_preprocessing.py` | Regenerates the preprocessing build from notebook 02's own cells, notebook untouched |
| `model_study.py` | Stage 02 library: the team's models through the protocol, zero-RV policy, nested feature selection, selection rule |
| `run_study.py` | Stage 02 runs (policy probe, model grid, quote comparison); one CSV per task in `data/processed/stage02/` |
| `report_study.py` | Stage 02 tables, figures and frozen files, from those CSVs |
| `final_run.py` | Runs the frozen configurations once on the final period (`--dry-fold` tests the path on a development fold) |
| `tracks.py`, `run_tracks.py`, `report_tracks.py` | Stage 04: HAR-RV, ensemble, significance tests, SHAP; one task per horizon x fold in `data/processed/stage04/`, then tables and figures in `reports/04-*` |
| `reconcile_rmse.py` | Stage 04: scores the same rows under the models owner's and our epsilon and zero-RV rules (why 0.59 against 0.485 at H = 5) |
| `frozen/h{5,15,30}.json` | The frozen configuration per horizon |
| `ruff.toml` | Lint settings for the files this part adds |

Other places: `CLAUDE.md` (rules and workflow), `tests/test_validation_protocol.py`,
`tests/test_protocol_module.py` and `tests/test_claude_hooks.py`, `.claude/hooks/` and
`.claude/skills/stage-review/`. The assignment `intraday_project.pdf` sits at the repository root
but is kept out of Git (my `.git/info/exclude`); the docs cite it by name.

## Environment (Python 3.10 or later)

```bash
mamba create -y -p ./.venv -c conda-forge python=3.12 numpy pandas pyarrow scipy scikit-learn \
  xgboost matplotlib seaborn pyyaml pytest ruff exchange-calendars
```

Built this way in about 30 seconds (conda-forge ships the OpenMP runtime XGBoost needs). With pip:
`python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt ruff pytest`, and on a Mac
`brew install libomp` first. `./.venv` is ignored by Git. Versions used for the recorded results:
Python 3.12.16, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, xgboost 3.4.2, ruff 0.17.6,
pytest 9.2.0.

## Commands, from the repository root

```bash
bash validation_part/check.sh                       # lint + all tests (about 15 s, no data)
.venv/bin/python validation_part/build_preprocessing.py  # regenerate the build (14 s), needs data/raw
.venv/bin/python validation_part/verify_protocol.py      # protocol on the build, writes reports/01-*.csv
```

## Guard hooks (optional, personal)

`.claude/hooks/` holds two Claude Code hooks: no writes under `data/raw`, no July or final-test
run. They are not wired in any committed settings. To use them, copy
`.claude/hooks/settings.local.example.json` to `.claude/settings.local.json` and keep that file out
of Git (for example with a line in `.git/info/exclude`). To run July on purpose, start Claude Code
with `ALLOW_FINAL_TEST=1`.

The hooks run with `python3` from the PATH, which must exist: a missing interpreter returns exit
code 127, which Claude Code does not treat as a block. They are guards against accidents, not a
sandbox (see the limits in `reports/00-setup.md`, section 4).
