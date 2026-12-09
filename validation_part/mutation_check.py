"""Show that the validation tests fail when the behaviour they guard is broken.

For each mutant the script copies the code to a temporary directory, breaks one thing there, and
runs the protocol and hook tests. A mutant is killed when the tests that should notice it fail.
Nothing in the repository is modified. Run from anywhere:

    .venv/bin/python validation_part/mutation_check.py

Exit status 0 means the unmodified copy passes and every mutant was killed.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COPIED = ["src", "scripts", "tests", "configs", ".claude"]
TESTS = ["tests/test_validation_protocol.py", "tests/test_claude_hooks.py"]
P = "tests/test_validation_protocol.py::"
H = "tests/test_claude_hooks.py::"

VALIDATION = "src/validation.py"
RUNNER = "scripts/run_regression.py"
RAW = ".claude/hooks/guard_raw_data.py"
JULY = ".claude/hooks/guard_july.py"

# (id, what is broken, file, text to replace, replacement, tests that must fail)
MUTANTS = [
    ("M1", "no H-minute gap: training only needs to start before the period",
     VALIDATION, "train = (finish < start).to_numpy()", "train = (t < start).to_numpy()",
     [P + "test_h_minute_gap_separates_training_from_every_scored_origin",
      P + "test_no_target_window_reaches_into_or_past_its_period",
      P + "test_boundary_origins_are_excluded_exactly"]),
    ("M2", "scored windows may run past the end of their period",
     VALIDATION, "score = ((t >= start) & (finish < end)).to_numpy()",
     "score = (t >= start).to_numpy()",
     [P + "test_no_target_window_reaches_into_or_past_its_period",
      P + "test_training_windows_expand_and_scored_periods_never_overlap"]),
    ("M3", "the July fold is produced by default",
     VALIDATION, "def expanding_window_folds(timestamps, horizon, cfg, include_test=False):",
     "def expanding_window_folds(timestamps, horizon, cfg, include_test=True):",
     [P + "test_default_folds_are_the_four_months_and_never_the_july_test",
      P + "test_development_folds_never_touch_july"]),
    ("M4", "period boundaries built in UTC instead of New York time",
     VALIDATION, "pd.Timestamp(s, tz=tz), pd.Timestamp(e, tz=tz)",
     "pd.Timestamp(s, tz='UTC'), pd.Timestamp(e, tz='UTC')",
     [P + "test_period_boundaries_are_local_midnights_across_the_march_dst_change"]),
    ("M5", "sliding 45-day training window instead of an expanding one",
     VALIDATION, "train = (finish < start).to_numpy()",
     "train = ((finish < start) & (t >= start - pd.Timedelta(days=45))).to_numpy()",
     [P + "test_training_windows_expand_and_scored_periods_never_overlap"]),
    ("M6", "development panel keeps rows whose window reaches July",
     RUNNER, '"final_test_end_exclusive" if include_test else "final_test_start"',
     '"final_test_end_exclusive"',
     [P + "test_development_panel_drops_windows_that_reach_july_and_final_test_keeps_them"]),
    ("M7", "final test accepted together with development options",
     RUNNER, "if args.final_test and (args.pilot or args.folds):",
     "if False:",
     [P + "test_final_test_run_refuses_development_options_before_reading_any_data"]),
    ("M8", "a fold boundary moved in the configuration",
     "configs/experiment.yaml", '- ["2021-04-01", "2021-05-01"]', '- ["2021-04-15", "2021-05-01"]',
     [P + "test_configured_periods_follow_the_pdf_table"]),
    ("M9", "raw-data guard never recognises a path as raw",
     RAW, "return path == RAW or RAW in path.parents", "return False",
     [H + "test_raw_data_guard_blocks_writes"]),
    ("M10", "raw-data guard lets unreadable input through",
     RAW, 'could not read the tool call ({error!r}).", file=sys.stderr)\n        sys.exit(2)',
     'could not read the tool call ({error!r}).", file=sys.stderr)\n        sys.exit(0)',
     [H + "test_hooks_fail_closed_on_input_they_cannot_read"]),
    ("M11", "July guard never matches a July token",
     JULY, "if JULY.search(command if inline else segment):", "if False:",
     [H + "test_july_guard_blocks_runs"]),
    ("M12", "July guard blocks ordinary commands that only mention the flag",
     JULY, "if not RUNNER.match(first_word(segment)):", "if False:",
     [H + "test_july_guard_allows_ordinary_commands"]),
    ("M13", "the hooks get wired in the shared settings (the file is created)",
     ".claude/settings.json", None, '{"hooks": {"PreToolUse": []}}',
     [H + "test_hooks_are_personal_and_never_wired_in_the_shared_settings"]),
]


def pytest_failures(directory):
    env = {k: v for k, v in os.environ.items() if k != "ALLOW_FINAL_TEST"}
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                             "--tb=no", "-rf", *TESTS], cwd=directory, env=env,
                            capture_output=True, text=True)
    failed = re.findall(r"^FAILED (\S+)", result.stdout, flags=re.M)
    return result.returncode, {re.sub(r"\[.*$", "", name) for name in failed}


def fresh_copy(parent):
    target = Path(parent) / "repo"
    for name in COPIED:
        shutil.copytree(ROOT / name, target / name, ignore=shutil.ignore_patterns("__pycache__"))
    return target


def main():
    ok = True
    with tempfile.TemporaryDirectory() as parent:
        code, failed = pytest_failures(fresh_copy(parent))
        print(f"unmodified copy: {'passes' if code == 0 else 'FAILS ' + str(sorted(failed))}")
        ok &= code == 0
    print(f"\n{'id':4} {'killed':7} {'tests failing':14} what is broken")
    for key, what, file, old, new, must_fail in MUTANTS:
        with tempfile.TemporaryDirectory() as parent:
            copy = fresh_copy(parent)
            if old is None:  # the mutant creates a file that must not exist
                (copy / file).write_text(new)
            else:
                text = (copy / file).read_text()
                if text.count(old) != 1:
                    sys.exit(f"{key}: the text to replace occurs {text.count(old)} times in {file}")
                (copy / file).write_text(text.replace(old, new))
            code, failed = pytest_failures(copy)
        missed = [t for t in must_fail if t not in failed]
        killed = code != 0 and not missed
        ok &= killed
        print(f"{key:4} {'yes' if killed else 'NO':7} {len(failed):<14} {what}")
        for test in missed:
            print(f"       expected to fail but passed: {test}")
    print("\nall mutants killed" if ok else "\nSOME MUTANTS SURVIVED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
