"""Show that the validation tests fail when the behaviour they guard is broken.

For each mutant the script copies the code to a temporary directory, breaks one thing there, and
runs the protocol and hook tests. A mutant is killed when the tests that should notice it fail.
Nothing in the repository is modified. Run from anywhere:

    .venv/bin/python validation_part/mutation_check.py          # all mutants, about 3 minutes
    .venv/bin/python validation_part/mutation_check.py M32 M72  # only these, to save time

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
SHELLPARSE = ".claude/hooks/shellparse.py"
RB = [H + "test_raw_data_guard_blocks_writes"]
JB = [H + "test_july_guard_blocks_runs"]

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
    ("M9", "raw guard never recognises a path as raw",
     RAW, "return all(fnmatchcase(raw, part) for raw, part in zip(RAW_PARTS, parts))",
     "return False", [H + "test_raw_data_guard_blocks_writes"]),
    ("M10", "raw guard lets unreadable input through",
     RAW, 'could not read the tool call ({error!r}).", file=sys.stderr)\n        sys.exit(2)',
     'could not read the tool call ({error!r}).", file=sys.stderr)\n        sys.exit(0)',
     [H + "test_hooks_fail_closed_on_input_they_cannot_read"]),
    ("M11", "July guard never matches a July token",
     JULY, 'if runs and JULY.search(" ".join(words + segment.bodies)):', "if False:",
     [H + "test_july_guard_blocks_runs"]),
    ("M12", "July guard blocks commands that only mention a flag",
     JULY, "if runs and JULY.search(", "if JULY.search(",
     [H + "test_july_guard_allows_ordinary_commands"]),
    ("M13", "the hooks get wired in the shared settings (the file is created)",
     ".claude/settings.json", None, '{"hooks": {"PreToolUse": []}}',
     [H + "test_hooks_are_personal_and_never_wired_in_the_shared_settings"]),
    # One mutant per branch of the protocol code and of the hooks
    ("M14", "training window may end exactly at the period start (<= instead of <)",
     VALIDATION, "train = (finish < start).to_numpy()", "train = (finish <= start).to_numpy()",
     [P + "test_boundary_origins_are_excluded_exactly"]),
    ("M15", "scored window may end exactly at the period end (<= instead of <)",
     VALIDATION, "(finish < end)).to_numpy()", "(finish <= end)).to_numpy()",
     [P + "test_boundary_origins_are_excluded_exactly"]),
    ("M16", "the first minute of a period is not scored (> instead of >=)",
     VALIDATION, "((t >= start) & (finish < end))", "((t > start) & (finish < end))",
     [P + "test_h_minute_gap_separates_training_from_every_scored_origin"]),
    # raw-data guard
    ("M17", "raw guard forgets the directory changed by cd",
     RAW, "cwd = os.path.normpath(os.path.join(cwd, os.path.expanduser(args[0])))", "pass", RB),
    ("M18", "raw guard misses dd of=", RAW, 'if exe == "dd" and any(', "if False and any(", RB),
    ("M19", "raw guard misses sed --in-place", RAW,
     'IN_PLACE = re.compile(r"^(--in-place.*|', 'IN_PLACE = re.compile(r"^(', RB),
    ("M20", "raw guard misses find -delete", RAW,
     'writes = "-delete" in args or any(', "writes = False or any(", RB),
    ("M21", "raw guard misses find -exec of a writer", RAW,
     "a in FIND_EXEC and", "False and", RB),
    ("M22", "raw guard ignores a parent directory removed recursively", RAW,
     'ANCESTOR_TOO = {"rm", "rmdir", "chmod", "chown", "unlink", "shred", "trash", "srm", '
     '"chflags"}', "ANCESTOR_TOO = set()", RB),
    ("M23", "raw guard misses xargs fed from data/raw", RAW,
     'if exe == "xargs" and fed_from_raw and (', "if False and (", RB),
    ("M24", "raw guard misses git clean", RAW,
     'GIT_WRITES = {"rm", "mv", "checkout", "restore", "clean"}',
     'GIT_WRITES = {"rm", "mv", "checkout", "restore"}', RB),
    ("M25", "raw guard misses truncate", RAW, '"truncate", ', "", RB),
    ("M26", "raw guard misses mkdir", RAW, '"mkdir", ', "", RB),
    ("M27", "raw guard misses unlink and shred", RAW, '"unlink", "shred", "sponge", ',
     '"sponge", ', RB),
    ("M28", "raw guard misses cp -t / --target-directory=", RAW,
     'a.startswith("--target-directory=")', "False", RB),
    ("M29", "raw guard misses rsync, install, ln and scp destinations", RAW,
     'DESTINATION_LAST = {"cp", "rsync", "install", "ln", "scp"}', 'DESTINATION_LAST = {"cp"}', RB),
    ("M30", "raw guard forgets that a directory name lists raw files", RAW,
     "names_raw = any(touches(w, cwd, True) for w in words)",
     "names_raw = any(touches(w, cwd) for w in words)", RB),
    ("M31", "raw guard treats grep and echo like a writer", RAW,
     "elif words and basename(words[0]) not in READ_ONLY_FIRST:", "elif words:",
     [H + "test_raw_data_guard_allows_everything_else"]),
    ("M32", "raw guard blocks gzip -c (read only)", RAW,
     "and not read_only", "and not False",
     [H + "test_raw_data_guard_allows_everything_else"]),
    ("M33", "raw guard misses tar -C, unzip -d, curl -o, wget -P, sort -o", RAW,
     "for flag in OPTION_TARGETS.get(exe, ()):", "for flag in ():", RB),
    ("M34", "raw guard blocks harmless find cleanups", RAW,
     'FIND_HARMLESS = {"*.pyc"', 'FIND_HARMLESS = {"zzz"',
     [H + "test_raw_data_guard_allows_everything_else"]),
    ("M35", "raw guard blocks git dry runs and --staged", RAW,
     'GIT_SAFE_FLAGS = {"--staged", "--cached", "-n", "--dry-run"}', "GIT_SAFE_FLAGS = set()",
     [H + "test_raw_data_guard_allows_everything_else"]),
    ("M36", "raw guard misses mv of the directory that holds data/raw", RAW,
     'if exe == "mv" and any(touches(a, cwd, True) for a in operands[:-1]):', "if False:", RB),
    ("M37", "raw guard does not resolve a symlinked working directory", RAW,
     'cwd = os.path.realpath(event.get("cwd") or str(ROOT))',
     'cwd = event.get("cwd") or str(ROOT)',
     [H + "test_raw_data_guard_resolves_a_symlinked_working_directory"]),
    ("M38", "raw guard does not match globs", RAW,
     "fnmatchcase(raw, part)", "raw == part", RB),
    ("M39", "raw guard misses a script that opens a file for writing", RAW,
     r"open\(\s*[^,)]*,", r"zzzopen", RB),
    ("M40", "raw guard misses write_text, to_csv, unlink and other method calls", RAW,
     r"\.(?:touch|mkdir|rmdir|unlink|write_text|write_bytes|to_(?:csv|parquet|excel|json|",
     r"\.(?:zzz|to_(?:zzz|", RB),
    ("M41", "raw guard misses os.remove and the other os functions", RAW,
     r"os\.(?:remove|replace|rename|truncate|chmod|chown|rmdir|removedirs|makedirs|mkdir|",
     r"os\.(?:zzz|", RB),
    ("M42", "raw guard misses shutil.rmtree", RAW, "rmtree|shutil", "zzz|shutil", RB),
    ("M43", "raw guard misses shutil.move and copy", RAW,
     r"shutil\.(?:move|copy\w*)", "zzz", RB),
    ("M44", "raw guard misses subprocess", RAW, "subprocess|np", "zzz|np", RB),
    ("M45", "raw guard misses numpy saves", RAW, r"np\.save\w*", "zzz", RB),
    ("M46", "raw guard ignores scripts of other interpreters", RAW,
     'INTERPRETER = re.compile(r"^(python[0-9.]*|perl|ruby|node|Rscript|php)$")',
     'INTERPRETER = re.compile(r"^(zzz)$")', RB),
    ("M47", "raw guard does not look inside bash -c", SHELLPARSE,
     "if SHELL_C.match(words[j]):", "if False:", RB),
    ("M48", "raw guard does not look inside eval", SHELLPARSE,
     'if name == "eval" and k + 1 < len(words):', "if False:", RB),
    ("M49", "raw guard does not look inside command substitutions", RAW,
     "for text in segment.nested + shell_scripts(words):", "for text in shell_scripts(words):", RB),
    ("M50", "raw guard does not run a heredoc fed to a shell", RAW,
     "if any(basename(w) in SHELLS for w in words):", "if False:", RB),
    # tokenizer
    ("M51", "tokenizer keeps double quotes in words", SHELLPARSE, "elif c == '\"':",
     "elif False:", RB),
    ("M52", "tokenizer ignores output redirections", SHELLPARSE,
     'elif kind == "op" and text in REDIRECT_OUT:', "elif False:", RB),
    ("M53", "tokenizer does not treat a newline as a separator", SHELLPARSE,
     'tokens.append(("op", "\\n"))', "pass", RB),
    ("M54", "tokenizer does not see substitutions outside quotes", SHELLPARSE,
     'elif c == "`" or command.startswith("$(", i):', "elif False:", RB),
    ("M55", "tokenizer does not see substitutions inside double quotes", SHELLPARSE,
     'elif command[j] == "`" or command.startswith("$(", j):', "elif False:", RB),
    ("M56", "tokenizer reads heredoc bodies as commands", SHELLPARSE,
     "i = read_body(i + 1) if pending else i + 1", "i = i + 1",
     [H + "test_raw_data_guard_allows_everything_else",
      H + "test_july_guard_allows_ordinary_commands"]),
    ("M57", "tokenizer reads comments as commands", SHELLPARSE,
     'elif c == "#" and not word and not has_word:', "elif False:",
     [H + "test_july_guard_allows_ordinary_commands"]),
    ("M58", "tokenizer ignores backslash escapes", SHELLPARSE,
     'if c == "\\\\" and i + 1 < n:', "if False:", RB),
    ("M59", "tokenizer keeps variable assignments as the first word", SHELLPARSE,
     "while words and ASSIGNMENT.match(words[0]):", "while False:", JB),
    # July guard
    ("M60", "July guard forgets 2021-07 and 2021-08 dates", JULY, "2021-0[78]|", "", JB),
    ("M61", "July guard forgets final_test=True", JULY, "(?:final_test|include_test)",
     "(?:include_test)", JB),
    ("M62", "July guard only looks at the first word (wrappers get through)", JULY,
     "runs = any(RUNNER.match(basename(w)) for w in words)",
     "runs = RUNNER.match(basename(words[0])) is not None", JB),
    ("M63", "July guard treats git and echo like a run", JULY,
     "if not words or basename(words[0]) in TEXT_ONLY_FIRST:", "if not words:",
     [H + "test_july_guard_allows_ordinary_commands"]),
    ("M64", "July guard forgets ./script", JULY, 'or words[0].startswith("./")', "or False", JB),
    ("M65", "July guard forgets script.sh", JULY, 'or words[0].endswith(".sh")', "or False", JB),
    ("M66", "July guard does not look inside substitutions, bash -c or eval", JULY,
     "segment.nested + shell_scripts(", "shell_scripts(", JB),
    ("M67", "July guard does not read heredoc bodies", JULY,
     '" ".join(words + segment.bodies)', '" ".join(words)', JB),
    ("M68", "July guard forgets the RUN_JULY switch", JULY, r"RUN_JULY\W{1,3}True|", "", JB),
    ("M69", "July guard forgets the final-evaluation notebook", JULY,
     "09_final_evaluation|", "", JB),
    ("M70", "July guard forgets abbreviations of --final-test", JULY,
     r"--fi(?:n(?:a(?:l(?:-(?:t(?:e(?:st?)?)?)?)?)?)?)?(?![\w-])|", "", JB),
    ("M71", "July guard forgets july_test", JULY, r"\bjuly_test\b|", "", JB),
    ("M72", "July guard accepts any value of ALLOW_FINAL_TEST", JULY,
     'os.environ.get("ALLOW_FINAL_TEST") == "1"', 'os.environ.get("ALLOW_FINAL_TEST")',
     [H + "test_july_guard_ignores_other_tools_and_honours_the_owner_switch"]),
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
    chosen = set(sys.argv[1:])
    for key, what, file, old, new, must_fail in MUTANTS:
        if chosen and key not in chosen:
            continue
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
