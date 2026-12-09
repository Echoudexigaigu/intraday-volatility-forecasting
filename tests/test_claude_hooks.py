"""The two Claude Code guard hooks: what they block and what they let through."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RAW_HOOK = ROOT / ".claude/hooks/guard_raw_data.py"
JULY_HOOK = ROOT / ".claude/hooks/guard_july.py"


def run(hook, event, env=None, raw=False):
    stdin = event if raw else json.dumps({"cwd": str(ROOT), **event})
    environment = {k: v for k, v in os.environ.items() if k != "ALLOW_FINAL_TEST"}
    environment.update(env or {})
    result = subprocess.run([sys.executable, str(hook)], input=stdin, capture_output=True,
                            text=True, env=environment)
    return result.returncode, result.stderr


def bash(command):
    return {"tool_name": "Bash", "tool_input": {"command": command}}


def tool(name, **tool_input):
    return {"tool_name": name, "tool_input": tool_input}


RAW_BLOCKED = [
    tool("Write", file_path=str(ROOT / "data/raw/TSLA.csv"), content="x"),
    tool("Edit", file_path=str(ROOT / "data/raw/TSLA.csv"), old_string="a", new_string="b"),
    tool("MultiEdit", file_path=str(ROOT / "data/raw/ABR.csv"), edits=[]),
    tool("NotebookEdit", notebook_path=str(ROOT / "data/raw/x.ipynb"), new_source="x"),
    tool("Write", file_path="data/raw/new.csv", content="x"),
    tool("Write", file_path=str(ROOT / "data/features/../raw/new.csv"), content="x"),
    bash("rm data/raw/ABR.csv"),
    bash("echo x > data/raw/new.csv"),
    bash("echo x >> ./data/raw/ABR.csv"),
    bash("cp /tmp/a.csv data/raw/"),
    bash("mv data/raw/ABR.csv /tmp/"),
    bash("sed -i 's/a/b/' data/raw/ABR.csv"),
    bash("cat data/raw/ABR.csv | tee data/raw/copy.csv"),
    bash("cd data && rm raw/ABR.csv"),
    bash("git checkout -- data/raw/ABR.csv"),
    bash("python -c \"open('data/raw/x.csv', 'w').write('1')\""),
]
RAW_ALLOWED = [
    tool("Write", file_path=str(ROOT / "data/processed/x.parquet"), content="x"),
    tool("Write", file_path=str(ROOT / "tests/test_new.py"), content="data/raw"),
    tool("Edit", file_path=str(ROOT / "CLAUDE.md"), old_string="data/raw", new_string="data/raw"),
    tool("Read", file_path=str(ROOT / "data/raw/ABR.csv")),
    bash("head -5 data/raw/TSLA.csv"),
    bash("wc -l data/raw/*.csv"),
    bash("cp data/raw/ABR.csv /tmp/abr.csv"),
    bash("cat data/raw/ABR.csv | tee /tmp/copy.csv"),
    bash("sed -n 1,5p data/raw/ABR.csv"),
    bash("git status"),
    bash("git log --oneline -3 -- data/raw"),
    bash("bash validation_part/check.sh"),
]


@pytest.mark.parametrize("event", RAW_BLOCKED, ids=lambda e: json.dumps(e["tool_input"])[:70])
def test_raw_data_guard_blocks_writes(event):
    code, message = run(RAW_HOOK, event)
    assert code == 2 and "data/raw" in message


@pytest.mark.parametrize("event", RAW_ALLOWED, ids=lambda e: json.dumps(e["tool_input"])[:70])
def test_raw_data_guard_allows_everything_else(event):
    assert run(RAW_HOOK, event)[0] == 0


def test_hooks_fail_closed_on_input_they_cannot_read():
    for hook in (RAW_HOOK, JULY_HOOK):
        assert run(hook, "not json", raw=True)[0] == 2
        assert run(hook, "{}", raw=True)[0] == 2


JULY_BLOCKED = [
    "python scripts/run_regression.py --final-test",
    ".venv/bin/python scripts/run_regression.py --final-test --n-jobs 4 --save-predictions",
    "cd /tmp && python scripts/run_regression.py --horizons 5 --final-test",
    "FOO=1 python3.12 scripts/run_regression.py --final-test",
    "python -c \"from src.validation import expanding_window_folds as f; "
    "f(t, 5, c, include_test=True)\"",
    "python - <<'EOF'\nimport pandas\nx = july_test\nEOF",
    "python -c \"print('2021-07-05')\"",
    "bash -c 'python scripts/run_regression.py --final-test'",
]
JULY_ALLOWED = [
    "python scripts/run_regression.py --pilot",
    "python scripts/run_regression.py --horizons 5 --folds fold_1 --features all",
    "python -m pytest -q tests",
    "bash validation_part/check.sh",
    "git commit -m \"docs: explain --final-test\"",
    "grep -n final-test scripts/run_regression.py",
    "gh pr create --body 'the evaluation owner runs --final-test once'",
    "python -c \"print('2021-06-30')\"",
]


@pytest.mark.parametrize("command", JULY_BLOCKED, ids=lambda c: c[:60])
def test_july_guard_blocks_runs(command):
    code, message = run(JULY_HOOK, bash(command))
    assert code == 2 and "July" in message


@pytest.mark.parametrize("command", JULY_ALLOWED, ids=lambda c: c[:60])
def test_july_guard_allows_ordinary_commands(command):
    assert run(JULY_HOOK, bash(command))[0] == 0


def test_july_guard_ignores_other_tools_and_honours_the_owner_switch():
    assert run(JULY_HOOK, tool("Write", file_path="x.py", content="--final-test"))[0] == 0
    command = bash("python scripts/run_regression.py --final-test")
    assert run(JULY_HOOK, command)[0] == 2
    assert run(JULY_HOOK, command, env={"ALLOW_FINAL_TEST": "1"})[0] == 0


def test_hooks_are_personal_and_never_wired_in_the_shared_settings():
    # The hooks would apply to every classmate using Claude Code here and would stop the
    # evaluation owner from running July, so they live in the uncommitted settings.local.json.
    shared = ROOT / ".claude/settings.json"
    assert not shared.exists() or "hooks" not in json.loads(shared.read_text())


def test_example_local_settings_wire_both_hooks_with_scripts_that_exist():
    settings = json.loads((ROOT / ".claude/hooks/settings.local.example.json").read_text())
    entries = settings["hooks"]["PreToolUse"]
    commands = [h["command"] for e in entries for h in e["hooks"]]
    assert len(commands) == 2
    assert any("guard_raw_data.py" in c for c in commands)
    assert any("guard_july.py" in c for c in commands)
    assert RAW_HOOK.is_file() and JULY_HOOK.is_file()
    assert all("Bash" in e["matcher"] for e in entries)
