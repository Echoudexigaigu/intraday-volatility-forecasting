"""The two Claude Code guard hooks: what they block and what they let through."""
import ast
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
    bash("git restore data/raw/ABR.csv"),
    bash("git mv data/raw/ABR.csv elsewhere.csv"),
    bash("python -c \"open('data/raw/x.csv', 'w').write('1')\""),
    # a changed directory carries over to redirections and to later segments
    bash("cd data/raw && echo x > f"),
    bash("cd data/raw; echo x > f"),
    bash("cd data/raw\necho x > f"),
    bash("pushd data/raw && touch f"),
    # other redirections and quoting
    bash("echo x >| data/raw/f"),
    bash("echo x > \"data/raw/f\""),
    bash("echo x >data/raw/f"),
    # wrappers and command substitution
    bash("sudo rm data/raw/ABR.csv"),
    bash("timeout 5 rm data/raw/ABR.csv"),
    bash("nohup rm data/raw/ABR.csv &"),
    bash("ls $(rm data/raw/ABR.csv)"),
    # other ways of writing
    bash("dd if=/dev/zero of=data/raw/ABR.csv"),
    bash("sed --in-place s/a/b/ data/raw/ABR.csv"),
    bash("perl -pi -e 's/a/b/' data/raw/ABR.csv"),
    bash("find data/raw -name '*.csv' -delete"),
    bash("find data/raw -type f -exec rm {} ;"),
    bash("find data/raw -type f | xargs rm"),
    bash("cp -t data/raw /tmp/a.csv"),
    bash("rm -r data"),
    bash("chmod -R a-w data/raw"),
    # one case for each remaining writer, so that dropping a branch of the guard is noticed
    bash("git clean -fd data/raw"),
    bash("mkdir data/raw/new"),
    bash("truncate -s 0 data/raw/ABR.csv"),
    bash("chown me data/raw/ABR.csv"),
    bash("unlink data/raw/ABR.csv"),
    bash("shred data/raw/ABR.csv"),
    bash("rsync -a /tmp/a/ data/raw/"),
    bash("install -m 644 a.csv data/raw/a.csv"),
    bash("ln -s /tmp/a.csv data/raw/a.csv"),
    bash("scp host:a.csv data/raw/"),
    bash("cp --target-directory=data/raw /tmp/a.csv"),
    bash("ls data | xargs rm"),
    bash("gzip data/raw/ABR.csv"),
    bash("sort -o data/raw/ABR.csv data/raw/ABR.csv"),
    bash("tar -C data/raw -xf a.tar"),
    bash("tar --directory=data/raw -xf a.tar"),
    bash("unzip -d data/raw a.zip"),
    bash("curl -o data/raw/a.csv http://example.com/a.csv"),
    bash("wget -P data/raw http://example.com/a.csv"),
    bash("awk -i inplace '{print}' data/raw/ABR.csv"),
    bash("cat a | sponge data/raw/ABR.csv"),
    bash("mv data data2"),
    bash("git mv data data2"),
    bash("git checkout origin/main -- data"),
    # nested shells, command substitution (also inside double quotes), here documents
    bash("bash -c 'echo x > data/raw/a'"),
    bash("sh -c \"rm data/raw/ABR.csv\""),
    bash("bash -lc 'rm data/raw/ABR.csv'"),
    bash("env bash -c 'rm data/raw/ABR.csv'"),
    bash("eval \"rm data/raw/ABR.csv\""),
    bash("nohup sh -c 'rm data/raw/ABR.csv' &"),
    bash("ls data/raw | xargs -I{} sh -c 'rm {}'"),
    bash("echo \"$(rm data/raw/ABR.csv)\""),
    bash("echo \"`rm data/raw/ABR.csv`\""),
    bash("x=\"$(rm data/raw/ABR.csv)\""),
    bash("cp $(ls *.csv) data/raw/"),
    bash("touch $(date +%s).txt data/raw/x"),
    bash("rm $(echo a) data/raw/ABR.csv"),
    bash("bash <<EOF\nrm data/raw/ABR.csv\nEOF"),
    bash("bash <<< \"rm data/raw/ABR.csv\""),
    bash("cat <<EOF\ndon't\nEOF\nrm data/raw/a"),
    # globs and letter case
    bash("rm -rf data/*"),
    bash("rm -rf data/r*"),
    bash("rm data/*/ABR.csv"),
    bash("rm -rf */raw"),
    bash("rm Data/Raw/ABR.csv"),
    bash("echo x > DATA/raw/a"),
    # more ways to change directory
    bash("cd -P data/raw && rm ABR.csv"),
    bash("cd -- data/raw && touch f"),
    bash("builtin cd data/raw && touch f"),
    bash("X=1 cd data/raw && touch f"),
    bash("echo hi && \\\ncd data/raw && touch f"),
    bash("rm data/ra\\\nw/ABR.csv"),
    bash("rm data/ra\\w/ABR.csv"),
    # scripts that write
    bash("python -c \"import pandas as pd; df.to_csv('data/raw/a.csv')\""),
    bash("python -c \"df.to_parquet('data/raw/a.parquet')\""),
    bash("python -c \"from pathlib import Path; Path('data/raw/a').write_text('x')\""),
    bash("python -c \"from pathlib import Path; Path('data/raw/a').write_bytes(b'x')\""),
    bash("python -c \"from pathlib import Path; Path('data/raw/a').unlink()\""),
    bash("python -c \"from pathlib import Path; Path('data/raw/a').rename('b')\""),
    bash("python -c \"import shutil; shutil.rmtree('data/raw')\""),
    bash("python -c \"import shutil; shutil.move('data/raw/a', 'b')\""),
    bash("python -c \"import os; os.remove('data/raw/a')\""),
    bash("python -c \"import subprocess; subprocess.run(['rm', 'data/raw/a'])\""),
    bash("python -c \"import numpy as np; np.save('data/raw/a.npy', x)\""),
    bash("python3 -c\"open('data/raw/a','w')\""),
    bash("python3 -Bc \"open('data/raw/a','w')\""),
    bash("python - <<'EOF'\nopen('data/raw/a', 'w').write('x')\nEOF"),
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
    bash("echo 'x > data/raw/f'"),
    bash("git commit -m \"never write > data/raw/x\""),
    bash("cd data && ls raw"),
    bash("cd data/raw && ls"),
    bash("cd data/processed && touch x"),
    bash("mv notes.txt .."),
    bash("rm -r tmp_dir"),
    bash("find data/raw -name '*.csv' | wc -l"),
    bash("cat data/raw/ABR.csv | head -3 > /tmp/x"),
    bash("timeout 5 head data/raw/ABR.csv"),
    bash("perl -ne 'print' data/raw/ABR.csv"),
    bash("git restore --staged tests/test_new.py"),
    bash("python -m pytest -q tests 2>&1 | tail -3"),
    # text that merely mentions the raw path, here documents, harmless cleanups, dry runs
    bash("grep rm data/raw/ABR.csv"),
    bash("echo rm data/raw/ABR.csv"),
    bash("echo \"$(ls data/raw)\""),
    bash("cat <<'EOF' > notes.md\nnever rm data/raw/x\nEOF"),
    bash("git commit -F - <<'EOF'\nmv data/raw/x y\nEOF"),
    bash("cat <<EOF\ndon't\nEOF\nls"),
    bash("find . -name '*.pyc' -delete"),
    bash("find . -name __pycache__ -exec rm -rf {} +"),
    bash("find data -name '*.csv' -exec wc -l {} +"),
    bash("find . -name '*.pyc' | xargs rm"),
    bash("git restore --staged data/raw/ABR.csv"),
    bash("git clean -n data/raw"),
    bash("git rm --dry-run data/raw/ABR.csv"),
    bash("git rm --cached data/raw/ABR.csv"),
    bash("gzip -c data/raw/ABR.csv > /tmp/a.gz"),
    bash("gzip -dc data/raw/ABR.csv.gz > /tmp/a.csv"),
    bash("tar -cf /tmp/raw.tar data/raw"),
    bash("curl -o /tmp/a.csv http://example.com/a.csv"),
    bash("cd -P data/processed && touch x"),
    bash("python -c \"import pandas as pd; df = pd.read_csv('data/raw/ABR.csv'); "
         "df.to_parquet('data/processed/x.parquet')\""),
    bash("python -c \"print(df.rename(columns=str.lower)); open('data/raw/a.csv').read()\""),
    bash("python -c \"open('abc.txt').read(); print('data/raw')\""),
]


@pytest.mark.parametrize("event", RAW_BLOCKED, ids=lambda e: json.dumps(e["tool_input"])[:70])
def test_raw_data_guard_blocks_writes(event):
    code, message = run(RAW_HOOK, event)
    assert code == 2 and "data/raw" in message


@pytest.mark.parametrize("event", RAW_ALLOWED, ids=lambda e: json.dumps(e["tool_input"])[:70])
def test_raw_data_guard_allows_everything_else(event):
    assert run(RAW_HOOK, event)[0] == 0


def test_raw_data_guard_resolves_a_symlinked_working_directory(tmp_path):
    link = tmp_path / "repo"
    link.symlink_to(ROOT, target_is_directory=True)
    event = {"cwd": str(link), **bash("rm data/raw/ABR.csv")}
    code, _ = run(RAW_HOOK, json.dumps(event), raw=True)
    assert code == 2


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
    "python -c \"print('2021-08-03')\"",
    "python -c \"run(final_test=True)\"",
    "bash -c 'python scripts/run_regression.py --final-test'",
    # wrappers, assignments with quoted values, subshells, scripts
    "timeout 600 python scripts/run_regression.py --final-test",
    "nice -n 5 python scripts/run_regression.py --final-test",
    "sudo -u me python scripts/run_regression.py --final-test",
    "nohup python scripts/run_regression.py --final-test &",
    "time python scripts/run_regression.py --final-test",
    "exec python scripts/run_regression.py --final-test",
    "FOO=\"a b\" python scripts/run_regression.py --final-test",
    "cd x && (python scripts/run_regression.py --final-test)",
    "xargs -n1 python scripts/run_regression.py --final-test",
    "./run.sh --final-test",
    # each program-detection branch alone
    "./run --final-test",
    "run.sh --final-test",
    # substitutions, nested shells, notebooks, abbreviations, other spellings
    "python scripts/run_regression.py --out $(date +%F) --final-test",
    "python scripts/run_regression.py --out `git rev-parse HEAD` --final-test",
    "out=\"$(python scripts/run_regression.py --final-test)\"",
    "eval \"python scripts/run_regression.py --final-test\"",
    "jupyter nbconvert --execute notebooks/09_final_evaluation.ipynb",
    "papermill nb.ipynb out.ipynb -p RUN_JULY True",
    "python scripts/run_regression.py --final",
    "python scripts/run_regression.py --final-t",
    "python -c \"run(final_test=1)\"",
    "python -c \"print('20210705')\"",
    "python -c \"print('2021/07/01')\"",
    "python -c \"print('2021-8-1')\"",
    "python - <<EOF\nrun(final_test=True)\nEOF",
    "FOO=1 ./run --final-test",
    "python scripts/run_regression.py --fi",
    "python scripts/run_regression.py --fina",
    "python scripts/run_regression.py --final-",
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
    "echo python scripts/run_regression.py --final-test",
    "mv report-2021-07.txt old/",
    "ls --final-test",
    "cat notes.txt | grep final-test",
    "timeout 60 python -m pytest -q tests",
    "python scripts/run_regression.py --horizons 15 --folds fold_2 --models ridge",
    "python scripts/run_regression.py --find x",
    "python -m pytest -q tests  # not the --final-test run",
    "python -c \"print(1)\" && git commit -m \"x --final-test\"",
    "python -c \"print(1)\"; echo --final-test",
    "cat > notes.md <<'EOF'\npython scripts/run_regression.py --final-test\nEOF",
    "git commit -F - <<'EOF'\npython scripts/run_regression.py --final-test\nEOF",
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
    for other in ("0", "", "true"):  # only the value 1 is the owner switch
        assert run(JULY_HOOK, command, env={"ALLOW_FINAL_TEST": other})[0] == 2


def test_hooks_stay_valid_python_3_9_syntax():
    # The settings run them with the system python3, which may be older than the test interpreter.
    for hook in (RAW_HOOK, JULY_HOOK, ROOT / ".claude/hooks/shellparse.py"):
        ast.parse(hook.read_text(), feature_version=(3, 9))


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
