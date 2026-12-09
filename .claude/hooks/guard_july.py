#!/usr/bin/env python3
"""PreToolUse hook (Bash): block any July or final-test run in this Claude Code session.

The July 2021 test belongs to the evaluation owner and is run once, after the protocol is frozen.
This hook is wired only in a personal, uncommitted `.claude/settings.local.json` (see
`settings.local.example.json` in this folder), never in the shared settings. To run July on
purpose, start Claude Code with ALLOW_FINAL_TEST=1 in the environment; a command cannot set that
for the hook, because the hook reads its own process environment.

A command is blocked when one of its segments runs a program (python, make, bash, jupyter, ... or
a `./script`, also behind wrappers such as sudo, timeout, nice or xargs) and a July token appears
in that segment (or, for `-c` and heredocs, anywhere in the command): `--final-test`,
`final_test=True`, `include_test=True`, `july_test`, or a 2021-07 or 2021-08 date. Segments that
start with git, gh, grep, cat, echo and similar are text, not runs. Not recognised: a flag hidden
in a variable (`ARGS=--final-test; python ... $ARGS`), or inside a script's own contents.
It is a guard against accidents, not a sandbox. It fails closed. Python 3.9 compatible.
"""
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shellparse import basename, parse  # noqa: E402

RUNNER = re.compile(r"^(python[0-9.]*|uv|uvx|make|bash|sh|zsh|jupyter|papermill|nbconvert|ipython|"
                    r"conda|mamba)$")
JULY = re.compile(r"--final-test|final_test\s*=\s*True|include_test\s*=\s*True|\bjuly_test\b|"
                  r"2021-0[78]")
TEXT_ONLY_FIRST = {"git", "gh", "echo", "printf", "grep", "egrep", "fgrep", "rg", "cat", "head",
                   "tail", "less", "more", "wc", "ls", "diff", "man", "which", "type", "sed", "awk"}


def is_july_run(command):
    for segment in parse(command):
        words = segment.words
        if not words or basename(words[0]) in TEXT_ONLY_FIRST:
            continue
        runs = any(RUNNER.match(basename(w)) for w in words) \
            or words[0].startswith("./") or words[0].endswith(".sh")
        if not runs:
            continue
        inline = segment.heredoc or "-c" in words
        if JULY.search(command if inline else " ".join(words)):
            return True
    return False


def main():
    try:
        event = json.load(sys.stdin)
        if event["tool_name"] != "Bash" or os.environ.get("ALLOW_FINAL_TEST") == "1":
            return
        if is_july_run(str((event.get("tool_input") or {}).get("command", ""))):
            print("BLOCKED: July / final-test runs are not allowed in this session. The final run "
                  "belongs to the evaluation owner (CLAUDE.md, July rule).", file=sys.stderr)
            sys.exit(2)
    except SystemExit:
        raise
    except Exception as error:  # fail closed
        print(f"BLOCKED: guard_july could not read the tool call ({error!r}).", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
