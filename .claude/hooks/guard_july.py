#!/usr/bin/env python3
"""PreToolUse hook (Bash): block any July or final-test run in this Claude Code session.

The July 2021 test belongs to the evaluation owner and is run once, after the protocol is frozen.
This hook is wired only in a personal, uncommitted `.claude/settings.local.json` (see
`settings.local.example.json` in this folder), never in the shared settings. To run July on
purpose, start Claude Code with ALLOW_FINAL_TEST=1 in the environment; a command cannot set that
for the hook, because the hook reads its own process environment.

A command is blocked when a program runner (python, make, bash, jupyter, ...) starts one of its
segments and a July token appears in that segment (or, for `python -c` and heredocs, anywhere in
the command): `--final-test`, `final_test=True`, `include_test=True`, `july_test`, or a 2021-07 or
2021-08 date. Plain text such as a commit message or a grep is not a run and is let through.
It is a guard against accidents, not a sandbox. It fails closed. Python 3.9 compatible.
"""
import json
import os
import re
import sys
from pathlib import Path

RUNNER = re.compile(r"^(python[0-9.]*|uv|uvx|make|bash|sh|zsh|jupyter|papermill|nbconvert|ipython|"
                    r"conda|mamba)$")
JULY = re.compile(r"--final-test|final_test\s*=\s*True|include_test\s*=\s*True|\bjuly_test\b|"
                  r"2021-0[78]")
WRAPPERS = {"sudo", "time", "env", "nohup", "exec", "command"}


def first_word(segment):
    words = segment.strip().lstrip("({ ").split()
    while words and (re.fullmatch(r"\w+=\S*", words[0]) or words[0] in WRAPPERS):
        words = words[1:]
    return Path(words[0]).name if words else ""


def is_july_run(command):
    for segment in re.split(r"&&|\|\||[;|\n&]", command):
        if not RUNNER.match(first_word(segment)):
            continue
        inline = "<<" in segment or re.search(r"\s-c\s", segment)
        if JULY.search(command if inline else segment):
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
