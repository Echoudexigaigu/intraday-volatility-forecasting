#!/usr/bin/env python3
"""PreToolUse hook: block writes under data/raw (the raw course data is never edited).

Reads the tool call as JSON on stdin. Exit 0 lets it through; exit 2 blocks it and the
message on stderr goes back to Claude. It fails closed: an input it cannot read is blocked.

It is a guard against accidents, not a sandbox: it recognises the file tools and the usual
shell ways of writing (redirections, rm, mv, cp, tee, sed -i, ...), and a few Python one-liners.
Standard library only, Python 3.9 compatible.
"""
import json
import os
import re
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

ANY_ARGUMENT = {"rm", "mv", "tee", "truncate", "touch", "chmod", "chown", "mkdir", "rmdir",
                "unlink", "shred"}
DESTINATION_LAST = {"cp", "rsync", "install", "ln", "scp"}
GIT_WRITES = {"rm", "mv", "checkout", "restore", "clean"}
WRITE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
PYTHON_WRITE = re.compile(
    r"""open\([^)]*['"][wax+][^'"]*['"]|to_csv|to_parquet|write_text|write_bytes|"""
    r"""\.unlink|\.rename|rmtree|shutil\.(move|copy)""")


def under_raw(token, cwd):
    token = token.strip("'\"")
    if not token or token.startswith("-"):
        return False
    path = Path(os.path.normpath(os.path.join(cwd, os.path.expanduser(token))))
    return path == RAW or RAW in path.parents


def blocked(reason):
    print(f"BLOCKED: {reason}. data/raw is never edited (CLAUDE.md, data rules).", file=sys.stderr)
    sys.exit(2)


def check_file_tool(tool_input, cwd):
    # file_path (Write, Edit, MultiEdit), notebook_path (NotebookEdit) or any other *path field;
    # text fields such as content or old_string are not paths.
    for key, value in tool_input.items():
        if key.endswith("path") and isinstance(value, str) and under_raw(value, cwd):
            blocked(f"write to {value}")


def check_bash(command, cwd):
    for target in re.findall(r"(?:^|[^<>&\d])\d?&?>>?\s*(\S+)", command):
        if under_raw(target, cwd):
            blocked(f"redirection into {target}")
    if re.search(r"\bpython[0-9.]*\b", command) and ("-c" in command.split() or "<<" in command) \
            and re.search(r"data[/\\]raw", command) and PYTHON_WRITE.search(command):
        blocked("a Python one-liner that writes while naming data/raw")
    for segment in re.split(r"&&|\|\||[;|\n]", command):
        try:
            words = shlex.split(segment, comments=True)
        except ValueError:
            words = segment.split()
        while words and re.fullmatch(r"\w+=\S*", words[0]):
            words = words[1:]
        if not words:
            continue
        exe, args = Path(words[0]).name, words[1:]
        operands = [a for a in args if not a.startswith("-")]
        if exe == "cd":  # later segments run in the new directory (`cd data && rm raw/x`)
            if operands:
                cwd = os.path.normpath(os.path.join(cwd, os.path.expanduser(operands[0])))
            continue
        if exe in ANY_ARGUMENT and any(under_raw(a, cwd) for a in args):
            blocked(f"{exe} on data/raw")
        if exe in DESTINATION_LAST and operands and under_raw(operands[-1], cwd):
            blocked(f"{exe} into data/raw")
        if exe == "sed" and any(a == "--in-place" or re.fullmatch(r"-[a-zA-Z]*i\S*", a)
                                for a in args) and any(under_raw(a, cwd) for a in args):
            blocked("sed -i on data/raw")
        if exe == "dd" and any(a.startswith("of=") and under_raw(a[3:], cwd) for a in args):
            blocked("dd into data/raw")
        if exe == "git" and operands and operands[0] in GIT_WRITES \
                and any(under_raw(a, cwd) for a in args):
            blocked(f"git {operands[0]} on data/raw")


def main():
    try:
        event = json.load(sys.stdin)
        tool, tool_input = event["tool_name"], event.get("tool_input") or {}
        cwd = event.get("cwd") or str(ROOT)
        if tool == "Bash":
            check_bash(str(tool_input.get("command", "")), cwd)
        elif tool in WRITE_TOOLS:
            check_file_tool(tool_input, cwd)
    except SystemExit:
        raise
    except Exception as error:  # fail closed: an unreadable call is not let through
        print(f"BLOCKED: guard_raw_data could not read the tool call ({error!r}).", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
