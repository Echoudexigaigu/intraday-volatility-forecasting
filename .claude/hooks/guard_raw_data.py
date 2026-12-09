#!/usr/bin/env python3
"""PreToolUse hook: block writes under data/raw (the raw course data is never edited).

Reads the tool call as JSON on stdin. Exit 0 lets it through; exit 2 blocks it and the
message on stderr goes back to Claude. It fails closed: an input it cannot read is blocked.

It is a guard against accidents, not a sandbox. It recognises the file tools (any `*path` field)
and, in shell commands, redirections, rm, mv, cp, tee, touch, chmod, sed -i, perl -i, dd, find
-delete or -exec, `cp -t`, xargs fed from a command that names data/raw, git rm, mv, checkout,
restore and clean, `cd` and `pushd` before them, wrappers such as sudo or timeout, and a few Python
one-liners. Not recognised: paths built at run time, variables, aliases, scripts that write.
Standard library only, Python 3.9 compatible.
"""
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shellparse import basename, parse  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

ANY_OPERAND = {"tee", "truncate", "touch", "mkdir", "rm", "mv", "rmdir", "chmod", "chown",
               "unlink", "shred"}
ANCESTOR_TOO = {"rm", "rmdir", "chmod", "chown", "unlink", "shred"}  # `rm -r data` removes raw
DESTINATION_LAST = {"cp", "rsync", "install", "ln", "scp"}
GIT_WRITES = {"rm", "mv", "checkout", "restore", "clean"}
FIND_WRITES = {"-delete", "-exec", "-execdir", "-ok", "-okdir"}
READ_ONLY_FIRST = {"echo", "printf", "grep", "egrep", "fgrep", "rg", "cat", "head", "tail", "less",
                   "more", "wc", "ls", "diff", "man", "which", "type", "gh", "du", "file", "stat"}
WRITE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
IN_PLACE = re.compile(r"^(--in-place.*|-[A-Za-z]*i[A-Za-z0-9._]*)$")
PYTHON_WRITE = re.compile(
    r"""open\([^)]*['"][wax+][^'"]*['"]|to_csv|to_parquet|write_text|write_bytes|"""
    r"""\.unlink|\.rename|rmtree|shutil\.(move|copy)""")


def resolve(token, cwd):
    token = token.strip()
    if not token or token.startswith("-"):
        return None
    return Path(os.path.normpath(os.path.join(cwd, os.path.expanduser(token))))


def touches(token, cwd, ancestor=False):
    path = resolve(token, cwd)
    if path is None:
        return False
    return path == RAW or RAW in path.parents or (ancestor and path in RAW.parents)


def blocked(reason):
    print(f"BLOCKED: {reason}. data/raw is never edited (CLAUDE.md, data rules).", file=sys.stderr)
    sys.exit(2)


def check_file_tool(tool_input, cwd):
    # file_path (Write, Edit, MultiEdit), notebook_path (NotebookEdit) or any other *path field;
    # text fields such as content or old_string are not paths.
    for key, value in tool_input.items():
        if key.endswith("path") and isinstance(value, str) and touches(value, cwd):
            blocked(f"write to {value}")


def check_words(words, cwd, fed_from_raw):
    for k, word in enumerate(words):
        exe, args = basename(word), words[k + 1:]
        operands = [a for a in args if not a.startswith("-")]
        if exe in ANY_OPERAND and any(touches(a, cwd, exe in ANCESTOR_TOO) for a in operands):
            blocked(f"{exe} on data/raw")
        if exe in ("mv", "cp", "rsync", "install", "ln", "scp"):
            for i, a in enumerate(args):  # -t DIR and --target-directory=DIR name the destination
                target = a.split("=", 1)[1] if a.startswith("--target-directory=") else \
                    args[i + 1] if a in ("-t", "--target-directory") and i + 1 < len(args) else ""
                if target and touches(target, cwd):
                    blocked(f"{exe} into data/raw")
        if exe in DESTINATION_LAST and operands and touches(operands[-1], cwd):
            blocked(f"{exe} into data/raw")
        if exe in ("sed", "perl") and any(IN_PLACE.match(a) for a in args) \
                and any(touches(a, cwd) for a in operands):
            blocked(f"{exe} in place on data/raw")
        if exe == "dd" and any(a.startswith("of=") and touches(a[3:], cwd) for a in args):
            blocked("dd into data/raw")
        if exe == "find" and any(a in FIND_WRITES for a in args) \
                and any(touches(a, cwd, True) for a in operands):
            blocked("find -delete or -exec on data/raw")
        if exe == "git" and operands and operands[0] in GIT_WRITES \
                and any(touches(a, cwd) for a in operands[1:]):
            blocked(f"git {operands[0]} on data/raw")
        if exe == "xargs" and fed_from_raw and any(basename(w) in ANY_OPERAND | DESTINATION_LAST
                                                   for w in args):
            blocked("xargs writing to files listed from data/raw")


def check_bash(command, cwd):
    if re.search(r"\bpython[0-9.]*\b", command) and re.search(r"data[/\\]raw", command) \
            and re.search(r"\s-c\s|<<", command) and PYTHON_WRITE.search(command):
        blocked("a Python one-liner that writes while naming data/raw")
    previous_names_raw = False
    for segment in parse(command):
        for _, target in segment.redirects:
            if touches(target, cwd):
                blocked(f"redirection into {target}")
        words = segment.words
        names_raw = any(touches(w, cwd, True) for w in words)
        if words and basename(words[0]) in ("cd", "pushd"):
            if len(words) > 1:
                cwd = os.path.normpath(os.path.join(cwd, os.path.expanduser(words[1])))
        elif words and basename(words[0]) not in READ_ONLY_FIRST:
            check_words(words, cwd, segment.pipe_in and previous_names_raw)
        previous_names_raw = names_raw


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
