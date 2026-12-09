#!/usr/bin/env python3
"""PreToolUse hook: block writes under data/raw (the raw course data is never edited).

Reads the tool call as JSON on stdin. Exit 0 lets it through; exit 2 blocks it and the
message on stderr goes back to Claude. It fails closed: an input it cannot read is blocked.

It is a guard against accidents, not a sandbox, and its list of writers is closed. It recognises
the file tools (any `*path` field) and, in shell commands: redirections, rm, mv, cp, tee, touch,
chmod, gzip, sed/perl/awk in place, dd, sort -o, tar -C, unzip -d, curl -o, wget -P, find -delete
and find -exec of a writer, xargs fed from data/raw, git rm, mv, checkout, restore and clean,
`cd` and `pushd` before them, wrappers such as sudo or timeout, `bash -c`, `eval`, command
substitutions (also inside double quotes), shell heredocs, simple globs (`data/*`), upper or lower
case, and Python/perl/ruby/node one-liners that call a writing function near a data/raw path.
Not recognised: paths built at run time, shell variables, aliases, a symlink created in a first
command and used in a second, a script whose contents do the writing, tools other than Bash and
the file tools (such as an MCP terminal). Standard library only, Python 3.9 compatible.
"""
import json
import os
import re
import sys
from fnmatch import fnmatchcase
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shellparse import SHELLS, basename, parse, shell_scripts  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
RAW_PARTS = [part.lower() for part in RAW.parts]

ANY_OPERAND = {"tee", "truncate", "touch", "mkdir", "rm", "mv", "rmdir", "chmod", "chown",
               "unlink", "shred", "sponge", "trash", "srm", "chflags", "gzip", "gunzip", "bzip2",
               "xz"}
ANCESTOR_TOO = {"rm", "rmdir", "chmod", "chown", "unlink", "shred", "trash", "srm", "chflags"}
READ_FLAGS = {"--stdout", "--keep", "--dry-run"}  # with a short flag below: gzip stays read only
SHORT_READ_FLAGS = re.compile(r"^-[a-z]*[cktl][a-z]*$")  # -c, -dc, -k, -t, -l
DESTINATION_LAST = {"cp", "rsync", "install", "ln", "scp"}
OPTION_TARGETS = {"tar": ("-C", "--directory"), "unzip": ("-d",), "sort": ("-o", "--output"),
                  "curl": ("-o", "--output", "--output-dir"),
                  "wget": ("-P", "-O", "--directory-prefix")}
GIT_WRITES = {"rm", "mv", "checkout", "restore", "clean"}
GIT_SAFE_FLAGS = {"--staged", "--cached", "-n", "--dry-run"}
FIND_WRITERS = ANY_OPERAND | DESTINATION_LAST | {"sed", "perl", "dd", "awk"}
FIND_EXEC = {"-exec", "-execdir", "-ok", "-okdir"}
FIND_HARMLESS = {"*.pyc", "*.pyo", "__pycache__", ".DS_Store", ".ipynb_checkpoints",
                 ".pytest_cache", ".ruff_cache"}
READ_ONLY_FIRST = {"echo", "printf", "grep", "egrep", "fgrep", "rg", "cat", "head", "tail", "less",
                   "more", "wc", "ls", "diff", "man", "which", "type", "gh", "du", "file", "stat"}
WRITE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
IN_PLACE = re.compile(r"^(--in-place.*|-[A-Za-z]*i[A-Za-z0-9._]*)$")
INTERPRETER = re.compile(r"^(python[0-9.]*|perl|ruby|node|Rscript|php)$")
RAW_TEXT = re.compile(r"data[/\\]raw", re.IGNORECASE)
CODE_WRITE = re.compile(
    r"""open\(\s*[^,)]*,\s*['"][wax+]|"""
    r"""\.(?:touch|mkdir|rmdir|unlink|write_text|write_bytes|to_(?:csv|parquet|excel|json|"""
    r"""feather|pickle|hdf|stata))\(|"""
    r"""os\.(?:remove|replace|rename|truncate|chmod|chown|rmdir|removedirs|makedirs|mkdir|"""
    r"""unlink|system)\(|rmtree|shutil\.(?:move|copy\w*)|subprocess|np\.save\w*|savetxt|"""
    r"""sqlite3|\.rename\(\s*['"]""")


def parts_of(token, cwd):
    token = token.strip()
    if not token or token.startswith("-"):
        return None
    joined = os.path.normpath(os.path.join(cwd, os.path.expanduser(token)))
    return [part.lower() for part in Path(joined).parts]


def touches(token, cwd, ancestor=False):
    """In data/raw (or, with `ancestor`, a directory holding it)? Globs match part by part."""
    parts = parts_of(token, cwd)
    if parts is None or (len(parts) < len(RAW_PARTS) and not ancestor):
        return False
    return all(fnmatchcase(raw, part) for raw, part in zip(RAW_PARTS, parts))


def blocked(reason):
    print(f"BLOCKED: {reason}. data/raw is never edited (CLAUDE.md, data rules).", file=sys.stderr)
    sys.exit(2)


def check_file_tool(tool_input, cwd):
    # file_path (Write, Edit, MultiEdit), notebook_path (NotebookEdit) or any other *path field;
    # text fields such as content or old_string are not paths.
    for key, value in tool_input.items():
        if key.endswith("path") and isinstance(value, str) and touches(value, cwd):
            blocked(f"write to {value}")


def code_writes_raw(text):
    """A writing call with a data/raw path in its own arguments (or just before it)."""
    for match in CODE_WRITE.finditer(text):
        before = re.split(r"[;\n]", text[max(0, match.start() - 80):match.start()])[-1]
        after = text[match.end():match.end() + 150].split(")")[0]
        if RAW_TEXT.search(before + match.group(0) + after):
            return True
    return False


def harmless_find(words):
    names = [words[i + 1] for i, w in enumerate(words[:-1]) if w in ("-name", "-iname")]
    return bool(names) and all(name in FIND_HARMLESS for name in names)


def check_words(words, cwd, fed_from_raw):
    for k, word in enumerate(words):
        exe, args = basename(word), words[k + 1:]
        operands = [a for a in args if not a.startswith("-")]
        read_only = exe in ("gzip", "gunzip", "bzip2", "xz") and (
            READ_FLAGS & set(args) or any(SHORT_READ_FLAGS.match(a) for a in args))
        if exe in ANY_OPERAND and not read_only \
                and any(touches(a, cwd, exe in ANCESTOR_TOO) for a in operands):
            blocked(f"{exe} on data/raw")
        if exe == "mv" and any(touches(a, cwd, True) for a in operands[:-1]):
            blocked("mv of a directory that contains data/raw")
        if exe in ("mv", "cp", "rsync", "install", "ln", "scp"):
            for i, a in enumerate(args):  # -t DIR and --target-directory=DIR name the destination
                target = a.split("=", 1)[1] if a.startswith("--target-directory=") else \
                    args[i + 1] if a in ("-t", "--target-directory") and i + 1 < len(args) else ""
                if target and touches(target, cwd):
                    blocked(f"{exe} into data/raw")
        if exe in DESTINATION_LAST and operands and touches(operands[-1], cwd):
            blocked(f"{exe} into data/raw")
        for flag in OPTION_TARGETS.get(exe, ()):
            for i, a in enumerate(args):
                target = a.split("=", 1)[1] if a.startswith(flag + "=") and flag.startswith("--") \
                    else a[len(flag):] if len(flag) == 2 and a.startswith(flag) and len(a) > 2 \
                    else args[i + 1] if a == flag and i + 1 < len(args) else ""
                if target and touches(target, cwd):
                    blocked(f"{exe} {flag} data/raw")
        if exe in ("sed", "gsed", "perl", "awk", "gawk") and any(IN_PLACE.match(a) for a in args) \
                and any(touches(a, cwd) for a in operands):
            blocked(f"{exe} in place on data/raw")
        if exe == "dd" and any(a.startswith("of=") and touches(a[3:], cwd) for a in args):
            blocked("dd into data/raw")
        if exe == "find":
            writes = "-delete" in args or any(
                a in FIND_EXEC and i + 1 < len(args) and basename(args[i + 1]) in FIND_WRITERS
                for i, a in enumerate(args))
            starts = []
            for a in args:
                if a.startswith("-") or a in ("(", "!"):
                    break
                starts.append(a)
            if writes and any(touches(a, cwd, not harmless_find(args)) for a in starts):
                blocked("find -delete or -exec of a writer on data/raw")
        if exe == "git":  # what follows belongs to git: `git rm` is not the program rm
            if operands and operands[0] in GIT_WRITES \
                    and (not GIT_SAFE_FLAGS & set(args) or "--worktree" in args) \
                    and any(touches(a, cwd, True) for a in operands[1:]):
                blocked(f"git {operands[0]} on data/raw (a path like . holds it: name files)")
            break
        if exe == "xargs" and fed_from_raw and (
                any(basename(w) in ANY_OPERAND | DESTINATION_LAST | SHELLS for w in args)):
            blocked("xargs writing to files listed from data/raw")


def check_bash(command, cwd, depth=0):
    if depth > 4:
        return
    previous_names_raw = False
    for segment in parse(command):
        for _, target in segment.redirects:
            if touches(target, cwd):
                blocked(f"redirection into {target}")
        words = segment.words
        for text in segment.nested + shell_scripts(words):  # substitutions, bash -c, eval
            check_bash(text, cwd, depth + 1)
        if any(basename(w) in SHELLS for w in words):  # a heredoc fed to a shell is a script
            for body in segment.bodies:
                check_bash(body, cwd, depth + 1)
        if any(INTERPRETER.match(basename(w)) for w in words) \
                and code_writes_raw(" ".join(words + segment.bodies)):
            blocked("a script one-liner that writes while naming data/raw")
        names_raw = any(touches(w, cwd, True) for w in words) and not harmless_find(words)
        head = [basename(w) for w in words[:2]]
        if "cd" in head or "pushd" in head:
            args = [w for w in words[head.index("cd" if "cd" in head else "pushd") + 1:]
                    if w == "-" or not w.startswith("-")]
            if args and args[0] != "-":
                cwd = os.path.normpath(os.path.join(cwd, os.path.expanduser(args[0])))
        elif words and basename(words[0]) not in READ_ONLY_FIRST:
            check_words(words, cwd, segment.pipe_in and previous_names_raw)
        previous_names_raw = names_raw


def main():
    try:
        event = json.load(sys.stdin)
        tool, tool_input = event["tool_name"], event.get("tool_input") or {}
        cwd = os.path.realpath(event.get("cwd") or str(ROOT))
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
