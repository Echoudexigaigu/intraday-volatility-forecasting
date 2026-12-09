"""A small shell tokenizer shared by the two guard hooks. Standard library, Python 3.9 compatible.

It is not a shell. It knows quotes, backslashes (also before a newline), comments, the separators
`; && || | & ( )` and newline, and the redirections `> >> >| &> >& < << <<<`. Text inside quotes
stays one word, so a commit message that mentions a path or a flag is not mistaken for a command.
Command substitutions (`$(...)` and backticks, also inside double quotes) are returned as nested
command texts for the caller to check, and leave a placeholder word in the outer command. Heredoc
bodies are kept apart from the commands: they are text, unless the command runs a shell or a
Python interpreter on them. Variables, aliases and globs are not expanded.
"""
import re
from collections import namedtuple
from pathlib import Path

Segment = namedtuple("Segment", "words redirects heredoc pipe_in nested bodies")
SEPARATORS = {";", ";;", "&&", "||", "|", "&", "(", ")", "\n"}
REDIRECT_OUT = {">", ">>", ">|", "&>", "&>>", ">&"}
ASSIGNMENT = re.compile(r"^[A-Za-z_]\w*=")
OPERATOR_CHARS = ";&|<>()"
SHELLS = {"sh", "bash", "zsh", "dash", "ksh"}
SHELL_C = re.compile(r"^-[A-Za-z]*c[A-Za-z]*$")
PLACEHOLDER = "SUBST"


def basename(word):
    return Path(word).name


def shell_scripts(words):
    """Texts a segment hands to a shell: `bash -c 'script'`, `eval args`."""
    scripts = []
    for k, word in enumerate(words):
        name = basename(word)
        if name == "eval" and k + 1 < len(words):
            scripts.append(" ".join(words[k + 1:]))
        if name in SHELLS:
            for j in range(k + 1, len(words)):
                if SHELL_C.match(words[j]):
                    rest = [w for w in words[j + 1:] if not w.startswith("-")]
                    if rest:
                        scripts.append(rest[0])
                    break
    return scripts


def read_substitution(text, i):
    """text[i:] starts with `$(` or a backtick: return (inner text, index after it)."""
    n = len(text)
    if text[i] == "`":
        j = i + 1
        while j < n and text[j] != "`":
            j += 2 if text[j] == "\\" else 1
        return text[i + 1:j], min(j + 1, n)
    depth, j, quote = 1, i + 2, ""
    while j < n and depth:
        c = text[j]
        if quote:
            quote = "" if c == quote else quote
        elif c in "'\"":
            quote = c
        elif c == "\\":
            j += 1
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        j += 1
    return (text[i + 2:j - 1] if depth == 0 else text[i + 2:j]), j


def tokenize(command):
    """List of (kind, text): "word", "op", "sub" (nested command text), "body" (heredoc text)."""
    tokens, word, has_word, i, n = [], [], False, 0, len(command)
    pending = []  # (delimiter, strip_tabs) of heredocs waiting for their body

    def flush():
        nonlocal word, has_word
        if word or has_word:
            tokens.append(("word", "".join(word)))
        word, has_word = [], False

    def substitution(i):
        inner, end = read_substitution(command, i)
        tokens.append(("sub", inner))
        word.append(PLACEHOLDER)
        return end

    def read_body(i):
        """i is just after a newline: take the lines up to the delimiter of each heredoc."""
        for delimiter, strip_tabs in pending:
            lines = []
            while i < n:
                end = command.find("\n", i)
                end = n if end < 0 else end
                line = command[i:end]
                i = end + 1
                if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                    break
                lines.append(line)
            tokens.append(("body", "\n".join(lines)))
        pending.clear()
        return i

    while i < n:
        c = command[i]
        if c == "\\" and i + 1 < n:
            if command[i + 1] != "\n":
                word.append(command[i + 1])
                has_word = True
            i += 2
        elif c == "'":
            end = command.find("'", i + 1)
            end = n if end < 0 else end
            word.append(command[i + 1:end])
            has_word, i = True, end + 1
        elif c == '"':
            j = i + 1
            while j < n and command[j] != '"':
                if command[j] == "\\" and j + 1 < n and command[j + 1] in '"\\$`':
                    word.append(command[j + 1])
                    j += 2
                elif command[j] == "`" or command.startswith("$(", j):
                    j = substitution(j)
                else:
                    word.append(command[j])
                    j += 1
            has_word, i = True, j + 1
        elif c == "`" or command.startswith("$(", i):
            has_word = True
            i = substitution(i)
        elif c in " \t\r":
            flush()
            i += 1
        elif c == "\n":
            flush()
            i = read_body(i + 1) if pending else i + 1
            tokens.append(("op", "\n"))
        elif c == "#" and not word and not has_word:
            end = command.find("\n", i)
            i = n if end < 0 else end
        elif c in OPERATOR_CHARS:
            flush()
            three, two = command[i:i + 3], command[i:i + 2]
            op = three if three in ("<<<", "&>>") else \
                two if two in ("&&", "||", ">>", ">|", "<<", ">&", "&>", ";;") else c
            tokens.append(("op", op))
            i += len(op)
            if op == "<<":  # the delimiter word follows and is not a command word
                dash = command.startswith("-", i)
                i += 1 if dash else 0
                while i < n and command[i] in " \t":
                    i += 1
                start, quote = i, ""
                while i < n and (quote or command[i] not in " \t\n;&|<>()"):
                    if command[i] in "'\"" and not quote:
                        quote = command[i]
                    elif command[i] == quote:
                        quote = ""
                    i += 1
                pending.append((command[start:i].strip("'\""), dash))
        else:
            word.append(c)
            has_word, i = True, i + 1
    flush()
    return tokens


def parse(command):
    """Split a command line into Segments (words, output redirections, heredoc flag, piped-in,
    nested substitution texts, heredoc bodies)."""
    segments, tokens, k = [], tokenize(command), 0
    state = {"words": [], "redirects": [], "heredoc": False, "pipe_in": False, "nested": [],
             "bodies": []}

    def close(separator):
        words = state["words"]
        while words and ASSIGNMENT.match(words[0]):
            words = words[1:]
        if words or state["redirects"] or state["nested"]:
            segments.append(Segment(words, state["redirects"], state["heredoc"], state["pipe_in"],
                                    state["nested"], state["bodies"]))
        state.update(words=[], redirects=[], heredoc=False, nested=[], bodies=[],
                     pipe_in=separator == "|")

    while k < len(tokens):
        kind, text = tokens[k]
        if kind == "op" and text in SEPARATORS:
            close(text)
        elif kind == "op" and text in REDIRECT_OUT:
            if k + 1 < len(tokens) and tokens[k + 1][0] == "word":
                state["redirects"].append((text, tokens[k + 1][1]))
                k += 1
        elif kind == "op" and text == "<<":
            state["heredoc"] = True
        elif kind == "op":  # < and <<<: the next word is an input file or a here-string
            if text == "<<<":
                state["heredoc"] = True
                if k + 1 < len(tokens) and tokens[k + 1][0] == "word":
                    state["bodies"].append(tokens[k + 1][1])
            if k + 1 < len(tokens) and tokens[k + 1][0] == "word":
                k += 1
        elif kind == "sub":
            state["nested"].append(text)
        elif kind == "body":
            state["bodies"].append(text)
        else:
            state["words"].append(text)
        k += 1
    close(";")
    return segments
