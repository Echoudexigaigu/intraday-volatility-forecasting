"""A small shell tokenizer shared by the two guard hooks. Standard library, Python 3.9 compatible.

It is not a shell. It knows quotes, backslashes, comments, the separators `; && || | & ( ) `` and
newline`, and the redirections `> >> >| &> >& < <<`. Text inside quotes stays one word, so a
commit message that mentions a path or a flag is not mistaken for a command. Command substitutions
are treated as separate commands, so `$(rm x)` is seen. Variables and aliases are not expanded.
"""
import re
from collections import namedtuple
from pathlib import Path

Segment = namedtuple("Segment", "words redirects heredoc pipe_in")
SEPARATORS = {";", ";;", "&&", "||", "|", "&", "(", ")", "`", "\n"}
REDIRECT_OUT = {">", ">>", ">|", "&>", "&>>", ">&"}
ASSIGNMENT = re.compile(r"^[A-Za-z_]\w*=")
OPERATOR_CHARS = ";&|<>()`"


def basename(word):
    return Path(word).name


def tokenize(command):
    """List of (kind, text), kind being "word" or "op". Quotes are removed from words."""
    tokens, word, has_word, i, n = [], [], False, 0, len(command)

    def flush():
        nonlocal word, has_word
        if word or has_word:
            tokens.append(("word", "".join(word)))
        word, has_word = [], False

    while i < n:
        c = command[i]
        if c == "\\" and i + 1 < n:
            word.append(command[i + 1])
            has_word, i = True, i + 2
        elif c == "'":
            end = command.find("'", i + 1)
            end = n if end < 0 else end
            word.append(command[i + 1:end])
            has_word, i = True, end + 1
        elif c == '"':
            j, buffer = i + 1, []
            while j < n and command[j] != '"':
                if command[j] == "\\" and j + 1 < n and command[j + 1] in '"\\$`':
                    j += 1
                buffer.append(command[j])
                j += 1
            word.append("".join(buffer))
            has_word, i = True, j + 1
        elif c in " \t\r":
            flush()
            i += 1
        elif c == "\n":
            flush()
            tokens.append(("op", "\n"))
            i += 1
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
        else:
            word.append(c)
            has_word, i = True, i + 1
    flush()
    return tokens


def parse(command):
    """Split a command line into Segments: words, output redirections, heredoc flag, piped-in."""
    segments, words, redirects, heredoc, pipe_in, next_pipe = [], [], [], False, False, False
    tokens, k = tokenize(command), 0

    def close(separator):
        nonlocal words, redirects, heredoc, pipe_in, next_pipe
        while words and ASSIGNMENT.match(words[0]):
            words = words[1:]
        if words or redirects:
            segments.append(Segment(words, redirects, heredoc, pipe_in))
        words, redirects, heredoc = [], [], False
        pipe_in = next_pipe = separator == "|"

    while k < len(tokens):
        kind, text = tokens[k]
        if kind == "op" and text in SEPARATORS:
            close(text)
        elif kind == "op" and text in REDIRECT_OUT:
            if k + 1 < len(tokens) and tokens[k + 1][0] == "word":
                redirects.append((text, tokens[k + 1][1]))
                k += 1
        elif kind == "op":  # < << <<<: the next word is an input file or a delimiter
            heredoc = heredoc or text in ("<<", "<<<")
            if k + 1 < len(tokens) and tokens[k + 1][0] == "word":
                k += 1
        else:
            words.append(text)
        k += 1
    close(";")
    return segments
