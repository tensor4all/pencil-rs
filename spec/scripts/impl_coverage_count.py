#!/usr/bin/env python3
"""Static count of source-level declarations in PencilSpec/Algorithm (#445 section 4.2 check 1).

Counts `def`/`abbrev`/`structure`/`inductive`/`class`/`opaque` headers (not `private`, `theorem`,
`lemma`, `instance`, `example`) plus the `where` local definitions of a `def`/`abbrev`. Comments
(nested block comments, doc comments) and string literals are blanked first. Headers may be
indented (`mutual`) and may put the name on the next line. A `where` that follows the
declaration's `:=` or a `|` alternative introduces local definitions, on the following lines or on
the same line (`def foo := bar where bar := 1`); a `where` right after the type
(`def x : S where field := ..`) is structure-instance notation and introduces none.

Usage (from spec/): python3 -B scripts/impl_coverage_count.py  -> prints the count for PencilSpec/Algorithm
       python3 -B scripts/impl_coverage_count.py --private  -> lists `private` def/abbrev/structure/
       inductive/class/opaque headers there (outside comments and strings); exits 1 if any
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

COUNTED = {"def", "abbrev", "structure", "inductive", "class", "opaque"}
HEADER = re.compile(
    r"(?:@\[[^\]]*\]\s*)*((?:(?:noncomputable|protected|partial|unsafe|private|nonrec|scoped|local)\s+)*)"
    r"(def|abbrev|structure|inductive|class|opaque|theorem|lemma|instance|example)(?=\s|$)")
LOCAL = re.compile(r"(?:@\[[^\]]*\]\s*)*(?!(?:termination_by|decreasing_by|deriving)\b)[^\W\d][\w'.!?]*")
WHERE = re.compile(r"(?<![\w.'])where(?![\w'])")
CONTINUES = ("|", "where", "termination_by", "decreasing_by", "deriving")


def blank(text: str) -> str:
    """Replace comments and string literals by spaces, keeping newlines."""
    out, i, n = list(text), 0, len(text)

    def wipe(a: int, b: int) -> None:
        for j in range(a, min(b, n)):
            if out[j] != "\n":
                out[j] = " "

    while i < n:
        if text.startswith("/-", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if text.startswith("/-", j):
                    depth, j = depth + 1, j + 2
                elif text.startswith("-/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            wipe(i, j)
            i = j
        elif text.startswith("--", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            wipe(i, j)
            i = j
        elif text[i] == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            wipe(i, j + 1)
            i = j + 1
        elif m := (i == 0 or not (text[i - 1].isalnum() or text[i - 1] in "_'")) and \
                re.compile(r"'(?:\\.[^']*|[^\\'])'").match(text, i):
            wipe(i, m.end())
            i = m.end()
        else:
            i += 1
    return "".join(out)


def count(text: str) -> int:
    n, kind, assigned, where_indent, in_where = 0, None, False, None, False
    for line in blank(text).split("\n"):
        s = line.strip()
        if not s:
            continue
        indent = len(line) - len(line.lstrip())
        if in_where:
            if where_indent is None:
                where_indent = indent
            if indent >= where_indent:
                n += indent == where_indent and LOCAL.match(s) is not None
                continue
            in_where = False
        if m := HEADER.match(s):
            kind, assigned = m.group(2), False
            n += kind in COUNTED and "private" not in m.group(1).split()
        elif indent == 0 and not s.startswith(CONTINUES):
            kind = None
        w = WHERE.search(s)
        if kind in ("def", "abbrev") and w and (assigned or ":=" in s[:w.start()]):
            rest = s[w.end():].lstrip()
            # Later locals align with the first one: its column if it shares the `where` line.
            in_where, where_indent = True, indent + len(s) - len(rest) if rest else None
            n += bool(rest) and LOCAL.match(rest) is not None
        # shortcut: a `:=` in a binder default before a structure-instance `where` is misread.
        assigned = assigned or ":=" in s or s.startswith("|")
    return n


def privates(text: str) -> list[tuple[int, str]]:
    """(line number, header) of every `private` counted-kind declaration header."""
    return [(i, s.strip()) for i, s in enumerate(blank(text).split("\n"), 1)
            if (m := HEADER.match(s.strip())) and m.group(2) in COUNTED and "private" in m.group(1).split()]


def main(argv: list[str]) -> int:
    private = "--private" in argv
    args = [a for a in argv if a != "--private"]
    root = Path(args[0]) if args else Path("PencilSpec/Algorithm")
    files = sorted(root.rglob("*.lean"))
    if not private:
        print(sum(count(p.read_text(encoding="utf-8")) for p in files))
        return 0
    found = [f"{p}:{i}: {h}" for p in files for i, h in privates(p.read_text(encoding="utf-8"))]
    if found:
        print("error: private definitions in Algorithm (#445 section 4.2 check 2):", *found, sep="\n  ", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
