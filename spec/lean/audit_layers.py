#!/usr/bin/env python3
"""Static source layout, comment-aware namespace, and sorry/admit audit for PencilSpec."""

from __future__ import annotations

import re
import sys
from pathlib import Path

INTERP_PREFIXES = {"s", "m", "f"}


def skip_ws_and_lean_comments(text: str, pos: int, path: Path) -> tuple[int, int]:
    """Skip whitespace, `-- ...` line comments, and nested `/- ... -/` block
    comments starting at `pos`. Returns `(new_pos, newline_count)`."""
    n = len(text)
    newlines = 0
    while pos < n:
        ch = text[pos]
        nxt = text[pos + 1] if pos + 1 < n else ""
        if ch in " \t\r\n":
            if ch == "\n":
                newlines += 1
            pos += 1
        elif ch == "-" and nxt == "-":
            while pos < n and text[pos] != "\n":
                pos += 1
        elif ch == "/" and nxt == "-":
            depth = 1
            pos += 2
            while pos < n and depth > 0:
                c = text[pos]
                c2 = text[pos + 1] if pos + 1 < n else ""
                if c == "/" and c2 == "-":
                    depth += 1
                    pos += 2
                elif c == "-" and c2 == "/":
                    depth -= 1
                    pos += 2
                else:
                    if c == "\n":
                        newlines += 1
                    pos += 1
            if depth != 0:
                raise SystemExit(f"unclosed Lean block comment: {path}")
        else:
            break
    return pos, newlines


def strip_lean_comments_and_strings(text: str, path: Path) -> str:
    """Strip `--` line comments, nested `/- ... -/` block comments, plain string
    literals, and character literals, while preserving code inside Lean's
    interpolated strings (`s!`, `m!`, `f!` followed by optional whitespace /
    comments and `"`)."""
    out: list[str] = []
    i = 0
    n = len(text)
    comment_depth = 0
    # Stack entries: ["plain" | "interp", brace_depth]
    str_stack: list[list] = []
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if comment_depth > 0:
            if ch == "/" and nxt == "-":
                comment_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                comment_depth -= 1
                out.append(" ")
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue

        # Inside a string literal (not inside an active `{...}` interpolation)
        if str_stack and str_stack[-1][1] == 0:
            mode = str_stack[-1][0]
            if ch == "\\" and i + 1 < n:
                i += 2
            elif ch == '"':
                str_stack.pop()
                out.append('""')
                i += 1
            elif mode == "interp" and ch == "{":
                str_stack[-1][1] = 1
                out.append(" { ")
                i += 1
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue

        # Regular Lean code (top-level or inside `{...}` of an interpolated string)
        if ch == "-" and nxt == "-":
            while i < n and text[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "-":
            comment_depth = 1
            out.append(" ")
            i += 2
        elif ch == "'":
            # Lean character literal ('a', '{', '}', '\n', '\x41', '\u0041') vs
            # prime in an identifier (e.g. `x'`).
            prev = text[i - 1] if i > 0 else " "
            if not (prev.isalnum() or prev in {"_", "'", ")"}):
                m_char = re.match(
                    r"'(?:\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)|[^'\\\n])'",
                    text[i:],
                )
                if m_char:
                    out.append("''")
                    i += m_char.end()
                    continue
            out.append(ch)
            i += 1
        elif ch in INTERP_PREFIXES and nxt == "!":
            prev = text[i - 1] if i > 0 else " "
            if not (prev.isalnum() or prev in {"_", "'", "."}):
                after, nls = skip_ws_and_lean_comments(text, i + 2, path)
                if after < n and text[after] == '"':
                    str_stack.append(["interp", 0])
                    out.append(" " + "\n" * nls)
                    i = after + 1
                    continue
            out.append(ch)
            i += 1
        elif ch == '"':
            str_stack.append(["plain", 0])
            i += 1
        elif str_stack and ch == "{":
            str_stack[-1][1] += 1
            out.append(ch)
            i += 1
        elif str_stack and ch == "}":
            str_stack[-1][1] -= 1
            out.append(" } ")
            i += 1
        else:
            out.append(ch)
            i += 1

    if comment_depth != 0:
        raise SystemExit(f"unclosed Lean block comment: {path}")
    if str_stack:
        raise SystemExit(f"unclosed Lean string literal: {path}")
    return "".join(out)


def check_forbidden_tokens(stripped: str, path: Path) -> None:
    # Use Lean identifier boundaries (including `'`) so primed identifiers such
    # as `addDecl'` are not falsely flagged.
    if re.search(r"(?<![A-Za-z0-9_'])(?:sorry|admit)(?![A-Za-z0-9_'])", stripped):
        raise SystemExit(f"forbidden 'sorry' or 'admit' in {path}")
    if re.search(r"#guard_msgs(?![A-Za-z0-9_'])", stripped):
        raise SystemExit(f"forbidden '#guard_msgs' in {path}")
    if re.search(
        r"(?<![A-Za-z0-9_'])(?:run_cmd|run_elab|elab_rules|addDecl)(?![A-Za-z0-9_'])",
        stripped,
    ):
        raise SystemExit(f"forbidden metaprogramming declaration hook in {path}")


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "PencilSpec")
    files = sorted(root.rglob("*.lean"))
    if not files:
        raise SystemExit(f"no Lean modules under {root}")

    for path in sorted(root.parent.rglob("*.lean")):
        if ".lake" in path.parts:
            continue
        if path != root.parent / "PencilSpec.lean" and root not in path.parents:
            raise SystemExit(f"out-of-layer module path: {path}")

    for path in files:
        parts = path.relative_to(root).with_suffix("").parts
        if len(parts) < 2 or parts[0] not in {"Spec", "Algorithm", "Impl"}:
            raise SystemExit(f"out-of-layer module path: {path}")
        expected = "PencilSpec." + ".".join(parts)
        raw = path.read_text(encoding="utf-8")
        stripped = strip_lean_comments_and_strings(raw, path)
        namespaces = re.findall(r"^[ \t]*namespace\s+([A-Za-z0-9_.]+)", stripped, re.M)
        if not namespaces or namespaces[0] != expected:
            actual = namespaces[0] if namespaces else "<none>"
            raise SystemExit(
                f"out-of-layer namespace: {path}: expected {expected}, found {actual}"
            )
        check_forbidden_tokens(stripped, path)

    root_file = root.parent / "PencilSpec.lean"
    if root_file.is_file():
        root_stripped = strip_lean_comments_and_strings(
            root_file.read_text(encoding="utf-8"), root_file
        )
        check_forbidden_tokens(root_stripped, root_file)

    print(f"Layer source audit passed: {len(files)} modules; paths and namespaces match.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
