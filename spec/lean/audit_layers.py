#!/usr/bin/env python3
"""Static source layout, comment-aware namespace, and sorry/admit audit for PencilSpec."""

from __future__ import annotations

import re
import sys
from pathlib import Path


def strip_lean_comments_and_strings(text: str, path: Path) -> str:
    """Strip `--` line comments, nested `/- ... -/` block comments, and plain
    string literals while preserving code inside `s!"...{expr}..."` interpolations."""
    out: list[str] = []
    i = 0
    n = len(text)
    comment_depth = 0
    # Stack entries: ("plain",) or ("interp", brace_depth)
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
        elif ch == "s" and nxt == "!" and i + 2 < n and text[i + 2] == '"':
            str_stack.append(["interp", 0])
            out.append(" ")
            i += 3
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
        if re.search(r"\b(sorry|admit)\b", stripped):
            raise SystemExit(f"forbidden 'sorry' or 'admit' in {path}")

    root_file = root.parent / "PencilSpec.lean"
    if root_file.is_file():
        root_stripped = strip_lean_comments_and_strings(
            root_file.read_text(encoding="utf-8"), root_file
        )
        if re.search(r"\b(sorry|admit)\b", root_stripped):
            raise SystemExit(f"forbidden 'sorry' or 'admit' in {root_file}")

    print(f"Layer source audit passed: {len(files)} modules; paths and namespaces match.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
