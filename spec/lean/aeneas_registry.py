#!/usr/bin/env python3
"""Shared stdlib-only parser for the Aeneas kernel registry `aeneas_kernels.tsv`.

Each registry line is `crate_name<TAB>rust_rel`. All Lean names derive from
`crate_name` with Aeneas's file-name rule (`Translate.ml` applies Charon's
`StringUtils.to_camel_case` to the `.llbc` basename): drop every `_` and
uppercase the first character and each character that follows a `_` run, so
`scalar_kernel -> ScalarKernel` and `a1_2b -> A12b`.

  lean_module    = CamelCase(crate_name)
  lean_rel       = spec/lean/PencilSpec/Impl/<lean_module>.lean
  lean_namespace = PencilSpec.Impl.<lean_module>
  hash_rel       = spec/lean/PencilSpec/Impl/<lean_module>.sha256

Subcommands (paths are repository-relative):
  rows            print `crate_name rust_rel lean_module lean_rel hash_rel`
                  (tab-separated), one line per registered kernel
  modules         print each `lean_namespace`, one per line
  check-workflow  require every `rust_rel` under both the `push:` and
                  `pull_request:` `paths:` lists of formal-spec.yml
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REGISTRY = HERE / "aeneas_kernels.tsv"
WORKFLOW = HERE.parent.parent / ".github" / "workflows" / "formal-spec.yml"
CRATE_NAME = re.compile(r"[a-z][a-z0-9_]*")
# No `.`-leading segment, so `..`, `.` and hidden directories are rejected.
SEGMENT = r"[A-Za-z0-9_-][A-Za-z0-9_.-]*"
RUST_REL = re.compile(rf"crates/{SEGMENT}(?:/{SEGMENT})*/{SEGMENT}\.rs")


def camel_case(name: str) -> str:
    out, upper = [], True
    for ch in name:
        if ch == "_":
            upper = True
        else:
            out.append(ch.upper() if upper else ch)
            upper = False
    return "".join(out)


def read_utf8(path: Path) -> str:
    # Bytes, not text mode: text mode would silently turn CRLF into LF.
    if not path.is_file():
        raise SystemExit(f"error: missing {path.name}")
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as err:
        raise SystemExit(f"error: {path.name} is not UTF-8: {err}")


def load() -> list[tuple[str, str, str, str, str]]:
    def fail(msg: str) -> SystemExit:
        return SystemExit(f"error: {REGISTRY.name}: {msg}")

    if not REGISTRY.is_file():
        raise fail("missing registry file")
    text = read_utf8(REGISTRY)
    if not text:
        raise fail("registry is empty")
    if "\r" in text:
        raise fail("CR characters are not allowed")
    lines = text.removesuffix("\n").split("\n")
    rows, seen = [], {}
    for lineno, line in enumerate(lines, 1):
        cols = line.split("\t")
        if len(cols) != 2:
            raise fail(f"line {lineno}: expected exactly 2 tab-separated columns, found {len(cols)}")
        crate_name, rust_rel = cols
        if not CRATE_NAME.fullmatch(crate_name):
            raise fail(f"line {lineno}: crate_name {crate_name!r} does not match ^[a-z][a-z0-9_]*$")
        if not RUST_REL.fullmatch(rust_rel):
            raise fail(f"line {lineno}: rust_rel {rust_rel!r} is not a canonical crates/.../*.rs path")
        lean_module = camel_case(crate_name)
        for kind, value in (("crate_name", crate_name), ("rust_rel", rust_rel), ("lean_module", lean_module)):
            if (kind, value) in seen:
                raise fail(f"line {lineno}: duplicate {kind} {value!r} (first on line {seen[kind, value]})")
            seen[kind, value] = lineno
        impl = f"spec/lean/PencilSpec/Impl/{lean_module}"
        rows.append((crate_name, rust_rel, lean_module, f"{impl}.lean", f"{impl}.sha256"))
    return rows


def workflow_paths() -> dict[str, set[str]]:
    """Line-based scan of `on: {push,pull_request}: paths:` list items."""
    found: dict[str, set[str]] = {"push": set(), "pull_request": set()}
    in_on, event, event_indent, paths_indent, child_indent = False, None, 0, None, None
    for raw in read_utf8(WORKFLOW).split("\n"):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent == 0:
            in_on, event, paths_indent, child_indent = text == "on:", None, None, None
            continue
        if not in_on:
            continue
        if child_indent is None:
            child_indent = indent
        if paths_indent is not None and indent <= paths_indent:
            paths_indent = None
        if event is not None and indent <= event_indent:
            event = None
        if event is None:
            # Only direct children of `on:` name events.
            if indent == child_indent and text[:-1] in found and text.endswith(":"):
                event, event_indent = text[:-1], indent
        elif paths_indent is None:
            if text == "paths:":
                paths_indent = indent
        elif text.startswith("- "):
            found[event].add(text[2:].strip().strip("'\""))
    return found


def main() -> int:
    command = sys.argv[1:]
    if command not in (["rows"], ["modules"], ["check-workflow"]):
        raise SystemExit(f"usage: {sys.argv[0]} rows|modules|check-workflow")
    rows = load()
    if command == ["rows"]:
        for row in rows:
            print("\t".join(row))
    elif command == ["modules"]:
        for row in rows:
            print(f"PencilSpec.Impl.{row[2]}")
    else:
        found = workflow_paths()
        for _, rust_rel, *_ in rows:
            for event, paths in found.items():
                if rust_rel not in paths:
                    raise SystemExit(
                        f"error: {rust_rel} is registered in {REGISTRY.name} but missing from "
                        f"the {event}: paths of .github/workflows/formal-spec.yml"
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
