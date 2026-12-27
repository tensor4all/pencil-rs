#!/usr/bin/env python3
"""Lean-free Rust audit of spec/impl_coverage.tsv (#445 section 4.3). Bookkeeping, not name
resolution: test code is removed (`#[cfg(test)]` items, `crates/*/tests/`, `crates/*/src/**/tests*`),
comments and literals are blanked, and items are located by text.

- refined rows: each `kernels` pair `Lean=path.rs::fn` names a registered kernel file that defines
  `fn`/`const`, and `Lean` is the Aeneas name `PencilSpec.Impl.<CamelCase(crate_name)>.<fn>`;
  every kernel is the last hop of a chain; `test` exists.
- refined, glue:* and test-backed trusted:* rows: every chain hop is defined outside test code and
  references the next hop (`name(`/`name::<` for functions, a bare identifier for consts); the
  last hop of a kernel-less row may be a native item that is only referenced.
- glue:* rows: `entry`, the `glue_item` Rust item and `test` exist. Test-backed trusted rows
  (`trusted:program-order` or a non-empty `test`): `entry` and `test` exist.
- No `allow`/`expect` of `dead_code`/`unused*` on `mod *_kernel`, in kernel files, on chain
  functions, or crate-wide in lib.rs; no `pub mod *_kernel`.

A missing ledger fails unless IMPL_COVERAGE_ALLOW_MISSING=1.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import aeneas_registry
from ledger_ratchet import LEDGER, ROOT, chain_hops, parse

# #445: `transpose_kernel` keeps its dead-code allow until PR 6a moves its oracle out.
DEAD_CODE_EXEMPT = {"transpose_kernel"}
LINT = re.compile(r"\b(?:allow|expect)\s*\([^\]]*?(?<![\w:])(?:dead_code|unused\w*)\b")
ATTR = r"#!?\[[^\]]*\]"
RAW_STRING = re.compile(r'(?<!\w)b?r(#*)"')
CHAR = re.compile(r"'(?:\\(?:u\{[0-9a-fA-F]*\}|x..|.)|[^\\'])'")


def mask(text: str) -> str:
    """Blank comments and string/char literal contents with spaces, keeping offsets and newlines."""
    out, i, n = list(text), 0, len(text)

    def blank(a: int, b: int) -> None:
        for j in range(a, min(b, n)):
            if out[j] != "\n":
                out[j] = " "

    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
        elif text.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if text.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif text.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            blank(i, j)
            i = j
        elif m := RAW_STRING.match(text, i):
            end = text.find('"' + m.group(1), m.end())
            j = n if end < 0 else end + 1 + len(m.group(1))
            blank(i, j)
            i = j
        elif c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            blank(i, j + 1)
            i = j + 1
        elif c == "'":
            if m := CHAR.match(text, i):
                blank(i, m.end())
                i = m.end()
            else:
                i += 1  # lifetime
        else:
            i += 1
    return "".join(out)


def item_end(text: str, i: int) -> int:
    """End of the item starting at `i`: a `;` at depth 0, or the `}` closing its body."""
    semicolon_only = re.match(r"(?:pub(?:\([^)]*\))?\s+)?(?:const|static|let)\s+(?!fn\b|unsafe\b|async\b|extern\b)", text[i:])
    depth = 0
    for j in range(i, len(text)):
        c = text[j]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if c == "}" and depth == 0 and not semicolon_only:
                return j + 1
        elif c == ";" and depth == 0:
            return j + 1
    return len(text)


def strip_cfg_test(text: str) -> str:
    out = list(text)
    for m in re.finditer(r"#\[\s*cfg\s*\(\s*test\s*\)\s*\]", text):
        i = m.end()
        while a := re.compile(r"\s*" + ATTR).match(text, i):
            i = a.end()
        for j in range(m.start(), item_end(text, i)):
            if out[j] != "\n":
                out[j] = " "
    return "".join(out)


def is_test_path(rel: str) -> bool:
    parts = rel.split("/")
    return len(parts) > 2 and parts[0] == "crates" and (
        parts[2] == "tests" or (parts[2] == "src" and any(p.startswith("tests") for p in parts[3:])))


_masked: dict[str, str | None] = {}
_code: dict[str, str | None] = {}


def masked(rel: str) -> str | None:
    if rel not in _masked:
        path = ROOT / rel
        _masked[rel] = mask(path.read_text(encoding="utf-8")) if path.is_file() else None
    return _masked[rel]


def code(rel: str) -> str | None:
    """Production text of a Rust file (None if missing or test code)."""
    if rel not in _code:
        text = masked(rel)
        _code[rel] = None if text is None or is_test_path(rel) else strip_cfg_test(text)
    return _code[rel]


def defs(text: str, name: str) -> list[tuple[str, int, int]]:
    """(kind, start, end) of every `fn`/`const`/`static` named `name`."""
    found = []
    for m in re.finditer(rf"\b(fn|const|static)\s+{re.escape(name)}\b", text):
        found.append((m.group(1), m.start(), item_end(text, m.start())))
    return found


def attrs_before(text: str, i: int) -> list[str]:
    prefix, attrs = text[:i], []
    while True:
        prefix = prefix.rstrip()
        if prefix.endswith("]") and "#" in prefix:
            start = prefix.rfind("#")
            attrs.append(prefix[start:])
            prefix = prefix[:start]
        elif q := re.search(r"\b(?:pub(?:\s*\([^)]*\))?|const|unsafe|async|extern|default)$", prefix):
            prefix = prefix[:q.start()]
        else:
            return attrs


def references(span: str, name: str, kind: str) -> bool:
    tail = r"\s*(?:\(|::<)" if kind == "fn" else r"(?!\w)"
    for m in re.finditer(rf"(?<![\w]){re.escape(name)}{tail}", span):
        if not re.search(r"\b(?:fn|const|static)\s*$", span[max(0, m.start() - 16):m.start()]):
            return True
    return False


def split_item(path_item: str) -> tuple[str, str]:
    path, _, item = path_item.strip().partition("::")
    return path, item


def entry_exists(entry: str) -> bool:
    segs = entry.split("::")
    src = ROOT / "crates" / segs[0].replace("_", "-") / "src"
    if len(segs) < 2 or not src.is_dir():
        return False
    for p in src.rglob("*.rs"):
        text = code(p.relative_to(ROOT).as_posix())
        if text and defs(text, segs[-1]):
            return True
    return False


def test_exists(test: str) -> bool:
    path, name = split_item(test)
    text = masked(path)
    return bool(name) and text is not None and re.search(rf"\bfn\s+{re.escape(name)}\b", text) is not None


def check_chain(chain: list[str], kernel_less: bool, errors: list[str], where: str) -> None:
    for i, hop in enumerate(chain):
        path, item = split_item(hop)
        name = item.split("::")[-1]
        text = code(path)
        found = defs(text, name) if text else []
        last = i == len(chain) - 1
        if not found:
            if not (last and kernel_less and i > 0):
                errors.append(f"{where}: chain hop {hop} is not defined outside test code")
            continue
        for _, start, _ in found:
            if any(LINT.search(a) for a in attrs_before(text, start)):
                errors.append(f"{where}: chain function {hop} allows dead_code/unused")
        if last:
            continue
        nxt_path, nxt_item = split_item(chain[i + 1])
        nxt = nxt_item.split("::")[-1]
        nxt_text = code(nxt_path)
        nxt_defs = defs(nxt_text, nxt) if nxt_text else []
        kind = "const" if nxt_defs and all(k != "fn" for k, _, _ in nxt_defs) else "fn"
        if not any(references(text[s:e], nxt, kind) for _, s, e in found):
            errors.append(f"{where}: chain hop {hop} does not reference {chain[i + 1]}")


def check_row(row: dict[str, str], kernels: dict[str, str], errors: list[str]) -> None:
    status = row["status"]
    where = f"{row['decl']} [{row['entry']} {row['observation']} {row['domain']}]"
    refined, glue = status == "refined", status.startswith("glue:")
    test_backed = status == "trusted:program-order" or (status.startswith("trusted:") and row["test"])
    if not (refined or glue or test_backed):
        return
    chains = chain_hops(row["chain"])
    for chain in chains:
        check_chain(chain, not refined, errors, where)
    if refined:
        pairs = row["kernels"].split()
        if not pairs:
            errors.append(f"{where}: refined row without kernels")
        last_hops = {c[-1] for c in chains}
        for pair in pairs:
            lean, _, rust = pair.partition("=")
            path, item = split_item(rust)
            if path not in kernels:
                errors.append(f"{where}: kernel {rust} is not in a registered kernel file")
                continue
            if "::" in item:
                errors.append(f"{where}: kernel {rust}: only free functions/consts are supported")
                continue
            text = code(path)
            if not text or not defs(text, item):
                errors.append(f"{where}: kernel file {path} does not define {item}")
            expected = f"PencilSpec.Impl.{aeneas_registry.camel_case(kernels[path])}.{item}"
            if lean != expected:
                errors.append(f"{where}: kernel Lean name {lean} is not the Aeneas name {expected}")
            if rust not in last_hops:
                errors.append(f"{where}: kernel {rust} is not the last hop of any chain")
    if glue:
        path, item = split_item(row["glue_item"].partition("=")[0])
        text = code(path) if path else None
        if not item or not text or not re.search(
                rf"\b(?:fn|const|static|struct|enum|type|trait)\s+{re.escape(item.split('::')[-1])}\b", text):
            errors.append(f"{where}: glue_item {row['glue_item']!r} does not exist outside test code")
    if (glue or test_backed) and not entry_exists(row["entry"]):
        errors.append(f"{where}: entry {row['entry']} does not exist outside test code")
    if (refined or glue or test_backed) and not test_exists(row["test"]):
        errors.append(f"{where}: test {row['test']!r} does not exist")


def check_dead_code(kernels: dict[str, str], errors: list[str]) -> None:
    for lib in sorted(ROOT.glob("crates/*/src/lib.rs")):
        rel = lib.relative_to(ROOT).as_posix()
        text = masked(rel)
        for m in re.finditer(r"#!\[[^\]]*\]", text):
            if LINT.search(m.group(0)):
                errors.append(f"{rel}: crate-wide {m.group(0)}")
        for m in re.finditer(rf"((?:\s*{ATTR})*)\s*(pub\s+)?mod\s+(\w+_kernel)\b", text):
            module = m.group(3)
            if m.group(2):
                errors.append(f"{rel}: pub mod {module}")
            if LINT.search(m.group(1)) and module not in DEAD_CODE_EXEMPT:
                errors.append(f"{rel}: dead_code/unused allowed on mod {module}")
    for path, crate_name in kernels.items():
        if crate_name in DEAD_CODE_EXEMPT or (text := masked(path)) is None:
            continue
        for m in re.finditer(ATTR, text):
            if LINT.search(m.group(0)):
                errors.append(f"{path}: kernel file has {m.group(0)}")


def main() -> int:
    ledger = ROOT / LEDGER
    if not ledger.is_file():
        if os.environ.get("IMPL_COVERAGE_ALLOW_MISSING") == "1":
            print(f"skipping impl coverage Rust audit: {LEDGER} does not exist (IMPL_COVERAGE_ALLOW_MISSING=1)")
            return 0
        raise SystemExit(f"error: missing {LEDGER}")
    rows = parse(ledger.read_bytes().decode("utf-8"), LEDGER)
    kernels = {rust_rel: crate_name for crate_name, rust_rel, *_ in aeneas_registry.load()}
    errors: list[str] = []
    for row in rows:
        check_row(row, kernels, errors)
    check_dead_code(kernels, errors)
    if errors:
        print("\n".join(f"error: {e}" for e in errors), file=sys.stderr)
        return 1
    print(f"impl coverage Rust audit: {len(rows)} row(s) consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
