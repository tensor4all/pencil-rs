#!/usr/bin/env python3
"""Lean-free Rust audit of spec/impl_coverage.tsv (#445 section 4.3). Bookkeeping, not name
resolution: test code is removed (items under a `#[cfg(..)]` that implies `test`, such as
`cfg(test)` or `cfg(all(test, feature = "mpi"))`; files of modules declared under such a gate;
files with `#![cfg(test)]`; `crates/*/tests/`, `crates/*/src/**/tests*`), comments and literals are
blanked, and items are located by text.

- `entry` (`crate::path::name`) exists: a production file of the crate that is not a registered
  kernel file defines `name`. Required for refined, glue:* and test-backed trusted:* rows.
- Every chain starts in such a file at a hop named `name`; every hop is defined outside test code
  and references the next hop (`name(`/`name::<` for functions, a bare identifier otherwise).
- refined rows: non-empty chains of length >= 2 ending in a listed kernel; each `kernels` pair
  `Lean=path.rs::fn` names a registered kernel file that defines `fn`/`const`, `Lean` is the Aeneas
  name `PencilSpec.Impl.<CamelCase(crate_name)>.<fn>`, and the kernel is the last hop of a chain.
- glue:* rows: the `glue_item` Rust item exists; every chain ends at it; the chain is required when
  the item is outside the entry's files. Test-backed trusted rows (`trusted:program-order` or a
  non-empty `test`): the last hop may be a native item outside `crates/`, referenced bare.
- `test` is test code (a `#[test]`-like attribute, a test file, or a test-gated region) whose body
  mentions the entry's last segment.
- No `allow`/`expect` of `dead_code`/`unused*` on `mod *_kernel`, in kernel files, on chain
  functions, crate-wide in lib.rs, or in a `[lints]` table of the root or a crate `Cargo.toml`;
  no `pub mod *_kernel`.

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


def split_args(args: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for c in args:
        if c == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
            continue
        depth += (c == "(") - (c == ")")
        cur += c
    return [a for a in [*out, cur.strip()] if a]


def implies_test(pred: str) -> bool:
    """Whether a cfg predicate can only hold in test builds."""
    pred = pred.strip()
    if pred == "test":
        return True
    if m := re.fullmatch(r"(all|any)\s*\((.*)\)", pred, re.S):
        args = split_args(m.group(2))
        return any(map(implies_test, args)) if m.group(1) == "all" else bool(args) and all(map(implies_test, args))
    return False


def test_cfgs(text: str, inner: bool = False):
    """(start, end) of every `#[cfg(..)]` (`#![cfg(..)]` if inner) whose predicate implies test."""
    for m in re.finditer(r"#!\[\s*cfg\s*\(" if inner else r"#\[\s*cfg\s*\(", text):
        depth, j = 1, m.end()
        while j < len(text) and depth:
            depth += (text[j] == "(") - (text[j] == ")")
            j += 1
        if (close := re.compile(r"\s*\]").match(text, j)) and implies_test(text[m.end():j - 1]):
            yield m.start(), close.end()


def strip_cfg_test(text: str) -> str:
    out = list(text)
    for start, i in test_cfgs(text):
        while a := re.compile(r"\s*" + ATTR).match(text, i):
            i = a.end()
        for j in range(start, item_end(text, i)):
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


def module_dir(rel: str) -> str:
    path = Path(rel)
    return (path.parent if path.name in ("lib.rs", "main.rs", "mod.rs") else path.parent / path.stem).as_posix()


_test_files: set[str] | None = None


def test_files() -> set[str]:
    """Files whose module is declared under a test gate, transitively from the crate roots.
    shortcut: `#[path]` and `mod` inside inline modules are not followed; add them when used."""
    global _test_files
    if _test_files is None:
        _test_files = set()
        todo = [(p.relative_to(ROOT).as_posix(), False) for p in sorted(ROOT.glob("crates/*/src/*.rs"))
                if p.name in ("lib.rs", "main.rs")]
        seen = set()
        while todo:
            rel, gated = todo.pop()
            text = masked(rel)
            if rel in seen or text is None:
                continue
            seen.add(rel)
            gated = gated or any(test_cfgs(text, inner=True))
            if gated:
                _test_files.add(rel)
            production = strip_cfg_test(text)
            for m in re.finditer(r"\bmod\s+(\w+)\s*;", text):
                child_gated = gated or "mod" not in production[m.start():m.end()]
                for child in (f"{module_dir(rel)}/{m.group(1)}.rs", f"{module_dir(rel)}/{m.group(1)}/mod.rs"):
                    todo.append((child, child_gated))
    return _test_files


def is_test_file(rel: str) -> bool:
    text = masked(rel)
    return is_test_path(rel) or rel in test_files() or (text is not None and any(test_cfgs(text, inner=True)))


def code(rel: str) -> str | None:
    """Production text of a Rust file (None if missing or test code)."""
    if rel not in _code:
        text = masked(rel)
        _code[rel] = None if text is None or is_test_file(rel) else strip_cfg_test(text)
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


ITEM = r"\b(?:fn|const|static|struct|enum|type|trait)\s+{}\b"
TEST_ATTR = re.compile(r"#\[\s*(?:\w+\s*::\s*)*(?:test|rstest)\b")


def item_defined(path: str, name: str) -> bool:
    text = code(path)
    return text is not None and re.search(ITEM.format(re.escape(name)), text) is not None


def entry_files(entry: str, kernels: dict[str, str]) -> set[str]:
    """Production files of the entry's crate, other than kernel files, that define its last segment."""
    segs = entry.split("::")
    if len(segs) < 2:
        return set()
    found = set()
    for crate in {segs[0], segs[0].replace("_", "-")}:
        src = ROOT / "crates" / crate / "src"
        for p in sorted(src.rglob("*.rs")) if src.is_dir() else []:
            rel = p.relative_to(ROOT).as_posix()
            if rel not in kernels and (text := code(rel)) and defs(text, segs[-1]):
                found.add(rel)
    return found


def test_error(test: str, entry: str) -> str | None:
    """Why `test` is not test code mentioning the entry's last segment, or None."""
    path, name = split_item(test)
    text = masked(path) if path else None
    found = [(s, e) for k, s, e in defs(text, name) if k == "fn"] if text and name else []
    if not found:
        return f"test {test!r} does not exist"
    production = None if is_test_file(path) else strip_cfg_test(text)
    tests = [(s, e) for s, e in found if production is None or "fn" not in production[s:s + 2]
             or any(TEST_ATTR.match(a) for a in attrs_before(text, s))]
    if not tests:
        return f"test {test!r} is not test code (no #[test]-like attribute, test file or cfg(test) region)"
    last = entry.split("::")[-1]
    if not any(references(text[s:e], last, "const") for s, e in tests):
        return f"test {test!r} does not mention the entry {entry}"
    return None


def check_chain(chain: list[str], kernel_less: bool, errors: list[str], where: str) -> None:
    for i, hop in enumerate(chain):
        path, item = split_item(hop)
        name = item.split("::")[-1]
        text = code(path)
        found = defs(text, name) if text else []
        last = i == len(chain) - 1
        if not found:
            external = not path.startswith("crates/")
            if not (last and kernel_less and i > 0 and (external or item_defined(path, name))):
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
        # An undefined next hop (external native item, glue type) is referenced bare.
        kind = "fn" if any(k == "fn" for k, _, _ in nxt_defs) else "const"
        if not any(references(text[s:e], nxt, kind) for _, s, e in found):
            errors.append(f"{where}: chain hop {hop} does not reference {chain[i + 1]}")


def check_row(row: dict[str, str], kernels: dict[str, str], errors: list[str]) -> None:
    status = row["status"]
    where = f"{row['decl']} [{row['entry']} {row['observation']} {row['domain']}]"
    refined, glue = status == "refined", status.startswith("glue:")
    test_backed = status == "trusted:program-order" or (status.startswith("trusted:") and row["test"])
    if not (refined or glue or test_backed):
        return
    entry_paths = entry_files(row["entry"], kernels)
    if not entry_paths:
        errors.append(f"{where}: entry {row['entry']} is not defined in a production non-kernel file of its crate")
    last = row["entry"].split("::")[-1]
    chains = chain_hops(row["chain"])
    for chain in chains:
        path, item = split_item(chain[0])
        if path not in entry_paths or item.split("::")[-1] != last:
            errors.append(f"{where}: chain {' -> '.join(chain)} does not start at the entry {row['entry']}")
        check_chain(chain, not refined, errors, where)
    if refined:
        pairs = row["kernels"].split()
        if not pairs:
            errors.append(f"{where}: refined row without kernels")
        if not chains or any(len(c) < 2 for c in chains):
            errors.append(f"{where}: refined row needs chains entry -> ... -> kernel of at least two hops")
        kernel_paths = {pair.partition("=")[2] for pair in pairs}
        for chain in chains:
            if chain[-1] not in kernel_paths:
                errors.append(f"{where}: chain ends at {chain[-1]}, not a listed kernel")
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
        rust = row["glue_item"].partition("=")[0]
        path, item = split_item(rust)
        if not item or not item_defined(path, item.split("::")[-1]):
            errors.append(f"{where}: glue_item {row['glue_item']!r} does not exist outside test code")
        for chain in chains:
            if chain[-1] != rust:
                errors.append(f"{where}: chain ends at {chain[-1]}, not the glue item {rust}")
        if not chains and path not in entry_paths:
            errors.append(f"{where}: glue item {rust} is outside the entry's file; record the chain")
    if err := test_error(row["test"], row["entry"]):
        errors.append(f"{where}: {err}")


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
    for manifest in [ROOT / "Cargo.toml", *sorted(ROOT.glob("crates/*/Cargo.toml"))]:
        table = ""
        for line in manifest.read_text(encoding="utf-8").splitlines() if manifest.is_file() else []:
            line = line.split("#", 1)[0].strip()  # shortcut: no `#` inside lint values
            if h := re.fullmatch(r"\[+\s*([^\]]*?)\s*\]+", line):
                table = h.group(1)
            elif (re.fullmatch(r"(?:workspace\.)?lints(?:\..*)?", table) or table == "workspace") and re.match(
                    r"(?:[\w\"-]+\.)*\"?(?:dead_code|unused\w*)\"?\s*=.*\b(?:allow|expect)\b", line):
                errors.append(f"{manifest.relative_to(ROOT).as_posix()}: [{table}] {line}")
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
