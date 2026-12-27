#!/usr/bin/env python3
"""Lean-free Rust audit of spec/impl_coverage.tsv (#445 section 4.3). Bookkeeping, not name
resolution: comments and literals are blanked and items are located by text. Conditional
compilation is evaluated where it can be (`test`, `all`, `any`, `not`; other options unknown): an
item, file or `mod x;` is removed from a build when a `#[cfg(..)]` is false there, or when a
`#[cfg_attr(..)]` (nested ones included) adds such a cfg or cannot be decided (failing closed). A
plain feature gate keeps its item. Production files are those reachable from
`crates/*/src/{lib,main}.rs` through `mod x;` (with `#[path]`) that non-test builds keep, outside
`crates/*/tests/` and `crates/*/src/**/tests*`; production text drops items non-test builds remove.

- `entry` resolves to one production item of its crate outside registered kernel files:
  `crate::mods::name` is an item-level item; `crate::mods::Type::method` (a CamelCase segment
  before the last) is a `fn` in an inherent impl of Type or in `trait Type`, failing that in a
  trait impl for Type; `crate::mods::<Type as Trait>::method` is the one in `impl Trait for Type`.
  An `impl .. $param` inside a `macro_rules!` body counts for the types its invocations in the
  crate pass as `$param` (by position, else every CamelCase name in the arguments), and a macro
  body's top level counts where the macro is invoked (`impl_transpose_plan_api!`,
  `impl_view_shared!` -> `impl_layout_shared!`); the item's file is the macro's file. The file's
  module path (plus enclosing inline `mod x {}`) must start with `mods` (re-exports upward are
  allowed). Several matching items, in one file or several, are ambiguous.
  Required for refined, glue:* and test-backed trusted:* rows.
- Chains: hops are `path.rs::name`, `path.rs::Type::method` or `path.rs::<Type as Trait>::method`,
  each naming exactly one item; the first hop is exactly the resolved `file::item` of the entry;
  every in-crate hop is an item of a production file and each hop references the next (`name(`/
  `name::<` for functions, a bare identifier otherwise).
- refined rows: non-empty chains of length >= 2 ending in a listed kernel; each `kernels` pair
  `Lean=path.rs::fn` names a registered kernel file that defines `fn`/`const`, `Lean` is the Aeneas
  name `PencilSpec.Impl.<CamelCase(crate_name)>.<fn>`, and the kernel is the last hop of a chain.
- glue:* rows: the `glue_item` Rust item resolves like a chain hop (exactly one item in its owner
  scope, or a type-only `struct`/`enum`/`type`/`trait` name without `::`); every chain ends at it;
  the chain is required unless the glue item is the entry item itself. Test-backed trusted rows (`trusted:program-order` or a
  non-empty `test`) need a chain of >= 2 hops whose last hop is the native endpoint: an in-crate
  item, or an external `dep::..::NAME` (`dep` a dependency of the hop's crate, or std/core/alloc)
  that the previous hop uses by that full path or through a `use dep::..` import of a prefix of it.
- `test` is a `fn` carrying a `#[test]`-like attribute in a module file of its crate (or a
  `crates/*/tests/` target) that test builds keep. Its body, expanded through the fns of its file
  that it calls (transitively), calls the entry or a production caller of it: a fn or
  `macro_rules!` of the entry's crate (outside kernel files) that transitively calls the entry.
  Calls are `name(`, `name::<`, `.name(`, `mac!`; a `new` entry or caller with a known type is
  matched as `Type::new(`.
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
        depth += (c in "([{") - (c in ")]}")
        cur += c
    return [a for a in [*out, cur.strip()] if a]


def evaluate(pred: str, test: bool) -> bool | None:
    """A cfg predicate's value in builds where `test` is as given; None if other options decide it."""
    p = pred.strip()
    if p == "test":
        return test
    m = re.fullmatch(r"(all|any|not)\s*\((.*)\)", p, re.S)
    if not m:
        return None
    args = [evaluate(a, test) for a in split_args(m.group(2))]
    if m.group(1) == "not":
        return None if len(args) != 1 or args[0] is None else not args[0]
    stop = m.group(1) == "any"  # any() is false, all() is true
    return stop if stop in args else None if None in args else not stop


def disables(attr: str, test: bool, nested: bool = False) -> bool | None:
    """Whether attribute `attr` (the inside of `#[..]`) removes its item: certainly (True), never
    (False), or maybe (None: a `cfg_attr` that other options decide). Only a plain top-level `cfg`
    that other options decide (a feature gate) keeps its item."""
    m = re.fullmatch(r"(cfg|cfg_attr)\s*\((.*)\)", attr.strip(), re.S)
    if not m:
        return False
    if m.group(1) == "cfg":
        value = evaluate(m.group(2), test)
        return value is False if value is not None or not nested else None
    pred, *rest = split_args(m.group(2)) or [""]
    inner = [disables(a, test, nested=True) for a in rest]
    inner = True if True in inner else None if None in inner else False
    cond = evaluate(pred, test)
    return False if cond is False or inner is False else inner if cond else None


def gates(text: str, test: bool, inner: bool = False):
    """(start, end) of every `#[cfg..]`/`#[cfg_attr..]` (`#![..]` if inner) that may remove its item
    in builds where `test` is as given (failing closed on an undecidable `cfg_attr`)."""
    for m in re.finditer(r"#!\[\s*(?=cfg)" if inner else r"#\[\s*(?=cfg)", text):
        depth, j = 0, m.end()
        while j < len(text) and depth >= 0:
            depth += (text[j] in "([") - (text[j] in ")]")
            j += 1
        if disables(text[m.end():j - 1], test) is not False:
            yield m.start(), j


def strip_cfg(text: str, test: bool = False) -> str:
    """`text` without the items that builds with `test` as given may not compile."""
    out = list(text)
    for start, i in gates(text, test):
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


_walk: tuple[set[str], set[str], set[str]] | None = None


def walk() -> tuple[set[str], set[str], set[str]]:
    """(production, test-only, absent from test builds) module files reached from the crate roots
    and `crates/*/tests/*.rs`. A file is production unless a cfg removes it from non-test builds.
    shortcut: `mod` inside inline modules is not followed; add it when a chain needs it."""
    global _walk
    if _walk is None:
        production, tests, untested, seen = set(), set(), set(), set()
        todo = [(p.relative_to(ROOT).as_posix(), p.parent.name == "tests", False)
                for pattern in ("crates/*/src/lib.rs", "crates/*/src/main.rs", "crates/*/tests/*.rs")
                for p in sorted(ROOT.glob(pattern))]
        while todo:
            rel, prod_gone, test_gone = todo.pop()
            text = masked(rel)
            if rel in seen or text is None:
                continue
            seen.add(rel)
            prod_gone = prod_gone or is_test_path(rel) or any(gates(text, False, inner=True))
            test_gone = test_gone or any(gates(text, True, inner=True))
            if not prod_gone:
                production.add(rel)
            elif not test_gone:
                tests.add(rel)
            if test_gone:
                untested.add(rel)
            raw, prod, tst = (ROOT / rel).read_text(encoding="utf-8"), strip_cfg(text), strip_cfg(text, True)
            for m in re.finditer(r"\bmod\s+(\w+)\s*;", text):
                gone = (prod_gone or "mod" not in prod[m.start():m.end()], test_gone or "mod" not in tst[m.start():m.end()])
                attrs = attrs_before(raw, m.start())
                if path := next(filter(None, (re.search(r'path\s*=\s*"([^"]+)"', a) for a in attrs)), None):
                    todo.append(((Path(rel).parent / path.group(1)).as_posix(), *gone))
                    continue
                for child in (f"{module_dir(rel)}/{m.group(1)}.rs", f"{module_dir(rel)}/{m.group(1)}/mod.rs"):
                    todo.append((child, *gone))
        _walk = production, tests, untested
    return _walk


def code(rel: str) -> str | None:
    """Production text of a Rust file (None if missing or test code)."""
    if rel not in _code:
        text = masked(rel)
        _code[rel] = None if text is None or rel not in walk()[0] else strip_cfg(text)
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
STD = {"std", "core", "alloc"}


def type_defined(path: str, item: str) -> bool:
    """A type-only endpoint (`struct`/`enum`/`type`/`trait` named `item`, no `::` owner scope)."""
    text = code(path)
    return "::" not in item and text is not None and re.search(
        rf"\b(?:struct|enum|type|trait)\s+{re.escape(item)}\b", text) is not None


def type_name(header: str) -> str | None:
    header = re.sub(r"&|'\w+|\b(?:mut|dyn)\b", " ", header)
    m = re.match(r"\s*(?:\$?\w+\s*::\s*)*(\$?\w+)", header)
    return m.group(1) if m else None


def owners(text: str) -> list[tuple[str, str | None, int, int]]:
    """(self type, trait, body start, body end) of every `impl`/`trait` block, by start: trait is
    None for an inherent impl and the trait itself for `trait X {}`. Names may be `$param`s.
    shortcut: the block must start a line (rustfmt layout)."""
    out = []
    for m in re.finditer(r"(?m)^[ \t]*(?:(?:pub(?:\([^)]*\))?|unsafe|default)\s+)*(impl|trait)\b", text):
        brace = text.find("{", m.end())
        if brace < 0 or ";" in text[m.end():brace]:
            continue
        header, trait = re.split(r"\bwhere\b", text[m.end():brace])[0], None
        if m.group(1) == "impl":
            depth, i = 0, 0
            while header.lstrip().startswith("<") and i < len(header):  # drop impl generics
                depth += (header[i] == "<") - (header[i] == ">")
                i += 1
                if depth == 0 and i > len(header) - len(header.lstrip()):
                    header = header[i:]
                    break
            *of, header = re.split(r"\bfor\b", header)
            trait = type_name(of[0]) if of else None
        if name := type_name(header):
            out.append((name, name if m.group(1) == "trait" else trait, brace, item_end(text, brace)))
    return out


def crate_files(rel: str) -> list[str]:
    return sorted(f for f in walk()[0] if f.split("/")[1] == rel.split("/")[1])


def macros(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(1), m.end() - 1, item_end(text, m.end() - 1))
            for m in re.finditer(r"\bmacro_rules!\s*(\w+)\s*\{", text)]


_invocations: dict[str, dict[str, list[tuple[str, int, str]]]] = {}


def invocations(rel: str) -> dict[str, list[tuple[str, int, str]]]:
    """macro name -> (file, position, argument text) of its invocations in production files of the crate."""
    crate = rel.split("/")[1]
    if crate not in _invocations:
        out: dict[str, list[tuple[str, int, str]]] = {}
        for f in crate_files(rel):
            text = code(f)
            for m in re.finditer(r"(?<![\w$])(\w+)\s*!\s*[({\[]", text):
                depth, j = 0, m.end() - 1
                for j in range(m.end() - 1, len(text)):
                    depth += (text[j] in "([{") - (text[j] in ")]}")
                    if depth == 0:
                        break
                out.setdefault(m.group(1), []).append((f, m.start(), text[m.end():j]))
        _invocations[crate] = out
    return _invocations[crate]


def bound(rel: str, macro: tuple[str, int, int], at: int, param: str) -> set[str]:
    """Types the macro's `$param` takes at its invocations: the argument in the param's position
    when the arm matcher (the last before `at`) is a comma list of `$x:frag` and the counts match,
    else every CamelCase identifier of the arguments (an argument mentioning the type)."""
    name, start, _ = macro
    arms = list(re.finditer(r"\(((?:[^()]|\([^()]*\))*)\)\s*=>", code(rel)[start:at]))
    params = re.findall(r"\$(\w+)\s*:", arms[-1].group(1)) if arms else []
    out = set()
    for _, _, args in invocations(rel).get(name, []):
        vals = split_args(args)
        if param in params and len(vals) == len(params):
            if m := re.search(r"(\w+)\s*(?:<.*>)?\s*$", vals[params.index(param)], re.S):
                out.add(m.group(1))
        else:
            out |= set(re.findall(r"\b[A-Z]\w*", args))
    return out


_contexts: dict[tuple[str, int], set] = {}


def contexts(rel: str, pos: int, depth: int = 0) -> set[tuple[str | None, str | None]]:
    """(self type, trait) pairs the code at `pos` of production file `rel` may expand in; (None,
    None) at item level. An `impl $param` inside a `macro_rules!` body binds `$param` through the
    macro's invocations; a macro body's top level takes the contexts of its invocations.
    shortcut: a `$param` passed on to an inner macro is not followed."""
    if (rel, pos) not in _contexts:
        text = code(rel)
        own = [(o, t, a) for o, t, a, b in owners(text) if a < pos < b]
        mac = [m for m in macros(text) if m[1] < pos < m[2]]
        out: set = set()
        if own and (not mac or own[-1][2] > mac[-1][1]):
            o, t, a = own[-1]
            if not o.startswith("$"):
                out = {(o, t)}
            elif mac:
                out = {(ty, t) for ty in bound(rel, mac[-1], a, o[1:])}
        elif mac:
            if depth < 5:
                for f, p, _ in invocations(rel).get(mac[-1][0], []):
                    out |= contexts(f, p, depth + 1)
        else:
            out = {(None, None)}
        _contexts[rel, pos] = out
    return _contexts[rel, pos]


def items(rel: str, item: str) -> list[tuple[str, int, int]]:
    """defs in production file `rel` of `name` (item level), `Owner::name` (in an inherent impl of
    Owner or in `trait Owner`; failing that, in a trait impl for Owner) or `<Type as Trait>::name`.
    Several results are ambiguous for the caller."""
    text = code(rel)
    if text is None:
        return []
    *owner, name = item.split("::")
    found = [(k, s, e, contexts(rel, s)) for k, s, e in defs(text, name)]
    if not owner:
        return [(k, s, e) for k, s, e, c in found if (None, None) in c]
    o = owner[-1].strip()
    if q := re.fullmatch(r"<\s*(\w+)(?:<.*>)?\s+as\s+(\w+)(?:<.*>)?\s*>", o, re.S):
        return [(k, s, e) for k, s, e, c in found if q.groups() in c]
    direct = [(k, s, e) for k, s, e, c in found if (o, None) in c or (o, o) in c]
    return direct or [(k, s, e) for k, s, e, c in found if any(t == o for t, _ in c)]


def file_mods(rel: str) -> list[str]:
    parts = rel.split("/")[3:]
    parts[-1] = parts[-1].removesuffix(".rs")
    return [p for p in parts if p not in ("lib", "main", "mod")]


def resolve_entry(entry: str, kernels: dict[str, str]) -> tuple[str, str] | str:
    """`(file, item)` of the entry's production definition, or the reason it has none."""
    segs = entry.split("::")
    if len(segs) < 2:
        return f"entry {entry} is not crate::path::name"
    rest = segs[1:]
    split = -2 if len(rest) >= 2 and (rest[-2][:1].isupper() or rest[-2].startswith("<")) else -1
    item, mods = "::".join(rest[split:]), rest[:split]
    found, matching = set(), []
    for crate in {segs[0], segs[0].replace("_", "-")}:
        src = ROOT / "crates" / crate / "src"
        for p in sorted(src.rglob("*.rs")) if src.is_dir() else []:
            rel = p.relative_to(ROOT).as_posix()
            if rel in kernels or not (text := code(rel)):
                continue
            inline = [(m.group(1), m.end() - 1, item_end(text, m.end() - 1))
                      for m in re.finditer(r"\bmod\s+(\w+)\s*\{", text)]
            for _, s, _ in items(rel, item):
                found.add(rel)
                if (file_mods(rel) + [n for n, a, b in inline if a < s < b])[:len(mods)] == mods:
                    matching.append(rel)
    if not found:
        return f"entry {entry} is not defined in a production non-kernel file of its crate"
    if len(matching) != 1:
        what = "matches no" if not matching else "is ambiguous among"
        return (f"entry {entry} {what} candidate item(s) in {', '.join(sorted(set(matching or found)))}"
                " (qualify a trait item as `<Type as Trait>::name`)")
    return matching[0], item


def depends(rel: str, dep: str) -> bool:
    """Whether the crate owning `rel` declares dependency `dep` (`-`/`_` equivalent)."""
    manifest = ROOT / "crates" / rel.split("/")[1] / "Cargo.toml"
    names, table = {dep, dep.replace("_", "-")}, ""
    for line in manifest.read_text(encoding="utf-8").splitlines() if manifest.is_file() else []:
        line = line.split("#", 1)[0].strip()
        if h := re.fullmatch(r"\[+\s*([^\]]*?)\s*\]+", line):
            table = h.group(1)
            if re.fullmatch(r"(?:target\..*\.)?dependencies\.(.+)", table) and table.rsplit(".", 1)[-1] in names:
                return True
        elif re.fullmatch(r"(?:target\..*\.)?dependencies", table) and (
                (k := re.match(r'"?([\w-]+)"?\s*[=.]', line)) and k.group(1) in names):
            return True
    return False


def use_paths(text: str) -> list[tuple[list[str], str]]:
    """(full path, local name or `*`) of every `use` in `text`."""
    def expand(tree: str, prefix: list[str]) -> list[tuple[list[str], str]]:
        if m := re.fullmatch(r"\s*((?:\w+\s*::\s*)*)\{(.*)\}\s*", tree, re.S):
            base = prefix + [x.strip() for x in m.group(1).split("::") if x.strip()]
            return [u for part in split_args(m.group(2)) for u in expand(part, base)]
        m = re.fullmatch(r"\s*(.*?)(?:\s+as\s+(\w+))?\s*", tree, re.S)
        segs = prefix + [x.strip() for x in m.group(1).split("::") if x.strip()]
        if segs[-1:] == ["*"]:
            return [(segs[:-1], "*")]
        segs = segs[:-1] if segs[-1:] == ["self"] else segs
        return [(segs, m.group(2) or segs[-1])] if segs else []
    return [u for m in re.finditer(r"\buse\s+(?:::\s*)?([^;]+);", text) for u in expand(m.group(1), [])]


def path_rx(segs: list[str]) -> str:
    """A use of exactly the path `segs` (optionally `::`-rooted), not the tail of a longer path."""
    return r"(?<![\w:])(?:::\s*)?" + r"\s*::\s*".join(map(re.escape, segs)) + r"(?!\w)"


def external_referenced(path: str, text: str, spans: list[str], hop: str) -> bool:
    """Whether hop bodies `spans` of file `path` use the external item `dep::..::NAME`: by that full
    path, or through a `use dep::..` import (in the span, or at the top level of the file) of a
    prefix of it whose local name the span uses with the rest of the path. A glob import does not
    count where a local item or module of the next name exists.
    shortcut: top-level means a rustfmt `use` at column 0."""
    segs = [x.strip() for x in hop.split("::")]
    if len(segs) < 2 or not (segs[0] in STD or depends(path, segs[0])):
        return False
    if any(re.search(path_rx(segs), sp) for sp in spans):
        return True
    top = "\n".join(m.group(0) for m in re.finditer(r"(?m)^(?:pub(?:\([^)]*\))?\s+)?use\b[^;]*;", text))
    for full, local in [u for sp in spans for u in use_paths(sp)] + use_paths(top):
        rest = segs[len(full):]
        if not full or segs[:len(full)] != full:
            continue
        if local == "*":
            if not rest or re.search(rf"\bmod\s+{re.escape(rest[0])}\b|" + ITEM.format(re.escape(rest[0])), text):
                continue
            need = rest
        else:
            need = [local, *rest]
        if any(re.search(path_rx(need), sp) for sp in spans):
            return True
    return False


# shortcut: turbofish arguments without `::`, `(` or braces; widen if a generic path needs it.
TURBOFISH = r"::\s*<[^():;{}]*?>\s*"
CALLS = re.compile(rf"(?<!\w)(?:(\w+)\s*(?:{TURBOFISH})?::\s*)?(\w+)\s*(?:(!)|\(|{TURBOFISH}\()")


def called(span: str) -> set[str]:
    """Keys of the calls in `span`: `name` (`name(`, `name::<`, `.name(`), `Type::new` (also
    `Type::<..>::new`), `mac!`."""
    out = set()
    for m in CALLS.finditer(span):
        if re.search(r"\b(?:fn|const|static|macro_rules!)\s*$", span[max(0, m.start() - 16):m.start()]):
            continue
        owner, name, bang = m.groups()
        out.add(f"{name}!" if bang else f"{owner}::new" if name == "new" and owner else name)
    return out


def key_of(name: str, owner: str | None) -> str | None:
    # shortcut: a `new` without a known owner type is skipped rather than matched bare.
    return name if name != "new" else f"{owner}::new" if owner else None


_reverse: dict[str, dict[str, set[str]]] = {}


def reverse_calls(crate: str, kernels: dict[str, str]) -> dict[str, set[str]]:
    """callee key -> caller keys over the production fns and `macro_rules!` of a crate outside kernel files."""
    if crate not in _reverse:
        rev: dict[str, set[str]] = {}
        texts = [text for name in {crate, crate.replace("_", "-")}
                 for p in sorted((ROOT / "crates" / name / "src").rglob("*.rs"))
                 if (rel := p.relative_to(ROOT).as_posix()) not in kernels and (text := code(rel))]
        fn_names = {m.group(1) for text in texts for m in re.finditer(r"\bfn\s+(\w+)", text)}
        for text in texts:
            spans = owners(text)
            bodies = []
            for m in re.finditer(r"\bfn\s+(\w+)", text):
                inside = [o for o, _, a, b in spans if a < m.start() < b]
                bodies.append((key_of(m.group(1), inside[-1] if inside else None), m.start()))
            bodies += [(f"{m.group(1)}!", m.end() - 1) for m in re.finditer(r"\bmacro_rules!\s*(\w+)\s*\{", text)]
            for k, start in bodies:
                if k:
                    for callee in called(text[start:item_end(text, start)]):
                        rev.setdefault(callee, set()).add(k)
            # A local macro invocation may generate fns named by its arguments, which call what the
            # arguments call or name as a crate fn (`=> reader`; not fns it declares itself).
            # shortcut: every identifier of the invocation counts as a caller; parse the macro's
            # matchers if this over-includes.
            local = {m.group(1) for m in re.finditer(r"\bmacro_rules!\s*(\w+)", text)}
            for m in re.finditer(r"(?<!\w)(\w+)!\s*[({\[]", text):
                if m.group(1) not in local:
                    continue
                depth, j = 0, m.end() - 1
                for j in range(m.end() - 1, len(text)):
                    depth += (text[j] in "([{") - (text[j] in ")]}")
                    if depth == 0:
                        break
                span = text[m.end() - 1:j + 1]
                idents = set(re.findall(r"(?<![\w$])[A-Za-z_]\w*", span))
                named = (idents & fn_names) - set(re.findall(r"\bfn\s+(\w+)", span))
                for callee in called(span) | named:
                    rev.setdefault(callee, set()).update(idents)
        _reverse[crate] = rev
    return _reverse[crate]


def callers(entry: str, kernels: dict[str, str]) -> set[str]:
    """Call keys of the entry and of every production fn/macro of its crate that transitively calls it.
    shortcut: names, not resolved paths; a common name in the closure over-includes callers."""
    segs = entry.split("::")
    owner = segs[-2] if len(segs) >= 3 and segs[-2][:1].isupper() else None
    rev = reverse_calls(segs[0], kernels)
    todo = [key_of(segs[-1], owner) or "new"]
    closure = set(todo)
    while todo:
        for k in rev.get(todo.pop(), ()):
            if k not in closure:
                closure.add(k)
                todo.append(k)
    return closure


def test_error(test: str, entry: str, kernels: dict[str, str]) -> str | None:
    """Why `test` is not a registered test calling the entry (directly, through helpers of its file,
    or through a production caller in the entry's crate), or None."""
    path, name = split_item(test)
    text = masked(path) if path else None
    found = [(s, e) for k, s, e in defs(text, name) if k == "fn"] if text and name else []
    if found and path in walk()[2]:
        return f"test {test!r} is removed from test builds by a cfg on its file or module"
    if not found or path not in walk()[0] | walk()[1]:
        return f"test {test!r} does not exist in a module file of its crate"
    tests = [(s, e) for s, e in found if any(TEST_ATTR.match(a) for a in attrs_before(text, s))]
    if not tests:
        return f"test {test!r} is not a registered test (no #[test]-like attribute on the fn)"
    text = strip_cfg(text, test=True)
    tests = [(s, e) for s, e in tests if text[s:s + 2] == "fn"]
    if not tests:
        return f"test {test!r} is removed from test builds by a cfg (or a cfg_attr it cannot evaluate)"
    helpers: dict[str, list[str]] = {}
    for m in re.finditer(r"\bfn\s+(\w+)", text):
        helpers.setdefault(m.group(1), []).append(text[m.start():item_end(text, m.start())])
    spans, seen = [text[s:e] for s, e in tests], {name}
    for span in spans:  # grows while iterating: transitive helper expansion
        for helper, bodies in helpers.items():
            if helper not in seen and references(span, helper, "fn"):
                seen.add(helper)
                spans += bodies
    closure = callers(entry, kernels)
    if not any(called(span) & closure for span in spans):
        return f"test {test!r} does not call the entry {entry} or a production caller of it in its crate"
    return None


def check_chain(chain: list[str], kernel_less: bool, errors: list[str], where: str) -> None:
    for i, hop in enumerate(chain):
        path, item = split_item(hop)
        last = i == len(chain) - 1
        if not path.startswith("crates/"):
            if not (last and kernel_less and i > 0):
                errors.append(f"{where}: chain hop {hop} is not an item of a crate file")
            continue  # the previous hop checks the external reference
        text = code(path)
        if text is None:
            errors.append(f"{where}: chain hop {hop}: {path} is not a production module of its crate")
            continue
        found = items(path, item)
        if len(found) > 1:
            errors.append(f"{where}: chain hop {hop} matches {len(found)} items; qualify it (`Type::name` for "
                          "the inherent item, `<Type as Trait>::name` for a trait impl)")
        if not found:
            if not (last and kernel_less and i > 0 and type_defined(path, item)):
                errors.append(f"{where}: chain hop {hop} is not defined outside test code")
            continue
        for _, start, _ in found:
            if any(LINT.search(a) for a in attrs_before(text, start)):
                errors.append(f"{where}: chain function {hop} allows dead_code/unused")
        if last:
            continue
        nxt = chain[i + 1]
        nxt_path, nxt_item = split_item(nxt)
        spans = [text[s:e] for _, s, e in found]
        if not nxt_path.startswith("crates/"):
            ok = external_referenced(path, text, spans, nxt)
        else:
            nxt_defs = items(nxt_path, nxt_item)
            # A const or a type endpoint is referenced bare; an unresolved next hop (reported on
            # its own) keeps the call check.
            bare = all(k != "fn" for k, _, _ in nxt_defs) if nxt_defs else type_defined(nxt_path, nxt_item)
            kind = "const" if bare else "fn"
            ok = any(references(sp, nxt_item.split("::")[-1], kind) for sp in spans)
        if not ok:
            errors.append(f"{where}: chain hop {hop} does not reference {nxt}")


def check_row(row: dict[str, str], kernels: dict[str, str], errors: list[str]) -> None:
    status = row["status"]
    where = f"{row['decl']} [{row['entry']} {row['observation']} {row['domain']}]"
    refined, glue = status == "refined", status.startswith("glue:")
    test_backed = status == "trusted:program-order" or (status.startswith("trusted:") and row["test"])
    if not (refined or glue or test_backed):
        return
    resolved = resolve_entry(row["entry"], kernels)
    if isinstance(resolved, str):
        errors.append(f"{where}: {resolved}")
    start = "::".join(resolved) if isinstance(resolved, tuple) else None
    chains = chain_hops(row["chain"])
    for chain in chains:
        if chain[0] != start:
            errors.append(f"{where}: chain {' -> '.join(chain)} does not start at the entry item {start}")
        check_chain(chain, not refined, errors, where)
    if test_backed and (not chains or any(len(c) < 2 for c in chains)):
        errors.append(f"{where}: test-backed trusted row needs chains entry -> ... -> native endpoint")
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
        if not item or not (len(items(path, item)) == 1 or type_defined(path, item)):
            errors.append(f"{where}: glue_item {row['glue_item']!r} is not exactly one item outside test code")
        for chain in chains:
            if chain[-1] != rust:
                errors.append(f"{where}: chain ends at {chain[-1]}, not the glue item {rust}")
        if not chains and rust != start:
            errors.append(f"{where}: glue item {rust} is not the entry item; record the chain")
    if err := test_error(row["test"], row["entry"], kernels):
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
