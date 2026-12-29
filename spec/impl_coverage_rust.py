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
  Code in a `macro_rules!` body counts only through live invocations: in a production file
  outside macro bodies, or in an arm of a macro that a live invocation selects. Each invocation
  selects the first arm whose matcher (literal tokens, fragments, `$(..) sep op` repetitions) its
  arguments match; an undecidable matcher or invocation (unsupported fragment, string literal,
  `$` metavariable) fails closed. An `impl .. $param` there counts for the type each selecting
  invocation binds to `$param` (`impl_integer_scalar!(i32, i64)` -> i32 and i64), and code at
  the body's top level counts where the macro is invoked (`impl_transpose_plan_api!`,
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
  that the previous hop uses by that full path or through a `use dep::..` import of a prefix of it
  (in the body, the file, or an enclosing inline module); a snake_case NAME needs a call.
  Reference checks ignore `use` declarations: a fn hop needs a call, others a value or path use.
- Lowercase leading segments of a hop item are inline `mod x {}` blocks: `ffi.rs::hdf5::file_open`.
- `features` (`crate:f1,f2` sets, `default` expanded from the crate's `[features]`): every check
  above runs once per set, reading that crate's source with exactly those features (cfg evaluated
  with them, so gated-off hops and call sites drop out and mutually exclusive definitions resolve
  to the survivor; functions with a `#[test]`-like attribute are never production). A cited
  integration test must belong to a `crates/<crate>/tests` target whose `[[test]]
  required-features` (target matched by `path` or name) the set contains.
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
from itertools import product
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
    """End of the item starting at `i`: a `;` at depth 0, the `}` closing its body, or the bracket
    closing the enclosing block (a tail expression)."""
    semicolon_only = re.match(r"(?:pub(?:\([^)]*\))?\s+)?(?:const|static|let)\s+(?!fn\b|unsafe\b|async\b|extern\b)", text[i:])
    depth = 0
    for j in range(i, len(text)):
        c = text[j]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth < 0:  # a block's tail expression ends at the block's closing bracket
                return j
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


def cfg_tree(pred: str):
    p = pred.strip()
    if m := re.fullmatch(r"(all|any|not)\s*\((.*)\)", p, re.S):
        return m.group(1), [cfg_tree(a) for a in split_args(m.group(2))]
    return re.sub(r"\s+", "", p)


def cfg_value(tree, env: dict[str, bool]) -> bool:
    if isinstance(tree, str):
        return env[tree]
    op, args = tree
    if op == "not":
        return len(args) == 1 and not cfg_value(args[0], env)
    values = [cfg_value(a, env) for a in args]
    return any(values) if op == "any" else all(values)


def cfg_atoms(tree) -> set[str]:
    return {tree} if isinstance(tree, str) else {a for t in tree[1] for a in cfg_atoms(t)}


def evaluate(pred: str, test: bool, feats: frozenset[str] | None = None) -> bool | None:
    """A cfg predicate's value with `test` as given and Cargo features `feats` (None: unknown); None
    if other options decide it. Unknown atoms are independent booleans, so a predicate false (true)
    under every assignment is false (true): `all(feature = "x", not(feature = "x"))` is false.
    shortcut: more than 12 unknown atoms count as undecided."""
    tree = cfg_tree(pred)
    known = {"test": test}
    for atom in cfg_atoms(tree):
        if feats is not None and (f := re.fullmatch(r'feature="([^"]*)"', atom)):
            known[atom] = f.group(1) in feats
    free = sorted(cfg_atoms(tree) - set(known))
    if len(free) > 12:
        return None
    values = {cfg_value(tree, known | dict(zip(free, bits))) for bits in product((False, True), repeat=len(free))}
    return values.pop() if len(values) == 1 else None


def disables(attr: str, test: bool, nested: bool = False, feats: frozenset[str] | None = None) -> bool | None:
    """Whether attribute `attr` (the inside of `#[..]`) removes its item: certainly (True), never
    (False), or maybe (None: a `cfg_attr` that other options decide). Only a plain top-level `cfg`
    that other options decide (a feature gate with unknown features) keeps its item."""
    m = re.fullmatch(r"(cfg|cfg_attr)\s*\((.*)\)", attr.strip(), re.S)
    if not m:
        return False
    if m.group(1) == "cfg":
        value = evaluate(m.group(2), test, feats)
        return value is False if value is not None or not nested else None
    pred, *rest = split_args(m.group(2)) or [""]
    inner = [disables(a, test, True, feats) for a in rest]
    inner = True if True in inner else None if None in inner else False
    cond = evaluate(pred, test, feats)
    return False if cond is False or inner is False else inner if cond else None


def gates(text: str, test: bool, inner: bool = False, feats: frozenset[str] | None = None,
          raw: str | None = None):
    """Over masked `text` (with its unmasked `raw`, whose strings name the features), (start, end) of every `#[cfg..]`/`#[cfg_attr..]` (`#![..]` if inner) that may remove its item
    in builds where `test` and `feats` are as given (failing closed on an undecidable `cfg_attr`),
    and in non-test builds of every `#[test]`-like attribute."""
    for m in re.finditer(r"#!\[\s*(?=cfg)" if inner else r"#\[\s*(?=cfg)", text):
        depth, j = 0, m.end()
        while j < len(text) and depth >= 0:
            depth += (text[j] in "([") - (text[j] in ")]")
            j += 1
        if disables((raw or text)[m.end():j - 1], test, False, feats) is not False:
            yield m.start(), j
    if not test and not inner:
        for m in TEST_ATTR.finditer(text):
            yield m.start(), text.index("]", m.end()) + 1


def strip_cfg(text: str, test: bool = False, feats: frozenset[str] | None = None, raw: str | None = None) -> str:
    """Masked `text` (unmasked: `raw`) without the items builds with `test` and `feats` may not compile."""
    out = list(text)
    for start, i in gates(text, test, False, feats, raw):
        while a := re.compile(r"\s*" + ATTR).match(text, i):
            i = a.end()
        for j in range(start, item_end(text, i)):
            if out[j] != "\n":
                out[j] = " "
    return "".join(out)


def crate_features(crate: str, names: list[str]) -> frozenset[str]:
    """`names` of crate `crates/<crate>` closed under its `[features]` table (`default` only if named)."""
    manifest = ROOT / "crates" / crate / "Cargo.toml"
    text = manifest.read_text(encoding="utf-8") if manifest.is_file() else ""
    section = re.search(r"(?ms)^\[features\]\s*$(.*?)(?=^\[|\Z)", text)
    body = re.sub(r"#[^\n]*", "", section.group(1)) if section else ""
    table = {k.strip('"'): re.findall(r'"([^"]+)"', v)
             for k, v in re.findall(r'(?m)^\s*("[^"]+"|[\w-]+)\s*=\s*\[(.*?)\]', body, re.S)}
    out, todo = set(), list(names)
    while todo:
        if (f := todo.pop()) not in out:
            out.add(f)
            todo += [x for x in table.get(f, []) if "/" not in x and not x.startswith("dep:")]
    return frozenset(out)


def feature_sets(features: str) -> list[tuple[str, frozenset[str]]]:
    """(crate directory, enabled features) of each `crate:f1,f2` set of a row's `features`."""
    out = []
    for item in features.split():
        if item != "-":
            crate, _, names = item.partition(":")
            out.append((crate, crate_features(crate, [n for n in names.split(",") if n])))
    return out


def is_test_path(rel: str) -> bool:
    parts = rel.split("/")
    return len(parts) > 2 and parts[0] == "crates" and (
        parts[2] == "tests" or (parts[2] == "src" and any(p.startswith("tests") for p in parts[3:])))


_masked: dict[str, str | None] = {}
_code: dict[str, str | None] = {}


def raw_text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def masked(rel: str) -> str | None:
    if rel not in _masked:
        path = ROOT / rel
        _masked[rel] = mask(path.read_text(encoding="utf-8")) if path.is_file() else None
    return _masked[rel]


def module_dir(rel: str) -> str:
    path = Path(rel)
    return (path.parent if path.name in ("lib.rs", "main.rs", "mod.rs") else path.parent / path.stem).as_posix()


_walks: dict[frozenset[str] | None, tuple[set[str], set[str], set[str]]] = {}


def walk(feats: frozenset[str] | None = None) -> tuple[set[str], set[str], set[str]]:
    """(production, test-only, absent from test builds) module files reached from the crate roots
    and `crates/*/tests/*.rs`, with Cargo features `feats` (None: unknown). A file is production
    unless a cfg removes it from non-test builds.
    shortcut: `mod` inside inline modules is not followed; add it when a chain needs it."""
    if feats not in _walks:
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
            raw = (ROOT / rel).read_text(encoding="utf-8")
            prod_gone = prod_gone or is_test_path(rel) or any(gates(text, False, True, feats, raw))
            test_gone = test_gone or any(gates(text, True, True, feats, raw))
            if not prod_gone:
                production.add(rel)
            elif not test_gone:
                tests.add(rel)
            if test_gone:
                untested.add(rel)
            prod, tst = strip_cfg(text, False, feats, raw), strip_cfg(text, True, feats, raw)
            for (a, b), children in mod_children(rel):
                gone = (prod_gone or "mod" not in prod[a:b], test_gone or "mod" not in tst[a:b])
                todo += [(child, *gone) for child in children]
        _walks[feats] = production, tests, untested
    return _walks[feats]


def mod_children(rel: str) -> list[tuple[tuple[int, int], list[str]]]:
    """((start, end) of each `mod x;` of `rel`, candidate files of `x`), honouring `#[path]`."""
    text, raw, out = masked(rel), raw_text(rel), []
    for m in re.finditer(r"\bmod\s+(\w+)\s*;", text or ""):
        attrs = attrs_before(raw, m.start())
        if path := next(filter(None, (re.search(r'path\s*=\s*"([^"]+)"', a) for a in attrs)), None):
            out.append((m.span(), [(Path(rel).parent / path.group(1)).as_posix()]))
        else:
            out.append((m.span(), [f"{module_dir(rel)}/{m.group(1)}.rs", f"{module_dir(rel)}/{m.group(1)}/mod.rs"]))
    return out


def target_error(test_rel: str, crate: str, feats: frozenset[str]) -> str | None:
    """Why no integration test target of `crates/<crate>/tests` that includes `test_rel` is built
    with `feats` (its `[[test]] required-features`, the target matched by `path` or name)."""
    prefix = f"crates/{crate}/"
    if not test_rel.startswith(prefix + "tests/"):
        return None
    manifest = ROOT / prefix / "Cargo.toml"
    import tomllib  # Python 3.11+, needed only for rows citing integration tests

    declared = tomllib.loads(manifest.read_text(encoding="utf-8")).get("test", []) if manifest.is_file() else []
    missing = []
    for root in sorted(ROOT.glob(f"{prefix}tests/*.rs")) + sorted(ROOT.glob(f"{prefix}tests/*/main.rs")):
        local = root.relative_to(ROOT / prefix).as_posix()
        name = root.parent.name if root.name == "main.rs" else root.stem
        files, todo = set(), [root.relative_to(ROOT).as_posix()]
        while todo:
            if (f := todo.pop()) not in files and (ROOT / f).is_file():
                files.add(f)
                todo += [c for _, cs in mod_children(f) for c in cs]
        if test_rel not in files:
            continue
        target = next((t for t in declared if t.get("path") == local), None) or next(
            (t for t in declared if t.get("name") == name and "path" not in t), None)
        need = set(target.get("required-features", [])) if target else set()
        if need <= feats:
            return None
        missing.append(f"{target['name']} requires {', '.join(sorted(need - feats))}")
    return f"no test target including it is built with these features ({'; '.join(missing)})" if missing else None


def available(rel: str, start: int, test: bool, feats: frozenset[str] | None) -> bool:
    """Whether the item starting at `start` of `rel` is compiled in builds with `test` and `feats`.
    shortcut: an item generated by a macro is checked at its definition, not at the invocation."""
    production, tests, untested = walk(feats)
    if rel not in ((production | tests) - untested if test else production):
        return False
    return strip_cfg(masked(rel), test, feats, raw_text(rel))[start] != " "


_active: tuple[str, frozenset[str]] | None = None
_saved: dict = {}


def activate(cfg: tuple[str, frozenset[str]] | None) -> None:
    """Read the source of crate `cfg[0]` as built with features `cfg[1]` (None: features unknown,
    so plain feature gates keep their items). Each configuration keeps its own derived caches."""
    global _active, _code, _invocations, _arms, _expansions, _contexts, _reverse
    if cfg != _active:
        _saved[_active] = _code, _invocations, _arms, _expansions, _contexts, _reverse
        _active = cfg
        _code, _invocations, _arms, _expansions, _contexts, _reverse = _saved.get(cfg) or ({}, {}, {}, {}, {}, {})


def active_feats(rel: str) -> frozenset[str] | None:
    """The active features of the crate owning `rel` (None: unknown)."""
    return _active[1] if _active and rel.split("/")[1:2] == [_active[0]] else None


def code(rel: str) -> str | None:
    """Production text of a Rust file under the active configuration (None if missing or test code)."""
    if rel not in _code:
        text, feats = masked(rel), active_feats(rel)
        _code[rel] = None if text is None or rel not in walk(feats)[0] else strip_cfg(text, False, feats, raw_text(rel))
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
    """Production files of the crate owning `rel`, under the same features as `code()`."""
    crate = rel.split("/")[1]
    return sorted(f for f in walk(active_feats(rel))[0] if f.split("/")[1] == crate)


def macros(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(1), m.end() - 1, item_end(text, m.end() - 1))
            for m in re.finditer(r"\bmacro_rules!\s*(\w+)\s*\{", text)]


_invocations: dict[str, dict[str, list[tuple[str, int, str | None]]]] = {}


def close(text: str, i: int) -> int:
    """Index of the bracket closing the one at `i`."""
    depth = 0
    for j in range(i, len(text)):
        depth += (text[j] in "([{") - (text[j] in ")]}")
        if depth == 0:
            return j
    return len(text)


def has_literal(raw: str, text: str, a: int, b: int) -> bool:
    """Whether raw[a:b] holds a string or char literal (blanked in the masked `text`), not counting
    quotes inside comments."""
    k = a
    while k < b:
        if raw.startswith("//", k):
            k = raw.find("\n", k) if "\n" in raw[k:b] else b
        elif raw.startswith("/*", k):
            depth, k = 1, k + 2
            while k < b and depth:
                step = raw.startswith("/*", k) - raw.startswith("*/", k)
                depth, k = depth + step, k + (2 if step else 1)
        elif raw[k] in "\"'" and text[k] == " ":
            return True
        else:
            k += 1
    return False


def invocations(rel: str) -> dict[str, list[tuple[str, int, str | None]]]:
    """macro name -> (file, position, argument text) of its invocations in production files of the
    crate; the arguments are None where they hold a string or char literal (blanked by masking)."""
    crate = rel.split("/")[1]
    if crate not in _invocations:
        out: dict[str, list[tuple[str, int, str | None]]] = {}
        for f in crate_files(rel):
            text, raw = code(f), (ROOT / f).read_text(encoding="utf-8")
            for m in re.finditer(r"(?<![\w$])(\w+)\s*!\s*[({\[]", text):
                j = close(text, m.end() - 1)
                blanked = has_literal(raw, text, m.end(), j)
                out.setdefault(m.group(1), []).append((f, m.start(), None if blanked else text[m.end():j]))
        _invocations[crate] = out
    return _invocations[crate]


class Unsupported(Exception):
    """A macro pattern or invocation the matcher cannot decide; such expansions do not count."""


TOKEN = re.compile(r"\s*(?:(\$\s*\()|\$(\w+)\s*:\s*(\w+)|(\$\w+)|([(\[{])|('\w+|\w+|::|=>|->|\.\.=|\.\.|\S))")


def tokens(text: str) -> list[tuple]:
    """Token trees: ('rep', inner, sep, op), ('frag', name, kind), ('g', bracket, inner text), ('t', text)."""
    out, i = [], 0
    while text[i:].strip():
        m = TOKEN.match(text, i)
        rep, name, kind, meta, group, tok = m.groups()
        if rep:
            j = close(text, m.end() - 1)
            nxt = TOKEN.match(text, j + 1)
            sep, i = None, nxt.end() if nxt else len(text)
            op = nxt.group(6) if nxt else None
            if op not in ("*", "+", "?"):
                sep, nxt = op, TOKEN.match(text, i)
                op, i = (nxt.group(6), nxt.end()) if nxt else (None, len(text))
            if op not in ("*", "+", "?") or sep in ("*", "+", "?"):
                raise Unsupported(f"repetition in {text!r}")
            out.append(("rep", tokens(text[m.end():j]), sep, op))
        elif name:
            out.append(("frag", name, kind))
            i = m.end()
        elif meta:
            raise Unsupported(f"metavariable {meta} in an invocation")
        elif group:
            j = close(text, m.end() - 1)
            out.append(("g", group, text[m.end():j]))
            i = j + 1
        else:
            out.append(("t", tok))
            i = m.end()
    return out


# Tokens that end a fragment parsed as a run (the follow sets rustc allows after it).
STOPS = {"expr": {",", ";", "=>"}, "stmt": {",", ";", "=>"}, "pat": {"=>", ",", "=", "|", "if", "in"},
         "pat_param": {"=>", ",", "=", "|", "if", "in"},
         "ty": {",", ";", "=>", "=", "|", ":", "as", "where", ">"}, "path": {",", ";", "=>", "=", "|", ":", "as", "where", ">"}}


def frag_len(kind: str, a: list[tuple]) -> int:
    """Tokens of `a` a fragment of `kind` consumes (0: no match)."""
    if not a:
        return 0
    first = a[0]
    if kind == "ident":
        return int(first[0] == "t" and re.fullmatch(r"[A-Za-z_]\w*", first[1]) is not None)
    if kind == "tt":
        return 1
    if kind == "lifetime":
        return int(first[0] == "t" and first[1].startswith("'"))
    if kind == "literal":
        return int(first[0] == "t" and re.fullmatch(r"\d\w*", first[1]) is not None)
    if kind == "block":
        return int(first[0] == "g" and first[1] == "{")
    if kind not in STOPS:
        raise Unsupported(f"fragment kind {kind}")
    angle, n = 0, 0
    for t in a:
        if t[0] == "g" and t[1] in "{[" and kind in ("ty", "path"):
            break
        if t[0] == "t" and kind in ("ty", "path") and t[1] in "<>":
            if t[1] == ">" and angle == 0:
                break
            angle += 1 if t[1] == "<" else -1
        elif t[0] == "t" and angle == 0 and t[1] in STOPS[kind]:
            break
        n += 1
    return n


def match_prefix(m: list[tuple], a: list[tuple], binds: dict):
    """(binds, rest of `a`) for each way the matcher `m` matches a prefix of `a` (backtracking over
    repetitions; a run fragment takes the longest run its follow set allows, as rustc commits)."""
    if not m:
        yield binds, a
        return
    t, rest = m[0], m[1:]
    if t[0] == "frag":
        if n := frag_len(t[2], a):
            yield from match_prefix(rest, a[n:], binds | {t[1]: binds.get(t[1], []) + [a[:n]]})
    elif t[0] == "rep":
        yield from match_rep(t, rest, a, binds, 0)
    elif t[0] == "g":
        if a and a[0][:2] == t[:2]:
            for b, left in match_prefix(tokens(t[2]), tokens(a[0][2]), binds):
                if not left:
                    yield from match_prefix(rest, a[1:], b)
    elif a and a[0] == t:
        yield from match_prefix(rest, a[1:], binds)


def match_rep(t: tuple, rest: list[tuple], a: list[tuple], binds: dict, count: int):
    _, inner, sep, op = t
    if not (op == "?" and count == 1):
        pre = a[1:] if count and sep else a
        if (not count or not sep or (a and a[0] == ("t", sep))) and pre:
            for b, left in match_prefix(inner, pre, binds):
                if len(left) < len(pre):
                    yield from match_rep(t, rest, left, b, count + 1)
    if count or op != "+":
        yield from match_prefix(rest, a, binds)


_arms: dict[tuple[str, int], list | None] = {}


def macro_arms(rel: str, macro: tuple[str, int, int]) -> list[tuple[list | None, int, int]] | None:
    """(matcher tokens or None if unsupported, transcriber start, end) of each arm; None if the body
    does not parse as `(matcher) => {transcriber};` arms."""
    key = (rel, macro[1])
    if key not in _arms:
        text, (_, start, end) = code(rel), macro
        arms, i = [], start + 1
        while True:
            while i < end - 1 and text[i].isspace():
                i += 1
            if i >= end - 1:
                break
            if text[i] not in "([{":
                arms = None
                break
            j = close(text, i)
            arrow = re.compile(r"\s*=>\s*([(\[{])").match(text, j + 1)
            if not arrow:
                arms = None
                break
            k = close(text, arrow.start(1))
            try:
                matcher = tokens(text[i + 1:j])
            except Unsupported:
                matcher = None
            arms.append((matcher, arrow.start(1), k + 1))
            i = k + 1
            semi = re.compile(r"\s*;").match(text, i)
            i = semi.end() if semi else i
        _arms[key] = arms
    return _arms[key]


def select(rel: str, macro: tuple[str, int, int], args: str | None) -> tuple[int, dict] | None:
    """(arm index, bindings) of the arm `args` select, like rustc trying arms in order; None if no
    arm matches or the choice cannot be decided (failing closed)."""
    arms = macro_arms(rel, macro)
    if arms is None or args is None:
        return None
    try:
        a = tokens(args)
        for idx, (matcher, _, _) in enumerate(arms):
            if matcher is None:
                return None
            if (b := next((b for b, left in match_prefix(matcher, a, {}) if not left), None)) is not None:
                return idx, b
    except Unsupported:
        return None
    return None


def arm_at(rel: str, macro: tuple[str, int, int], pos: int) -> int | None:
    return next((i for i, (_, a, b) in enumerate(macro_arms(rel, macro) or []) if a < pos < b), None)


_expansions: dict[tuple[str, int], list[tuple[str, int, int, dict]]] = {}


def expansions(rel: str, macro: tuple[str, int, int]) -> list[tuple[str, int, int, dict]]:
    """(file, position, arm, bindings) of each live invocation of `macro` in the crate: one in a
    production file outside any macro body, or in the transcriber of an arm a live invocation of
    the enclosing macro selects. A name defined twice in the crate has none (failing closed), and
    so does a recursive macro."""
    key = (rel, macro[1])
    if key not in _expansions:
        _expansions[key] = []
        defined = [f for f in crate_files(rel) for m in macros(code(f)) if m[0] == macro[0]]
        out = []
        for f, pos, args in invocations(rel).get(macro[0], []) if len(defined) == 1 else []:
            outer = [m for m in macros(code(f)) if m[1] < pos < m[2]]
            if outer and not any(e[2] == arm_at(f, outer[-1], pos) for e in expansions(f, outer[-1])):
                continue
            if sel := select(rel, macro, args):
                out.append((f, pos, *sel))
        _expansions[key] = out
    return _expansions[key]


_contexts: dict[tuple[str, int], set] = {}


def contexts(rel: str, pos: int) -> set[tuple[str | None, str | None]]:
    """(self type, trait) pairs the code at `pos` of production file `rel` may expand in; (None,
    None) at item level. Code in a `macro_rules!` body counts only through live expansions that
    select its arm: an `impl $param` binds `$param` to the type named by the argument, and code at
    the body's top level takes the contexts of the invocations.
    shortcut: a `$param` passed on to an inner macro is not followed."""
    if (rel, pos) not in _contexts:
        text = code(rel)
        own = [(o, t, a) for o, t, a, b in owners(text) if a < pos < b]
        mac = [m for m in macros(text) if m[1] < pos < m[2]]
        out: set = set()
        if mac and not (own and own[-1][2] > mac[-1][1]):
            arm = arm_at(rel, mac[-1], pos)
            for f, p, ai, _ in expansions(rel, mac[-1]):
                if ai == arm and arm is not None:
                    out |= contexts(f, p)
        elif own:
            o, t, a = own[-1]
            if not mac:
                out = {(o, t)}
            else:
                arm = arm_at(rel, mac[-1], a)
                for _, _, ai, b in expansions(rel, mac[-1]):
                    if ai != arm or arm is None:
                        continue
                    sub = {n: {type_name(" ".join(tok[1] for tok in val if tok[0] == "t")) for val in b.get(n[1:], [])}
                           for n in (o, t) if n and n.startswith("$")}
                    for ty in sub.get(o, {o}):
                        out |= {(ty, tr) for tr in sub.get(t, {t})}
        else:
            out = {(None, None)}
        _contexts[rel, pos] = out
    return _contexts[rel, pos]


def inline_mods(text: str, pos: int) -> list[str]:
    """Names of the inline `mod x { .. }` blocks enclosing `pos`, outermost first."""
    return [m.group(1) for m in re.finditer(r"\bmod\s+(\w+)\s*\{", text) if m.end() - 1 < pos < close(text, m.end() - 1)]


def items(rel: str, item: str, scoped: bool = True) -> list[tuple[str, int, int]]:
    """defs in production file `rel` of `mods::name` (item level), `mods::Owner::name` (in an
    inherent impl of Owner or in `trait Owner`; failing that, in a trait impl for Owner) or
    `mods::<Type as Trait>::name`, where the leading lowercase segments `mods` are exactly the
    enclosing inline `mod x {}` blocks (unless not `scoped`). Several results are ambiguous.
    shortcut: an item a macro generates takes the inline modules of the macro definition."""
    text = code(rel)
    if text is None:
        return []
    segs = [x.strip() for x in re.split(r"::(?![^<]*>)", item)]
    *owner, name = segs
    mods = []
    while owner and owner[0][:1].islower():
        mods.append(owner.pop(0))
    found = [(k, s, e, contexts(rel, s)) for k, s, e in defs(text, name)
             if not scoped or inline_mods(text, s) == mods]
    if not owner:
        return [(k, s, e) for k, s, e, c in found if (None, None) in c]
    o = owner[-1]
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
            for _, s, _ in items(rel, item, scoped=False):
                found.add(rel)
                inner = [n for n, a, b in inline if a < s < b]
                if (file_mods(rel) + inner)[:len(mods)] == mods:
                    matching.append((rel, "::".join([*inner, item])))
    if not found:
        return f"entry {entry} is not defined in a production non-kernel file of its crate"
    if len(matching) != 1:
        what = "matches no" if not matching else "is ambiguous among"
        return (f"entry {entry} {what} candidate item(s) in {', '.join(sorted({m[0] for m in matching} or found))}"
                " (qualify a trait item as `<Type as Trait>::name`)")
    return matching[0]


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


USE = re.compile(r"\buse\b[^;]*;")


def without_uses(span: str) -> str:
    """`span` with its `use` declarations blanked: an import alone references nothing."""
    return USE.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), span)


def external_referenced(path: str, text: str, found: list[tuple[str, int, int]], hop: str) -> bool:
    """Whether the hop bodies `found` of file `path` use the external item `dep::..::NAME` outside
    `use` declarations: by that full path, or through a `use dep::..` import of a prefix of it (in
    the body, or at the level of the file or an inline module enclosing the body) whose local name
    the body uses with the rest of the path. A snake_case NAME is a function and needs a call
    (`name(`, `name::<`); others (consts, statics, types) need a value or path use. A glob import
    does not count where a local item or module of the next name exists.
    shortcut: a module-level `use` is one indented 4 spaces per enclosing inline module (rustfmt)."""
    segs = [x.strip() for x in hop.split("::")]
    if len(segs) < 2 or not (segs[0] in STD or depends(path, segs[0])):
        return False
    tail = r"\s*(?:\(|::\s*<)" if re.fullmatch(r"[a-z_][a-z0-9_]*", segs[-1]) else ""
    spans = [text[s:e] for _, s, e in found]
    bodies = [without_uses(sp) for sp in spans]
    if any(re.search(path_rx(segs) + tail, b) for b in bodies):
        return True
    scopes = [inline_mods(text, s) for _, s, _ in found]
    top = []
    for m in re.finditer(r"(?m)^([ \t]*)(?:pub(?:\([^)]*\))?\s+)?use\b[^;]*;", text):
        lvl = inline_mods(text, m.end(1))
        if len(m.group(1).expandtabs(4)) == 4 * len(lvl) and any(sc[:len(lvl)] == lvl for sc in scopes):
            top.append(m.group(0))
    for full, local in [u for sp in spans for u in use_paths(sp)] + use_paths("\n".join(top)):
        rest = segs[len(full):]
        if not full or segs[:len(full)] != full:
            continue
        if local == "*":
            if not rest or re.search(rf"\bmod\s+{re.escape(rest[0])}\b|" + ITEM.format(re.escape(rest[0])), text):
                continue
            need = rest
        else:
            need = [local, *rest]
        if any(re.search(path_rx(need) + tail, b) for b in bodies):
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


KEYWORDS = {"as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern",
            "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub",
            "ref", "return", "self", "static", "struct", "super", "trait", "true", "type", "unsafe", "use",
            "where", "while"}


def key_of(name: str, owner: str | None) -> str | None:
    # shortcut: a `new` without a known owner type is skipped rather than matched bare.
    return name if name != "new" else f"{owner}::new" if owner else None


_reverse: dict[str, dict[str, set[str]]] = {}


def reverse_calls(crate: str, kernels: dict[str, str]) -> dict[str, set[str]]:
    """callee key -> caller keys over the production fns and `macro_rules!` of a crate outside kernel files."""
    if crate not in _reverse:
        rev: dict[str, set[str]] = {}
        texts = [(rel, text) for name in {crate, crate.replace("_", "-")}
                 for p in sorted((ROOT / "crates" / name / "src").rglob("*.rs"))
                 if (rel := p.relative_to(ROOT).as_posix()) not in kernels and (text := code(rel))]
        fn_names = {m.group(1) for _, text in texts for m in re.finditer(r"\bfn\s+(\w+)", text)}
        for rel, text in texts:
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
            # shortcut: every lowercase non-keyword identifier of the invocation that is not a literal
            # token of the macro's matchers counts as a caller; follow the bindings if this
            # over-includes.
            local = {m[0]: m for m in macros(text)}
            for m in re.finditer(r"(?<!\w)(\w+)!\s*[({\[]", text):
                if m.group(1) not in local:
                    continue
                span = text[m.end() - 1:close(text, m.end() - 1) + 1]
                literals = {t[1] for arm in macro_arms(rel, local[m.group(1)]) or [] for t in arm[0] or []
                            if t[0] == "t"}
                idents = set(re.findall(r"(?<![\w$])[a-z_]\w*", span)) - KEYWORDS - literals
                named = (idents & fn_names) - set(re.findall(r"\bfn\s+(\w+)", span))
                for callee in called(span) | named:
                    rev.setdefault(callee, set()).update(idents)
            # The fn `fn $name` of the arm a live invocation selects calls that arm's callees.
            for macro in local.values():
                arms = macro_arms(rel, macro) or []
                for _, _, arm, binds in expansions(rel, macro):
                    body = text[arms[arm][1]:arms[arm][2]]
                    for var in re.findall(r"\bfn\s+\$(\w+)", body):
                        for name in (b[0][1] for b in binds.get(var, []) if len(b) == 1 and b[0][0] == "t"):
                            for callee in called(body):
                                rev.setdefault(callee, set()).add(name)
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
    feats = active_feats(path) if path else None
    production, test_only, untested = walk(feats)
    if found and path in untested:
        return f"test {test!r} is removed from test builds by a cfg on its file or module"
    if not found or path not in production | test_only:
        return f"test {test!r} does not exist in a module file of its crate"
    tests = [(s, e) for s, e in found if any(TEST_ATTR.match(a) for a in attrs_before(text, s))]
    if not tests:
        return f"test {test!r} is not a registered test (no #[test]-like attribute on the fn)"
    text = strip_cfg(text, True, feats, raw_text(path))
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
        spans = [without_uses(text[s:e]) for _, s, e in found]
        if not nxt_path.startswith("crates/"):
            ok = external_referenced(path, text, found, nxt)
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
    found: list[str] = []
    for cfg in feature_sets(row["features"]) or [None]:
        activate(cfg)
        local: list[str] = []
        check_config(row, kernels, local, where, cfg)
        found += local if cfg is None else [f"{e} (features {cfg[0]}:{','.join(sorted(cfg[1]))})" for e in local]
    activate(None)
    errors += dict.fromkeys(found)


def check_config(row: dict[str, str], kernels: dict[str, str], errors: list[str], where: str,
                 cfg: tuple[str, frozenset[str]] | None) -> None:
    """check_row under the active feature configuration `cfg`."""
    status = row["status"]
    refined, glue = status == "refined", status.startswith("glue:")
    test_backed = status == "trusted:program-order" or (status.startswith("trusted:") and row["test"])
    label = f"{cfg[0]}:{','.join(sorted(cfg[1]))}" if cfg else ""
    resolved = resolve_entry(row["entry"], kernels)
    if isinstance(resolved, str) and cfg:
        activate(None)
        if isinstance(resolve_entry(row["entry"], kernels), tuple):
            resolved = f"entry {row['entry']} is not compiled with features {label}"
        activate(cfg)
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
    test_path, test_name = split_item(row["test"])
    tests = [s for k, s, _ in defs(masked(test_path) or "", test_name)
             if k == "fn" and any(TEST_ATTR.match(a) for a in attrs_before(masked(test_path), s))] if test_path else []
    if cfg and tests and test_path.split("/")[1] == cfg[0]:
        if not any(available(test_path, s, True, cfg[1]) for s in tests):
            errors.append(f"{where}: test {row['test']!r} is not compiled in test builds with features {label}")
        if err := target_error(test_path, *cfg):
            errors.append(f"{where}: test {row['test']!r}: {err}")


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
