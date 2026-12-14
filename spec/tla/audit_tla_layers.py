#!/usr/bin/env python3
"""Static layer, SANY AST, and strict TLC .cfg auditor for spec/tla (Spec < Algorithm < Impl)."""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

LAYER_RANK = {"Spec": 0, "Algorithm": 1, "Impl": 2}
STDLIB_MODULES = {
    "Bags",
    "Bitwise",
    "DyadicRationals",
    "FiniteSets",
    "FiniteSetsExt",
    "Folds",
    "Functions",
    "Graphs",
    "IOUtils",
    "Integers",
    "Json",
    "Naturals",
    "NaturalsInduction",
    "Randomization",
    "RealTime",
    "Reals",
    "Relation",
    "Sequences",
    "SequencesExt",
    "SubsetValue",
    "TLC",
    "TLCExt",
    "Toolbox",
}
ALLOWED_CFG_OVERRIDES = {
    "EmptyPairs": {
        "NoEmptyPairs",
        "AsymmetricSparseEmptyPairs",
        "IdleRankEmptyPairs",
    },
}
PROTECTED_CFG_LHS = {
    "AbstractSpec",
    "Contract",
    "EventuallyAllDone",
    "Init",
    "Next",
    "Spec",
}
FORBIDDEN_CFG_DIRECTIVES = {
    "ACTION_CONSTRAINT",
    "ACTION_CONSTRAINTS",
    "ALIAS",
    "CHECK_DEADLOCK",
    "CONSTRAINT",
    "CONSTRAINTS",
    "INIT",
    "NEXT",
    "POSTCONDITION",
    "SYMMETRY",
    "VIEW",
}
ALLOWED_CFG_DIRECTIVES = {
    "CONSTANT",
    "CONSTANTS",
    "INVARIANT",
    "INVARIANTS",
    "PROPERTY",
    "PROPERTIES",
    "SPECIFICATION",
}
IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
TLA_KEYWORDS = {
    "ASSUME",
    "ASSUMPTION",
    "AXIOM",
    "BY",
    "CASE",
    "CHOOSE",
    "CONSTANT",
    "CONSTANTS",
    "COROLLARY",
    "DEF",
    "DEFINE",
    "DEFS",
    "DOMAIN",
    "ELSE",
    "ENABLED",
    "EXCEPT",
    "EXTENDS",
    "HAVE",
    "HIDE",
    "IF",
    "IN",
    "INSTANCE",
    "LAMBDA",
    "LEMMA",
    "LET",
    "LOCAL",
    "MODULE",
    "NEW",
    "OBVIOUS",
    "OMITTED",
    "ONLY",
    "OTHER",
    "PICK",
    "PROOF",
    "PROPOSITION",
    "PROVE",
    "QED",
    "RECURSIVE",
    "SF_",
    "SUBSET",
    "SUFFICES",
    "TAKE",
    "THEN",
    "THEOREM",
    "UNCHANGED",
    "UNION",
    "USE",
    "VARIABLE",
    "VARIABLES",
    "WF_",
    "WITH",
    "WITNESS",
}


def load_jar_stdlib_modules(jar_path: Path | None) -> set[str]:
    mods = set(STDLIB_MODULES)
    if jar_path is not None:
        if not jar_path.is_file():
            raise ValueError(f"tla2tools.jar does not exist: {jar_path}")
        with zipfile.ZipFile(jar_path) as zf:
            for name in zf.namelist():
                if name.endswith(".tla"):
                    mods.add(Path(name).stem)
    return mods


def sany_extract_constants_and_ops(
    root: Path, impl_path: Path, jar_path: Path
) -> tuple[set[str], set[str]]:
    """Run TLA+ SANY's own XMLExporter to extract the exact module-level
    CONSTANT declarations (`kind == 2`, declared directly in `impl_path`, not
    inherited via EXTENDS) and top-level UserDefinedOp definitions."""
    root = root.resolve()
    impl_path = impl_path.resolve()
    jar_path = jar_path.resolve()
    tmpdir = os.environ.get("TMPDIR") or tempfile.gettempdir()
    cmd = [
        "java",
        f"-Djava.io.tmpdir={tmpdir}",
        "-cp",
        str(jar_path),
        "tla2sany.xml.XMLExporter",
        "-I",
        str(root / "Spec"),
        "-I",
        str(root / "Algorithm"),
        "-I",
        str(root / "Impl"),
        "-o",
        impl_path.name,
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(impl_path.parent),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ValueError(
            f"SANY failed to parse {impl_path.relative_to(root)}:\n{proc.stderr or proc.stdout}"
        )
    xml_start = proc.stdout.find("<?xml")
    if xml_start < 0:
        xml_start = proc.stdout.find("<modules")
    if xml_start < 0:
        raise ValueError(
            f"SANY XMLExporter produced no XML for {impl_path.relative_to(root)}"
        )
    xml_root = ET.fromstring(proc.stdout[xml_start:])
    entries: dict[str, ET.Element] = {}
    for entry in xml_root.findall("./context/entry"):
        uid_el = entry.find("UID")
        if uid_el is not None and uid_el.text:
            for child in entry:
                if child.tag != "UID":
                    entries[uid_el.text.strip()] = child
                    break

    target_mod = impl_path.stem
    mod_node: ET.Element | None = None
    for el in entries.values():
        if el.tag == "ModuleNode":
            un = el.find("uniquename")
            if un is not None and un.text and un.text.strip() == target_mod:
                mod_node = el
                break
    if mod_node is None:
        raise ValueError(f"SANY XML missing ModuleNode for '{target_mod}'")

    sany_consts: set[str] = set()
    sany_ops: set[str] = set()
    for ref in mod_node.findall("OpDeclNodeRef"):
        uid_el = ref.find("UID")
        if uid_el is None or not uid_el.text:
            continue
        decl = entries.get(uid_el.text.strip())
        if decl is None:
            continue
        kind_el = decl.find("kind")
        name_el = decl.find("uniquename")
        file_el = decl.find("./location/filename")
        # SANY OpDeclNode.ConstantDeclKind == 2 (VariableDeclKind == 3).
        # Require filename == target_mod so constants inherited via EXTENDS
        # are not treated as declared in the Impl module itself.
        if (
            kind_el is not None
            and kind_el.text
            and kind_el.text.strip() == "2"
            and name_el is not None
            and name_el.text
            and file_el is not None
            and file_el.text
            and file_el.text.strip() == target_mod
        ):
            sany_consts.add(name_el.text.strip())

    for ref in mod_node.findall("UserDefinedOpKindRef"):
        uid_el = ref.find("UID")
        if uid_el is None or not uid_el.text:
            continue
        op = entries.get(uid_el.text.strip())
        if op is None:
            continue
        name_el = op.find("uniquename")
        if name_el is not None and name_el.text:
            sany_ops.add(name_el.text.strip())

    return sany_consts, sany_ops


def strip_tla_comments(text: str, path: Path) -> str:
    """Strip \\* line comments and nested (* ... *) block comments."""
    out: list[str] = []
    i = 0
    n = len(text)
    depth = 0
    in_string = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if depth > 0:
            if ch == "(" and nxt == "*":
                depth += 1
                i += 2
            elif ch == "*" and nxt == ")":
                depth -= 1
                out.append(" ")
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
        elif in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
            elif ch == '"':
                in_string = False
                i += 1
            else:
                i += 1
        else:
            if ch == '"':
                in_string = True
                out.append(ch)
                i += 1
            elif ch == "\\" and nxt == "*":
                while i < n and text[i] != "\n":
                    i += 1
            elif ch == "(" and nxt == "*":
                depth = 1
                out.append(" ")
                i += 2
            elif ch == "*" and nxt == ")":
                raise ValueError(f"{path}: unmatched '*)' comment terminator")
            else:
                out.append(ch)
                i += 1
    if depth != 0:
        raise ValueError(f"{path}: unclosed '(*' block comment")
    if in_string:
        raise ValueError(f"{path}: unclosed string literal")
    return "".join(out)


def parse_identifier_list(
    text: str, start: int, path: Path, clause: str, allow_arity: bool = False
) -> list[str]:
    """Parse a comma-separated identifier list starting at `start` (across newlines).
    When `allow_arity` is True, accepts higher-order TLA+ constant declarations
    such as `Op(_, _)`."""
    tail = text[start:]
    pos = 0
    expect_ident = True
    found: list[str] = []
    while pos < len(tail):
        ws = re.match(r"\s+", tail[pos:])
        if ws:
            pos += ws.end()
            continue
        if expect_ident:
            ident = re.match(r"[A-Za-z_][A-Za-z0-9_]*", tail[pos:])
            if not ident or ident.group(0) in TLA_KEYWORDS:
                if not found:
                    raise ValueError(f"{path}: malformed {clause} clause")
                raise ValueError(f"{path}: trailing comma in {clause} clause")
            found.append(ident.group(0))
            pos += ident.end()
            if allow_arity:
                arity = re.match(r"\s*\(\s*_(?:\s*,\s*_)*\s*\)", tail[pos:])
                if arity:
                    pos += arity.end()
            expect_ident = False
        else:
            if tail[pos] == ",":
                pos += 1
                expect_ident = True
            else:
                break
    if expect_ident:
        raise ValueError(f"{path}: incomplete {clause} clause")
    return found


def strip_balanced_let_in(text: str) -> str:
    """Mask nested `LET ... IN` blocks so local `LET` bindings never shadow
    module-level CONSTANT declarations in pure-Python parsing."""
    tokens = list(re.finditer(r"\b(?:LET|IN)\b", text))
    if not tokens:
        return text
    out: list[str] = []
    pos = 0
    depth = 0
    for m in tokens:
        word = m.group(0)
        if word == "LET":
            if depth == 0:
                out.append(text[pos : m.start()])
            depth += 1
        else:  # IN
            if depth > 0:
                depth -= 1
                if depth == 0:
                    out.append(" ")
                    pos = m.end()
    if depth == 0:
        out.append(text[pos:])
    return "".join(out)


def strip_theorem_assume_prove(text: str) -> str:
    """Mask every balanced `ASSUME ... PROVE` block (including nested ones and
    proof steps) by pairing each `PROVE` with the nearest preceding unmatched
    `ASSUME`. Standalone `ASSUME expr` statements (with no matching `PROVE`)
    remain unmasked, preserving module-level `CONSTANT` declarations after them."""
    open_assumes: list[int] = []
    spans: list[tuple[int, int]] = []
    for m in re.finditer(r"\b(?:ASSUME|PROVE)\b", text):
        if m.group(0) == "ASSUME":
            open_assumes.append(m.start())
        elif open_assumes:
            start = open_assumes.pop()
            spans.append((start, m.end()))
    if not spans:
        return text
    spans.sort()
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    out: list[str] = []
    pos = 0
    for s, e in merged:
        out.append(text[pos:s])
        out.append(" ")
        pos = e
    out.append(text[pos:])
    return "".join(out)
def parse_tla_module(
    path: Path, stdlib_modules: set[str]
) -> tuple[str, list[str], set[str], set[str], str]:
    """Return (module_name, referenced_modules, declared_constants, defined_ops, stripped_body)."""
    raw = path.read_text(encoding="utf-8")
    stripped = strip_tla_comments(raw, path)

    # Mask string literals before scanning structural tokens so strings cannot
    # mimic MODULE headers, footers, EXTENDS, INSTANCE, or CONSTANTS.
    masked = re.sub(r'"(?:\\.|[^"\\])*"', '""', stripped)

    # Match MODULE headers even when split across lines (just like SANY).
    headers = list(
        re.finditer(r"-{4,}\s*MODULE\s+([A-Za-z_][A-Za-z0-9_]*)\s*-{4,}", masked)
    )
    if not headers:
        raise ValueError(f"{path}: missing TLA+ MODULE header")
    if len(headers) > 1:
        raise ValueError(f"{path}: nested or multiple MODULE headers are not allowed")

    header = headers[0]
    mod_name = header.group(1)
    if mod_name != path.stem:
        raise ValueError(
            f"{path}: MODULE name '{mod_name}' does not match filename '{path.stem}'"
        )
    if mod_name in stdlib_modules:
        raise ValueError(
            f"{path}: local TLA+ module shadows standard library module '{mod_name}'"
        )

    # Reject any extra MODULE keyword anywhere outside the single matched header.
    outside_header = masked[: header.start()] + " " + masked[header.end() :]
    if re.search(r"\bMODULE\b", outside_header):
        raise ValueError(
            f"{path}: unexpected MODULE keyword (nested module not allowed)"
        )

    footers = list(re.finditer(r"={4,}", masked[header.end() :]))
    if not footers:
        raise ValueError(f"{path}: missing '====' module footer")
    if len(footers) > 1:
        raise ValueError(
            f"{path}: multiple '====' footers (nested module) are not allowed"
        )

    body_no_str = masked[header.end() : header.end() + footers[0].start()]

    # Scan EXTENDS and INSTANCE across the entire file after the header so
    # nothing placed after any footer token can escape detection.
    scan_text = masked[header.end() :]
    refs: list[str] = []

    for m in re.finditer(r"\bEXTENDS\b", scan_text):
        refs.extend(parse_identifier_list(scan_text, m.end(), path, "EXTENDS"))

    for m in re.finditer(r"\bINSTANCE\b", scan_text):
        tail = scan_text[m.end() :].lstrip()
        ident = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", tail)
        if not ident or ident.group(1) in TLA_KEYWORDS:
            raise ValueError(f"{path}: unsupported or malformed INSTANCE syntax")
        refs.append(ident.group(1))

    # Strip nested theorem-local `ASSUME ... PROVE` blocks (leaving standalone
    # top-level `ASSUME expr` followed by `CONSTANT ...` intact) and ignore any
    # `NEW CONSTANT` / `ASSUME CONSTANT` across newlines.
    body_no_assume = strip_theorem_assume_prove(body_no_str)
    declared_constants: set[str] = set()
    for m in re.finditer(r"\bCONSTANTS?\b", body_no_assume):
        prefix = body_no_assume[: m.start()].rstrip()
        prev_tok = re.search(r"([A-Za-z_][A-Za-z0-9_]*)$", prefix)
        if prev_tok and prev_tok.group(1) in {"NEW", "ASSUME"}:
            continue
        declared_constants.update(
            parse_identifier_list(
                body_no_assume, m.end(), path, "CONSTANT(S)", allow_arity=True
            )
        )

    # Strip nested `LET ... IN` blocks before scanning top-level operator
    # definitions so `LET P == 1 IN P` does not shadow a module CONSTANT `P`.
    body_no_let = strip_balanced_let_in(body_no_str)
    defined_ops: set[str] = set()
    for m in re.finditer(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==", body_no_let
    ):
        op_name = m.group(1)
        if op_name not in TLA_KEYWORDS:
            defined_ops.add(op_name)

    return mod_name, refs, declared_constants, defined_ops, body_no_str


def audit_positive_cfg(
    path: Path,
    rel: Path,
    target_module: str,
    declared_constants: set[str],
    defined_ops: set[str],
) -> None:
    """Strictly validate a positive Impl/*.cfg so AbstractSpec/liveness/deadlock
    and model operators cannot be bypassed via CONSTANT overrides or directives."""
    raw = path.read_text(encoding="utf-8")
    stripped = strip_tla_comments(raw, path)

    tokens = re.findall(
        r'"(?:\\.|[^"\\])*"|<-|=|\{|\}|,|[A-Za-z_][A-Za-z0-9_]*|[0-9]+|\S',
        stripped,
    )
    section: str | None = None
    specs: list[str] = []
    props: set[str] = set()
    const_tokens: list[str] = []

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in FORBIDDEN_CFG_DIRECTIVES:
            raise ValueError(
                f"TLC config {rel}: forbidden directive '{tok}' "
                f"(must not disable deadlock or restrict exploration)"
            )
        if tok in ALLOWED_CFG_DIRECTIVES:
            section = tok
            i += 1
            continue
        if section is None:
            raise ValueError(
                f"TLC config {rel}: unexpected token '{tok}' before any directive"
            )
        if section == "SPECIFICATION":
            specs.append(tok)
        elif section in {"PROPERTY", "PROPERTIES"}:
            if not IDENT_RE.match(tok):
                raise ValueError(f"TLC config {rel}: invalid property token '{tok}'")
            props.add(tok)
        elif section in {"CONSTANT", "CONSTANTS"}:
            const_tokens.append(tok)
        elif section in {"INVARIANT", "INVARIANTS"}:
            if not IDENT_RE.match(tok):
                raise ValueError(f"TLC config {rel}: invalid invariant token '{tok}'")
        i += 1

    if specs != ["Spec"]:
        raise ValueError(
            f"TLC config {rel}: expected 'SPECIFICATION Spec', found {specs!r}"
        )

    for required_prop in ("AbstractSpec", "EventuallyAllDone"):
        if required_prop not in props:
            raise ValueError(
                f"TLC config {rel} does not check {required_prop} under PROPERTIES"
            )

    # Validate CONSTANT/CONSTANTS assignments and '<-' operator overrides.
    # Every LHS MUST be an actual top-level CONSTANT of target_module and NOT a defined operator.
    j = 0
    while j < len(const_tokens):
        lhs = const_tokens[j]
        if not IDENT_RE.match(lhs):
            raise ValueError(f"TLC config {rel}: invalid CONSTANT name '{lhs}'")
        if lhs in PROTECTED_CFG_LHS:
            raise ValueError(
                f"TLC config {rel}: overriding protected symbol '{lhs}' in CONSTANTS is forbidden"
            )
        if lhs in defined_ops:
            raise ValueError(
                f"TLC config {rel}: overriding defined operator '{lhs}' of {target_module}.tla is forbidden"
            )
        if lhs not in declared_constants:
            raise ValueError(
                f"TLC config {rel}: '{lhs}' is not a declared CONSTANT of {target_module}.tla "
                f"(declared: {sorted(declared_constants)})"
            )
        if j + 2 >= len(const_tokens) or const_tokens[j + 1] not in {"=", "<-"}:
            raise ValueError(f"TLC config {rel}: malformed CONSTANT entry near '{lhs}'")
        op = const_tokens[j + 1]
        if op == "<-":
            rhs = const_tokens[j + 2]
            allowed_rhs = ALLOWED_CFG_OVERRIDES.get(lhs, set())
            if rhs not in allowed_rhs:
                raise ValueError(
                    f"TLC config {rel}: disallowed operator override '{lhs} <- {rhs}'"
                )
            j += 3
        else:
            j += 2
            if const_tokens[j] == "{":
                depth = 1
                j += 1
                while j < len(const_tokens) and depth > 0:
                    if const_tokens[j] == "{":
                        depth += 1
                    elif const_tokens[j] == "}":
                        depth -= 1
                    j += 1
                if depth != 0:
                    raise ValueError(
                        f"TLC config {rel}: unclosed '{{' in CONSTANT '{lhs}'"
                    )
            else:
                j += 1


def strip_shell_comments(text: str) -> str:
    """Strip unquoted `# ...` shell comments while preserving `#` inside single
    or double quotes (e.g. `'M#1.cfg:M.tla:C.tla'`)."""
    out: list[str] = []
    in_sq = False
    in_dq = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_sq:
            out.append(ch)
            if ch == "'":
                in_sq = False
            i += 1
        elif in_dq:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
            elif ch == '"':
                in_dq = False
                i += 1
            else:
                i += 1
        else:
            if ch == "'":
                in_sq = True
                out.append(ch)
                i += 1
            elif ch == '"':
                in_dq = True
                out.append(ch)
                i += 1
            elif ch == "#":
                while i < n and text[i] != "\n":
                    i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def discover_verify_tla_checks(root: Path) -> dict[str, str] | None:
    """In standalone CLI mode, read `checks=(...)` from `verify_tla.sh` if present
    (ignoring unquoted `#` shell comments while preserving `#` inside quotes) so
    multi-model repos never pool CONSTANTS across unrelated Impl modules."""
    script = root / "verify_tla.sh"
    if not script.is_file():
        return None
    text = strip_shell_comments(script.read_text(encoding="utf-8"))
    m = re.search(r"checks=\((.*?)\)", text, re.S)
    if not m:
        return None
    mapping: dict[str, str] = {}
    for entry in shlex.split(m.group(1)):
        parts = entry.split(":")
        if (
            len(parts) == 3
            and parts[0].endswith(".cfg")
            and parts[1].endswith(".tla")
            and parts[2].endswith(".tla")
        ):
            mapping[parts[0]] = Path(parts[1]).stem
    return mapping or None


def audit_tla_root(
    root: Path,
    cfg_to_module: dict[str, str] | None = None,
    jar_path: Path | None = None,
    use_sany: bool = True,
) -> str:
    if not root.is_dir():
        raise ValueError(f"TLA+ root does not exist: {root}")
    stdlib_modules = load_jar_stdlib_modules(jar_path)

    tla_files: list[Path] = []
    cfg_files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if "states" in rel.parts:
            continue
        if path.suffix == ".tla":
            tla_files.append(path)
        elif path.suffix == ".cfg":
            cfg_files.append(path)

    if not tla_files:
        raise ValueError(f"no .tla modules found under {root}")

    modules: dict[str, tuple[str, Path, list[str], set[str], set[str], str]] = {}
    for path in tla_files:
        rel = path.relative_to(root)
        if len(rel.parts) != 2 or rel.parts[0] not in LAYER_RANK:
            raise ValueError(f"out-of-layer TLA+ module path: {rel}")
        layer = rel.parts[0]
        mod_name, refs, declared_consts, defined_ops, body = parse_tla_module(
            path, stdlib_modules
        )
        if mod_name in modules:
            other_layer, other_path, _, _, _, _ = modules[mod_name]
            raise ValueError(
                f"duplicate TLA+ module basename '{mod_name}' across layers "
                f"({other_layer}/{other_path.name} and {layer}/{path.name})"
            )
        modules[mod_name] = (layer, path, refs, declared_consts, defined_ops, body)

    # Validate dependency edges and layer ordering (Spec < Algorithm < Impl).
    adj: dict[str, list[str]] = {}
    for mod_name, (layer, path, refs, _consts, _ops, _body) in modules.items():
        local_refs: list[str] = []
        for ref in refs:
            if ref in modules:
                local_refs.append(ref)
                ref_layer = modules[ref][0]
                if LAYER_RANK[ref_layer] > LAYER_RANK[layer]:
                    raise ValueError(
                        f"reverse TLA+ layer dependency: {layer}/{mod_name} -> {ref_layer}/{ref}"
                    )
            elif ref in stdlib_modules:
                continue
            else:
                raise ValueError(
                    f"{path.relative_to(root)}: unknown referenced module '{ref}'"
                )
        adj[mod_name] = local_refs

    # Verify transitive closure has no reverse edges or cycles.
    for start, (start_layer, _, _, _, _, _) in modules.items():
        visited: set[str] = set()
        stack: list[tuple[str, list[str]]] = [(start, [start])]
        while stack:
            cur, chain = stack.pop()
            for nxt in adj[cur]:
                if nxt == start:
                    raise ValueError(
                        f"cyclic TLA+ module dependency: {' -> '.join(chain + [nxt])}"
                    )
                nxt_layer = modules[nxt][0]
                if LAYER_RANK[nxt_layer] > LAYER_RANK[start_layer]:
                    raise ValueError(
                        f"transitive reverse TLA+ layer dependency: {' -> '.join(chain + [nxt])}"
                    )
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append((nxt, chain + [nxt]))

    # Every Impl module must instantiate at least one Spec contract and define AbstractSpec.
    impl_modules = [m for m, (l, _, _, _, _, _) in modules.items() if l == "Impl"]
    for mod_name in impl_modules:
        layer, path, refs, consts, ops, body = modules[mod_name]
        spec_refs = [r for r in adj[mod_name] if modules[r][0] == "Spec"]
        if not spec_refs:
            raise ValueError(
                f"Impl module {path.relative_to(root)} does not instantiate any Spec/ contract"
            )
        if not re.search(r"^[ \t]*AbstractSpec[ \t]*==", body, re.M):
            raise ValueError(
                f"Impl module {path.relative_to(root)} does not define AbstractSpec"
            )
        # When tla2tools.jar is supplied, use TLA+ SANY's own AST (XMLExporter)
        # for exact direct module-level CONSTANTS and top-level defined operators
        # (avoiding LET-local shadowing and inherited EXTENDS constants).
        if jar_path is not None and use_sany:
            sany_consts, sany_ops = sany_extract_constants_and_ops(root, path, jar_path)
            modules[mod_name] = (
                layer,
                path,
                refs,
                sany_consts,
                sany_ops,
                body,
            )

    # Every Spec contract must be instantiated by at least one Algorithm or Impl module.
    referenced_specs = {
        ref
        for mod_name, (layer, _, _, _, _, _) in modules.items()
        if layer != "Spec"
        for ref in adj[mod_name]
    }
    for mod_name, (layer, path, _, _, _, _) in modules.items():
        if layer == "Spec" and mod_name not in referenced_specs:
            raise ValueError(f"unused Spec contract: {path.relative_to(root)}")

    # Validate .cfg locations and strict positive-config rules.
    if not cfg_files:
        raise ValueError(f"no .cfg files found under {root}")

    effective_map = cfg_to_module
    if effective_map is None and len(impl_modules) > 1:
        effective_map = discover_verify_tla_checks(root)
        if effective_map is None:
            raise ValueError(
                "multiple Impl modules exist; pass --check cfg:module:contract or provide verify_tla.sh checks table"
            )

    for cfg in cfg_files:
        rel = cfg.relative_to(root)
        if len(rel.parts) != 2 or rel.parts[0] != "Impl":
            raise ValueError(f"out-of-layer TLC config path: {rel}")
        if effective_map is not None:
            if cfg.name not in effective_map:
                raise ValueError(f"unregistered Impl config in audit mapping: {rel}")
            target_mod = effective_map[cfg.name]
            if target_mod not in modules or modules[target_mod][0] != "Impl":
                raise ValueError(
                    f"config {rel} maps to unknown Impl module '{target_mod}'"
                )
        else:
            target_mod = impl_modules[0]
        target_consts = modules[target_mod][3]
        target_ops = modules[target_mod][4]
        audit_positive_cfg(cfg, rel, target_mod, target_consts, target_ops)

    return (
        f"TLA+ layer audit passed: {len(modules)} modules "
        f"({sum(1 for l, _, _, _, _, _ in modules.values() if l == 'Spec')} Spec, "
        f"{sum(1 for l, _, _, _, _, _ in modules.values() if l == 'Algorithm')} Algorithm, "
        f"{sum(1 for l, _, _, _, _, _ in modules.values() if l == 'Impl')} Impl) "
        f"and {len(cfg_files)} Impl configs obey Spec < Algorithm < Impl."
    )


def run_self_tests(jar_path: Path | None = None) -> None:
    """Verify audit_tla_layers.py rejects layer, comment, nesting, shadowing, and config bypasses."""

    def make_valid(base: Path) -> None:
        (base / "Spec").mkdir(parents=True)
        (base / "Algorithm").mkdir(parents=True)
        (base / "Impl").mkdir(parents=True)
        (base / "Spec" / "C.tla").write_text(
            "---- MODULE C ----\nEXTENDS Naturals\nSpec == TRUE\n====\n",
            encoding="utf-8",
        )
        (base / "Impl" / "M.tla").write_text(
            "---- MODULE M ----\n"
            "THEOREM PreThm == TRUE\n"
            "ASSUME TRUE\n"
            "CONSTANTS Unused(_), Ranks, EmptyPairs\n"
            "(* (* nested comment INSTANCE Bad *) *)\n"
            "ReviewProbe == LET Ranks == (LET Inner == 1 IN Inner) IN Ranks\n"
            "THEOREM ValidThm == ASSUME 1 = 1 PROVE 1 = 1\n"
            "ActivePairs == {}\n"
            "CInst == INSTANCE C\n"
            "AbstractSpec == CInst!Spec\n"
            "====\n",
            encoding="utf-8",
        )
        (base / "Impl" / "M.cfg").write_text(
            "SPECIFICATION Spec\n"
            "CONSTANTS\n"
            "  Ranks = {0, 1}\n"
            "  EmptyPairs <- IdleRankEmptyPairs\n"
            "PROPERTIES\n  EventuallyAllDone\n  AbstractSpec\n",
            encoding="utf-8",
        )

    def expect_fail(name: str, mutate, needle: str, cfg_map=None, use_sany: bool = False) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_valid(root)
            mutate(root)
            try:
                effective = {"M.cfg": "M"} if cfg_map is None else cfg_map
                audit_tla_root(root, effective, jar_path=jar_path, use_sany=use_sany)
            except ValueError as exc:
                if needle not in str(exc):
                    raise AssertionError(
                        f"self-test '{name}' failed with unexpected error: {exc!r} (expected {needle!r})"
                    )
                return
            raise AssertionError(f"self-test '{name}' unexpectedly passed")

    # Baseline valid case (including standalone ASSUME TRUE before CONSTANTS,
    # nested LET shadowing Ranks, nested comments, higher-order constant Unused(_),
    # and EmptyPairs override) must pass in BOTH pure-Python and SANY AST modes.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        make_valid(root)
        audit_tla_root(root, {"M.cfg": "M"}, jar_path=jar_path, use_sany=False)
        if jar_path is not None:
            audit_tla_root(root, {"M.cfg": "M"}, jar_path=jar_path, use_sany=True)

    # 1. Multiline EXTENDS reverse edge (Spec -> Impl)
    expect_fail(
        "spec_extends_impl_multiline",
        lambda r: (r / "Spec" / "C.tla").write_text(
            "---- MODULE C ----\nEXTENDS Naturals,\n  M\nSpec == TRUE\n====\n",
            encoding="utf-8",
        ),
        "reverse TLA+ layer dependency",
    )

    # 2. LOCAL INSTANCE reverse edge (Spec -> Algorithm)
    def mut_local_inst(r: Path) -> None:
        (r / "Algorithm" / "A.tla").write_text(
            "---- MODULE A ----\nEXTENDS Naturals\n====\n", encoding="utf-8"
        )
        (r / "Spec" / "C.tla").write_text(
            "---- MODULE C ----\nLOCAL INSTANCE A\nSpec == TRUE\n====\n",
            encoding="utf-8",
        )

    expect_fail(
        "spec_local_instance_algorithm", mut_local_inst, "reverse TLA+ layer dependency"
    )

    # 3. Duplicate basename across layers
    expect_fail(
        "duplicate_basename",
        lambda r: (r / "Algorithm" / "C.tla").write_text(
            "---- MODULE C ----\nEXTENDS Naturals\n====\n", encoding="utf-8"
        ),
        "duplicate TLA+ module basename",
    )

    # 4. AbstractSpec mentioned only in a comment in .cfg
    expect_fail(
        "cfg_comment_only_abstract_spec",
        lambda r: (r / "Impl" / "M.cfg").write_text(
            "SPECIFICATION Spec\n\\* PROPERTIES AbstractSpec\nPROPERTIES\n  EventuallyAllDone\n",
            encoding="utf-8",
        ),
        "does not check AbstractSpec",
    )

    # 5. Unclosed nested comment
    expect_fail(
        "unclosed_nested_comment",
        lambda r: (r / "Impl" / "M.tla").write_text(
            "---- MODULE M ----\n(* (* unclosed *)\nCInst == INSTANCE C\nAbstractSpec == CInst!Spec\n====\n",
            encoding="utf-8",
        ),
        "unclosed '(*' block comment",
    )

    # 6. Out-of-layer module
    expect_fail(
        "out_of_layer_tla",
        lambda r: (r / "Rogue.tla").write_text(
            "---- MODULE Rogue ----\n====\n", encoding="utf-8"
        ),
        "out-of-layer TLA+ module path",
    )

    # 7. Override AbstractSpec <- EventuallyAllDone in .cfg
    expect_fail(
        "cfg_override_abstract_spec",
        lambda r: (r / "Impl" / "M.cfg").write_text(
            "SPECIFICATION Spec\n"
            "CONSTANTS\n  AbstractSpec <- EventuallyAllDone\n"
            "PROPERTIES\n  EventuallyAllDone\n  AbstractSpec\n",
            encoding="utf-8",
        ),
        "overriding protected symbol 'AbstractSpec'",
    )

    # 8. Disable deadlock checking in .cfg
    expect_fail(
        "cfg_disable_deadlock",
        lambda r: (r / "Impl" / "M.cfg").write_text(
            "SPECIFICATION Spec\nCHECK_DEADLOCK FALSE\n"
            "PROPERTIES\n  EventuallyAllDone\n  AbstractSpec\n",
            encoding="utf-8",
        ),
        "forbidden directive 'CHECK_DEADLOCK'",
    )

    # 9. Missing EventuallyAllDone in .cfg
    expect_fail(
        "cfg_missing_eventually_all_done",
        lambda r: (r / "Impl" / "M.cfg").write_text(
            "SPECIFICATION Spec\nPROPERTIES\n  AbstractSpec\n",
            encoding="utf-8",
        ),
        "does not check EventuallyAllDone",
    )

    # 10. State-space restriction directive in .cfg
    expect_fail(
        "cfg_state_constraint",
        lambda r: (r / "Impl" / "M.cfg").write_text(
            "SPECIFICATION Spec\nCONSTRAINT FALSE\n"
            "PROPERTIES\n  EventuallyAllDone\n  AbstractSpec\n",
            encoding="utf-8",
        ),
        "forbidden directive 'CONSTRAINT'",
    )

    # 11. Nested submodule hiding LOCAL INSTANCE after inner ====
    expect_fail(
        "nested_module_hidden_instance",
        lambda r: (r / "Spec" / "C.tla").write_text(
            "---- MODULE C ----\n"
            "---- MODULE Inner ----\n====\n"
            "LOCAL INSTANCE M\n"
            "Spec == TRUE\n"
            "====\n",
            encoding="utf-8",
        ),
        "nested or multiple MODULE headers",
    )

    # 12. Local module shadowing Naturals
    expect_fail(
        "shadow_stdlib_module",
        lambda r: (r / "Impl" / "Naturals.tla").write_text(
            "---- MODULE Naturals ----\n"
            "CInst == INSTANCE C\nAbstractSpec == CInst!Spec\n====\n",
            encoding="utf-8",
        ),
        "shadows standard library module 'Naturals'",
    )

    # 13. Overriding a non-CONSTANT operator (ActivePairs = {}) in .cfg
    expect_fail(
        "cfg_override_non_constant_operator",
        lambda r: (r / "Impl" / "M.cfg").write_text(
            "SPECIFICATION Spec\n"
            "CONSTANTS\n  Ranks = {0, 1}\n  ActivePairs = {}\n"
            "PROPERTIES\n  EventuallyAllDone\n  AbstractSpec\n",
            encoding="utf-8",
        ),
        "overriding defined operator 'ActivePairs'",
    )

    # 14. Multiline outer MODULE header with nested submodule and trailing LOCAL INSTANCE
    def mut_multiline_nested(r: Path) -> None:
        (r / "Algorithm" / "A.tla").write_text(
            "---- MODULE A ----\nEXTENDS Naturals\n====\n", encoding="utf-8"
        )
        (r / "Spec" / "C.tla").write_text(
            "---- MODULE\n  C ----\n"
            "---- MODULE Inner ----\n====\n"
            "LOCAL INSTANCE A\n"
            "Spec == TRUE\n"
            "====\n",
            encoding="utf-8",
        )

    expect_fail(
        "multiline_outer_header_nested_module",
        mut_multiline_nested,
        "nested or multiple MODULE headers",
    )

    # 15. Local module shadowing bundled RealTime standard module
    expect_fail(
        "shadow_realtime_stdlib",
        lambda r: (r / "Impl" / "RealTime.tla").write_text(
            "---- MODULE RealTime ----\n"
            "CInst == INSTANCE C\nAbstractSpec == CInst!Spec\n====\n",
            encoding="utf-8",
        ),
        "shadows standard library module 'RealTime'",
    )

    # 16. Extra ==== footer hiding a reverse LOCAL INSTANCE
    expect_fail(
        "extra_equals_footer",
        lambda r: (r / "Spec" / "C.tla").write_text(
            "---- MODULE C ----\nSpec == TRUE\n====\nLOCAL INSTANCE M\n====\n",
            encoding="utf-8",
        ),
        "multiple '====' footers",
    )

    # 17. Theorem-local `ASSUME NEW\nCONSTANT ActivePairs PROVE TRUE` + multiline
    # `ActivePairs\n== {}` must NOT allow overriding `ActivePairs` in .cfg (tested
    # both in pure-Python mode and with SANY AST when --jar is given).
    def mut_multiline_new_constant(r: Path) -> None:
        (r / "Impl" / "M.tla").write_text(
            "---- MODULE M ----\n"
            "CONSTANTS Ranks, EmptyPairs\n"
            "THEOREM Dummy == ASSUME NEW\nCONSTANT ActivePairs PROVE TRUE\n"
            "ActivePairs\n== {}\n"
            "CInst == INSTANCE C\n"
            "AbstractSpec == CInst!Spec\n"
            "====\n",
            encoding="utf-8",
        )
        (r / "Impl" / "M.cfg").write_text(
            "SPECIFICATION Spec\n"
            "CONSTANTS\n  Ranks = {0, 1}\n  ActivePairs = {}\n"
            "PROPERTIES\n  EventuallyAllDone\n  AbstractSpec\n",
            encoding="utf-8",
        )

    expect_fail(
        "multiline_new_constant_pure_python",
        mut_multiline_new_constant,
        "overriding defined operator 'ActivePairs'",
        use_sany=False,
    )
    if jar_path is not None:
        expect_fail(
            "multiline_new_constant_sany_ast",
            mut_multiline_new_constant,
            "overriding defined operator 'ActivePairs'",
            use_sany=True,
        )

    # 18. Standalone CLI with multiple Impl modules must ignore `#` comments inside
    # `checks=(...)` and NOT pool CONSTANTS across models.
    def mut_multi_impl_commented_check(r: Path) -> None:
        (r / "Impl" / "M2.tla").write_text(
            "---- MODULE M2 ----\n"
            "CONSTANTS P\n"
            "CInst == INSTANCE C\n"
            "AbstractSpec == CInst!Spec\n"
            "====\n",
            encoding="utf-8",
        )
        (r / "Impl" / "M2.cfg").write_text(
            "SPECIFICATION Spec\n"
            "CONSTANTS\n  P = 2\n  Ranks = {0, 1}\n"
            "PROPERTIES\n  EventuallyAllDone\n  AbstractSpec\n",
            encoding="utf-8",
        )
        (r / "verify_tla.sh").write_text(
            "checks=(\n"
            "  'M.cfg:M.tla:C.tla'\n"
            "  'M2.cfg:M2.tla:C.tla'\n"
            "  # 'M2.cfg:M.tla:C.tla'\n"
            ")\n",
            encoding="utf-8",
        )

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        make_valid(root)
        mut_multi_impl_commented_check(root)
        try:
            audit_tla_root(root, cfg_to_module=None, jar_path=jar_path, use_sany=False)
        except ValueError as exc:
            if "'Ranks' is not a declared CONSTANT of M2.tla" not in str(exc):
                raise AssertionError(
                    f"self-test 'multi_impl_commented_check' failed with unexpected error: {exc!r}"
                )
        else:
            raise AssertionError(
                "self-test 'multi_impl_commented_check' unexpectedly passed"
            )

    # 19. Pure-Python mode must reject nested `ASSUME ... PROVE` and proof-step
    # `ASSUME TRUE, CONSTANT FakeP PROVE TRUE` masquerading as a module CONSTANT.
    def mut_assume_constant_no_new(r: Path) -> None:
        (r / "Impl" / "M.tla").write_text(
            "---- MODULE M ----\n"
            "CONSTANTS Ranks, EmptyPairs\n"
            "THEOREM Dummy ==\n"
            "  <1>1. ASSUME TRUE, CONSTANT FakeP PROVE TRUE\n"
            "  <1> QED\n"
            "CInst == INSTANCE C\n"
            "AbstractSpec == CInst!Spec\n"
            "====\n",
            encoding="utf-8",
        )
        (r / "Impl" / "M.cfg").write_text(
            "SPECIFICATION Spec\n"
            "CONSTANTS\n  Ranks = {0, 1}\n  FakeP = 1\n"
            "PROPERTIES\n  EventuallyAllDone\n  AbstractSpec\n",
            encoding="utf-8",
        )

    expect_fail(
        "assume_constant_no_new_pure_python",
        mut_assume_constant_no_new,
        "'FakeP' is not a declared CONSTANT of M.tla",
        use_sany=False,
    )

    # 20. SANY AST mode must reject CONSTANT inherited from Algorithm/ via EXTENDS
    # (not declared directly in the Impl module).
    if jar_path is not None:
        def mut_inherited_constant(r: Path) -> None:
            (r / "Algorithm" / "A.tla").write_text(
                "---- MODULE A ----\nCONSTANT InheritedC\n====\n", encoding="utf-8"
            )
            (r / "Impl" / "M.tla").write_text(
                "---- MODULE M ----\n"
                "EXTENDS A\n"
                "CONSTANTS Ranks, EmptyPairs\n"
                "CInst == INSTANCE C\n"
                "AbstractSpec == CInst!Spec\n"
                "====\n",
                encoding="utf-8",
            )
            (r / "Impl" / "M.cfg").write_text(
                "SPECIFICATION Spec\n"
                "CONSTANTS\n  Ranks = {0, 1}\n  InheritedC = 1\n"
                "PROPERTIES\n  EventuallyAllDone\n  AbstractSpec\n",
                encoding="utf-8",
            )

        expect_fail(
            "inherited_constant_sany_ast",
            mut_inherited_constant,
            "'InheritedC' is not a declared CONSTANT of M.tla",
            use_sany=True,
        )

    # 21. Quoted '#' and embedded opposite quotes inside verify_tla.sh checks must parse cleanly.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "verify_tla.sh").write_text(
            "checks=(\n"
            "  'M#1.cfg:M.tla:C.tla' # trailing comment\n"
            "  \"M#2.cfg:M.tla:C.tla\"\n"
            "  'M\"3.cfg:M.tla:C.tla'\n"
            ")\n",
            encoding="utf-8",
        )
        parsed = discover_verify_tla_checks(root)
        assert parsed == {
            "M#1.cfg": "M",
            "M#2.cfg": "M",
            'M"3.cfg': "M",
        }, f"unexpected checks parse: {parsed!r}"

    print(
        "TLA+ layer auditor self-tests passed (20 negative/edge cases + SANY AST check + LET/nested-comment/higher-order valid case)."
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--jar", type=Path, default=None)
    parser.add_argument(
        "--check",
        action="append",
        default=[],
        help="cfg:impl_module[:spec_contract] mapping for strict CONSTANT auditing",
    )
    args = parser.parse_args()
    if args.self_test:
        run_self_tests(jar_path=args.jar)
        return 0
    cfg_map: dict[str, str] | None = None
    if args.check:
        cfg_map = {}
        for item in args.check:
            parts = item.split(":")
            if len(parts) < 2:
                raise ValueError(f"invalid --check argument: {item}")
            cfg_map[parts[0]] = Path(parts[1]).stem
    print(audit_tla_root(Path(args.root), cfg_to_module=cfg_map, jar_path=args.jar))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        raise SystemExit(1)
