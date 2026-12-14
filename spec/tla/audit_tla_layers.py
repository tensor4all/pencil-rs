#!/usr/bin/env python3
"""Static layer and strict TLC .cfg auditor for spec/tla (Spec < Algorithm < Impl)."""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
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
        raise ValueError(f"{path}: unexpected MODULE keyword (nested module not allowed)")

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

    # Parse ONLY top-level module CONSTANT/CONSTANTS declarations (at column 0 /
    # line start, never theorem-local `NEW CONSTANT ...`), supporting arity like `Op(_)`.
    declared_constants: set[str] = set()
    for m in re.finditer(r"^[ \t]*CONSTANTS?\b", body_no_str, re.M):
        declared_constants.update(
            parse_identifier_list(
                body_no_str, m.end(), path, "CONSTANT(S)", allow_arity=True
            )
        )

    # Collect top-level operator definitions (`Name ==` or `Name(...) ==`) so
    # defined operators can never be overridden as CONSTANTS in .cfg.
    defined_ops: set[str] = set()
    for m in re.finditer(
        r"^[ \t]*(?:LOCAL[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)[ \t]*(?:\([^)]*\))?[ \t]*==",
        body_no_str,
        re.M,
    ):
        defined_ops.add(m.group(1))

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


def discover_verify_tla_checks(root: Path) -> dict[str, str] | None:
    """In standalone CLI mode, read `checks=(...)` from `verify_tla.sh` if present
    so multi-model repos never pool CONSTANTS across unrelated Impl modules."""
    script = root / "verify_tla.sh"
    if not script.is_file():
        return None
    text = script.read_text(encoding="utf-8")
    m = re.search(r"checks=\((.*?)\)", text, re.S)
    if not m:
        return None
    mapping: dict[str, str] = {}
    for entry in re.findall(r"'([^']+\.cfg:[^']+\.tla:[^']+\.tla)'", m.group(1)):
        cfg, mod, _contract = entry.split(":", 2)
        mapping[cfg] = Path(mod).stem
    return mapping or None


def audit_tla_root(
    root: Path,
    cfg_to_module: dict[str, str] | None = None,
    jar_path: Path | None = None,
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
        _layer, path, _refs, _consts, _ops, body = modules[mod_name]
        spec_refs = [r for r in adj[mod_name] if modules[r][0] == "Spec"]
        if not spec_refs:
            raise ValueError(
                f"Impl module {path.relative_to(root)} does not instantiate any Spec/ contract"
            )
        if not re.search(r"^[ \t]*AbstractSpec[ \t]*==", body, re.M):
            raise ValueError(
                f"Impl module {path.relative_to(root)} does not define AbstractSpec"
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
            "CONSTANTS Unused(_), Ranks, EmptyPairs\n"
            "(* (* nested comment INSTANCE Bad *) *)\n"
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

    def expect_fail(name: str, mutate, needle: str, cfg_map=None) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_valid(root)
            mutate(root)
            try:
                effective = {"M.cfg": "M"} if cfg_map is None else cfg_map
                audit_tla_root(root, effective, jar_path=jar_path)
            except ValueError as exc:
                if needle not in str(exc):
                    raise AssertionError(
                        f"self-test '{name}' failed with unexpected error: {exc!r} (expected {needle!r})"
                    )
                return
            raise AssertionError(f"self-test '{name}' unexpectedly passed")

    # Baseline valid case (including nested comments, higher-order constant Unused(_), and EmptyPairs override) must pass.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        make_valid(root)
        audit_tla_root(root, {"M.cfg": "M"}, jar_path=jar_path)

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

    # 17. Theorem-local `ASSUME NEW CONSTANT ActivePairs PROVE TRUE` must NOT
    # allow overriding defined operator `ActivePairs` in .cfg.
    def mut_new_constant_assume(r: Path) -> None:
        (r / "Impl" / "M.tla").write_text(
            "---- MODULE M ----\n"
            "CONSTANTS Ranks, EmptyPairs\n"
            "THEOREM Dummy == ASSUME NEW CONSTANT ActivePairs PROVE TRUE\n"
            "ActivePairs == {}\n"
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
        "new_constant_assume_cannot_override_operator",
        mut_new_constant_assume,
        "overriding defined operator 'ActivePairs'",
    )

    # 18. Standalone CLI with multiple Impl modules must NOT pool CONSTANTS across models.
    def mut_multi_impl_cross_const(r: Path) -> None:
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
            "checks=(\n  'M.cfg:M.tla:C.tla'\n  'M2.cfg:M2.tla:C.tla'\n)\n",
            encoding="utf-8",
        )

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        make_valid(root)
        mut_multi_impl_cross_const(root)
        try:
            audit_tla_root(root, cfg_to_module=None, jar_path=jar_path)
        except ValueError as exc:
            if "'Ranks' is not a declared CONSTANT of M2.tla" not in str(exc):
                raise AssertionError(
                    f"self-test 'multi_impl_cross_const' failed with unexpected error: {exc!r}"
                )
        else:
            raise AssertionError("self-test 'multi_impl_cross_const' unexpectedly passed")

    print(
        "TLA+ layer auditor self-tests passed (18 negative cases + nested-comment & higher-order constant valid case)."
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
