#!/usr/bin/env python3
"""Static layer and config auditor for spec/tla (Spec < Algorithm < Impl)."""

from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

LAYER_RANK = {"Spec": 0, "Algorithm": 1, "Impl": 2}
STDLIB_MODULES = {
    "Bags",
    "Bitwise",
    "FiniteSets",
    "FiniteSetsExt",
    "Functions",
    "Graphs",
    "Integers",
    "Naturals",
    "Randomization",
    "Reals",
    "Relation",
    "Sequences",
    "SequencesExt",
    "TLC",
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


def parse_tla_module(path: Path) -> tuple[str, list[str], str]:
    """Return (module_name, referenced_modules, stripped_body)."""
    raw = path.read_text(encoding="utf-8")
    stripped = strip_tla_comments(raw, path)

    header = re.search(
        r"^[ \t]*-{4,}[ \t]*MODULE[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*-{4,}[ \t]*$",
        stripped,
        re.M,
    )
    if not header:
        raise ValueError(f"{path}: missing TLA+ MODULE header")
    mod_name = header.group(1)
    if mod_name != path.stem:
        raise ValueError(f"{path}: MODULE name '{mod_name}' does not match filename '{path.stem}'")

    footer = re.search(r"^[ \t]*={4,}[ \t]*$", stripped[header.end() :], re.M)
    if not footer:
        raise ValueError(f"{path}: missing '====' module footer")
    body = stripped[header.end() : header.end() + footer.start()]

    # Reject string literals before scanning for EXTENDS / INSTANCE so strings
    # cannot trigger false positives or hide syntax.
    body_no_str = re.sub(r'"(?:\\.|[^"\\])*"', '""', body)

    refs: list[str] = []

    # Parse multiline EXTENDS clauses: EXTENDS M1, M2, ...
    for m in re.finditer(r"\bEXTENDS\b", body_no_str):
        tail = body_no_str[m.end() :]
        pos = 0
        expect_ident = True
        found_any = False
        while pos < len(tail):
            ws = re.match(r"\s+", tail[pos:])
            if ws:
                pos += ws.end()
                continue
            if expect_ident:
                ident = re.match(r"[A-Za-z_][A-Za-z0-9_]*", tail[pos:])
                if not ident or ident.group(0) in TLA_KEYWORDS:
                    if not found_any:
                        raise ValueError(f"{path}: malformed EXTENDS clause")
                    raise ValueError(f"{path}: trailing comma in EXTENDS clause")
                refs.append(ident.group(0))
                found_any = True
                pos += ident.end()
                expect_ident = False
            else:
                if tail[pos] == ",":
                    pos += 1
                    expect_ident = True
                else:
                    break
        if expect_ident:
            raise ValueError(f"{path}: incomplete EXTENDS clause")

    # Parse every INSTANCE (including LOCAL INSTANCE and named M == INSTANCE ...).
    for m in re.finditer(r"\bINSTANCE\b", body_no_str):
        tail = body_no_str[m.end() :].lstrip()
        ident = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", tail)
        if not ident or ident.group(1) in TLA_KEYWORDS:
            raise ValueError(f"{path}: unsupported or malformed INSTANCE syntax")
        refs.append(ident.group(1))

    return mod_name, refs, body_no_str


def parse_cfg_properties(path: Path) -> set[str]:
    """Extract property names declared under PROPERTY / PROPERTIES in a TLC .cfg."""
    raw = path.read_text(encoding="utf-8")
    stripped = strip_tla_comments(raw, path)
    cfg_keywords = {
        "SPECIFICATION",
        "INIT",
        "NEXT",
        "CONSTANT",
        "CONSTANTS",
        "INVARIANT",
        "INVARIANTS",
        "PROPERTY",
        "PROPERTIES",
        "SYMMETRY",
        "CONSTRAINT",
        "CONSTRAINTS",
        "ACTION_CONSTRAINT",
        "ACTION_CONSTRAINTS",
        "VIEW",
        "ALIAS",
        "POSTCONDITION",
        "CHECK_DEADLOCK",
    }
    props: set[str] = set()
    in_props = False
    for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|<-|=", stripped):
        if tok in cfg_keywords:
            in_props = tok in {"PROPERTY", "PROPERTIES"}
            continue
        if in_props:
            if IDENT_RE.match(tok):
                props.add(tok)
    return props


def audit_tla_root(root: Path) -> str:
    if not root.is_dir():
        raise ValueError(f"TLA+ root does not exist: {root}")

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

    modules: dict[str, tuple[str, Path, list[str], str]] = {}
    for path in tla_files:
        rel = path.relative_to(root)
        if len(rel.parts) != 2 or rel.parts[0] not in LAYER_RANK:
            raise ValueError(f"out-of-layer TLA+ module path: {rel}")
        layer = rel.parts[0]
        mod_name, refs, body = parse_tla_module(path)
        if mod_name in modules:
            other_layer, other_path, _, _ = modules[mod_name]
            raise ValueError(
                f"duplicate TLA+ module basename '{mod_name}' across layers "
                f"({other_layer}/{other_path.name} and {layer}/{path.name})"
            )
        modules[mod_name] = (layer, path, refs, body)

    # Validate dependency edges and layer ordering (Spec < Algorithm < Impl).
    adj: dict[str, list[str]] = {}
    for mod_name, (layer, path, refs, _body) in modules.items():
        local_refs: list[str] = []
        for ref in refs:
            if ref in STDLIB_MODULES:
                continue
            if ref not in modules:
                raise ValueError(f"{path.relative_to(root)}: unknown referenced module '{ref}'")
            local_refs.append(ref)
            ref_layer = modules[ref][0]
            if LAYER_RANK[ref_layer] > LAYER_RANK[layer]:
                raise ValueError(
                    f"reverse TLA+ layer dependency: {layer}/{mod_name} -> {ref_layer}/{ref}"
                )
        adj[mod_name] = local_refs

    # Also verify transitive closure has no reverse edges or cycles.
    for start, (start_layer, _, _, _) in modules.items():
        visited: set[str] = set()
        stack: list[tuple[str, list[str]]] = [(start, [start])]
        while stack:
            cur, chain = stack.pop()
            for nxt in adj[cur]:
                if nxt == start:
                    raise ValueError(f"cyclic TLA+ module dependency: {' -> '.join(chain + [nxt])}")
                nxt_layer = modules[nxt][0]
                if LAYER_RANK[nxt_layer] > LAYER_RANK[start_layer]:
                    raise ValueError(
                        f"transitive reverse TLA+ layer dependency: {' -> '.join(chain + [nxt])}"
                    )
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append((nxt, chain + [nxt]))

    # Every Impl module must instantiate at least one Spec contract and define AbstractSpec.
    for mod_name, (layer, path, _refs, body) in modules.items():
        if layer == "Impl":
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
        ref for mod_name, (layer, _, _, _) in modules.items() if layer != "Spec" for ref in adj[mod_name]
    }
    for mod_name, (layer, path, _, _) in modules.items():
        if layer == "Spec" and mod_name not in referenced_specs:
            raise ValueError(f"unused Spec contract: {path.relative_to(root)}")

    # Validate .cfg locations and AbstractSpec property requirement.
    if not cfg_files:
        raise ValueError(f"no .cfg files found under {root}")
    for cfg in cfg_files:
        rel = cfg.relative_to(root)
        if len(rel.parts) != 2 or rel.parts[0] != "Impl":
            raise ValueError(f"out-of-layer TLC config path: {rel}")
        props = parse_cfg_properties(cfg)
        if "AbstractSpec" not in props:
            raise ValueError(f"TLC config {rel} does not check AbstractSpec under PROPERTIES")

    return (
        f"TLA+ layer audit passed: {len(modules)} modules "
        f"({sum(1 for l, _, _, _ in modules.values() if l == 'Spec')} Spec, "
        f"{sum(1 for l, _, _, _ in modules.values() if l == 'Algorithm')} Algorithm, "
        f"{sum(1 for l, _, _, _ in modules.values() if l == 'Impl')} Impl) "
        f"and {len(cfg_files)} Impl configs obey Spec < Algorithm < Impl."
    )


def run_self_tests() -> None:
    """Verify audit_tla_layers.py rejects layer, comment, duplicate, and config defects."""

    def make_valid(base: Path) -> None:
        (base / "Spec").mkdir(parents=True)
        (base / "Algorithm").mkdir(parents=True)
        (base / "Impl").mkdir(parents=True)
        (base / "Spec" / "C.tla").write_text(
            "---- MODULE C ----\nEXTENDS Naturals\nSpec == TRUE\n====\n", encoding="utf-8"
        )
        (base / "Impl" / "M.tla").write_text(
            "---- MODULE M ----\n"
            "(* (* nested comment INSTANCE Bad *) *)\n"
            "CInst == INSTANCE C\n"
            "AbstractSpec == CInst!Spec\n"
            "====\n",
            encoding="utf-8",
        )
        (base / "Impl" / "M.cfg").write_text(
            "SPECIFICATION Spec\nPROPERTIES\n  AbstractSpec\n", encoding="utf-8"
        )

    def expect_fail(name: str, mutate, needle: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_valid(root)
            mutate(root)
            try:
                audit_tla_root(root)
            except ValueError as exc:
                if needle not in str(exc):
                    raise AssertionError(
                        f"self-test '{name}' failed with unexpected error: {exc!r} (expected {needle!r})"
                    )
                return
            raise AssertionError(f"self-test '{name}' unexpectedly passed")

    # Baseline valid case (including nested comments) must pass.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        make_valid(root)
        audit_tla_root(root)

    # 1. Multiline EXTENDS reverse edge (Spec -> Impl)
    expect_fail(
        "spec_extends_impl_multiline",
        lambda r: (r / "Spec" / "C.tla").write_text(
            "---- MODULE C ----\nEXTENDS Naturals,\n  M\nSpec == TRUE\n====\n", encoding="utf-8"
        ),
        "reverse TLA+ layer dependency",
    )

    # 2. LOCAL INSTANCE reverse edge (Spec -> Algorithm)
    def mut_local_inst(r: Path) -> None:
        (r / "Algorithm" / "A.tla").write_text(
            "---- MODULE A ----\nEXTENDS Naturals\n====\n", encoding="utf-8"
        )
        (r / "Spec" / "C.tla").write_text(
            "---- MODULE C ----\nLOCAL INSTANCE A\nSpec == TRUE\n====\n", encoding="utf-8"
        )

    expect_fail("spec_local_instance_algorithm", mut_local_inst, "reverse TLA+ layer dependency")

    # 3. Duplicate basename across layers
    expect_fail(
        "duplicate_basename",
        lambda r: (r / "Algorithm" / "C.tla").write_text(
            "---- MODULE C ----\nEXTENDS Naturals\n====\n", encoding="utf-8"
        ),
        "duplicate TLA+ module basename",
    )

    # 4. AbstractSpec mentioned only in a comment in .cfg must be rejected
    expect_fail(
        "cfg_comment_only_abstract_spec",
        lambda r: (r / "Impl" / "M.cfg").write_text(
            "SPECIFICATION Spec\n\\* PROPERTIES AbstractSpec\nINVARIANT TypeOK\n",
            encoding="utf-8",
        ),
        "does not check AbstractSpec",
    )

    # 5. Unclosed nested comment must be rejected
    expect_fail(
        "unclosed_nested_comment",
        lambda r: (r / "Impl" / "M.tla").write_text(
            "---- MODULE M ----\n(* (* unclosed *)\nCInst == INSTANCE C\nAbstractSpec == CInst!Spec\n====\n",
            encoding="utf-8",
        ),
        "unclosed '(*' block comment",
    )

    # 6. Out-of-layer module must be rejected
    expect_fail(
        "out_of_layer_tla",
        lambda r: (r / "Rogue.tla").write_text(
            "---- MODULE Rogue ----\n====\n", encoding="utf-8"
        ),
        "out-of-layer TLA+ module path",
    )

    print("TLA+ layer auditor self-tests passed (6 negative cases + nested-comment valid case).")


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        run_self_tests()
        return 0
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    print(audit_tla_root(root))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        raise SystemExit(1)
