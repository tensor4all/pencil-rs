#!/usr/bin/env python3
"""Static layer and strict TLC .cfg auditor for spec/tla (Spec < Algorithm < Impl)."""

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

    # Mask string literals before scanning structural tokens so strings cannot
    # mimic MODULE headers, footers, EXTENDS, or INSTANCE.
    masked = re.sub(r'"(?:\\.|[^"\\])*"', '""', stripped)

    headers = list(
        re.finditer(
            r"^[ \t]*-{4,}[ \t]*MODULE[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*-{4,}[ \t]*$",
            masked,
            re.M,
        )
    )
    if not headers:
        raise ValueError(f"{path}: missing TLA+ MODULE header")
    if len(headers) > 1:
        raise ValueError(f"{path}: nested or multiple MODULE headers are not allowed")

    header = headers[0]
    mod_name = header.group(1)
    if mod_name != path.stem:
        raise ValueError(f"{path}: MODULE name '{mod_name}' does not match filename '{path.stem}'")
    if mod_name in STDLIB_MODULES:
        raise ValueError(f"{path}: local TLA+ module shadows standard library module '{mod_name}'")

    footers = list(re.finditer(r"^[ \t]*={4,}[ \t]*$", masked[header.end() :], re.M))
    if not footers:
        raise ValueError(f"{path}: missing '====' module footer")
    if len(footers) > 1:
        raise ValueError(f"{path}: multiple '====' footers (nested module) are not allowed")

    body_no_str = masked[header.end() : header.end() + footers[0].start()]

    # Reject stray MODULE keyword inside body (e.g. inline nested module syntax).
    if re.search(r"\bMODULE\b", body_no_str):
        raise ValueError(f"{path}: unexpected MODULE keyword inside module body")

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


def audit_positive_cfg(path: Path, rel: Path) -> None:
    """Strictly validate a positive Impl/*.cfg so AbstractSpec/liveness/deadlock
    cannot be bypassed via operator overrides or TLC directives."""
    raw = path.read_text(encoding="utf-8")
    stripped = strip_tla_comments(raw, path)
    all_directives = ALLOWED_CFG_DIRECTIVES | FORBIDDEN_CFG_DIRECTIVES

    # Tokenize directives, identifiers, strings, numbers, braces, commas, '=', '<-'.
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
                f"TLC config {rel}: forbidden directive '{tok}' (must not disable deadlock or restrict exploration)"
            )
        if tok in ALLOWED_CFG_DIRECTIVES:
            section = tok
            i += 1
            continue
        if section is None:
            raise ValueError(f"TLC config {rel}: unexpected token '{tok}' before any directive")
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
        raise ValueError(f"TLC config {rel}: expected 'SPECIFICATION Spec', found {specs!r}")

    for required_prop in ("AbstractSpec", "EventuallyAllDone"):
        if required_prop not in props:
            raise ValueError(
                f"TLC config {rel} does not check {required_prop} under PROPERTIES"
            )

    # Validate CONSTANT/CONSTANTS assignments and '<-' operator overrides.
    j = 0
    while j < len(const_tokens):
        lhs = const_tokens[j]
        if not IDENT_RE.match(lhs):
            raise ValueError(f"TLC config {rel}: invalid CONSTANT name '{lhs}'")
        if lhs in PROTECTED_CFG_LHS:
            raise ValueError(
                f"TLC config {rel}: overriding protected symbol '{lhs}' in CONSTANTS is forbidden"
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
            # Parse RHS value: literal or brace-enclosed set of literals.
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
                    raise ValueError(f"TLC config {rel}: unclosed '{{' in CONSTANT '{lhs}'")
            else:
                j += 1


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
            if ref in modules:
                local_refs.append(ref)
                ref_layer = modules[ref][0]
                if LAYER_RANK[ref_layer] > LAYER_RANK[layer]:
                    raise ValueError(
                        f"reverse TLA+ layer dependency: {layer}/{mod_name} -> {ref_layer}/{ref}"
                    )
            elif ref in STDLIB_MODULES:
                continue
            else:
                raise ValueError(f"{path.relative_to(root)}: unknown referenced module '{ref}'")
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

    # Validate .cfg locations and strict positive-config rules.
    if not cfg_files:
        raise ValueError(f"no .cfg files found under {root}")
    for cfg in cfg_files:
        rel = cfg.relative_to(root)
        if len(rel.parts) != 2 or rel.parts[0] != "Impl":
            raise ValueError(f"out-of-layer TLC config path: {rel}")
        audit_positive_cfg(cfg, rel)

    return (
        f"TLA+ layer audit passed: {len(modules)} modules "
        f"({sum(1 for l, _, _, _ in modules.values() if l == 'Spec')} Spec, "
        f"{sum(1 for l, _, _, _ in modules.values() if l == 'Algorithm')} Algorithm, "
        f"{sum(1 for l, _, _, _ in modules.values() if l == 'Impl')} Impl) "
        f"and {len(cfg_files)} Impl configs obey Spec < Algorithm < Impl."
    )


def run_self_tests() -> None:
    """Verify audit_tla_layers.py rejects layer, comment, nesting, shadowing, and config bypasses."""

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
            "SPECIFICATION Spec\n"
            "CONSTANTS\n  EmptyPairs <- IdleRankEmptyPairs\n"
            "PROPERTIES\n  EventuallyAllDone\n  AbstractSpec\n",
            encoding="utf-8",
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

    # Baseline valid case (including nested comments and allowed EmptyPairs override) must pass.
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

    # 12. Local module shadowing standard library module
    expect_fail(
        "shadow_stdlib_module",
        lambda r: (r / "Impl" / "Naturals.tla").write_text(
            "---- MODULE Naturals ----\n"
            "CInst == INSTANCE C\nAbstractSpec == CInst!Spec\n====\n",
            encoding="utf-8",
        ),
        "shadows standard library module 'Naturals'",
    )

    print("TLA+ layer auditor self-tests passed (12 negative cases + nested-comment valid case).")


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
