#!/usr/bin/env python3
"""Git and text checks of the implementation coverage ledger impl_coverage.tsv (#445 section 4).

  citations                         the Rust items cited by the ledger exist
  ratchet [--base REV] [--touched]  no unapproved regression against a base revision

`citations` finds stale citations by text search; it does not resolve names. Two other checks carry
the weight: rustc's `dead_code` lint (clippy with `-D warnings` in ci.yml) rejects a kernel that only
tests call, so `citations` rejects attributes and re-exports that would silence it; and impl_coverage_audit.sh
checks each kernel's Lean constant. Review and the PR's mutation runs decide whether a chain and a
test exercise the entry.

`ratchet` compares spec/impl_coverage{,_pairs,_finals,_changes}.tsv in the working tree with the same
files at <base>. Every regression needs a line in spec/impl_coverage_changes.tsv that is added
by this change (the full line is absent at <base>; duplicate lines are rejected) with the same key
and `change` and a non-empty `reason` and `pr`. Cells must not carry surrounding whitespace. Without
--touched it checks, then lists the checked rows whose dependencies changed (section 4.3) or that are new or changed
their status, features, chain, test, kernels or glue_item; --touched only lists them.

<base>: --base; else on pull requests the merge base with origin/$GITHUB_BASE_REF; else on
pushes to a feature branch ($GITHUB_REF other than refs/heads/dev and refs/heads/main) the merge
base with origin/dev, since force pushes rewrite `before`; else on pushes $GITHUB_EVENT_BEFORE
(all zeros: merge base with origin/dev); else the merge base with origin/dev.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections import Counter
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEDGER = "spec/impl_coverage.tsv"
PAIRS = "spec/impl_coverage_pairs.tsv"
FINALS = "spec/impl_coverage_finals.tsv"
CHANGES = "spec/impl_coverage_changes.tsv"
COLUMNS = {
    LEDGER: "decl class status entry observation domain kernels chain features final support "
    "hypotheses premises test glue_item target note".split(),
    PAIRS: ["decl", "entry", "domain"],
    FINALS: ["final", "type"],
    CHANGES: ["decl", "entry", "observation", "domain", "change", "reason", "pr"],
}
CHANGE_KINDS = {"removed", "narrowed", "downgraded", "reclassified", "entry-changed", "test-changed",
                "statement-changed", "pair-removed"}
PROTECTED_REFS = {"refs/heads/dev", "refs/heads/main"}


def fail(msg: str) -> SystemExit:
    return SystemExit(f"error: {msg}")


def parse(text: str, name: str) -> list[dict[str, str]]:
    """Rows of a ledger-format TSV: `#` comments, one header line, missing trailing fields empty.
    Every cell must equal its whitespace-stripped form, so all audits read the same values."""
    header = COLUMNS[name]
    lines = [line for line in text.split("\n") if line and not line.startswith("#")]
    if not lines or lines[0].split("\t") != header:
        raise fail(f"{name}: header must be {chr(9).join(header)!r}")
    rows = []
    for line in lines[1:]:
        cols = line.split("\t")
        if len(cols) > len(header):
            raise fail(f"{name}: too many columns in {line!r}")
        if any(c != c.strip() for c in cols):
            raise fail(f"{name}: a cell has surrounding whitespace in {line!r}")
        rows.append(dict(zip(header, cols + [""] * (len(header) - len(cols)))))
    return rows


def key(row: dict[str, str]) -> tuple[str, str, str, str]:
    return row["decl"], row["entry"], row["observation"], row["domain"]


def ledger_by_key(rows: list[dict[str, str]], name: str = LEDGER) -> dict[tuple, dict[str, str]]:
    out = {}
    for row in rows:
        if key(row) in out:
            raise fail(f"{name}: duplicate key {key(row)}")
        out[key(row)] = row
    return out


def read_worktree(name: str) -> list[dict[str, str]]:
    path = ROOT / name
    if not path.is_file():
        raise fail(f"missing {name}")
    return parse(path.read_bytes().decode("utf-8"), name)


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    if check and proc.returncode:
        raise fail(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc


def merge_base(ref: str) -> str:
    return git("merge-base", "HEAD", ref).stdout.strip()


def base_rev(explicit: str | None) -> str:
    env = os.environ
    if explicit:
        rev = explicit
    elif env.get("GITHUB_BASE_REF"):
        rev = merge_base(f"origin/{env['GITHUB_BASE_REF']}")
    elif env.get("GITHUB_REF") and env["GITHUB_REF"] not in PROTECTED_REFS:
        rev = merge_base("origin/dev")  # feature branch: force pushes rewrite `before`
    elif env.get("GITHUB_EVENT_BEFORE"):
        before = env["GITHUB_EVENT_BEFORE"]
        rev = merge_base("origin/dev") if set(before) == {"0"} else before
    else:
        rev = merge_base("origin/dev")
    proc = git("rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}", check=False)
    if proc.returncode:
        raise fail(f"base {rev} is missing from history (the job needs fetch-depth: 0)")
    return proc.stdout.strip()


def at_base(base: str, name: str) -> str | None:
    if git("cat-file", "-e", f"{base}:{name}", check=False).returncode:
        return None
    return git("show", f"{base}:{name}").stdout


def base_tables(base: str) -> dict[str, list[dict[str, str]]]:
    texts = {name: at_base(base, name) for name in COLUMNS}
    if all(text is None for text in texts.values()):
        return {name: [] for name in COLUMNS}  # a base older than the ledger: empty baseline
    if missing := [name for name, text in texts.items() if text is None]:
        raise fail(f"base {base} has a ledger but no {', '.join(missing)}")
    return {name: parse(text, name) for name, text in texts.items()}


def transition(k: tuple, b: dict[str, str], h: dict[str, str], old_finals: dict[str, str],
               new_finals: dict[str, str]) -> list[tuple]:
    """Regressions from base row `b` to its replacement `h`, reported at key `k`."""
    found = []
    bs, hs = b["status"], h["status"]
    if b["class"] != "vocab" and h["class"] != b["class"]:
        found.append((*k, "reclassified", f"class {b['class']} -> {h['class']}"))
    if bs == "refined" or bs.startswith("glue:"):
        if hs != bs:
            found.append((*k, "downgraded", f"{bs} -> {hs}"))
    elif bs.startswith("trusted:"):
        if h["class"] == "vocab" or hs == "pending":
            found.append((*k, "downgraded", f"{bs} -> {h['class']} {hs}"))
    elif b["class"] in ("rust", "proto") and (h["class"] == "vocab" or hs.startswith("trusted:")):
        found.append((*k, "downgraded", f"{b['class']} {bs} -> {h['class']} {hs}"))
    if b["test"] and h["test"] != b["test"]:
        found.append((*k, "test-changed", f"test {b['test']!r} -> {h['test']!r}"))
    if b["final"]:
        if not h["final"]:
            found.append((*k, "statement-changed", f"final {b['final']} cleared"))
        else:
            missing = "<not in finals snapshot: {}>"
            before = old_finals.get(b["final"], missing.format(b["final"]))
            after = new_finals.get(h["final"], missing.format(h["final"]))
            changed = [f for f in ("premises", "hypotheses", "kernels", "glue_item") if b[f] != h[f]]
            if before != after:
                changed.append("final type")
            if changed:
                found.append((*k, "statement-changed", ", ".join(changed) + " changed"))
    return found


def regressions(old: dict[str, list], new: dict[str, list]) -> list[tuple]:
    """(decl, entry, observation, domain, change, detail); observation None matches any."""
    found = []
    old_rows, new_rows = ledger_by_key(old[LEDGER]), ledger_by_key(new[LEDGER])
    old_finals = {r["final"]: r["type"] for r in old[FINALS]}
    new_finals = {r["final"]: r["type"] for r in new[FINALS]}
    old_entries = {k[0:2] for k in old_rows}
    for k, b in old_rows.items():
        h = new_rows.get(k)
        decl, entry, obs, domain = k
        if h is None:
            same_target = [n for n in new_rows
                           if n[0] == decl and n[2:] == (obs, domain) and n[1] != entry and n not in old_rows]
            if any(n[:3] == (decl, entry, obs) for n in new_rows):
                found.append((*k, "narrowed", "domain no longer present for this entry/observation"))
            elif entry == "-" and same_target:
                # Determining the entry is free; everything else is compared with each replacement.
                for n in same_target:
                    found += transition(n, b, new_rows[n], old_finals, new_finals)
            elif any((n[0], n[1]) not in old_entries for n in same_target):
                found.append((*k, "entry-changed", "row moved to a new entry"))
                # The entry-changed line authorizes the move only; compare the moved row too.
                for n in same_target:
                    if (n[0], n[1]) not in old_entries:
                        found += transition(n, b, new_rows[n], old_finals, new_finals)
            else:
                found.append((*k, "removed", "key removed"))
            continue
        found += transition(k, b, h, old_finals, new_finals)
    new_pairs = {key3(r) for r in new[PAIRS]}
    for r in old[PAIRS]:
        if key3(r) not in new_pairs:
            found.append((r["decl"], r["entry"], None, r["domain"], "pair-removed", "pair designation removed"))
    return found


def key3(row: dict[str, str]) -> tuple[str, str, str]:
    return row["decl"], row["entry"], row["domain"]


def added_changes(old: dict[str, list], new: dict[str, list]) -> set[tuple]:
    def line(r: dict[str, str]) -> tuple:
        return (*key(r), r["change"], r["reason"], r["pr"])

    lines = Counter(map(line, new[CHANGES]))
    if dup := [r for r, n in lines.items() if n > 1]:
        raise fail(f"{CHANGES}: duplicate change line {dup[0]} (an old approval does not authorize a new change)")
    added = set(lines) - set(map(line, old[CHANGES]))
    for r in added:
        if r[4] not in CHANGE_KINDS or not r[5] or not r[6]:
            raise fail(f"{CHANGES}: bad change line {r} (change in {sorted(CHANGE_KINDS)}, reason and pr non-empty)")
    return {r[:5] for r in added}


def unauthorized(old: dict[str, list], new: dict[str, list]) -> list[tuple]:
    added = added_changes(old, new)
    any_obs = {(d, e, dom, c) for d, e, _, dom, c in added}
    return [r for r in regressions(old, new)
            if (r[:5] not in added if r[2] is not None else (r[0], r[1], r[3], r[4]) not in any_obs)]


# --touched (section 4.3): rows whose dependencies changed against the base.

def hop_file(hop: str) -> str:
    return hop.strip().split("::", 1)[0]


def chain_hops(chain: str) -> list[list[str]]:
    return [[h.strip() for h in c.split("->")] for c in chain.split(";") if c.strip()]


def crate_of(path: str) -> str | None:
    parts = path.split("/")
    return parts[1] if len(parts) > 2 and parts[0] == "crates" else None


def entry_files(entry: str) -> set[str]:
    # shortcut: textual `fn <last>` match over the crate's src; over-inclusion only lists more rows.
    segs = entry.split("::")
    src = ROOT / "crates" / segs[0].replace("_", "-") / "src"
    if len(segs) < 2 or not src.is_dir():
        return set()
    pattern = re.compile(rf"\b(?:fn|const)\s+{re.escape(segs[-1])}\b")
    return {p.relative_to(ROOT).as_posix() for p in src.rglob("*.rs")
            if pattern.search(p.read_text(encoding="utf-8", errors="replace"))}


def is_checked(row: dict[str, str]) -> bool:
    s = row["status"]
    return s == "refined" or s.startswith("glue:") or s == "trusted:program-order" or (
        s.startswith("trusted:") and bool(row["test"]))  # test-backed trusted rows


@cache
def macro_fns(rel: str) -> set[str]:
    """Names of the fns written in `macro_rules!` bodies of file `rel`: up to the closing brace at the
    macro's indentation (rustfmt layout), or on one line."""
    path = ROOT / rel
    text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    return {name for m in re.finditer(r"(?ms)^( *)macro_rules! \w+ \{(?:$.*?^\1\}|[^\n]+)", text)
            for name in re.findall(r"\bfn\s+(\w+)", m.group())}


def dependencies(row: dict[str, str]) -> set[str]:
    hops = [h for c in chain_hops(row["chain"]) for h in c]
    files = {hop_file(h) for h in hops}
    # An item a macro generates also depends on its invocations.
    # shortcut: every Rust source of the crate, rather than the invocation files.
    named = [(hop_file(h), h.split("::")[-1]) for h in hops + [row["glue_item"].partition("=")[0]] if h]
    named += [(f, row["entry"].split("::")[-1]) for f in entry_files(row["entry"])]
    for crate in {crate_of(rel) for rel, name in named if name in macro_fns(rel)} - {None}:
        files |= {p.relative_to(ROOT).as_posix() for p in (ROOT / "crates" / crate / "src").rglob("*.rs")}
    if row["test"]:
        files.add(row["test"].split("::", 1)[0])
    kernel_less = row["status"].startswith(("glue:", "trusted:"))
    if kernel_less:
        files |= entry_files(row["entry"])
        if row["glue_item"]:
            files.add(row["glue_item"].split("::", 1)[0])
    if kernel_less or row["test"]:
        files.add("Cargo.lock")
    crates = {c for c in map(crate_of, files) if c}
    crates.add(row["entry"].split("::", 1)[0].replace("_", "-"))
    crates |= {f.split(":", 1)[0] for f in row["features"].split() if f != "-"}
    files.add("Cargo.toml")
    for c in crates:
        if (ROOT / "crates" / c).is_dir():
            files |= {f"crates/{c}/Cargo.toml", f"crates/{c}/src/lib.rs"}
    return files


EVIDENCE = ("status", "features", "chain", "test", "kernels", "glue_item")


def touched(base: str, rows: list[dict[str, str]], old_rows: list[dict[str, str]]
            ) -> list[tuple[dict[str, str], list[str]]]:
    changed = set(git("diff", "--name-only", base, "--").stdout.split("\n"))
    changed |= set(git("ls-files", "--others", "--exclude-standard").stdout.split("\n"))
    old = {key(r): r for r in old_rows}
    out = []
    for row in rows:
        if not is_checked(row):
            continue
        b = old.get(key(row))
        reasons = sorted(dependencies(row) & changed)
        reasons += ["<new row>"] if b is None else [f"<{f} changed>" for f in EVIDENCE if b[f] != row[f]]
        if reasons:
            out.append((row, reasons))
    return out


def ratchet(explicit: str | None, only_touched: bool) -> int:
    base = base_rev(explicit)
    new = {name: read_worktree(name) for name in COLUMNS}
    old = base_tables(base)
    if not only_touched:
        bad = unauthorized(old, new)
        if bad:
            print(f"error: ledger regressions against {base} without a change entry added by this change:",
                  file=sys.stderr)
            for decl, entry, obs, domain, change, detail in bad:
                print(f"  {change}: {decl}\t{entry}\t{obs or '*'}\t{domain}  ({detail})", file=sys.stderr)
            print(f"add lines to {CHANGES} (decl entry observation domain change reason pr)", file=sys.stderr)
            return 1
        print(f"ledger ratchet against {base}: ok")
    rows = touched(base, new[LEDGER], old[LEDGER])
    print(f"rows whose dependencies changed against {base}: {len(rows)}")
    for row, files in rows:
        print("\t".join([*key(row), row["status"], row["features"], row["test"], " ".join(files)]))
    return 0


# citations (section 4.3): text search over the Rust sources.

ITEM = r"\b(?:fn|const|static|struct|enum|type|trait)\s+"
SILENCED = re.compile(r"\b(?:allow|expect)\s*\([^\]]*(?<![\w:])(?:dead_code|unused\w*|warnings)\b")
# Strings and chars are matched first, so `//` inside them is no comment. Block comments nest.
# shortcut: four levels of nesting; raise the range if a file needs more.
BLOCK = r"/\*(?:(?!/\*|\*/).)*\*/"
for _ in range(3):
    BLOCK = rf"/\*(?:{BLOCK}|(?!/\*|\*/).)*\*/"
LITERAL_OR_COMMENT = re.compile(
    r"""((?<!\w)b?r(#*)".*?"\2|"(?:\\.|[^"\\])*"|'(?:\\.[^']*|[^\\'])')|//[^\n]*|""" + BLOCK, re.S)
# ci.yml also runs clippy with parallel-hdf5, which uses every variant.
ALLOWED = '#[cfg_attr(not(feature = "parallel-hdf5"), allow(dead_code))]\npub(crate) enum ShapeRule'


@cache
def source(rel: str) -> str:
    """A Rust file of a crate without comments, or an empty string if `rel` is not one."""
    path = ROOT / rel if re.fullmatch(r"crates(?:/[\w-]+)+\.rs", rel) else ROOT / "missing"
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    return LITERAL_OR_COMMENT.sub(lambda m: m.group(1) or "", text)


def defines(citation: str) -> bool:
    """Whether the file of `path.rs::..::name` defines an item `name`."""
    rel, _, item = citation.partition("::")
    return re.search(ITEM + re.escape(item.split("::")[-1]) + r"\b", source(rel)) is not None


def mentions(rel: str, citation: str) -> bool:
    """Whether `rel` uses the last segment of `citation` outside its definition."""
    name = re.escape(citation.split("::")[-1])
    return re.search(rf"(?<!fn )(?<!const )(?<!static )\b{name}\b", source(rel)) is not None


def row_errors(row: dict[str, str]) -> list[str]:
    if not is_checked(row):
        return []
    test, refined, glue = row["test"], row["status"] == "refined", row["status"].startswith("glue:")
    errors = []
    crate, *_, name = row["entry"].split("::")
    src = ROOT / "crates" / crate.replace("_", "-") / "src"
    if not any(defines(f"{p.relative_to(ROOT).as_posix()}::{name}") for p in src.rglob("*.rs")):
        errors.append(f"entry {row['entry']} is not defined in its crate")
    chains = chain_hops(row["chain"])
    if not glue and (not chains or min(map(len, chains)) < 2):
        errors.append("needs chains entry -> ... -> callee of at least two hops")
    for chain in chains:
        for hop in chain:
            # The last hop of a kernel-less row may be an external item (`mpi::ffi::MPI_File_open`).
            external = not refined and hop is chain[-1] and re.fullmatch(r"\w+(?:::\w+)+", hop)
            if not external and ("/tests" in hop.split("::")[0] or not defines(hop)):
                errors.append(f"chain hop {hop} is not defined in a production file")
        for hop, callee in zip(chain, chain[1:]):
            if not mentions(hop.split("::")[0], callee):
                errors.append(f"the file of chain hop {hop} does not use {callee}")
    if refined and {c[-1] for c in chains} != {p.partition("=")[2] for p in row["kernels"].split()}:
        errors.append("the chains do not end at exactly the listed kernels")
    if glue and not defines(row["glue_item"].partition("=")[0]):
        errors.append(f"glue_item {row['glue_item']} is not defined")
    path, _, fn = test.partition("::")
    attribute = r"#\[(?:\w+::)*(?:test|rstest)\b[^\]]*\]\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))? )?(?:async )?"
    if not re.search(rf"{attribute}fn {re.escape(fn.split('::')[-1])}\b", source(path)):
        errors.append(f"test {test!r} is not a #[test] function")
    return [f"{row['decl']} [{row['entry']} {row['observation']} {row['domain']}]: {e}" for e in errors]


def lint_errors() -> list[str]:
    """Settings that would keep `dead_code` from reporting a kernel without a production caller."""
    errors = []
    for path in sorted(ROOT.glob("crates/*/src/**/*.rs")):
        rel = path.relative_to(ROOT).as_posix()
        text = source(rel).replace(ALLOWED, "")
        errors += [f"{rel}: {attr}" for attr in re.findall(r"#!?\[[^\]]*\]", text) if SILENCED.search(attr)]
        errors += [f"{rel}: {m}" for m in re.findall(r"\bpub (?:mod \w+|use [^;]*)_kernel\b", text)]
    for path in [ROOT / "Cargo.toml", *sorted(ROOT.glob("crates/*/Cargo.toml"))]:
        if path.is_file() and re.search(r"(?m)^[^#\n]*\b(?:dead_code|unused\w*|warnings)\b[^#\n]*\b(?:allow|expect)\b", path.read_text(encoding="utf-8")):
            errors.append(f"{path.relative_to(ROOT)}: silences dead_code/unused lints")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("citations")
    comparison = commands.add_parser("ratchet")
    comparison.add_argument("--base")
    comparison.add_argument("--touched", action="store_true")
    args = parser.parse_args()
    if args.command == "ratchet":
        raise SystemExit(ratchet(args.base, args.touched))
    ledger = read_worktree(LEDGER)
    if errors := [e for row in ledger for e in row_errors(row)] + lint_errors():
        raise SystemExit("\n".join(f"error: {e}" for e in errors))
    print(f"ledger citations: {len(ledger)} row(s) consistent")
