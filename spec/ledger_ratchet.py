#!/usr/bin/env python3
"""Git-only baseline ratchet for the implementation coverage ledger (#445 section 4.2 check 7).

Usage: python3 -B spec/ledger_ratchet.py [--base <rev>] [--touched]

Compares spec/impl_coverage{,_pairs,_finals,_changes}.tsv in the working tree with the same
files at <base>. Every regression needs a line in spec/impl_coverage_changes.tsv that is added
by this change (the full line is absent at <base>; duplicate lines are rejected) with the same key
and `change` and a non-empty `reason` and `pr`. Cells must not carry surrounding whitespace. Without --touched it checks,
then lists the checked rows whose dependencies changed (section 4.3) or that are new or changed
their status, features, chain, test, kernels or glue_item; --touched only lists them.

<base>: --base; else on pull requests the merge base with origin/$GITHUB_BASE_REF; else on
pushes to a feature branch ($GITHUB_REF other than refs/heads/dev and refs/heads/main) the merge
base with origin/dev, since force pushes rewrite `before`; else on pushes $GITHUB_EVENT_BEFORE
(all zeros: merge base with origin/dev); else the merge base with origin/dev.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = "spec/impl_coverage.tsv"
PAIRS = "spec/impl_coverage_pairs.tsv"
FINALS = "spec/impl_coverage_finals.tsv"
CHANGES = "spec/impl_coverage_changes.tsv"
SCRIPT = "spec/ledger_ratchet.py"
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
    if at_base(base, LEDGER) is None:
        if at_base(base, SCRIPT) is not None:
            raise fail(f"base {base} has {SCRIPT} but no {LEDGER}")
        return {name: [] for name in COLUMNS}  # PR 0 bootstrap: empty baseline
    tables = {}
    for name in COLUMNS:
        text = at_base(base, name)
        if text is None:
            raise fail(f"base {base} has {LEDGER} but no {name}")
        tables[name] = parse(text, name)
    return tables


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


def macro_generated(rel: str, name: str) -> bool:
    """Whether a `macro_rules!` body of file `rel` defines `fn name` (comments and literals blanked)."""
    from impl_coverage_rust import close, mask  # lazy: impl_coverage_rust imports this module
    path = ROOT / rel
    text = mask(path.read_text(encoding="utf-8", errors="replace")) if path.is_file() else ""
    return any(re.search(rf"\bfn\s+{re.escape(name)}\b", text[m.end():close(text, m.end() - 1)])
               for m in re.finditer(r"\bmacro_rules!\s*\w+\s*\{", text))


def dependencies(row: dict[str, str]) -> set[str]:
    hops = [h for c in chain_hops(row["chain"]) for h in c]
    files = {hop_file(h) for h in hops}
    # An item a macro generates also depends on its invocations (and the types they name):
    # shortcut: every Rust source of the crate, rather than the invocation files.
    named = [(hop_file(h), h.split("::")[-1].strip()) for h in hops + [row["glue_item"].partition("=")[0]] if h]
    named += [(f, row["entry"].split("::")[-1]) for f in entry_files(row["entry"])]
    for rel, name in named:
        if (crate := crate_of(rel)) and macro_generated(rel, name):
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


def main(argv: list[str]) -> int:
    args, explicit = list(argv), None
    only_touched = "--touched" in args
    if only_touched:
        args.remove("--touched")
    if args[:1] == ["--base"] and len(args) == 2:
        explicit = args[1]
    elif args:
        raise SystemExit(f"usage: {sys.argv[0]} [--base <rev>] [--touched]")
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


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
