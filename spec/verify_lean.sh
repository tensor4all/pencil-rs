#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "Checking Lean sources for forbidden escapes..."
if grep -rnE '\bsorry\b|implemented_by|native_decide|^[[:space:]]*axiom\b' PencilSpec/; then
  echo "error: forbidden Lean escape found in PencilSpec/" >&2
  exit 1
fi

echo "Building PencilSpec..."
lake build

echo "Auditing axioms of all public theorems..."
AXIOMS_OUT="$(mktemp "${TMPDIR:-/tmp}/pencil-spec-axioms.XXXXXX")"
trap 'rm -f "$AXIOMS_OUT"' EXIT

python3 - <<'PY' | lake env lean --stdin > "$AXIOMS_OUT"
import pathlib
import re
import sys

root = pathlib.Path("PencilSpec")
theorems = []
for path in sorted(root.rglob("*.lean")):
    ns = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m_ns = re.match(r"^\s*namespace\s+([A-Za-z0-9_.']+)\s*$", line)
        if m_ns:
            ns.append(m_ns.group(1))
            continue
        m_end = re.match(r"^\s*end\s+([A-Za-z0-9_.']+)\s*$", line)
        if m_end and ns and ns[-1] == m_end.group(1):
            ns.pop()
            continue
        m_thm = re.match(r"^theorem\s+([A-Za-z0-9_']+)\b", line)
        if m_thm:
            prefix = ".".join(ns)
            full = f"{prefix}.{m_thm.group(1)}" if prefix else m_thm.group(1)
            theorems.append(full)

if not theorems:
    sys.exit("error: no public theorems found in PencilSpec/")

print("import PencilSpec")
for name in theorems:
    print(f"#print axioms {name}")
PY

cat "$AXIOMS_OUT"

AXIOMS_OUT="$AXIOMS_OUT" python3 - <<'PY'
import os
import pathlib
import re
import sys

allowed = {"propext", "Classical.choice", "Quot.sound"}
lines = [
    line.strip()
    for line in pathlib.Path(os.environ["AXIOMS_OUT"]).read_text(encoding="utf-8").splitlines()
    if line.strip()
]

checked = 0
for line in lines:
    if line.startswith("warning:"):
        continue
    m_none = re.match(r"^'([^']+)' does not depend on any axioms$", line)
    if m_none:
        checked += 1
        continue
    m_some = re.match(r"^'([^']+)' depends on axioms: \[([^\]]*)\]$", line)
    if not m_some:
        sys.exit(f"error: unexpected Lean output line: {line}")
    thm = m_some.group(1)
    axioms = {a.strip() for a in m_some.group(2).split(",") if a.strip()}
    extra = sorted(axioms - allowed)
    if extra:
        sys.exit(f"error: theorem {thm} depends on nonstandard axioms: {extra}")
    checked += 1

if checked == 0:
    sys.exit("error: zero theorems were verified by #print axioms")

print(f"Verified {checked} public theorems; only standard axioms used.")
PY
