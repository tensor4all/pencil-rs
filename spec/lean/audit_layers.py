#!/usr/bin/env python3
"""Static source layout and namespace audit for PencilSpec's three layers."""

import re
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "PencilSpec")
files = sorted(root.rglob("*.lean"))
if not files:
    raise SystemExit(f"no Lean modules under {root}")

for path in sorted(root.parent.rglob("*.lean")):
    if ".lake" in path.parts:
        continue
    if path != root.parent / "PencilSpec.lean" and root not in path.parents:
        raise SystemExit(f"out-of-layer module path: {path}")

for path in files:
    parts = path.relative_to(root).with_suffix("").parts
    if len(parts) < 2 or parts[0] not in {"Spec", "Algorithm", "Impl"}:
        raise SystemExit(f"out-of-layer module path: {path}")
    expected = "PencilSpec." + ".".join(parts)
    text = path.read_text(encoding="utf-8")
    namespaces = re.findall(r"^namespace\s+([A-Za-z0-9_.]+)", text, re.M)
    if not namespaces or namespaces[0] != expected:
        actual = namespaces[0] if namespaces else "<none>"
        raise SystemExit(
            f"out-of-layer namespace: {path}: expected {expected}, found {actual}"
        )

print(f"Layer source audit passed: {len(files)} modules; paths and namespaces match.")
