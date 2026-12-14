#!/usr/bin/env bash
set -euo pipefail

# Local-only extraction script: runs pinned Charon + Aeneas on
# `crates/pencil-array/src/scalar_kernel.rs` to regenerate
# `spec/lean/PencilSpec/Impl/ScalarKernel.lean` and `ScalarKernel.sha256`.
#
# Usage:
#   ./extract_aeneas.sh [--check] [--aeneas-dir <dir>]
#
# Environment variables:
#   AENEAS_DIR  Directory containing both `charon` and `aeneas` binaries
#               (e.g., extracted from `aeneas-linux-x86_64.tar.gz`).
#   CHARON_BIN  Explicit path to `charon` (overrides AENEAS_DIR / PATH).
#   AENEAS_BIN  Explicit path to `aeneas` (overrides AENEAS_DIR / PATH).

SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH='' cd -- "$SCRIPT_DIR/../.." && pwd)"
RUST_REL="crates/pencil-array/src/scalar_kernel.rs"
LEAN_REL="spec/lean/PencilSpec/Impl/ScalarKernel.lean"
HASH_REL="spec/lean/PencilSpec/Impl/ScalarKernel.sha256"
RUST_SRC="$REPO_ROOT/$RUST_REL"
LEAN_OUT="$REPO_ROOT/$LEAN_REL"
HASH_OUT="$REPO_ROOT/$HASH_REL"

CHECK_MODE=0
AENEAS_DIR="${AENEAS_DIR:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)
      CHECK_MODE=1
      shift
      ;;
    --aeneas-dir)
      [[ $# -ge 2 ]] || { echo "error: --aeneas-dir requires an argument" >&2; exit 2; }
      AENEAS_DIR="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '4,17p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -n "$AENEAS_DIR" ]]; then
  CHARON_BIN="${CHARON_BIN:-$AENEAS_DIR/charon}"
  AENEAS_BIN="${AENEAS_BIN:-$AENEAS_DIR/aeneas}"
else
  CHARON_BIN="${CHARON_BIN:-charon}"
  AENEAS_BIN="${AENEAS_BIN:-aeneas}"
fi

command -v "$CHARON_BIN" >/dev/null 2>&1 || {
  echo "error: charon not found ($CHARON_BIN). Set --aeneas-dir or CHARON_BIN." >&2
  exit 1
}
command -v "$AENEAS_BIN" >/dev/null 2>&1 || {
  echo "error: aeneas not found ($AENEAS_BIN). Set --aeneas-dir or AENEAS_BIN." >&2
  exit 1
}
[[ -f "$RUST_SRC" ]] || {
  echo "error: Rust source not found: $RUST_SRC" >&2
  exit 1
}

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pencil-aeneas-extract.XXXXXX")"
trap 'rm -rf -- "$WORK_DIR"' EXIT

# Snapshot the Rust input before invoking Charon so extraction and digest
# generation always operate on the exact same bytes (no TOCTOU race).
SNAP_SRC="$WORK_DIR/scalar_kernel.rs"
cp "$RUST_SRC" "$SNAP_SRC"
SNAP_SHA="$(sha256sum "$SNAP_SRC" | awk '{print $1}')"

LLBC_FILE="$WORK_DIR/scalar_kernel.llbc"
GEN_FILE="$WORK_DIR/ScalarKernel.lean"

"$CHARON_BIN" rustc \
  --preset=aeneas \
  --dest-file "$LLBC_FILE" \
  -- \
  --edition=2024 \
  --crate-name=scalar_kernel \
  --crate-type=lib \
  "$SNAP_SRC"

"$AENEAS_BIN" \
  -backend lean \
  -use-lean-modules false \
  -namespace PencilSpec.Impl.ScalarKernel \
  -dest "$WORK_DIR" \
  "$LLBC_FILE"

[[ -f "$GEN_FILE" ]] || {
  echo "error: expected Aeneas output missing: $GEN_FILE" >&2
  exit 1
}

# Normalize temporary snapshot path in Aeneas docstrings so extraction is
# byte-for-byte deterministic across machines and worktree paths.
python3 - "$GEN_FILE" "$SNAP_SRC" "$RUST_REL" <<'PY'
import pathlib, sys
gen_path, snap_abs, rust_rel = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
text = gen_path.read_text(encoding="utf-8")
text = text.replace(snap_abs, rust_rel)
gen_path.write_text(text, encoding="utf-8")
PY

GEN_SHA="$(sha256sum "$GEN_FILE" | awk '{print $1}')"
MANIFEST_FILE="$WORK_DIR/ScalarKernel.sha256"
printf '%s  %s\n%s  %s\n' "$SNAP_SHA" "$RUST_REL" "$GEN_SHA" "$LEAN_REL" > "$MANIFEST_FILE"

check_live_unchanged() {
  local live_sha
  live_sha="$(sha256sum "$RUST_SRC" | awk '{print $1}')"
  if [[ "$live_sha" != "$SNAP_SHA" ]]; then
    echo "error: $RUST_REL changed during extraction; re-run $0 on a quiet working tree" >&2
    exit 1
  fi
}

check_live_unchanged

if [[ "$CHECK_MODE" == 1 ]]; then
  diff -u "$LEAN_OUT" "$GEN_FILE"
  diff -u "$HASH_OUT" "$MANIFEST_FILE"
  check_live_unchanged
  echo "Aeneas extraction check passed: $LEAN_REL matches $RUST_REL."
else
  mkdir -p "$(dirname -- "$LEAN_OUT")"
  cp "$GEN_FILE" "$LEAN_OUT"
  cp "$MANIFEST_FILE" "$HASH_OUT"
  check_live_unchanged
  echo "Extracted $LEAN_REL and updated $HASH_REL."
fi
