#!/usr/bin/env bash
set -euo pipefail

# Local-only extraction script: runs pinned Charon (f981ec142c425fd41aa6b1087112af0cb55c9409)
# and Aeneas (b89ab1eb38812ae8d668fae9974bbb92ca3eb37f) on every kernel registered in
# `spec/lean/aeneas_kernels.tsv` to regenerate `spec/lean/PencilSpec/Impl/<LeanModule>.lean`
# and its canonical two-line `<LeanModule>.sha256` manifest.
#
# Usage:
#   ./extract_aeneas.sh [--check] [--target <crate_name>] [--aeneas-dir <dir>]
#
#   --check   Compare fresh output with the committed files instead of writing.
#   --target  Process only the registered kernel <crate_name> (default: all).
#
# Environment variables:
#   AENEAS_DIR  Directory containing both `charon` and `aeneas` binaries
#               (e.g., extracted from `aeneas-linux-x86_64.tar.gz`).
#   CHARON_BIN  Explicit path to `charon` (overrides AENEAS_DIR / PATH).
#   AENEAS_BIN  Explicit path to `aeneas` (overrides AENEAS_DIR / PATH).

SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH='' cd -- "$SCRIPT_DIR/../.." && pwd)"

CHECK_MODE=0
TARGET=""
AENEAS_DIR="${AENEAS_DIR:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)
      CHECK_MODE=1
      shift
      ;;
    --target)
      [[ $# -ge 2 ]] || { echo "error: --target requires an argument" >&2; exit 2; }
      [[ -n "$2" ]] || { echo "error: --target requires a non-empty crate_name" >&2; exit 2; }
      TARGET="$2"
      shift 2
      ;;
    --aeneas-dir)
      [[ $# -ge 2 ]] || { echo "error: --aeneas-dir requires an argument" >&2; exit 2; }
      AENEAS_DIR="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '4,/^$/p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

ROWS="$(python3 -B "$SCRIPT_DIR/aeneas_registry.py" rows)"
if [[ -n "$TARGET" ]]; then
  ROWS="$(awk -F '\t' -v t="$TARGET" '$1 == t' <<<"$ROWS")"
  [[ -n "$ROWS" ]] || { echo "error: --target $TARGET is not registered in spec/lean/aeneas_kernels.tsv" >&2; exit 2; }
fi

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

# macOS has shasum instead of sha256sum; both print `<digest>  <path>`.
sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"; else shasum -a 256 "$@"; fi
}

WORK_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/pencil-aeneas-extract.XXXXXX")"
trap 'rm -rf -- "$WORK_ROOT"' EXIT

extract_one() {
  local crate_name=$1 rust_rel=$2 lean_module=$3 lean_rel=$4 hash_rel=$5
  local rust_src="$REPO_ROOT/$rust_rel" lean_out="$REPO_ROOT/$lean_rel" hash_out="$REPO_ROOT/$hash_rel"
  local work_dir="$WORK_ROOT/$crate_name"
  mkdir "$work_dir"

  [[ -f "$rust_src" ]] || {
    echo "error: Rust source not found: $rust_src" >&2
    exit 1
  }

  # Snapshot the Rust input before invoking Charon so extraction and digest
  # generation always operate on the exact same bytes (no TOCTOU race).
  local snap_src="$work_dir/$crate_name.rs"
  cp "$rust_src" "$snap_src"
  local snap_sha
  snap_sha="$(sha256 "$snap_src" | awk '{print $1}')"

  local llbc_file="$work_dir/$crate_name.llbc"
  local gen_file="$work_dir/$lean_module.lean"

  "$CHARON_BIN" rustc \
    --preset=aeneas \
    --dest-file "$llbc_file" \
    -- \
    --edition=2024 \
    --crate-name="$crate_name" \
    --crate-type=lib \
    "$snap_src"

  "$AENEAS_BIN" \
    -backend lean \
    -use-lean-modules false \
    -namespace "PencilSpec.Impl.$lean_module" \
    -dest "$work_dir" \
    "$llbc_file"

  [[ -f "$gen_file" ]] || {
    echo "error: expected Aeneas output missing: $gen_file" >&2
    exit 1
  }

  # Normalize temporary snapshot path in Aeneas docstrings so extraction is
  # byte-for-byte deterministic across machines and worktree paths.
  python3 - "$gen_file" "$snap_src" "$rust_rel" <<'PY'
import pathlib, sys
gen_path, snap_abs, rust_rel = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
text = gen_path.read_text(encoding="utf-8")
text = text.replace(snap_abs, rust_rel)
gen_path.write_text(text, encoding="utf-8")
PY

  local gen_sha manifest_file="$work_dir/$lean_module.sha256"
  gen_sha="$(sha256 "$gen_file" | awk '{print $1}')"
  printf '%s  %s\n%s  %s\n' "$snap_sha" "$rust_rel" "$gen_sha" "$lean_rel" > "$manifest_file"

  check_live_unchanged() {
    local live_sha
    live_sha="$(sha256 "$rust_src" | awk '{print $1}')"
    if [[ "$live_sha" != "$snap_sha" ]]; then
      echo "error: $rust_rel changed during extraction; re-run $0 on a quiet working tree" >&2
      exit 1
    fi
  }

  check_live_unchanged

  if [[ "$CHECK_MODE" == 1 ]]; then
    diff -u "$lean_out" "$gen_file"
    diff -u "$hash_out" "$manifest_file"
    check_live_unchanged
    echo "Aeneas extraction check passed: $lean_rel matches $rust_rel."
  else
    mkdir -p "$(dirname -- "$lean_out")"
    cp "$gen_file" "$lean_out"
    cp "$manifest_file" "$hash_out"
    check_live_unchanged
    echo "Extracted $lean_rel and updated $hash_rel."
  fi
}

while IFS=$'\t' read -r crate_name rust_rel lean_module lean_rel hash_rel; do
  extract_one "$crate_name" "$rust_rel" "$lean_module" "$lean_rel" "$hash_rel" </dev/null
done <<<"$ROWS"
