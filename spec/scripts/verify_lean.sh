#!/usr/bin/env bash
set -euo pipefail

CDPATH='' cd -- "$(dirname -- "$0")/.."

# Registry defines Aeneas modules; overwrite any inherited env var.
AENEAS_EXTRACTED_MODULES="$(python3 -B scripts/aeneas_kernels.py namespaces | cut -f2)"
export AENEAS_EXTRACTED_MODULES

if [[ "${SKIP_RUST_HASH_CHECK:-0}" != 1 ]]; then
  python3 -B scripts/aeneas_kernels.py check
fi

# Fails if grep finds a match, and also if grep itself fails (status 2).
absent() {
  local message=$1 status=0
  shift
  grep "$@" || status=$?
  [[ $status == 1 ]] || { echo "error: $message (grep status $status)" >&2; exit 1; }
}

# `grep -r` skips symbolic links, but Lake builds them.
links="$(find PencilSpec PencilSpec.lean PencilSpecTests PencilSpecTests.lean -type l)"
[[ -z "$links" ]] || { echo "error: symbolic link in the Lean sources: $links" >&2; exit 1; }

# Tokens that bypass the kernel or hide a warning are banned anywhere in the sources, comments and
# strings included. `example` leaves no declaration to audit.
banned='sorry|admit|run_cmd|run_elab|elab_rules|addDecl|native_decide|bv_decide|ofReduceBool|ofReduceNat|importModules|skipKernelTC'
absent 'forbidden token in the Lean sources' -rnE --include='*.lean' \
  "(^|[^[:alnum:]_'])($banned)([^[:alnum:]_']|\$)|#guard_msgs|#eval|\+native" \
  PencilSpec PencilSpec.lean PencilSpecTests PencilSpecTests.lean
absent "forbidden 'example' in PencilSpecTests" -rnw --include='*.lean' example PencilSpecTests
absent 'root file must be import-only' -nvE '^(import [A-Za-z0-9_.]+)?$' PencilSpec.lean PencilSpecTests.lean

echo "Building PencilSpec and PencilSpecTests..."
BUILD_LOG="$(mktemp "${TMPDIR:-/tmp}/pencil-lean-build.XXXXXX")"
LEAN_PATHS="$(mktemp "${TMPDIR:-/tmp}/pencil-lean-paths.XXXXXX")"
trap 'rm -f -- "$BUILD_LOG" "$LEAN_PATHS"' EXIT
lake build PencilSpec PencilSpecTests 2>&1 | tee "$BUILD_LOG"
absent 'Lean build reported declaration uses sorry' -E "declaration uses ['\`]sorry['\`]" "$BUILD_LOG"

if [[ "${SKIP_LAYER_MUTATIONS:-0}" != 1 ]]; then
  bash scripts/test_layer_audit.sh
fi

# NUL-separated identifier paths via file so `set -e` sees a failing `find` on bash 3.2.
find . -name .lake -prune -o -name '*.lean' -print0 > "$LEAN_PATHS"
EXPECTED_PATHS=""
EXPECTED_TEST_PATHS=""
while IFS= read -r -d '' path; do
  path=${path#./}
  if [[ ! "$path" =~ ^[A-Za-z_][A-Za-z0-9_]*(/[A-Za-z_][A-Za-z0-9_]*)*\.lean$ ]]; then
    echo "error: Lean source path is not a plain identifier path: $path" >&2
    exit 1
  fi
  case "$path" in
    PencilSpecTests.lean|PencilSpecTests/*) EXPECTED_TEST_PATHS+="$path"$'\n' ;;
    PencilSpec.lean|PencilSpec/*) EXPECTED_PATHS+="$path"$'\n' ;;
    *) echo "error: unexpected Lean source path: $path" >&2; exit 1 ;;
  esac
done < "$LEAN_PATHS"

audit_root() {
  echo "Auditing $1..."
  { printf 'import %s\n' "$1"; cat <<'LEAN'
import Lean

open Lean

-- Reject `sorryAx` and `native_decide` by allowing only the three standard axioms.
#eval show CoreM Unit from do
  let env ← getEnv
  let root := ((← IO.getEnv "AUDIT_ROOT").getD "").toName
  let tests := root == `PencilSpecTests
  let modules := Std.HashSet.ofArray env.header.moduleNames
  -- `moduleNames` is the transitive import closure of the root.
  for mod in env.header.moduleNames do
    if !tests && (`PencilSpecTests).isPrefixOf mod then
      throwError "PencilSpec imports PencilSpecTests: {mod}"
    if tests && (`PencilSpec).isPrefixOf mod && !(`PencilSpec.Spec).isPrefixOf mod then
      throwError "PencilSpecTests depends on a non-Spec module: {mod}"
  let allowed : Std.HashSet Name :=
    Std.HashSet.ofList [``propext, ``Classical.choice, ``Quot.sound]
  let aeneasExtractedModules : Std.HashSet Name :=
    Std.HashSet.ofList (((← IO.getEnv "AENEAS_EXTRACTED_MODULES").getD "").splitOn "\n"
      |>.filter (!·.isEmpty) |>.map String.toName)
  if aeneasExtractedModules.isEmpty then
    throwError "AENEAS_EXTRACTED_MODULES is empty"
  if !tests then
    for registered in aeneasExtractedModules do
      if !modules.contains registered then
        throwError "registered Aeneas module {registered} is not reachable from PencilSpec.lean"
  let mut theorems := 0
  let expected := ((← IO.getEnv "EXPECTED_PATHS").getD "").splitOn "\n" |>.filter (!·.isEmpty)
  let mut audited : Std.HashSet String := {}
  let mut checked : Nat := 0
  let layer? (mod : Name) : Option Nat :=
    match mod.components with
    | `PencilSpec :: layer :: _ :: _ => [`Spec, `Algorithm, `Impl].idxOf? layer
    | _ => none
  let isGeneratedDiscriminant (mod : Name) (info : ConstantInfo) : Bool :=
    -- Aeneas `@[discriminant]` emits root-level `instDiscriminant<Enum><Int>` instances; allowed
    -- only in registered kernels, whose content aeneas_kernels.py check pins.
    aeneasExtractedModules.contains mod && Meta.isInstanceCore env info.name &&
      info.name.toString.startsWith "instDiscriminant" &&
      info.type.getAppFn.isConstOf `Aeneas.Std.Discriminant

  for modIdx in [:env.header.moduleNames.size] do
    let modName := env.header.moduleNames[modIdx]!
    let modData := env.header.moduleData[modIdx]!
    if root.isPrefixOf modName then
      audited := audited.insert ("/".intercalate (modName.components.map Name.toString) ++ ".lean")
      if !tests && modName != root then
        let some rank := layer? modName | throwError "out-of-layer Lean module: {modName}"
        -- Checking every direct import checks every chain of imports.
        for imp in modData.imports do
          if let some imported := layer? imp.module then
            if imported > rank then
              throwError "reverse layer dependency: {modName} -> {imp.module}"
      -- A theorem can precede its native_decide helper axiom in the module table.
      for info in modData.constants do
        if let .axiomInfo _ := info then
          throwError "custom axiom in {modName}: {info.name}"
      for info in modData.constants do
        let declName := info.name
        let userName := Lean.privateToUserName declName
        let mut owner := userName
        while !owner.isAnonymous && !modules.contains owner do
          owner := owner.getPrefix
        -- Lean realizes auxiliary lemmas (`eq_1`, `match_1`, ...) of imported definitions in the
        -- importing module; only those lack a source range.
        let hasSourceRange := (← findDeclarationRanges? declName).isSome
        if tests && hasSourceRange then
          if let .thmInfo _ := info then
            theorems := theorems + 1
        if owner != modName && hasSourceRange && !isGeneratedDiscriminant modName info then
          throwError "declaration outside module namespace in {modName}: {userName}"
        for ax in ← collectAxioms declName do
          if !allowed.contains ax then
            throwError "{declName} in {modName} depends on nonstandard axiom {ax}"
        checked := checked + 1

  for path in expected do
    if !audited.contains path then
      throwError "{path} is not imported by {root}.lean, so it was not audited"
  if expected.isEmpty || checked == 0 then
    throwError "nothing to audit"

  if tests then
    if theorems != 195 then
      throwError "expected 195 soundness theorems, found {theorems}"
    for witness in [`PencilSpecTests.Fixtures.remFirstPartition1D, `PencilSpecTests.Fixtures.allOnRank0,
                    `PencilSpecTests.Fixtures.rowMajor2D] do
      if !env.contains witness then
        throwError "missing soundness witness {witness}"
    IO.println s!"Verified {theorems} soundness theorems and 3 witnesses; audited {checked} declarations across {audited.size} test modules."
    return

  IO.println s!"Verified {checked} declarations across {audited.size} modules; imports obey Spec < Algorithm < Impl and only propext, Classical.choice and Quot.sound."
LEAN
  } | AUDIT_ROOT="$1" EXPECTED_PATHS="$2" lake env lean --stdin
}

audit_root PencilSpec "$EXPECTED_PATHS"
audit_root PencilSpecTests "$EXPECTED_TEST_PATHS"

# Coverage ledger (issue #445): the real ledger and every fixture in one Lean process. The layer
# mutation cases copy only the Lean libraries and skip it.
if [[ "${SKIP_IMPL_COVERAGE:-0}" != 1 ]]; then
  FIXTURES="$(mktemp -d "${TMPDIR:-/tmp}/pencil-impl-coverage.XXXXXX")"
  trap 'rm -rf -- "$BUILD_LOG" "$LEAN_PATHS" "$FIXTURES"' EXIT
  python3 -B scripts/impl_coverage_fixtures.py "$FIXTURES" > "$FIXTURES/list"
  fixture_dirs=()
  while IFS= read -r fixture; do
    [[ -n "$fixture" ]] && fixture_dirs+=("$fixture")
  done < "$FIXTURES/list"
  if [[ ${#fixture_dirs[@]} -lt 30 ]]; then
    echo "error: impl_coverage_fixtures.py produced ${#fixture_dirs[@]} fixtures" >&2
    exit 1
  fi
  bash scripts/impl_coverage_audit.sh . "${fixture_dirs[@]}"
fi
