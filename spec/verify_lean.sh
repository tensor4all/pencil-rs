#!/usr/bin/env bash
set -euo pipefail

CDPATH='' cd -- "$(dirname -- "$0")"

# Registry defines Aeneas modules; overwrite any inherited env var.
AENEAS_EXTRACTED_MODULES="$(python3 -B aeneas_registry.py modules)"
export AENEAS_EXTRACTED_MODULES

if [[ "${SKIP_RUST_HASH_CHECK:-0}" != 1 ]]; then
  ./check_aeneas_manifests.sh
fi

python3 -B audit_layers.py PencilSpec

echo "Building PencilSpec and PencilSpecTests..."
BUILD_LOG="$(mktemp "${TMPDIR:-/tmp}/pencil-lean-build.XXXXXX")"
LEAN_PATHS="$(mktemp "${TMPDIR:-/tmp}/pencil-lean-paths.XXXXXX")"
trap 'rm -f -- "$BUILD_LOG" "$LEAN_PATHS"' EXIT
lake build PencilSpec PencilSpecTests 2>&1 | tee "$BUILD_LOG"
if grep -Eq "declaration uses ['\`]sorry['\`]" "$BUILD_LOG"; then
  echo "error: Lean build reported declaration uses sorry" >&2
  exit 1
fi

if [[ "${SKIP_LAYER_MUTATIONS:-0}" != 1 ]]; then
  bash test_layer_audit.sh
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
  if !tests then
    for mod in env.header.moduleNames do
      if (`PencilSpecTests).isPrefixOf mod then
        throwError "PencilSpec imports PencilSpecTests: {mod}"
  else
    let mut pending := #[(root, #[root])]
    let mut visited : Std.HashSet Name := {}
    let mut cursor := 0
    while cursor < pending.size do
      let (mod, path) := pending[cursor]!
      cursor := cursor + 1
      if mod == `PencilSpec || (`PencilSpec.Algorithm).isPrefixOf mod || (`PencilSpec.Impl).isPrefixOf mod then
        throwError "PencilSpecTests transitive non-Spec dependency: {" -> ".intercalate (path.toList.map Name.toString)}"
      let some idx := env.getModuleIdx? mod | throwError "missing module {mod}"
      for imp in env.header.moduleData[idx]!.imports do
        if !visited.contains imp.module then
          visited := visited.insert imp.module
          pending := pending.push (imp.module, path.push imp.module)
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
  let mut layers : Std.HashMap Name Nat := {}
  let mut importsByModule : Std.HashMap Name (Array Name) := {}

  let hasDigitPrefix (s p : String) : Bool :=
    s.startsWith p && (let t := (s.drop p.length).toString; !t.isEmpty && t.all Char.isDigit)
  let isAutoAuxSuffix (s : String) : Bool :=
    ["eq_def", "congr_simp", "splitter", "_arg_pusher", "_sunfold"].contains s ||
    ["eq_", "congr_eq_", "match_", "_sparseCasesOn_"].any (hasDigitPrefix s)
  let isEqLemmaName : Name → Bool
    | .str _ seg =>
      ["eq_def", "congr_simp", "else_eq"].contains seg || ["eq_", "congr_eq_"].any (hasDigitPrefix seg)
    | _ => false
  let rec isEqConclusion : Expr → Bool
    | .forallE _ _ body _ | .letE _ _ _ body _ => isEqConclusion body
    | e => e.isAppOf ``Eq || e.isAppOf ``HEq
  let rec stripAutoAuxBase (cur : Name) (strippedAny := false) : Option Name :=
    match cur with
    | .str (.str gp pseg) "else_eq" =>
      if hasDigitPrefix pseg "_sparseCasesOn_" then stripAutoAuxBase gp true else none
    | .str parent seg =>
      if isAutoAuxSuffix seg then stripAutoAuxBase parent true
      else if strippedAny then some cur else none
    | _ => none

  for modIdx in [:env.header.moduleNames.size] do
    let modName := env.header.moduleNames[modIdx]!
    let modData := env.header.moduleData[modIdx]!
    if root.isPrefixOf modName then
      if modName == root && !modData.constants.isEmpty then
        throwError "root module must be import-only: {root}"
      audited := audited.insert ("/".intercalate (modName.components.map Name.toString) ++ ".lean")
      let components := modName.toString.splitOn "."
      if !tests && components.length > 1 then
        let layer := components.drop 1 |>.headD ""
        let rank := match layer with
          | "Spec" => some 0
          | "Algorithm" => some 1
          | "Impl" => some 2
          | _ => none
        if let some rank := rank then
          layers := layers.insert modName rank
        else
          throwError "out-of-layer Lean module namespace: {modName}"
      importsByModule := importsByModule.insert modName (modData.imports.map (·.module))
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
        let underSelf := owner == modName
        let kindOk :=
          if isEqLemmaName userName then
            match info with
            | .thmInfo v => isEqConclusion v.type
            | _ => false
          else
            true
        let hasNoSourceRange := (← findDeclarationRanges? declName).isNone
        if tests && !hasNoSourceRange then
          if let .thmInfo _ := info then
            theorems := theorems + 1
        let isValidImportedAux :=
          hasNoSourceRange &&
          kindOk &&
          match stripAutoAuxBase userName with
          | some base =>
            match env.getModuleIdxFor? base with
            | some baseIdx => baseIdx != modIdx
            | none => false
          | none => false
        -- Aeneas `@[discriminant ...]` emits root-level `instDiscriminant<Enum><Int>`
        -- inside the enum's range; allow only in SHA-256-pinned Aeneas `Impl/` modules.
        let posLe (a b : Lean.Position) : Bool :=
          a.line < b.line || (a.line == b.line && a.column ≤ b.column)
        let isAeneasDiscriminantInst : Bool ←
          if tests || !aeneasExtractedModules.contains modName ||
              layers[modName]? != some 2 ||
              !Meta.isInstanceCore env declName then
            pure false
          else
            match info.type.getAppFn, info.type.getAppArgs with
            | .const fnName _, #[.const targetType _, .const intTy _] =>
              match targetType, intTy with
              | .str _ shortEnum, .str _ shortInt =>
                let expectedInst := Name.mkSimple s!"instDiscriminant{shortEnum}{shortInt}"
                if fnName != `Aeneas.Std.Discriminant ||
                    userName != expectedInst ||
                    env.getModuleIdxFor? targetType != some modIdx then
                  pure false
                else
                  match env.find? targetType with
                  | some (.inductInfo _) =>
                    match ← findDeclarationRanges? declName, ← findDeclarationRanges? targetType with
                    | some ir, some tr =>
                      pure (posLe tr.range.pos ir.range.pos && posLe ir.range.endPos tr.range.endPos)
                    | _, _ => pure false
                  | _ => pure false
              | _, _ => pure false
            | _, _ => pure false
        if !underSelf && !isValidImportedAux && !isAeneasDiscriminantInst then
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

  for selectedRank in [0, 1, 2] do
    for (start, startRank) in layers.toList do
      if startRank == selectedRank then
        let mut pending : Array (Name × Array Name) := #[(start, #[start])]
        let mut visited : Std.HashSet Name := {}
        let mut firstReverse : Option (Array Name) := none
        while !pending.isEmpty do
          let (current, path) := pending[0]!
          pending := pending.extract 1 pending.size
          if !visited.contains current then
            visited := visited.insert current
            for imported in importsByModule[current]!.toList do
              if let some importedRank := layers[imported]? then
                let chain := " -> ".intercalate ((path.push imported).toList.map Name.toString)
                if importedRank > startRank then
                  if startRank == 0 && importedRank == 2 then
                    throwError "transitive Spec-to-Impl dependency: {chain}"
                  if firstReverse.isNone then
                    firstReverse := some (path.push imported)
                if !visited.contains imported then
                  pending := pending.push (imported, path.push imported)
        if let some path := firstReverse then
          let chain := " -> ".intercalate (path.toList.map Name.toString)
          throwError "transitive reverse layer dependency: {chain}"

  IO.println s!"Verified {checked} declarations across {audited.size} modules; moduleData imports obey Spec < Algorithm < Impl and only propext, Classical.choice and Quot.sound."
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
  python3 -B impl_coverage_fixtures.py "$FIXTURES" > "$FIXTURES/list"
  fixture_dirs=()
  while IFS= read -r fixture; do
    [[ -n "$fixture" ]] && fixture_dirs+=("$fixture")
  done < "$FIXTURES/list"
  if [[ ${#fixture_dirs[@]} -lt 30 ]]; then
    echo "error: impl_coverage_fixtures.py produced ${#fixture_dirs[@]} fixtures" >&2
    exit 1
  fi
  bash impl_coverage_audit.sh . "${fixture_dirs[@]}"
fi
