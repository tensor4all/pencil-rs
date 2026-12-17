#!/usr/bin/env bash
set -euo pipefail

CDPATH='' cd -- "$(dirname -- "$0")"

# Step A (always): the registry alone defines which modules are Aeneas output.
# Any inherited AENEAS_EXTRACTED_MODULES is overwritten.
AENEAS_EXTRACTED_MODULES="$(python3 -B aeneas_registry.py modules)"
export AENEAS_EXTRACTED_MODULES

# Step B: Rust/Lean manifests, banners, orphans and workflow paths.
if [[ "${SKIP_RUST_HASH_CHECK:-0}" != 1 ]]; then
  ./check_aeneas_manifests.sh
fi

python3 -B audit_layers.py PencilSpec

echo "Building PencilSpec..."
BUILD_LOG="$(mktemp "${TMPDIR:-/tmp}/pencil-lean-build.XXXXXX")"
LEAN_PATHS="$(mktemp "${TMPDIR:-/tmp}/pencil-lean-paths.XXXXXX")"
trap 'rm -f -- "$BUILD_LOG" "$LEAN_PATHS"' EXIT
lake build 2>&1 | tee "$BUILD_LOG"
if grep -Eq "declaration uses ['\`]sorry['\`]" "$BUILD_LOG"; then
  echo "error: Lean build reported declaration uses sorry" >&2
  exit 1
fi

if [[ "${SKIP_LAYER_MUTATIONS:-0}" != 1 ]]; then
  bash test_layer_audit.sh
  bash test_spec_soundness.sh
fi

# Plain identifier paths only, so each maps to exactly one Lean module name.
# NUL-separated so a newline inside a file name cannot split one path into two.
# A file, not a process substitution, so `set -e` sees a failing `find` on bash 3.2.
find . -path './.lake' -prune -o -name '*.lean' -print0 > "$LEAN_PATHS"
EXPECTED_PATHS=""
while IFS= read -r -d '' path; do
  path=${path#./}
  if [[ ! "$path" =~ ^[A-Za-z_][A-Za-z0-9_]*(/[A-Za-z_][A-Za-z0-9_]*)*\.lean$ ]]; then
    echo "error: Lean source path is not a plain identifier path: $path" >&2
    exit 1
  fi
  EXPECTED_PATHS+="$path"$'\n'
done < "$LEAN_PATHS"

# Step C: the Lean environment audit below; registered modules must be
# reachable from PencilSpec.lean and only they get the discriminant exception.
echo "Auditing every declaration and module import edge in PencilSpec..."
EXPECTED_PATHS="$EXPECTED_PATHS" lake env lean --stdin <<'LEAN'
import PencilSpec
import Lean

open Lean

-- `sorry` shows up as `sorryAx` and `native_decide` adds its own axiom, so
-- allowing only the three standard axioms also rejects both.
#eval show CoreM Unit from do
  let env ← getEnv
  let allowed : Std.HashSet Name :=
    Std.HashSet.ofList [``propext, ``Classical.choice, ``Quot.sound]
  let aeneasExtractedModules : Std.HashSet Name :=
    Std.HashSet.ofList (((← IO.getEnv "AENEAS_EXTRACTED_MODULES").getD "").splitOn "\n"
      |>.filter (!·.isEmpty) |>.map String.toName)
  if aeneasExtractedModules.isEmpty then
    throwError "AENEAS_EXTRACTED_MODULES is empty"
  for registered in aeneasExtractedModules do
    if !env.header.moduleNames.contains registered then
      throwError "registered Aeneas module {registered} is not reachable from PencilSpec.lean"
  let expected := ((← IO.getEnv "EXPECTED_PATHS").getD "").splitOn "\n" |>.filter (!·.isEmpty)
  let mut audited : Std.HashSet String := {}
  let mut checked : Nat := 0
  let mut layers : Std.HashMap Name Nat := {}
  let mut importsByModule : Std.HashMap Name (Array Name) := {}

  let isDigits (s : String.Slice) : Bool :=
    !s.isEmpty && s.toString.all Char.isDigit

  let isAutoAuxSuffix (s : String) : Bool :=
    s == "eq_def" || s == "congr_simp" || s == "splitter" ||
    s == "_arg_pusher" || s == "_sunfold" ||
    (s.startsWith "eq_" && isDigits (s.drop 3)) ||
    (s.startsWith "congr_eq_" && isDigits (s.drop 9)) ||
    (s.startsWith "match_" && isDigits (s.drop 6)) ||
    (s.startsWith "_sparseCasesOn_" && isDigits (s.drop 15))

  let isEqLemmaName (n : Name) : Bool :=
    match n with
    | .str _ seg =>
      seg == "eq_def" || seg == "congr_simp" || seg == "else_eq" ||
      (seg.startsWith "eq_" && isDigits (seg.drop 3)) ||
      (seg.startsWith "congr_eq_" && isDigits (seg.drop 9))
    | _ => false

  let rec isEqConclusion (e : Expr) : Bool :=
    match e with
    | .forallE _ _ body _ => isEqConclusion body
    | .letE _ _ _ body _ => isEqConclusion body
    | _ => e.isAppOf ``Eq || e.isAppOf ``HEq

  let stripAutoAuxBase (n : Name) : Option Name :=
    let rec go (cur : Name) (strippedAny : Bool) : Option Name :=
      match cur with
      | .str (.str gp pseg) "else_eq" =>
        if pseg.startsWith "_sparseCasesOn_" && isDigits (pseg.drop 15) then
          go gp true
        else
          none
      | .str parent seg =>
        if isAutoAuxSuffix seg then
          go parent true
        else if strippedAny then
          some cur
        else
          none
      | _ => none
    go n false

  for modIdx in [:env.header.moduleNames.size] do
    let modName := env.header.moduleNames[modIdx]!
    let modData := env.header.moduleData[modIdx]!
    if modName == `PencilSpec || (`PencilSpec).isPrefixOf modName then
      audited := audited.insert ("/".intercalate (modName.components.map Name.toString) ++ ".lean")
      let components := modName.toString.splitOn "."
      if components.length > 1 then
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
      for info in modData.constants do
        let declName := info.name
        let userName := Lean.privateToUserName declName
        let underSelf := modName.isPrefixOf userName
        let kindOk :=
          if isEqLemmaName userName then
            match info with
            | .thmInfo v => isEqConclusion v.type
            | _ => false
          else
            true
        let hasNoSourceRange := (← findDeclarationRanges? declName).isNone
        let isValidImportedAux :=
          hasNoSourceRange &&
          kindOk &&
          match stripAutoAuxBase userName with
          | some base =>
            match env.getModuleIdxFor? base with
            | some baseIdx => baseIdx != modIdx
            | none => false
          | none => false
        -- Aeneas's `@[discriminant ...]` macro emits a root-level simple
        -- instance `instDiscriminant<Enum><Int>` with a declaration range
        -- inside the inductive type's own range. Restrict this exception
        -- strictly to SHA-256-pinned Aeneas-extracted `Impl/` modules.
        let posLe (a b : Lean.Position) : Bool :=
          a.line < b.line || (a.line == b.line && a.column ≤ b.column)
        let isAeneasDiscriminantInst : Bool ←
          if !aeneasExtractedModules.contains modName ||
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
        if let .axiomInfo _ := info then
          throwError "custom axiom in {modName}: {declName}"
        for ax in ← collectAxioms declName do
          if !allowed.contains ax then
            throwError "{declName} in {modName} depends on nonstandard axiom {ax}"
        checked := checked + 1

  for path in expected do
    if !audited.contains path then
      throwError "{path} is not imported by PencilSpec.lean, so it was not audited"
  if expected.isEmpty || checked == 0 then
    throwError "nothing to audit"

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
