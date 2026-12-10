#!/usr/bin/env bash
set -euo pipefail

CDPATH='' cd -- "$(dirname -- "$0")"

echo "Checking Lean sources for forbidden implemented_by..."
grep_rc=0
grep -rnE 'implemented_by|setImplementedBy' PencilSpec.lean PencilSpec/ || grep_rc=$?
if [[ "$grep_rc" -eq 0 ]]; then
  echo "error: forbidden implemented_by / setImplementedBy found in PencilSpec sources" >&2
  exit 1
elif [[ "$grep_rc" -ne 1 ]]; then
  echo "error: grep failed while scanning PencilSpec sources (exit $grep_rc)" >&2
  exit "$grep_rc"
fi

echo "Building PencilSpec..."
BUILD_OUT="$(mktemp "${TMPDIR:-/tmp}/pencil-spec-build.XXXXXX")"
trap 'rm -f "$BUILD_OUT"' EXIT

lake build 2>&1 | tee "$BUILD_OUT"
sorry_rc=0
grep -q "declaration uses 'sorry'" "$BUILD_OUT" || sorry_rc=$?
if [[ "$sorry_rc" -eq 0 ]]; then
  echo "error: Lean reported a declaration using 'sorry'" >&2
  exit 1
elif [[ "$sorry_rc" -ne 1 ]]; then
  echo "error: grep failed while inspecting lake build output (exit $sorry_rc)" >&2
  exit "$sorry_rc"
fi

EXPECTED_PATHS="$(find PencilSpec.lean PencilSpec -name '*.lean' | LC_ALL=C sort | paste -sd $'\n' -)"

echo "Auditing Lean environment across all PencilSpec modules..."
EXPECTED_PATHS="$EXPECTED_PATHS" lake env lean --stdin <<'LEAN'
import PencilSpec
import Lean

open Lean

private def modNameToRelPath (modName : Name) : String :=
  "/".intercalate (modName.components.map Name.toString) ++ ".lean"

private def isCompilerCtorIdxImpl (env : Environment) (name implName : Name) : MetaM Bool := do
  match name with
  | .str parent "ctorIdx" =>
      if implName != .str name "_impl" then
        return false
      match env.find? parent with
      | some (.inductInfo ind) =>
          if (← Meta.isPropFormerType ind.type) then
            return false
          return env.contains implName
      | _ => return false
  | _ => return false

#eval show MetaM Unit from do
  let env ← getEnv
  let allowed : Std.HashSet Name :=
    Std.HashSet.ofList [``propext, ``Classical.choice, ``Quot.sound]
  let expectedRaw := (← IO.getEnv "EXPECTED_PATHS").getD ""
  let expectedPaths := expectedRaw.splitOn "\n" |>.filter (!·.isEmpty)
  if expectedPaths.isEmpty then
    throwError "EXPECTED_PATHS is empty"
  let mut auditedPaths : Std.HashSet String := {}
  let mut checked : Nat := 0
  for modIdx in [:env.header.moduleNames.size] do
    let modName := env.header.moduleNames[modIdx]!
    if modName == `PencilSpec || (`PencilSpec).isPrefixOf modName then
      auditedPaths := auditedPaths.insert (modNameToRelPath modName)
      let modData := env.header.moduleData[modIdx]!
      for idx in [:modData.constNames.size] do
        let name := modData.constNames[idx]!
        let cinfo := modData.constants[idx]!
        match cinfo with
        | .axiomInfo _ =>
            throwError "forbidden custom axiom in {modName}: {name}"
        | _ => pure ()
        if isExtern env name then
          throwError "forbidden @[extern] declaration in {modName}: {name}"
        if let some implName := Compiler.getImplementedBy? env name then
          if !(← isCompilerCtorIdxImpl env name implName) then
            throwError "forbidden @[implemented_by] declaration in {modName}: {name} -> {implName}"
        let axioms ← collectAxioms name
        for ax in axioms do
          if !allowed.contains ax then
            throwError "declaration {name} in {modName} depends on nonstandard axiom {ax}"
        checked := checked + 1
  for expected in expectedPaths do
    if !auditedPaths.contains expected then
      throwError "source file {expected} is not imported by PencilSpec and was not audited"
  if checked == 0 then
    throwError "zero declarations found in PencilSpec modules"
  IO.println s!"Verified {checked} declarations across {auditedPaths.size} PencilSpec modules; zero custom axioms, @[extern], user @[implemented_by], sorryAx, or nonstandard axioms."
LEAN
