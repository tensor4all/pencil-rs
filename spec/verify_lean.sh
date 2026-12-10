#!/usr/bin/env bash
set -euo pipefail

CDPATH='' cd -- "$(dirname -- "$0")"

echo "Checking Lean sources for forbidden implemented_by..."
if grep -rnE 'implemented_by' PencilSpec.lean PencilSpec/; then
  echo "error: forbidden implemented_by found in PencilSpec sources" >&2
  exit 1
fi

echo "Building PencilSpec..."
BUILD_OUT="$(mktemp "${TMPDIR:-/tmp}/pencil-spec-build.XXXXXX")"
trap 'rm -f "$BUILD_OUT"' EXIT

lake build 2>&1 | tee "$BUILD_OUT"
if grep -q "declaration uses 'sorry'" "$BUILD_OUT"; then
  echo "error: Lean reported a declaration using 'sorry'" >&2
  exit 1
fi

EXPECTED_MODULES="$(find PencilSpec.lean PencilSpec -name '*.lean' | sed 's/\.lean$//; s/\//./g' | LC_ALL=C sort | paste -sd, -)"

echo "Auditing Lean environment across all PencilSpec modules..."
EXPECTED_MODULES="$EXPECTED_MODULES" lake env lean --stdin <<'LEAN'
import PencilSpec
import Lean

open Lean

private def isCompilerCtorIdxImpl (env : Environment) (name implName : Name) : Bool :=
  match name with
  | .str parent "ctorIdx" =>
      implName == .str name "_impl" &&
      match env.find? parent with
      | some (.inductInfo ind) => ind.type != .sort .zero
      | _ => false
  | _ => false

#eval show CoreM Unit from do
  let env ← getEnv
  let allowed : Std.HashSet Name :=
    Std.HashSet.ofList [``propext, ``Classical.choice, ``Quot.sound]
  let expectedRaw := (← IO.getEnv "EXPECTED_MODULES").getD ""
  let expectedMods := expectedRaw.splitOn "," |>.filter (!·.isEmpty)
  if expectedMods.isEmpty then
    throwError "EXPECTED_MODULES is empty"
  let mut auditedMods : Std.HashSet String := {}
  let mut checked : Nat := 0
  for modIdx in [:env.header.moduleNames.size] do
    let modName := env.header.moduleNames[modIdx]!
    if modName == `PencilSpec || (`PencilSpec).isPrefixOf modName then
      auditedMods := auditedMods.insert modName.toString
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
          if !isCompilerCtorIdxImpl env name implName then
            throwError "forbidden @[implemented_by] declaration in {modName}: {name} -> {implName}"
        let axioms ← collectAxioms name
        for ax in axioms do
          if !allowed.contains ax then
            throwError "declaration {name} in {modName} depends on nonstandard axiom {ax}"
        checked := checked + 1
  for expected in expectedMods do
    if !auditedMods.contains expected then
      throwError "source module {expected} is not imported by PencilSpec and was not audited"
  if checked == 0 then
    throwError "zero declarations found in PencilSpec modules"
  IO.println s!"Verified {checked} declarations across {auditedMods.size} PencilSpec modules; zero custom axioms, @[extern], user @[implemented_by], sorryAx, or nonstandard axioms."
LEAN
