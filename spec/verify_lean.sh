#!/usr/bin/env bash
set -euo pipefail

CDPATH='' cd -- "$(dirname -- "$0")"

echo "Building PencilSpec..."
BUILD_OUT="$(mktemp "${TMPDIR:-/tmp}/pencil-spec-build.XXXXXX")"
trap 'rm -f "$BUILD_OUT"' EXIT

lake build 2>&1 | tee "$BUILD_OUT"
if grep -q "declaration uses 'sorry'" "$BUILD_OUT"; then
  echo "error: Lean reported a declaration using 'sorry'" >&2
  exit 1
fi

echo "Auditing Lean environment across all PencilSpec modules..."
lake env lean --stdin <<'LEAN'
import PencilSpec
import Lean

open Lean

private def isInductiveCtorIdx (env : Environment) : Name → Bool
  | .str parent "ctorIdx" =>
      match env.find? parent with
      | some (.inductInfo _) => true
      | _ => false
  | _ => false

#eval show CoreM Unit from do
  let env ← getEnv
  let allowed : Std.HashSet Name :=
    Std.HashSet.ofList [``propext, ``Classical.choice, ``Quot.sound]
  let mut checked : Nat := 0
  let mut modules : Nat := 0
  for modIdx in [:env.header.moduleNames.size] do
    let modName := env.header.moduleNames[modIdx]!
    if modName == `PencilSpec || (`PencilSpec).isPrefixOf modName then
      modules := modules + 1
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
        if (Compiler.getImplementedBy? env name).isSome && !isInductiveCtorIdx env name then
          throwError "forbidden @[implemented_by] declaration in {modName}: {name}"
        let axioms ← collectAxioms name
        for ax in axioms do
          if !allowed.contains ax then
            throwError "declaration {name} in {modName} depends on nonstandard axiom {ax}"
        checked := checked + 1
  if modules == 0 || checked == 0 then
    throwError "zero declarations found in PencilSpec modules (modules={modules}, checked={checked})"
  IO.println s!"Verified {checked} declarations across {modules} PencilSpec modules; zero custom axioms, extern/implemented_by, sorryAx, or nonstandard axioms."
LEAN
