#!/usr/bin/env bash
set -euo pipefail

CDPATH='' cd -- "$(dirname -- "$0")"

echo "Building PencilSpec..."
lake build

# Plain identifier paths only, so each maps to exactly one Lean module name.
# NUL-separated so a newline inside a file name cannot split one path into two.
EXPECTED_PATHS=""
while IFS= read -r -d '' path; do
  if [[ ! "$path" =~ ^[A-Za-z_][A-Za-z0-9_]*(/[A-Za-z_][A-Za-z0-9_]*)*\.lean$ ]]; then
    echo "error: Lean source path is not a plain identifier path: $path" >&2
    exit 1
  fi
  EXPECTED_PATHS+="$path"$'\n'
done < <(find PencilSpec.lean PencilSpec -name '*.lean' -print0)
wait "$!" # a find failure (for example an unreadable directory) fails the audit

echo "Auditing every declaration in every PencilSpec module..."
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
  let expected := ((← IO.getEnv "EXPECTED_PATHS").getD "").splitOn "\n" |>.filter (!·.isEmpty)
  let mut audited : Std.HashSet String := {}
  let mut checked : Nat := 0
  for modIdx in [:env.header.moduleNames.size] do
    let modName := env.header.moduleNames[modIdx]!
    if modName == `PencilSpec || (`PencilSpec).isPrefixOf modName then
      audited := audited.insert ("/".intercalate (modName.components.map Name.toString) ++ ".lean")
      let modData := env.header.moduleData[modIdx]!
      for idx in [:modData.constNames.size] do
        let name := modData.constNames[idx]!
        if let .axiomInfo _ := modData.constants[idx]! then
          throwError "custom axiom in {modName}: {name}"
        for ax in ← collectAxioms name do
          if !allowed.contains ax then
            throwError "{name} in {modName} depends on nonstandard axiom {ax}"
        checked := checked + 1
  for path in expected do
    if !audited.contains path then
      throwError "{path} is not imported by PencilSpec.lean, so it was not audited"
  if expected.isEmpty || checked == 0 then
    throwError "nothing to audit"
  IO.println s!"Verified {checked} declarations across {audited.size} modules; only propext, Classical.choice and Quot.sound."
LEAN
