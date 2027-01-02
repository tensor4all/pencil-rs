#!/usr/bin/env bash
set -euo pipefail

CDPATH='' cd -- "$(dirname -- "$0")/.."
[[ -d .lake/packages && -d .lake/build ]] || {
  echo "error: build PencilSpec first so .lake/packages and .lake/build exist" >&2
  exit 1
}

# Not realpath: macOS 12 lacks it.
PACKAGES_DIR=$(CDPATH='' cd -- .lake/packages && pwd -P)
BUILD_DIR=$(CDPATH='' cd -- .lake/build && pwd -P)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/pencil-layer-audit.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

new_case() {
  local dir="$tmp/$1"
  mkdir -p "$dir/.lake/build"
  cp -R PencilSpec PencilSpec.lean PencilSpecTests PencilSpecTests.lean scripts aeneas_kernels.tsv \
    lakefile.toml lake-manifest.json lean-toolchain "$dir/"
  ln -s "$PACKAGES_DIR" "$dir/.lake/packages"
  cp -R "$BUILD_DIR/." "$dir/.lake/build/"
  printf '%s' "$dir"
}

# write_mod <dir> <Root/Path> <body>: add a module; `import` lines of the root are added by add_import.
write_mod() {
  mkdir -p "$1/$(dirname -- "$2")"
  printf '%s\n' "$3" > "$1/$2.lean"
}

add_import() {
  printf '\nimport %s\n' "${2//\//.}" >> "$1/${2%%/*}.lean"
}

expect_rejected() {
  local name=$1 dir=$2 diagnostic=$3
  if (cd "$dir" && SKIP_IMPL_COVERAGE=1 SKIP_LAYER_MUTATIONS=1 SKIP_RUST_HASH_CHECK=1 bash scripts/verify_lean.sh) \
    >"$tmp/$name.out" 2>&1; then
    printf 'Lean module audit accepted mutation %s\n' "$name" >&2
    exit 1
  fi
  if ! grep -F -- "$diagnostic" "$tmp/$name.out" >/dev/null; then
    printf 'mutation %s failed with unexpected diagnostic:\n' "$name" >&2
    tail -30 "$tmp/$name.out" >&2
    exit 1
  fi
  printf '%s: rejected (%s)\n' "$name" "$diagnostic"
  rm -rf -- "$dir"
}

# reject <name> <Root/Path> <diagnostic> <imports> <inside namespace> [after namespace]
reject() {
  local dir ns="${2//\//.}"
  dir=$(new_case "$1")
  write_mod "$dir" "$2" "$4"$'\n'"namespace $ns"$'\n'"$5"$'\n'"end $ns"$'\n'"${6:-}"
  add_import "$dir" "$2"
  expect_rejected "$1" "$dir" "$3"
}

# Source scans. They run before the build, so these cases need no Lean: one copy of the sources.
scan_dir="$tmp/scan"
mkdir -p "$scan_dir"
cp -R PencilSpec PencilSpec.lean PencilSpecTests PencilSpecTests.lean scripts aeneas_kernels.tsv "$scan_dir/"

# expect_scan_rejected <diagnostic> <what was added>
expect_scan_rejected() {
  if (cd "$scan_dir" && SKIP_RUST_HASH_CHECK=1 bash scripts/verify_lean.sh) >"$tmp/scan.out" 2>&1 ||
    ! grep -F "error: $1" "$tmp/scan.out" >/dev/null; then
    printf 'source scan did not reject: %s\n' "$2" >&2
    tail -5 "$tmp/scan.out" >&2
    exit 1
  fi
}

while IFS= read -r line; do
  printf '%s\n' "$line" > "$scan_dir/PencilSpecTests/Token.lean"
  expect_scan_rejected 'forbidden token in the Lean sources' "$line"
done <<'TOKENS'
theorem bad : False := sorry
def s : String := s!"{(sorry : Nat)}"
theorem bad : False := by admit
theorem native : 1 = 1 := by native_decide
theorem native : 1 = 1 := by decide +native
theorem native : 1 = 1 := by bv_decide
#check Lean.ofReduceBool
#check Lean.ofReduceNat
def injected := Lean.importModules
def injected := Lean.addDecl
set_option debug.skipKernelTC true
run_cmd Lean.Elab.Command.liftCoreM (pure ())
run_elab pure ()
elab_rules : tactic | `(tactic| skip) => pure ()
#eval 1
#guard_msgs (drop warning) in
TOKENS
printf 'set_option pp.all true in example : True := trivial\n' > "$scan_dir/PencilSpecTests/Token.lean"
expect_scan_rejected "forbidden 'example' in PencilSpecTests" example
mv "$scan_dir/PencilSpecTests/Token.lean" "$scan_dir/PencilSpecTests/Token.inc"
ln -s Token.inc "$scan_dir/PencilSpecTests/Token.lean"
expect_scan_rejected 'symbolic link in the Lean sources' 'a linked source'
rm "$scan_dir/PencilSpecTests/Token.lean" "$scan_dir/PencilSpecTests/Token.inc"
for root in PencilSpec PencilSpecTests; do
  printf 'set_option maxHeartbeats 0\n' >> "$scan_dir/$root.lean"
  expect_scan_rejected 'root file must be import-only' "$root.lean option"
  cp "$root.lean" "$scan_dir/$root.lean"
done
mkdir "$scan_dir/bin"
printf '#!/bin/sh\nexit 2\n' > "$scan_dir/bin/grep"
chmod +x "$scan_dir/bin/grep"
PATH="$scan_dir/bin:$PATH" SKIP_RUST_HASH_CHECK=1 bash "$scan_dir/scripts/verify_lean.sh" >"$tmp/scan.out" 2>&1 || true
grep -F 'error: forbidden token in the Lean sources (grep status 2)' "$tmp/scan.out" >/dev/null || {
  echo 'source scan accepted a failing grep' >&2; exit 1; }
rm -rf -- "$scan_dir"
printf 'source scans: rejected\n'

# Layer order, module coverage and root files.
reject spec_to_algorithm PencilSpec/Spec/Bad \
  'reverse layer dependency: PencilSpec.Spec.Bad -> PencilSpec.Algorithm.Array.ArrayLayout' \
  'import PencilSpec.Algorithm.Array.ArrayLayout' ''
reject algorithm_to_impl PencilSpec/Algorithm/Bad \
  'reverse layer dependency: PencilSpec.Algorithm.Bad -> PencilSpec.Impl.ScalarKernel' \
  'import PencilSpec.Impl.ScalarKernel' ''
reject out_of_layer PencilSpec/Outside/Bad 'out-of-layer Lean module: PencilSpec.Outside.Bad' '' ''
reject layer_without_module PencilSpec/Spec 'out-of-layer Lean module: PencilSpec.Spec' '' ''
case_dir=$(new_case orphan)
write_mod "$case_dir" PencilSpec/Impl/Orphan ''
expect_rejected orphan "$case_dir" 'PencilSpec/Impl/Orphan.lean is not imported by PencilSpec.lean'
case_dir=$(new_case reverse_root_import)
printf '\nimport PencilSpecTests\n' >> "$case_dir/PencilSpec.lean"
expect_rejected reverse_root_import "$case_dir" 'PencilSpec imports PencilSpecTests'
case_dir=$(new_case tests_transitive_algorithm)
write_mod "$case_dir" PencilSpecTests/Bridge 'import PencilSpec.Algorithm.Array.ArrayLayout'
write_mod "$case_dir" PencilSpecTests/Forbidden 'import PencilSpecTests.Bridge'
add_import "$case_dir" PencilSpecTests/Forbidden
expect_rejected tests_transitive_algorithm "$case_dir" \
  'PencilSpecTests depends on a non-Spec module: PencilSpec.Algorithm.Array.ArrayLayout'

# Axioms and `sorry` that the token scan cannot see.
reject custom_axiom PencilSpec/Impl/BadAxiom 'custom axiom in PencilSpec.Impl.BadAxiom' '' 'axiom bad : False'
reject imported_axiom PencilSpec/Impl/UsesAxiom \
  'depends on nonstandard axiom Aeneas.Std.core.panic.panic_info.PanicInfo' 'import Aeneas' \
  'def bad : Type := Aeneas.Std.core.panic.panic_info.PanicInfo'
reject build_warning_sorry PencilSpec/Impl/WarnSorry 'Lean build reported declaration uses sorry' '' \
  'example : False := by stop trivial'

# Declarations outside their module's namespace, including names that look generated.
reject out_of_namespace PencilSpec/Impl/Escaped \
  'declaration outside module namespace in PencilSpec.Impl.Escaped: Rogue.escaped' '' '' 'def Rogue.escaped : Nat := 0'
reject forged_eq_lemma PencilSpec/Impl/ForgedEq \
  'declaration outside module namespace in PencilSpec.Impl.ForgedEq: PencilSpec.Spec.Fft.Dft.dft.congr_eq_987654' \
  'import PencilSpec.Spec.Fft.Dft' '' 'theorem PencilSpec.Spec.Fft.Dft.dft.congr_eq_987654 : 0 = 0 := rfl'
reject forged_macro_instance PencilSpec/Impl/MacroForged \
  'declaration outside module namespace in PencilSpec.Impl.MacroForged: PencilSpec.Spec.Fft.Dft.forged' \
  'import PencilSpec.Spec.Fft.Dft' 'macro "emit_forged" i:ident : command => `(def $i:ident : Nat := 0)' \
  'emit_forged PencilSpec.Spec.Fft.Dft.forged'
case_dir=$(new_case parent_child_namespace)
write_mod "$case_dir" PencilSpecTests/Parent/Child 'def PencilSpecTests.Parent.Child.real : Nat := 0'
write_mod "$case_dir" PencilSpecTests/Parent \
  $'import PencilSpecTests.Parent.Child\ndef PencilSpecTests.Parent.Child.injected : Nat := 0'
add_import "$case_dir" PencilSpecTests/Parent
expect_rejected parent_child_namespace "$case_dir" \
  'declaration outside module namespace in PencilSpecTests.Parent: PencilSpecTests.Parent.Child.injected'
# The registry, not an inherited variable, names the modules that may hold Aeneas instances.
AENEAS_EXTRACTED_MODULES=PencilSpec.Impl.ForgedEnv reject forged_discriminant PencilSpec/Impl/ForgedEnv \
  'declaration outside module namespace in PencilSpec.Impl.ForgedEnv:' 'import Aeneas' \
  $'@[discriminant isize]\ninductive Tag where | a'

# In a registered kernel only the generated instance itself is exempt.
case_dir=$(new_case misplaced_discriminant)
printf 'forged_kernel\tcrates/pencil-array/src/forged_kernel.rs\n' >> "$case_dir/aeneas_kernels.tsv"
write_mod "$case_dir" PencilSpec/Impl/ForgedKernel 'import Aeneas
namespace PencilSpec.Impl.ForgedKernel
@[discriminant isize]
inductive Tag where | a
end PencilSpec.Impl.ForgedKernel
def misplaced : Aeneas.Std.Discriminant PencilSpec.Impl.ForgedKernel.Tag Aeneas.Std.Isize := inferInstance'
add_import "$case_dir" PencilSpec/Impl/ForgedKernel
expect_rejected misplaced_discriminant "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.ForgedKernel: misplaced'

case_dir=$(new_case unimported_registered_kernel)
printf 'unimported_kernel\tcrates/pencil-array/src/unimported_kernel.rs\n' >> "$case_dir/aeneas_kernels.tsv"
expect_rejected unimported_registered_kernel "$case_dir" \
  'registered Aeneas module PencilSpec.Impl.UnimportedKernel is not reachable from PencilSpec.lean'
reject tests_extra_theorem PencilSpecTests/Extra 'expected 195 soundness theorems, found 196' '' \
  'private theorem extra : True := trivial'

# An Impl theorem cannot name a private Algorithm definition, and a public one needs a ledger row,
# even if its name looks generated.
case_dir=$(new_case hidden_algorithm_def)
cp impl_coverage.tsv impl_coverage_pairs.tsv impl_coverage_finals.tsv "$case_dir/"
add_import "$case_dir" PencilSpec/Algorithm/Hidden
expect_ledger_rejected() {
  write_mod "$case_dir" PencilSpec/Algorithm/Hidden "$2"
  if (cd "$case_dir" && lake build PencilSpec && bash scripts/impl_coverage_audit.sh) >"$tmp/hidden.out" 2>&1 ||
    ! grep -E "$3" "$tmp/hidden.out" >/dev/null; then
    echo "$1: not rejected" >&2; tail -20 "$tmp/hidden.out" >&2; exit 1
  fi
  printf '%s: rejected\n' "$1"
}
expect_ledger_rejected private_algorithm_def $'def PencilSpec.Algorithm.Hidden.parent : Nat := 0\nprivate def PencilSpec.Algorithm.Hidden.parent.match_5 : Nat := 0' \
  'private definitions in Algorithm.*Hidden\.parent\.match_5'
expect_ledger_rejected unlisted_algorithm_def $'import PencilSpec.Algorithm.Io.IoControls\ndef PencilSpec.Algorithm.Io.IoControls.SerialLayoutError.below_limit : Nat := 0' \
  'missing from the ledger: .*SerialLayoutError\.below_limit'
rm -rf -- "$case_dir"

# Protocol statement mutations preserving the layer graph.
protocol_case() {
  local dir
  dir=$(new_case "$1")
  python3 - "$dir/PencilSpec/$2.lean" "$3" "$4" <<'PY'
import sys
from pathlib import Path
path, old, new = sys.argv[1:]
text = Path(path).read_text()
if text.count(old) != 1:
    raise SystemExit(f"expected one mutation site in {path}: {old}")
Path(path).write_text(text.replace(old, new))
PY
  expect_rejected "$1" "$dir" "$5"
}

protocol_case missing_witness Algorithm/Array/P2pOverlap/Witnesses \
  'theorem p2p_ok :' 'theorem dropped_ok :' 'Witnesses.p2p_ok'
protocol_case extra_premise Algorithm/Array/P2pOverlap/Progress \
  'theorem eventually_done' 'theorem eventually_done (_extra : False)' 'Application type mismatch'
protocol_case immediate_progress Spec/Protocol \
  '∀ i, ∃ j ≥ i, ¬ p.Enabled (x j) ∨ p.Moves (x j) (x (j+1))' \
  '∀ i, p.Enabled (x i) → p.Moves (x i) (x (i+1))' \
  'once.Moves (delayed (n + 1) i)'
