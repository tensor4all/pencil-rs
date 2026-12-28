#!/usr/bin/env bash
set -euo pipefail

CDPATH='' cd -- "$(dirname -- "$0")"
[[ -d .lake/packages && -d .lake/build ]] || {
  echo "error: build PencilSpec first so .lake/packages and .lake/build exist" >&2
  exit 1
}

# Not realpath: macOS 12 lacks it.
PACKAGES_DIR=$(CDPATH='' cd -- .lake/packages && pwd -P)
BUILD_DIR=$(CDPATH='' cd -- .lake/build && pwd -P)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/pencil-layer-audit.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

# macOS has shasum instead of sha256sum; both print `<digest>  <path>`.
sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"; else shasum -a 256 "$@"; fi
}

new_static_case() {
  local dir="$tmp/$1"
  mkdir -p "$dir"
  cp -R PencilSpec PencilSpec.lean PencilSpecTests PencilSpecTests.lean audit_layers.py "$dir/"
  printf '%s' "$dir"
}

new_case() {
  local dir
  dir=$(new_static_case "$1")
  mkdir -p "$dir/.lake/build"
  cp verify_lean.sh aeneas_kernels.tsv aeneas_registry.py lakefile.toml lake-manifest.json lean-toolchain "$dir/"
  ln -s "$PACKAGES_DIR" "$dir/.lake/packages"
  cp -R "$BUILD_DIR/." "$dir/.lake/build/"
  printf '%s' "$dir"
}

write_test_mod() {
  write_mod "$1" "$2" "$3" "${4:-1}" PencilSpecTests
}

bypass_static_audit() {
  : > "$1/audit_layers.py"
}

write_mod() {
  local dir=$1 stem=$2 body=${3:--} add_import=${4:-1} root=${5:-PencilSpec}
  mkdir -p "$dir/$root/$(dirname -- "$stem")"
  if [[ "$body" == - ]]; then
    cat > "$dir/$root/$stem.lean"
  else
    printf '%s\n' "$body" > "$dir/$root/$stem.lean"
  fi
  if [[ "$add_import" == 1 ]]; then
    printf '\nimport %s.%s\n' "$root" "${stem//\//.}" >> "$dir/$root.lean"
  fi
}

expect_rejected() {
  check_rejection "$1" "$2" "$3" "${4:-}" env SKIP_IMPL_COVERAGE=1 bash verify_lean.sh
}

expect_static_rejected() {
  check_rejection "$1" "$2" "$3" "${4:-}" python3 -B audit_layers.py
}

check_rejection() {
  local name=$1 dir=$2 diagnostic=$3 edge=${4:-}
  if (cd "$dir" && SKIP_LAYER_MUTATIONS=1 SKIP_RUST_HASH_CHECK=1 "${@:5}") >"$tmp/$name.out" 2>&1; then
    printf 'Lean module audit accepted mutation %s\n' "$name" >&2
    exit 1
  fi
  if ! grep -F "$diagnostic" "$tmp/$name.out" | grep -F -- "$edge" >/dev/null; then
    printf 'mutation %s failed with unexpected diagnostic:\n' "$name" >&2
    tail -30 "$tmp/$name.out" >&2
    exit 1
  fi
  printf '%s: rejected (%s)\n' "$name" "$diagnostic"
  rm -rf -- "$dir"
}

reject_mod() {
  local name=$1 stem=$2 add_import=$3 diag=$4 edge=$5 body=$6 dir
  dir=$(new_static_case "$name")
  write_mod "$dir" "$stem" "$body" "$add_import"
  expect_static_rejected "$name" "$dir" "$diag" "$edge"
}

reject_test_mod() {
  local name=$1 stem=$2 diag=$3 edge=$4 body=$5 dir
  dir=$(new_static_case "$name")
  write_test_mod "$dir" "$stem" "$body" 0
  expect_static_rejected "$name" "$dir" "$diag" "$edge"
}

reject_ns() {
  local name=$1 stem=$2 diag=$3 edge=$4 hdr=$5 inside=$6 after=${7:-} ns dir
  ns="PencilSpec.${stem//\//.}"
  dir=$(new_case "$name")
  write_mod "$dir" "$stem" \
    "${hdr:+$hdr$'\n'}namespace $ns${inside:+$'\n'$inside}"$'\n'"end $ns${after:+$'\n'$after}"
  expect_rejected "$name" "$dir" "$diag" "$edge"
}

reject_static_ns() {
  local name=$1 stem=$2 diag=$3 edge=$4 hdr=$5 inside=$6 ns
  ns="PencilSpec.${stem//\//.}"
  reject_mod "$name" "$stem" 1 "$diag" "$edge" \
    "${hdr:+$hdr$'\n'}namespace $ns"$'\n'"$inside"$'\n'"end $ns"
}

reject_outside_ns() {
  local name=$1 stem=$2 edge=$3 hdr=$4 inside=$5 after=${6:-}
  reject_ns "$name" "$stem" "declaration outside module namespace in PencilSpec.${stem//\//.}:" \
    "$edge" "$hdr" "$inside" "$after"
}

# 1. Valid forward wrappers (Algorithm -> Spec, Impl -> Algorithm) and string/brace cases.
case_dir=$(new_case valid_wrappers)
write_mod "$case_dir" Algorithm/SpecWrapper <<'LEAN'
import PencilSpec.Spec.Fft.Dft
namespace PencilSpec.Algorithm.SpecWrapper
def id! (x : String) : String := x
def addDecl' : Nat := 0
def addDeclα : Nat := 0
namespace Helper
def «s!» (x : String) : String := x
end Helper
def sampleBrace : String := s! "{let _ := '{'; (1 : Nat)}"
def sampleNonInterp : String := id! "{"
def sampleQualifiedS : String := Helper.s! "{"
end PencilSpec.Algorithm.SpecWrapper
LEAN
write_mod "$case_dir" Impl/AlgorithmWrapper \
  $'import PencilSpec.Algorithm.Array.ArrayLayout\nnamespace PencilSpec.Impl.AlgorithmWrapper\nend PencilSpec.Impl.AlgorithmWrapper'
if (cd "$case_dir" && SKIP_IMPL_COVERAGE=1 SKIP_LAYER_MUTATIONS=1 SKIP_RUST_HASH_CHECK=1 bash verify_lean.sh) >"$tmp/valid_wrappers.out" 2>&1; then
  printf 'valid_wrappers: accepted by moduleData imports\n'
  rm -rf -- "$case_dir"
else
  printf 'valid_wrappers were rejected:\n' >&2
  tail -30 "$tmp/valid_wrappers.out" >&2
  exit 1
fi

# 2-4. Reverse and transitive layer dependencies.
reject_ns spec_to_algorithm Spec/BadSpec 'transitive reverse layer dependency:' \
  'PencilSpec.Spec.BadSpec -> PencilSpec.Algorithm.Array.ArrayLayout' 'import PencilSpec.Algorithm.Array.ArrayLayout' ''

# A private Algorithm definition cannot be named by an Impl theorem. impl_coverage_audit.sh rejects it
# with this static scan before any Lean step, so the case needs no Lean build (macOS time budget).
case_dir=$(new_static_case private_algorithm_def)
cp impl_coverage_count.py "$case_dir/"
python3 -B - "$case_dir/PencilSpec/Algorithm/Array/ArrayLayout.lean" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
end = "end PencilSpec.Algorithm.Array.ArrayLayout"
p.write_text(p.read_text().replace(end, "private def hiddenHelper : Nat := 0\n\n" + end))
PY
check_rejection private_algorithm_def "$case_dir" 'private definitions in Algorithm' '' \
  python3 -B impl_coverage_count.py --private

# A same-name theorem change: the audit rejects the stale statement snapshot, and once the snapshot
# is regenerated the ratchet asks for a statement-changed entry.
case_dir=$(new_case final_statement_change)
cp impl_coverage.tsv impl_coverage_pairs.tsv impl_coverage_finals.tsv impl_coverage_changes.tsv \
  impl_coverage_audit.sh impl_coverage_count.py ledger_ratchet.py "$case_dir/"
python3 -B - "$case_dir/impl_coverage.tsv" <<'PY'
import sys
p = sys.argv[1]
decl = "PencilSpec.Algorithm.Array.ArrayLayout.floorPartition1D"
kernel = ("PencilSpec.Impl.ScalarKernel.partition_range_bounds="
          "crates/pencil-array/src/scalar_kernel.rs::partition_range_bounds")
final = "PencilSpec.Impl.Array.ScalarKernelRefinement.partition_range_bounds_refines_spec"
lines = open(p).read().splitlines()
cols = lines[0].split("\t")
out = [lines[0]]
for line in lines[1:]:
    cells = line.split("\t") + [""] * (len(cols) - len(line.split("\t")))
    row = dict(zip(cols, cells))
    if row["decl"] == decl:
        row.update({"class": "rust", "status": "refined", "entry": "pencil_array::partition_range",
                    "observation": "result", "domain": "all", "kernels": kernel, "final": final,
                    "test": "crates/pencil-array/tests/geometry.rs::fixture", "note": "fixture"})
    out.append("\t".join(row[c] for c in cols))
open(p, "w").write("\n".join(out) + "\n")
PY
(cd "$case_dir" && bash impl_coverage_audit.sh --update-finals >"$tmp/final_statement_change.out" 2>&1) || {
  echo "final_statement_change: snapshot generation failed" >&2; tail -20 "$tmp/final_statement_change.out" >&2; exit 1; }
cp "$case_dir/impl_coverage_finals.tsv" "$tmp/finals.before"
python3 -B - "$case_dir/PencilSpec/Impl/Array/ScalarKernelRefinement.lean" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
old = ("theorem partition_range_bounds_refines_spec\n    (length parts coordinate : Std.Usize)\n"
       "    (hparts : 0 < parts.val) (hcoord : coordinate.val < parts.val) :")
assert old in p.read_text()
p.write_text(p.read_text().replace(old, old[:-2] + " (_hfix : True) :"))
PY
(cd "$case_dir" && lake build PencilSpec >"$tmp/final_statement_change.build" 2>&1) || {
  echo "final_statement_change: rebuild failed" >&2; tail -20 "$tmp/final_statement_change.build" >&2; exit 1; }
if (cd "$case_dir" && bash impl_coverage_audit.sh >"$tmp/final_statement_change.out" 2>&1) ||
    ! grep -F 'impl_coverage_finals.tsv does not match' "$tmp/final_statement_change.out" >/dev/null; then
  echo "final_statement_change: the stale snapshot was not rejected" >&2; exit 1
fi
(cd "$case_dir" && bash impl_coverage_audit.sh --update-finals >/dev/null 2>&1)
repo="$tmp/final_statement_repo"
mkdir -p "$repo/spec"
cp "$case_dir/impl_coverage.tsv" "$case_dir/impl_coverage_pairs.tsv" "$case_dir/impl_coverage_changes.tsv" \
  "$case_dir/ledger_ratchet.py" "$repo/spec/"
cp "$tmp/finals.before" "$repo/spec/impl_coverage_finals.tsv"
(cd "$repo" && git init -q && git -c user.name=t -c user.email=t@t add -A &&
  git -c user.name=t -c user.email=t@t commit -qm base)
cp "$case_dir/impl_coverage_finals.tsv" "$repo/spec/impl_coverage_finals.tsv"
if (cd "$repo" && env -u GITHUB_BASE_REF -u GITHUB_EVENT_BEFORE -u GITHUB_REF \
    python3 -B spec/ledger_ratchet.py --base HEAD >"$tmp/final_statement_ratchet.out" 2>&1) ||
    ! grep -F 'statement-changed' "$tmp/final_statement_ratchet.out" >/dev/null; then
  echo "final_statement_change: the ratchet accepted a changed statement" >&2
  cat "$tmp/final_statement_ratchet.out" >&2; exit 1
fi
printf 'final_statement_change: stale snapshot rejected, ratchet requires statement-changed\n'
rm -rf -- "$case_dir" "$repo"

case_dir=$(new_case algorithm_to_impl)
write_mod "$case_dir" Impl/Stub $'import PencilSpec.Algorithm.Array.ArrayLayout\nnamespace PencilSpec.Impl.Stub\nend PencilSpec.Impl.Stub'
write_mod "$case_dir" Algorithm/BadAlgo $'import PencilSpec.Impl.Stub\nnamespace PencilSpec.Algorithm.BadAlgo\nend PencilSpec.Algorithm.BadAlgo'
expect_rejected algorithm_to_impl "$case_dir" 'transitive reverse layer dependency:' \
  'PencilSpec.Algorithm.BadAlgo -> PencilSpec.Impl.Stub'

case_dir=$(new_case via_intermediary)
write_mod "$case_dir" Impl/Stub $'import PencilSpec.Algorithm.Array.ArrayLayout\nnamespace PencilSpec.Impl.Stub\nend PencilSpec.Impl.Stub' 0
write_mod "$case_dir" Algorithm/Bridge $'import PencilSpec.Impl.Stub\nnamespace PencilSpec.Algorithm.Bridge\nend PencilSpec.Algorithm.Bridge' 0
write_mod "$case_dir" Spec/Bridge $'import PencilSpec.Algorithm.Bridge\nnamespace PencilSpec.Spec.Bridge\nend PencilSpec.Spec.Bridge'
expect_rejected via_intermediary "$case_dir" 'transitive Spec-to-Impl dependency:' \
  'PencilSpec.Spec.Bridge -> PencilSpec.Algorithm.Bridge -> PencilSpec.Impl.Stub'

# 5-8. Orphan, out-of-layer path, wrong namespace, and comment-only namespace.
case_dir=$(new_case orphan)
write_mod "$case_dir" Impl/Orphan \
  $'namespace PencilSpec.Impl.Orphan\nend PencilSpec.Impl.Orphan' 0
bypass_static_audit "$case_dir"
expect_rejected orphan "$case_dir" \
  'PencilSpec/Impl/Orphan.lean is not imported by PencilSpec.lean'
reject_mod out_of_layer Outside/Bad 0 'out-of-layer module path:' '' \
  $'namespace PencilSpec.Outside.Bad\nend PencilSpec.Outside.Bad'
reject_mod wrong_namespace Spec/BadNs 0 'out-of-layer namespace:' '' \
  $'namespace PencilSpec\nend PencilSpec'
reject_mod comment_only_namespace Impl/CommentNs 1 'out-of-layer namespace:' '' \
  $'/-\nnamespace PencilSpec.Impl.CommentNs\n-/\ndef Rogue.x : Nat := 0'

# 9-21. Out-of-namespace declarations, sorry/guard_msgs/metaprogramming checks, and forged aux lemmas.
reject_outside_ns out_of_namespace_decl Impl/EscapedDecl 'Rogue.escaped' '' '' 'def Rogue.escaped : Nat := 0'
reject_static_ns anonymous_example_sorry Impl/AnonSorry "forbidden 'sorry' or 'admit'" '' '' 'example : False := sorry'
reject_outside_ns underscore_outside_namespace Impl/UnderscoreEscape 'Rogue._escaped' '' '' 'def Rogue._escaped : Nat := 0'
reject_outside_ns fake_imported_eq_def Impl/FakeEqDef 'PencilSpec.Spec.Fft.Dft.injected.eq_def' \
  'import PencilSpec.Spec.Fft.Dft' '' 'def PencilSpec.Spec.Fft.Dft.injected.eq_def : Nat := 0'
reject_static_ns interpolated_sorry Impl/InterpSorry "forbidden 'sorry' or 'admit'" '' '' 'example : String := s!"{(sorry : Nat)}"'

case_dir=$(new_case build_warning_sorry)
write_mod "$case_dir" Impl/WarnSorry $'namespace PencilSpec.Impl.WarnSorry\nexample : False := sorry\nend PencilSpec.Impl.WarnSorry'
bypass_static_audit "$case_dir"
expect_rejected build_warning_sorry "$case_dir" "Lean build reported declaration uses sorry"

reject_static_ns spaced_interp_char_sorry Impl/SpacedInterpSorry "forbidden 'sorry' or 'admit'" '' '' \
  $'example : String := s! "{let _ := \'}\'; (sorry : Nat)}"'
reject_static_ns guard_msgs_forbidden Impl/GuardMsgs "forbidden '#guard_msgs'" '' '' \
  $'#guard_msgs (drop warning) in\nexample : Nat := 0'
reject_outside_ns forged_eq_suffix Impl/ForgedEq 'PencilSpec.Spec.Fft.Dft.dft.eq_forged' \
  'import PencilSpec.Spec.Fft.Dft' '' 'theorem PencilSpec.Spec.Fft.Dft.dft.eq_forged : True := trivial'
reject_outside_ns forged_else_eq Impl/ForgedElseEq 'PencilSpec.Spec.Fft.Dft.dft.else_eq' \
  'import PencilSpec.Spec.Fft.Dft' '' 'theorem PencilSpec.Spec.Fft.Dft.dft.else_eq : 0 = 0 := rfl'
reject_outside_ns forged_congr_eq_with_range Impl/ForgedCongrEq 'PencilSpec.Spec.Fft.Dft.dft.congr_eq_987654' \
  'import PencilSpec.Spec.Fft.Dft' '#check @PencilSpec.Spec.Fft.Dft.dft' 'theorem PencilSpec.Spec.Fft.Dft.dft.congr_eq_987654 : 0 = 0 := rfl'
reject_outside_ns forged_sparse_else_eq_with_range Impl/ForgedSparseElseEq 'PencilSpec.Spec.Fft.Dft.dft._sparseCasesOn_999.else_eq' \
  'import PencilSpec.Spec.Fft.Dft' '#check @PencilSpec.Spec.Fft.Dft.dft' 'theorem PencilSpec.Spec.Fft.Dft.dft._sparseCasesOn_999.else_eq : 0 = 0 := rfl'
reject_static_ns comment_between_s_bang_and_quote Impl/CommentSBang "forbidden 'sorry' or 'admit'" '' '' \
  'example : String := s! /- comment -/ "{(sorry : Nat)}"'
reject_static_ns metaprogramming_add_decl Impl/MetaInject 'forbidden metaprogramming declaration hook' '' \
  'import Lean' 'run_cmd Lean.Elab.Command.liftCoreM (pure ())'

# Static checks cover both roots without copying Lean build artifacts.
reject_test_mod tests_example Example "forbidden 'example'" '' \
  $'namespace PencilSpecTests.Example\nexample : True := trivial\nend PencilSpecTests.Example'
reject_test_mod tests_native_decide NativeDecide "forbidden metaprogramming or native reduction token" '' \
  $'namespace PencilSpecTests.NativeDecide\ntheorem native : 1 = 1 := by native_decide\nend PencilSpecTests.NativeDecide'
reject_test_mod tests_bv_decide BvDecide "forbidden metaprogramming or native reduction token" '' \
  $'namespace PencilSpecTests.BvDecide\ntheorem native : 1 = 1 := by bv_decide\nend PencilSpecTests.BvDecide'
reject_test_mod tests_reduce_bool ReduceBool "forbidden metaprogramming or native reduction token" '' \
  $'namespace PencilSpecTests.ReduceBool\n#check Lean.ofReduceBool\nend PencilSpecTests.ReduceBool'
reject_test_mod tests_reduce_nat ReduceNat "forbidden metaprogramming or native reduction token" '' \
  $'namespace PencilSpecTests.ReduceNat\n#check Lean.ofReduceNat\nend PencilSpecTests.ReduceNat'
reject_test_mod tests_native_code NativeCode "forbidden metaprogramming or native reduction token" '' \
  $'namespace PencilSpecTests.NativeCode\ndef forbidden : Nat := 1 + native\nend PencilSpecTests.NativeCode'
reject_test_mod tests_eval Eval "forbidden metaprogramming or native reduction token" '' \
  $'namespace PencilSpecTests.Eval\n#eval 1\nend PencilSpecTests.Eval'
reject_test_mod tests_import_modules ImportModules "forbidden metaprogramming or native reduction token" '' \
  $'namespace PencilSpecTests.ImportModules\ndef injected := Lean.importModules\nend PencilSpecTests.ImportModules'
reject_test_mod tests_sorry Sorry "forbidden 'sorry' or 'admit'" '' \
  $'namespace PencilSpecTests.Sorry\ntheorem bad : False := sorry\nend PencilSpecTests.Sorry'
reject_test_mod tests_public_import PublicImport \
  'PencilSpecTests may import only PencilSpec.Spec.*' '' \
  $'public import PencilSpec.Algorithm.Array.ArrayLayout\nnamespace PencilSpecTests.PublicImport\nend PencilSpecTests.PublicImport'
reject_test_mod tests_meta_import MetaImport \
  'PencilSpecTests may import only PencilSpec.Spec.*' '' \
  $'meta import PencilSpec.Impl.ScalarKernel\nnamespace PencilSpecTests.MetaImport\nend PencilSpecTests.MetaImport'
reject_test_mod tests_import_all ImportAll \
  'PencilSpecTests may import only PencilSpec.Spec.*' '' \
  $'import all PencilSpec\nnamespace PencilSpecTests.ImportAll\nend PencilSpecTests.ImportAll'
case_dir=$(new_static_case spec_root_namespace)
printf '\nnamespace PencilSpec\nend PencilSpec\n' >> "$case_dir/PencilSpec.lean"
expect_static_rejected spec_root_namespace "$case_dir" 'root file must be import-only'
case_dir=$(new_static_case tests_root_declaration_static)
printf '\ndef escaped : Nat := 0\n' >> "$case_dir/PencilSpecTests.lean"
expect_static_rejected tests_root_declaration_static "$case_dir" 'root file must be import-only'

# 22-26. Root-level instance and Aeneas Discriminant exception boundaries.
reject_outside_ns forged_root_instance_impl Impl/ForgedInst '' '' 'inductive Tag where | a' \
  'instance : Inhabited PencilSpec.Impl.ForgedInst.Tag := ⟨.a⟩'
reject_outside_ns forged_discriminant_in_algorithm Algorithm/ForgedDiscr '' 'import Aeneas' \
  $'@[discriminant isize]\ninductive Tag where | a'

case_dir=$(new_case forged_discriminant_other_module)
write_mod "$case_dir" Impl/OtherEnum $'namespace PencilSpec.Impl.OtherEnum\ninductive Tag where | a\nend PencilSpec.Impl.OtherEnum'
write_mod "$case_dir" Impl/ForgedOtherDiscr <<'LEAN'
import Aeneas
import PencilSpec.Impl.OtherEnum
namespace PencilSpec.Impl.ForgedOtherDiscr
end PencilSpec.Impl.ForgedOtherDiscr
instance instForgedOtherDiscr : Aeneas.Std.Discriminant PencilSpec.Impl.OtherEnum.Tag Aeneas.Std.Isize where
  read_discriminant _ := 0#isize
LEAN
expect_rejected forged_discriminant_other_module "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.ForgedOtherDiscr:' 'instForgedOtherDiscr'

reject_outside_ns forged_handwritten_local_discriminant Impl/HandwrittenLocalDiscr 'instHandwrittenLocalDiscr' \
  'import Aeneas' 'inductive Tag where | a' \
  $'instance instHandwrittenLocalDiscr : Aeneas.Std.Discriminant PencilSpec.Impl.HandwrittenLocalDiscr.Tag Aeneas.Std.Isize where\n  read_discriminant _ := 0#isize'

case_dir=$(new_case forged_discriminant_child_module)
write_mod "$case_dir" Impl/DiscrParent/Child \
  $'namespace PencilSpec.Impl.DiscrParent.Child\ninductive Tag where | a\nend PencilSpec.Impl.DiscrParent.Child'
write_mod "$case_dir" Impl/DiscrParent <<'LEAN'
import Aeneas
import PencilSpec.Impl.DiscrParent.Child
namespace PencilSpec.Impl.DiscrParent
end PencilSpec.Impl.DiscrParent
instance instForgedChildDiscr : Aeneas.Std.Discriminant PencilSpec.Impl.DiscrParent.Child.Tag Aeneas.Std.Isize where
  read_discriminant _ := 0#isize
LEAN
expect_rejected forged_discriminant_child_module "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.DiscrParent:' 'instForgedChildDiscr'

# Dynamic audits must still reject these mutations when the static checker is bypassed.
case_dir=$(new_case reverse_root_import)
printf '\nimport PencilSpecTests\n' >> "$case_dir/PencilSpec.lean"
bypass_static_audit "$case_dir"
expect_rejected reverse_root_import "$case_dir" 'PencilSpec imports PencilSpecTests'

for dependency in PencilSpec.Algorithm.Array.ArrayLayout PencilSpec.Impl.ScalarKernel PencilSpec; do
  for route in direct transitive; do
    name="tests_${route}_${dependency}"
    case_dir=$(new_case "$name")
    target=$dependency
    chain=$dependency
    if [[ "$route" == transitive ]]; then
      write_test_mod "$case_dir" Bridge "import $dependency" 0
      target=PencilSpecTests.Bridge
      chain="$target -> $dependency"
    fi
    write_test_mod "$case_dir" Forbidden "import $target"
    bypass_static_audit "$case_dir"
    expect_rejected "$name" "$case_dir" 'PencilSpecTests transitive non-Spec dependency:' \
      "PencilSpecTests.Forbidden -> $chain"
  done
done

case_dir=$(new_case tests_root_declaration_dynamic)
printf '\ndef escaped : Nat := 0\n' >> "$case_dir/PencilSpecTests.lean"
bypass_static_audit "$case_dir"
expect_rejected tests_root_declaration_dynamic "$case_dir" 'root module must be import-only'

case_dir=$(new_case tests_build_warning_sorry)
write_test_mod "$case_dir" BuildSorry \
  $'namespace PencilSpecTests.BuildSorry\ntheorem bad : False := by sorry\nend PencilSpecTests.BuildSorry'
bypass_static_audit "$case_dir"
expect_rejected tests_build_warning_sorry "$case_dir" \
  'Lean build reported declaration uses sorry'

case_dir=$(new_case tests_native_decide_axiom)
write_test_mod "$case_dir" NativeDecide \
  $'namespace PencilSpecTests.NativeDecide\ntheorem native : 1 = 1 := by native_decide\nend PencilSpecTests.NativeDecide'
bypass_static_audit "$case_dir"
expect_rejected tests_native_decide_axiom "$case_dir" 'custom axiom in' \
  'PencilSpecTests.NativeDecide'

case_dir=$(new_case tests_out_of_namespace)
write_test_mod "$case_dir" Escaped \
  $'namespace PencilSpecTests.Escaped\nend PencilSpecTests.Escaped\ndef PencilSpec.Spec.Fft.Dft.forgedByTest : Nat := 0'
bypass_static_audit "$case_dir"
expect_rejected tests_out_of_namespace "$case_dir" \
  'declaration outside module namespace in PencilSpecTests.Escaped:' 'PencilSpec.Spec.Fft.Dft.forgedByTest'

case_dir=$(new_case tests_parent_child_namespace)
write_test_mod "$case_dir" Parent/Child \
  $'namespace PencilSpecTests.Parent.Child\ndef real : Nat := 0\nend PencilSpecTests.Parent.Child' 0
write_test_mod "$case_dir" Parent \
  $'import PencilSpecTests.Parent.Child\nnamespace PencilSpecTests.Parent\ndef Child.injected : Nat := 0\nend PencilSpecTests.Parent' 1
bypass_static_audit "$case_dir"
expect_rejected tests_parent_child_namespace "$case_dir" \
  'declaration outside module namespace in PencilSpecTests.Parent:' 'PencilSpecTests.Parent.Child.injected'

case_dir=$(new_case tests_extra_theorem)
write_test_mod "$case_dir" Extra $'namespace PencilSpecTests.Extra\nprivate theorem extra : True := trivial\nend PencilSpecTests.Extra'
expect_rejected tests_extra_theorem "$case_dir" 'expected 195 soundness theorems, found 196'

case_dir=$(new_case tests_orphan_module)
write_test_mod "$case_dir" Orphan $'namespace PencilSpecTests.Orphan\nend PencilSpecTests.Orphan' 0
expect_rejected tests_orphan_module "$case_dir" \
  'PencilSpecTests/Orphan.lean is not imported by PencilSpecTests.lean'

# Lean-free mock repository holding the registry, helper scripts, workflow, and kernel files.
new_mock_repo() {
  local repo="$tmp/$1" path rust_rel lean_rel hash_rel
  mkdir -p "$repo/spec" "$repo/.github/workflows"
  cp aeneas_kernels.tsv aeneas_registry.py check_aeneas_manifests.sh impl_coverage_rust.py ledger_ratchet.py \
    verify_lean.sh "$repo/spec/"
  cp ../.github/workflows/formal-spec.yml "$repo/.github/workflows/"
  while IFS=$'\t' read -r _ rust_rel _ lean_rel hash_rel; do
    for path in "$rust_rel" "$lean_rel" "$hash_rel"; do
      mkdir -p "$repo/$(dirname -- "$path")"
      cp "../$path" "$repo/$path"
    done
  done < <(python3 -B aeneas_registry.py rows)
  printf '%s' "$repo"
}

expect_manifest_accepted() {
  local name=$1 repo=$2 label=$3
  # Mock repositories carry no ledger; impl_coverage_rust.py is covered by test_impl_coverage_scripts.py.
  if ! IMPL_COVERAGE_ALLOW_MISSING=1 "$repo/spec/check_aeneas_manifests.sh" >"$tmp/$name.out" 2>&1; then
    printf '%s:\n' "$label" >&2
    tail -30 "$tmp/$name.out" >&2
    exit 1
  fi
  printf '%s: accepted\n' "$name"
}

expect_manifest_rejected() {
  local name=$1 repo=$2 diagnostic=$3
  if "$repo/spec/check_aeneas_manifests.sh" >"$tmp/$name.out" 2>&1; then
    printf 'check_aeneas_manifests.sh accepted mutation %s\n' "$name" >&2
    exit 1
  fi
  if ! grep -F -- "$diagnostic" "$tmp/$name.out" >/dev/null; then
    printf 'mutation %s failed with unexpected diagnostic:\n' "$name" >&2
    tail -30 "$tmp/$name.out" >&2
    exit 1
  fi
  printf '%s: rejected (%s)\n' "$name" "$diagnostic"
}

mock_repo=$(new_mock_repo clean_manifests)
expect_manifest_accepted clean_manifests "$mock_repo" 'clean mock repository was rejected'
rm -rf -- "$mock_repo"

# 27. Reject omitted Rust entry, tampered digest, orphan/newline manifests, missing workflow path, or missing banner.
mock_repo=$(new_mock_repo omitted_manifest_entry)
grep 'ScalarKernel\.lean' PencilSpec/Impl/ScalarKernel.sha256 > "$mock_repo/spec/PencilSpec/Impl/ScalarKernel.sha256"
if (cd "$mock_repo/spec" && SKIP_IMPL_COVERAGE=1 SKIP_LAYER_MUTATIONS=1 bash verify_lean.sh) >"$tmp/omitted_manifest_entry.out" 2>&1; then
  printf 'verify_lean.sh accepted ScalarKernel.sha256 with omitted Rust entry\n' >&2
  exit 1
fi
if ! grep -F 'Rust/Lean Aeneas extraction manifest mismatch' "$tmp/omitted_manifest_entry.out" >/dev/null; then
  printf 'omitted_manifest_entry failed with unexpected diagnostic:\n' >&2
  tail -30 "$tmp/omitted_manifest_entry.out" >&2
  exit 1
fi
printf 'omitted_manifest_entry: rejected (Rust/Lean Aeneas extraction manifest mismatch)\n'
rm -rf -- "$mock_repo"

mock_repo=$(new_mock_repo tampered_manifest_entry)
# No `sed -i` in this file: GNU and BSD sed disagree on its argument.
sed '1s/^[0-9a-f]\{64\}/0000000000000000000000000000000000000000000000000000000000000000/' \
  "$mock_repo/spec/PencilSpec/Impl/ScalarKernel.sha256" > "$tmp/ScalarKernel.sha256"
cp "$tmp/ScalarKernel.sha256" "$mock_repo/spec/PencilSpec/Impl/ScalarKernel.sha256"
expect_manifest_rejected tampered_manifest_entry "$mock_repo" 'Rust/Lean Aeneas extraction manifest mismatch'
rm -rf -- "$mock_repo"

mock_repo=$(new_mock_repo orphan_manifest)
cp PencilSpec/Impl/ScalarKernel.sha256 "$mock_repo/spec/PencilSpec/Impl/Orphan.sha256"
expect_manifest_rejected orphan_manifest "$mock_repo" 'unregistered manifest spec/PencilSpec/Impl/Orphan.sha256'
rm -rf -- "$mock_repo"

mock_repo=$(new_mock_repo newline_joined_manifest)
joined=spec/PencilSpec/Impl/ScalarKernel.lean$'\n'spec/PencilSpec/Impl/ScalarKernel.sha256
mkdir -p "$(dirname -- "$mock_repo/$joined")"
cp PencilSpec/Impl/ScalarKernel.sha256 "$mock_repo/$joined"
expect_manifest_rejected newline_joined_manifest "$mock_repo" 'unregistered manifest spec/PencilSpec/Impl/ScalarKernel.lean'
rm -rf -- "$mock_repo"

mock_repo=$(new_mock_repo second_kernel)
cp ../crates/pencil-array/src/scalar_kernel.rs "$mock_repo/crates/pencil-array/src/ghost_kernel.rs"
cp PencilSpec/Impl/ScalarKernel.lean "$mock_repo/spec/PencilSpec/Impl/GhostKernel.lean"
(cd "$mock_repo" && sha256 crates/pencil-array/src/ghost_kernel.rs spec/PencilSpec/Impl/GhostKernel.lean \
  > spec/PencilSpec/Impl/GhostKernel.sha256)
printf 'ghost_kernel\tcrates/pencil-array/src/ghost_kernel.rs\n' >> "$mock_repo/spec/aeneas_kernels.tsv"
awk '{ print } index($0, "- '\''crates/pencil-array/src/scalar_kernel.rs'\''") {
  sub(/- .*/, "- '\''crates/pencil-array/src/ghost_kernel.rs'\''"); print }' \
  "$mock_repo/.github/workflows/formal-spec.yml" > "$tmp/formal-spec.yml"
cp "$tmp/formal-spec.yml" "$mock_repo/.github/workflows/formal-spec.yml"
expect_manifest_accepted second_kernel "$mock_repo" 'two registered kernels were rejected'
awk 'index($0, "- '\''crates/pencil-array/src/ghost_kernel.rs'\''") == 0 || ++n != 2' \
  "$mock_repo/.github/workflows/formal-spec.yml" > "$tmp/formal-spec.yml"
cp "$tmp/formal-spec.yml" "$mock_repo/.github/workflows/formal-spec.yml"
expect_manifest_rejected workflow_path_missing "$mock_repo" \
  'crates/pencil-array/src/ghost_kernel.rs is registered in aeneas_kernels.tsv but missing from the pull_request: paths'
cp aeneas_kernels.tsv "$mock_repo/spec/aeneas_kernels.tsv"
rm "$mock_repo/spec/PencilSpec/Impl/GhostKernel.sha256"
expect_manifest_rejected deleted_row_and_manifest "$mock_repo" \
  'unregistered Aeneas-generated file spec/PencilSpec/Impl/GhostKernel.lean'
rm -rf -- "$mock_repo"

mock_repo=$(new_mock_repo bannerless_registered)
sed 1d "$mock_repo/spec/PencilSpec/Impl/ScalarKernel.lean" > "$tmp/ScalarKernel.lean"
cp "$tmp/ScalarKernel.lean" "$mock_repo/spec/PencilSpec/Impl/ScalarKernel.lean"
(cd "$mock_repo" && sha256 crates/pencil-array/src/scalar_kernel.rs spec/PencilSpec/Impl/ScalarKernel.lean \
  > spec/PencilSpec/Impl/ScalarKernel.sha256)
expect_manifest_rejected bannerless_registered "$mock_repo" \
  'spec/PencilSpec/Impl/ScalarKernel.lean is registered for scalar_kernel but lacks the Aeneas banner'
rm -rf -- "$mock_repo"

bad_registry() {
  local name=$1 content=$2 diagnostic=$3 repo
  repo=$(new_mock_repo "$name")
  printf '%b' "$content" > "$repo/spec/aeneas_kernels.tsv"
  expect_manifest_rejected "$name" "$repo" "$diagnostic"
  if (cd "$repo/spec" && SKIP_IMPL_COVERAGE=1 SKIP_LAYER_MUTATIONS=1 SKIP_RUST_HASH_CHECK=1 bash verify_lean.sh) \
    >"$tmp/$name.verify.out" 2>&1 || ! grep -F -- "$diagnostic" "$tmp/$name.verify.out" >/dev/null; then
    printf 'verify_lean.sh Step A did not reject registry %s:\n' "$name" >&2
    tail -30 "$tmp/$name.verify.out" >&2
    exit 1
  fi
  rm -rf -- "$repo"
}
rust='crates/pencil-array/src/scalar_kernel.rs'
bad_registry registry_empty '' 'registry is empty'
bad_registry registry_crlf "scalar_kernel\\t$rust\\r\\n" 'CR characters are not allowed'
bad_registry registry_blank_line "scalar_kernel\\t$rust\\n\\n" 'line 2: expected exactly 2 tab-separated columns, found 1'
bad_registry registry_one_column 'scalar_kernel\n' 'line 1: expected exactly 2 tab-separated columns, found 1'
bad_registry registry_three_columns "scalar_kernel\\t$rust\\tScalarKernel\\n" 'line 1: expected exactly 2 tab-separated columns, found 3'
bad_registry registry_space_separated "scalar_kernel $rust\\n" 'line 1: expected exactly 2 tab-separated columns, found 1'
bad_registry registry_bad_crate_name "Scalar_kernel\\t$rust\\n" "crate_name 'Scalar_kernel' does not match"
bad_registry registry_dotdot "scalar_kernel\\tcrates/pencil-array/../pencil-array/src/scalar_kernel.rs\\n" 'is not a canonical crates/.../*.rs path'
bad_registry registry_absolute "scalar_kernel\\t/$rust\\n" 'is not a canonical crates/.../*.rs path'
bad_registry registry_outside_crates 'scalar_kernel\tspec/scalar_kernel.rs\n' 'is not a canonical crates/.../*.rs path'
bad_registry registry_not_rust 'scalar_kernel\tcrates/pencil-array/src/scalar_kernel.lean\n' 'is not a canonical crates/.../*.rs path'
bad_registry registry_duplicate_crate_name "scalar_kernel\\t$rust\\nscalar_kernel\\tcrates/pencil-array/src/other.rs\\n" "line 2: duplicate crate_name 'scalar_kernel'"
bad_registry registry_duplicate_rust_rel "scalar_kernel\\t$rust\\nother_kernel\\t$rust\\n" "line 2: duplicate rust_rel '$rust'"
bad_registry registry_duplicate_lean_module "scalar_kernel\\t$rust\\nscalar__kernel\\tcrates/pencil-array/src/other.rs\\n" "line 2: duplicate lean_module 'ScalarKernel'"

# 28-30. Macro discriminant forgery, inherited AENEAS_EXTRACTED_MODULES override, and unimported registered kernel.
case_dir=$(new_case forged_macro_discriminant_in_impl)
write_mod "$case_dir" Impl/MacroForgedDiscr <<'LEAN'
import Aeneas
import PencilSpec.Spec.Fft.Dft
namespace PencilSpec.Impl.MacroForgedDiscr
macro "emit_forged_discr" t:ident i:ident : command => `(
  inductive $t where | a
  instance $i:ident : Aeneas.Std.Discriminant $t Aeneas.Std.Isize where
    read_discriminant _ := 0#isize
)
end PencilSpec.Impl.MacroForgedDiscr
emit_forged_discr PencilSpec.Impl.MacroForgedDiscr.LocalTag PencilSpec.Spec.Fft.Dft.forgedDiscrInst
LEAN
expect_rejected forged_macro_discriminant_in_impl "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.MacroForgedDiscr:' 'PencilSpec.Spec.Fft.Dft.forgedDiscrInst'

export AENEAS_EXTRACTED_MODULES=$'PencilSpec.Impl.ScalarKernel\nPencilSpec.Impl.ForgedEnv'
reject_outside_ns forged_extracted_modules_env Impl/ForgedEnv '' 'import Aeneas' \
  $'@[discriminant isize]\ninductive Tag where | a'
unset AENEAS_EXTRACTED_MODULES

case_dir=$(new_case unimported_registered_kernel)
write_mod "$case_dir" Impl/UnimportedKernel \
  $'namespace PencilSpec.Impl.UnimportedKernel\nend PencilSpec.Impl.UnimportedKernel' 0
printf 'unimported_kernel\tcrates/pencil-array/src/unimported_kernel.rs\n' >> "$case_dir/aeneas_kernels.tsv"
expect_rejected unimported_registered_kernel "$case_dir" \
  'registered Aeneas module PencilSpec.Impl.UnimportedKernel is not reachable from PencilSpec.lean'

# 31-33. Protocol statement mutations preserving the layer graph.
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
  expect_rejected "$1" "$dir" "$5" "$6"
}

protocol_case missing_witness Algorithm/Array/P2pOverlap/Witnesses \
  'theorem p2p_ok :' 'theorem dropped_ok :' 'ProtocolClaims.lean:' 'Witnesses.p2p_ok'
protocol_case extra_premise Algorithm/Array/P2pOverlap/Progress \
  'theorem eventually_done' 'theorem eventually_done (_extra : False)' 'ProtocolClaims.lean:' 'Application type mismatch'
protocol_case immediate_progress Spec/Protocol \
  '∀ i, ∃ j ≥ i, ¬ p.Enabled (x j) ∨ p.Moves (x j) (x (j+1))' \
  '∀ i, p.Enabled (x i) → p.Moves (x i) (x (i+1))' \
  'once.Enabled (delayed (n + 1) i)' 'once.Moves (delayed (n + 1) i)'
