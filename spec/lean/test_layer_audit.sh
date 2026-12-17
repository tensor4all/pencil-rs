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

new_case() {
  local dir="$tmp/$1"
  mkdir -p "$dir/.lake/build/lib/lean"
  cp -R PencilSpec PencilSpec.lean audit_layers.py verify_lean.sh aeneas_kernels.tsv aeneas_registry.py \
    lakefile.toml lake-manifest.json lean-toolchain "$dir/"
  # Share pre-built external packages (Mathlib, Batteries, ...) without mutating
  # the caller's .lake/build directory: copy only PencilSpec's own small .lake/build.
  ln -s "$PACKAGES_DIR" "$dir/.lake/packages"
  cp -R "$BUILD_DIR/." "$dir/.lake/build/"
  printf '%s' "$dir"
}

expect_rejected() {
  local name=$1 dir=$2 diagnostic=$3 edge=${4:-}
  if (cd "$dir" && SKIP_LAYER_MUTATIONS=1 SKIP_RUST_HASH_CHECK=1 bash verify_lean.sh) >"$tmp/$name.out" 2>&1; then
    printf 'Lean module audit accepted mutation %s\n' "$name" >&2
    exit 1
  fi
  if ! grep -F "$diagnostic" "$tmp/$name.out" | grep -F -- "$edge" >/dev/null; then
    printf 'mutation %s failed with unexpected diagnostic:\n' "$name" >&2
    tail -30 "$tmp/$name.out" >&2
    exit 1
  fi
  printf '%s: rejected (%s)\n' "$name" "$diagnostic"
}

# 1. Valid forward wrappers (Algorithm -> Spec, Impl -> Algorithm), including
# an interpolated string containing `'{'` char literal and non-interpolating
# functions `id! "{"` and `Helper.s! "{"`, must pass.
case_dir=$(new_case valid_wrappers)
cat > "$case_dir/PencilSpec/Algorithm/SpecWrapper.lean" <<'LEAN'
import PencilSpec.Spec.Fft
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
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/AlgorithmWrapper.lean" <<'LEAN'
import PencilSpec.Algorithm.ArrayLayout
namespace PencilSpec.Impl.AlgorithmWrapper
end PencilSpec.Impl.AlgorithmWrapper
LEAN
printf '\nimport PencilSpec.Algorithm.SpecWrapper\nimport PencilSpec.Impl.AlgorithmWrapper\n' >> "$case_dir/PencilSpec.lean"
if (cd "$case_dir" && SKIP_LAYER_MUTATIONS=1 SKIP_RUST_HASH_CHECK=1 bash verify_lean.sh) >"$tmp/valid_wrappers.out" 2>&1; then
  printf 'valid_wrappers: accepted by moduleData imports\n'
else
  printf 'valid_wrappers were rejected:\n' >&2
  tail -30 "$tmp/valid_wrappers.out" >&2
  exit 1
fi

# 2. Direct reverse dependency: Spec -> Algorithm.
case_dir=$(new_case spec_to_algorithm)
cat > "$case_dir/PencilSpec/Spec/BadSpec.lean" <<'LEAN'
import PencilSpec.Algorithm.ArrayLayout
namespace PencilSpec.Spec.BadSpec
end PencilSpec.Spec.BadSpec
LEAN
printf '\nimport PencilSpec.Spec.BadSpec\n' >> "$case_dir/PencilSpec.lean"
expect_rejected spec_to_algorithm "$case_dir" 'transitive reverse layer dependency:' \
  'PencilSpec.Spec.BadSpec -> PencilSpec.Algorithm.ArrayLayout'

# 3. Direct reverse dependency: Algorithm -> Impl.
case_dir=$(new_case algorithm_to_impl)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/Stub.lean" <<'LEAN'
import PencilSpec.Algorithm.ArrayLayout
namespace PencilSpec.Impl.Stub
end PencilSpec.Impl.Stub
LEAN
cat > "$case_dir/PencilSpec/Algorithm/BadAlgo.lean" <<'LEAN'
import PencilSpec.Impl.Stub
namespace PencilSpec.Algorithm.BadAlgo
end PencilSpec.Algorithm.BadAlgo
LEAN
printf '\nimport PencilSpec.Impl.Stub\nimport PencilSpec.Algorithm.BadAlgo\n' >> "$case_dir/PencilSpec.lean"
expect_rejected algorithm_to_impl "$case_dir" 'transitive reverse layer dependency:' \
  'PencilSpec.Algorithm.BadAlgo -> PencilSpec.Impl.Stub'

# 4. Transitive reverse dependency: Spec -> Algorithm -> Impl.
case_dir=$(new_case via_intermediary)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/Stub.lean" <<'LEAN'
import PencilSpec.Algorithm.ArrayLayout
namespace PencilSpec.Impl.Stub
end PencilSpec.Impl.Stub
LEAN
cat > "$case_dir/PencilSpec/Algorithm/Bridge.lean" <<'LEAN'
import PencilSpec.Impl.Stub
namespace PencilSpec.Algorithm.Bridge
end PencilSpec.Algorithm.Bridge
LEAN
cat > "$case_dir/PencilSpec/Spec/Bridge.lean" <<'LEAN'
import PencilSpec.Algorithm.Bridge
namespace PencilSpec.Spec.Bridge
end PencilSpec.Spec.Bridge
LEAN
printf '\nimport PencilSpec.Spec.Bridge\n' >> "$case_dir/PencilSpec.lean"
expect_rejected via_intermediary "$case_dir" 'transitive Spec-to-Impl dependency:' \
  'PencilSpec.Spec.Bridge -> PencilSpec.Algorithm.Bridge -> PencilSpec.Impl.Stub'

# 5. Unimported orphan module.
case_dir=$(new_case orphan)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/Orphan.lean" <<'LEAN'
namespace PencilSpec.Impl.Orphan
end PencilSpec.Impl.Orphan
LEAN
expect_rejected orphan "$case_dir" 'PencilSpec/Impl/Orphan.lean is not imported by PencilSpec.lean'

# 6. Out-of-layer directory.
case_dir=$(new_case out_of_layer)
mkdir -p "$case_dir/PencilSpec/Outside"
cat > "$case_dir/PencilSpec/Outside/Bad.lean" <<'LEAN'
namespace PencilSpec.Outside.Bad
end PencilSpec.Outside.Bad
LEAN
expect_rejected out_of_layer "$case_dir" 'out-of-layer module path:'

# 7. Wrong namespace.
case_dir=$(new_case wrong_namespace)
cat > "$case_dir/PencilSpec/Spec/BadNs.lean" <<'LEAN'
namespace PencilSpec
end PencilSpec
LEAN
expect_rejected wrong_namespace "$case_dir" 'out-of-layer namespace:'

# 8. Namespace only inside a comment must not pass.
case_dir=$(new_case comment_only_namespace)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/CommentNs.lean" <<'LEAN'
/-
namespace PencilSpec.Impl.CommentNs
-/
def Rogue.x : Nat := 0
LEAN
printf '\nimport PencilSpec.Impl.CommentNs\n' >> "$case_dir/PencilSpec.lean"
expect_rejected comment_only_namespace "$case_dir" 'out-of-layer namespace:'

# 9. Declaration outside module namespace after closing valid namespace must be rejected by CoreM.
case_dir=$(new_case out_of_namespace_decl)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/EscapedDecl.lean" <<'LEAN'
namespace PencilSpec.Impl.EscapedDecl
end PencilSpec.Impl.EscapedDecl
def Rogue.escaped : Nat := 0
LEAN
printf '\nimport PencilSpec.Impl.EscapedDecl\n' >> "$case_dir/PencilSpec.lean"
expect_rejected out_of_namespace_decl "$case_dir" 'declaration outside module namespace in PencilSpec.Impl.EscapedDecl:' \
  'Rogue.escaped'

# 10. Anonymous `example : False := sorry` must be rejected.
case_dir=$(new_case anonymous_example_sorry)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/AnonSorry.lean" <<'LEAN'
namespace PencilSpec.Impl.AnonSorry
example : False := sorry
end PencilSpec.Impl.AnonSorry
LEAN
printf '\nimport PencilSpec.Impl.AnonSorry\n' >> "$case_dir/PencilSpec.lean"
expect_rejected anonymous_example_sorry "$case_dir" "forbidden 'sorry' or 'admit'"

# 11. Underscore-prefixed declaration outside module namespace (`Rogue._escaped`) must be rejected.
case_dir=$(new_case underscore_outside_namespace)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/UnderscoreEscape.lean" <<'LEAN'
namespace PencilSpec.Impl.UnderscoreEscape
end PencilSpec.Impl.UnderscoreEscape
def Rogue._escaped : Nat := 0
LEAN
printf '\nimport PencilSpec.Impl.UnderscoreEscape\n' >> "$case_dir/PencilSpec.lean"
expect_rejected underscore_outside_namespace "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.UnderscoreEscape:' 'Rogue._escaped'

# 12. Forged `.eq_def` under an imported namespace (`PencilSpec.Spec.Fft.injected.eq_def`) must be rejected.
case_dir=$(new_case fake_imported_eq_def)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/FakeEqDef.lean" <<'LEAN'
import PencilSpec.Spec.Fft
namespace PencilSpec.Impl.FakeEqDef
end PencilSpec.Impl.FakeEqDef
def PencilSpec.Spec.Fft.injected.eq_def : Nat := 0
LEAN
printf '\nimport PencilSpec.Impl.FakeEqDef\n' >> "$case_dir/PencilSpec.lean"
expect_rejected fake_imported_eq_def "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.FakeEqDef:' 'PencilSpec.Spec.Fft.injected.eq_def'

# 13. Anonymous `sorry` inside an interpolated string `s!"..."` must be rejected.
case_dir=$(new_case interpolated_sorry)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/InterpSorry.lean" <<'LEAN'
namespace PencilSpec.Impl.InterpSorry
example : String := s!"{(sorry : Nat)}"
end PencilSpec.Impl.InterpSorry
LEAN
printf '\nimport PencilSpec.Impl.InterpSorry\n' >> "$case_dir/PencilSpec.lean"
expect_rejected interpolated_sorry "$case_dir" "forbidden 'sorry' or 'admit'"

# 14. Build-warning backtick-sorry check catches anonymous `example` even without audit_layers.py.
case_dir=$(new_case build_warning_sorry)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/WarnSorry.lean" <<'LEAN'
namespace PencilSpec.Impl.WarnSorry
example : False := sorry
end PencilSpec.Impl.WarnSorry
LEAN
printf '\nimport PencilSpec.Impl.WarnSorry\n' >> "$case_dir/PencilSpec.lean"
printf '#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n' > "$case_dir/audit_layers.py"
expect_rejected build_warning_sorry "$case_dir" "Lean build reported declaration uses sorry"

# 15. Space-separated `s! "..."` with `'}'` char literal hiding `sorry` must be rejected.
case_dir=$(new_case spaced_interp_char_sorry)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/SpacedInterpSorry.lean" <<'LEAN'
namespace PencilSpec.Impl.SpacedInterpSorry
example : String := s! "{let _ := '}'; (sorry : Nat)}"
end PencilSpec.Impl.SpacedInterpSorry
LEAN
printf '\nimport PencilSpec.Impl.SpacedInterpSorry\n' >> "$case_dir/PencilSpec.lean"
expect_rejected spaced_interp_char_sorry "$case_dir" "forbidden 'sorry' or 'admit'"

# 16. `#guard_msgs (drop warning)` attempting to silence warnings must be rejected.
case_dir=$(new_case guard_msgs_forbidden)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/GuardMsgs.lean" <<'LEAN'
namespace PencilSpec.Impl.GuardMsgs
#guard_msgs (drop warning) in
example : Nat := 0
end PencilSpec.Impl.GuardMsgs
LEAN
printf '\nimport PencilSpec.Impl.GuardMsgs\n' >> "$case_dir/PencilSpec.lean"
expect_rejected guard_msgs_forbidden "$case_dir" "forbidden '#guard_msgs'"

# 17. Forged non-numeric `eq_forged` under an existing imported declaration must be rejected.
case_dir=$(new_case forged_eq_suffix)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/ForgedEq.lean" <<'LEAN'
import PencilSpec.Spec.Fft
namespace PencilSpec.Impl.ForgedEq
end PencilSpec.Impl.ForgedEq
theorem PencilSpec.Spec.Fft.dft.eq_forged : True := trivial
LEAN
printf '\nimport PencilSpec.Impl.ForgedEq\n' >> "$case_dir/PencilSpec.lean"
expect_rejected forged_eq_suffix "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.ForgedEq:' 'PencilSpec.Spec.Fft.dft.eq_forged'

# 18. Handwritten `else_eq` under an existing imported declaration (not under `_sparseCasesOn_<n>`) must be rejected.
case_dir=$(new_case forged_else_eq)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/ForgedElseEq.lean" <<'LEAN'
import PencilSpec.Spec.Fft
namespace PencilSpec.Impl.ForgedElseEq
end PencilSpec.Impl.ForgedElseEq
theorem PencilSpec.Spec.Fft.dft.else_eq : 0 = 0 := rfl
LEAN
printf '\nimport PencilSpec.Impl.ForgedElseEq\n' >> "$case_dir/PencilSpec.lean"
expect_rejected forged_else_eq "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.ForgedElseEq:' 'PencilSpec.Spec.Fft.dft.else_eq'

# 19. Handwritten `congr_eq_<digits>` and `_sparseCasesOn_<digits>.else_eq` have source ranges and must be rejected.
case_dir=$(new_case forged_congr_eq_with_range)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/ForgedCongrEq.lean" <<'LEAN'
import PencilSpec.Spec.Fft
namespace PencilSpec.Impl.ForgedCongrEq
end PencilSpec.Impl.ForgedCongrEq
theorem PencilSpec.Spec.Fft.dft.congr_eq_987654 : 0 = 0 := rfl
LEAN
printf '\nimport PencilSpec.Impl.ForgedCongrEq\n' >> "$case_dir/PencilSpec.lean"
expect_rejected forged_congr_eq_with_range "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.ForgedCongrEq:' 'PencilSpec.Spec.Fft.dft.congr_eq_987654'

case_dir=$(new_case forged_sparse_else_eq_with_range)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/ForgedSparseElseEq.lean" <<'LEAN'
import PencilSpec.Spec.Fft
namespace PencilSpec.Impl.ForgedSparseElseEq
end PencilSpec.Impl.ForgedSparseElseEq
theorem PencilSpec.Spec.Fft.dft._sparseCasesOn_999.else_eq : 0 = 0 := rfl
LEAN
printf '\nimport PencilSpec.Impl.ForgedSparseElseEq\n' >> "$case_dir/PencilSpec.lean"
expect_rejected forged_sparse_else_eq_with_range "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.ForgedSparseElseEq:' 'PencilSpec.Spec.Fft.dft._sparseCasesOn_999.else_eq'

# 20. Comment between `s!` and `"` hiding `sorry` must be rejected by audit_layers.py.
case_dir=$(new_case comment_between_s_bang_and_quote)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/CommentSBang.lean" <<'LEAN'
namespace PencilSpec.Impl.CommentSBang
example : String := s! /- comment -/ "{(sorry : Nat)}"
end PencilSpec.Impl.CommentSBang
LEAN
printf '\nimport PencilSpec.Impl.CommentSBang\n' >> "$case_dir/PencilSpec.lean"
expect_rejected comment_between_s_bang_and_quote "$case_dir" "forbidden 'sorry' or 'admit'"

# 21. Metaprogramming `run_cmd` / `addDecl` attempting to inject a sourceless declaration must be rejected.
case_dir=$(new_case metaprogramming_add_decl)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/MetaInject.lean" <<'LEAN'
import Lean
namespace PencilSpec.Impl.MetaInject
run_cmd Lean.Elab.Command.liftCoreM (pure ())
end PencilSpec.Impl.MetaInject
LEAN
printf '\nimport PencilSpec.Impl.MetaInject\n' >> "$case_dir/PencilSpec.lean"
expect_rejected metaprogramming_add_decl "$case_dir" "forbidden metaprogramming declaration hook"

# 22. Root-level non-Discriminant instance in `Impl/` must be rejected.
case_dir=$(new_case forged_root_instance_impl)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/ForgedInst.lean" <<'LEAN'
namespace PencilSpec.Impl.ForgedInst
inductive Tag where | a
end PencilSpec.Impl.ForgedInst
instance : Inhabited PencilSpec.Impl.ForgedInst.Tag := ⟨.a⟩
LEAN
printf '\nimport PencilSpec.Impl.ForgedInst\n' >> "$case_dir/PencilSpec.lean"
expect_rejected forged_root_instance_impl "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.ForgedInst:'

# 23. Root-level `Aeneas.Std.Discriminant` instance in `Algorithm/` must be rejected.
case_dir=$(new_case forged_discriminant_in_algorithm)
cat > "$case_dir/PencilSpec/Algorithm/ForgedDiscr.lean" <<'LEAN'
import Aeneas
namespace PencilSpec.Algorithm.ForgedDiscr
@[discriminant isize]
inductive Tag where | a
end PencilSpec.Algorithm.ForgedDiscr
LEAN
printf '\nimport PencilSpec.Algorithm.ForgedDiscr\n' >> "$case_dir/PencilSpec.lean"
expect_rejected forged_discriminant_in_algorithm "$case_dir" \
  'declaration outside module namespace in PencilSpec.Algorithm.ForgedDiscr:'

# 24. Root-level `Aeneas.Std.Discriminant` instance in `Impl/` targeting another module's type must be rejected.
case_dir=$(new_case forged_discriminant_other_module)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/OtherEnum.lean" <<'LEAN'
namespace PencilSpec.Impl.OtherEnum
inductive Tag where | a
end PencilSpec.Impl.OtherEnum
LEAN
cat > "$case_dir/PencilSpec/Impl/ForgedOtherDiscr.lean" <<'LEAN'
import Aeneas
import PencilSpec.Impl.OtherEnum
namespace PencilSpec.Impl.ForgedOtherDiscr
end PencilSpec.Impl.ForgedOtherDiscr
instance instForgedOtherDiscr : Aeneas.Std.Discriminant PencilSpec.Impl.OtherEnum.Tag Aeneas.Std.Isize where
  read_discriminant _ := 0#isize
LEAN
printf '\nimport PencilSpec.Impl.OtherEnum\nimport PencilSpec.Impl.ForgedOtherDiscr\n' >> "$case_dir/PencilSpec.lean"
expect_rejected forged_discriminant_other_module "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.ForgedOtherDiscr:' 'instForgedOtherDiscr'

# 25. Handwritten root `Aeneas.Std.Discriminant` instance for a LOCAL enum in `Impl/` must be rejected.
case_dir=$(new_case forged_handwritten_local_discriminant)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/HandwrittenLocalDiscr.lean" <<'LEAN'
import Aeneas
namespace PencilSpec.Impl.HandwrittenLocalDiscr
inductive Tag where | a
end PencilSpec.Impl.HandwrittenLocalDiscr
instance instHandwrittenLocalDiscr : Aeneas.Std.Discriminant PencilSpec.Impl.HandwrittenLocalDiscr.Tag Aeneas.Std.Isize where
  read_discriminant _ := 0#isize
LEAN
printf '\nimport PencilSpec.Impl.HandwrittenLocalDiscr\n' >> "$case_dir/PencilSpec.lean"
expect_rejected forged_handwritten_local_discriminant "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.HandwrittenLocalDiscr:' 'instHandwrittenLocalDiscr'

# 26. Root `Aeneas.Std.Discriminant` instance in `Impl/Parent.lean` targeting a child module's enum must be rejected.
case_dir=$(new_case forged_discriminant_child_module)
mkdir -p "$case_dir/PencilSpec/Impl/DiscrParent"
cat > "$case_dir/PencilSpec/Impl/DiscrParent/Child.lean" <<'LEAN'
namespace PencilSpec.Impl.DiscrParent.Child
inductive Tag where | a
end PencilSpec.Impl.DiscrParent.Child
LEAN
cat > "$case_dir/PencilSpec/Impl/DiscrParent.lean" <<'LEAN'
import Aeneas
import PencilSpec.Impl.DiscrParent.Child
namespace PencilSpec.Impl.DiscrParent
end PencilSpec.Impl.DiscrParent
instance instForgedChildDiscr : Aeneas.Std.Discriminant PencilSpec.Impl.DiscrParent.Child.Tag Aeneas.Std.Isize where
  read_discriminant _ := 0#isize
LEAN
printf '\nimport PencilSpec.Impl.DiscrParent.Child\nimport PencilSpec.Impl.DiscrParent\n' >> "$case_dir/PencilSpec.lean"
expect_rejected forged_discriminant_child_module "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.DiscrParent:' 'instForgedChildDiscr'

# Lean-free mock repository holding the registry, its helper scripts, the
# Formal Spec workflow and every registered kernel's Rust, Lean and manifest files.
new_mock_repo() {
  local repo="$tmp/$1" path rust_rel lean_rel hash_rel
  mkdir -p "$repo/spec/lean" "$repo/.github/workflows"
  cp aeneas_kernels.tsv aeneas_registry.py check_aeneas_manifests.sh verify_lean.sh "$repo/spec/lean/"
  cp ../../.github/workflows/formal-spec.yml "$repo/.github/workflows/"
  while IFS=$'\t' read -r _ rust_rel _ lean_rel hash_rel; do
    for path in "$rust_rel" "$lean_rel" "$hash_rel"; do
      mkdir -p "$repo/$(dirname -- "$path")"
      cp "../../$path" "$repo/$path"
    done
  done < <(python3 -B aeneas_registry.py rows)
  printf '%s' "$repo"
}

expect_manifest_rejected() {
  local name=$1 repo=$2 diagnostic=$3
  if "$repo/spec/lean/check_aeneas_manifests.sh" >"$tmp/$name.out" 2>&1; then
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

# The unmutated mock repository must pass, so each rejection below is caused by its mutation.
mock_repo=$(new_mock_repo clean_manifests)
if ! "$mock_repo/spec/lean/check_aeneas_manifests.sh" >"$tmp/clean_manifests.out" 2>&1; then
  printf 'clean mock repository was rejected:\n' >&2
  tail -30 "$tmp/clean_manifests.out" >&2
  exit 1
fi
printf 'clean_manifests: accepted\n'

# 27. Omitting the Rust entry from `ScalarKernel.sha256` must be rejected by
# verify_lean.sh's manifest step, with no hash or workflow skip switch.
mock_repo=$(new_mock_repo omitted_manifest_entry)
grep 'ScalarKernel\.lean' PencilSpec/Impl/ScalarKernel.sha256 > "$mock_repo/spec/lean/PencilSpec/Impl/ScalarKernel.sha256"
if (cd "$mock_repo/spec/lean" && SKIP_LAYER_MUTATIONS=1 bash verify_lean.sh) >"$tmp/omitted_manifest_entry.out" 2>&1; then
  printf 'verify_lean.sh accepted ScalarKernel.sha256 with omitted Rust entry\n' >&2
  exit 1
fi
if ! grep -F 'Rust/Lean Aeneas extraction manifest mismatch' "$tmp/omitted_manifest_entry.out" >/dev/null; then
  printf 'omitted_manifest_entry failed with unexpected diagnostic:\n' >&2
  tail -30 "$tmp/omitted_manifest_entry.out" >&2
  exit 1
fi
printf 'omitted_manifest_entry: rejected (Rust/Lean Aeneas extraction manifest mismatch)\n'

# 27a. A tampered manifest digest must be rejected.
mock_repo=$(new_mock_repo tampered_manifest_entry)
# No `sed -i` in this file: GNU and BSD sed disagree on its argument.
sed '1s/^[0-9a-f]\{64\}/0000000000000000000000000000000000000000000000000000000000000000/' \
  "$mock_repo/spec/lean/PencilSpec/Impl/ScalarKernel.sha256" > "$tmp/ScalarKernel.sha256"
cp "$tmp/ScalarKernel.sha256" "$mock_repo/spec/lean/PencilSpec/Impl/ScalarKernel.sha256"
expect_manifest_rejected tampered_manifest_entry "$mock_repo" 'Rust/Lean Aeneas extraction manifest mismatch'

# 27b. An `Impl/*.sha256` that no registry row owns must be rejected.
mock_repo=$(new_mock_repo orphan_manifest)
cp PencilSpec/Impl/ScalarKernel.sha256 "$mock_repo/spec/lean/PencilSpec/Impl/Orphan.sha256"
expect_manifest_rejected orphan_manifest "$mock_repo" \
  'unregistered manifest spec/lean/PencilSpec/Impl/Orphan.sha256'

# 27b'. A manifest whose name joins two registered paths with a newline must be rejected.
mock_repo=$(new_mock_repo newline_joined_manifest)
joined=spec/lean/PencilSpec/Impl/ScalarKernel.lean$'\n'spec/lean/PencilSpec/Impl/ScalarKernel.sha256
mkdir -p "$(dirname -- "$mock_repo/$joined")"
cp PencilSpec/Impl/ScalarKernel.sha256 "$mock_repo/$joined"
expect_manifest_rejected newline_joined_manifest "$mock_repo" 'unregistered manifest spec/lean/PencilSpec/Impl/ScalarKernel.lean'

# 27c. A second registered kernel passes; deleting its registry row and its
# `.sha256` together must still be caught through the Aeneas banner.
mock_repo=$(new_mock_repo second_kernel)
cp ../../crates/pencil-array/src/scalar_kernel.rs "$mock_repo/crates/pencil-array/src/ghost_kernel.rs"
cp PencilSpec/Impl/ScalarKernel.lean "$mock_repo/spec/lean/PencilSpec/Impl/GhostKernel.lean"
(cd "$mock_repo" && sha256 crates/pencil-array/src/ghost_kernel.rs spec/lean/PencilSpec/Impl/GhostKernel.lean \
  > spec/lean/PencilSpec/Impl/GhostKernel.sha256)
printf 'ghost_kernel\tcrates/pencil-array/src/ghost_kernel.rs\n' >> "$mock_repo/spec/lean/aeneas_kernels.tsv"
awk '{ print } index($0, "- '\''crates/pencil-array/src/scalar_kernel.rs'\''") {
  sub(/- .*/, "- '\''crates/pencil-array/src/ghost_kernel.rs'\''"); print }' \
  "$mock_repo/.github/workflows/formal-spec.yml" > "$tmp/formal-spec.yml"
cp "$tmp/formal-spec.yml" "$mock_repo/.github/workflows/formal-spec.yml"
if ! "$mock_repo/spec/lean/check_aeneas_manifests.sh" >"$tmp/second_kernel.out" 2>&1; then
  printf 'two registered kernels were rejected:\n' >&2
  tail -30 "$tmp/second_kernel.out" >&2
  exit 1
fi
printf 'second_kernel: accepted\n'
awk 'index($0, "- '\''crates/pencil-array/src/ghost_kernel.rs'\''") == 0 || ++n != 2' \
  "$mock_repo/.github/workflows/formal-spec.yml" > "$tmp/formal-spec.yml"
cp "$tmp/formal-spec.yml" "$mock_repo/.github/workflows/formal-spec.yml"
expect_manifest_rejected workflow_path_missing "$mock_repo" \
  'crates/pencil-array/src/ghost_kernel.rs is registered in aeneas_kernels.tsv but missing from the pull_request: paths'
cp aeneas_kernels.tsv "$mock_repo/spec/lean/aeneas_kernels.tsv"
rm "$mock_repo/spec/lean/PencilSpec/Impl/GhostKernel.sha256"
expect_manifest_rejected deleted_row_and_manifest "$mock_repo" \
  'unregistered Aeneas-generated file spec/lean/PencilSpec/Impl/GhostKernel.lean'

# 27d. A registered file without the Aeneas banner must be rejected even when its manifest matches.
mock_repo=$(new_mock_repo bannerless_registered)
sed 1d "$mock_repo/spec/lean/PencilSpec/Impl/ScalarKernel.lean" > "$tmp/ScalarKernel.lean"
cp "$tmp/ScalarKernel.lean" "$mock_repo/spec/lean/PencilSpec/Impl/ScalarKernel.lean"
(cd "$mock_repo" && sha256 crates/pencil-array/src/scalar_kernel.rs spec/lean/PencilSpec/Impl/ScalarKernel.lean \
  > spec/lean/PencilSpec/Impl/ScalarKernel.sha256)
expect_manifest_rejected bannerless_registered "$mock_repo" \
  'spec/lean/PencilSpec/Impl/ScalarKernel.lean is registered for scalar_kernel but lacks the Aeneas banner'

# 27f. Malformed registries must be rejected by the checker, and by
# verify_lean.sh's Step A even with SKIP_RUST_HASH_CHECK=1.
bad_registry() {
  local name=$1 content=$2 diagnostic=$3 repo
  repo=$(new_mock_repo "$name")
  printf '%b' "$content" > "$repo/spec/lean/aeneas_kernels.tsv"
  expect_manifest_rejected "$name" "$repo" "$diagnostic"
  if (cd "$repo/spec/lean" && SKIP_LAYER_MUTATIONS=1 SKIP_RUST_HASH_CHECK=1 bash verify_lean.sh) \
    >"$tmp/$name.verify.out" 2>&1 || ! grep -F -- "$diagnostic" "$tmp/$name.verify.out" >/dev/null; then
    printf 'verify_lean.sh Step A did not reject registry %s:\n' "$name" >&2
    tail -30 "$tmp/$name.verify.out" >&2
    exit 1
  fi
}
rust='crates/pencil-array/src/scalar_kernel.rs'
bad_registry registry_empty '' 'registry is empty'
bad_registry registry_crlf "scalar_kernel\\t$rust\\r\\n" 'CR characters are not allowed'
bad_registry registry_blank_line "scalar_kernel\\t$rust\\n\\n" 'line 2: expected exactly 2 tab-separated columns, found 1'
bad_registry registry_one_column 'scalar_kernel\n' 'line 1: expected exactly 2 tab-separated columns, found 1'
bad_registry registry_three_columns "scalar_kernel\\t$rust\\tScalarKernel\\n" \
  'line 1: expected exactly 2 tab-separated columns, found 3'
bad_registry registry_space_separated "scalar_kernel $rust\\n" 'line 1: expected exactly 2 tab-separated columns, found 1'
bad_registry registry_bad_crate_name "Scalar_kernel\\t$rust\\n" "crate_name 'Scalar_kernel' does not match"
bad_registry registry_dotdot "scalar_kernel\\tcrates/pencil-array/../pencil-array/src/scalar_kernel.rs\\n" \
  'is not a canonical crates/.../*.rs path'
bad_registry registry_absolute "scalar_kernel\\t/$rust\\n" 'is not a canonical crates/.../*.rs path'
bad_registry registry_outside_crates 'scalar_kernel\tspec/lean/scalar_kernel.rs\n' 'is not a canonical crates/.../*.rs path'
bad_registry registry_not_rust 'scalar_kernel\tcrates/pencil-array/src/scalar_kernel.lean\n' \
  'is not a canonical crates/.../*.rs path'
bad_registry registry_duplicate_crate_name "scalar_kernel\\t$rust\\nscalar_kernel\\tcrates/pencil-array/src/other.rs\\n" \
  "line 2: duplicate crate_name 'scalar_kernel'"
bad_registry registry_duplicate_rust_rel "scalar_kernel\\t$rust\\nother_kernel\\t$rust\\n" \
  "line 2: duplicate rust_rel '$rust'"
bad_registry registry_duplicate_lean_module "scalar_kernel\\t$rust\\nscalar__kernel\\tcrates/pencil-array/src/other.rs\\n" \
  "line 2: duplicate lean_module 'ScalarKernel'"

# 28. Command macro in a non-extracted `Impl/` module emitting a local enum and
# a `Discriminant` instance under `PencilSpec.Spec.Fft` with identical ranges must be rejected.
case_dir=$(new_case forged_macro_discriminant_in_impl)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/MacroForgedDiscr.lean" <<'LEAN'
import Aeneas
import PencilSpec.Spec.Fft
namespace PencilSpec.Impl.MacroForgedDiscr
end PencilSpec.Impl.MacroForgedDiscr
local macro "emit_forged_discr" t:ident i:ident : command => `(
  inductive $t where | a
  instance $i:ident : Aeneas.Std.Discriminant $t Aeneas.Std.Isize where
    read_discriminant _ := 0#isize
)
emit_forged_discr PencilSpec.Impl.MacroForgedDiscr.LocalTag PencilSpec.Spec.Fft.forgedDiscrInst
LEAN
printf '\nimport PencilSpec.Impl.MacroForgedDiscr\n' >> "$case_dir/PencilSpec.lean"
expect_rejected forged_macro_discriminant_in_impl "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.MacroForgedDiscr:' 'PencilSpec.Spec.Fft.forgedDiscrInst'

# 29. An inherited AENEAS_EXTRACTED_MODULES naming an unregistered module must
# not extend the discriminant exception; Step A overwrites it from the registry.
case_dir=$(new_case forged_extracted_modules_env)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/ForgedEnv.lean" <<'LEAN'
import Aeneas
namespace PencilSpec.Impl.ForgedEnv
@[discriminant isize]
inductive Tag where | a
end PencilSpec.Impl.ForgedEnv
LEAN
printf '\nimport PencilSpec.Impl.ForgedEnv\n' >> "$case_dir/PencilSpec.lean"
export AENEAS_EXTRACTED_MODULES=$'PencilSpec.Impl.ScalarKernel\nPencilSpec.Impl.ForgedEnv'
expect_rejected forged_extracted_modules_env "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.ForgedEnv:'
unset AENEAS_EXTRACTED_MODULES

# 30. A registered Aeneas module that PencilSpec.lean does not import must be rejected.
case_dir=$(new_case unimported_registered_kernel)
mkdir -p "$case_dir/PencilSpec/Impl"
cat > "$case_dir/PencilSpec/Impl/UnimportedKernel.lean" <<'LEAN'
namespace PencilSpec.Impl.UnimportedKernel
end PencilSpec.Impl.UnimportedKernel
LEAN
printf 'unimported_kernel\tcrates/pencil-array/src/unimported_kernel.rs\n' >> "$case_dir/aeneas_kernels.tsv"
expect_rejected unimported_registered_kernel "$case_dir" \
  'registered Aeneas module PencilSpec.Impl.UnimportedKernel is not reachable from PencilSpec.lean'

# These edits preserve the layer graph. The independent theorem statements
# must reject both a missing witness and a stronger liveness premise.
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

protocol_case missing_witness Algorithm/P2pOverlap/Witnesses \
  'theorem p2p_ok :' 'theorem dropped_ok :' \
  'ProtocolClaims.lean:' 'Witnesses.p2p_ok'
protocol_case extra_premise Algorithm/P2pOverlap/Progress \
  'theorem eventually_done' 'theorem eventually_done (_extra : False)' \
  'ProtocolClaims.lean:' 'Application type mismatch'
protocol_case immediate_progress Spec/Protocol \
  '∀ i, ∃ j ≥ i, ¬ p.Enabled (x j) ∨ p.Moves (x j) (x (j+1))' \
  '∀ i, p.Enabled (x i) → p.Moves (x i) (x (i+1))' \
  'once.Enabled (delayed (n + 1) i)' 'once.Moves (delayed (n + 1) i)'
