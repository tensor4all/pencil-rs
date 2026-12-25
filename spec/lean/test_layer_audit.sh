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

write_mod() {
  local dir=$1 stem=$2 body=${3:--} add_import=${4:-1}
  mkdir -p "$dir/PencilSpec/$(dirname -- "$stem")"
  if [[ "$body" == - ]]; then
    cat > "$dir/PencilSpec/$stem.lean"
  else
    printf '%s\n' "$body" > "$dir/PencilSpec/$stem.lean"
  fi
  if [[ "$add_import" == 1 ]]; then
    printf '\nimport PencilSpec.%s\n' "${stem//\//.}" >> "$dir/PencilSpec.lean"
  fi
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

reject_mod() {
  local name=$1 stem=$2 add_import=$3 diag=$4 edge=$5 body=$6 dir
  dir=$(new_case "$name")
  write_mod "$dir" "$stem" "$body" "$add_import"
  expect_rejected "$name" "$dir" "$diag" "$edge"
}

reject_ns() {
  local name=$1 stem=$2 diag=$3 edge=$4 hdr=$5 inside=$6 after=${7:-} ns
  ns="PencilSpec.${stem//\//.}"
  reject_mod "$name" "$stem" 1 "$diag" "$edge" \
    "${hdr:+$hdr$'\n'}namespace $ns${inside:+$'\n'$inside}"$'\n'"end $ns${after:+$'\n'$after}"
}

reject_outside_ns() {
  local name=$1 stem=$2 edge=$3 hdr=$4 inside=$5 after=${6:-}
  reject_ns "$name" "$stem" "declaration outside module namespace in PencilSpec.${stem//\//.}:" \
    "$edge" "$hdr" "$inside" "$after"
}

# 1. Valid forward wrappers (Algorithm -> Spec, Impl -> Algorithm), including
# an interpolated string containing `'{'` char literal and non-interpolating
# functions `id! "{"` and `Helper.s! "{"`, must pass.
case_dir=$(new_case valid_wrappers)
write_mod "$case_dir" Algorithm/SpecWrapper <<'LEAN'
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
write_mod "$case_dir" Impl/AlgorithmWrapper \
  $'import PencilSpec.Algorithm.ArrayLayout\nnamespace PencilSpec.Impl.AlgorithmWrapper\nend PencilSpec.Impl.AlgorithmWrapper'
if (cd "$case_dir" && SKIP_LAYER_MUTATIONS=1 SKIP_RUST_HASH_CHECK=1 bash verify_lean.sh) >"$tmp/valid_wrappers.out" 2>&1; then
  printf 'valid_wrappers: accepted by moduleData imports\n'
else
  printf 'valid_wrappers were rejected:\n' >&2
  tail -30 "$tmp/valid_wrappers.out" >&2
  exit 1
fi

# 2-4. Reverse and transitive layer dependencies.
reject_ns spec_to_algorithm Spec/BadSpec 'transitive reverse layer dependency:' \
  'PencilSpec.Spec.BadSpec -> PencilSpec.Algorithm.ArrayLayout' 'import PencilSpec.Algorithm.ArrayLayout' ''

case_dir=$(new_case algorithm_to_impl)
write_mod "$case_dir" Impl/Stub $'import PencilSpec.Algorithm.ArrayLayout\nnamespace PencilSpec.Impl.Stub\nend PencilSpec.Impl.Stub'
write_mod "$case_dir" Algorithm/BadAlgo $'import PencilSpec.Impl.Stub\nnamespace PencilSpec.Algorithm.BadAlgo\nend PencilSpec.Algorithm.BadAlgo'
expect_rejected algorithm_to_impl "$case_dir" 'transitive reverse layer dependency:' \
  'PencilSpec.Algorithm.BadAlgo -> PencilSpec.Impl.Stub'

case_dir=$(new_case via_intermediary)
write_mod "$case_dir" Impl/Stub $'import PencilSpec.Algorithm.ArrayLayout\nnamespace PencilSpec.Impl.Stub\nend PencilSpec.Impl.Stub' 0
write_mod "$case_dir" Algorithm/Bridge $'import PencilSpec.Impl.Stub\nnamespace PencilSpec.Algorithm.Bridge\nend PencilSpec.Algorithm.Bridge' 0
write_mod "$case_dir" Spec/Bridge $'import PencilSpec.Algorithm.Bridge\nnamespace PencilSpec.Spec.Bridge\nend PencilSpec.Spec.Bridge'
expect_rejected via_intermediary "$case_dir" 'transitive Spec-to-Impl dependency:' \
  'PencilSpec.Spec.Bridge -> PencilSpec.Algorithm.Bridge -> PencilSpec.Impl.Stub'

# 5-8. Orphan, out-of-layer path, wrong namespace, and comment-only namespace.
reject_mod orphan Impl/Orphan 0 'PencilSpec/Impl/Orphan.lean is not imported by PencilSpec.lean' '' \
  $'namespace PencilSpec.Impl.Orphan\nend PencilSpec.Impl.Orphan'
reject_mod out_of_layer Outside/Bad 0 'out-of-layer module path:' '' \
  $'namespace PencilSpec.Outside.Bad\nend PencilSpec.Outside.Bad'
reject_mod wrong_namespace Spec/BadNs 0 'out-of-layer namespace:' '' \
  $'namespace PencilSpec\nend PencilSpec'
reject_mod comment_only_namespace Impl/CommentNs 1 'out-of-layer namespace:' '' \
  $'/-\nnamespace PencilSpec.Impl.CommentNs\n-/\ndef Rogue.x : Nat := 0'

# 9-21. Out-of-namespace declarations, sorry/guard_msgs/metaprogramming checks, and forged aux lemmas.
reject_outside_ns out_of_namespace_decl Impl/EscapedDecl 'Rogue.escaped' '' '' 'def Rogue.escaped : Nat := 0'
reject_ns anonymous_example_sorry Impl/AnonSorry "forbidden 'sorry' or 'admit'" '' '' 'example : False := sorry'
reject_outside_ns underscore_outside_namespace Impl/UnderscoreEscape 'Rogue._escaped' '' '' 'def Rogue._escaped : Nat := 0'
reject_outside_ns fake_imported_eq_def Impl/FakeEqDef 'PencilSpec.Spec.Fft.injected.eq_def' \
  'import PencilSpec.Spec.Fft' '' 'def PencilSpec.Spec.Fft.injected.eq_def : Nat := 0'
reject_ns interpolated_sorry Impl/InterpSorry "forbidden 'sorry' or 'admit'" '' '' 'example : String := s!"{(sorry : Nat)}"'

case_dir=$(new_case build_warning_sorry)
write_mod "$case_dir" Impl/WarnSorry $'namespace PencilSpec.Impl.WarnSorry\nexample : False := sorry\nend PencilSpec.Impl.WarnSorry'
printf '#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n' > "$case_dir/audit_layers.py"
expect_rejected build_warning_sorry "$case_dir" "Lean build reported declaration uses sorry"

reject_ns spaced_interp_char_sorry Impl/SpacedInterpSorry "forbidden 'sorry' or 'admit'" '' '' \
  $'example : String := s! "{let _ := \'}\'; (sorry : Nat)}"'
reject_ns guard_msgs_forbidden Impl/GuardMsgs "forbidden '#guard_msgs'" '' '' \
  $'#guard_msgs (drop warning) in\nexample : Nat := 0'
reject_outside_ns forged_eq_suffix Impl/ForgedEq 'PencilSpec.Spec.Fft.dft.eq_forged' \
  'import PencilSpec.Spec.Fft' '' 'theorem PencilSpec.Spec.Fft.dft.eq_forged : True := trivial'
reject_outside_ns forged_else_eq Impl/ForgedElseEq 'PencilSpec.Spec.Fft.dft.else_eq' \
  'import PencilSpec.Spec.Fft' '' 'theorem PencilSpec.Spec.Fft.dft.else_eq : 0 = 0 := rfl'
reject_outside_ns forged_congr_eq_with_range Impl/ForgedCongrEq 'PencilSpec.Spec.Fft.dft.congr_eq_987654' \
  'import PencilSpec.Spec.Fft' '' 'theorem PencilSpec.Spec.Fft.dft.congr_eq_987654 : 0 = 0 := rfl'
reject_outside_ns forged_sparse_else_eq_with_range Impl/ForgedSparseElseEq 'PencilSpec.Spec.Fft.dft._sparseCasesOn_999.else_eq' \
  'import PencilSpec.Spec.Fft' '' 'theorem PencilSpec.Spec.Fft.dft._sparseCasesOn_999.else_eq : 0 = 0 := rfl'
reject_ns comment_between_s_bang_and_quote Impl/CommentSBang "forbidden 'sorry' or 'admit'" '' '' \
  'example : String := s! /- comment -/ "{(sorry : Nat)}"'
reject_ns metaprogramming_add_decl Impl/MetaInject 'forbidden metaprogramming declaration hook' '' \
  'import Lean' 'run_cmd Lean.Elab.Command.liftCoreM (pure ())'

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

# Lean-free mock repository holding the registry, helper scripts, workflow, and kernel files.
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

expect_manifest_accepted() {
  local name=$1 repo=$2 label=$3
  if ! "$repo/spec/lean/check_aeneas_manifests.sh" >"$tmp/$name.out" 2>&1; then
    printf '%s:\n' "$label" >&2
    tail -30 "$tmp/$name.out" >&2
    exit 1
  fi
  printf '%s: accepted\n' "$name"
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

mock_repo=$(new_mock_repo clean_manifests)
expect_manifest_accepted clean_manifests "$mock_repo" 'clean mock repository was rejected'

# 27. Omitting the Rust entry from `ScalarKernel.sha256` must be rejected by verify_lean.sh Step B.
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

# 27a-27d. Tampered digest, orphan manifest, newline-joined manifest, additional kernel, and banner check.
mock_repo=$(new_mock_repo tampered_manifest_entry)
# No `sed -i` in this file: GNU and BSD sed disagree on its argument.
sed '1s/^[0-9a-f]\{64\}/0000000000000000000000000000000000000000000000000000000000000000/' \
  "$mock_repo/spec/lean/PencilSpec/Impl/ScalarKernel.sha256" > "$tmp/ScalarKernel.sha256"
cp "$tmp/ScalarKernel.sha256" "$mock_repo/spec/lean/PencilSpec/Impl/ScalarKernel.sha256"
expect_manifest_rejected tampered_manifest_entry "$mock_repo" 'Rust/Lean Aeneas extraction manifest mismatch'

mock_repo=$(new_mock_repo orphan_manifest)
cp PencilSpec/Impl/ScalarKernel.sha256 "$mock_repo/spec/lean/PencilSpec/Impl/Orphan.sha256"
expect_manifest_rejected orphan_manifest "$mock_repo" 'unregistered manifest spec/lean/PencilSpec/Impl/Orphan.sha256'

mock_repo=$(new_mock_repo newline_joined_manifest)
joined=spec/lean/PencilSpec/Impl/ScalarKernel.lean$'\n'spec/lean/PencilSpec/Impl/ScalarKernel.sha256
mkdir -p "$(dirname -- "$mock_repo/$joined")"
cp PencilSpec/Impl/ScalarKernel.sha256 "$mock_repo/$joined"
expect_manifest_rejected newline_joined_manifest "$mock_repo" 'unregistered manifest spec/lean/PencilSpec/Impl/ScalarKernel.lean'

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
expect_manifest_accepted second_kernel "$mock_repo" 'two registered kernels were rejected'
awk 'index($0, "- '\''crates/pencil-array/src/ghost_kernel.rs'\''") == 0 || ++n != 2' \
  "$mock_repo/.github/workflows/formal-spec.yml" > "$tmp/formal-spec.yml"
cp "$tmp/formal-spec.yml" "$mock_repo/.github/workflows/formal-spec.yml"
expect_manifest_rejected workflow_path_missing "$mock_repo" \
  'crates/pencil-array/src/ghost_kernel.rs is registered in aeneas_kernels.tsv but missing from the pull_request: paths'
cp aeneas_kernels.tsv "$mock_repo/spec/lean/aeneas_kernels.tsv"
rm "$mock_repo/spec/lean/PencilSpec/Impl/GhostKernel.sha256"
expect_manifest_rejected deleted_row_and_manifest "$mock_repo" \
  'unregistered Aeneas-generated file spec/lean/PencilSpec/Impl/GhostKernel.lean'

mock_repo=$(new_mock_repo bannerless_registered)
sed 1d "$mock_repo/spec/lean/PencilSpec/Impl/ScalarKernel.lean" > "$tmp/ScalarKernel.lean"
cp "$tmp/ScalarKernel.lean" "$mock_repo/spec/lean/PencilSpec/Impl/ScalarKernel.lean"
(cd "$mock_repo" && sha256 crates/pencil-array/src/scalar_kernel.rs spec/lean/PencilSpec/Impl/ScalarKernel.lean \
  > spec/lean/PencilSpec/Impl/ScalarKernel.sha256)
expect_manifest_rejected bannerless_registered "$mock_repo" \
  'spec/lean/PencilSpec/Impl/ScalarKernel.lean is registered for scalar_kernel but lacks the Aeneas banner'

# 27f. Malformed registries must be rejected by both the checker and verify_lean.sh Step A.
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
bad_registry registry_three_columns "scalar_kernel\\t$rust\\tScalarKernel\\n" 'line 1: expected exactly 2 tab-separated columns, found 3'
bad_registry registry_space_separated "scalar_kernel $rust\\n" 'line 1: expected exactly 2 tab-separated columns, found 1'
bad_registry registry_bad_crate_name "Scalar_kernel\\t$rust\\n" "crate_name 'Scalar_kernel' does not match"
bad_registry registry_dotdot "scalar_kernel\\tcrates/pencil-array/../pencil-array/src/scalar_kernel.rs\\n" 'is not a canonical crates/.../*.rs path'
bad_registry registry_absolute "scalar_kernel\\t/$rust\\n" 'is not a canonical crates/.../*.rs path'
bad_registry registry_outside_crates 'scalar_kernel\tspec/lean/scalar_kernel.rs\n' 'is not a canonical crates/.../*.rs path'
bad_registry registry_not_rust 'scalar_kernel\tcrates/pencil-array/src/scalar_kernel.lean\n' 'is not a canonical crates/.../*.rs path'
bad_registry registry_duplicate_crate_name "scalar_kernel\\t$rust\\nscalar_kernel\\tcrates/pencil-array/src/other.rs\\n" "line 2: duplicate crate_name 'scalar_kernel'"
bad_registry registry_duplicate_rust_rel "scalar_kernel\\t$rust\\nother_kernel\\t$rust\\n" "line 2: duplicate rust_rel '$rust'"
bad_registry registry_duplicate_lean_module "scalar_kernel\\t$rust\\nscalar__kernel\\tcrates/pencil-array/src/other.rs\\n" "line 2: duplicate lean_module 'ScalarKernel'"

# 28-30. Macro discriminant forgery, inherited AENEAS_EXTRACTED_MODULES override, and unimported registered kernel.
case_dir=$(new_case forged_macro_discriminant_in_impl)
write_mod "$case_dir" Impl/MacroForgedDiscr <<'LEAN'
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
expect_rejected forged_macro_discriminant_in_impl "$case_dir" \
  'declaration outside module namespace in PencilSpec.Impl.MacroForgedDiscr:' 'PencilSpec.Spec.Fft.forgedDiscrInst'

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

protocol_case missing_witness Algorithm/P2pOverlap/Witnesses \
  'theorem p2p_ok :' 'theorem dropped_ok :' 'ProtocolClaims.lean:' 'Witnesses.p2p_ok'
protocol_case extra_premise Algorithm/P2pOverlap/Progress \
  'theorem eventually_done' 'theorem eventually_done (_extra : False)' 'ProtocolClaims.lean:' 'Application type mismatch'
protocol_case immediate_progress Spec/Protocol \
  '∀ i, ∃ j ≥ i, ¬ p.Enabled (x j) ∨ p.Moves (x j) (x (j+1))' \
  '∀ i, p.Enabled (x i) → p.Moves (x i) (x (i+1))' \
  'once.Enabled (delayed (n + 1) i)' 'once.Moves (delayed (n + 1) i)'
