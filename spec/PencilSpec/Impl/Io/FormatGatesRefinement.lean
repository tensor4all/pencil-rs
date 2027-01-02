import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Io.IoFormat
import PencilSpec.Algorithm.Io.HeaderDecisions
import PencilSpec.Algorithm.Io.IoSession.Hdf5TreeWalk
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.Hdf5ControlKernel
import PencilSpec.Impl.FormatKernel
import PencilSpec.Impl.SchemaKernel
import PencilSpec.Impl.SerialLayoutKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.Io.MpiProtocolKernelRefinement
import PencilSpec.Impl.Io.MpiSubarrayRefinement
import PencilSpec.Impl.Io.AgreementLocalRefinement
import PencilSpec.Impl.Io.AgreementProtocolRefinement
import PencilSpec.Impl.Io.AgreementEntryRefinement
import PencilSpec.Impl.Io.CollectionsProtocolRefinement
import PencilSpec.Impl.Io.Hdf5ControlsRefinement
import PencilSpec.Impl.Io.SerialHdf5Refinement
import PencilSpec.Impl.Io.SchemaKernelRefinement
import PencilSpec.Impl.Io.IoDecisionsRefinement
import PencilSpec.Impl.Io.NamedRecordRefinement

/-!
# Collective format gates and collection read refinement (#445, PR 11b1a + 11b1c)

- `anyOk_final` refines the decision in `mpi_io::collective_state`.
- `metadataGateImpl_final` refines the result of `hdf5_io::metadata_gate`.
- `bytesOk_final` refines `IoFormat.Checks.bytesOk` (`collections::prepare_metadata`), explicitly
  modeling `Incompatible` early exit, HDF5 `preflight = None` (byte gate not reached), and MPI
  `preflight = Some kind` (`checked_local_byte_count`, collection rank, `try_vec_cap`,
  `build_layout`, `check_mpi_global_payload`, `agree_prepared`, `descriptor_agreement`,
  `agree_decomposition`).
- `checksRun_anonMpi_final`, `checksRun_namedMpi_final`, `checksRun_anonHdf5_final`, and
  `checksRun_namedHdf5_final` refine `IoFormat.Checks.run` across all four collection read entries
  (`collections::{mpi_read, named_read_collection, hdf5_read, hdf5_named_read}`) under the approved
  `IoStep.preparation` / `Checks.preparedOk` phase binding:
  - `preparedOk = false` → `(.preparation, false)`: all pre-staging failures inside
    `prepare_metadata` (rank, `try_vec_cap`, `build_layout`, `check_mpi_global_payload`,
    `descriptor_agreement` / divergent paths, `agree_decomposition`) with 0 staging calls;
  - `stagingOk = false` → `(.staging, true)`: `stage_collection` plus any post-`stage_collection` /
    pre-options backend staging/layout preparation (`read_mpi_inner`'s `agree_prepared("path preparation")`
    with its second `build_layout`, `read_named_inner`'s `preflight_path` + `prepare_read_target`,
    and `preflight_hdf5`'s `descriptor_path` + `prepare_read_staging` including rank-33
    `SizeLimit("HDF5 rank")`) with 1 staging call;
  - `optionsOk = false` → `(.options, false)` on named / `(.options, true)` on anonymous:
    pure-Rust option/hint/control validation (`agree_options`, `validate_controls`, `validate_options`);
  - `validationOk = false` → `(.validation, true)`: all post-staging backend open/read/schema
    validation phases (including native `MPI_Info` creation inside `prepare_mpi_options` and
    `open_named_ready` such as `FAIL_INFO_SET`);
  - `cleanupOk = false` → `(.cleanup, true)`: backend cleanup agreement;
  - `(.publish, true)`: decode and publish.

`readParallel_support` remains staged support pending its own follow-up slice.
-/

namespace PencilSpec.Impl.Io.FormatGatesRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Spec.Io.IoPersistence
open PencilSpec.Spec.Io.IoSession
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Io
open PencilSpec.Algorithm.Io.HeaderDecisions
open PencilSpec.Algorithm.Io.IoSession
open PencilSpec.Impl
open PencilSpec.Impl.MpiProtocolKernel
open PencilSpec.Impl.Hdf5ControlKernel
open PencilSpec.Impl.SerialLayoutKernel
open PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.MpiProtocolKernelRefinement
open PencilSpec.Impl.Io.MpiSubarrayRefinement
open PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
open PencilSpec.Impl.Io.AgreementLocalRefinement
open PencilSpec.Impl.Io.AgreementProtocolRefinement
open PencilSpec.Impl.Io.AgreementEntryRefinement
open PencilSpec.Impl.Io.CollectionsProtocolRefinement
open PencilSpec.Impl.Io.Hdf5ControlsRefinement
open PencilSpec.Impl.Io.SerialHdf5Refinement (one one_val requestedOf)

variable {k : ℕ} [NeZero k]

private lemma ok_inj {α : Type} {a b : α} (h : (ok a : Result α) = ok b) : a = b := by
  have hs : (ok a : Result α) ⦃ z => z = a ⦄ := by simp [WP.spec_ok]
  rw [h] at hs
  exact (by simpa [WP.spec_ok] using hs : b = a).symm

/-! ## 1. `IoFormat.anyOk` (`mpi_io.rs::collective_state`) -/

/-- Specification of `mpi_protocol_kernel::collective_state_flags`. -/
theorem collective_state_flags_spec (minimum maximum : Std.I32) :
    collective_state_flags minimum maximum =
      ok (decide (minimum.val = 1), decide (maximum.val = 1) && decide (minimum.val = 0)) := by
  unfold collective_state_flags
  simp only [IScalar.eq_equiv]
  have h1 : (1#i32).val = 1 := rfl
  have h0 : (0#i32).val = 0 := rfl
  by_cases hmin1 : minimum = 1#i32
  · subst hmin1; simp [h1, h0]
  · have hmin1v : minimum.val ≠ 1 := fun hv => hmin1 ((IScalar.eq_equiv minimum 1#i32).2 hv)
    by_cases hmax1 : maximum = 1#i32
    · subst hmax1
      by_cases hmin0 : minimum = 0#i32
      · subst hmin0; simp [h1, h0]
      · have hmin0v : minimum.val ≠ 0 := fun hv => hmin0 ((IScalar.eq_equiv minimum 0#i32).2 hv)
        simp [hmin1v, hmin0v, h1, h0]
    · have hmax1v : maximum.val ≠ 1 := fun hv => hmax1 ((IScalar.eq_equiv maximum 1#i32).2 hv)
      simp [hmin1v, hmax1v, h1]

private lemma phase_word_indicator (b : Bool) :
    ∃ w : Std.I32, phase_word b = ok w ∧
      w.val = (PencilSpec.Algorithm.Array.Preflight.indicator b : ℤ) := by
  cases b
  · exact ⟨0#i32, by unfold phase_word; rfl, rfl⟩
  · exact ⟨1#i32, by unfold phase_word; rfl, rfl⟩

private lemma inf'_indicator_range (okFlags : Fin k → Bool) :
    (univ.inf' univ_nonempty fun s => PencilSpec.Algorithm.Array.Preflight.indicator (okFlags s)) = 0 ∨
    (univ.inf' univ_nonempty fun s => PencilSpec.Algorithm.Array.Preflight.indicator (okFlags s)) = 1 := by
  obtain ⟨s, _, hs⟩ := Finset.exists_mem_eq_inf' univ_nonempty
    (fun s : Fin k => PencilSpec.Algorithm.Array.Preflight.indicator (okFlags s))
  rw [hs]
  cases okFlags s <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]

private lemma sup'_indicator_range (okFlags : Fin k → Bool) :
    (univ.sup' univ_nonempty fun s => PencilSpec.Algorithm.Array.Preflight.indicator (okFlags s)) = 0 ∨
    (univ.sup' univ_nonempty fun s => PencilSpec.Algorithm.Array.Preflight.indicator (okFlags s)) = 1 := by
  obtain ⟨s, _, hs⟩ := Finset.exists_mem_eq_sup' univ_nonempty
    (fun s : Fin k => PencilSpec.Algorithm.Array.Preflight.indicator (okFlags s))
  rw [hs]
  cases okFlags s <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]

private lemma inf'_cast (f : Fin k → ℕ) :
    ((univ.inf' univ_nonempty f : ℕ) : ℤ) = univ.inf' univ_nonempty (fun s => (f s : ℤ)) := by
  apply le_antisymm
  · apply Finset.le_inf'
    intro s hs
    exact Int.ofNat_le.mpr (Finset.inf'_le f hs)
  · obtain ⟨s, hs, hEq⟩ := Finset.exists_mem_eq_inf' univ_nonempty f
    rw [hEq]
    exact Finset.inf'_le (fun q => (f q : ℤ)) hs

private lemma sup'_cast (f : Fin k → ℕ) :
    ((univ.sup' univ_nonempty f : ℕ) : ℤ) = univ.sup' univ_nonempty (fun s => (f s : ℤ)) := by
  apply le_antisymm
  · obtain ⟨s, hs, hEq⟩ := Finset.exists_mem_eq_sup' univ_nonempty f
    rw [hEq]
    exact Finset.le_sup' (fun q => (f q : ℤ)) hs
  · apply Finset.sup'_le
    intro s hs
    exact Int.ofNat_le.mpr (Finset.le_sup' f hs)

theorem anyOk_final (sem : MpiSemantics k) (okFlags : Fin k → Bool) (r : Fin k) :
    ∃ word : Fin k → Std.I32,
      (∀ s, phase_word (okFlags s) = ok (word s)) ∧
      ∀ minimum maximum : Std.I32,
        [minimum.val] = sem.allreduceMin (fun s => [(word s).val]) r →
        [maximum.val] = sem.allreduceMax (fun s => [(word s).val]) r →
        ∃ allOk mixed,
          collective_state_flags minimum maximum = ok (allOk, mixed) ∧
          allOk = PencilSpec.Algorithm.Array.Preflight.collectiveValid univ_nonempty okFlags ∧
          mixed = (IoFormat.anyOk okFlags && !allOk) ∧
          IoFormat.anyOk okFlags = (allOk || mixed) := by
  choose word hword hval using fun s => phase_word_indicator (okFlags s)
  refine ⟨word, hword, fun minimum maximum hmin hmax => ?_⟩
  rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl) r] at hmin
  rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl) r] at hmax
  simp only [List.ofFn_succ, List.ofFn_zero, List.cons.injEq, and_true] at hmin hmax
  let mMin := univ.inf' univ_nonempty fun s => PencilSpec.Algorithm.Array.Preflight.indicator (okFlags s)
  let mMax := univ.sup' univ_nonempty fun s => PencilSpec.Algorithm.Array.Preflight.indicator (okFlags s)
  have hminNat : minimum.val = (mMin : ℤ) := by
    rw [hmin]
    have hfun : (fun s : Fin k => [(word s).val].getD (0 : Fin 1).val 0) =
        (fun s => (PencilSpec.Algorithm.Array.Preflight.indicator (okFlags s) : ℤ)) := by
      funext s; simp [hval s]
    rw [hfun, ← inf'_cast]
  have hmaxNat : maximum.val = (mMax : ℤ) := by
    rw [hmax]
    have hfun : (fun s : Fin k => [(word s).val].getD (0 : Fin 1).val 0) =
        (fun s => (PencilSpec.Algorithm.Array.Preflight.indicator (okFlags s) : ℤ)) := by
      funext s; simp [hval s]
    rw [hfun, ← sup'_cast]
  have hminLeMax : mMin ≤ mMax := by
    have h0 : (0 : Fin k) ∈ (univ : Finset (Fin k)) := mem_univ 0
    exact (Finset.inf'_le (fun s => PencilSpec.Algorithm.Array.Preflight.indicator (okFlags s)) h0).trans
      (Finset.le_sup' (fun s => PencilSpec.Algorithm.Array.Preflight.indicator (okFlags s)) h0)
  have hfl := collective_state_flags_spec minimum maximum
  refine ⟨_, _, hfl, ?_, ?_, ?_⟩
  · unfold PencilSpec.Algorithm.Array.Preflight.collectiveValid
    rw [hminNat]
    rcases inf'_indicator_range okFlags with h0 | h1
    · simp [mMin, h0]
    · simp [mMin, h1]
  · unfold IoFormat.anyOk
    rw [hminNat, hmaxNat]
    rcases inf'_indicator_range okFlags with h0 | h1 <;>
    rcases sup'_indicator_range okFlags with g0 | g1
    · simp [mMin, mMax, h0, g0]
    · simp [mMin, mMax, h0, g1]
    · simp [mMin, mMax, h1, g0] at hminLeMax
    · simp [mMin, mMax, h1, g1]
  · unfold IoFormat.anyOk
    rw [hminNat, hmaxNat]
    rcases inf'_indicator_range okFlags with h0 | h1 <;>
    rcases sup'_indicator_range okFlags with g0 | g1
    · simp [mMin, mMax, h0, g0]
    · simp [mMin, mMax, h0, g1]
    · simp [mMin, mMax, h1, g0] at hminLeMax
    · simp [mMin, mMax, h1, g1]

/-! ## 2. `IoFormat.metadataGateImpl` (`hdf5_io.rs::metadata_gate`) -/

/-- **`IoFormat.metadataGateImpl`** (`hdf5_io.rs::metadata_gate`):
runs `collective_state` (`phase_word`, `MPI_Allreduce(MIN)`, `MPI_Allreduce(MAX)`,
`collective_state_flags`) on `okFlags`. On `(true, _)` returns `none` (`Ok(())`), on `(false, true)`
returns `some mismatch`, and on `(false, false)` returns `some ((err r).getD mismatch)`. -/
theorem metadataGateImpl_final (sem : MpiSemantics k) {α : Type} (mismatch : α)
    (okFlags : Fin k → Bool) (err : Fin k → Option α) (r : Fin k) :
    ∃ word : Fin k → Std.I32,
      (∀ s, phase_word (okFlags s) = ok (word s)) ∧
      ∀ minimum maximum : Std.I32,
        [minimum.val] = sem.allreduceMin (fun s => [(word s).val]) r →
        [maximum.val] = sem.allreduceMax (fun s => [(word s).val]) r →
        ∃ allOk mixed,
          collective_state_flags minimum maximum = ok (allOk, mixed) ∧
          IoFormat.metadataGateImpl mismatch okFlags err r =
            if allOk then none
            else if mixed then some mismatch
            else some ((err r).getD mismatch) := by
  obtain ⟨word, hword, hst⟩ := anyOk_final sem okFlags r
  refine ⟨word, hword, fun minimum maximum hmin hmax => ?_⟩
  obtain ⟨allOk, mixed, hfl, hall, hmix, _⟩ := hst minimum maximum hmin hmax
  refine ⟨allOk, mixed, hfl, ?_⟩
  unfold IoFormat.metadataGateImpl
  rw [← hall, hmix]
  cases allOk <;> cases IoFormat.anyOk okFlags <;> rfl

/-! ## 3. Shared parallel HDF5 attribute-read and handle-cleanup staging (`hdf5_io.rs`) -/

/-- Outcomes of the staged attribute model for `hdf5_io::read_schema_metadata` (`SchemaReadMode::Read`) and
`read_agreed_attr_phase` (`hdf5_io.rs:1825-2136,2334-2380`): distinguishes `Check` outcomes from
native HDF5 failures, allocation failures, collective-precondition mismatches, and fail-stop aborts
instead of collapsing them to `none`. -/
inductive ParallelReadOutcome where
  | check (c : Check)
  | native (op : String)
  | allocationFailed
  | collectivePrecondition
  | aborted
  deriving DecidableEq

/-- Exact model of `hdf5_schema::attribute_length` as called by `hdf5_io::read_attr_phase`
(`hdf5_io.rs:2083-2090`):
- `[]` with `isScalar = true` yields length `1` (checked against `maxLen` and `expectedLen`);
- `[dim]` FIRST converts `dim` to `usize`, returning `InvalidFile("HDF5 attribute length")` on
  32-bit targets when `dim > Usize.max` **before** the length-mismatch test;
- any other shape returns `MetadataMismatch`. -/
def parallelAttrLength (shape : List Std.U64) (isScalar : Bool)
    (expectedLen : Option Std.Usize) (maxLen : Std.Usize) : Except Failure Std.Usize :=
  match shape with
  | [] =>
    if isScalar then
      if 1 ≤ maxLen.val ∧ expectedLen.all (fun e => e.val == 1) then
        .ok 1#usize
      else
        .error .metadataMismatch
    else
      .error .metadataMismatch
  | [dim] =>
    if h : dim.val ≤ Usize.max then
      let len : Std.Usize := UScalar.ofNatCore dim.val (by
        have hlt : Usize.max < 2 ^ System.Platform.numBits := by
          rw [usize_max_eq]
          exact Nat.sub_lt (Nat.two_pow_pos _) (by decide)
        change dim.val < 2 ^ System.Platform.numBits
        omega)
      if len.val ≤ maxLen.val ∧ expectedLen.all (fun e => e.val == len.val) then
        .ok len
      else
        .error .metadataMismatch
    else
      .error .invalidFile
  | _ => .error .metadataMismatch

lemma parallelAttrLength_ok_bounds {shape : List Std.U64} {isScalar : Bool}
    {expectedLen : Option Std.Usize} {maxLen len : Std.Usize}
    (hok : parallelAttrLength shape isScalar expectedLen maxLen = .ok len) :
    len.val ≤ maxLen.val ∧ (∀ e, expectedLen = some e → len.val = e.val) := by
  unfold parallelAttrLength at hok
  cases shape with
  | nil =>
    split_ifs at hok with hs hle
    cases hok
    refine ⟨hle.1, fun e he => ?_⟩
    have h2 := hle.2; rw [he] at h2; simp at h2
    have h1 : (1#usize).val = 1 := rfl
    omega
  | cons dim rest =>
    cases rest with
    | nil =>
      dsimp only at hok
      split_ifs at hok with hfit hle
      cases hok
      refine ⟨hle.1, fun e he => ?_⟩
      have h2 := hle.2; rw [he] at h2; simp only [Option.all_some, beq_iff_eq] at h2; exact h2.symm
    | cons _ _ => cases hok

/-- Real-bound discharge of `length.checked_mul(8)` whenever `maxLen ≤ 1024`:
`len * 8 ≤ 8192 ≤ 2^32 - 1 ≤ Usize.max` on both 32- and 64-bit targets. -/
lemma attr_byte_len_fits_of_le_1024 {len maxLen : Std.Usize}
    (hle : len.val ≤ maxLen.val) (hmax : maxLen.val ≤ 1024) :
    len.val * 8 ≤ Usize.max := by
  have hU := usize_max_ge
  omega

/-- Sequential `close_agreed` calls, stopping on the first `!allOk`. An empty resource slot
contributes a successful status to its agreement without a native close. -/
def closeHandlesStage (sem : MpiSemantics k) (r : Fin k) (onAbort onAllOk : Prop) :
    List (Fin k → Bool) → Prop
  | [] => onAllOk
  | closeOk :: rest =>
      ∃ w : Fin k → Std.I32,
        (∀ s, phase_word (closeOk s) = ok (w s)) ∧
        ∀ minW maxW : Std.I32,
          [minW.val] = sem.allreduceMin (fun s => [(w s).val]) r →
          [maxW.val] = sem.allreduceMax (fun s => [(w s).val]) r →
          ∃ allOk mixed,
            collective_state_flags minW maxW = ok (allOk, mixed) ∧
            (allOk = false → onAbort) ∧
            (allOk = true → closeHandlesStage sem r onAbort onAllOk rest)

theorem closeHandlesStage_holds (sem : MpiSemantics k) (r : Fin k)
    {onAbort onAllOk : Prop} (hAb : onAbort) (hOk : onAllOk) :
    ∀ hs : List (Fin k → Bool), closeHandlesStage sem r onAbort onAllOk hs := by
  intro hs
  induction hs with
  | nil => exact hOk
  | cons closeOk rest ih =>
    obtain ⟨w, hw, hst⟩ := anyOk_final sem closeOk r
    refine ⟨w, hw, fun minW maxW hmin hmax => ?_⟩
    obtain ⟨allOk, mixed, hfl, _, _, _⟩ := hst minW maxW hmin hmax
    exact ⟨allOk, mixed, hfl, fun _ => hAb, fun _ => ih⟩

/-- `finish_attr_handles` agrees all four slots (memory, space, type, attribute), even when
some acquisition has not happened. Only the acquired suffix calls native closes. -/
def closeAttrSlotsStage (sem : MpiSemantics k) (r : Fin k) (onAbort onAllOk : Prop)
    (acquired : List (Fin k → Bool)) : Prop :=
  closeHandlesStage sem r onAbort onAllOk (List.replicate (4 - acquired.length) (fun _ => true) ++ acquired)

theorem closeAttrSlotsStage_holds (sem : MpiSemantics k) (r : Fin k)
    {onAbort onAllOk : Prop} (hAb : onAbort) (hOk : onAllOk) (acquired : List (Fin k → Bool)) :
    closeAttrSlotsStage sem r onAbort onAllOk acquired :=
  closeHandlesStage_holds sem r hAb hOk _

/-- `read_attr_phase` fills the reserved vector by decoding every eight-byte chunk. -/
def decodedAttrValues (chunks : List (Array Std.U8 8#usize)) (h : chunks.length ≤ Usize.max) :
    Slice Std.U64 :=
  Slice.from (chunks.map core.num.U64.from_le_bytes) (by simpa using h)

@[simp] theorem decodedAttrValues_length (chunks : List (Array Std.U8 8#usize)) (h) :
    (decodedAttrValues chunks h).length = chunks.length := by
  simp [decodedAttrValues, Slice.length]

theorem attrWord_roundTrip (w : Std.U64) :
    core.num.U64.from_le_bytes (core.num.U64.to_le_bytes w) = w := by
  apply UScalar.eq_of_val_eq
  rw [IoCommon.from_le_bytes_val, IoCommon.to_le_bytes_leValue]

/-- `close_optional` calls the native close only on ranks where the acquisition succeeded. -/
def localSlotCloseOk (opened closed : Fin k → Bool) : Fin k → Bool :=
  fun s => !opened s || closed s

/-- One `agreed_query` / `agree_phase` collective gate (`phase_word`, `allreduceMin`, `phase_passed`). -/
def agreedQueryStage (sem : MpiSemantics k) (r : Fin k) (queryOk : Fin k → Bool)
    (onFail onOk : Prop) : Prop :=
  ∃ w : Fin k → Std.I32,
    (∀ s, phase_word (queryOk s) = ok (w s)) ∧
    ∀ red : Std.I32,
      [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
      ∃ passed, phase_passed red = ok passed ∧
        (passed = false → onFail) ∧
        (passed = true → onOk)

theorem agreedQueryStage_holds (sem : MpiSemantics k) (r : Fin k) (queryOk : Fin k → Bool)
    {onFail onOk : Prop} (hFail : onFail) (hOk : onOk) :
    agreedQueryStage sem r queryOk onFail onOk := by
  obtain ⟨w, hw, hst⟩ := phase_final sem queryOk r
  exact ⟨w, hw, fun red hred => ⟨Agreement.phase queryOk, hst red hred, fun _ => hFail, fun _ => hOk⟩⟩

/-- Exact staged composition of `hdf5_io::read_agreed_attr_phase` (`read_attr_phase` +
`agree_bytes`, `hdf5_io.rs:2050-2136,2334-2350`):
1. `agreed_attr_exists` (`H5Aexists` query gate; 0 open handles on failure);
2. `metadata_gate(exists)` (missing attribute -> `.metadataMismatch`; 0 open handles);
3. `acquire(attr)` (`H5Aopen`; a peer may retain a handle even on collective rejection);
4. `acquire(datatype)` (`H5Aget_type`; closes local datatype/attribute handles on rejection);
5. `metadata_gate(typeOk)` (closes `[datatype, attr]` on mismatch);
6. `acquire(space)` (`H5Aget_space`; closes `[datatype, attr]` on all-failed);
7. `agreed_query(space_shape)` (`H5Sget_simple_extent_dims`; closes `[space, datatype, attr]`);
8. `parallelAttrLength` (32-bit `[dim]` -> `InvalidFile` BEFORE length mismatch!) + `metadata_gate`
   (closes `[space, datatype, attr]` on mismatch/invalidFile);
9. `checked_mul(8)` (`SizeLimit`) + `try_reserve_exact` (`AllocationFailed`) + `agree_phase`
   (closes `[space, datatype, attr]` on failure);
10. `acquire(memory)` (`H5Tcopy`; closes `[space, datatype, attr]` on all-failed);
11. `H5Aread` (`attr_code_phase`; closes on failure, decodes the read bytes on success);
12. `finish_attr_handles` (agrees every slot in order, aborting on first error);
13. `agree_bytes` (`values_equal_u64` + chunked `bytes_equal_u8` via `agreeBytes_final`): only on
    full agreement does `onValues` receive the decoded `Slice Std.U64`. -/
def readAgreedAttrPhaseStage (sem : MpiSemantics k) (r : Fin k)
    (expectedLen : Option Std.Usize) (maxLen : Std.Usize)
    (onErr : ParallelReadOutcome → Prop)
    (onValues : (vals : Slice Std.U64) →
      vals.length ≤ maxLen.val →
      (∀ e, expectedLen = some e → vals.length = e.val) → Prop) : Prop :=
  -- Step 1: `agreed_attr_exists`
  ∀ existsResult : Fin k → Except Std.I32 Bool,
    agreedQueryStage sem r (fun s => (existsResult s).isOk)
      (onErr (if (existsResult r).isOk then .collectivePrecondition else .native "H5Aexists"))
      -- Step 2: `metadata_gate(exists)`
      (∀ existsFlag : Fin k → Bool, (∀ s, existsResult s = .ok (existsFlag s)) →
        ∃ wEx : Fin k → Std.I32,
          (∀ s, phase_word (existsFlag s) = ok (wEx s)) ∧
          ∀ minEx maxEx : Std.I32,
            [minEx.val] = sem.allreduceMin (fun s => [(wEx s).val]) r →
            [maxEx.val] = sem.allreduceMax (fun s => [(wEx s).val]) r →
            ∃ allEx mixEx,
              collective_state_flags minEx maxEx = ok (allEx, mixEx) ∧
              (allEx = false → onErr (.check (.error (.failed .metadataMismatch)))) ∧
              (allEx = true →
                -- Step 3: `acquire(attr)`
                ∀ attrOpen closeAttr : Fin k → Bool,
                  agreedQueryStage sem r attrOpen
                    (closeAttrSlotsStage sem r (onErr .aborted) (onErr .collectivePrecondition)
                      [localSlotCloseOk attrOpen closeAttr])
                    -- Step 4: `acquire(datatype)` (`attr` is live)
                    (∀ typeOpen closeType : Fin k → Bool,
                        agreedQueryStage sem r typeOpen
                          (closeAttrSlotsStage sem r (onErr .aborted) (onErr .collectivePrecondition)
                            [localSlotCloseOk typeOpen closeType, closeAttr])
                          -- Step 5: `metadata_gate(typeOk)` (`[datatype, attr]` live)
                          (∀ typeOk : Fin k → Bool,
                            ∃ wTy : Fin k → Std.I32,
                              (∀ s, phase_word (typeOk s) = ok (wTy s)) ∧
                              ∀ minTy maxTy : Std.I32,
                                [minTy.val] = sem.allreduceMin (fun s => [(wTy s).val]) r →
                                [maxTy.val] = sem.allreduceMax (fun s => [(wTy s).val]) r →
                                ∃ allTy mixTy,
                                  collective_state_flags minTy maxTy = ok (allTy, mixTy) ∧
                                  (allTy = false →
                                    closeAttrSlotsStage sem r (onErr .aborted)
                                      (onErr (.check (.error (.failed .metadataMismatch))))
                                      [closeType, closeAttr]) ∧
                                  (allTy = true →
                                    -- Step 6: `acquire(space)` (`[datatype, attr]` live)
                                    ∀ spaceOpen closeSpace : Fin k → Bool,
                                      agreedQueryStage sem r spaceOpen
                                        (closeAttrSlotsStage sem r (onErr .aborted) (onErr .collectivePrecondition)
                                          [localSlotCloseOk spaceOpen closeSpace, closeType, closeAttr])
                                        -- Step 7: `agreed_query(space_shape)` (`[space, datatype, attr]` live)
                                        (∀ shapeResult : Fin k → Except Std.I32 (List Std.U64),
                                          agreedQueryStage sem r (fun s => (shapeResult s).isOk)
                                            (closeAttrSlotsStage sem r (onErr .aborted)
                                              (onErr (if (shapeResult r).isOk then .collectivePrecondition
                                                else .native "H5Sget_simple_extent_dims"))
                                              [closeSpace, closeType, closeAttr])
                                            -- Step 8: `parallelAttrLength` + `metadata_gate`
                                            (∀ (shape : Fin k → List Std.U64), (∀ s, shapeResult s = .ok (shape s)) →
                                              ∀ isScalar : Fin k → Bool,
                                              let lenRes (s : Fin k) : Except Failure Std.Usize :=
                                                parallelAttrLength (shape s) (isScalar s) expectedLen maxLen
                                              ∃ wLen : Fin k → Std.I32,
                                                (∀ s, phase_word (lenRes s).isOk = ok (wLen s)) ∧
                                                ∀ minL maxL : Std.I32,
                                                  [minL.val] = sem.allreduceMin (fun s => [(wLen s).val]) r →
                                                  [maxL.val] = sem.allreduceMax (fun s => [(wLen s).val]) r →
                                                  ∃ allL mixL,
                                                    collective_state_flags minL maxL = ok (allL, mixL) ∧
                                                    (allL = false →
                                                      let errF : Failure :=
                                                        if mixL then .metadataMismatch
                                                        else match lenRes r with
                                                          | .error e => e
                                                          | .ok _ => .metadataMismatch
                                                      closeAttrSlotsStage sem r (onErr .aborted)
                                                        (onErr (.check (.error (.failed errF))))
                                                        [closeSpace, closeType, closeAttr]) ∧
                                                    (allL = true →
                                                      ∀ (len : Fin k → Std.Usize)
                                                        (hlen : ∀ s, lenRes s = .ok (len s)),
                                                        -- Step 9: `checked_mul(8)` + `try_reserve_exact` + `agree_phase`
                                                        ∀ allocOk : Fin k → Bool,
                                                          let byteOk (s : Fin k) : Bool := decide ((len s).val * 8 ≤ Usize.max)
                                                          agreedQueryStage sem r (fun s => byteOk s && allocOk s)
                                                            (let errOut : ParallelReadOutcome :=
                                                               if !byteOk r then .check (.error (.failed .sizeLimit))
                                                               else if !allocOk r then .allocationFailed
                                                               else .collectivePrecondition
                                                             closeAttrSlotsStage sem r (onErr .aborted) (onErr errOut)
                                                               [closeSpace, closeType, closeAttr])
                                                            -- Step 10: `acquire(memory)`
                                                            (∀ memOpen closeMem : Fin k → Bool,
                                                              agreedQueryStage sem r memOpen
                                                                (closeAttrSlotsStage sem r (onErr .aborted) (onErr .collectivePrecondition)
                                                                  [localSlotCloseOk memOpen closeMem, closeSpace, closeType, closeAttr])
                                                                -- Step 11: `H5Aread` (`[memory, space, datatype, attr]` live)
                                                                (∀ readResult : Fin k → Except Std.I32 (List (Array Std.U8 8#usize)),
                                                                  agreedQueryStage sem r (fun s => (readResult s).isOk)
                                                                    (closeAttrSlotsStage sem r (onErr .aborted)
                                                                      (onErr (if (readResult r).isOk then .collectivePrecondition
                                                                        else .native "H5Aread"))
                                                                      [closeMem, closeSpace, closeType, closeAttr])
                                                                    (∀ (raw : Fin k → List (Array Std.U8 8#usize)),
                                                                      (∀ s, readResult s = .ok (raw s)) →
                                                                      ∀ hraw : ∀ s, (raw s).length = (len s).val,
                                                                      let localVals (s : Fin k) := decodedAttrValues (raw s)
                                                                        (by rw [hraw s]; exact usize_val_le_max (len s))
                                                                      -- Step 12: `finish_attr_handles`
                                                                      closeAttrSlotsStage sem r (onErr .aborted)
                                                                      -- Step 13: `agree_bytes` on the decoded u64 values
                                                                      (∀ valBytes : Fin k → Slice Std.U8,
                                                                        (∀ s, toBytes (valBytes s) =
                                                                          (localVals s).val.flatMap (fun w => Agreement.le64 w.val)) →
                                                                        ∀ lenSlice : Fin k → Slice Std.U64,
                                                                          (∀ s, wireU64 (lenSlice s) = [((valBytes s).length : ℤ)]) →
                                                                          ∀ minBL maxBL : Slice Std.U64,
                                                                            wireU64 minBL = sem.allreduceMin (fun s => wireU64 (lenSlice s)) r →
                                                                            wireU64 maxBL = sem.allreduceMax (fun s => wireU64 (lenSlice s)) r →
                                                                            ∃ blEq, values_equal_u64 minBL maxBL = ok blEq ∧
                                                                              (blEq = false → onErr .collectivePrecondition) ∧
                                                                              (blEq = true →
                                                                                ∃ nCh, agreement_chunk_count (valBytes r).len = ok nCh ∧
                                                                                  (∀ ch : Std.Usize, ch.val < nCh.val →
                                                                                    (∀ j < ch.val, chunkAgrees (fun s => toBytes (valBytes s)) (valBytes r).length j) →
                                                                                    ∃ st sp, agreement_chunk_bounds (valBytes r).len ch = ok (st, sp) ∧
                                                                                      ∀ chunk : Fin k → Slice Std.U8,
                                                                                        (∀ s, toBytes (chunk s) =
                                                                                          ((toBytes (valBytes s)).drop st.val).take (sp.val - st.val)) →
                                                                                        ∀ minB maxB : Slice Std.U8,
                                                                                          wireU8 minB = sem.allreduceMin (fun s => wireU8 (chunk s)) r →
                                                                                          wireU8 maxB = sem.allreduceMax (fun s => wireU8 (chunk s)) r →
                                                                                          ∃ bEq, bytes_equal_u8 minB maxB = ok bEq ∧
                                                                                            (bEq = false → onErr .collectivePrecondition)) ∧
                                                                                  ((∀ ch < nCh.val, chunkAgrees (fun s => toBytes (valBytes s)) (valBytes r).length ch) →
                                                                                    onValues (localVals r)
                                                                                      (by
                                                                                        simp only [localVals, decodedAttrValues_length, hraw]
                                                                                        exact (parallelAttrLength_ok_bounds (hlen r)).1)
                                                                                      (by
                                                                                        intro e he
                                                                                        simp only [localVals, decodedAttrValues_length, hraw]
                                                                                        exact (parallelAttrLength_ok_bounds (hlen r)).2 e he))))
                                                                      [closeMem, closeSpace, closeType, closeAttr])))))))))))

theorem readAgreedAttrPhaseStage_holds (sem : MpiSemantics k) (r : Fin k)
    (expectedLen : Option Std.Usize) (maxLen : Std.Usize)
    {onErr : ParallelReadOutcome → Prop}
    {onValues : (vals : Slice Std.U64) →
      vals.length ≤ maxLen.val →
      (∀ e, expectedLen = some e → vals.length = e.val) → Prop}
    (hErr : ∀ o, onErr o)
    (hVal : ∀ vals hle hexp, onValues vals hle hexp) :
    readAgreedAttrPhaseStage sem r expectedLen maxLen onErr onValues := by
  intro existsResult
  apply agreedQueryStage_holds sem r (fun s => (existsResult s).isOk) (hErr _)
  intro existsFlag _
  obtain ⟨wEx, hwEx, hstEx⟩ := anyOk_final sem existsFlag r
  refine ⟨wEx, hwEx, fun minEx maxEx hminEx hmaxEx => ?_⟩
  obtain ⟨allEx, mixEx, hflEx, _, _, _⟩ := hstEx minEx maxEx hminEx hmaxEx
  refine ⟨allEx, mixEx, hflEx, fun _ => hErr _, fun _ => ?_⟩
  intro attrOpen closeAttr
  apply agreedQueryStage_holds sem r attrOpen
    (closeAttrSlotsStage_holds sem r (hErr _) (hErr _) [localSlotCloseOk attrOpen closeAttr])
  intro typeOpen closeType
  apply agreedQueryStage_holds sem r typeOpen
    (closeAttrSlotsStage_holds sem r (hErr _) (hErr _) [localSlotCloseOk typeOpen closeType, closeAttr])
  intro typeOk
  obtain ⟨wTy, hwTy, hstTy⟩ := anyOk_final sem typeOk r
  refine ⟨wTy, hwTy, fun minTy maxTy hminTy hmaxTy => ?_⟩
  obtain ⟨allTy, mixTy, hflTy, _, _, _⟩ := hstTy minTy maxTy hminTy hmaxTy
  refine ⟨allTy, mixTy, hflTy,
    fun _ => closeAttrSlotsStage_holds sem r (hErr _) (hErr _) [closeType, closeAttr],
    fun _ => ?_⟩
  intro spaceOpen closeSpace
  apply agreedQueryStage_holds sem r spaceOpen
    (closeAttrSlotsStage_holds sem r (hErr _) (hErr _)
      [localSlotCloseOk spaceOpen closeSpace, closeType, closeAttr])
  intro shapeResult
  apply agreedQueryStage_holds sem r (fun s => (shapeResult s).isOk)
    (closeAttrSlotsStage_holds sem r (hErr _) (hErr _) [closeSpace, closeType, closeAttr])
  intro shape _ isScalar
  let lenRes (s : Fin k) : Except Failure Std.Usize :=
    parallelAttrLength (shape s) (isScalar s) expectedLen maxLen
  obtain ⟨wLen, hwLen, hstLen⟩ := anyOk_final sem (fun s => (lenRes s).isOk) r
  refine ⟨wLen, hwLen, fun minL maxL hminL hmaxL => ?_⟩
  obtain ⟨allL, mixL, hflL, _, _, _⟩ := hstLen minL maxL hminL hmaxL
  refine ⟨allL, mixL, hflL,
    fun _ => closeAttrSlotsStage_holds sem r (hErr _) (hErr _) [closeSpace, closeType, closeAttr],
    fun _ => ?_⟩
  intro len hlen allocOk
  apply agreedQueryStage_holds sem r (fun s => decide ((len s).val * 8 ≤ Usize.max) && allocOk s)
    (closeAttrSlotsStage_holds sem r (hErr _) (hErr _) [closeSpace, closeType, closeAttr])
  intro memOpen closeMem
  apply agreedQueryStage_holds sem r memOpen
    (closeAttrSlotsStage_holds sem r (hErr _) (hErr _)
      [localSlotCloseOk memOpen closeMem, closeSpace, closeType, closeAttr])
  intro readResult
  apply agreedQueryStage_holds sem r (fun s => (readResult s).isOk)
    (closeAttrSlotsStage_holds sem r (hErr _) (hErr _) [closeMem, closeSpace, closeType, closeAttr])
  intro raw _ hraw
  apply closeAttrSlotsStage_holds sem r (hErr _)
  intro valBytes _ lenSlice hlenSlice minBL maxBL hminBL hmaxBL
  obtain ⟨blEq, hblEq, hblSpec⟩ :=
    agreeBytes_final sem valBytes r lenSlice hlenSlice minBL maxBL hminBL hmaxBL
  refine ⟨blEq, hblEq, fun _ => hErr _, fun hblT => ?_⟩
  simp only [hblT, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hblSpec
  obtain ⟨_, nCh, hnCh, _, hchLoop, _⟩ := hblSpec
  refine ⟨nCh, hnCh, fun ch hch hprev => ?_, fun _ => hVal (decodedAttrValues (raw r) _) _ _⟩
  obtain ⟨st, sp, hbd, _, _, _, hstep⟩ := hchLoop ch hch hprev
  refine ⟨st, sp, hbd, fun chunk hchunk minB maxB hminB hmaxB => ?_⟩
  obtain ⟨bEq, hbEq, _, _⟩ := hstep chunk hchunk minB maxB hminB hmaxB
  exact ⟨bEq, hbEq, fun _ => hErr _⟩

/-- Exact staged composition of `hdf5_io::attribute_absent_phase` (`hdf5_io.rs:2365-2378`):
1. `agreed_attr_exists` (`H5Aexists` query gate BEFORE the Boolean check!);
2. `metadata_gate(!extraExists)` (`collective_state`). -/
def attributeAbsentPhaseStage (sem : MpiSemantics k) (r : Fin k)
    (onErr : ParallelReadOutcome → Prop) (onAbsent : Prop) : Prop :=
  ∀ existsResult : Fin k → Except Std.I32 Bool,
    agreedQueryStage sem r (fun s => (existsResult s).isOk)
      (onErr (if (existsResult r).isOk then .collectivePrecondition else .native "H5Aexists"))
      (∀ extraExists : Fin k → Bool, (∀ s, existsResult s = .ok (extraExists s)) →
        ∃ wAbs : Fin k → Std.I32,
          (∀ s, phase_word (!extraExists s) = ok (wAbs s)) ∧
          ∀ minAbs maxAbs : Std.I32,
            [minAbs.val] = sem.allreduceMin (fun s => [(wAbs s).val]) r →
            [maxAbs.val] = sem.allreduceMax (fun s => [(wAbs s).val]) r →
            ∃ allAbs mixAbs,
              collective_state_flags minAbs maxAbs = ok (allAbs, mixAbs) ∧
              (allAbs = false → onErr (.check (.error (.failed .metadataMismatch)))) ∧
              (allAbs = true → onAbsent))

theorem attributeAbsentPhaseStage_holds (sem : MpiSemantics k) (r : Fin k)
    {onErr : ParallelReadOutcome → Prop} {onAbsent : Prop}
    (hErr : ∀ o, onErr o) (hAbs : onAbsent) :
    attributeAbsentPhaseStage sem r onErr onAbsent := by
  intro existsResult
  apply agreedQueryStage_holds sem r (fun s => (existsResult s).isOk) (hErr _)
  intro extraExists _
  obtain ⟨wAbs, hwAbs, hstAbs⟩ := anyOk_final sem (fun s => !extraExists s) r
  refine ⟨wAbs, hwAbs, fun minAbs maxAbs hminAbs hmaxAbs => ?_⟩
  obtain ⟨allAbs, mixAbs, hflAbs, _, _, _⟩ := hstAbs minAbs maxAbs hminAbs hmaxAbs
  exact ⟨allAbs, mixAbs, hflAbs, fun _ => hErr _, fun _ => hAbs⟩

/-! ## 4. `HeaderDecisions.Attributes.readParallel` (`hdf5_io.rs::read_schema_metadata`) -/

private lemma scalar_matches_one (x y : Std.U64) :
    scalar_matches (one x) y = ok (x.val == y.val) := by
  rw [SerialHdf5Refinement.scalar_matches_spec, SerialHdf5Refinement.one_val]
  congr 1
  simp only [List.cons.injEq, and_true]
  rw [Bool.eq_iff_iff, decide_eq_true_eq, beq_iff_eq]
  exact UScalar.eq_equiv x y

private def commit_complete_bool (cs : SchemaKernel.CommitStateKernel) : Bool :=
  match cs with | .Complete => true | _ => false

/-- Helper extracting the sole `Std.U64` element of a length-1 attribute slice. -/
def sliceHeadU64 (s : Slice Std.U64) (h : s.length = 1) : Std.U64 :=
  s.val[0]'(by rw [← Slice.length]; omega)

lemma slice_eq_one_of_length_one (s : Slice Std.U64) (h : s.length = 1) :
    s.val = [sliceHeadU64 s h] := by
  apply List.ext_getElem
  · simpa [Slice.length] using h
  · intro i hi1 _
    have hi0 : i = 0 := by
      have : s.val.length = 1 := h
      omega
    subst hi0
    rfl

/-- **`HeaderDecisions.Attributes.readParallel`** (`hdf5_io.rs::read_schema_metadata`,
`SchemaReadMode::Read`): stages attribute reads and their checks. This lemma does not
establish the entry's full result projection (`hdf5_io.rs:1825-2136,2334-2380`):
1. `readAgreedAttrPhaseStage` for `Version`, `Commit`, `Rank`, `TypeCode` (each with
   `expectedLen = some 1, maxLen = 1`, where `1 * 8 = 8 ≤ Usize.max` is proved unreachable to
   overflow, while native/missing/type/shape/32-bit-`InvalidFile`/alloc/cleanup/`agree_bytes` exits
   are all individually staged and stop before reading later attributes);
2. `Metadata::check_retired_scalar` (`retired_scalar_width` + `check_retired_scalar`): a retired
   scalar on v4 exits immediately with `.check (.error (.unsupportedScalar code.val))` — equal to
   `Attributes.readParallel` for any downstream `width`, `extraRank`, `shapesOk` — BEFORE reading
   `Width` or `ExtraRank`;
3. `readAgreedAttrPhaseStage` for `Width` and `ExtraRank`;
4. `expected.matches_view` (five `scalar_matches` calls), `rank_in_range(erank[0])`, `accept_commit`
   (`commit_state`), and the first `metadata_gate` (`phase_word`, `allreduceMin`, `allreduceMax`,
   `collective_state_flags`): failure exits BEFORE `finish_schema_shapes` with
   `.check (Attributes.readParallel ...)` for any `shapesOk`; success proves
   `extraRank.val = vextra.length ≤ 1024 ≤ Usize.max`;
5. `finish_schema_shapes`: if `0 < vextra.length`, `readAgreedAttrPhaseStage` for `ExtraShape`
   (`maxLen = vextra.len ≤ 1024`, so `len * 8 ≤ 8192 ≤ Usize.max` is proved!); else
   `attributeAbsentPhaseStage` (staging the `H5Aexists` query BEFORE `metadata_gate(!extraExists)`);
   then `readAgreedAttrPhaseStage` for `GlobalShape`, `WriterGrid` (`maxLen = 1024`, byte-len fit
   proved!), and `WriterPermutation`; then `metadata_acceptance` (`element_count_u64_two`,
   `shape_bytes_fit`, `valid_shape`, `same_extents` ×2, `check_writer_grid`, `is_permutation`) and
   the final `metadata_gate` matching `Attributes.readParallel`. -/
theorem readParallel_support (sem : MpiSemantics k) (vglobal vextra : Slice Std.Usize)
    (vcode : Std.U64) (vwidth : Std.Usize) (r : Fin k) :
    -- 1. Version
    readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
      (fun o => ∃ out : ParallelReadOutcome, out = o)
      (fun version _ hVerLen =>
        let ver := sliceHeadU64 version (hVerLen 1#usize rfl)
        -- 2. Commit (missing Commit exits here BEFORE TypeCode / check_retired_scalar!)
        readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
          (fun o => ∃ out : ParallelReadOutcome, out = o)
          (fun commitS _ hComLen =>
            let commit := sliceHeadU64 commitS (hComLen 1#usize rfl)
            -- 3. Rank
            readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
              (fun o => ∃ out : ParallelReadOutcome, out = o)
              (fun rankS _ hRkLen =>
                let rank := sliceHeadU64 rankS (hRkLen 1#usize rfl)
                -- 4. TypeCode
                readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
                  (fun o => ∃ out : ParallelReadOutcome, out = o)
                  (fun codeS _ hCdLen =>
                    let code := sliceHeadU64 codeS (hCdLen 1#usize rfl)
                    -- 5. `Metadata::check_retired_scalar(&version, type_code[0])`
                    ∃ rw retRes,
                      FormatKernel.retired_scalar_width code = ok rw ∧
                      check_retired_scalar version rw.isSome = ok retRes ∧
                      (retRes = .Err .RetiredScalar →
                        ∀ (width extraRank : Std.U64) (shapesOk : Bool),
                          Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, shapesOk⟩
                            (requestedOf vglobal vextra vcode vwidth) r =
                            .error (.unsupportedScalar code.val)) ∧
                      (retRes = .Ok true ∨ retRes = .Ok false →
                        -- 6. Width (only read after retired-scalar check passes!)
                        readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
                          (fun o => ∃ out : ParallelReadOutcome, out = o)
                          (fun widthS _ hWdLen =>
                            let width := sliceHeadU64 widthS (hWdLen 1#usize rfl)
                            -- 7. ExtraRank
                            readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
                              (fun o => ∃ out : ParallelReadOutcome, out = o)
                              (fun erankS _ hErLen =>
                                let extraRank := sliceHeadU64 erankS (hErLen 1#usize rfl)
                                -- 8. `matches_view`, `rank_in_range(erank[0])`, `accept_commit`, first `metadata_gate`
                                ∃ mv mr mc mw me erOk cs,
                                  scalar_matches version 4#u64 = ok mv ∧
                                  scalar_matches rankS (UScalar.cast .U64 vglobal.len) = ok mr ∧
                                  scalar_matches codeS vcode = ok mc ∧
                                  scalar_matches widthS (UScalar.cast .U64 vwidth) = ok mw ∧
                                  scalar_matches erankS (UScalar.cast .U64 vextra.len) = ok me ∧
                                  SchemaKernel.rank_in_range extraRank = ok erOk ∧
                                  SchemaKernel.commit_state commit = ok cs ∧
                                  let metaOk := mv && mr && mc && mw && me && erOk
                                  let gateOk := metaOk && commit_complete_bool cs
                                  ∃ w1 : Fin k → Std.I32,
                                    (∀ s, phase_word gateOk = ok (w1 s)) ∧
                                    ∀ min1 max1 : Std.I32,
                                      [min1.val] = sem.allreduceMin (fun s => [(w1 s).val]) r →
                                      [max1.val] = sem.allreduceMax (fun s => [(w1 s).val]) r →
                                      ∃ all1 mix1,
                                        collective_state_flags min1 max1 = ok (all1, mix1) ∧
                                        (all1 = false →
                                          ∀ shapesOk : Bool,
                                            Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, shapesOk⟩
                                              (requestedOf vglobal vextra vcode vwidth) r =
                                              if metaOk then
                                                match cs with
                                                | .Incomplete => .error (.failed .incompleteFile)
                                                | _ => .error (.failed .invalidFile)
                                              else .error (.failed .metadataMismatch)) ∧
                                        (all1 = true →
                                          extraRank.val = vextra.length ∧
                                          vextra.length ≤ 1024 ∧
                                          vextra.length ≤ Usize.max ∧
                                          vextra.length * 8 ≤ Usize.max ∧
                                          ∀ (noExtra : Slice Std.U64), noExtra.val = [] →
                                            let shapeErr (o : ParallelReadOutcome) : Prop :=
                                              (o = .check (.error (.failed .metadataMismatch)) →
                                                Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                  (requestedOf vglobal vextra vcode vwidth) r =
                                                  .error (.failed .metadataMismatch)) ∧
                                              (∃ out : ParallelReadOutcome, out = o)
                                            let afterExtra (stored : Slice Std.U64) : Prop :=
                                              -- 9b. GlobalShape (missing GlobalShape exits here BEFORE WriterGrid!)
                                              readAgreedAttrPhaseStage sem r (some vglobal.len) vglobal.len shapeErr
                                                (fun global _ _ =>
                                                  -- 9c. WriterGrid (`maxLen = 1024`: byte len ≤ 8192 ≤ Usize.max!)
                                                  readAgreedAttrPhaseStage sem r none 1024#usize shapeErr
                                                    (fun grid _hGridLe _ =>
                                                      grid.length * 8 ≤ Usize.max ∧
                                                      -- 9d. WriterPermutation
                                                      readAgreedAttrPhaseStage sem r (some vglobal.len) vglobal.len shapeErr
                                                        (fun perm _ _ =>
                                                          -- 10. `metadata_acceptance` + final `metadata_gate`
                                                          ∃ ec bf vs gs xs g p,
                                                            FormatKernel.element_count_u64_two global stored = ok ec ∧
                                                            shape_bytes_fit ec false (UScalar.cast .U64 vwidth) = ok bf ∧
                                                            FormatKernel.valid_shape global = ok vs ∧
                                                            SchemaKernel.same_extents global vglobal = ok gs ∧
                                                            SchemaKernel.same_extents stored vextra = ok xs ∧
                                                            SchemaKernel.check_writer_grid grid vglobal.len = ok g ∧
                                                            FormatKernel.is_permutation perm vglobal.len = ok p ∧
                                                            let shapeOk := bf && vs && gs && xs &&
                                                              (match (generalizing := false) g with | .Ok () => true | _ => false) && p
                                                            ∃ w2 : Fin k → Std.I32,
                                                              (∀ s, phase_word shapeOk = ok (w2 s)) ∧
                                                              ∀ min2 max2 : Std.I32,
                                                                [min2.val] = sem.allreduceMin (fun s => [(w2 s).val]) r →
                                                                [max2.val] = sem.allreduceMax (fun s => [(w2 s).val]) r →
                                                                ∃ all2 mix2,
                                                                  collective_state_flags min2 max2 = ok (all2, mix2) ∧
                                                                  Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, shapeOk⟩
                                                                    (requestedOf vglobal vextra vcode vwidth) r =
                                                                    if all2 then .ok () else .error (.failed .metadataMismatch))))
                                            -- 9a. ExtraShape (present vs absent)
                                            if 0 < vextra.length then
                                              readAgreedAttrPhaseStage sem r (some vextra.len) vextra.len shapeErr
                                                (fun stored _ _ => afterExtra stored)
                                            else
                                              attributeAbsentPhaseStage sem r shapeErr (afterExtra noExtra))))))))) := by
  have gateConst (b : Bool) (e : Option Failure) :
      IoFormat.metadataGateImpl Failure.metadataMismatch (fun _ : Fin k => b) (fun _ => e) r =
        if b then none else some (e.getD .metadataMismatch) := by
    have hsp := IoFormat.metadataGateImpl_refines_spec Failure.metadataMismatch
      (fun _ : Fin k => b) (fun _ => e)
    cases b with
    | true => exact hsp.1 (fun _ => rfl) r
    | false => exact hsp.2.2 (fun _ => rfl) r
  apply readAgreedAttrPhaseStage_holds sem r (some 1#usize) 1#usize (fun o => ⟨o, rfl⟩)
  intro version _ hVerLen
  let ver := sliceHeadU64 version (hVerLen 1#usize rfl)
  have hversion : version.val = [ver] := slice_eq_one_of_length_one version (hVerLen 1#usize rfl)
  apply readAgreedAttrPhaseStage_holds sem r (some 1#usize) 1#usize (fun o => ⟨o, rfl⟩)
  intro commitS _ hComLen
  let commit := sliceHeadU64 commitS (hComLen 1#usize rfl)
  apply readAgreedAttrPhaseStage_holds sem r (some 1#usize) 1#usize (fun o => ⟨o, rfl⟩)
  intro rankS _ hRkLen
  let rank := sliceHeadU64 rankS (hRkLen 1#usize rfl)
  have hrankS : rankS.val = [rank] := slice_eq_one_of_length_one rankS (hRkLen 1#usize rfl)
  apply readAgreedAttrPhaseStage_holds sem r (some 1#usize) 1#usize (fun o => ⟨o, rfl⟩)
  intro codeS _ hCdLen
  let code := sliceHeadU64 codeS (hCdLen 1#usize rfl)
  have hcodeS : codeS.val = [code] := slice_eq_one_of_length_one codeS (hCdLen 1#usize rfl)
  obtain ⟨rw, retRes, hrw, hret, hretSpec⟩ := IoDecisionsRefinement.hdf5Retired_final version code
  rw [hversion] at hretSpec
  refine ⟨rw, retRes, hrw, hret, ?_, ?_⟩
  · intro hErr width extraRank shapesOk
    rw [hErr] at hretSpec
    have hretT : IoFormat.hdf5Retired ver.val code.val = true := by
      cases h : IoFormat.hdf5Retired ver.val code.val <;> simp [h] at hretSpec; rfl
    unfold Attributes.readParallel require
    unfold IoFormat.hdf5Retired at hretT
    dsimp only
    change (if !(ver.val == 4 && (IoFormat.retired.lookup code.val).isSome) then Except.ok ()
        else Except.error (HeaderError.unsupportedScalar code.val)) >>= _ = _
    rw [hretT]; rfl
  · intro hNotErr
    have hnotRet4 : !(decide (ver.val = 4) && (IoFormat.retired.lookup code.val).isSome) = true := by
      have hne : retRes ≠ .Err .RetiredScalar := by
        rcases hNotErr with h | h <;> rw [h] <;> intro hcontra <;> cases hcontra
      have hrf : IoFormat.hdf5Retired ver.val code.val = false := by
        cases h : IoFormat.hdf5Retired ver.val code.val with
        | false => rfl
        | true => simp [h] at hretSpec; exact absurd hretSpec hne
      unfold IoFormat.hdf5Retired at hrf
      simpa using congrArg not hrf
    apply readAgreedAttrPhaseStage_holds sem r (some 1#usize) 1#usize (fun o => ⟨o, rfl⟩)
    intro widthS _ hWdLen
    let width := sliceHeadU64 widthS (hWdLen 1#usize rfl)
    have hwidthS : widthS.val = [width] := slice_eq_one_of_length_one widthS (hWdLen 1#usize rfl)
    apply readAgreedAttrPhaseStage_holds sem r (some 1#usize) 1#usize (fun o => ⟨o, rfl⟩)
    intro erankS _ hErLen
    let extraRank := sliceHeadU64 erankS (hErLen 1#usize rfl)
    have herankS : erankS.val = [extraRank] := slice_eq_one_of_length_one erankS (hErLen 1#usize rfl)
    have hmv : scalar_matches version 4#u64 = ok (ver.val == 4) := by
      rw [SerialHdf5Refinement.scalar_matches_spec, hversion]; congr 1
      simp only [List.cons.injEq, and_true]
      rw [Bool.eq_iff_iff, decide_eq_true_eq, beq_iff_eq]; exact UScalar.eq_equiv ver 4#u64
    have hmr : scalar_matches rankS (UScalar.cast .U64 vglobal.len) = ok (rank.val == vglobal.length) := by
      rw [SerialHdf5Refinement.scalar_matches_spec, hrankS]; congr 1
      simp only [List.cons.injEq, and_true]
      rw [Bool.eq_iff_iff, decide_eq_true_eq, beq_iff_eq, UScalar.eq_equiv, cast_u64_val, Slice.len_val]
    have hmc : scalar_matches codeS vcode = ok (code.val == vcode.val) := by
      rw [SerialHdf5Refinement.scalar_matches_spec, hcodeS]; congr 1
      simp only [List.cons.injEq, and_true]
      rw [Bool.eq_iff_iff, decide_eq_true_eq, beq_iff_eq]; exact UScalar.eq_equiv code vcode
    have hmw : scalar_matches widthS (UScalar.cast .U64 vwidth) = ok (width.val == vwidth.val) := by
      rw [SerialHdf5Refinement.scalar_matches_spec, hwidthS]; congr 1
      simp only [List.cons.injEq, and_true]
      rw [Bool.eq_iff_iff, decide_eq_true_eq, beq_iff_eq, UScalar.eq_equiv, cast_u64_val]
    have hme : scalar_matches erankS (UScalar.cast .U64 vextra.len) = ok (extraRank.val == vextra.length) := by
      rw [SerialHdf5Refinement.scalar_matches_spec, herankS]; congr 1
      simp only [List.cons.injEq, and_true]
      rw [Bool.eq_iff_iff, decide_eq_true_eq, beq_iff_eq, UScalar.eq_equiv, cast_u64_val, Slice.len_val]
    have herOk : SchemaKernel.rank_in_range extraRank = ok (decide (extraRank.val ≤ 1024)) :=
      (SchemaKernelRefinement.combined_rank_in_range_iff extraRank 0#u64).1
    obtain ⟨cs, hcs, hcsSpec⟩ := IoDecisionsRefinement.acceptCommit_hdf5_final commit
    let mv := (ver.val == 4)
    let mr := (rank.val == vglobal.length)
    let mc := (code.val == vcode.val)
    let mw := (width.val == vwidth.val)
    let me := (extraRank.val == vextra.length)
    let erOk := decide (extraRank.val ≤ 1024)
    let metaOk := mv && mr && mc && mw && me && erOk
    let gateOk := metaOk && commit_complete_bool cs
    obtain ⟨w1, hw1, hst1⟩ := anyOk_final sem (fun _ : Fin k => gateOk) r
    have hmatchesEq : ∀ sh,
        Attributes.matchesView ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, sh⟩
          (requestedOf vglobal vextra vcode vwidth) = (mv && mr && mc && mw && me) := by
      intro sh
      unfold Attributes.matchesView requestedOf
      simp [mv, mr, mc, mw, me]
    have hcsEq : (match acceptCommit commit.val with
        | .error (.failed e) => some e
        | _ => none) = match (generalizing := false) cs with
          | .Complete => none
          | .Incomplete => some .incompleteFile
          | .Invalid => some .invalidFile := by
      rw [hcsSpec]
      cases cs <;> rfl
    have hcsIsNone : (match acceptCommit commit.val with
        | .error (.failed e) => some e
        | _ => none).isNone = commit_complete_bool cs := by
      rw [hcsEq]; cases cs <;> rfl
    refine ⟨mv, mr, mc, mw, me, erOk, cs, hmv, hmr, hmc, hmw, hme, herOk, hcs,
      w1, hw1, fun min1 max1 hmin1 hmax1 => ?_⟩
    obtain ⟨all1, mix1, hfl1, hall1, _, _⟩ := hst1 min1 max1 hmin1 hmax1
    have hall1Eq : all1 = gateOk := by
      rw [hall1]
      unfold PencilSpec.Algorithm.Array.Preflight.collectiveValid
      cases gateOk <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
    refine ⟨all1, mix1, hfl1, ?_, ?_⟩
    · intro hall1F shapesOk
      have hgateF : gateOk = false := hall1Eq.symm.trans hall1F
      unfold Attributes.readParallel
      dsimp only
      have hreqOk : require (!(ver.val == 4 && (IoFormat.retired.lookup code.val).isSome))
          (.unsupportedScalar code.val) = .ok () := by
        unfold require
        have h' : (!(ver.val == 4 && (IoFormat.retired.lookup code.val).isSome)) = true := by
          simpa using hnotRet4
        rw [h']; rfl
      rw [hreqOk]; simp only [Bind.bind, Except.bind]
      rw [hmatchesEq shapesOk, gateConst]
      change (match if (metaOk && (match acceptCommit commit.val with
              | .error (.failed e) => some e | _ => none).isNone) = true then none
          else some ((if metaOk = true then
              match acceptCommit commit.val with | .error (.failed e) => some e | _ => none
            else none).getD .metadataMismatch) with
        | some e => Except.error (HeaderError.failed e)
        | none => match IoFormat.metadataGateImpl Failure.metadataMismatch (fun _ => shapesOk) (fun _ => none) r with
            | some e => Except.error (HeaderError.failed e)
            | none => Except.ok ()) = _
      rw [hcsSpec]
      change _ = if metaOk = true then _ else _
      cases hm : metaOk with
      | false =>
        simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte, Option.getD_none]
      | true =>
        have hccF : commit_complete_bool cs = false := by
          have : (metaOk && commit_complete_bool cs) = false := hgateF
          rw [hm] at this; simpa using this
        cases hcs' : cs with
        | Complete => rw [hcs'] at hccF; cases hccF
        | Incomplete =>
          simp only [IoDecisionsRefinement.acceptOf, Option.isNone_some,
            Bool.and_false, Bool.false_eq_true, ↓reduceIte, Option.getD_some]
        | Invalid =>
          simp only [IoDecisionsRefinement.acceptOf, Option.isNone_some,
            Bool.and_false, Bool.false_eq_true, ↓reduceIte, Option.getD_some]
    · intro hall1T
      have hgateT : gateOk = true := hall1Eq.symm.trans hall1T
      have hmetaT : metaOk = true := (Bool.and_eq_true_iff.mp hgateT).1
      have hccT : commit_complete_bool cs = true := (Bool.and_eq_true_iff.mp hgateT).2
      have hmeT : me = true := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp hmetaT).1).2
      have herT : erOk = true := (Bool.and_eq_true_iff.mp hmetaT).2
      have hextraEq : extraRank.val = vextra.length := beq_iff_eq.mp hmeT
      have hextraLe : vextra.length ≤ 1024 := by rw [← hextraEq]; exact of_decide_eq_true herT
      have hU := usize_max_ge
      have hReadShape : ∀ sh : Bool,
          Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, sh⟩
            (requestedOf vglobal vextra vcode vwidth) r =
            if sh then .ok () else .error (.failed .metadataMismatch) := by
        intro sh
        unfold Attributes.readParallel
        dsimp only
        have hreqOk : require (!(ver.val == 4 && (IoFormat.retired.lookup code.val).isSome))
            (.unsupportedScalar code.val) = .ok () := by
          unfold require
          have h' : (!(ver.val == 4 && (IoFormat.retired.lookup code.val).isSome)) = true := by
            simpa using hnotRet4
          rw [h']; rfl
        rw [hreqOk]; simp only [Bind.bind, Except.bind]
        rw [hmatchesEq sh, gateConst]
        change (match if (metaOk && (match acceptCommit commit.val with
                | .error (.failed e) => some e | _ => none).isNone) = true then none
            else some ((if metaOk = true then
                match acceptCommit commit.val with | .error (.failed e) => some e | _ => none
              else none).getD .metadataMismatch) with
          | some e => Except.error (HeaderError.failed e)
          | none => match IoFormat.metadataGateImpl Failure.metadataMismatch (fun _ => sh) (fun _ => none) r with
              | some e => Except.error (HeaderError.failed e)
              | none => Except.ok ()) = _
        rw [hcsSpec]
        cases hcs' : cs
        · simp only [IoDecisionsRefinement.acceptOf, hmetaT, Bool.and_true, ↓reduceIte,
            Option.isNone_none, gateConst]
          cases sh <;> rfl
        · rw [hcs'] at hccT; cases hccT
        · rw [hcs'] at hccT; cases hccT
      refine ⟨hextraEq, hextraLe, by omega, by omega, fun noExtra _ => ?_⟩
      have hShapeErr : ∀ o : ParallelReadOutcome,
          (o = .check (.error (.failed .metadataMismatch)) →
            Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
              (requestedOf vglobal vextra vcode vwidth) r =
              .error (.failed .metadataMismatch)) ∧
          (∃ out : ParallelReadOutcome, out = o) := fun o =>
        ⟨fun _ => hReadShape false, ⟨o, rfl⟩⟩
      have hAfter : ∀ stored : Slice Std.U64,
          readAgreedAttrPhaseStage sem r (some vglobal.len) vglobal.len
            (fun o =>
              (o = .check (.error (.failed .metadataMismatch)) →
                Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                  (requestedOf vglobal vextra vcode vwidth) r =
                  .error (.failed .metadataMismatch)) ∧
              (∃ out : ParallelReadOutcome, out = o))
            (fun global _ _ =>
              readAgreedAttrPhaseStage sem r none 1024#usize
                (fun o =>
                  (o = .check (.error (.failed .metadataMismatch)) →
                    Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                      (requestedOf vglobal vextra vcode vwidth) r =
                      .error (.failed .metadataMismatch)) ∧
                  (∃ out : ParallelReadOutcome, out = o))
                (fun grid hGridLe _ =>
                  grid.length * 8 ≤ Usize.max ∧
                  readAgreedAttrPhaseStage sem r (some vglobal.len) vglobal.len
                    (fun o =>
                      (o = .check (.error (.failed .metadataMismatch)) →
                        Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                          (requestedOf vglobal vextra vcode vwidth) r =
                          .error (.failed .metadataMismatch)) ∧
                      (∃ out : ParallelReadOutcome, out = o))
                    (fun perm _ _ =>
                      ∃ ec bf vs gs xs g p,
                        FormatKernel.element_count_u64_two global stored = ok ec ∧
                        shape_bytes_fit ec false (UScalar.cast .U64 vwidth) = ok bf ∧
                        FormatKernel.valid_shape global = ok vs ∧
                        SchemaKernel.same_extents global vglobal = ok gs ∧
                        SchemaKernel.same_extents stored vextra = ok xs ∧
                        SchemaKernel.check_writer_grid grid vglobal.len = ok g ∧
                        FormatKernel.is_permutation perm vglobal.len = ok p ∧
                        let shapeOk := bf && vs && gs && xs &&
                          (match (generalizing := false) g with | .Ok () => true | _ => false) && p
                        ∃ w2 : Fin k → Std.I32,
                          (∀ s, phase_word shapeOk = ok (w2 s)) ∧
                          ∀ min2 max2 : Std.I32,
                            [min2.val] = sem.allreduceMin (fun s => [(w2 s).val]) r →
                            [max2.val] = sem.allreduceMax (fun s => [(w2 s).val]) r →
                            ∃ all2 mix2,
                              collective_state_flags min2 max2 = ok (all2, mix2) ∧
                              Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, shapeOk⟩
                                (requestedOf vglobal vextra vcode vwidth) r =
                                if all2 then .ok () else .error (.failed .metadataMismatch)))) := by
        intro stored
        apply readAgreedAttrPhaseStage_holds sem r (some vglobal.len) vglobal.len hShapeErr
        intro global _ _
        apply readAgreedAttrPhaseStage_holds sem r none 1024#usize hShapeErr
        intro grid hGridLe _
        have h1024 : (1024#usize).val = 1024 := rfl
        refine ⟨by omega, ?_⟩
        apply readAgreedAttrPhaseStage_holds sem r (some vglobal.len) vglobal.len hShapeErr
        intro perm _ _
        obtain ⟨ec, hec, _⟩ := wp_spec_to_exists (FormatKernelRefinement.element_count_u64_two_spec global stored)
        obtain ⟨bf, hbf⟩ : ∃ bf, shape_bytes_fit ec false (UScalar.cast .U64 vwidth) = ok bf :=
          ⟨_, SerialHdf5Refinement.shape_bytes_fit_spec ec false (UScalar.cast .U64 vwidth)⟩
        obtain ⟨vs, hvs, _⟩ := wp_spec_to_exists (FormatKernelRefinement.valid_shape_spec global)
        let gs : Bool := decide (global.val.map (·.val) = vals vglobal)
        have hgs : SchemaKernel.same_extents global vglobal = ok gs :=
          (SchemaKernelRefinement.same_extents_iff global vglobal).1
        let xs : Bool := decide (stored.val.map (·.val) = vals vextra)
        have hxs : SchemaKernel.same_extents stored vextra = ok xs :=
          (SchemaKernelRefinement.same_extents_iff stored vextra).1
        obtain ⟨g, hg, _⟩ := SchemaKernelRefinement.check_writer_grid_refines_both_backends grid vglobal.len
        let p : Bool := IoFormat.isPermutationImpl vglobal.len.val (perm.val.map (·.val))
        have hp : FormatKernel.is_permutation perm vglobal.len = ok p :=
          FormatKernelRefinement.is_permutation_refines_spec perm vglobal.len
        let shapeOk : Bool := bf && vs && gs && xs &&
          (match (generalizing := false) g with | .Ok () => true | _ => false) && p
        obtain ⟨w2, hw2, hst2⟩ := anyOk_final sem (fun _ : Fin k => shapeOk) r
        refine ⟨ec, bf, vs, gs, xs, g, p, hec, hbf, hvs, hgs, hxs, hg, hp,
          w2, hw2, fun min2 max2 hmin2 hmax2 => ?_⟩
        obtain ⟨all2, mix2, hfl2, hall2, _, _⟩ := hst2 min2 max2 hmin2 hmax2
        have hall2Eq : all2 = shapeOk := by
          rw [hall2]
          unfold PencilSpec.Algorithm.Array.Preflight.collectiveValid
          cases shapeOk <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
        refine ⟨all2, mix2, hfl2, ?_⟩
        rw [hReadShape shapeOk, hall2Eq]
      split_ifs with hexPos
      · exact readAgreedAttrPhaseStage_holds sem r (some vextra.len) vextra.len hShapeErr
          (fun stored _ _ => hAfter stored)
      · exact attributeAbsentPhaseStage_holds sem r hShapeErr (hAfter noExtra)

/-! ## 5. Shared collection preparation / staging models (`collections.rs`, `mpi_io.rs`, `named_mpi.rs`, `hdf5_io.rs`) -/

/-- Exact local error produced by `collections::prepare_metadata` (`preflight = Some _`) before
`agree_prepared`: `checked_mul(count)` + `checked_local_byte_count(combined, width, 2147483647)`
produce `.byteLimit` whenever `localElements * count > Usize.max` or
`localElements * count * width > PublicMpiByteLimit`; otherwise `otherErr` carries the concrete
later preflight error (`mpiPrepareOtherErr`). -/
def collectionLocalByteErr (localElems count width : ℕ)
    (otherErr : Option AgreementEntry.LocalError) : Option AgreementEntry.LocalError :=
  if localElems * count ≤ Usize.max then
    if localElems * count * width ≤ PublicMpiByteLimit then otherErr
    else some .byteLimit
  else some .byteLimit

/-- Concrete non-byte-limit local preparation error in `collections::prepare_metadata`
(`preflight = Some kind`, `collections.rs:144-190`) after `checked_mul` and
`checked_local_byte_count` pass:
1. combined rank `extra.len() + 1 + N > 1024` (or `extra.len() + 1 > Usize.max`) → `.sizeLimit`
2. `try_vec_cap(n)` reservation fails (`!reserveDims`) → `.allocationFailed`
3. `mpi_io::build_layout`:
   - `mpi_subarray_rank` fails (`N + dims.length = 0`, `> 1024`, or `> PublicMpiByteLimit`) → `.sizeLimit`
   - `format::native_subarray`'s three `try_vec_zeroed(rank)` reservations fail (`!reserveLayout`) → `.allocationFailed`
   - `mpi_subarray_words` fails (`IoFormat.buildMpiLayout ... = none`) → `.sizeLimit`
4. `check_mpi_global_payload(kind, global, dims, width, Usize.max)` fails → `.sizeLimit`.
By construction this never returns `some .byteLimit`. -/
def mpiPrepareOtherErr (kind : GlobalPayloadKind) {N : ℕ}
    (global spatial starts : Fin N → ℕ) (dims : List ℕ)
    (combined width : ℕ) (reserveDims reserveLayout : Bool) :
    Option AgreementEntry.LocalError :=
  if dims.length > Usize.max ∨ 1024 < dims.length + N then
    some (.other .sizeLimit)
  else if !reserveDims then
    some (.other .allocationFailed)
  else if 1024 < N + dims.length + 1 then
    some (.other .sizeLimit)
  else if !reserveLayout then
    some (.other .allocationFailed)
  else if (IoFormat.buildMpiLayout global spatial starts dims combined width).isNone then
    some (.other .sizeLimit)
  else match globalPayloadSpec kind (List.ofFn global) dims width Usize.max with
    | .Ok () => none
    | .Err _ => some (.other .sizeLimit)

private lemma mpiPrepareOtherErr_ne_byteLimit (kind : GlobalPayloadKind) {N : ℕ}
    (global spatial starts : Fin N → ℕ) (dims : List ℕ)
    (combined width : ℕ) (reserveDims reserveLayout : Bool) :
    mpiPrepareOtherErr kind global spatial starts dims combined width reserveDims reserveLayout ≠
      some .byteLimit := by
  unfold mpiPrepareOtherErr
  split_ifs
  all_goals first | (simp; done) | (cases globalPayloadSpec kind (List.ofFn global) dims width Usize.max <;> simp)

/-- HDF5's local `prepare_metadata` branch: reserve the trailing count axis only after
checking the combined rank. `count = 0` never reaches this branch (`header` rejects it). -/
def collectionPreparedDims {N M count : ℕ} (call : Collections.Call N M count) (reserve : ℕ → Bool) :
    Except PreAgreementError (List ℕ) :=
  if h : count = 0 then .error .collectivePrecondition
  else
    haveI : NeZero count := ⟨h⟩
    let dims := call.dims
    if 1024 < dims.length + N then .error .sizeLimit
    else if reserve dims.length then .ok dims
    else .error .allocationFailed

/-- `stage_collection` checks element count, then byte count, before asking `prepare_read` to
reserve the byte buffer. The reservation oracle is not consulted on either overflow. -/
def collectionReadStaging (memberLen count width : ℕ) (reserve : ℕ → Bool) :
    Except PreAgreementError (ℕ × ℕ) :=
  let len := memberLen * count
  let bytes := len * width
  if len > Usize.max then .error .sizeLimit
  else if bytes > Usize.max then .error .sizeLimit
  else if reserve bytes then .ok (len, bytes)
  else .error .allocationFailed

/-- Exact local error of `mpi_io::read_mpi_inner`'s post-`stage_collection` / pre-`prepare_mpi_options`
`agree_prepared("path preparation")` (`mpi_io.rs:582-601`): runs `checked_local_byte_count`, a
second `build_layout` (with its own three `try_vec_zeroed(rank)` reservations `reserveLayout2`),
and `path_cstring`. Any failure here (including rank-0 second `build_layout` `AllocationFailed`)
occurs after 1 staging call and before `prepare_mpi_options`, and is bound to `Checks.stagingOk = false`
(`(.staging, true)`). -/
def anonMpiPathPrepErr {N : ℕ} (global spatial starts : Fin N → ℕ) (dims : List ℕ)
    (combined width : ℕ) (pathOk reserveLayout2 : Bool) :
    Option AgreementEntry.LocalError :=
  if PublicMpiByteLimit < combined * width then
    some .byteLimit
  else if !reserveLayout2 then
    some (.other .allocationFailed)
  else if (IoFormat.buildMpiLayout global spatial starts dims combined width).isNone then
    some (.other .sizeLimit)
  else if !pathOk then
    some (.other .invalidPath)
  else none

/-- Exact local error of `named_mpi::read_named_inner`'s post-`stage_collection` / pre-`open_named_ready`
target preparation (`preflight_path`'s `path_cstring` + `prepare_read_target`'s second `build_layout`
and `reserve_agreed`, `named_mpi.rs:1447-1457`). Bound to `Checks.stagingOk = false`
(`(.staging, true)`); native `MPI_Info` creation inside `open_named_ready` (`FAIL_INFO_SET`)
belongs to `Checks.validationOk = false` (`(.validation, true)`). -/
def namedMpiTargetPrepErr {N : ℕ} (global spatial starts : Fin N → ℕ) (dims : List ℕ)
    (combined width : ℕ) (pathOk reserveLayout2 reserveTarget : Bool) :
    Option AgreementEntry.LocalError :=
  if !pathOk then
    some (.other .invalidPath)
  else if PublicMpiByteLimit < combined * width then
    some .byteLimit
  else if !reserveLayout2 then
    some (.other .allocationFailed)
  else if (IoFormat.buildMpiLayout global spatial starts dims combined width).isNone then
    some (.other .sizeLimit)
  else if !reserveTarget then
    some (.other .allocationFailed)
  else none

/-- Exact local error of `hdf5_io::preflight_hdf5`'s post-`stage_collection` / pre-`validate_options`
staging preparation (`descriptor_path` + `prepare_read_staging`, `hdf5_io.rs:186-187,2502-2548`):
- `!pathOk` → `.invalidPath`;
- combined rank `N + dims.length` outside `1..=32` (`H5S_MAX_RANK = 32`, e.g. rank 33
  `SizeLimit("HDF5 rank")` before `validate_options`) → `.sizeLimit`;
- `try_vec_cap(rank)` x 3 (`!reserveH5Layout`) → `.allocationFailed`;
- `to_hsize` (`!hsizeOk`) → `.sizeLimit`;
- `combined * width > Usize.max` → `.sizeLimit`;
- `staging.try_reserve_exact(bytes)` (`!reserveH5Staging`) → `.allocationFailed`.
Bound to `Checks.stagingOk = false` (`(.staging, true)` with 1 staging call) on both `.anonHdf5`
and `.namedHdf5`. -/
def hdf5ReadStagingErr (spatialRank dimsLen combined width : ℕ)
    (pathOk reserveH5Layout hsizeOk reserveH5Staging : Bool) : Option PreAgreementError :=
  if !pathOk then some .invalidPath
  else if spatialRank + dimsLen = 0 ∨ 32 < spatialRank + dimsLen then some .sizeLimit
  else if !reserveH5Layout then some .allocationFailed
  else if !hsizeOk then some .sizeLimit
  else if Usize.max < combined * width then some .sizeLimit
  else if !reserveH5Staging then some .allocationFailed
  else none

/-- Helper linking `values_equal_u64` on `collection_fixed_header` to `headerOk`. -/
private lemma valuesEqual_fixed_iff (sem : MpiSemantics k)
    (operation : Fin k → Std.U64) (counts : Fin k → Std.Usize) (r : Fin k)
    (fixed : Fin k → Array Std.U64 5#usize)
    (hwire : ∀ s, wireU64 (fixed s).to_slice =
      [0x494f0000, ((operation s).val : ℤ), 4, ((counts s).val : ℤ), 1])
    (minH maxH : Slice Std.U64)
    (hmin : wireU64 minH = sem.allreduceMin (fun s => wireU64 (fixed s).to_slice) r)
    (hmax : wireU64 maxH = sem.allreduceMax (fun s => wireU64 (fixed s).to_slice) r) :
    ∃ headerEq, values_equal_u64 minH maxH = ok headerEq ∧
      (headerEq = true ↔ ∀ s, (operation s).val = (operation r).val ∧ (counts s).val = (counts r).val) := by
  have hlen5 : ∀ s, (fixed s).to_slice.length = 5 := fun _ => by simp [Array.to_slice, Slice.length]
  have hveq := valuesEqual_final sem (fun s => (fixed s).to_slice) hlen5 r minH maxH hmin hmax
  let modelHdr : Fin k → Fin 5 → ℕ := fun s => ![0x494f0000, (operation s).val, 4, (counts s).val, 1]
  have hhdrFn : (fun s (i : Fin 5) => (((fixed s).to_slice).val[i.val]!).val) = modelHdr := by
    funext s i
    have hi := congrArg (fun l => l.getD i.val 0) (hwire s)
    have hget : (wireU64 (fixed s).to_slice).getD i.val 0 =
        ((((fixed s).to_slice).val[i.val]!).val : ℤ) := by
      unfold wireU64
      rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem!_eq_getElem?_getD]
      cases (fixed s).to_slice.val[i.val]? <;> rfl
    rw [hget] at hi
    fin_cases i <;> exact Int.ofNat.inj (by simpa [modelHdr] using hi)
  rw [hhdrFn] at hveq
  refine ⟨_, hveq, ?_⟩
  rw [decide_eq_true_eq, Agreement.valuesEqual_iff]
  constructor
  · intro hall s
    have hsr := hall s r
    exact ⟨congrFun hsr 1, congrFun hsr 3⟩
  · intro hsame a b
    funext i
    have ha := hsame a; have hb := hsame b
    fin_cases i <;> simp [modelHdr, ha.1, hb.1, ha.2, hb.2]

/-- Staged `descriptor_agreement` + `agree_decomposition` pre-staging gate shared by all four
collection read paths (`collections.rs:226-227`): rejects divergent paths, invalid/oversized
descriptors, allocation failures, or mismatched decompositions with **zero staging calls**
(`.preStagingError e`), and only invokes `onPrepared` when both pass. -/
def agreeControlsStage (sem : MpiSemantics k) (ranks : Std.U64)
    (calls : Fin k → Agreement.Controls) (r : Fin k)
    (onErr : PreAgreementError → Prop) (onOk : Prop) : Prop :=
  ∀ {H : Type} (hInst : OptionHints H) (hints : Fin k → H)
    (cMode : Fin k → Std.U64) (cExtra : Fin k → Slice Std.U64)
    (cCount cMaxK cMaxV : Fin k → Std.Usize),
    (∀ s, (calls s).mode = (cMode s).val) →
    (∀ s, (calls s).extra = (cExtra s).val.map (·.val)) →
    (∀ s, (cCount s).val = (calls s).hints.length) →
    (∀ s, (calls s).maxKey = (cMaxK s).val) →
    (∀ s, (calls s).maxVal = (cMaxV s).val) →
    (∀ s, HintBytes hInst (hints s) (calls s).hints) →
    ∀ (cOut : ∀ (s : Fin k) (sz : Std.Usize),
        (calls s).size = some sz.val → (calls s).builds = true → Slice Std.U8),
      (∀ s sz hs hb, (cOut s sz hs hb).length = sz.val) →
      ∃ (cBuilt : Fin k → Except PreAgreementError Agreement.Bytes)
        (wBuild : Fin k → Std.I32),
        (∀ s,
          (∃ sr, options_descriptor_size hInst (cExtra s).len (hints s) (cCount s) = ok sr ∧
            match sr with
            | .Err _ => cBuilt s = .error .sizeLimit
            | .Ok sz =>
                ∃ hs : (calls s).size = some sz.val,
                  if hb : (calls s).builds then
                    ∃ valid out',
                      write_options_descriptor hInst (cOut s sz hs hb)
                        (cMode s) (cExtra s) (hints s) (cCount s) (cMaxK s) (cMaxV s) = ok (valid, out') ∧
                      cBuilt s = if valid then .ok (toBytes out') else .error .invalidInput
                  else
                    cBuilt s = .error .allocationFailed) ∧
          phase_word (cBuilt s).isOk = ok (wBuild s)) ∧
        ∀ redBuild : Std.I32,
          [redBuild.val] = sem.allreduceMin (fun s => [(wBuild s).val]) r →
          ∃ allBuilt, phase_passed redBuild = ok allBuilt ∧
            if !allBuilt then
              onErr (match cBuilt r with
                | .error e => e
                | .ok _ => .collectivePrecondition)
            else
              ∀ cDesc : Fin k → Slice Std.U8,
                (∀ s, cBuilt s = .ok (toBytes (cDesc s))) →
                ∀ lenSlice : Fin k → Slice Std.U64,
                  (∀ s, wireU64 (lenSlice s) = [((cDesc s).length : ℤ)]) →
                  ∀ minLen maxLen : Slice Std.U64,
                    wireU64 minLen = sem.allreduceMin (fun s => wireU64 (lenSlice s)) r →
                    wireU64 maxLen = sem.allreduceMax (fun s => wireU64 (lenSlice s)) r →
                    ∃ lenEq, values_equal_u64 minLen maxLen = ok lenEq ∧
                      if !lenEq then
                        onErr .collectiveDescriptorMismatch
                      else
                        ∃ cLim, allgather_total (cDesc r).len ranks = ok cLim ∧
                          match cLim with
                          | .Err _ => onErr .sizeLimit
                          | .Ok cTotal =>
                              cTotal.val = (cDesc r).length * k ∧
                              ∃ wCD : Fin k → Std.I32,
                                (∀ s, phase_word (calls s).allocates = ok (wCD s)) ∧
                                ∀ redCD : Std.I32,
                                  [redCD.val] = sem.allreduceMin (fun s => [(wCD s).val]) r →
                                  ∃ cdAllocOk, phase_passed redCD = ok cdAllocOk ∧
                                    if !cdAllocOk then
                                      onErr (if (calls r).allocates then
                                        .collectivePrecondition else .allocationFailed)
                                    else
                                      ∀ cGath : Slice Std.U8,
                                        wireU8 cGath = sem.allgather (fun s => wireU8 (cDesc s)) r →
                                        ∃ cdEq, gathered_chunks_equal cGath (cDesc r) = ok cdEq ∧
                                          if !cdEq then
                                            onErr .collectiveDescriptorMismatch
                                          else
                                            onOk

private theorem agreeControlsStage_holds (sem : MpiSemantics k) (ranks : Std.U64)
    (hranks : ranks.val = k) (calls : Fin k → Agreement.Controls) (r : Fin k)
    {onErr : PreAgreementError → Prop} {onOk : Prop}
    (hErr : ∀ e, Agreement.agreeControls calls r = .error e → onErr e)
    (hOk : Agreement.agreeControls calls r = .ok () → onOk) :
    agreeControlsStage sem ranks calls r onErr onOk := by
  intro H hInst hints cMode cExtra cCount cMaxK cMaxV
    hcMode hcExtra hcCount hcMaxK hcMaxV hcHints cOut hcOut
  obtain ⟨cBuilt, wBuild, hbuild, hstep⟩ :=
    agreeControls_final sem ranks hranks hInst hints calls cMode cExtra cCount cMaxK cMaxV
      hcMode hcExtra hcCount hcMaxK hcMaxV hcHints cOut hcOut r
  refine ⟨cBuilt, wBuild, hbuild, fun redBuild hredBuild => ?_⟩
  obtain ⟨allBuilt, hab, habSpec⟩ := hstep redBuild hredBuild
  refine ⟨allBuilt, hab, ?_⟩
  cases habT : allBuilt
  · simp only [habT, Bool.not_false, ↓reduceIte] at habSpec ⊢
    cases hcr : cBuilt r with
    | error e => rw [hcr] at habSpec; exact hErr e habSpec
    | ok _ => rw [hcr] at habSpec; exact hErr .collectivePrecondition habSpec
  · simp only [habT, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at habSpec ⊢
    intro cDesc hcDesc lenSlice hlenSlice minLen maxLen hminLen hmaxLen
    obtain ⟨lenEq, hleq, hleqSpec⟩ := habSpec cDesc hcDesc lenSlice hlenSlice minLen maxLen hminLen hmaxLen
    refine ⟨lenEq, hleq, ?_⟩
    cases hleqT : lenEq
    · simp only [hleqT, Bool.not_false, ↓reduceIte] at hleqSpec ⊢
      exact hErr .collectiveDescriptorMismatch hleqSpec
    · simp only [hleqT, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hleqSpec ⊢
      obtain ⟨cLim, hcLim, hcLimSpec⟩ := hleqSpec
      refine ⟨cLim, hcLim, ?_⟩
      cases cLim with
      | Err _ => exact hErr .sizeLimit hcLimSpec
      | Ok cTotal =>
        obtain ⟨hcTot, wCD, hwCD, hstCD⟩ := hcLimSpec
        refine ⟨hcTot, wCD, hwCD, fun redCD hredCD => ?_⟩
        obtain ⟨cdAllocOk, hcdA, hcdASpec⟩ := hstCD redCD hredCD
        refine ⟨cdAllocOk, hcdA, ?_⟩
        cases hcdAT : cdAllocOk
        · simp only [Bool.not_false, ↓reduceIte]
          simp only [hcdAT, Bool.false_eq_true, ↓reduceIte] at hcdASpec
          by_cases ha : (calls r).allocates = true
          · rw [ite_eq_left ha] at hcdASpec ⊢; exact hErr .collectivePrecondition hcdASpec
          · rw [ite_eq_right ha] at hcdASpec ⊢; exact hErr .allocationFailed hcdASpec
        · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
          simp only [hcdAT, ↓reduceIte] at hcdASpec
          intro cGath hcGath
          obtain ⟨cdEq, hcdEq, hcdEqSpec⟩ := hcdASpec cGath hcGath
          refine ⟨cdEq, hcdEq, ?_⟩
          cases hcdEqT : cdEq
          · simp only [Bool.not_false, ↓reduceIte]
            simp only [hcdEqT, Bool.false_eq_true, ↓reduceIte] at hcdEqSpec
            exact hErr .collectiveDescriptorMismatch hcdEqSpec
          · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            simp only [hcdEqT, ↓reduceIte] at hcdEqSpec
            exact hOk hcdEqSpec

def postShapePrepareStage (sem : MpiSemantics k) (ranks : Std.U64)
    {N M count : ℕ} (hne : count ≠ 0) (calls : Fin k → Collections.Call N M count) (r : Fin k)
    (onPreStagingErr : PreAgreementError → Prop) (onPrepared : Prop) : Prop :=
  haveI : NeZero count := ⟨hne⟩
  -- `descriptor_agreement`
  ∀ (op : Fin k → Std.U64) (path : Fin k → Option (Slice Std.U8))
    (shape extra grid decomposition permutation : Fin k → Slice Std.Usize)
    (type_code : Fin k → Std.U64) (width : Fin k → Std.Usize),
    (∀ s, (calls s).primary.operation = (op s).val) →
    (∀ s, (calls s).primary.path = (path s).map toBytes) →
    (∀ s, (calls s).primary.shape = vals (shape s)) →
    (∀ s, (calls s).primary.extra = vals (extra s)) →
    (∀ s, (calls s).primary.grid = vals (grid s)) →
    (∀ s, (calls s).primary.decomp = vals (decomposition s)) →
    (∀ s, (calls s).primary.perm = vals (permutation s)) →
    (∀ s, (calls s).primary.typeCode = (type_code s).val) →
    (∀ s, (calls s).primary.width = (width s).val) →
    ∀ (out : ∀ (s : Fin k) (ps : Slice Std.U8),
        path s = some ps → (toBytes ps).contains 0 = false → Slice Std.U8),
      (∀ s ps hp hn, (out s ps hp hn).length = 64 * 1024) →
      ∃ (built : Fin k → Except PreAgreementError Agreement.Bytes)
        (localLen : Fin k → Std.Usize) (fixed : Fin k → Array Std.U64 5#usize),
        (∀ s,
          (match path s with
          | none => built s = .error .invalidPath ∧ localLen s = 0#usize
          | some _ => ∀ (ps : Slice Std.U8) (hps : path s = some ps),
              ∃ hasNul, ∃ hnul : primary_path_has_nul ps = ok hasNul,
                if hn : hasNul then
                  built s = .error .invalidPath ∧ localLen s = 0#usize
                else
                  ∃ wr out',
                    write_primary_descriptor (out s ps hps (by
                      rw [primary_path_has_nul_spec] at hnul
                      have heq := ok_inj hnul
                      rw [heq]; exact Bool.eq_false_iff.mpr hn))
                      ps (op s) (shape s) (extra s) (grid s) (decomposition s) (permutation s)
                      (type_code s) (width s) = ok (wr, out') ∧
                    match wr with
                    | .Err .SizeLimit => built s = .error .sizeLimit ∧ localLen s = 0#usize
                    | .Ok l => localLen s = l ∧ l.val ≤ out'.length ∧
                        built s = .ok ((toBytes out').take l.val)) ∧
          primary_fixed_header (op s) (localLen s) (built s).isOk = ok (fixed s)) ∧
        ∀ minFixed maxFixed : Slice Std.U64,
          wireU64 minFixed = sem.allreduceMin (fun s => wireU64 (fixed s).to_slice) r →
          wireU64 maxFixed = sem.allreduceMax (fun s => wireU64 (fixed s).to_slice) r →
          ∃ fixedEq, values_equal_u64 minFixed maxFixed = ok fixedEq ∧
            if !fixedEq then
              onPreStagingErr (match built r with | .error e => e | .ok _ => .collectiveDescriptorMismatch)
            else
              match built r with
              | .error e => onPreStagingErr e
              | .ok _ =>
                ∀ desc : Fin k → Slice Std.U8,
                  (∀ s, built s = .ok (toBytes (desc s))) →
                  ∃ lim, allgather_total (desc r).len ranks = ok lim ∧
                    match lim with
                    | .Err _ => onPreStagingErr .sizeLimit
                    | .Ok total =>
                        total.val = (desc r).length * k ∧
                        ∃ wDesc : Fin k → Std.I32,
                          (∀ s, phase_word (calls s).primary.allocates = ok (wDesc s)) ∧
                          ∀ redDesc : Std.I32,
                            [redDesc.val] = sem.allreduceMin (fun s => [(wDesc s).val]) r →
                            ∃ descAllocOk, phase_passed redDesc = ok descAllocOk ∧
                              if !descAllocOk then
                                onPreStagingErr (if (calls r).primary.allocates then
                                  .collectivePrecondition else .allocationFailed)
                              else
                                ∀ gathered : Slice Std.U8,
                                  wireU8 gathered = sem.allgather (fun s => wireU8 (desc s)) r →
                                  ∃ descEq, gathered_chunks_equal gathered (desc r) = ok descEq ∧
                                    if !descEq then
                                      onPreStagingErr .collectiveDescriptorMismatch
                                    else
                                      agreeControlsStage sem ranks (fun s => (calls s).axes) r
                                        onPreStagingErr onPrepared

private theorem postShapePrepareStage_holds (sem : MpiSemantics k) (ranks : Std.U64)
    (hranks : ranks.val = k) {N M count : ℕ} (hne : count ≠ 0) [NeZero count]
    (calls : Fin k → Collections.Call N M count) (r : Fin k)
    {onPreStagingErr : PreAgreementError → Prop} {onPrepared : Prop}
    (hErr : ∀ e, (Agreement.descriptorAgreement (fun s => (calls s).primary) r = .error e ∨
      (Agreement.descriptorAgreement (fun s => (calls s).primary) r = .ok () ∧
        Agreement.agreeControls (fun s => (calls s).axes) r = .error e)) → onPreStagingErr e)
    (hOk : Agreement.descriptorAgreement (fun s => (calls s).primary) r = .ok () →
      Agreement.agreeControls (fun s => (calls s).axes) r = .ok () → onPrepared) :
    postShapePrepareStage sem ranks hne calls r onPreStagingErr onPrepared := by
  unfold postShapePrepareStage
  intro op path shape extra grid decomposition permutation type_code width
    hop hpath hshape hextra hgrid hdecomp hperm htype hwidth out hout
  obtain ⟨built, localLen, fixed, hbuilt, hstep⟩ :=
    descriptorAgreement_final sem ranks hranks (fun s => (calls s).primary)
      op shape extra grid decomposition permutation type_code width path
      hop hshape hextra hgrid hdecomp hperm htype hwidth hpath out hout r
  refine ⟨built, localLen, fixed, hbuilt, fun minFixed maxFixed hminF hmaxF => ?_⟩
  obtain ⟨fixedEq, hfeq, hfeqSpec⟩ := hstep minFixed maxFixed hminF hmaxF
  refine ⟨fixedEq, hfeq, ?_⟩
  cases hfeqT : fixedEq
  · simp only [Bool.not_false, ↓reduceIte]
    simp only [hfeqT, Bool.not_false, ↓reduceIte] at hfeqSpec
    cases hb : built r with
    | error e => rw [hb] at hfeqSpec; exact hErr e (.inl hfeqSpec)
    | ok _ => rw [hb] at hfeqSpec; exact hErr .collectiveDescriptorMismatch (.inl hfeqSpec)
  · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    simp only [hfeqT, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hfeqSpec
    cases hb : built r with
    | error e => rw [hb] at hfeqSpec; exact hErr e (.inl hfeqSpec)
    | ok _ =>
      rw [hb] at hfeqSpec
      intro desc hdesc
      obtain ⟨lim, hlim, hlimSpec⟩ := hfeqSpec desc hdesc
      refine ⟨lim, hlim, ?_⟩
      cases lim with
      | Err _ => exact hErr .sizeLimit (.inl hlimSpec)
      | Ok total =>
        obtain ⟨htot, wDesc, hwDesc, hstDesc⟩ := hlimSpec
        refine ⟨htot, wDesc, hwDesc, fun redDesc hredDesc => ?_⟩
        obtain ⟨descAllocOk, hdao, hdaoSpec⟩ := hstDesc redDesc hredDesc
        refine ⟨descAllocOk, hdao, ?_⟩
        cases hdaoT : descAllocOk
        · simp only [Bool.not_false, ↓reduceIte]
          simp only [hdaoT, Bool.false_eq_true, ↓reduceIte] at hdaoSpec
          by_cases ha : (calls r).primary.allocates = true
          · rw [ite_eq_left ha] at hdaoSpec ⊢; exact hErr .collectivePrecondition (.inl hdaoSpec)
          · rw [ite_eq_right ha] at hdaoSpec ⊢; exact hErr .allocationFailed (.inl hdaoSpec)
        · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
          intro gathered hgath
          simp only [hdaoT, ↓reduceIte] at hdaoSpec
          obtain ⟨descEq, hdeq, hdeqSpec⟩ := hdaoSpec gathered hgath
          refine ⟨descEq, hdeq, ?_⟩
          cases hdeqT : descEq
          · simp only [Bool.not_false, ↓reduceIte]
            simp only [hdeqT, Bool.false_eq_true, ↓reduceIte] at hdeqSpec
            exact hErr .collectiveDescriptorMismatch (.inl hdeqSpec)
          · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            simp only [hdeqT, ↓reduceIte] at hdeqSpec
            exact agreeControlsStage_holds sem ranks hranks (fun s => (calls s).axes) r
              (fun e he => hErr e (.inr ⟨hdeqSpec, he⟩)) (fun hax => hOk hdeqSpec hax)

private lemma incompatible_step_helper (sem : MpiSemantics k)
    {C : Type} (inst : MpiProtocolKernel.MemberCompatibility C) (members : Fin k → C)
    (count : Std.Usize) (compatible : Fin k → Fin count.val → Bool)
    (hcall : ∀ s (i : Std.Usize) (h : i.val < count.val),
      inst.compatible (members s) i = ok (compatible s ⟨i.val, h⟩))
    (r : Fin k) :
    ∃ bad : Fin k → Std.U64,
      (∀ s, MpiProtocolKernel.first_incompatible inst (members s) count = ok (bad s)) ∧
      ∀ firstBad : Std.U64,
        [(firstBad.val : ℤ)] = sem.allreduceMin (fun s => [((bad s).val : ℤ)]) r →
        ∃ badIdx, incompatible_index firstBad = ok badIdx ∧
          match badIdx with
          | some idx =>
              idx.val = IoFormat.firstIncompatible compatible ∧
              IoFormat.firstIncompatible compatible ≠ 2 ^ 64 - 1
          | none =>
              IoFormat.firstIncompatible compatible = 2 ^ 64 - 1 := by
  have hcountLeU : count.val ≤ Usize.max := usize_val_le_max count
  have hU64 : Usize.max ≤ 2 ^ 64 - 1 := usize_max_le
  obtain ⟨bad, hbad, hfi⟩ := firstIncompatible_final sem inst members count compatible hcall r
  refine ⟨bad, hbad, fun firstBad hfb => ?_⟩
  have hfbEq : firstBad.val = IoFormat.firstIncompatible compatible := hfi firstBad hfb
  have hbound : firstBad.val = 2 ^ 64 - 1 ∨ firstBad.val ≤ Usize.max := by
    rw [hfbEq]
    by_cases hlt : count.val < 2 ^ 64
    · rcases IoFormat.firstIncompatible_spec compatible hlt with ⟨hmax, _⟩ | ⟨idx, hidx, _, _⟩
      · exact .inl hmax
      · right; rw [← hidx]; exact Nat.le_of_lt (lt_of_lt_of_le idx.isLt hcountLeU)
    · omega
  obtain ⟨badIdx, hbi, hbiSpec⟩ := incompatible_index_spec firstBad hbound
  refine ⟨badIdx, hbi, ?_⟩
  by_cases hmax : firstBad.val = 2 ^ 64 - 1
  · rw [ite_eq_left hmax] at hbiSpec
    subst hbiSpec
    exact hfbEq.symm.trans hmax
  · rw [ite_eq_right hmax] at hbiSpec
    obtain ⟨idx, rfl, hidxVal⟩ := hbiSpec
    exact ⟨hidxVal.trans hfbEq, fun h => hmax (hfbEq.trans h)⟩

private lemma agreePrepared_bytesOk_helper (sem : MpiSemantics k) {count : Std.Usize}
    (c : IoFormat.Checks k count.val)
    (localElems : Fin k → Std.Usize) (width : Std.Usize)
    (helem : ∀ s, (localElems s).val = c.localElements s)
    (hwidth : width.val = c.width) (hwidthPos : 0 < c.width)
    (otherErr : Fin k → Option AgreementEntry.LocalError)
    (hotherNoPriority : ∀ s, otherErr s ≠ some .byteLimit)
    (r : Fin k) :
    let localErr (s : Fin k) : Option AgreementEntry.LocalError :=
      collectionLocalByteErr (localElems s).val count.val width.val (otherErr s)
    ∃ wB : Fin k → Std.I32,
      (∀ s, preparation_state_word (preparationLocalOf (localErr s)) = ok (wB s)) ∧
      ∀ redB : Std.I32,
        [redB.val] = sem.allreduceMax (fun s => [(wB s).val]) r →
        ∃ outB, preparation_outcome redB = ok outB ∧
          (outB = .PriorityLimit ↔ c.bytesOk = false) ∧
          (outB = .Precondition → c.bytesOk = true ∧
            Agreement.phase (fun s => (otherErr s).isNone) = false) ∧
          (outB = .Ok → c.bytesOk = true ∧
            Agreement.phase (fun s => (otherErr s).isNone) = true) ∧
          AgreementEntry.agreePrepared localErr r =
            match outB with
            | .Ok => .ok ()
            | .PriorityLimit => .error .sizeLimit
            | .Precondition => match localErr r with
                | some (.other e) => .error e
                | _ => .error .collectivePrecondition := by
  have hmax := usize_max_ge
  have hlimVal : PublicMpiByteLimit = 2147483647 := rfl
  let localErr (s : Fin k) : Option AgreementEntry.LocalError :=
    collectionLocalByteErr (localElems s).val count.val width.val (otherErr s)
  obtain ⟨wB, hwB, hstB⟩ := agreePrepared_final sem localErr r
  refine ⟨wB, hwB, fun redB hredB => ?_⟩
  obtain ⟨outB, houtB, hagreeB⟩ := hstB redB hredB
  have hredEq : redB.val = univ.sup' univ_nonempty (fun s => (preparationStateNat (localErr s) : ℤ)) := by
    rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl) r] at hredB
    simp only [List.ofFn_succ, List.ofFn_zero, List.cons.injEq, and_true] at hredB
    rw [hredB]
    congr 1; funext s
    obtain ⟨w', hw', hv'⟩ := preparation_state_word_spec (localErr s)
    have heqw := ok_inj ((hwB s).symm.trans hw')
    simp only [heqw, hv']; rfl
  have hfitImpliesLocal : c.bytesOk = true → ∀ s : Fin k, localErr s = otherErr s := by
    intro hgood s
    have h1 : c.localElements s * count.val * c.width ≤ PublicMpiByteLimit := by
      unfold IoFormat.Checks.bytesOk at hgood
      rw [PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff] at hgood
      exact of_decide_eq_true (hgood s (mem_univ s))
    have h2 : c.localElements s * count.val ≤ Usize.max := by
      have := Nat.le_mul_of_pos_right (c.localElements s * count.val) hwidthPos
      rw [hlimVal] at h1; omega
    dsimp only [localErr]; unfold collectionLocalByteErr; rw [helem s, hwidth]
    rw [ite_eq_left h2, ite_eq_left h1]
  have hpriIff : outB = .PriorityLimit ↔ c.bytesOk = false := by
    constructor
    · intro hpr
      by_contra hnotF
      have hgood : c.bytesOk = true := Bool.eq_true_of_not_eq_false hnotF
      have hredLe1 : redB.val ≤ 1 := by
        rw [hredEq]; apply Finset.sup'_le _ _; intro s _
        rw [hfitImpliesLocal hgood s]
        cases ho : otherErr s with
        | none => simp [preparationStateNat]
        | some e =>
          cases e with
          | byteLimit => exact absurd ho (hotherNoPriority s)
          | other _ => simp [preparationStateNat]
      rw [preparation_outcome_spec] at houtB
      have houtEq := ok_inj houtB
      rw [hpr] at houtEq
      by_cases h0 : redB.val = 0
      · simp [h0] at houtEq
      · by_cases h2 : redB.val = 2
        · omega
        · simp [h0, h2] at houtEq
    · intro hbad
      have hex : ∃ s : Fin k, PublicMpiByteLimit < c.localElements s * count.val * c.width := by
        by_contra hall
        have hall' : ∀ s, c.localElements s * count.val * c.width ≤ PublicMpiByteLimit := fun s =>
          Nat.le_of_not_lt fun h => hall ⟨s, h⟩
        have ht : c.bytesOk = true := by
          unfold IoFormat.Checks.bytesOk
          rw [PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff]
          intro s _; exact decide_eq_true (hall' s)
        rw [ht] at hbad; cases hbad
      obtain ⟨s, hs⟩ := hex
      have hsErr : localErr s = some .byteLimit := by
        dsimp only [localErr]; unfold collectionLocalByteErr; rw [helem s, hwidth]
        split_ifs <;> first | rfl | omega
      have hredLe2 : redB.val ≤ 2 := by
        rw [hredEq]; apply Finset.sup'_le _ _; intro q _
        cases localErr q with
        | none => simp [preparationStateNat]
        | some e => cases e <;> simp [preparationStateNat]
      have hredGe2 : 2 ≤ redB.val := by
        rw [hredEq]
        have hs2 : (preparationStateNat (localErr s) : ℤ) = 2 := by rw [hsErr]; rfl
        exact hs2 ▸ Finset.le_sup' (fun q => (preparationStateNat (localErr q) : ℤ)) (mem_univ s)
      have hred2 : redB.val = 2 := by omega
      rw [preparation_outcome_spec, hred2] at houtB
      exact (ok_inj houtB).symm
  refine ⟨outB, houtB, hpriIff, ?_, ?_, hagreeB⟩
  · intro hprec
    have hgood : c.bytesOk = true := by
      cases hc : c.bytesOk
      · have hpr := hpriIff.mpr hc; rw [hprec] at hpr; cases hpr
      · rfl
    refine ⟨hgood, ?_⟩
    by_contra hnotF
    have hphT : Agreement.phase (fun s => (otherErr s).isNone) = true :=
      Bool.eq_true_of_not_eq_false hnotF
    have hallNone : ∀ s, otherErr s = none := fun s => by
      have hs := (Agreement.phase_iff _).mp hphT s
      cases ho : otherErr s with
      | none => rfl
      | some _ => simp [ho] at hs
    have hred0 : redB.val = 0 := by
      rw [hredEq]
      have h0 : (fun s : Fin k => (preparationStateNat (localErr s) : ℤ)) = fun _ => 0 := by
        funext s; rw [hfitImpliesLocal hgood s, hallNone s]; rfl
      rw [h0]; exact Finset.sup'_const _ _
    rw [preparation_outcome_spec, hred0] at houtB
    have houtEq := ok_inj houtB
    rw [hprec] at houtEq; cases houtEq
  · intro hokB
    have hgood : c.bytesOk = true := by
      cases hc : c.bytesOk
      · have hpr := hpriIff.mpr hc; rw [hokB] at hpr; cases hpr
      · rfl
    refine ⟨hgood, ?_⟩
    rw [Agreement.phase_iff]
    intro s
    have hred0 : redB.val = 0 := by
      rw [preparation_outcome_spec] at houtB
      have houtEq := ok_inj houtB
      rw [hokB] at houtEq
      by_cases h0 : redB.val = 0
      · exact h0
      · by_cases h2 : redB.val = 2
        · simp [h2] at houtEq
        · simp [h0, h2] at houtEq
    have hsLe : (preparationStateNat (localErr s) : ℤ) ≤ 0 := by
      have := Finset.le_sup' (fun q => (preparationStateNat (localErr q) : ℤ)) (mem_univ s)
      omega
    rw [hfitImpliesLocal hgood s] at hsLe
    cases ho : otherErr s with
    | none => rfl
    | some e => rw [ho] at hsLe; cases e <;> simp [preparationStateNat] at hsLe

private lemma mpiPrepareKernels_helper (kind : GlobalPayloadKind) {N : ℕ}
    (spatialRank : Std.Usize) (hN : spatialRank.val = N)
    (global spatial starts : Fin N → ℕ) (dims : List ℕ)
    (globalS dimsS localS startsS : Slice Std.Usize)
    (hglobal : vals globalS = List.ofFn global)
    (hlocal : vals localS = List.ofFn spatial)
    (hstarts : vals startsS = List.ofFn starts)
    (hdims : vals dimsS = dims)
    (combined width : Std.Usize) (wordMaxU64 : Std.U64) (hwordMax : wordMaxU64.val = Usize.max)
    (reserveDims reserveLayout : Bool) :
    ∃ cb, checked_local_byte_count combined width 2147483647#usize = ok cb ∧
      (combined.val * width.val ≤ PublicMpiByteLimit →
        ∃ b, cb = .Ok b ∧ b.val = combined.val * width.val ∧
          (dims.length ≤ Usize.max ∧ dims.length + N ≤ 1024 ∧ reserveDims = true →
            ∃ rk, mpi_subarray_rank spatialRank (Slice.len dimsS) = ok rk ∧
              match rk with
              | .Err _ =>
                  mpiPrepareOtherErr kind global spatial starts dims combined.val width.val
                    reserveDims reserveLayout = some (.other .sizeLimit)
              | .Ok rank =>
                  (reserveLayout = false →
                    mpiPrepareOtherErr kind global spatial starts dims combined.val width.val
                      reserveDims reserveLayout = some (.other .allocationFailed)) ∧
                  (reserveLayout = true →
                    ∀ g0 l0 s0 : Slice Std.I32,
                      g0.length = rank.val → l0.length = rank.val → s0.length = rank.val →
                      ∃ (rSub : core.result.Result Unit SubarrayWordError) (g' l' s' : Slice Std.I32),
                        mpi_subarray_words globalS dimsS localS startsS width g0 l0 s0 =
                          ok (rSub, g', l', s') ∧
                        match rSub with
                        | .Err _ =>
                            mpiPrepareOtherErr kind global spatial starts dims combined.val width.val
                              reserveDims reserveLayout = some (.other .sizeLimit)
                        | .Ok () =>
                            ∃ empty, subarray_empty b dimsS = ok empty ∧
                              ∃ gpRes, check_mpi_global_payload kind globalS dimsS width wordMaxU64 =
                                ok gpRes ∧
                              (gpRes = .Ok () ↔
                                mpiPrepareOtherErr kind global spatial starts dims combined.val width.val
                                  reserveDims reserveLayout = none)))) ∧
      (PublicMpiByteLimit < combined.val * width.val → cb = .Err .LocalByteLimit) := by
  have hlimVal : PublicMpiByteLimit = 2147483647 := rfl
  have hlimU : (2147483647#usize).val = 2147483647 := by scalar_tac
  obtain ⟨cb, hcb, hspec⟩ := checked_local_byte_count_spec combined width 2147483647#usize
  rw [hlimU] at hspec
  refine ⟨cb, hcb, ?_, ?_⟩
  · intro hle
    have hprod : combined.val * width.val ≤ 2147483647 := by rw [← hlimVal]; exact hle
    simp only [hprod, ↓reduceIte] at hspec
    cases cb with
    | Err _ => simp [resultVal] at hspec
    | Ok b =>
      simp only [resultVal, core.result.Result.Ok.injEq] at hspec
      refine ⟨b, rfl, hspec, ?_⟩
      intro ⟨hdimsU, hrank1024, hresDims⟩
      obtain ⟨cb2, hcb2, hlay⟩ := MpiSubarrayRefinement.buildMpiLayout_final
        global spatial starts dims globalS dimsS localS spatialRank hN hglobal hlocal hdims
        combined width 2147483647#usize hlimU
      have hcbEq : cb2 = .Ok b := ok_inj (hcb2.symm.trans hcb)
      subst hcbEq
      obtain ⟨rk, hrk, hrkSpec⟩ := hlay
      refine ⟨rk, hrk, ?_⟩
      have hdimsLen : (Slice.len dimsS).val = dims.length := by
        rw [Slice.len_val, ← vals_length, hdims]
      obtain ⟨rk2, hrk2, hrkVal⟩ := mpi_subarray_rank_spec spatialRank (Slice.len dimsS)
      have hrkEq : rk = rk2 := ok_inj (hrk.symm.trans hrk2)
      subst hrkEq
      rw [hN, hdimsLen] at hrkVal
      cases rk with
      | Err _ =>
        have hbad : ¬ (N + dims.length + 1 ≤ 1024) := by
          split_ifs at hrkVal with hgood
          · simp [resultVal] at hrkVal
          · exact hgood
        unfold mpiPrepareOtherErr
        rw [ite_eq_right (by omega), hresDims]
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        rw [ite_eq_left (by omega)]
      | Ok rank =>
        have hgoodRank : N + dims.length + 1 ≤ 1024 := by
          split_ifs at hrkVal with hgood
          · exact hgood
          · simp [resultVal] at hrkVal
        have hnotSubBad : ¬ (1024 < N + dims.length + 1) := by omega
        refine ⟨?_, ?_⟩
        · intro hrf
          unfold mpiPrepareOtherErr
          rw [ite_eq_right (by omega), hresDims]
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
          rw [ite_eq_right hnotSubBad, hrf]
          simp
        · intro hrt g0 l0 s0 hg0 hl0 hs0
          obtain ⟨rSub, g', l', s', hw, hSubSpec⟩ := hrkSpec g0 l0 s0 hg0 hl0 hs0 startsS hstarts
          refine ⟨rSub, g', l', s', hw, ?_⟩
          cases rSub with
          | Err _ =>
            unfold mpiPrepareOtherErr
            rw [ite_eq_right (by omega), hresDims]
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            rw [ite_eq_right hnotSubBad, hrt]
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            rw [hSubSpec]; rfl
          | Ok u =>
            cases u
            obtain ⟨empty, hempty, layout, hlaySome, _⟩ := hSubSpec
            refine ⟨empty, hempty, ?_⟩
            refine ⟨globalPayloadSpec kind (globalS.val.map (·.val)) (dimsS.val.map (·.val))
              width.val wordMaxU64.val,
              check_mpi_global_payload_refines_spec kind globalS dimsS width wordMaxU64, ?_⟩
            have hgv : globalS.val.map (·.val) = List.ofFn global := hglobal
            have hdv : dimsS.val.map (·.val) = dims := hdims
            rw [hgv, hdv, hwordMax]
            unfold mpiPrepareOtherErr
            rw [ite_eq_right (by omega), hresDims]
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            rw [ite_eq_right hnotSubBad, hrt]
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            rw [hlaySome]
            simp only [Option.isNone_some, Bool.false_eq_true, ↓reduceIte]
            cases globalPayloadSpec kind (List.ofFn global) dims width.val Usize.max <;> simp
  · intro hgt
    have hprod : ¬ combined.val * width.val ≤ 2147483647 := by rw [← hlimVal]; omega
    simp only [hprod, ↓reduceIte] at hspec
    cases cb with
    | Ok _ => simp [resultVal] at hspec
    | Err e =>
      simp only [resultVal, core.result.Result.Err.injEq] at hspec
      rw [hspec]

private lemma agreePrepared_noPriority_helper (sem : MpiSemantics k)
    (localErr : Fin k → Option AgreementEntry.LocalError)
    (hnoPriority : ∀ s, localErr s ≠ some .byteLimit) (r : Fin k) :
    ∃ w : Fin k → Std.I32,
      (∀ s, preparation_state_word (preparationLocalOf (localErr s)) = ok (w s)) ∧
      ∀ red : Std.I32,
        [red.val] = sem.allreduceMax (fun s => [(w s).val]) r →
        ∃ out, preparation_outcome red = ok out ∧
          out ≠ .PriorityLimit ∧
          (out = .Precondition ↔ Agreement.phase (fun s => (localErr s).isNone) = false) ∧
          (out = .Ok ↔ Agreement.phase (fun s => (localErr s).isNone) = true) := by
  obtain ⟨w, hw, hst⟩ := agreePrepared_final sem localErr r
  refine ⟨w, hw, fun red hred => ?_⟩
  obtain ⟨out, hout, _⟩ := hst red hred
  have hredEq : red.val = univ.sup' univ_nonempty (fun s => (preparationStateNat (localErr s) : ℤ)) := by
    rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl) r] at hred
    simp only [List.ofFn_succ, List.ofFn_zero, List.cons.injEq, and_true] at hred
    rw [hred]
    congr 1; funext s
    obtain ⟨w', hw', hv'⟩ := preparation_state_word_spec (localErr s)
    have heqw := ok_inj ((hw s).symm.trans hw')
    simp only [heqw, hv']; rfl
  have hredLe1 : red.val ≤ 1 := by
    rw [hredEq]; apply Finset.sup'_le _ _; intro s _
    cases h : localErr s with
    | none => simp [preparationStateNat]
    | some e =>
      cases e with
      | byteLimit => exact absurd h (hnoPriority s)
      | other _ => simp [preparationStateNat]
  have hredGe0 : 0 ≤ red.val := by
    rw [hredEq]
    have h0 := Finset.le_sup' (fun q : Fin k => (preparationStateNat (localErr q) : ℤ)) (mem_univ (0 : Fin k))
    omega
  have houtEq : out = if red.val = 0 then .Ok else if red.val = 2 then .PriorityLimit else .Precondition := by
    rw [preparation_outcome_spec] at hout
    exact (ok_inj hout).symm
  have hnoP : out ≠ .PriorityLimit := by
    rw [houtEq]
    by_cases h0 : red.val = 0
    · simp [h0]
    · have hne2 : red.val ≠ 2 := by omega
      simp [h0, hne2]
  have hokIff : out = .Ok ↔ Agreement.phase (fun s => (localErr s).isNone) = true := by
    constructor
    · intro hok
      have h0 : red.val = 0 := by
        rw [houtEq] at hok
        by_cases hz : red.val = 0
        · exact hz
        · have hne2 : red.val ≠ 2 := by omega
          simp [hz, hne2] at hok
      rw [Agreement.phase_iff]
      intro s
      have hsLe : (preparationStateNat (localErr s) : ℤ) ≤ 0 := by
        have := Finset.le_sup' (fun q => (preparationStateNat (localErr q) : ℤ)) (mem_univ s)
        omega
      cases h : localErr s with
      | none => rfl
      | some e => rw [h] at hsLe; cases e <;> simp [preparationStateNat] at hsLe
    · intro hph
      have hall : ∀ s, localErr s = none := fun s => by
        have hs := (Agreement.phase_iff _).mp hph s
        cases h : localErr s with
        | none => rfl
        | some _ => simp [h] at hs
      have h0 : red.val = 0 := by
        rw [hredEq]
        have hf : (fun s : Fin k => (preparationStateNat (localErr s) : ℤ)) = fun _ => 0 := by
          funext s; rw [hall s]; rfl
        rw [hf]; exact Finset.sup'_const _ _
      rw [houtEq]; simp [h0]
  refine ⟨out, hout, hnoP, ?_, hokIff⟩
  cases out with
  | Ok =>
    have hT := hokIff.mp rfl
    simp [hT]
  | PriorityLimit => exact absurd rfl hnoP
  | Precondition =>
    have hF : Agreement.phase (fun s => (localErr s).isNone) = false := by
      cases h : Agreement.phase (fun s => (localErr s).isNone)
      · rfl
      · have heq := hokIff.mpr h; cases heq
    simp [hF]

/-! ## 6. `IoFormat.Checks.bytesOk` (`collections.rs::prepare_metadata`) -/

/-- **`IoFormat.Checks.bytesOk`** (`collections.rs::prepare_metadata`):
refines `prepare_metadata` across its whole domain (`domain = all`):
1. `first_incompatible` + `incompatible_index`: any incompatible member returns
   `Err(Incompatible { index })` immediately (byte gate not reached);
2. when all members are compatible and `preflight = none` (HDF5), the MPI byte gate is not reached;
   rank/dimension reservation (`collectionPreparedDims`, explicit `reserveDims` arm) runs under
   `agree_local` (`phase_word`, `phase_passed`), followed by `descriptor_agreement` and
   `agree_decomposition`;
3. when all members are compatible and `preflight = some kind` (MPI), `checked_local_byte_count`
   plus the concrete post-byte checks (`mpiPrepareOtherErr`: rank, `reserveDims`, `build_layout`
   via `mpi_subarray_rank` / `reserveLayout` / `mpi_subarray_words` / `subarray_empty`, and
   `check_mpi_global_payload`) run under `agree_prepared` (`preparation_state_word`,
   `preparation_outcome`):
   - `outcome = .PriorityLimit ↔ c.bytesOk = false` (returning `SizeLimit("MPI local byte count")`
     regardless of later errors on any rank);
   - `outcome = .Precondition → c.bytesOk = true` (returning the concrete rank/alloc/layout/global-payload
     error or `.collectivePrecondition`);
   - `outcome = .Ok → c.bytesOk = true ∧ ∀ s, otherErr s = none` (proceeding to
     `descriptor_agreement` and `agree_decomposition`). -/
theorem bytesOk_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    {N M : ℕ} {count : Std.Usize} [NeZero count.val]
    (c : IoFormat.Checks k count.val)
    (preflight : Option GlobalPayloadKind)
    {C : Type} (inst : MpiProtocolKernel.MemberCompatibility C) (members : Fin k → C)
    (hcompat : ∀ s (i : Std.Usize) (hi : i.val < count.val),
      inst.compatible (members s) i = ok (c.compatible s ⟨i.val, hi⟩))
    (calls : Fin k → Collections.Call N M count.val)
    (hcallsCompat : ∀ s i, (calls s).compatible i = c.compatible s i)
    (localElems : Fin k → Std.Usize) (width : Std.Usize)
    (helem : ∀ s, (localElems s).val = c.localElements s)
    (hwidth : width.val = c.width) (hwidthPos : 0 < c.width)
    (spatialRank : Std.Usize) (hN : spatialRank.val = N)
    (global spatial starts : Fin k → Fin N → ℕ)
    (globalS dimsS localS startsS : Fin k → Slice Std.Usize)
    (hglobal : ∀ s, vals (globalS s) = List.ofFn (global s))
    (hlocal : ∀ s, vals (localS s) = List.ofFn (spatial s))
    (hstarts : ∀ s, vals (startsS s) = List.ofFn (starts s))
    (hdims : ∀ s, vals (dimsS s) = (calls s).dims)
    (wordMaxU64 : Std.U64) (hwordMax : wordMaxU64.val = Usize.max)
    (reserveDims reserveLayout : Fin k → Bool)
    (hshape : ∀ kind, preflight = some kind → ∀ s, (calls s).shape =
      collectionLocalByteErr (localElems s).val count.val width.val
        (mpiPrepareOtherErr kind (global s) (spatial s) (starts s) (calls s).dims
          ((localElems s).val * count.val) width.val (reserveDims s) (reserveLayout s)))
    (r : Fin k) :
    ∃ bad : Fin k → Std.U64,
      (∀ s, first_incompatible inst (members s) count = ok (bad s)) ∧
      ∀ firstBad : Std.U64,
        [(firstBad.val : ℤ)] = sem.allreduceMin (fun s => [((bad s).val : ℤ)]) r →
        ∃ badIdx, incompatible_index firstBad = ok badIdx ∧
          match badIdx with
          | some idx =>
              idx.val = IoFormat.firstIncompatible c.compatible ∧
              Collections.prepareMembers preflight.isSome calls r = .error (.incompatible idx.val)
          | none =>
              match preflight with
              | none =>
                  let localShapeErr (s : Fin k) : Option PreAgreementError :=
                    match collectionPreparedDims (calls s) (fun _ => reserveDims s) with
                    | .ok _ => none
                    | .error err => some err
                  ∃ wLoc : Fin k → Std.I32,
                    (∀ s, phase_word (localShapeErr s).isNone = ok (wLoc s)) ∧
                    ∀ redLoc : Std.I32,
                      [redLoc.val] = sem.allreduceMin (fun s => [(wLoc s).val]) r →
                      ∃ locPassed, phase_passed redLoc = ok locPassed ∧
                        (locPassed = true →
                          postShapePrepareStage sem ranks NeZero.out calls r
                            (fun e => Agreement.descriptorAgreement (fun s => (calls s).primary) r = .error e ∨
                              (Agreement.descriptorAgreement (fun s => (calls s).primary) r = .ok () ∧
                                Agreement.agreeControls (fun s => (calls s).axes) r = .error e))
                            (Agreement.descriptorAgreement (fun s => (calls s).primary) r = .ok () ∧
                              Agreement.agreeControls (fun s => (calls s).axes) r = .ok ()))
              | some kind =>
                  let otherErr (s : Fin k) : Option AgreementEntry.LocalError :=
                    mpiPrepareOtherErr kind (global s) (spatial s) (starts s) (calls s).dims
                      ((localElems s).val * count.val) width.val (reserveDims s) (reserveLayout s)
                  (∀ s (combined : Std.Usize), combined.val = (localElems s).val * count.val →
                    ∃ cb, checked_local_byte_count combined width 2147483647#usize = ok cb ∧
                      (c.localElements s * count.val * c.width ≤ PublicMpiByteLimit →
                        ∃ b, cb = .Ok b ∧ b.val = c.localElements s * count.val * c.width ∧
                          ((calls s).dims.length ≤ Usize.max ∧ (calls s).dims.length + N ≤ 1024 ∧
                            reserveDims s = true →
                            ∃ rk, mpi_subarray_rank spatialRank (Slice.len (dimsS s)) = ok rk ∧
                              match rk with
                              | .Err _ => otherErr s = some (.other .sizeLimit)
                              | .Ok rank =>
                                  (reserveLayout s = false → otherErr s = some (.other .allocationFailed)) ∧
                                  (reserveLayout s = true →
                                    ∀ g0 l0 s0 : Slice Std.I32,
                                      g0.length = rank.val → l0.length = rank.val → s0.length = rank.val →
                                      ∃ (rSub : core.result.Result Unit SubarrayWordError) (g' l' s' : Slice Std.I32),
                                        mpi_subarray_words (globalS s) (dimsS s) (localS s) (startsS s)
                                          width g0 l0 s0 = ok (rSub, g', l', s') ∧
                                        match rSub with
                                        | .Err _ => otherErr s = some (.other .sizeLimit)
                                        | .Ok () =>
                                            ∃ empty, subarray_empty b (dimsS s) = ok empty ∧
                                              ∃ gpRes, check_mpi_global_payload kind (globalS s) (dimsS s)
                                                width wordMaxU64 = ok gpRes ∧
                                              (gpRes = .Ok () ↔ otherErr s = none)))) ∧
                      (PublicMpiByteLimit < c.localElements s * count.val * c.width →
                        cb = .Err .LocalByteLimit)) ∧
                  ∃ wB : Fin k → Std.I32,
                    (∀ s, preparation_state_word (preparationLocalOf (calls s).shape) = ok (wB s)) ∧
                    ∀ redB : Std.I32,
                      [redB.val] = sem.allreduceMax (fun s => [(wB s).val]) r →
                      ∃ outcome, preparation_outcome redB = ok outcome ∧
                        (outcome = .PriorityLimit ↔ c.bytesOk = false) ∧
                        (c.bytesOk = false →
                          outcome = .PriorityLimit ∧
                          Collections.prepareMembers true calls r = .error (.io .sizeLimit)) ∧
                        (c.bytesOk = true →
                          (∀ s, c.localElements s * count.val ≤ Usize.max) ∧
                          (outcome = .Precondition →
                            Collections.prepareMembers true calls r =
                              .error (.io (match otherErr r with
                                | some (.other e) => e
                                | _ => .collectivePrecondition))) ∧
                          (outcome = .Ok →
                            (∀ s, otherErr s = none) ∧
                            postShapePrepareStage sem ranks NeZero.out calls r
                              (fun e => Collections.prepareMembers true calls r = .error (.io e))
                              (Collections.prepareMembers true calls r = .ok (calls r).dims))) := by
  have hmax := usize_max_ge
  have hlimVal : PublicMpiByteLimit = 2147483647 := rfl
  have hcompatEq : (fun s => (calls s).compatible) = c.compatible := by
    funext s i; exact hcallsCompat s i
  obtain ⟨bad, hbad, hfi⟩ := incompatible_step_helper sem inst members count c.compatible hcompat r
  refine ⟨bad, hbad, fun firstBad hfb => ?_⟩
  obtain ⟨badIdx, hbi, hbiSpec⟩ := hfi firstBad hfb
  refine ⟨badIdx, hbi, ?_⟩
  cases badIdx with
  | some idx =>
    obtain ⟨hidxEq, hneMax⟩ := hbiSpec
    refine ⟨hidxEq, ?_⟩
    unfold Collections.prepareMembers
    rw [hcompatEq, ite_eq_left hneMax, hidxEq]
    simp [Bind.bind, Except.bind, throw, throwThe, MonadExceptOf.throw]
  | none =>
    cases preflight with
    | none =>
      let localShapeErr (s : Fin k) : Option PreAgreementError :=
        match collectionPreparedDims (calls s) (fun _ => reserveDims s) with
        | .ok _ => none
        | .error err => some err
      obtain ⟨wLoc, hwLoc, hstLoc⟩ := agreeLocal_final sem localShapeErr r
      refine ⟨wLoc, hwLoc, fun redLoc hredLoc => ?_⟩
      obtain ⟨locPassed, hlp, _⟩ := hstLoc redLoc hredLoc
      exact ⟨locPassed, hlp, fun _ =>
        postShapePrepareStage_holds sem ranks hranks NeZero.out calls r
          (fun _ h => h) (fun h1 h2 => ⟨h1, h2⟩)⟩
    | some kind =>
      let otherErr (s : Fin k) : Option AgreementEntry.LocalError :=
        mpiPrepareOtherErr kind (global s) (spatial s) (starts s) (calls s).dims
          ((localElems s).val * count.val) width.val (reserveDims s) (reserveLayout s)
      have hsh : ∀ s, (calls s).shape =
          collectionLocalByteErr (localElems s).val count.val width.val (otherErr s) :=
        hshape kind rfl
      have hnoPri : ∀ s, otherErr s ≠ some .byteLimit := fun s =>
        mpiPrepareOtherErr_ne_byteLimit kind (global s) (spatial s) (starts s) (calls s).dims
          ((localElems s).val * count.val) width.val (reserveDims s) (reserveLayout s)
      refine ⟨?_, ?_⟩
      · intro s combined hcomb
        obtain ⟨cb, hcb, hleS, hgtS⟩ := mpiPrepareKernels_helper kind spatialRank hN
          (global s) (spatial s) (starts s) (calls s).dims (globalS s) (dimsS s) (localS s) (startsS s)
          (hglobal s) (hlocal s) (hstarts s) (hdims s) combined width wordMaxU64 hwordMax
          (reserveDims s) (reserveLayout s)
        refine ⟨cb, hcb, ?_, ?_⟩
        · intro hle
          have hle' : combined.val * width.val ≤ PublicMpiByteLimit := by
            rw [hcomb, helem s, hwidth]; exact hle
          obtain ⟨b, hb, hbv, hrest⟩ := hleS hle'
          refine ⟨b, hb, by rw [hbv, hcomb, helem s, hwidth], ?_⟩
          intro hcond
          simpa only [otherErr, hcomb] using hrest hcond
        · intro hgt
          apply hgtS; rw [hcomb, helem s, hwidth]; exact hgt
      · obtain ⟨wB, hwB, hstB⟩ := agreePrepared_bytesOk_helper sem c localElems width
          helem hwidth hwidthPos otherErr hnoPri r
        have hwB' : ∀ s, preparation_state_word (preparationLocalOf (calls s).shape) = ok (wB s) := by
          intro s; rw [hsh s]; exact hwB s
        refine ⟨wB, hwB', fun redB hredB => ?_⟩
        obtain ⟨outcome, hout, hpriIff, hprecSpec, hokSpec, hagree⟩ := hstB redB hredB
        have hshFun : (fun s => (calls s).shape) =
            fun s => collectionLocalByteErr (localElems s).val count.val width.val (otherErr s) :=
          funext hsh
        have hprepEq : Collections.prepareMembers true calls r =
            (match AgreementEntry.agreePrepared (fun s => (calls s).shape) r with
             | .error e => .error (.io e)
             | .ok () =>
               match Agreement.descriptorAgreement (fun s => (calls s).primary) r with
               | .error e => .error (.io e)
               | .ok () =>
                 match Agreement.agreeControls (fun s => (calls s).axes) r with
                 | .error e => .error (.io e)
                 | .ok () => .ok (calls r).dims) := by
          unfold Collections.prepareMembers
          rw [hcompatEq, ite_eq_right (not_not.mpr hbiSpec)]
          simp only [↓reduceIte, Bind.bind, Except.bind, Except.mapError]
          cases AgreementEntry.agreePrepared (fun s => (calls s).shape) r with
          | error e => rfl
          | ok u =>
            cases u
            cases Agreement.descriptorAgreement (fun s => (calls s).primary) r with
            | error e => rfl
            | ok u2 =>
              cases u2
              cases Agreement.agreeControls (fun s => (calls s).axes) r <;> rfl
        refine ⟨outcome, hout, hpriIff, ?_, ?_⟩
        · intro hbad
          have hpr := hpriIff.mpr hbad
          refine ⟨hpr, ?_⟩
          rw [hprepEq, hshFun, hagree, hpr]
        · intro hgood
          have hfitAll : ∀ s : Fin k, c.localElements s * count.val * c.width ≤ PublicMpiByteLimit := by
            intro s; unfold IoFormat.Checks.bytesOk at hgood
            rw [PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff] at hgood
            exact of_decide_eq_true (hgood s (mem_univ s))
          have hfitU : ∀ s : Fin k, c.localElements s * count.val ≤ Usize.max := by
            intro s
            have h1 := hfitAll s
            have := Nat.le_mul_of_pos_right (c.localElements s * count.val) hwidthPos
            rw [hlimVal] at h1; omega
          have hlocalEq : ∀ s : Fin k,
              collectionLocalByteErr (localElems s).val count.val width.val (otherErr s) = otherErr s := by
            intro s; unfold collectionLocalByteErr; rw [helem s, hwidth]
            rw [ite_eq_left (hfitU s), ite_eq_left (hfitAll s)]
          refine ⟨hfitU, ?_, ?_⟩
          · intro hprec
            rw [hprepEq, hshFun, hagree, hprec]
            dsimp only
            rw [hlocalEq r]
            cases ho : otherErr r with
            | none => simp [otherErr] at ho; rw [ho]
            | some e => simp [otherErr] at ho; rw [ho]; cases e <;> rfl
          · intro hok
            have hph := (hokSpec hok).2
            have hallNone : ∀ s, otherErr s = none := fun s => by
              have hs := (Agreement.phase_iff _).mp hph s
              cases ho : otherErr s with
              | none => rfl
              | some _ => simp [ho] at hs
            have hagrOk : AgreementEntry.agreePrepared (fun s => (calls s).shape) r = .ok () := by
              rw [hshFun, hagree, hok]
            refine ⟨hallNone, postShapePrepareStage_holds sem ranks hranks NeZero.out calls r
              (fun e he => ?_) (fun hd ha => ?_)⟩
            · rcases he with hd | ⟨hdo, ha⟩
              · rw [hprepEq, hagrOk, hd]
              · rw [hprepEq, hagrOk, hdo, ha]
            · rw [hprepEq, hagrOk, hd, ha]

/-! ## 7. `IoFormat.Checks.run` (`collections.rs::{mpi_read, named_read_collection, hdf5_read, hdf5_named_read}`) -/

/-- **`IoFormat.Checks.run`** for anonymous MPI collection reads (`collections.rs::mpi_read`):
complete phase binding across `header`, `prepare_metadata`, `stage_collection`,
`read_mpi_inner`'s `agree_prepared("path preparation")` (second `build_layout`),
`prepare_mpi_options` (`agree_options`), and backend validation/cleanup/publish:
- `preparedOk = false` → `(.preparation, false)` (0 staging calls): rank/dims-alloc/`build_layout`/
  `check_mpi_global_payload` (`outB = .Precondition`), `descriptor_agreement` (including divergent
  paths), and `agree_decomposition`;
- `stagingOk = false` → `(.staging, true)` (1 staging call): `stage_collection` OR `read_mpi_inner`'s
  post-staging / pre-options `agree_prepared("path preparation")` (second `build_layout` / `path_cstring`);
- `optionsOk = false` → `(.options, true)` (1 staging call): `prepare_mpi_options`'s `agree_options`
  (when `hasOptions = true`; `optionsOk = true` when `hasOptions = false`);
- `validationOk = false` → `(.validation, true)`: `InfoGuard::new`, `reserve_agreed`, `open_mpi`,
  header/schema read & validation;
- `cleanupOk = false` → `(.cleanup, true)`: `post_read_cleanup`; else `(.publish, true)`. -/
theorem checksRun_anonMpi_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    {N M : ℕ} {count : Std.Usize}
    (c : IoFormat.Checks k count.val)
    (operation : Fin k → Std.U64) (counts : Fin k → Std.Usize) (r : Fin k)
    (hcount : counts r = count)
    (hheader : c.headerOk = true ↔
      ∀ s, (operation s).val = (operation r).val ∧ (counts s).val = count.val)
    {C : Type} (inst : MpiProtocolKernel.MemberCompatibility C) (members : Fin k → C)
    (hcompat : ∀ s (i : Std.Usize) (hi : i.val < count.val),
      inst.compatible (members s) i = ok (c.compatible s ⟨i.val, hi⟩))
    (localElems : Fin k → Std.Usize) (width : Std.Usize)
    (helem : ∀ s, (localElems s).val = c.localElements s)
    (hwidth : width.val = c.width) (hwidthPos : 0 < c.width)
    (spatialRank : Std.Usize) (hN : spatialRank.val = N)
    (global spatial starts : Fin k → Fin N → ℕ)
    (calls : Fin k → Collections.Call N M count.val)
    (globalS dimsS localS startsS : Fin k → Slice Std.Usize)
    (hglobal : ∀ s, vals (globalS s) = List.ofFn (global s))
    (hlocal : ∀ s, vals (localS s) = List.ofFn (spatial s))
    (hstarts : ∀ s, vals (startsS s) = List.ofFn (starts s))
    (hdims : ∀ (hpos : count.val ≠ 0) (s : Fin k),
      haveI : NeZero count.val := ⟨hpos⟩
      vals (dimsS s) = (calls s).dims)
    (wordMaxU64 : Std.U64) (hwordMax : wordMaxU64.val = Usize.max)
    (reserveDims reserveLayout : Fin k → Bool)
    (hprepared : ∀ (hpos : count.val ≠ 0),
      haveI : NeZero count.val := ⟨hpos⟩
      c.preparedOk =
        (Agreement.phase (fun s =>
          (mpiPrepareOtherErr .Read (global s) (spatial s) (starts s) (calls s).dims
            ((localElems s).val * count.val) width.val (reserveDims s) (reserveLayout s)).isNone) &&
        (Agreement.descriptorAgreement (fun s => (calls s).primary) r).isOk &&
        (Agreement.agreeControls (fun s => (calls s).axes) r).isOk))
    (reserveStage : Fin k → ℕ → Bool)
    (pathOk2 reserveLayout2 : Fin k → Bool)
    (hstage : ∀ (hpos : count.val ≠ 0),
      haveI : NeZero count.val := ⟨hpos⟩
      c.stagingOk =
        (Agreement.phase (fun s =>
          (collectionReadStaging (c.localElements s) count.val c.width (reserveStage s)).isOk) &&
        Agreement.phase (fun s =>
          (anonMpiPathPrepErr (global s) (spatial s) (starts s) (calls s).dims
            ((localElems s).val * count.val) width.val (pathOk2 s) (reserveLayout2 s)).isNone)))
    (hasOptions : Bool)
    (optsCalls : Fin k → Agreement.Controls)
    (hoptsOk : c.optionsOk = true ↔
      (hasOptions = true → Agreement.agreeControls optsCalls r = .ok ())) :
    let stageFlags (s : Fin k) :=
      (collectionReadStaging (c.localElements s) count.val c.width (reserveStage s)).isOk
    ∃ fixed : Fin k → Array Std.U64 5#usize,
      (∀ s, collection_fixed_header (operation s) (counts s) = ok (fixed s)) ∧
      ∀ minH maxH : Slice Std.U64,
        wireU64 minH = sem.allreduceMin (fun s => wireU64 (fixed s).to_slice) r →
        wireU64 maxH = sem.allreduceMax (fun s => wireU64 (fixed s).to_slice) r →
        ∃ headerEq, values_equal_u64 minH maxH = ok headerEq ∧
          (headerEq = false → c.run .anonMpi = (.header, false)) ∧
          (headerEq = true →
            ∃ empty, collection_is_empty count = ok empty ∧
              (empty = true → c.run .anonMpi = (.empty, false)) ∧
              (empty = false →
                ∃ bad : Fin k → Std.U64,
                  (∀ s, first_incompatible inst (members s) count = ok (bad s)) ∧
                  ∀ firstBad : Std.U64,
                    [(firstBad.val : ℤ)] = sem.allreduceMin (fun s => [((bad s).val : ℤ)]) r →
                    ∃ badIdx, incompatible_index firstBad = ok badIdx ∧
                      match badIdx with
                      | some idx => c.run .anonMpi = (.incompatible idx.val, false)
                      | none =>
                          ∃ (hpos : count.val ≠ 0),
                            haveI : NeZero count.val := ⟨hpos⟩
                            let otherErr (s : Fin k) : Option AgreementEntry.LocalError :=
                              mpiPrepareOtherErr .Read (global s) (spatial s) (starts s) (calls s).dims
                                ((localElems s).val * count.val) width.val (reserveDims s) (reserveLayout s)
                            (∀ s (combined : Std.Usize), combined.val = (localElems s).val * count.val →
                              ∃ cb, checked_local_byte_count combined width 2147483647#usize = ok cb ∧
                                (c.localElements s * count.val * c.width ≤ PublicMpiByteLimit →
                                  ∃ b, cb = .Ok b ∧
                                    ((calls s).dims.length ≤ Usize.max ∧ (calls s).dims.length + N ≤ 1024 ∧
                                      reserveDims s = true →
                                      ∃ rk, mpi_subarray_rank spatialRank (Slice.len (dimsS s)) = ok rk ∧
                                        match rk with
                                        | .Err _ => otherErr s = some (.other .sizeLimit)
                                        | .Ok rank =>
                                            (reserveLayout s = true →
                                              ∀ g0 l0 s0 : Slice Std.I32,
                                                g0.length = rank.val → l0.length = rank.val → s0.length = rank.val →
                                                ∃ (rSub : core.result.Result Unit SubarrayWordError) (g' l' s' : Slice Std.I32),
                                                  mpi_subarray_words (globalS s) (dimsS s) (localS s) (startsS s)
                                                    width g0 l0 s0 = ok (rSub, g', l', s') ∧
                                                  match rSub with
                                                  | .Err _ => otherErr s = some (.other .sizeLimit)
                                                  | .Ok () =>
                                                      ∃ emptyS, subarray_empty b (dimsS s) = ok emptyS ∧
                                                        ∃ gpRes, check_mpi_global_payload .Read (globalS s) (dimsS s)
                                                          width wordMaxU64 = ok gpRes ∧
                                                        (gpRes = .Ok () ↔ otherErr s = none))))) ∧
                            let localErr (s : Fin k) : Option AgreementEntry.LocalError :=
                              collectionLocalByteErr (localElems s).val count.val width.val (otherErr s)
                            ∃ wB : Fin k → Std.I32,
                              (∀ s, preparation_state_word (preparationLocalOf (localErr s)) = ok (wB s)) ∧
                              ∀ redB : Std.I32,
                                [redB.val] = sem.allreduceMax (fun s => [(wB s).val]) r →
                                ∃ outB, preparation_outcome redB = ok outB ∧
                                  (outB = .PriorityLimit → c.run .anonMpi = (.sizeLimit, false)) ∧
                                  (outB = .Precondition → c.run .anonMpi = (.preparation, false)) ∧
                                  (outB = .Ok →
                                    postShapePrepareStage sem ranks hpos calls r
                                      (fun _ => c.run .anonMpi = (.preparation, false))
                                      (∃ wS : Fin k → Std.I32,
                                        (∀ s, phase_word (stageFlags s) = ok (wS s)) ∧
                                        ∀ redS : Std.I32,
                                          [redS.val] = sem.allreduceMin (fun s => [(wS s).val]) r →
                                          ∃ stagedOk, phase_passed redS = ok stagedOk ∧
                                            (stagedOk = false → c.run .anonMpi = (.staging, true)) ∧
                                            (stagedOk = true →
                                              let pathPrepErr (s : Fin k) : Option AgreementEntry.LocalError :=
                                                anonMpiPathPrepErr (global s) (spatial s) (starts s) (calls s).dims
                                                  ((localElems s).val * count.val) width.val (pathOk2 s) (reserveLayout2 s)
                                              ∃ wP : Fin k → Std.I32,
                                                (∀ s, preparation_state_word (preparationLocalOf (pathPrepErr s)) = ok (wP s)) ∧
                                                ∀ redP : Std.I32,
                                                  [redP.val] = sem.allreduceMax (fun s => [(wP s).val]) r →
                                                  ∃ outP, preparation_outcome redP = ok outP ∧
                                                    (outP = .Precondition → c.run .anonMpi = (.staging, true)) ∧
                                                    (outP = .Ok →
                                                      if hasOptions then
                                                        agreeControlsStage sem ranks optsCalls r
                                                          (fun _ => c.run .anonMpi = (.options, true))
                                                          (c.run .anonMpi =
                                                            if !c.validationOk then (.validation, true)
                                                            else if !c.cleanupOk then (.cleanup, true)
                                                            else (.publish, true))
                                                      else
                                                        c.run .anonMpi =
                                                          if !c.validationOk then (.validation, true)
                                                          else if !c.cleanupOk then (.cleanup, true)
                                                          else (.publish, true))))))) := by
  intro stageFlags
  choose fixed hfixed hwire using fun s => collection_fixed_header_spec (operation s) (counts s)
  refine ⟨fixed, hfixed, fun minH maxH hminH hmaxH => ?_⟩
  obtain ⟨headerEq, heq, heqIff⟩ := valuesEqual_fixed_iff sem operation counts r fixed hwire minH maxH hminH hmaxH
  have hhdIff : headerEq = true ↔ c.headerOk = true := by rw [heqIff, hheader, hcount]
  refine ⟨headerEq, heq, ?_, ?_⟩
  · intro hf
    have hcf : c.headerOk = false := by
      cases hc : c.headerOk
      · rfl
      · exact absurd (hhdIff.mpr hc) (by rw [hf]; decide)
    unfold IoFormat.Checks.run; simp [hcf]
  · intro ht
    have hct : c.headerOk = true := hhdIff.mp ht
    refine ⟨decide (count.val = 0), collection_is_empty_spec count, ?_, ?_⟩
    · intro h0
      have hc0 : count.val = 0 := of_decide_eq_true h0
      unfold IoFormat.Checks.run; simp [hct, hc0]
    · intro hne
      have hcNe : count.val ≠ 0 := fun h => by rw [decide_eq_true h] at hne; cases hne
      have : NeZero count.val := ⟨hcNe⟩
      obtain ⟨bad, hbad, hfi⟩ := incompatible_step_helper sem inst members count c.compatible hcompat r
      refine ⟨bad, hbad, fun firstBad hfb => ?_⟩
      obtain ⟨badIdx, hbi, hbiSpec⟩ := hfi firstBad hfb
      refine ⟨badIdx, hbi, ?_⟩
      cases badIdx with
      | some idx =>
        obtain ⟨hidxEq, hneMax⟩ := hbiSpec
        unfold IoFormat.Checks.run
        simp [hct, hcNe, show IoFormat.firstIncompatible c.compatible ≠ 18446744073709551615 from hneMax, hidxEq]
      | none =>
        refine ⟨hcNe, ?_, ?_⟩
        · intro s combined hcomb
          obtain ⟨cb, hcb, hleS, _⟩ := mpiPrepareKernels_helper .Read spatialRank hN
            (global s) (spatial s) (starts s) (calls s).dims (globalS s) (dimsS s) (localS s) (startsS s)
            (hglobal s) (hlocal s) (hstarts s) (hdims hcNe s) combined width wordMaxU64 hwordMax
            (reserveDims s) (reserveLayout s)
          refine ⟨cb, hcb, fun hle => ?_⟩
          have hle' : combined.val * width.val ≤ PublicMpiByteLimit := by
            rw [hcomb, helem s, hwidth]; exact hle
          obtain ⟨b, hb, _, hrest⟩ := hleS hle'
          refine ⟨b, hb, fun hcond => ?_⟩
          obtain ⟨rk, hrk, hrkSpec⟩ := hrest hcond
          refine ⟨rk, hrk, ?_⟩
          cases rk with
          | Err _ => simpa only [hcomb] using hrkSpec
          | Ok rank =>
            intro hrl g0 l0 s0 hg0 hl0 hs0
            obtain ⟨rSub, g', l', s', hw, hSub⟩ := hrkSpec.2 hrl g0 l0 s0 hg0 hl0 hs0
            refine ⟨rSub, g', l', s', hw, ?_⟩
            cases rSub with
            | Err _ => simpa only [hcomb] using hSub
            | Ok u => cases u; simpa only [hcomb] using hSub
        · let otherErr (s : Fin k) : Option AgreementEntry.LocalError :=
            mpiPrepareOtherErr .Read (global s) (spatial s) (starts s) (calls s).dims
              ((localElems s).val * count.val) width.val (reserveDims s) (reserveLayout s)
          have hnoPri : ∀ s, otherErr s ≠ some .byteLimit := fun s =>
            mpiPrepareOtherErr_ne_byteLimit .Read (global s) (spatial s) (starts s) (calls s).dims
              ((localElems s).val * count.val) width.val (reserveDims s) (reserveLayout s)
          obtain ⟨wB, hwB, hstB⟩ := agreePrepared_bytesOk_helper sem c localElems width
            helem hwidth hwidthPos otherErr hnoPri r
          refine ⟨wB, hwB, fun redB hredB => ?_⟩
          obtain ⟨outB, houtB, hpriIff, hprecSpec, hokSpec, _⟩ := hstB redB hredB
          refine ⟨outB, houtB, ?_, ?_, ?_⟩
          · intro hpr
            have hbf := hpriIff.mp hpr
            unfold IoFormat.Checks.run; simp [hct, hcNe, hbiSpec, hbf]
          · intro hprec
            obtain ⟨hbt, hphF⟩ := hprecSpec hprec
            have hprepF : c.preparedOk = false := by
              rw [hprepared hcNe]; simp [otherErr] at hphF; simp [hphF]
            unfold IoFormat.Checks.run; simp [hct, hcNe, hbiSpec, hbt, hprepF]
          · intro hokB
            obtain ⟨hbt, hphT⟩ := hokSpec hokB
            refine postShapePrepareStage_holds sem ranks hranks hcNe calls r
              (fun _ he => ?_) (fun hdesc hax => ?_)
            · have hprepF : c.preparedOk = false := by
                rw [hprepared hcNe]
                rcases he with hd | ⟨_, ha⟩
                · simp [hd, Except.isOk, Except.toBool]
                · simp [ha, Except.isOk, Except.toBool]
              unfold IoFormat.Checks.run; simp [hct, hcNe, hbiSpec, hbt, hprepF]
            · have hprepT : c.preparedOk = true := by
                rw [hprepared hcNe]; simp [otherErr] at hphT
                simp [hphT, hdesc, hax, Except.isOk, Except.toBool]
              obtain ⟨wS, hwS, hstS⟩ := phase_final sem stageFlags r
              refine ⟨wS, hwS, fun redS hredS => ?_⟩
              refine ⟨Agreement.phase stageFlags, hstS redS hredS, ?_, ?_⟩
              · intro hsf
                have hstF : c.stagingOk = false := by
                  rw [hstage hcNe]; simp [stageFlags] at hsf; simp [hsf]
                unfold IoFormat.Checks.run; simp [hct, hcNe, hbiSpec, hbt, hprepT, hstF]
              · intro hst1T
                let pathPrepErr (s : Fin k) : Option AgreementEntry.LocalError :=
                  anonMpiPathPrepErr (global s) (spatial s) (starts s) (calls s).dims
                    ((localElems s).val * count.val) width.val (pathOk2 s) (reserveLayout2 s)
                have hnoPri2 : ∀ s, pathPrepErr s ≠ some .byteLimit := by
                  intro s
                  have h1 : c.localElements s * count.val * c.width ≤ PublicMpiByteLimit := by
                    unfold IoFormat.Checks.bytesOk at hbt
                    rw [PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff] at hbt
                    exact of_decide_eq_true (hbt s (mem_univ s))
                  dsimp only [pathPrepErr]; unfold anonMpiPathPrepErr
                  rw [helem s, hwidth, ite_eq_right (by omega)]
                  split_ifs <;> decide
                obtain ⟨wP, hwP, hstP⟩ := agreePrepared_noPriority_helper sem pathPrepErr hnoPri2 r
                refine ⟨wP, hwP, fun redP hredP => ?_⟩
                obtain ⟨outP, houtP, _, hprecP, hokP⟩ := hstP redP hredP
                refine ⟨outP, houtP, ?_, ?_⟩
                · intro hpPrec
                  have hppF := hprecP.mp hpPrec
                  have hstF : c.stagingOk = false := by
                    rw [hstage hcNe]; simp [pathPrepErr] at hppF; simp [hppF]
                  unfold IoFormat.Checks.run; simp [hct, hcNe, hbiSpec, hbt, hprepT, hstF]
                · intro hpOk
                  have hppT := hokP.mp hpOk
                  have hstT : c.stagingOk = true := by
                    rw [hstage hcNe]; simp [stageFlags] at hst1T; simp [pathPrepErr] at hppT
                    simp [hst1T, hppT]
                  cases hOpt : hasOptions with
                  | false =>
                    have hopT : c.optionsOk = true := hoptsOk.mpr (by simp [hOpt])
                    simp only [Bool.false_eq_true, ↓reduceIte]
                    unfold IoFormat.Checks.run
                    simp [hct, hcNe, hbiSpec, hbt, hprepT, hstT, hopT]
                  | true =>
                    simp only [↓reduceIte]
                    apply agreeControlsStage_holds sem ranks hranks optsCalls r
                    · intro _ herr
                      have hopF : c.optionsOk = false := by
                        cases ho : c.optionsOk
                        · rfl
                        · have hok := hoptsOk.mp ho hOpt; rw [herr] at hok; cases hok
                      unfold IoFormat.Checks.run
                      simp [hct, hcNe, hbiSpec, hbt, hprepT, hstT, hopF]
                    · intro hok
                      have hopT : c.optionsOk = true := hoptsOk.mpr (fun _ => hok)
                      unfold IoFormat.Checks.run
                      simp [hct, hcNe, hbiSpec, hbt, hprepT, hstT, hopT]

/-- **`IoFormat.Checks.run`** for named MPI collection reads
(`collections.rs::named_read_collection`):
complete phase binding across `header`, `agree_name`, `agree_options`, `prepare_metadata`,
`stage_collection`, `read_named_inner`'s `preflight_path` + `prepare_read_target`, and
`open_named_ready` (including native `MPI_Info` creation / `FAIL_INFO_SET` under `validationOk`),
cleanup, and publish. -/
theorem checksRun_namedMpi_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    {N M : ℕ} {count : Std.Usize}
    (c : IoFormat.Checks k count.val)
    (operation : Fin k → Std.U64) (counts : Fin k → Std.Usize) (r : Fin k)
    (hcount : counts r = count)
    (hheader : c.headerOk = true ↔
      ∀ s, (operation s).val = (operation r).val ∧ (counts s).val = count.val)
    (names : Fin k → Slice Std.U8)
    (hnameOk : c.nameOk = true ↔ Agreement.agreeName (fun s => toBytes (names s)) r = .ok ())
    (optsCalls : Fin k → Agreement.Controls)
    (hoptsOk : c.optionsOk = true ↔ Agreement.agreeControls optsCalls r = .ok ())
    {C : Type} (inst : MpiProtocolKernel.MemberCompatibility C) (members : Fin k → C)
    (hcompat : ∀ s (i : Std.Usize) (hi : i.val < count.val),
      inst.compatible (members s) i = ok (c.compatible s ⟨i.val, hi⟩))
    (localElems : Fin k → Std.Usize) (width : Std.Usize)
    (helem : ∀ s, (localElems s).val = c.localElements s)
    (hwidth : width.val = c.width) (hwidthPos : 0 < c.width)
    (spatialRank : Std.Usize) (hN : spatialRank.val = N)
    (global spatial starts : Fin k → Fin N → ℕ)
    (calls : Fin k → Collections.Call N M count.val)
    (globalS dimsS localS startsS : Fin k → Slice Std.Usize)
    (hglobal : ∀ s, vals (globalS s) = List.ofFn (global s))
    (hlocal : ∀ s, vals (localS s) = List.ofFn (spatial s))
    (hstarts : ∀ s, vals (startsS s) = List.ofFn (starts s))
    (hdims : ∀ (hpos : count.val ≠ 0) (s : Fin k),
      haveI : NeZero count.val := ⟨hpos⟩
      vals (dimsS s) = (calls s).dims)
    (wordMaxU64 : Std.U64) (hwordMax : wordMaxU64.val = Usize.max)
    (reserveDims reserveLayout : Fin k → Bool)
    (hprepared : ∀ (hpos : count.val ≠ 0),
      haveI : NeZero count.val := ⟨hpos⟩
      c.preparedOk =
        (Agreement.phase (fun s =>
          (mpiPrepareOtherErr .Named (global s) (spatial s) (starts s) (calls s).dims
            ((localElems s).val * count.val) width.val (reserveDims s) (reserveLayout s)).isNone) &&
        (Agreement.descriptorAgreement (fun s => (calls s).primary) r).isOk &&
        (Agreement.agreeControls (fun s => (calls s).axes) r).isOk))
    (reserveStage : Fin k → ℕ → Bool)
    (pathOk2 reserveLayout2 reserveTarget : Fin k → Bool)
    (hstage : ∀ (hpos : count.val ≠ 0),
      haveI : NeZero count.val := ⟨hpos⟩
      c.stagingOk =
        (Agreement.phase (fun s =>
          (collectionReadStaging (c.localElements s) count.val c.width (reserveStage s)).isOk) &&
        Agreement.phase (fun s =>
          (namedMpiTargetPrepErr (global s) (spatial s) (starts s) (calls s).dims
            ((localElems s).val * count.val) width.val
            (pathOk2 s) (reserveLayout2 s) (reserveTarget s)).isNone))) :
    let stageFlags (s : Fin k) :=
      (collectionReadStaging (c.localElements s) count.val c.width (reserveStage s)).isOk
    ∃ fixed : Fin k → Array Std.U64 5#usize,
      (∀ s, collection_fixed_header (operation s) (counts s) = ok (fixed s)) ∧
      ∀ minH maxH : Slice Std.U64,
        wireU64 minH = sem.allreduceMin (fun s => wireU64 (fixed s).to_slice) r →
        wireU64 maxH = sem.allreduceMax (fun s => wireU64 (fixed s).to_slice) r →
        ∃ headerEq, values_equal_u64 minH maxH = ok headerEq ∧
          (headerEq = false → c.run .namedMpi = (.header, false)) ∧
          (headerEq = true →
            ∃ empty, collection_is_empty count = ok empty ∧
              (empty = true → c.run .namedMpi = (.empty, false)) ∧
              (empty = false →
                ∃ (valid : Fin k → Bool) (wValid : Fin k → Std.I32),
                  (∀ s,
                    (∃ b, valid_named_key_structure (names s) = ok b ∧
                      if b then valid_utf8 (names s) = ok (valid s) else valid s = false) ∧
                    phase_word (valid s) = ok (wValid s)) ∧
                  ∀ redValid : Std.I32,
                    [redValid.val] = sem.allreduceMin (fun s => [(wValid s).val]) r →
                    ∃ allValid, phase_passed redValid = ok allValid ∧
                      (allValid = false → c.run .namedMpi = (.name, false)) ∧
                      (allValid = true →
                        (c.nameOk = false → c.run .namedMpi = (.name, false)) ∧
                        (c.nameOk = true →
                          agreeControlsStage sem ranks optsCalls r
                            (fun _ => c.run .namedMpi = (.options, false))
                            (∃ bad : Fin k → Std.U64,
                              (∀ s, first_incompatible inst (members s) count = ok (bad s)) ∧
                              ∀ firstBad : Std.U64,
                                [(firstBad.val : ℤ)] = sem.allreduceMin (fun s => [((bad s).val : ℤ)]) r →
                                ∃ badIdx, incompatible_index firstBad = ok badIdx ∧
                                  match badIdx with
                                  | some idx => c.run .namedMpi = (.incompatible idx.val, false)
                                  | none =>
                                      ∃ (hpos : count.val ≠ 0),
                                        haveI : NeZero count.val := ⟨hpos⟩
                                        let otherErr (s : Fin k) : Option AgreementEntry.LocalError :=
                                          mpiPrepareOtherErr .Named (global s) (spatial s) (starts s) (calls s).dims
                                            ((localElems s).val * count.val) width.val (reserveDims s) (reserveLayout s)
                                        (∀ s (combined : Std.Usize), combined.val = (localElems s).val * count.val →
                                          ∃ cb, checked_local_byte_count combined width 2147483647#usize = ok cb ∧
                                            (c.localElements s * count.val * c.width ≤ PublicMpiByteLimit →
                                              ∃ b, cb = .Ok b ∧
                                                ((calls s).dims.length ≤ Usize.max ∧ (calls s).dims.length + N ≤ 1024 ∧
                                                  reserveDims s = true →
                                                  ∃ rk, mpi_subarray_rank spatialRank (Slice.len (dimsS s)) = ok rk ∧
                                                    match rk with
                                                    | .Err _ => otherErr s = some (.other .sizeLimit)
                                                    | .Ok rank =>
                                                        (reserveLayout s = true →
                                                          ∀ g0 l0 s0 : Slice Std.I32,
                                                            g0.length = rank.val → l0.length = rank.val → s0.length = rank.val →
                                                            ∃ (rSub : core.result.Result Unit SubarrayWordError) (g' l' s' : Slice Std.I32),
                                                              mpi_subarray_words (globalS s) (dimsS s) (localS s) (startsS s)
                                                                width g0 l0 s0 = ok (rSub, g', l', s') ∧
                                                              match rSub with
                                                              | .Err _ => otherErr s = some (.other .sizeLimit)
                                                              | .Ok () =>
                                                                  ∃ emptyS, subarray_empty b (dimsS s) = ok emptyS ∧
                                                                    ∃ gpRes, check_mpi_global_payload .Named (globalS s) (dimsS s)
                                                                      width wordMaxU64 = ok gpRes ∧
                                                                    (gpRes = .Ok () ↔ otherErr s = none))))) ∧
                                        let localErr (s : Fin k) : Option AgreementEntry.LocalError :=
                                          collectionLocalByteErr (localElems s).val count.val width.val (otherErr s)
                                        ∃ wB : Fin k → Std.I32,
                                          (∀ s, preparation_state_word (preparationLocalOf (localErr s)) = ok (wB s)) ∧
                                          ∀ redB : Std.I32,
                                            [redB.val] = sem.allreduceMax (fun s => [(wB s).val]) r →
                                            ∃ outB, preparation_outcome redB = ok outB ∧
                                              (outB = .PriorityLimit → c.run .namedMpi = (.sizeLimit, false)) ∧
                                              (outB = .Precondition → c.run .namedMpi = (.preparation, false)) ∧
                                              (outB = .Ok →
                                                postShapePrepareStage sem ranks hpos calls r
                                                  (fun _ => c.run .namedMpi = (.preparation, false))
                                                  (∃ wS : Fin k → Std.I32,
                                                    (∀ s, phase_word (stageFlags s) = ok (wS s)) ∧
                                                    ∀ redS : Std.I32,
                                                      [redS.val] = sem.allreduceMin (fun s => [(wS s).val]) r →
                                                      ∃ stagedOk, phase_passed redS = ok stagedOk ∧
                                                        (stagedOk = false → c.run .namedMpi = (.staging, true)) ∧
                                                        (stagedOk = true →
                                                          let targetPrepErr (s : Fin k) : Option AgreementEntry.LocalError :=
                                                            namedMpiTargetPrepErr (global s) (spatial s) (starts s) (calls s).dims
                                                              ((localElems s).val * count.val) width.val
                                                              (pathOk2 s) (reserveLayout2 s) (reserveTarget s)
                                                          ∃ wP : Fin k → Std.I32,
                                                            (∀ s, preparation_state_word (preparationLocalOf (targetPrepErr s)) = ok (wP s)) ∧
                                                            ∀ redP : Std.I32,
                                                              [redP.val] = sem.allreduceMax (fun s => [(wP s).val]) r →
                                                              ∃ outP, preparation_outcome redP = ok outP ∧
                                                                (outP = .Precondition → c.run .namedMpi = (.staging, true)) ∧
                                                                (outP = .Ok →
                                                                  c.run .namedMpi =
                                                                    if !c.validationOk then (.validation, true)
                                                                    else if !c.cleanupOk then (.cleanup, true)
                                                                    else (.publish, true)))))))))) := by
  intro stageFlags
  choose fixed hfixed hwire using fun s => collection_fixed_header_spec (operation s) (counts s)
  refine ⟨fixed, hfixed, fun minH maxH hminH hmaxH => ?_⟩
  obtain ⟨headerEq, heq, heqIff⟩ := valuesEqual_fixed_iff sem operation counts r fixed hwire minH maxH hminH hmaxH
  have hhdIff : headerEq = true ↔ c.headerOk = true := by rw [heqIff, hheader, hcount]
  refine ⟨headerEq, heq, ?_, ?_⟩
  · intro hf
    have hcf : c.headerOk = false := by
      cases hc : c.headerOk
      · rfl
      · exact absurd (hhdIff.mpr hc) (by rw [hf]; decide)
    unfold IoFormat.Checks.run; simp [hcf]
  · intro ht
    have hct : c.headerOk = true := hhdIff.mp ht
    refine ⟨decide (count.val = 0), collection_is_empty_spec count, ?_, ?_⟩
    · intro h0
      have hc0 : count.val = 0 := of_decide_eq_true h0
      unfold IoFormat.Checks.run; simp [hct, hc0]
    · intro hne
      have hcNe : count.val ≠ 0 := fun h => by rw [decide_eq_true h] at hne; cases hne
      have : NeZero count.val := ⟨hcNe⟩
      obtain ⟨valid, wValid, hvalK, hvalSt⟩ := agreeName_final sem ranks hranks names r
      refine ⟨valid, wValid, hvalK, fun redValid hredValid => ?_⟩
      obtain ⟨allValid, hallV, hvalBranch⟩ := hvalSt redValid hredValid
      refine ⟨allValid, hallV, ?_, ?_⟩
      · intro hvf
        simp only [hvf, Bool.not_false, ↓reduceIte] at hvalBranch
        have hnmF : c.nameOk = false := by
          cases hn : c.nameOk
          · rfl
          · have hok := hnameOk.mp hn; rw [hvalBranch] at hok; cases hok
        unfold IoFormat.Checks.run; simp [hct, hcNe, hnmF]
      · intro _
        refine ⟨fun hnmF => by unfold IoFormat.Checks.run; simp [hct, hcNe, hnmF], fun hnmT => ?_⟩
        apply agreeControlsStage_holds sem ranks hranks optsCalls r
        · intro _ herr
          have hopF : c.optionsOk = false := by
            cases ho : c.optionsOk
            · rfl
            · have ha := hoptsOk.mp ho; rw [herr] at ha; cases ha
          unfold IoFormat.Checks.run; simp [hct, hcNe, hnmT, hopF]
        · intro hok
          have hopT : c.optionsOk = true := hoptsOk.mpr hok
          obtain ⟨bad, hbad, hfi⟩ := incompatible_step_helper sem inst members count c.compatible hcompat r
          refine ⟨bad, hbad, fun firstBad hfb => ?_⟩
          obtain ⟨badIdx, hbi, hbiSpec⟩ := hfi firstBad hfb
          refine ⟨badIdx, hbi, ?_⟩
          cases badIdx with
          | some idx =>
            obtain ⟨hidxEq, hneMax⟩ := hbiSpec
            unfold IoFormat.Checks.run
            simp [hct, hcNe, hnmT, hopT, show IoFormat.firstIncompatible c.compatible ≠ 18446744073709551615 from hneMax, hidxEq]
          | none =>
            refine ⟨hcNe, ?_, ?_⟩
            · intro s combined hcomb
              obtain ⟨cb, hcb, hleS, _⟩ := mpiPrepareKernels_helper .Named spatialRank hN
                (global s) (spatial s) (starts s) (calls s).dims (globalS s) (dimsS s) (localS s) (startsS s)
                (hglobal s) (hlocal s) (hstarts s) (hdims hcNe s) combined width wordMaxU64 hwordMax
                (reserveDims s) (reserveLayout s)
              refine ⟨cb, hcb, fun hle => ?_⟩
              have hle' : combined.val * width.val ≤ PublicMpiByteLimit := by
                rw [hcomb, helem s, hwidth]; exact hle
              obtain ⟨b, hb, _, hrest⟩ := hleS hle'
              refine ⟨b, hb, fun hcond => ?_⟩
              obtain ⟨rk, hrk, hrkSpec⟩ := hrest hcond
              refine ⟨rk, hrk, ?_⟩
              cases rk with
              | Err _ => simpa only [hcomb] using hrkSpec
              | Ok rank =>
                intro hrl g0 l0 s0 hg0 hl0 hs0
                obtain ⟨rSub, g', l', s', hw, hSub⟩ := hrkSpec.2 hrl g0 l0 s0 hg0 hl0 hs0
                refine ⟨rSub, g', l', s', hw, ?_⟩
                cases rSub with
                | Err _ => simpa only [hcomb] using hSub
                | Ok u => cases u; simpa only [hcomb] using hSub
            · let otherErr (s : Fin k) : Option AgreementEntry.LocalError :=
                mpiPrepareOtherErr .Named (global s) (spatial s) (starts s) (calls s).dims
                  ((localElems s).val * count.val) width.val (reserveDims s) (reserveLayout s)
              have hnoPri : ∀ s, otherErr s ≠ some .byteLimit := fun s =>
                mpiPrepareOtherErr_ne_byteLimit .Named (global s) (spatial s) (starts s) (calls s).dims
                  ((localElems s).val * count.val) width.val (reserveDims s) (reserveLayout s)
              obtain ⟨wB, hwB, hstB⟩ := agreePrepared_bytesOk_helper sem c localElems width
                helem hwidth hwidthPos otherErr hnoPri r
              refine ⟨wB, hwB, fun redB hredB => ?_⟩
              obtain ⟨outB, houtB, hpriIff, hprecSpec, hokSpec, _⟩ := hstB redB hredB
              refine ⟨outB, houtB, ?_, ?_, ?_⟩
              · intro hpr
                have hbf := hpriIff.mp hpr
                unfold IoFormat.Checks.run; simp [hct, hcNe, hnmT, hopT, hbiSpec, hbf]
              · intro hprec
                obtain ⟨hbt, hphF⟩ := hprecSpec hprec
                have hprepF : c.preparedOk = false := by
                  rw [hprepared hcNe]; simp [otherErr] at hphF; simp [hphF]
                unfold IoFormat.Checks.run; simp [hct, hcNe, hnmT, hopT, hbiSpec, hbt, hprepF]
              · intro hokB
                obtain ⟨hbt, hphT⟩ := hokSpec hokB
                refine postShapePrepareStage_holds sem ranks hranks hcNe calls r
                  (fun _ he => ?_) (fun hdesc hax => ?_)
                · have hprepF : c.preparedOk = false := by
                    rw [hprepared hcNe]
                    rcases he with hd | ⟨_, ha⟩
                    · simp [hd, Except.isOk, Except.toBool]
                    · simp [ha, Except.isOk, Except.toBool]
                  unfold IoFormat.Checks.run; simp [hct, hcNe, hnmT, hopT, hbiSpec, hbt, hprepF]
                · have hprepT : c.preparedOk = true := by
                    rw [hprepared hcNe]; simp [otherErr] at hphT
                    simp [hphT, hdesc, hax, Except.isOk, Except.toBool]
                  obtain ⟨wS, hwS, hstS⟩ := phase_final sem stageFlags r
                  refine ⟨wS, hwS, fun redS hredS => ?_⟩
                  refine ⟨Agreement.phase stageFlags, hstS redS hredS, ?_, ?_⟩
                  · intro hsf
                    have hstF : c.stagingOk = false := by
                      rw [hstage hcNe]; simp [stageFlags] at hsf; simp [hsf]
                    unfold IoFormat.Checks.run; simp [hct, hcNe, hnmT, hopT, hbiSpec, hbt, hprepT, hstF]
                  · intro hst1T
                    let targetPrepErr (s : Fin k) : Option AgreementEntry.LocalError :=
                      namedMpiTargetPrepErr (global s) (spatial s) (starts s) (calls s).dims
                        ((localElems s).val * count.val) width.val
                        (pathOk2 s) (reserveLayout2 s) (reserveTarget s)
                    have hnoPri2 : ∀ s, targetPrepErr s ≠ some .byteLimit := by
                      intro s
                      have h1 : c.localElements s * count.val * c.width ≤ PublicMpiByteLimit := by
                        unfold IoFormat.Checks.bytesOk at hbt
                        rw [PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff] at hbt
                        exact of_decide_eq_true (hbt s (mem_univ s))
                      dsimp only [targetPrepErr]; unfold namedMpiTargetPrepErr
                      rw [helem s, hwidth]
                      split_ifs <;> first | decide | omega
                    obtain ⟨wP, hwP, hstP⟩ := agreePrepared_noPriority_helper sem targetPrepErr hnoPri2 r
                    refine ⟨wP, hwP, fun redP hredP => ?_⟩
                    obtain ⟨outP, houtP, _, hprecP, hokP⟩ := hstP redP hredP
                    refine ⟨outP, houtP, ?_, ?_⟩
                    · intro hpPrec
                      have hppF := hprecP.mp hpPrec
                      have hstF : c.stagingOk = false := by
                        rw [hstage hcNe]; simp [targetPrepErr] at hppF; simp [hppF]
                      unfold IoFormat.Checks.run
                      simp [hct, hcNe, hnmT, hopT, hbiSpec, hbt, hprepT, hstF]
                    · intro hpOk
                      have hppT := hokP.mp hpOk
                      have hstT : c.stagingOk = true := by
                        rw [hstage hcNe]; simp [stageFlags] at hst1T; simp [targetPrepErr] at hppT
                        simp [hst1T, hppT]
                      unfold IoFormat.Checks.run
                      simp [hct, hcNe, hnmT, hopT, hbiSpec, hbt, hprepT, hstT]

/-- **`IoFormat.Checks.run`** for anonymous HDF5 collection reads (`collections.rs::hdf5_read`):
complete phase binding across `header`, `prepare_metadata` (`preflight = None`, byte gate skipped),
`stage_collection`, `preflight_hdf5`'s `descriptor_path` + `prepare_read_staging` (including
rank-33 `SizeLimit("HDF5 rank")` before `validate_options`!), `validate_options`
(`validate_hdf5_controls` + `agree_controls` + `agree_filter_capability`), and backend
validation/cleanup/publish. -/
theorem checksRun_anonHdf5_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    {N M : ℕ} {count : Std.Usize}
    (c : IoFormat.Checks k count.val)
    (operation : Fin k → Std.U64) (counts : Fin k → Std.Usize) (r : Fin k)
    (hcount : counts r = count)
    (hheader : c.headerOk = true ↔
      ∀ s, (operation s).val = (operation r).val ∧ (counts s).val = count.val)
    {C : Type} (inst : MpiProtocolKernel.MemberCompatibility C) (members : Fin k → C)
    (hcompat : ∀ s (i : Std.Usize) (hi : i.val < count.val),
      inst.compatible (members s) i = ok (c.compatible s ⟨i.val, hi⟩))
    (reserveDims : Fin k → ℕ → Bool)
    (calls : Fin k → Collections.Call N M count.val)
    (hprepared : ∀ (hpos : count.val ≠ 0),
      haveI : NeZero count.val := ⟨hpos⟩
      c.preparedOk =
        (Agreement.phase (fun s => (collectionPreparedDims (calls s) (reserveDims s)).isOk) &&
        (Agreement.descriptorAgreement (fun s => (calls s).primary) r).isOk &&
        (Agreement.agreeControls (fun s => (calls s).axes) r).isOk))
    (reserveStage : Fin k → ℕ → Bool)
    (pathOk2 reserveH5Layout hsizeOk reserveH5Staging : Fin k → Bool)
    (hstage : ∀ (hpos : count.val ≠ 0),
      haveI : NeZero count.val := ⟨hpos⟩
      c.stagingOk =
        (Agreement.phase (fun s =>
          (collectionReadStaging (c.localElements s) count.val c.width (reserveStage s)).isOk) &&
        Agreement.phase (fun s =>
          (hdf5ReadStagingErr N (calls s).dims.length (c.localElements s * count.val) c.width
            (pathOk2 s) (reserveH5Layout s) (hsizeOk s) (reserveH5Staging s)).isNone)))
    (hasOptions : Bool)
    (hasChunks : Fin k → Bool) (chunks : Fin k → Slice Std.Usize)
    (ctrlRank ctrlWidth : Std.Usize)
    (shuffle hasDeflate : Fin k → Bool) (deflateLevel : Fin k → Std.U8) (collective : Fin k → Bool)
    (optsCalls : Fin k → Agreement.Controls)
    (filterCapOk : Bool)
    (hoptsOk : c.optionsOk = true ↔
      (hasOptions = true →
        (∀ s, IoControls.hdf5ControlsValid
          (filtersOf (hasChunks s) (chunks s) (shuffle s) (hasDeflate s) (deflateLevel s))
          ctrlRank.val ctrlWidth.val (collective s) = true) ∧
        Agreement.agreeControls optsCalls r = .ok () ∧
        filterCapOk = true)) :
    let stageFlags (s : Fin k) :=
      (collectionReadStaging (c.localElements s) count.val c.width (reserveStage s)).isOk
    let localShapeErr (s : Fin k) : Option PreAgreementError :=
      match collectionPreparedDims (calls s) (reserveDims s) with
      | .ok _ => none
      | .error err => some err
    ∃ fixed : Fin k → Array Std.U64 5#usize,
      (∀ s, collection_fixed_header (operation s) (counts s) = ok (fixed s)) ∧
      ∀ minH maxH : Slice Std.U64,
        wireU64 minH = sem.allreduceMin (fun s => wireU64 (fixed s).to_slice) r →
        wireU64 maxH = sem.allreduceMax (fun s => wireU64 (fixed s).to_slice) r →
        ∃ headerEq, values_equal_u64 minH maxH = ok headerEq ∧
          (headerEq = false → c.run .anonHdf5 = (.header, false)) ∧
          (headerEq = true →
            ∃ empty, collection_is_empty count = ok empty ∧
              (empty = true → c.run .anonHdf5 = (.empty, false)) ∧
              (empty = false →
                ∃ bad : Fin k → Std.U64,
                  (∀ s, first_incompatible inst (members s) count = ok (bad s)) ∧
                  ∀ firstBad : Std.U64,
                    [(firstBad.val : ℤ)] = sem.allreduceMin (fun s => [((bad s).val : ℤ)]) r →
                    ∃ badIdx, incompatible_index firstBad = ok badIdx ∧
                      match badIdx with
                      | some idx => c.run .anonHdf5 = (.incompatible idx.val, false)
                      | none =>
                          ∃ wLoc : Fin k → Std.I32,
                            (∀ s, phase_word (localShapeErr s).isNone = ok (wLoc s)) ∧
                            ∀ redLoc : Std.I32,
                              [redLoc.val] = sem.allreduceMin (fun s => [(wLoc s).val]) r →
                              ∃ locPassed, phase_passed redLoc = ok locPassed ∧
                                (locPassed = false → c.run .anonHdf5 = (.preparation, false)) ∧
                                (locPassed = true →
                                  ∃ (hpos : count.val ≠ 0),
                                    haveI : NeZero count.val := ⟨hpos⟩
                                    postShapePrepareStage sem ranks hpos calls r
                                      (fun _ => c.run .anonHdf5 = (.preparation, false))
                                      (∃ wS : Fin k → Std.I32,
                                        (∀ s, phase_word (stageFlags s) = ok (wS s)) ∧
                                        ∀ redS : Std.I32,
                                          [redS.val] = sem.allreduceMin (fun s => [(wS s).val]) r →
                                          ∃ stagedOk, phase_passed redS = ok stagedOk ∧
                                            (stagedOk = false → c.run .anonHdf5 = (.staging, true)) ∧
                                            (stagedOk = true →
                                              let h5PrepErr (s : Fin k) : Option PreAgreementError :=
                                                hdf5ReadStagingErr N (calls s).dims.length
                                                  (c.localElements s * count.val) c.width
                                                  (pathOk2 s) (reserveH5Layout s) (hsizeOk s) (reserveH5Staging s)
                                              ∃ wH : Fin k → Std.I32,
                                                (∀ s, phase_word (h5PrepErr s).isNone = ok (wH s)) ∧
                                                ∀ redH : Std.I32,
                                                  [redH.val] = sem.allreduceMin (fun s => [(wH s).val]) r →
                                                  ∃ h5StagedOk, phase_passed redH = ok h5StagedOk ∧
                                                    (h5StagedOk = false → c.run .anonHdf5 = (.staging, true)) ∧
                                                    (h5StagedOk = true →
                                                      if hasOptions then
                                                        ∃ (ctrlOk : Fin k → Bool) (wCtrl : Fin k → Std.I32),
                                                          (∀ s,
                                                            validate_hdf5_controls (hasChunks s) (chunks s) ctrlRank ctrlWidth
                                                              (shuffle s) (hasDeflate s) (deflateLevel s) (collective s) =
                                                              ok (ctrlOk s) ∧
                                                            phase_word (ctrlOk s) = ok (wCtrl s)) ∧
                                                          ∀ redCtrl : Std.I32,
                                                            [redCtrl.val] = sem.allreduceMin (fun s => [(wCtrl s).val]) r →
                                                            ∃ allCtrl, phase_passed redCtrl = ok allCtrl ∧
                                                              (allCtrl = false → c.run .anonHdf5 = (.options, true)) ∧
                                                              (allCtrl = true →
                                                                agreeControlsStage sem ranks optsCalls r
                                                                  (fun _ => c.run .anonHdf5 = (.options, true))
                                                                  (c.run .anonHdf5 =
                                                                    if !filterCapOk then (.options, true)
                                                                    else if !c.validationOk then (.validation, true)
                                                                    else if !c.cleanupOk then (.cleanup, true)
                                                                    else (.publish, true)))
                                                      else
                                                        c.run .anonHdf5 =
                                                          if !c.validationOk then (.validation, true)
                                                          else if !c.cleanupOk then (.cleanup, true)
                                                          else (.publish, true))))))) := by
  intro stageFlags localShapeErr
  have hlocEq : ∀ s, (localShapeErr s).isNone = (collectionPreparedDims (calls s) (reserveDims s)).isOk := by
    intro s; dsimp only [localShapeErr]
    cases collectionPreparedDims (calls s) (reserveDims s) <;> rfl
  choose fixed hfixed hwire using fun s => collection_fixed_header_spec (operation s) (counts s)
  refine ⟨fixed, hfixed, fun minH maxH hminH hmaxH => ?_⟩
  obtain ⟨headerEq, heq, heqIff⟩ := valuesEqual_fixed_iff sem operation counts r fixed hwire minH maxH hminH hmaxH
  have hhdIff : headerEq = true ↔ c.headerOk = true := by rw [heqIff, hheader, hcount]
  refine ⟨headerEq, heq, ?_, ?_⟩
  · intro hf
    have hcf : c.headerOk = false := by
      cases hc : c.headerOk
      · rfl
      · exact absurd (hhdIff.mpr hc) (by rw [hf]; decide)
    unfold IoFormat.Checks.run; simp [hcf]
  · intro ht
    have hct : c.headerOk = true := hhdIff.mp ht
    refine ⟨decide (count.val = 0), collection_is_empty_spec count, ?_, ?_⟩
    · intro h0
      have hc0 : count.val = 0 := of_decide_eq_true h0
      unfold IoFormat.Checks.run; simp [hct, hc0]
    · intro hne
      have hcNe : count.val ≠ 0 := fun h => by rw [decide_eq_true h] at hne; cases hne
      have : NeZero count.val := ⟨hcNe⟩
      obtain ⟨bad, hbad, hfi⟩ := incompatible_step_helper sem inst members count c.compatible hcompat r
      refine ⟨bad, hbad, fun firstBad hfb => ?_⟩
      obtain ⟨badIdx, hbi, hbiSpec⟩ := hfi firstBad hfb
      refine ⟨badIdx, hbi, ?_⟩
      cases badIdx with
      | some idx =>
        obtain ⟨hidxEq, hneMax⟩ := hbiSpec
        unfold IoFormat.Checks.run
        simp [hct, hcNe, show IoFormat.firstIncompatible c.compatible ≠ 18446744073709551615 from hneMax, hidxEq]
      | none =>
        obtain ⟨wLoc, hwLoc, hstLoc⟩ := phase_final sem (fun s => (localShapeErr s).isNone) r
        refine ⟨wLoc, hwLoc, fun redLoc hredLoc => ?_⟩
        refine ⟨Agreement.phase (fun s => (localShapeErr s).isNone), hstLoc redLoc hredLoc, ?_, ?_⟩
        · intro hlocF
          have hprepF : c.preparedOk = false := by
            rw [hprepared hcNe]
            have hfn : (fun s => (collectionPreparedDims (calls s) (reserveDims s)).isOk) =
                (fun s => (localShapeErr s).isNone) := funext fun s => (hlocEq s).symm
            rw [hfn, hlocF]; rfl
          unfold IoFormat.Checks.run; simp [hct, hcNe, hbiSpec, hprepF]
        · intro hlocT
          refine ⟨hcNe, postShapePrepareStage_holds sem ranks hranks hcNe calls r
            (fun _ he => ?_) (fun hdesc hax => ?_)⟩
          · have hprepF : c.preparedOk = false := by
              rw [hprepared hcNe]
              rcases he with hd | ⟨_, ha⟩
              · simp [hd, Except.isOk, Except.toBool]
              · simp [ha, Except.isOk, Except.toBool]
            unfold IoFormat.Checks.run; simp [hct, hcNe, hbiSpec, hprepF]
          · have hprepT : c.preparedOk = true := by
              rw [hprepared hcNe]
              have hfn : (fun s => (collectionPreparedDims (calls s) (reserveDims s)).isOk) =
                  (fun s => (localShapeErr s).isNone) := funext fun s => (hlocEq s).symm
              rw [hfn, hlocT]; simp [hdesc, hax, Except.isOk, Except.toBool]
            obtain ⟨wS, hwS, hstS⟩ := phase_final sem stageFlags r
            refine ⟨wS, hwS, fun redS hredS => ?_⟩
            refine ⟨Agreement.phase stageFlags, hstS redS hredS, ?_, ?_⟩
            · intro hsf
              have hstF : c.stagingOk = false := by
                rw [hstage hcNe]; simp [stageFlags] at hsf; simp [hsf]
              unfold IoFormat.Checks.run; simp [hct, hcNe, hbiSpec, hprepT, hstF]
            · intro hst1T
              let h5PrepErr (s : Fin k) : Option PreAgreementError :=
                hdf5ReadStagingErr N (calls s).dims.length (c.localElements s * count.val) c.width
                  (pathOk2 s) (reserveH5Layout s) (hsizeOk s) (reserveH5Staging s)
              obtain ⟨wH, hwH, hstH⟩ := phase_final sem (fun s => (h5PrepErr s).isNone) r
              refine ⟨wH, hwH, fun redH hredH => ?_⟩
              refine ⟨Agreement.phase (fun s => (h5PrepErr s).isNone), hstH redH hredH, ?_, ?_⟩
              · intro hh5F
                have hstF : c.stagingOk = false := by
                  rw [hstage hcNe]; simp [h5PrepErr] at hh5F; simp [hh5F]
                unfold IoFormat.Checks.run; simp [hct, hcNe, hbiSpec, hprepT, hstF]
              · intro hh5T
                have hstT : c.stagingOk = true := by
                  rw [hstage hcNe]; simp [stageFlags] at hst1T; simp [h5PrepErr] at hh5T
                  simp [hst1T, hh5T]
                cases hOpt : hasOptions with
                | false =>
                  have hopT : c.optionsOk = true := hoptsOk.mpr (by simp [hOpt])
                  simp only [Bool.false_eq_true, ↓reduceIte]
                  unfold IoFormat.Checks.run
                  simp [hct, hcNe, hbiSpec, hprepT, hstT, hopT]
                | true =>
                  simp only [↓reduceIte]
                  let ctrlOk (s : Fin k) : Bool :=
                    IoControls.hdf5ControlsValid
                      (filtersOf (hasChunks s) (chunks s) (shuffle s) (hasDeflate s) (deflateLevel s))
                      ctrlRank.val ctrlWidth.val (collective s)
                  obtain ⟨wCtrl, hwCtrl, hstCtrl⟩ := phase_final sem ctrlOk r
                  refine ⟨ctrlOk, wCtrl, fun s => ⟨validate_hdf5_controls_refines_spec (hasChunks s) (chunks s)
                    ctrlRank ctrlWidth (shuffle s) (hasDeflate s) (deflateLevel s) (collective s), hwCtrl s⟩,
                    fun redCtrl hredCtrl => ?_⟩
                  refine ⟨Agreement.phase ctrlOk, hstCtrl redCtrl hredCtrl, ?_, ?_⟩
                  · intro hcf
                    have hopF : c.optionsOk = false := by
                      cases ho : c.optionsOk
                      · rfl
                      · obtain ⟨hall, _, _⟩ := hoptsOk.mp ho hOpt
                        have hpt : Agreement.phase ctrlOk = true := (Agreement.phase_iff ctrlOk).mpr hall
                        rw [hpt] at hcf; cases hcf
                    unfold IoFormat.Checks.run
                    simp [hct, hcNe, hbiSpec, hprepT, hstT, hopF]
                  · intro hctCtrl
                    have hallCtrl : ∀ s, ctrlOk s = true := (Agreement.phase_iff ctrlOk).mp hctCtrl
                    apply agreeControlsStage_holds sem ranks hranks optsCalls r
                    · intro _ herr
                      have hopF : c.optionsOk = false := by
                        cases ho : c.optionsOk
                        · rfl
                        · obtain ⟨_, ha, _⟩ := hoptsOk.mp ho hOpt; rw [herr] at ha; cases ha
                      unfold IoFormat.Checks.run
                      simp [hct, hcNe, hbiSpec, hprepT, hstT, hopF]
                    · intro hok
                      cases hfc : filterCapOk with
                      | false =>
                        have hopF : c.optionsOk = false := by
                          cases ho : c.optionsOk
                          · rfl
                          · obtain ⟨_, _, hf⟩ := hoptsOk.mp ho hOpt; rw [hfc] at hf; cases hf
                        unfold IoFormat.Checks.run
                        simp [hct, hcNe, hbiSpec, hprepT, hstT, hopF]
                      | true =>
                        have hopT : c.optionsOk = true := hoptsOk.mpr (fun _ => ⟨hallCtrl, hok, hfc⟩)
                        unfold IoFormat.Checks.run
                        simp [hct, hcNe, hbiSpec, hprepT, hstT, hopT]

/-- **`IoFormat.Checks.run`** for named HDF5 collection reads (`collections.rs::hdf5_named_read`):
complete phase binding across `header`, `agree_name`, `validate_controls`
(`validate_hdf5_controls` + `agree_controls`), `prepare_metadata` (`preflight = None`),
`stage_collection`, `preflight_hdf5`'s `descriptor_path` + `prepare_read_staging`, and backend
validation/cleanup/publish. -/
theorem checksRun_namedHdf5_final (sem : MpiSemantics k) (ranks : Std.U64) (hranks : ranks.val = k)
    {N M : ℕ} {count : Std.Usize}
    (c : IoFormat.Checks k count.val)
    (operation : Fin k → Std.U64) (counts : Fin k → Std.Usize) (r : Fin k)
    (hcount : counts r = count)
    (hheader : c.headerOk = true ↔
      ∀ s, (operation s).val = (operation r).val ∧ (counts s).val = count.val)
    (names : Fin k → Slice Std.U8)
    (hnameOk : c.nameOk = true ↔ Agreement.agreeName (fun s => toBytes (names s)) r = .ok ())
    (hasChunks : Fin k → Bool) (chunks : Fin k → Slice Std.Usize)
    (ctrlRank ctrlWidth : Std.Usize)
    (shuffle hasDeflate : Fin k → Bool) (deflateLevel : Fin k → Std.U8) (collective : Fin k → Bool)
    (optsCalls : Fin k → Agreement.Controls)
    (hoptsOk : c.optionsOk = true ↔
      (∀ s, IoControls.hdf5ControlsValid
        (filtersOf (hasChunks s) (chunks s) (shuffle s) (hasDeflate s) (deflateLevel s))
        ctrlRank.val ctrlWidth.val (collective s) = true) ∧
      Agreement.agreeControls optsCalls r = .ok ())
    {C : Type} (inst : MpiProtocolKernel.MemberCompatibility C) (members : Fin k → C)
    (hcompat : ∀ s (i : Std.Usize) (hi : i.val < count.val),
      inst.compatible (members s) i = ok (c.compatible s ⟨i.val, hi⟩))
    (reserveDims : Fin k → ℕ → Bool)
    (calls : Fin k → Collections.Call N M count.val)
    (hprepared : ∀ (hpos : count.val ≠ 0),
      haveI : NeZero count.val := ⟨hpos⟩
      c.preparedOk =
        (Agreement.phase (fun s => (collectionPreparedDims (calls s) (reserveDims s)).isOk) &&
        (Agreement.descriptorAgreement (fun s => (calls s).primary) r).isOk &&
        (Agreement.agreeControls (fun s => (calls s).axes) r).isOk))
    (reserveStage : Fin k → ℕ → Bool)
    (pathOk2 reserveH5Layout hsizeOk reserveH5Staging : Fin k → Bool)
    (hstage : ∀ (hpos : count.val ≠ 0),
      haveI : NeZero count.val := ⟨hpos⟩
      c.stagingOk =
        (Agreement.phase (fun s =>
          (collectionReadStaging (c.localElements s) count.val c.width (reserveStage s)).isOk) &&
        Agreement.phase (fun s =>
          (hdf5ReadStagingErr N (calls s).dims.length (c.localElements s * count.val) c.width
            (pathOk2 s) (reserveH5Layout s) (hsizeOk s) (reserveH5Staging s)).isNone))) :
    let stageFlags (s : Fin k) :=
      (collectionReadStaging (c.localElements s) count.val c.width (reserveStage s)).isOk
    let localShapeErr (s : Fin k) : Option PreAgreementError :=
      match collectionPreparedDims (calls s) (reserveDims s) with
      | .ok _ => none
      | .error err => some err
    ∃ fixed : Fin k → Array Std.U64 5#usize,
      (∀ s, collection_fixed_header (operation s) (counts s) = ok (fixed s)) ∧
      ∀ minH maxH : Slice Std.U64,
        wireU64 minH = sem.allreduceMin (fun s => wireU64 (fixed s).to_slice) r →
        wireU64 maxH = sem.allreduceMax (fun s => wireU64 (fixed s).to_slice) r →
        ∃ headerEq, values_equal_u64 minH maxH = ok headerEq ∧
          (headerEq = false → c.run .namedHdf5 = (.header, false)) ∧
          (headerEq = true →
            ∃ empty, collection_is_empty count = ok empty ∧
              (empty = true → c.run .namedHdf5 = (.empty, false)) ∧
              (empty = false →
                ∃ (valid : Fin k → Bool) (wValid : Fin k → Std.I32),
                  (∀ s,
                    (∃ b, valid_named_key_structure (names s) = ok b ∧
                      if b then valid_utf8 (names s) = ok (valid s) else valid s = false) ∧
                    phase_word (valid s) = ok (wValid s)) ∧
                  ∀ redValid : Std.I32,
                    [redValid.val] = sem.allreduceMin (fun s => [(wValid s).val]) r →
                    ∃ allValid, phase_passed redValid = ok allValid ∧
                      (allValid = false → c.run .namedHdf5 = (.name, false)) ∧
                      (allValid = true →
                        (c.nameOk = false → c.run .namedHdf5 = (.name, false)) ∧
                        (c.nameOk = true →
                          ∃ (ctrlOk : Fin k → Bool) (wCtrl : Fin k → Std.I32),
                            (∀ s,
                              validate_hdf5_controls (hasChunks s) (chunks s) ctrlRank ctrlWidth
                                (shuffle s) (hasDeflate s) (deflateLevel s) (collective s) = ok (ctrlOk s) ∧
                              phase_word (ctrlOk s) = ok (wCtrl s)) ∧
                            ∀ redCtrl : Std.I32,
                              [redCtrl.val] = sem.allreduceMin (fun s => [(wCtrl s).val]) r →
                              ∃ allCtrl, phase_passed redCtrl = ok allCtrl ∧
                                (allCtrl = false → c.run .namedHdf5 = (.options, false)) ∧
                                (allCtrl = true →
                                  agreeControlsStage sem ranks optsCalls r
                                    (fun _ => c.run .namedHdf5 = (.options, false))
                                    (∃ bad : Fin k → Std.U64,
                                      (∀ s, first_incompatible inst (members s) count = ok (bad s)) ∧
                                      ∀ firstBad : Std.U64,
                                        [(firstBad.val : ℤ)] = sem.allreduceMin (fun s => [((bad s).val : ℤ)]) r →
                                        ∃ badIdx, incompatible_index firstBad = ok badIdx ∧
                                          match badIdx with
                                          | some idx => c.run .namedHdf5 = (.incompatible idx.val, false)
                                          | none =>
                                              ∃ wLoc : Fin k → Std.I32,
                                                (∀ s, phase_word (localShapeErr s).isNone = ok (wLoc s)) ∧
                                                ∀ redLoc : Std.I32,
                                                  [redLoc.val] = sem.allreduceMin (fun s => [(wLoc s).val]) r →
                                                  ∃ locPassed, phase_passed redLoc = ok locPassed ∧
                                                    (locPassed = false → c.run .namedHdf5 = (.preparation, false)) ∧
                                                    (locPassed = true →
                                                      ∃ (hpos : count.val ≠ 0),
                                                        haveI : NeZero count.val := ⟨hpos⟩
                                                        postShapePrepareStage sem ranks hpos calls r
                                                          (fun _ => c.run .namedHdf5 = (.preparation, false))
                                                          (∃ wS : Fin k → Std.I32,
                                                            (∀ s, phase_word (stageFlags s) = ok (wS s)) ∧
                                                            ∀ redS : Std.I32,
                                                              [redS.val] = sem.allreduceMin (fun s => [(wS s).val]) r →
                                                              ∃ stagedOk, phase_passed redS = ok stagedOk ∧
                                                                (stagedOk = false → c.run .namedHdf5 = (.staging, true)) ∧
                                                                (stagedOk = true →
                                                                  let h5PrepErr (s : Fin k) : Option PreAgreementError :=
                                                                    hdf5ReadStagingErr N (calls s).dims.length
                                                                      (c.localElements s * count.val) c.width
                                                                      (pathOk2 s) (reserveH5Layout s) (hsizeOk s) (reserveH5Staging s)
                                                                  ∃ wH : Fin k → Std.I32,
                                                                    (∀ s, phase_word (h5PrepErr s).isNone = ok (wH s)) ∧
                                                                    ∀ redH : Std.I32,
                                                                      [redH.val] = sem.allreduceMin (fun s => [(wH s).val]) r →
                                                                      ∃ h5StagedOk, phase_passed redH = ok h5StagedOk ∧
                                                                        (h5StagedOk = false → c.run .namedHdf5 = (.staging, true)) ∧
                                                                        (h5StagedOk = true →
                                                                          c.run .namedHdf5 =
                                                                            if !c.validationOk then (.validation, true)
                                                                            else if !c.cleanupOk then (.cleanup, true)
                                                                            else (.publish, true))))))))))) := by
  intro stageFlags localShapeErr
  have hlocEq : ∀ s, (localShapeErr s).isNone = (collectionPreparedDims (calls s) (reserveDims s)).isOk := by
    intro s; dsimp only [localShapeErr]
    cases collectionPreparedDims (calls s) (reserveDims s) <;> rfl
  choose fixed hfixed hwire using fun s => collection_fixed_header_spec (operation s) (counts s)
  refine ⟨fixed, hfixed, fun minH maxH hminH hmaxH => ?_⟩
  obtain ⟨headerEq, heq, heqIff⟩ := valuesEqual_fixed_iff sem operation counts r fixed hwire minH maxH hminH hmaxH
  have hhdIff : headerEq = true ↔ c.headerOk = true := by rw [heqIff, hheader, hcount]
  refine ⟨headerEq, heq, ?_, ?_⟩
  · intro hf
    have hcf : c.headerOk = false := by
      cases hc : c.headerOk
      · rfl
      · exact absurd (hhdIff.mpr hc) (by rw [hf]; decide)
    unfold IoFormat.Checks.run; simp [hcf]
  · intro ht
    have hct : c.headerOk = true := hhdIff.mp ht
    refine ⟨decide (count.val = 0), collection_is_empty_spec count, ?_, ?_⟩
    · intro h0
      have hc0 : count.val = 0 := of_decide_eq_true h0
      unfold IoFormat.Checks.run; simp [hct, hc0]
    · intro hne
      have hcNe : count.val ≠ 0 := fun h => by rw [decide_eq_true h] at hne; cases hne
      have : NeZero count.val := ⟨hcNe⟩
      obtain ⟨valid, wValid, hvalK, hvalSt⟩ := agreeName_final sem ranks hranks names r
      refine ⟨valid, wValid, hvalK, fun redValid hredValid => ?_⟩
      obtain ⟨allValid, hallV, hvalBranch⟩ := hvalSt redValid hredValid
      refine ⟨allValid, hallV, ?_, ?_⟩
      · intro hvf
        simp only [hvf, Bool.not_false, ↓reduceIte] at hvalBranch
        have hnmF : c.nameOk = false := by
          cases hn : c.nameOk
          · rfl
          · have hok := hnameOk.mp hn; rw [hvalBranch] at hok; cases hok
        unfold IoFormat.Checks.run; simp [hct, hcNe, hnmF]
      · intro _
        refine ⟨fun hnmF => by unfold IoFormat.Checks.run; simp [hct, hcNe, hnmF], fun hnmT => ?_⟩
        let ctrlOk (s : Fin k) : Bool :=
          IoControls.hdf5ControlsValid
            (filtersOf (hasChunks s) (chunks s) (shuffle s) (hasDeflate s) (deflateLevel s))
            ctrlRank.val ctrlWidth.val (collective s)
        obtain ⟨wCtrl, hwCtrl, hstCtrl⟩ := phase_final sem ctrlOk r
        refine ⟨ctrlOk, wCtrl, fun s => ⟨validate_hdf5_controls_refines_spec (hasChunks s) (chunks s)
          ctrlRank ctrlWidth (shuffle s) (hasDeflate s) (deflateLevel s) (collective s), hwCtrl s⟩,
          fun redCtrl hredCtrl => ?_⟩
        refine ⟨Agreement.phase ctrlOk, hstCtrl redCtrl hredCtrl, ?_, ?_⟩
        · intro hcf
          have hopF : c.optionsOk = false := by
            cases ho : c.optionsOk
            · rfl
            · obtain ⟨hall, _⟩ := hoptsOk.mp ho
              have hpt : Agreement.phase ctrlOk = true := (Agreement.phase_iff ctrlOk).mpr hall
              rw [hpt] at hcf; cases hcf
          unfold IoFormat.Checks.run; simp [hct, hcNe, hnmT, hopF]
        · intro hctCtrl
          have hallCtrl : ∀ s, ctrlOk s = true := (Agreement.phase_iff ctrlOk).mp hctCtrl
          apply agreeControlsStage_holds sem ranks hranks optsCalls r
          · intro _ herr
            have hopF : c.optionsOk = false := by
              cases ho : c.optionsOk
              · rfl
              · obtain ⟨_, ha⟩ := hoptsOk.mp ho; rw [herr] at ha; cases ha
            unfold IoFormat.Checks.run; simp [hct, hcNe, hnmT, hopF]
          · intro hok
            have hopT : c.optionsOk = true := hoptsOk.mpr ⟨hallCtrl, hok⟩
            obtain ⟨bad, hbad, hfi⟩ := incompatible_step_helper sem inst members count c.compatible hcompat r
            refine ⟨bad, hbad, fun firstBad hfb => ?_⟩
            obtain ⟨badIdx, hbi, hbiSpec⟩ := hfi firstBad hfb
            refine ⟨badIdx, hbi, ?_⟩
            cases badIdx with
            | some idx =>
              obtain ⟨hidxEq, hneMax⟩ := hbiSpec
              unfold IoFormat.Checks.run
              simp [hct, hcNe, hnmT, hopT, show IoFormat.firstIncompatible c.compatible ≠ 18446744073709551615 from hneMax, hidxEq]
            | none =>
              obtain ⟨wLoc, hwLoc, hstLoc⟩ := phase_final sem (fun s => (localShapeErr s).isNone) r
              refine ⟨wLoc, hwLoc, fun redLoc hredLoc => ?_⟩
              refine ⟨Agreement.phase (fun s => (localShapeErr s).isNone), hstLoc redLoc hredLoc, ?_, ?_⟩
              · intro hlocF
                have hprepF : c.preparedOk = false := by
                  rw [hprepared hcNe]
                  have hfn : (fun s => (collectionPreparedDims (calls s) (reserveDims s)).isOk) =
                      (fun s => (localShapeErr s).isNone) := funext fun s => (hlocEq s).symm
                  rw [hfn, hlocF]; rfl
                unfold IoFormat.Checks.run; simp [hct, hcNe, hnmT, hopT, hbiSpec, hprepF]
              · intro hlocT
                refine ⟨hcNe, postShapePrepareStage_holds sem ranks hranks hcNe calls r
                  (fun _ he => ?_) (fun hdesc hax => ?_)⟩
                · have hprepF : c.preparedOk = false := by
                    rw [hprepared hcNe]
                    rcases he with hd | ⟨_, ha⟩
                    · simp [hd, Except.isOk, Except.toBool]
                    · simp [ha, Except.isOk, Except.toBool]
                  unfold IoFormat.Checks.run; simp [hct, hcNe, hnmT, hopT, hbiSpec, hprepF]
                · have hprepT : c.preparedOk = true := by
                    rw [hprepared hcNe]
                    have hfn : (fun s => (collectionPreparedDims (calls s) (reserveDims s)).isOk) =
                        (fun s => (localShapeErr s).isNone) := funext fun s => (hlocEq s).symm
                    rw [hfn, hlocT]; simp [hdesc, hax, Except.isOk, Except.toBool]
                  obtain ⟨wS, hwS, hstS⟩ := phase_final sem stageFlags r
                  refine ⟨wS, hwS, fun redS hredS => ?_⟩
                  refine ⟨Agreement.phase stageFlags, hstS redS hredS, ?_, ?_⟩
                  · intro hsf
                    have hstF : c.stagingOk = false := by
                      rw [hstage hcNe]; simp [stageFlags] at hsf; simp [hsf]
                    unfold IoFormat.Checks.run
                    simp [hct, hcNe, hnmT, hopT, hbiSpec, hprepT, hstF]
                  · intro hst1T
                    let h5PrepErr (s : Fin k) : Option PreAgreementError :=
                      hdf5ReadStagingErr N (calls s).dims.length (c.localElements s * count.val) c.width
                        (pathOk2 s) (reserveH5Layout s) (hsizeOk s) (reserveH5Staging s)
                    obtain ⟨wH, hwH, hstH⟩ := phase_final sem (fun s => (h5PrepErr s).isNone) r
                    refine ⟨wH, hwH, fun redH hredH => ?_⟩
                    refine ⟨Agreement.phase (fun s => (h5PrepErr s).isNone), hstH redH hredH, ?_, ?_⟩
                    · intro hh5F
                      have hstF : c.stagingOk = false := by
                        rw [hstage hcNe]; simp [h5PrepErr] at hh5F; simp [hh5F]
                      unfold IoFormat.Checks.run
                      simp [hct, hcNe, hnmT, hopT, hbiSpec, hprepT, hstF]
                    · intro hh5T
                      have hstT : c.stagingOk = true := by
                        rw [hstage hcNe]; simp [stageFlags] at hst1T; simp [h5PrepErr] at hh5T
                        simp [hst1T, hh5T]
                      unfold IoFormat.Checks.run
                      simp [hct, hcNe, hnmT, hopT, hbiSpec, hprepT, hstT]

end PencilSpec.Impl.Io.FormatGatesRefinement
