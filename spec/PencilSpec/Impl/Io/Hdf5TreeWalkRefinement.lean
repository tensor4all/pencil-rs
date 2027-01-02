import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Io.IoSession.Hdf5TreeWalk
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.Hdf5ControlKernel
import PencilSpec.Impl.SerialLayoutKernel
import PencilSpec.Impl.SchemaKernel
import PencilSpec.Impl.FormatKernel
import PencilSpec.Impl.ScalarCodeKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.Io.ScalarStatusRefinement
import PencilSpec.Impl.Io.FormatKernelRefinement
import PencilSpec.Impl.Io.SchemaKernelRefinement
import PencilSpec.Impl.Io.IoDecisionsRefinement
import PencilSpec.Impl.Io.Hdf5ControlsRefinement
import PencilSpec.Impl.Io.SerialHdf5Refinement
import PencilSpec.Impl.Io.AgreementProtocolRefinement
import PencilSpec.Impl.Io.AgreementEntryRefinement
import PencilSpec.Impl.Io.FormatGatesRefinement

/-!
# HDF5 handle acquisition, cleanup, and staged tree-walk support

`acquire_final` refines `Hdf5TreeWalk.acquire` at `hdf5_io::collective_handle_phase`.
`unwind_final` refines sequential group cleanup. `Hdf5LeafFinal` and `Hdf5SessionFinals`
provide the leaf and traversal result projections.

The supporting lemmas separate these gates in `crates/pencil-io/src/hdf5_io.rs` and
`crates/pencil-io/src/hdf5_io/session/tree.rs`:
- attributes are read and bound only as each `readAgreedAttrPhaseStage` succeeds (with per-attribute
  acquired-handle reverse cleanup), never pre-bound before failure;
- `read_leaf_metadata` distinguishes `LeafCatalogKind.parallel` vs `.session`, checks native shape
  BEFORE acquiring/checking the datatype, validates optional `LeafNameMode.hexLink` via 8d2's
  `valid_named_key_structure`/`valid_utf8`, and stages the explicit provenance reservation exit;
- `walk` separates component-length, `agree_session_descriptor`, UTF-8, `valid_hdf5_path_bytes`,
  `tree_add_bytes`, `agreed_link_kind`/`check_kind`, `identity`, and capacity-first
  `tree_admit_object` (guarding `seen.insert` so the 65,537th object causes zero allocation);
- group child counts are native `Std.U64` (so `2^32` on 32-bit is rejected by
  `tree_child_count_within_bound`, not excluded by a premise);
- dataset resources close BEFORE the metadata byte gate and separate `out.try_reserve(1)` exit;
- `unwind` closes frames sequentially until the first abort (no fabricated aggregate MIN/MAX);
- `tick`, `walkDfs`, and `inspectTree` compose staged steps without assuming model `Reaches` or
  demanding root-close after a DFS abort. The equal-length success witness in `walkDfs_support`
  is weaker than the same-stream result projection in `Hdf5SessionFinals.walkDfs_final`.
-/

namespace PencilSpec.Impl.Io.Hdf5TreeWalkRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Spec.Io.IoSession
open PencilSpec.Spec.Io.IoPersistence (ZeroFirstCheckedProductSpec)
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Io
open PencilSpec.Algorithm.Io.IoSession
open PencilSpec.Algorithm.Io.IoSession.Hdf5TreeWalk
  (Handle Metadata ValidLeafMetadata Leaf Kind Visit Tree Event Cursor Input initial missingFresh
   parentPath validPathImpl validPathImpl_iff forest)
open PencilSpec.Impl
open PencilSpec.Impl.MpiProtocolKernel
open PencilSpec.Impl.Hdf5ControlKernel
open PencilSpec.Impl.SerialLayoutKernel
open PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.AgreementProtocolRefinement
open PencilSpec.Impl.Io.AgreementEntryRefinement
open PencilSpec.Impl.Io.FormatGatesRefinement
open PencilSpec.Impl.Io.SerialHdf5Refinement

variable {k : ℕ} [NeZero k]

/-! ## Tree-walk budget kernel specifications -/

theorem max_tree_constants_spec :
    MAX_TREE_OBJECTS.val = PublicHdf5TreeLimits.objects ∧
    ∃ b : Std.Usize, MAX_TREE_BYTES = ok b ∧ b.val = PublicHdf5TreeLimits.bytes := by
  have hmax := usize_max_ge
  refine ⟨by unfold MAX_TREE_OBJECTS PublicHdf5TreeLimits; rfl, ?_⟩
  unfold MAX_TREE_BYTES PublicHdf5TreeLimits
  obtain ⟨a, ha, hav⟩ := wp_spec_to_exists (Usize.mul_spec (x := 16#usize) (y := 1024#usize) (by scalar_tac))
  rw [ha, bind_ok]
  obtain ⟨b, hb, hbv⟩ := wp_spec_to_exists (Usize.mul_spec (x := a) (y := 1024#usize) (by scalar_tac))
  exact ⟨b, hb, by rw [hbv, hav]; norm_num⟩

theorem tree_child_count_within_bound_spec (count : Std.U64) (seen_len max_objects : Std.Usize) :
    tree_child_count_within_bound count seen_len max_objects =
      ok (decide (seen_len.val ≤ max_objects.val ∧ count.val ≤ max_objects.val - seen_len.val)) := by
  unfold tree_child_count_within_bound
  by_cases hle : seen_len ≤ max_objects
  · have hleV : seen_len.val ≤ max_objects.val := by simpa [UScalar.le_equiv] using hle
    simp only [hle, ↓reduceIte, hleV, true_and]
    obtain ⟨diff, hdiff, hdiffV⟩ := wp_spec_to_exists (Usize.sub_spec (x := max_objects) (y := seen_len) (by scalar_tac))
    rw [hdiff, bind_ok]
    simp only [lift, bind_ok]
    congr 1
    rw [decide_eq_decide, UScalar.le_equiv, cast_u64_val, hdiffV.1]
  · have hleV : ¬ seen_len.val ≤ max_objects.val := fun h => hle ((UScalar.le_equiv _ _).2 h)
    simp [hle, hleV]

theorem tree_admit_object_spec (seen_len : Std.Usize) (fresh : Bool) (max_objects : Std.Usize) :
    tree_admit_object seen_len fresh max_objects =
      ok (decide (seen_len.val < max_objects.val) && fresh) := by
  unfold tree_admit_object
  by_cases hlt : seen_len < max_objects
  · have hltV : seen_len.val < max_objects.val := by simpa [UScalar.lt_equiv] using hlt
    simp [hlt, hltV]
  · have hltV : ¬ seen_len.val < max_objects.val := fun h => hlt ((UScalar.lt_equiv _ _).2 h)
    simp [hlt, hltV]

theorem tree_add_bytes_spec (used add max_bytes : Std.Usize) :
    ∃ r : Option Std.Usize,
      tree_add_bytes used add max_bytes = ok r ∧
      (r.isSome = decide (used.val + add.val ≤ max_bytes.val)) ∧
      (∀ next, r = some next → next.val = used.val + add.val) := by
  have hmb := usize_val_le_max max_bytes
  have hchk := Usize.checked_add_bv_spec used add
  unfold tree_add_bytes
  simp only [lift, bind_ok]
  cases hadd : used.checked_add add with
  | none =>
    rw [hadd] at hchk
    refine ⟨none, rfl, ?_, fun _ h => by cases h⟩
    symm; exact decide_eq_false (by omega)
  | some next =>
    rw [hadd] at hchk
    have hnv : next.val = used.val + add.val := hchk.2.1
    by_cases hle : next ≤ max_bytes
    · have hleV : used.val + add.val ≤ max_bytes.val := by
        rw [← hnv]; exact (UScalar.le_equiv _ _).1 hle
      simp only [hle, ↓reduceIte]
      exact ⟨some next, rfl, by simp [hleV], fun _ h => by cases h; exact hnv⟩
    · have hleV : ¬ used.val + add.val ≤ max_bytes.val := by
        rw [← hnv]; exact fun h => hle ((UScalar.le_equiv _ _).2 h)
      simp only [hle, ↓reduceIte]
      exact ⟨none, rfl, by simp [hleV], fun _ h => by cases h⟩

/-! ## Shared collective-stage building blocks -/

/-- One `agree_phase` collective (`phase_word`, `MPI_Allreduce(MIN)`, `phase_passed`). -/
def agreePhaseStage (sem : MpiSemantics k) (r : Fin k) (flags : Fin k → Bool)
    (onFail : (∃ s, flags s = false) → Prop)
    (onPass : (∀ s, flags s = true) → Prop) : Prop :=
  ∃ w : Fin k → Std.I32,
    (∀ s, phase_word (flags s) = ok (w s)) ∧
    ∀ red : Std.I32,
      [red.val] = sem.allreduceMin (fun s => [(w s).val]) r →
      ∃ passed, phase_passed red = ok passed ∧
        (passed = false → ∃ h : ∃ s, flags s = false, onFail h) ∧
        (passed = true → ∃ h : ∀ s, flags s = true, onPass h)

private theorem agreePhaseStage_holds (sem : MpiSemantics k) (r : Fin k) (flags : Fin k → Bool)
    {onFail : (∃ s, flags s = false) → Prop} {onPass : (∀ s, flags s = true) → Prop}
    (hF : ∀ h, onFail h) (hT : ∀ h, onPass h) :
    agreePhaseStage sem r flags onFail onPass := by
  obtain ⟨w, hw, hst⟩ := phase_final sem flags r
  refine ⟨w, hw, fun red hred => ?_⟩
  refine ⟨Agreement.phase flags, hst red hred, ?_, ?_⟩
  · intro hf
    have hex : ∃ s, flags s = false := by
      by_contra hall
      have ht : ∀ s, flags s = true := fun s =>
        Bool.eq_true_of_not_eq_false fun h => hall ⟨s, h⟩
      have hp : Agreement.phase flags = true := by
        unfold Agreement.phase
        rw [PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff]
        intro s _; exact ht s
      rw [hp] at hf; cases hf
    exact ⟨hex, hF hex⟩
  · intro ht
    have hall : ∀ s, flags s = true := by
      unfold Agreement.phase at ht
      rw [PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff] at ht
      intro s; exact ht s (mem_univ s)
    exact ⟨hall, hT hall⟩

/-- One `close_agreed` / `close_group` collective (`phase_word`, `MPI_Allreduce(MIN)`,
`MPI_Allreduce(MAX)`, `collective_state_flags`), aborting on `!allOk` and continuing on `allOk`. -/
def closeGroupStage (sem : MpiSemantics k) (r : Fin k) (closeOk : Fin k → Bool)
    (onAbort : (∃ s, closeOk s = false) → Prop)
    (onOk : (∀ s, closeOk s = true) → Prop) : Prop :=
  ∃ w : Fin k → Std.I32,
    (∀ s, phase_word (closeOk s) = ok (w s)) ∧
    ∀ minW maxW : Std.I32,
      [minW.val] = sem.allreduceMin (fun s => [(w s).val]) r →
      [maxW.val] = sem.allreduceMax (fun s => [(w s).val]) r →
      ∃ allOk mixed,
        collective_state_flags minW maxW = ok (allOk, mixed) ∧
        (allOk = false → ∃ h : ∃ s, closeOk s = false, onAbort h) ∧
        (allOk = true → ∃ h : ∀ s, closeOk s = true, onOk h)

private theorem closeGroupStage_holds (sem : MpiSemantics k) (r : Fin k) (closeOk : Fin k → Bool)
    {onAbort : (∃ s, closeOk s = false) → Prop} {onOk : (∀ s, closeOk s = true) → Prop}
    (hA : ∀ h, onAbort h) (hO : ∀ h, onOk h) :
    closeGroupStage sem r closeOk onAbort onOk := by
  obtain ⟨w, hw, hst⟩ := anyOk_final sem closeOk r
  refine ⟨w, hw, fun minW maxW hmin hmax => ?_⟩
  obtain ⟨allOk, mixed, hfl, hall, _, _⟩ := hst minW maxW hmin hmax
  refine ⟨allOk, mixed, hfl, ?_, ?_⟩
  · intro hf
    have hex : ∃ s, closeOk s = false := by
      by_contra hno
      have ht : ∀ s, closeOk s = true := fun s =>
        Bool.eq_true_of_not_eq_false fun h => hno ⟨s, h⟩
      have ha : allOk = true := by
        rw [hall, PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff]
        intro s _; exact ht s
      rw [ha] at hf; cases hf
    exact ⟨hex, hA hex⟩
  · intro ht
    have hallT : ∀ s, closeOk s = true := by
      rw [hall, PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff] at ht
      intro s; exact ht s (mem_univ s)
    exact ⟨hallT, hO hallT⟩

/-- Sequential `close_optional` loop (`hdf5_io.rs::close_hdf5_resources`): closes each slot in order
via `close_agreed` (`collective_state`), stopping immediately at the first abort without touching
remaining slots. No aggregate MIN/MAX is fabricated across slots. -/
def closeResourcesStage (sem : MpiSemantics k) (r : Fin k)
    (onAbort : Prop) (onOk : Prop) : List (Fin k → Bool) → Prop
  | [] => onOk
  | slotOk :: rest =>
      closeGroupStage sem r slotOk (fun _ => onAbort)
        (fun _ => closeResourcesStage sem r onAbort onOk rest)

private theorem closeResourcesStage_holds (sem : MpiSemantics k) (r : Fin k)
    {onAbort onOk : Prop} (slots : List (Fin k → Bool))
    (hA : (∃ f ∈ slots, ∃ s, f s = false) → onAbort)
    (hO : (∀ f ∈ slots, ∀ s, f s = true) → onOk) :
    closeResourcesStage sem r onAbort onOk slots := by
  induction slots with
  | nil => exact hO (fun _ hf => by cases hf)
  | cons slotOk rest ih =>
    unfold closeResourcesStage
    apply closeGroupStage_holds sem r slotOk
    · intro hex; exact hA ⟨slotOk, List.mem_cons_self .., hex⟩
    · intro hall
      exact ih
        (fun ⟨f, hf, hex⟩ => hA ⟨f, List.mem_cons_of_mem _ hf, hex⟩)
        (fun hrest => hO fun f hf => by
          rcases List.mem_cons.mp hf with rfl | hmem
          · exact hall
          · exact hrest f hmem)

/-- One `agree_session_descriptor` stage (`hdf5_io.rs:2599-2610`), backed directly by
`AgreementEntryRefinement.agreeSessionKey_final` (`session_descriptor_within_bound`, `phase_word`,
`phase_passed`, `values_equal_u64`, `agreement_chunk_count`, `agreement_chunk_bounds`,
`bytes_equal_u8`). -/
def agreeSessionDescStage (sem : MpiSemantics k) (r : Fin k) (bytes : Fin k → Slice Std.U8)
    (onFail : Prop) (onAgree : (∀ s, toBytes (bytes s) = toBytes (bytes r)) → Prop) : Prop :=
  ∃ (within : Fin k → Bool) (wWithin : Fin k → Std.I32),
    (∀ s, session_descriptor_within_bound (bytes s).len = ok (within s) ∧
      phase_word (within s) = ok (wWithin s)) ∧
    ∀ redWithin : Std.I32,
      [redWithin.val] = sem.allreduceMin (fun s => [(wWithin s).val]) r →
      ∃ allWithin, phase_passed redWithin = ok allWithin ∧
        if !allWithin then onFail
        else
          ∀ lenSlice : Fin k → Slice Std.U64,
            (∀ s, wireU64 (lenSlice s) = [((bytes s).length : ℤ)]) →
            ∀ minLen maxLen : Slice Std.U64,
              wireU64 minLen = sem.allreduceMin (fun s => wireU64 (lenSlice s)) r →
              wireU64 maxLen = sem.allreduceMax (fun s => wireU64 (lenSlice s)) r →
              ∃ lenEq, values_equal_u64 minLen maxLen = ok lenEq ∧
                if !lenEq then onFail
                else
                  (∀ s, (bytes s).length = (bytes r).length) ∧
                  ∃ count, agreement_chunk_count (bytes r).len = ok count ∧
                    count.val = ((bytes r).length + 511) / 512 ∧
                    (∀ c : Std.Usize, c.val < count.val →
                      (∀ j < c.val, chunkAgrees (fun s => toBytes (bytes s)) (bytes r).length j) →
                      ∃ start stop, agreement_chunk_bounds (bytes r).len c = ok (start, stop) ∧
                        start.val = c.val * 512 ∧
                        stop.val = start.val + min 512 ((bytes r).length - start.val) ∧
                        stop.val ≤ (bytes r).length ∧
                        ∀ chunk : Fin k → Slice Std.U8,
                          (∀ s, toBytes (chunk s) =
                            ((toBytes (bytes s)).drop start.val).take (stop.val - start.val)) →
                          ∀ minBuf maxBuf : Slice Std.U8,
                            wireU8 minBuf = sem.allreduceMin (fun s => wireU8 (chunk s)) r →
                            wireU8 maxBuf = sem.allreduceMax (fun s => wireU8 (chunk s)) r →
                            ∃ eq, bytes_equal_u8 minBuf maxBuf = ok eq ∧
                              (eq = true ↔ chunkAgrees (fun s => toBytes (bytes s)) (bytes r).length c.val) ∧
                              (eq = false → onFail)) ∧
                    ((∀ c < count.val, chunkAgrees (fun s => toBytes (bytes s)) (bytes r).length c) →
                      ∃ h : ∀ s, toBytes (bytes s) = toBytes (bytes r), onAgree h)

private lemma bytes_eq_of_all_chunks_agree (bytes : Fin k → Slice Std.U8) (r : Fin k)
    (hlen : ∀ s, (bytes s).length = (bytes r).length)
    (hchunks : ∀ c < ((bytes r).length + 511) / 512,
      chunkAgrees (fun s => toBytes (bytes s)) (bytes r).length c) :
    ∀ s, toBytes (bytes s) = toBytes (bytes r) := by
  intro s
  apply List.ext_getElem
  · rw [toBytes_length, toBytes_length, hlen s]
  · intro i hi1 hi2
    have hiLen : i < (bytes r).length := by rwa [toBytes_length] at hi2
    let c := i / 512
    let j := i % 512
    have hc : c < ((bytes r).length + 511) / 512 := by omega
    have hj : j < min 512 ((bytes r).length - c * 512) := by omega
    have hag := hchunks c hc j hj
    have hidx : c * 512 + j = i := by omega
    rw [hidx] at hag
    have hle1 : (univ.inf' univ_nonempty fun q => ((toBytes (bytes q)).getD i 0).toNat) ≤
        ((toBytes (bytes s)).getD i 0).toNat :=
      Finset.inf'_le (fun q => ((toBytes (bytes q)).getD i 0).toNat) (mem_univ s)
    have hge1 : ((toBytes (bytes s)).getD i 0).toNat ≤
        (univ.sup' univ_nonempty fun q => ((toBytes (bytes q)).getD i 0).toNat) :=
      Finset.le_sup' (fun q => ((toBytes (bytes q)).getD i 0).toNat) (mem_univ s)
    have hle2 : (univ.inf' univ_nonempty fun q => ((toBytes (bytes q)).getD i 0).toNat) ≤
        ((toBytes (bytes r)).getD i 0).toNat :=
      Finset.inf'_le (fun q => ((toBytes (bytes q)).getD i 0).toNat) (mem_univ r)
    have hge2 : ((toBytes (bytes r)).getD i 0).toNat ≤
        (univ.sup' univ_nonempty fun q => ((toBytes (bytes q)).getD i 0).toNat) :=
      Finset.le_sup' (fun q => ((toBytes (bytes q)).getD i 0).toNat) (mem_univ r)
    have hag' : (univ.inf' univ_nonempty fun q => ((toBytes (bytes q)).getD i 0).toNat) =
        (univ.sup' univ_nonempty fun q => ((toBytes (bytes q)).getD i 0).toNat) := hag
    have hnatEq : ((toBytes (bytes s)).getD i 0).toNat = ((toBytes (bytes r)).getD i 0).toNat := by
      omega
    have hgetS : (toBytes (bytes s)).getD i 0 = (toBytes (bytes s))[i]'hi1 := by
      simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi1]
    have hgetR : (toBytes (bytes r)).getD i 0 = (toBytes (bytes r))[i]'hi2 := by
      simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi2]
    rw [hgetS, hgetR] at hnatEq
    exact UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq hnatEq)

private theorem agreeSessionDescStage_holds (sem : MpiSemantics k) (r : Fin k)
    (bytes : Fin k → Slice Std.U8)
    {onFail : Prop} {onAgree : (∀ s, toBytes (bytes s) = toBytes (bytes r)) → Prop}
    (hF : onFail) (hA : ∀ h, onAgree h) :
    agreeSessionDescStage sem r bytes onFail onAgree := by
  obtain ⟨within, wWithin, hwk, hst⟩ := agreeSessionKey_final sem bytes r
  refine ⟨within, wWithin, hwk, fun redW hredW => ?_⟩
  obtain ⟨allW, hallW, hbr⟩ := hst redW hredW
  refine ⟨allW, hallW, ?_⟩
  cases hAW : allW
  · simp only [Bool.not_false, ↓reduceIte]; exact hF
  · simp only [hAW, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hbr ⊢
    intro lenSlice hlenSlice minLen maxLen hminL hmaxL
    obtain ⟨lenEq, hle, hleBr⟩ := hbr lenSlice hlenSlice minLen maxLen hminL hmaxL
    refine ⟨lenEq, hle, ?_⟩
    cases hLE : lenEq
    · simp only [Bool.not_false, ↓reduceIte]; exact hF
    · simp only [hLE, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hleBr ⊢
      obtain ⟨hsame, count, hcnt, hcntVal, hchunks, _⟩ := hleBr
      refine ⟨hsame, count, hcnt, hcntVal, ?_, ?_⟩
      · intro c hc hprev
        obtain ⟨start, stop, hbd, hst', hsp', hspLe, hstep⟩ := hchunks c hc hprev
        refine ⟨start, stop, hbd, hst', hsp', hspLe, fun chunk hch minB maxB hminB hmaxB => ?_⟩
        obtain ⟨eq, heq, heqIff, _⟩ := hstep chunk hch minB maxB hminB hmaxB
        exact ⟨eq, heq, heqIff, fun _ => hF⟩
      · intro hallCh
        have heqBytes := bytes_eq_of_all_chunks_agree bytes r hsame (by rw [← hcntVal]; exact hallCh)
        exact ⟨heqBytes, hA heqBytes⟩

/-- One `agree_bytes` stage (`mpi_io.rs::agree_bytes`: length `values_equal_u64` + 512-byte chunk
`agreement_chunk_count` / `agreement_chunk_bounds` / `bytes_equal_u8`), backed by
`AgreementProtocolRefinement.contentEqual_final` and `valuesEqual_final`. -/
def agreeBytesStage (sem : MpiSemantics k) (r : Fin k) (bytes : Fin k → Slice Std.U8)
    (onFail : Prop) (onAgree : (∀ s, toBytes (bytes s) = toBytes (bytes r)) → Prop) : Prop :=
  ∀ lenSlice : Fin k → Slice Std.U64,
    (∀ s, wireU64 (lenSlice s) = [((bytes s).length : ℤ)]) →
    ∀ minLen maxLen : Slice Std.U64,
      wireU64 minLen = sem.allreduceMin (fun s => wireU64 (lenSlice s)) r →
      wireU64 maxLen = sem.allreduceMax (fun s => wireU64 (lenSlice s)) r →
      ∃ lenEq, values_equal_u64 minLen maxLen = ok lenEq ∧
        if !lenEq then onFail
        else
          (∀ s, (bytes s).length = (bytes r).length) ∧
          ∃ count, agreement_chunk_count (bytes r).len = ok count ∧
            count.val = ((bytes r).length + 511) / 512 ∧
            (∀ c : Std.Usize, c.val < count.val →
              (∀ j < c.val, chunkAgrees (fun s => toBytes (bytes s)) (bytes r).length j) →
              ∃ start stop, agreement_chunk_bounds (bytes r).len c = ok (start, stop) ∧
                start.val = c.val * 512 ∧
                stop.val = start.val + min 512 ((bytes r).length - start.val) ∧
                stop.val ≤ (bytes r).length ∧
                ∀ chunk : Fin k → Slice Std.U8,
                  (∀ s, toBytes (chunk s) =
                    ((toBytes (bytes s)).drop start.val).take (stop.val - start.val)) →
                  ∀ minBuf maxBuf : Slice Std.U8,
                    wireU8 minBuf = sem.allreduceMin (fun s => wireU8 (chunk s)) r →
                    wireU8 maxBuf = sem.allreduceMax (fun s => wireU8 (chunk s)) r →
                    ∃ eq, bytes_equal_u8 minBuf maxBuf = ok eq ∧
                      (eq = true → chunkAgrees (fun s => toBytes (bytes s)) (bytes r).length c.val) ∧
                      (eq = false → onFail)) ∧
            ((∀ c < count.val, chunkAgrees (fun s => toBytes (bytes s)) (bytes r).length c) →
              ∃ h : ∀ s, toBytes (bytes s) = toBytes (bytes r), onAgree h)

private lemma wireU64_len (s : Slice Std.U64) : (wireU64 s).length = s.length := by
  simp [wireU64, Slice.length]

private lemma wireU64_get0 (s : Slice Std.U64) :
    (wireU64 s).getD 0 0 = (((s.val[0]!).val : ℕ) : ℤ) := by
  unfold wireU64
  cases h : s.val with
  | nil => simp
  | cons x xs => simp

private theorem agreeBytesStage_holds (sem : MpiSemantics k) (r : Fin k)
    (bytes : Fin k → Slice Std.U8)
    {onFail : Prop} {onAgree : (∀ s, toBytes (bytes s) = toBytes (bytes r)) → Prop}
    (hF : onFail) (hA : ∀ h, onAgree h) :
    agreeBytesStage sem r bytes onFail onAgree := by
  intro lenSlice hlenSlice minLen maxLen hminL hmaxL
  have hlen1 : ∀ s, (lenSlice s).length = 1 := fun s => by
    have := congrArg List.length (hlenSlice s)
    rwa [wireU64_len] at this
  have hveq := valuesEqual_final (K := 1) sem lenSlice hlen1 r minLen maxLen hminL hmaxL
  refine ⟨_, hveq, ?_⟩
  by_cases hle : Agreement.valuesEqual (fun s (i : Fin 1) => ((lenSlice s).val[i.val]!).val)
  · simp only [hle, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    have hsame : ∀ s, (bytes s).length = (bytes r).length := by
      intro s
      have hsr := congrFun ((Agreement.valuesEqual_iff _).mp hle s r) 0
      have hls := congrArg (fun l => l.getD 0 0) (hlenSlice s)
      have hlr := congrArg (fun l => l.getD 0 0) (hlenSlice r)
      rw [wireU64_get0] at hls hlr
      have hs0 : ((lenSlice s).val[0]!).val = (bytes s).length := Int.ofNat.inj hls
      have hr0 : ((lenSlice r).val[0]!).val = (bytes r).length := Int.ofNat.inj hlr
      rw [← hs0, ← hr0]; exact hsr
    obtain ⟨count, hcnt, hcntVal, hchunks, _⟩ :=
      contentEqual_final sem (bytes r).len bytes (fun s => by rw [hsame s, Slice.len_val]) r
    refine ⟨hsame, count, hcnt, by simpa [Slice.len_val] using hcntVal, ?_, ?_⟩
    · intro c hc hprev
      obtain ⟨start, stop, hbd, hst', hsp', hspLe, hstep⟩ :=
        hchunks c hc (by simpa [Slice.len_val] using hprev)
      refine ⟨start, stop, hbd, hst', by simpa [Slice.len_val] using hsp',
        by simpa [Slice.len_val] using hspLe, fun chunk hch minB maxB hminB hmaxB => ?_⟩
      obtain ⟨eq, heq, heqIff, _⟩ := hstep chunk hch minB maxB hminB hmaxB
      exact ⟨eq, heq, by simpa [Slice.len_val] using heqIff, fun _ => hF⟩
    · intro hallCh
      have heqBytes := bytes_eq_of_all_chunks_agree bytes r hsame
        (by rw [← show count.val = ((bytes r).length + 511) / 512 by simpa [Slice.len_val] using hcntVal]; exact hallCh)
      exact ⟨heqBytes, hA heqBytes⟩
  · simp only [hle, decide_false, Bool.not_false, ↓reduceIte]; exact hF

/-- One `read_group_link_count` stage (`hdf5_io.rs:2664-2680`):
1. `agreed_step_query` on native `group_link_count` producing a **native `Std.U64`** per rank
   (never pre-narrowed to `usize`, so e.g. `2^32` on 32-bit reaches `tree_child_count_within_bound`);
2. `agree_session_descriptor` on `count.to_le_bytes()`;
3. `tree_child_count_within_bound(count, seenLen, maxObjects)` + `agree_phase`. -/
def readGroupLinkCountStage (sem : MpiSemantics k) (r : Fin k)
    (maxObjects seenLen : Std.Usize) (onFail : Prop)
    (onOk : (count : Std.U64) → seenLen.val ≤ maxObjects.val →
      count.val ≤ maxObjects.val - seenLen.val → Prop) : Prop :=
  ∀ (countRes : Fin k → Option Std.U64),
    agreePhaseStage sem r (fun s => (countRes s).isSome)
      (fun _ => onFail)
      (fun hSome =>
        let countU64 : Fin k → Std.U64 := fun s => (countRes s).get (hSome s)
        ∀ countBytes : Fin k → Slice Std.U8,
          (∀ s, toBytes (countBytes s) = (core.num.U64.to_le_bytes (countU64 s)).val.map (fun b => UInt8.ofNat b.val)) →
          agreeSessionDescStage sem r countBytes (onFail)
            (fun _ =>
              ∃ within : Bool,
                tree_child_count_within_bound (countU64 r) seenLen maxObjects = ok within ∧
                agreePhaseStage sem r (fun _ => within)
                  (fun _ => onFail)
                  (fun _ =>
                    ∃ hle1 : seenLen.val ≤ maxObjects.val,
                    ∃ hle2 : (countU64 r).val ≤ maxObjects.val - seenLen.val,
                      onOk (countU64 r) hle1 hle2)))

private theorem readGroupLinkCountStage_holds (sem : MpiSemantics k) (r : Fin k)
    (maxObjects seenLen : Std.Usize) {onFail : Prop}
    {onOk : (count : Std.U64) → seenLen.val ≤ maxObjects.val →
      count.val ≤ maxObjects.val - seenLen.val → Prop}
    (hF : onFail) (hO : ∀ count h1 h2, onOk count h1 h2) :
    readGroupLinkCountStage sem r maxObjects seenLen onFail onOk := by
  intro countRes
  apply agreePhaseStage_holds sem r (fun s => (countRes s).isSome)
  · intro _; exact hF
  · intro hSome
    dsimp only
    intro countBytes _
    apply agreeSessionDescStage_holds sem r countBytes hF
    intro _
    let c := (countRes r).get (hSome r)
    refine ⟨decide (seenLen.val ≤ maxObjects.val ∧ c.val ≤ maxObjects.val - seenLen.val),
      tree_child_count_within_bound_spec c seenLen maxObjects, ?_⟩
    apply agreePhaseStage_holds sem r _ (fun _ => hF)
    intro hWithin
    have hw := of_decide_eq_true (hWithin r)
    exact ⟨hw.1, hw.2, hO c hw.1 hw.2⟩

/-! ## 1. `Hdf5TreeWalk.acquire` (`hdf5_io.rs::collective_handle_phase`) -/

/-- **`Hdf5TreeWalk.acquire`** (`hdf5_io.rs::collective_handle_phase`):
- if any rank aborts inside the native HDF5 wrapper (`Handle.wrapperAbort`), the process aborts
  before `collective_handle_phase` runs (`acquire handles = .aborted`);
- otherwise every rank reaches `collective_handle_phase` with `local_ok s = (handles s == .opened)`,
  runs `collective_state` (`phase_word`, `MPI_Allreduce(MIN)`, `MPI_Allreduce(MAX)`,
  `collective_state_flags`), and maps `mixed => abort_unrecoverable (.aborted)`, `!allOk => Err (.err)`,
  `allOk => Ok (.ok ())`. -/
theorem acquire_final (sem : MpiSemantics k) (handles : Fin k → Handle) (r : Fin k) :
    ((∃ s, handles s = .wrapperAbort) → Hdf5TreeWalk.acquire handles = .aborted) ∧
    ((∀ s, handles s ≠ .wrapperAbort) →
      ∃ word : Fin k → Std.I32,
        (∀ s, phase_word (handles s == .opened) = ok (word s)) ∧
        ∀ minW maxW : Std.I32,
          [minW.val] = sem.allreduceMin (fun s => [(word s).val]) r →
          [maxW.val] = sem.allreduceMax (fun s => [(word s).val]) r →
          ∃ allOk mixed,
            collective_state_flags minW maxW = ok (allOk, mixed) ∧
            Hdf5TreeWalk.acquire handles =
              if mixed then .aborted else if !allOk then .err else .ok ()) := by
  refine ⟨?_, ?_⟩
  · rintro ⟨s, hs⟩
    unfold Hdf5TreeWalk.acquire
    have h1 : ¬ ∀ q, handles q = .opened := fun h => by rw [h s] at hs; cases hs
    have h2 : ¬ ∀ q, handles q = .failed := fun h => by rw [h s] at hs; cases hs
    simp [h1, h2]
  · intro hnoAbort
    obtain ⟨word, hword, hst⟩ := anyOk_final sem (fun s => handles s == .opened) r
    refine ⟨word, hword, fun minW maxW hmin hmax => ?_⟩
    obtain ⟨allOk, mixed, hfl, hall, hmix, hany⟩ := hst minW maxW hmin hmax
    refine ⟨allOk, mixed, hfl, ?_⟩
    have hallIff : allOk = true ↔ ∀ s, handles s = .opened := by
      rw [hall, PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff]
      simp [beq_iff_eq]
    have hanyIff : IoFormat.anyOk (fun s => handles s == .opened) = true ↔
        ∃ s, handles s = .opened := by
      rw [IoFormat.anyOk_iff]; simp [beq_iff_eq]
    unfold Hdf5TreeWalk.acquire
    cases hallB : allOk
    · cases hmixB : mixed
      · have hnoOpen : ∀ s, handles s ≠ .opened := by
          intro s hs
          have ha : IoFormat.anyOk (fun s => handles s == .opened) = true := hanyIff.mpr ⟨s, hs⟩
          rw [hany, hallB, hmixB] at ha; cases ha
        have hallFail : ∀ s, handles s = .failed := by
          intro s
          cases hs : handles s with
          | failed => rfl
          | opened => exact absurd hs (hnoOpen s)
          | wrapperAbort => exact absurd hs (hnoAbort s)
        simp [hallFail]
      · have hnotAllOpen : ¬ ∀ s, handles s = .opened := fun h => by
          have := hallIff.mpr h; rw [hallB] at this; cases this
        have hexOpen : ∃ s, handles s = .opened := by
          have ha : IoFormat.anyOk (fun s => handles s == .opened) = true := by
            rw [hany, hallB, hmixB]; rfl
          exact hanyIff.mp ha
        have hnotAllFail : ¬ ∀ s, handles s = .failed := fun h => by
          obtain ⟨s, hs⟩ := hexOpen; rw [h s] at hs; cases hs
        simp [hnotAllOpen, hnotAllFail]
    · have hmixF : mixed = false := by rw [hmix, hallB]; simp
      have hallOpen : ∀ s, handles s = .opened := hallIff.mp hallB
      simp [hmixF, hallOpen]

/-! ## 2. `Hdf5TreeWalk.readLeafMetadata` (`hdf5_io.rs::read_leaf_metadata`) -/

/-- The two `LeafCatalogKind` modes in `hdf5_io.rs:2140`. -/
inductive LeafCatalogKind where
  | parallel
  | session
  deriving DecidableEq

/-- The three `LeafName` modes in `hdf5_io.rs:2201`. -/
inductive LeafNameMode where
  | none
  | path
  | hexLink
  deriving DecidableEq

/-- Outcomes of the staged leaf model, before projection to the public Rust result. -/
inductive LeafReadOutcome where
  | ok (md : Metadata) (rec : Rec)
  | err
  | unsupportedScalar (code : ℕ)
  | allocationFailed (requested : ℕ)
  | native (op : String)
  | aborted
  deriving DecidableEq

/-- Projection from a concrete `LeafReadOutcome` to the session tree-walk `Hdf5TreeWalk.Result Rec`. -/
def LeafReadOutcome.toTreeResult : LeafReadOutcome → Hdf5TreeWalk.Result Rec
  | .ok _ r => .ok r
  | .aborted => .aborted
  | .err | .unsupportedScalar _ | .allocationFailed _ | .native _ => .err

/-- Translate a `ParallelReadOutcome` returned by a single attribute read in `read_agreed_attr_phase`
into a `LeafReadOutcome` (preserving `.aborted` from handle cleanup, `.native`, and `.allocationFailed`). -/
def leafOutcomeOfAttr : ParallelReadOutcome → LeafReadOutcome
  | .aborted => .aborted
  | .native op => .native op
  | .allocationFailed => .allocationFailed 0
  | .collectivePrecondition | .check _ => .err

private def castUsizeOfLe1024 (x : Std.U64) (hx : x.val ≤ 1024) : Std.Usize :=
  UScalar.ofNatCore x.val (by
    have hU := usize_max_ge
    have hlt : Usize.max < 2 ^ System.Platform.numBits := by
      rw [usize_max_eq]; exact Nat.sub_lt (Nat.two_pow_pos _) (by decide)
    change x.val < 2 ^ System.Platform.numBits; omega)

private lemma castUsizeOfLe1024_val (x : Std.U64) (hx : x.val ≤ 1024) :
    (castUsizeOfLe1024 x hx).val = x.val := rfl

private def isSupportedStatus : StoredScalarStatus → Bool
  | .Supported => true
  | _ => false

private def isRetiredStatus : StoredScalarStatus → Bool
  | .Retired => true
  | _ => false

private def isCompleteCommit : SchemaKernel.CommitStateKernel → Bool
  | .Complete => true
  | _ => false

private lemma ok_inj {α : Type} {a b : α} (h : ok a = ok b) : a = b :=
  Result.ok.injEq.mp h

private lemma scalar_status_is_supported_iff (typ width : Std.U64)
    (sw rw : Option Std.Usize) (st : StoredScalarStatus)
    (hsw : ScalarCodeKernel.scalar_width typ = ok sw)
    (hrw : FormatKernel.retired_scalar_width typ = ok rw)
    (hst : scalar_status (ScalarStatusRefinement.widthU64 sw) (ScalarStatusRefinement.widthU64 rw) width false = ok st) :
    isSupportedStatus st = true ↔ IoFormat.scalarStatusImpl .parallelHdf5 typ.val width.val = .supported := by
  obtain ⟨sw', rw', st', hsw', hrw', hst', hspec⟩ :=
    ScalarStatusRefinement.scalarStatusImpl_parallelHdf5_final typ width
  have heq1 : sw = sw' := ok_inj (hsw.symm.trans hsw')
  have heq2 : rw = rw' := ok_inj (hrw.symm.trans hrw')
  subst heq1; subst heq2
  have heq3 : st = st' := ok_inj (hst.symm.trans hst')
  subst heq3
  rw [← hspec]
  cases st <;> simp [isSupportedStatus, ScalarStatusRefinement.statusOfKernel]

private lemma validLeafMetadata_of_catalog_checks
    {ver commit typ width : Std.U64} {global extra grid perm : Slice Std.U64}
    {extraAttr : Bool} {actualShape : List ℕ} {typeMatches : Bool} {val : ℕ}
    (hver : ver.val = 4)
    (hcomm : commit.val = 0x434f_4d4d_4954_5445)
    (hscalar : IoFormat.scalarStatusImpl .parallelHdf5 typ.val width.val = .supported)
    (hcomb : global.length + extra.length ≤ 1024)
    (hexAttr : extraAttr = !(extra.val.map (·.val)).isEmpty)
    (hbf : ∃ e, ZeroFirstCheckedProductSpec U64.max ((global.val ++ extra.val).map (·.val)) (some e) ∧
      e * width.val ≤ U64.max)
    (hvs : global.val ≠ [] ∧ ∃ n, ZeroFirstCheckedProductSpec U64.max (global.val.map (·.val)) (some n))
    (hgrid : grid.val ≠ [] ∧ grid.length ≤ global.length ∧
      (∀ v ∈ grid.val.map (·.val), 0 < v) ∧
      ZeroFirstCheckedProductSpec U64.max (grid.val.map (·.val)) (some (grid.val.map (·.val)).prod))
    (hperm : IoFormat.isPermutationImpl global.length (perm.val.map (·.val)) = true)
    (hnat : actualShape = ((global.val.map (·.val)) ++ (extra.val.map (·.val))).reverse)
    (htm : typeMatches = true) :
    ValidLeafMetadata
      ⟨ver.val, decide (commit.val = 0x434f_4d4d_4954_5445), typ.val, width.val,
        global.val.map (·.val), extra.val.map (·.val), extraAttr,
        grid.val.map (·.val), perm.val.map (·.val), actualShape, typeMatches, val⟩ := by
  have hU64 : U64.max = 2 ^ 64 - 1 := by simp [U64.max, U64.numBits]
  have hglobProd : (global.val.map (·.val)).prod < 2 ^ 64 := by
    obtain ⟨n, hn⟩ := hvs.2
    unfold ZeroFirstCheckedProductSpec at hn
    split_ifs at hn with h0 hle
    · rw [List.prod_eq_zero h0]; decide
    · omega
  have hallProd : ((global.val.map (·.val)) ++ (extra.val.map (·.val))).prod * width.val < 2 ^ 64 := by
    obtain ⟨e, heSpec, heLe⟩ := hbf
    have hmap : (global.val ++ extra.val).map (·.val) =
        (global.val.map (·.val)) ++ (extra.val.map (·.val)) := List.map_append
    rw [hmap] at heSpec
    unfold ZeroFirstCheckedProductSpec at heSpec
    split_ifs at heSpec with h0 hle
    · rw [List.prod_eq_zero h0]; simp
    · have heEq : e = ((global.val.map (·.val)) ++ (extra.val.map (·.val))).prod := Option.some.inj heSpec
      rw [← heEq]; omega
  have hgridProd : (grid.val.map (·.val)).prod < 2 ^ 64 := by
    have hg := hgrid.2.2.2
    unfold ZeroFirstCheckedProductSpec at hg
    split_ifs at hg with h0 hle
    · rw [List.prod_eq_zero h0]; decide
    · omega
  have h0notIn : 0 ∉ grid.val.map (·.val) := fun h0 => by
    have hlt := hgrid.2.2.1 0 h0; omega
  refine ⟨hver, by simp [hcomm], hscalar, ?_, ?_, hexAttr, hglobProd, hallProd,
    ?_, ?_, h0notIn, hgridProd, ?_, hnat, htm⟩
  · intro he; exact hvs.1 (List.map_eq_nil_iff.mp he)
  · simpa [Slice.length] using hcomb
  · intro he; exact hgrid.1 (List.map_eq_nil_iff.mp he)
  · simpa [Slice.length] using hgrid.2.1
  · simpa [Slice.length] using hperm

/-- After `H5Aread`, `metadata_gate` checks the actual last byte with MIN then MAX.
On failure the caller closes the attribute handles without popping a byte. On success it removes
exactly the final NUL before closing the handles and returning the name. -/
def originalNameTerminatorStage (sem : MpiSemantics k) (r : Fin k)
    (raw : Fin k → Slice Std.U8)
    (onMismatch : (∃ s, ((toBytes (raw s)).getLast? == some 0) = false) → Prop)
    (onName : (Fin k → List UInt8) → (∀ s, ((toBytes (raw s)).getLast? == some 0) = true) → Prop) : Prop :=
  closeGroupStage sem r (fun s => (toBytes (raw s)).getLast? == some 0)
    onMismatch (onName (fun s => (toBytes (raw s)).dropLast))

theorem originalNameTerminatorStage_holds (sem : MpiSemantics k) (r : Fin k)
    (raw : Fin k → Slice Std.U8) {onMismatch onName}
    (hMismatch : ∀ h, onMismatch h) (hName : ∀ h, onName (fun s => (toBytes (raw s)).dropLast) h) :
    originalNameTerminatorStage sem r raw onMismatch onName :=
  closeGroupStage_holds sem r _ hMismatch hName

private def hexNibble (byte : UInt8) : Option ℕ :=
  if 48 ≤ byte.toNat ∧ byte.toNat ≤ 57 then some (byte.toNat - 48)
  else if 97 ≤ byte.toNat ∧ byte.toNat ≤ 102 then some (byte.toNat - 97 + 10)
  else none

private def decodeHexLink : List UInt8 → List UInt8
  | hi :: lo :: rest =>
      UInt8.ofNat ((hexNibble hi).getD 0 * 16 + (hexNibble lo).getD 0) :: decodeHexLink rest
  | _ => []

/-- Staged `read_original_name` + 8d2 `valid_named_key_structure`/`valid_utf8` subprotocol used
when `LeafNameMode = .hexLink` (`hdf5_io.rs:1625-1692,2269-2299`). -/
def readHexLinkNameStage (sem : MpiSemantics k) (r : Fin k)
    (onFail : LeafReadOutcome → Prop) (onOk : Prop) : Prop :=
  ∀ links : Fin k → Slice Std.U8,
    let linkOk (s : Fin k) : Bool :=
      let bytes := toBytes (links s)
      decide (0 < bytes.length ∧ bytes.length % 2 = 0 ∧ bytes.length ≤ 2048) &&
        bytes.all (fun byte => (hexNibble byte).isSome)
    agreePhaseStage sem r linkOk (fun _ => onFail .err)
      (fun _ =>
        ∀ (decodedAllocOk : Fin k → Bool),
          agreePhaseStage sem r decodedAllocOk (fun _ => onFail .err)
            (fun _ =>
              ∀ attrOpen cAttr : Fin k → Bool,
                agreePhaseStage sem r attrOpen
                  (fun _ => closeAttrSlotsStage sem r (onFail .aborted) (onFail .err)
                    [localSlotCloseOk attrOpen cAttr])
                  (fun _ => ∀ typeOpen cType : Fin k → Bool,
                    agreePhaseStage sem r typeOpen
                      (fun _ => closeAttrSlotsStage sem r (onFail .aborted) (onFail .err)
                        [localSlotCloseOk typeOpen cType, cAttr])
                      (fun _ => ∀ spaceOpen cSpace : Fin k → Bool,
                        agreePhaseStage sem r spaceOpen
                          (fun _ => closeAttrSlotsStage sem r (onFail .aborted) (onFail .err)
                            [localSlotCloseOk spaceOpen cSpace, cType, cAttr])
                          (fun _ =>
                            let close (next : Prop) := closeAttrSlotsStage sem r (onFail .aborted) next [cSpace, cType, cAttr]
                            ∀ (shape : Fin k → Except Std.I32 (List Std.U64))
                              (size : Fin k → Except Std.I32 Std.Usize) (typeMatchesString : Fin k → Bool),
                              let origValid (s : Fin k) : Bool :=
                                (match shape s with | .ok [] => true | _ => false) &&
                                (match size s with | .ok n => decide (1 ≤ n.val ∧ n.val ≤ 1025) | _ => false) &&
                                typeMatchesString s
                              agreePhaseStage sem r origValid
                                (fun _ => close (onFail (match size r with
                                  | .error _ => .native "HDF5 name type"
                                  | .ok _ => .err)))
                                (fun _ => ∀ origAllocOk : Fin k → Bool,
                                  agreePhaseStage sem r origAllocOk (fun _ => close (onFail .err))
                                    (fun _ => ∀ read : Fin k → Except Std.I32 (Slice Std.U8),
                                      agreePhaseStage sem r (fun s => (read s).isOk)
                                        (fun _ => close (onFail (if (read r).isOk then .err else .native "H5Aread")))
                                        (fun _ =>
                                          ∀ raw : Fin k → Slice Std.U8,
                                            (∀ s, read s = .ok (raw s) ∧ size s = .ok (raw s).len) →
                                            originalNameTerminatorStage sem r raw
                                              (fun _ => close (onFail .err))
                                              (fun nameBytes _ => close
                                                (∀ original : Fin k → Slice Std.U8,
                                                  (∀ s, toBytes (original s) = nameBytes s) →
                                                  agreeBytesStage sem r original (onFail .err)
                                                    (fun _ =>
                                                      ∃ (validStruct validUtf8 : Fin k → Bool),
                                                        (∀ s, valid_named_key_structure (original s) = ok (validStruct s) ∧
                                                          (validStruct s = true → valid_utf8 (original s) = ok (validUtf8 s))) ∧
                                                        agreePhaseStage sem r
                                                          (fun s => validStruct s && validUtf8 s &&
                                                            decide (toBytes (original s) = decodeHexLink (toBytes (links s))))
                                                          (fun _ => onFail .err)
                                                          (fun _ => onOk))))))))))))

private theorem readHexLinkNameStage_holds (sem : MpiSemantics k) (r : Fin k)
    {onFail : LeafReadOutcome → Prop} {onOk : Prop}
    (hF : ∀ o, (∀ m rec, o ≠ .ok m rec) → onFail o) (hO : onOk) :
    readHexLinkNameStage sem r onFail onOk := by
  have hFErr : onFail .err := hF .err (fun _ _ h => by cases h)
  have hFAbort : onFail .aborted := hF .aborted (fun _ _ h => by cases h)
  intro links
  apply agreePhaseStage_holds sem r _ (fun _ => hFErr)
  intro _ decodedAllocOk
  apply agreePhaseStage_holds sem r decodedAllocOk (fun _ => hFErr)
  intro _ attrOpen cAttr
  apply agreePhaseStage_holds sem r attrOpen
    (fun _ => closeAttrSlotsStage_holds sem r hFAbort hFErr _)
  intro _ typeOpen cType
  apply agreePhaseStage_holds sem r typeOpen
    (fun _ => closeAttrSlotsStage_holds sem r hFAbort hFErr _)
  intro _ spaceOpen cSpace
  apply agreePhaseStage_holds sem r spaceOpen
    (fun _ => closeAttrSlotsStage_holds sem r hFAbort hFErr _)
  intro _
  dsimp only
  intro shape size typeMatchesString
  apply agreePhaseStage_holds sem r _
  · intro _
    apply closeAttrSlotsStage_holds sem r hFAbort
    cases size r with
    | ok _ => exact hFErr
    | error _ => exact hF (.native "HDF5 name type") (fun _ _ h => by cases h)
  intro _ origAllocOk
  apply agreePhaseStage_holds sem r origAllocOk
    (fun _ => closeAttrSlotsStage_holds sem r hFAbort hFErr _)
  intro _ read
  apply agreePhaseStage_holds sem r _
  · intro _
    apply closeAttrSlotsStage_holds sem r hFAbort
    cases read r with
    | ok _ => exact hFErr
    | error _ => exact hF (.native "H5Aread") (fun _ _ h => by cases h)
  intro _ raw _
  apply originalNameTerminatorStage_holds sem r raw
    (fun _ => closeAttrSlotsStage_holds sem r hFAbort hFErr _)
  intro _
  apply closeAttrSlotsStage_holds sem r hFAbort _ _
  intro original _
  apply agreeBytesStage_holds sem r original hFErr
  intro _
  have hex : ∀ s, ∃ vs vu,
      valid_named_key_structure (original s) = ok vs ∧
      (vs = true → valid_utf8 (original s) = ok vu) := by
    intro s
    obtain ⟨vs, hvs, _⟩ := MpiOptionsAndCatalogRefinement.valid_named_key_wrapper_refines_namedScan (original s)
    exact ⟨vs, _, hvs, fun _ => NamedRecordRefinement.valid_utf8_isUtf8 (original s)⟩
  choose vs vu hvs hvu using hex
  refine ⟨vs, vu, fun s => ⟨hvs s, hvu s⟩, ?_⟩
  exact agreePhaseStage_holds sem r _ (fun _ => hFErr) (fun _ => hO)

private def nativeShapeWire (shape : List Std.U64) : List UInt8 :=
  shape.flatMap fun axis => (core.num.U64.to_le_bytes axis).val.map (fun b => UInt8.ofNat b.val)

private def datatypeMatchWire (matched : Option Bool) : List UInt8 :=
  [if matched == some true then 1 else 0]

/-- Slots assigned by `store_local_handle`. A mixed open retains every successful
local handle, even when the leaf reader returns an error. -/
structure LeafOuterSlots (k : ℕ) where
  fileSpace : Fin k → Bool
  datatype : Fin k → Bool

private def LeafOuterSlots.empty : LeafOuterSlots k := ⟨fun _ => false, fun _ => false⟩

/-- `close_optional` does not call native code on absent slots, but it still agrees
success for those ranks. Each later slot is reached only after this one closes. -/
def closeLeafSlotsStage (sem : MpiSemantics k) (r : Fin k) (onAbort onDone : Prop) :
    List (Fin k → Bool) → Prop
  | [] => onDone
  | live :: rest =>
      ∀ closeOk : (s : Fin k) → live s = true → Bool,
        closeGroupStage sem r (fun s => if h : live s = true then closeOk s h else true)
          (fun _ => onAbort) (fun _ => closeLeafSlotsStage sem r onAbort onDone rest)

private theorem closeLeafSlotsStage_holds (sem : MpiSemantics k) (r : Fin k)
    {onAbort onDone : Prop} (hAbort : onAbort) (hDone : onDone)
    (slots : List (Fin k → Bool)) : closeLeafSlotsStage sem r onAbort onDone slots := by
  induction slots with
  | nil => exact hDone
  | cons live rest ih =>
    intro closeOk
    exact closeGroupStage_holds sem r _ (fun _ => hAbort) (fun _ => ih)

/-- At the session walk's dataset branch, only dataset, file space and datatype
can be live. The eight agreements follow `close_hdf5_resources`' order. -/
def walkLeafSlots (slots : LeafOuterSlots k) : List (Fin k → Bool) :=
  let absent : Fin k → Bool := fun _ => false
  [absent, absent, absent, slots.fileSpace, slots.datatype, absent, fun _ => true, absent]

/-- Stages 4-7 of `hdf5_io::read_leaf_metadata` (`hdf5_io.rs:2218-2329`):
native dataspace shape BEFORE acquiring/checking datatype (with `agree_bytes` in parallel),
optional `LeafNameMode.hexLink` (`read_original_name` + 8d2 `valid_named_key_structure`/`valid_utf8`),
and provenance byte bound + explicit `reserve_agreed_with` reservation exit. -/
def readLeafPostShapeStage (sem : MpiSemantics k) (r : Fin k)
    (kind : LeafCatalogKind) (nameMode : LeafNameMode) (val : ℕ)
    (ver commit code width : Std.U64) (global extra grid perm : Slice Std.U64)
    (extraAttr : Bool) (onResult : LeafOuterSlots k → LeafReadOutcome → Prop) : Prop :=
  let expectedNat : List ℕ := ((global.val.map (·.val)) ++ (extra.val.map (·.val))).reverse
  let afterNativeConv : Prop :=
    ∀ (spaceHandleOk : Fin k → Bool),
      let spaceSlots : LeafOuterSlots k := ⟨spaceHandleOk, fun _ => false⟩
      agreePhaseStage sem r spaceHandleOk (fun _ => onResult spaceSlots .err)
        (fun _ =>
          ∀ (actualRes : Fin k → Option (List Std.U64)),
            agreePhaseStage sem r (fun s => (actualRes s).isSome) (fun _ => onResult spaceSlots .err)
              (fun hAct =>
                let act : Fin k → List Std.U64 := fun s => (actualRes s).get (hAct s)
                let compareShape : Prop :=
                  agreePhaseStage sem r (fun s => decide ((act s).map (·.val) = expectedNat))
                    (fun _ => onResult spaceSlots .err)
                    (fun _ =>
                      ∀ (typeHandleOk : Fin k → Bool),
                        let typeSlots : LeafOuterSlots k := ⟨spaceHandleOk, typeHandleOk⟩
                        agreePhaseStage sem r typeHandleOk (fun _ => onResult typeSlots .err)
                          (fun _ =>
                            ∀ (typeMatchRes : Fin k → Option Bool),
                              let afterName : Prop :=
                                (grid.length + perm.length) * 8 ≤ Usize.max ∧
                                ∀ (provAllocOk : Fin k → Bool),
                                  agreePhaseStage sem r provAllocOk
                                    (fun _ => onResult typeSlots (match kind with
                                      | .parallel => if !provAllocOk r then
                                          .allocationFailed ((grid.length + perm.length) * 8)
                                        else .err
                                      | .session => .err))
                                    (fun _ =>
                                      let md : Metadata :=
                                        ⟨ver.val, decide (commit.val = 0x434f_4d4d_4954_5445),
                                          code.val, width.val,
                                          global.val.map (·.val), extra.val.map (·.val),
                                          extraAttr, grid.val.map (·.val), perm.val.map (·.val),
                                          (act r).map (·.val), true, val⟩
                                      ValidLeafMetadata md ∧
                                      Hdf5TreeWalk.readLeafMetadata ⟨md, true, false, false, false, false, false⟩ =
                                        .ok md.record ∧
                                      onResult typeSlots (.ok md md.record))
                              let afterTypeMatch : Prop :=
                                match nameMode with
                                | .none | .path => afterName
                                | .hexLink => readHexLinkNameStage sem r (onResult typeSlots) afterName
                              match kind with
                              | .parallel =>
                                  agreePhaseStage sem r (fun s => (typeMatchRes s).isSome)
                                    (fun _ => onResult typeSlots .err)
                                    (fun _ =>
                                      ∀ matchByte : Fin k → Slice Std.U8,
                                        (∀ s, toBytes (matchByte s) = datatypeMatchWire (typeMatchRes s)) →
                                        agreeBytesStage sem r matchByte (onResult typeSlots .err)
                                          (fun _ =>
                                            agreePhaseStage sem r (fun s => typeMatchRes s == some true)
                                              (fun _ => onResult typeSlots .err)
                                              (fun _ => afterTypeMatch)))
                              | .session =>
                                  agreePhaseStage sem r (fun s => typeMatchRes s == some true)
                                    (fun _ => onResult typeSlots .err)
                                    (fun _ => afterTypeMatch)))
                match kind with
                | .parallel =>
                    ∀ actBytes : Fin k → Slice Std.U8,
                      (∀ s, toBytes (actBytes s) = nativeShapeWire (act s)) →
                      agreeBytesStage sem r actBytes (onResult spaceSlots .err) (fun _ => compareShape)
                | .session => compareShape))
  match kind with
  | .parallel =>
      ∀ (nativeConvOk : Fin k → Bool),
        agreePhaseStage sem r nativeConvOk (fun _ => onResult .empty .err) (fun _ => afterNativeConv)
  | .session => afterNativeConv

private theorem readLeafPostShapeStage_holds (sem : MpiSemantics k) (r : Fin k)
    (kind : LeafCatalogKind) (nameMode : LeafNameMode) (val : ℕ)
    {ver commit code width : Std.U64} {global extra grid perm : Slice Std.U64}
    {extraAttr : Bool} {onResult : LeafOuterSlots k → LeafReadOutcome → Prop}
    (hNonOk : ∀ slots o, (∀ m rec, o ≠ .ok m rec) → onResult slots o)
    (hOk : ∀ slots m, ValidLeafMetadata m → onResult slots (.ok m m.record))
    (hGridLe : grid.length ≤ (1024#usize).val) (hPermLe : perm.length ≤ 1024)
    (hver4 : ver.val = 4) (hcommEq : commit.val = 0x434f_4d4d_4954_5445)
    (hscalarSup : IoFormat.scalarStatusImpl .parallelHdf5 code.val width.val = .supported)
    (hcombLe : global.length + extra.length ≤ 1024)
    (hexAttr : extraAttr = !(extra.val.map (·.val)).isEmpty)
    (hbfProp : ∃ e, ZeroFirstCheckedProductSpec U64.max ((global.val ++ extra.val).map (·.val)) (some e) ∧
      e * width.val ≤ U64.max)
    (hvsProp : global.val ≠ [] ∧ ∃ n, ZeroFirstCheckedProductSpec U64.max (global.val.map (·.val)) (some n))
    (hgridProp' : grid.val ≠ [] ∧ grid.length ≤ global.length ∧
      (∀ v ∈ grid.val.map (·.val), 0 < v) ∧
      ZeroFirstCheckedProductSpec U64.max (grid.val.map (·.val)) (some (grid.val.map (·.val)).prod))
    (hpermProp : IoFormat.isPermutationImpl global.length (perm.val.map (·.val)) = true) :
    readLeafPostShapeStage sem r kind nameMode val ver commit code width global extra grid perm extraAttr onResult := by
  have hResErr slots : onResult slots .err := hNonOk slots .err (fun _ _ h => by cases h)
  unfold readLeafPostShapeStage
  have hAfterNat :
      ∀ (spaceHandleOk : Fin k → Bool),
        let spaceSlots : LeafOuterSlots k := ⟨spaceHandleOk, fun _ => false⟩
        agreePhaseStage sem r spaceHandleOk (fun _ => onResult spaceSlots .err)
          (fun _ =>
            ∀ (actualRes : Fin k → Option (List Std.U64)),
              agreePhaseStage sem r (fun s => (actualRes s).isSome) (fun _ => onResult spaceSlots .err)
                (fun hAct =>
                  let act : Fin k → List Std.U64 := fun s => (actualRes s).get (hAct s)
                  let compareShape : Prop :=
                    agreePhaseStage sem r
                      (fun s => decide ((act s).map (·.val) = ((global.val.map (·.val)) ++ (extra.val.map (·.val))).reverse))
                      (fun _ => onResult spaceSlots .err)
                      (fun _ =>
                        ∀ (typeHandleOk : Fin k → Bool),
                          let typeSlots : LeafOuterSlots k := ⟨spaceHandleOk, typeHandleOk⟩
                          agreePhaseStage sem r typeHandleOk (fun _ => onResult typeSlots .err)
                            (fun _ =>
                              ∀ (typeMatchRes : Fin k → Option Bool),
                                let afterName : Prop :=
                                  (grid.length + perm.length) * 8 ≤ Usize.max ∧
                                  ∀ (provAllocOk : Fin k → Bool),
                                    agreePhaseStage sem r provAllocOk
                                      (fun _ => onResult typeSlots (match kind with
                                        | .parallel => if !provAllocOk r then
                                            .allocationFailed ((grid.length + perm.length) * 8)
                                          else .err
                                        | .session => .err))
                                      (fun _ =>
                                        let md : Metadata :=
                                          ⟨ver.val, decide (commit.val = 0x434f_4d4d_4954_5445),
                                            code.val, width.val,
                                            global.val.map (·.val), extra.val.map (·.val),
                                            extraAttr, grid.val.map (·.val), perm.val.map (·.val),
                                            (act r).map (·.val), true, val⟩
                                        ValidLeafMetadata md ∧
                                        Hdf5TreeWalk.readLeafMetadata ⟨md, true, false, false, false, false, false⟩ =
                                          .ok md.record ∧
                                        onResult typeSlots (.ok md md.record))
                                let afterTypeMatch : Prop :=
                                  match nameMode with
                                  | .none | .path => afterName
                                  | .hexLink => readHexLinkNameStage sem r (onResult typeSlots) afterName
                                match kind with
                                | .parallel =>
                                    agreePhaseStage sem r (fun s => (typeMatchRes s).isSome)
                                      (fun _ => onResult typeSlots .err)
                                      (fun _ =>
                                        ∀ matchByte : Fin k → Slice Std.U8,
                                          (∀ s, toBytes (matchByte s) = datatypeMatchWire (typeMatchRes s)) →
                                          agreeBytesStage sem r matchByte (onResult typeSlots .err)
                                            (fun _ =>
                                              agreePhaseStage sem r (fun s => typeMatchRes s == some true)
                                                (fun _ => onResult typeSlots .err)
                                                (fun _ => afterTypeMatch)))
                                | .session =>
                                    agreePhaseStage sem r (fun s => typeMatchRes s == some true)
                                      (fun _ => onResult typeSlots .err)
                                      (fun _ => afterTypeMatch)))
                  match kind with
                  | .parallel =>
                      ∀ actBytes : Fin k → Slice Std.U8,
                        (∀ s, toBytes (actBytes s) = nativeShapeWire (act s)) →
                        agreeBytesStage sem r actBytes (onResult spaceSlots .err) (fun _ => compareShape)
                  | .session => compareShape)) := by
    intro spaceHandleOk
    let spaceSlots : LeafOuterSlots k := ⟨spaceHandleOk, fun _ => false⟩
    apply agreePhaseStage_holds sem r spaceHandleOk (fun _ => hResErr spaceSlots)
    intro _ actualRes
    apply agreePhaseStage_holds sem r (fun s => (actualRes s).isSome) (fun _ => hResErr spaceSlots)
    intro hAct
    have hComp :
        agreePhaseStage sem r
          (fun s => decide (((actualRes s).get (hAct s)).map (·.val) = ((global.val.map (·.val)) ++ (extra.val.map (·.val))).reverse))
          (fun _ => onResult spaceSlots .err)
          (fun _ =>
            ∀ (typeHandleOk : Fin k → Bool),
              let typeSlots : LeafOuterSlots k := ⟨spaceHandleOk, typeHandleOk⟩
              agreePhaseStage sem r typeHandleOk (fun _ => onResult typeSlots .err)
                (fun _ =>
                  ∀ (typeMatchRes : Fin k → Option Bool),
                    let afterName : Prop :=
                      (grid.length + perm.length) * 8 ≤ Usize.max ∧
                      ∀ (provAllocOk : Fin k → Bool),
                        agreePhaseStage sem r provAllocOk
                          (fun _ => onResult typeSlots (match kind with
                            | .parallel => if !provAllocOk r then
                                .allocationFailed ((grid.length + perm.length) * 8)
                              else .err
                            | .session => .err))
                          (fun _ =>
                            let md : Metadata :=
                              ⟨ver.val, decide (commit.val = 0x434f_4d4d_4954_5445),
                                code.val, width.val,
                                global.val.map (·.val), extra.val.map (·.val),
                                extraAttr, grid.val.map (·.val), perm.val.map (·.val),
                                ((actualRes r).get (hAct r)).map (·.val), true, val⟩
                            ValidLeafMetadata md ∧
                            Hdf5TreeWalk.readLeafMetadata ⟨md, true, false, false, false, false, false⟩ =
                              .ok md.record ∧
                            onResult typeSlots (.ok md md.record))
                    let afterTypeMatch : Prop :=
                      match nameMode with
                      | .none | .path => afterName
                      | .hexLink => readHexLinkNameStage sem r (onResult typeSlots) afterName
                    match kind with
                    | .parallel =>
                        agreePhaseStage sem r (fun s => (typeMatchRes s).isSome)
                          (fun _ => onResult typeSlots .err)
                          (fun _ =>
                            ∀ matchByte : Fin k → Slice Std.U8,
                              (∀ s, toBytes (matchByte s) = datatypeMatchWire (typeMatchRes s)) →
                              agreeBytesStage sem r matchByte (onResult typeSlots .err)
                                (fun _ =>
                                  agreePhaseStage sem r (fun s => typeMatchRes s == some true)
                                    (fun _ => onResult typeSlots .err)
                                    (fun _ => afterTypeMatch)))
                    | .session =>
                        agreePhaseStage sem r (fun s => typeMatchRes s == some true)
                          (fun _ => onResult typeSlots .err)
                          (fun _ => afterTypeMatch))) := by
      apply agreePhaseStage_holds sem r _ (fun _ => hResErr spaceSlots)
      intro hNatAll typeHandleOk
      have hNatEq := of_decide_eq_true (hNatAll r)
      let typeSlots : LeafOuterSlots k := ⟨spaceHandleOk, typeHandleOk⟩
      apply agreePhaseStage_holds sem r typeHandleOk (fun _ => hResErr typeSlots)
      intro _ typeMatchRes
      let afterNameProp : Prop :=
          (grid.length + perm.length) * 8 ≤ Usize.max ∧
          ∀ (provAllocOk : Fin k → Bool),
            agreePhaseStage sem r provAllocOk
              (fun _ => onResult typeSlots (match kind with
                | .parallel => if !provAllocOk r then
                    .allocationFailed ((grid.length + perm.length) * 8)
                  else .err
                | .session => .err))
              (fun _ =>
                let md : Metadata :=
                  ⟨ver.val, decide (commit.val = 0x434f_4d4d_4954_5445),
                    code.val, width.val,
                    global.val.map (·.val), extra.val.map (·.val),
                    extraAttr, grid.val.map (·.val), perm.val.map (·.val),
                    ((actualRes r).get (hAct r)).map (·.val), true, val⟩
                ValidLeafMetadata md ∧
                Hdf5TreeWalk.readLeafMetadata ⟨md, true, false, false, false, false, false⟩ =
                  .ok md.record ∧
                onResult typeSlots (.ok md md.record))
      have hAfterName : afterNameProp := by
        have hU := usize_max_ge
        have h1024 : (1024#usize).val = 1024 := rfl
        refine ⟨by omega, fun provAllocOk => ?_⟩
        apply agreePhaseStage_holds sem r provAllocOk
          (fun _ => by
            cases kind with
            | parallel =>
              split_ifs
              · exact hNonOk typeSlots _ (fun _ _ h => by cases h)
              · exact hResErr typeSlots
            | session => exact hResErr typeSlots)
        intro _
        have hValid := validLeafMetadata_of_catalog_checks (val := val)
          hver4 hcommEq hscalarSup hcombLe hexAttr hbfProp hvsProp hgridProp' hpermProp hNatEq rfl
        refine ⟨hValid, ?_, hOk typeSlots _ hValid⟩
        unfold Hdf5TreeWalk.readLeafMetadata
        simp [hValid]
      have hAfterTM :
          match nameMode with
          | .none | .path => afterNameProp
          | .hexLink => readHexLinkNameStage sem r (onResult typeSlots) afterNameProp := by
        cases nameMode with
        | none => exact hAfterName
        | path => exact hAfterName
        | hexLink => exact readHexLinkNameStage_holds sem r (hNonOk typeSlots) hAfterName
      cases kind with
      | parallel =>
        apply agreePhaseStage_holds sem r _ (fun _ => hResErr typeSlots)
        intro _ matchByte _
        apply agreeBytesStage_holds sem r matchByte (hResErr typeSlots)
        intro _
        exact agreePhaseStage_holds sem r _ (fun _ => hResErr typeSlots) (fun _ => hAfterTM)
      | session =>
        exact agreePhaseStage_holds sem r _ (fun _ => hResErr typeSlots) (fun _ => hAfterTM)
    cases kind with
    | parallel =>
      dsimp only
      intro actBytes _
      exact agreeBytesStage_holds sem r actBytes (hResErr spaceSlots) (fun _ => hComp)
    | session => exact hComp
  cases kind with
  | parallel =>
    dsimp only
    intro nativeConvOk
    exact agreePhaseStage_holds sem r nativeConvOk (fun _ => hResErr .empty) (fun _ => hAfterNat)
  | session => exact hAfterNat

/-- Staged model of `hdf5_io::read_leaf_metadata` (`hdf5_io.rs:1825-2020,2207-2329`),
parameterized by `kind : LeafCatalogKind` (`parallel` vs `session`) and `nameMode : LeafNameMode`.
Attributes are bound after the native reads. Attribute cleanup agrees all slots and closes the
live handles; the native shape check precedes datatype acquisition and provenance reservation. -/
def readLeafMetadataStage (sem : MpiSemantics k) (r : Fin k)
    (kind : LeafCatalogKind) (nameMode : LeafNameMode) (val : ℕ)
    (onResult : LeafOuterSlots k → LeafReadOutcome → Prop) : Prop :=
  readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
    (fun o => onResult .empty (leafOutcomeOfAttr o))
    (fun version _ hVerLen =>
      let ver := sliceHeadU64 version (hVerLen 1#usize rfl)
      readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
        (fun o => onResult .empty (leafOutcomeOfAttr o))
        (fun commitS _ hComLen =>
          let commit := sliceHeadU64 commitS (hComLen 1#usize rfl)
          readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
            (fun o => onResult .empty (leafOutcomeOfAttr o))
            (fun rankS _ hRkLen =>
              let nvals := sliceHeadU64 rankS (hRkLen 1#usize rfl)
              readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
                (fun o => onResult .empty (leafOutcomeOfAttr o))
                (fun codeS _ hCdLen =>
                  let code := sliceHeadU64 codeS (hCdLen 1#usize rfl)
                  readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
                    (fun o => onResult .empty (leafOutcomeOfAttr o))
                    (fun widthS _ hWdLen =>
                      let width := sliceHeadU64 widthS (hWdLen 1#usize rfl)
                      readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
                        (fun o => onResult .empty (leafOutcomeOfAttr o))
                        (fun erankS _ hErLen =>
                          let erank := sliceHeadU64 erankS (hErLen 1#usize rfl)
                          ∃ verOk sw rw st,
                            scalar_matches version 4#u64 = ok verOk ∧
                            ScalarCodeKernel.scalar_width code = ok sw ∧
                            FormatKernel.retired_scalar_width code = ok rw ∧
                            scalar_status (ScalarStatusRefinement.widthU64 sw) (ScalarStatusRefinement.widthU64 rw) width false = ok st ∧
                            if isRetiredStatus st && verOk then
                              onResult .empty (.unsupportedScalar code.val)
                            else
                              let scalarOk := isSupportedStatus st
                              let afterParallelGates : Prop :=
                                ∃ cs rOk erOk combOk,
                                  SchemaKernel.commit_state commit = ok cs ∧
                                  SchemaKernel.rank_in_range nvals = ok rOk ∧
                                  SchemaKernel.rank_in_range erank = ok erOk ∧
                                  SchemaKernel.combined_rank_in_range nvals erank = ok combOk ∧
                                  let metaOk := verOk && isCompleteCommit cs &&
                                    decide (0 < nvals.val) && rOk && erOk && combOk && scalarOk
                                  ∃ wM : Fin k → Std.I32,
                                    (∀ s : Fin k, phase_word metaOk = ok (wM s)) ∧
                                    ∀ redM : Std.I32,
                                      [redM.val] = sem.allreduceMin (fun s => [(wM s).val]) r →
                                      ∃ passedM, phase_passed redM = ok passedM ∧
                                        (passedM = false → ∃ _ : ∃ _ : Fin k, metaOk = false, onResult .empty .err) ∧
                                        (passedM = true → ∃ _ : ∀ _ : Fin k, metaOk = true,
                                          ∃ hn1024 : nvals.val ≤ 1024,
                                          ∃ he1024 : erank.val ≤ 1024,
                                            let nU := castUsizeOfLe1024 nvals hn1024
                                            let erU := castUsizeOfLe1024 erank he1024
                                            let afterExtra (extra : Slice Std.U64) (extraAttr : Bool) : Prop :=
                                              readAgreedAttrPhaseStage sem r (some nU) nU
                                                (fun o => onResult .empty (leafOutcomeOfAttr o))
                                                (fun global _ _ =>
                                                  readAgreedAttrPhaseStage sem r none 1024#usize
                                                    (fun o => onResult .empty (leafOutcomeOfAttr o))
                                                    (fun grid _ _ =>
                                                      readAgreedAttrPhaseStage sem r (some nU) nU
                                                        (fun o => onResult .empty (leafOutcomeOfAttr o))
                                                        (fun perm _ _ =>
                                                          ∃ ec bf comb2 vs g p,
                                                            FormatKernel.element_count_u64_two global extra = ok ec ∧
                                                            shape_bytes_fit ec true width = ok bf ∧
                                                            SchemaKernel.combined_rank_in_range
                                                              (UScalar.cast .U64 global.len)
                                                              (UScalar.cast .U64 extra.len) = ok comb2 ∧
                                                            FormatKernel.valid_shape global = ok vs ∧
                                                            SchemaKernel.check_writer_grid grid nU = ok g ∧
                                                            FormatKernel.is_permutation perm nU = ok p ∧
                                                            let shapeOk := bf && comb2 && vs &&
                                                              (match (generalizing := false) g with | .Ok () => true | _ => false) && p
                                                            agreePhaseStage sem r (fun _ => shapeOk)
                                                              (fun _ => onResult .empty .err)
                                                              (fun _ =>
                                                                readLeafPostShapeStage sem r kind nameMode val
                                                                  ver commit code width global extra grid perm extraAttr onResult))))
                                            (if 0 < erank.val then
                                              readAgreedAttrPhaseStage sem r (some erU) erU
                                                (fun o => onResult .empty (leafOutcomeOfAttr o))
                                                (fun extra _ _ => afterExtra extra true)
                                            else
                                              ∀ (existsQueryOk existsFlags : Fin k → Bool),
                                                agreedQueryStage sem r existsQueryOk (onResult .empty .err)
                                                  (∃ wEx : Fin k → Std.I32,
                                                    (∀ s, phase_word (existsFlags s) = ok (wEx s)) ∧
                                                    ∀ minEx maxEx : Std.I32,
                                                      [minEx.val] = sem.allreduceMin (fun s => [(wEx s).val]) r →
                                                      [maxEx.val] = sem.allreduceMax (fun s => [(wEx s).val]) r →
                                                      ∃ allEx mixEx,
                                                        collective_state_flags minEx maxEx = ok (allEx, mixEx) ∧
                                                        if mixEx then onResult .empty .err
                                                        else
                                                          agreePhaseStage sem r (fun _ => !allEx)
                                                            (fun _ => onResult .empty .err)
                                                            (fun _ =>
                                                              ∀ noExtra : Slice Std.U64, noExtra.val = [] →
                                                                afterExtra noExtra false))))
                              match kind with
                              | .parallel =>
                                  agreePhaseStage sem r (fun _ => scalarOk) (fun _ => onResult .empty .err)
                                    (fun _ =>
                                      let ranksFit := decide (nvals.val ≤ Usize.max ∧ erank.val ≤ Usize.max)
                                      agreePhaseStage sem r (fun _ => ranksFit) (fun _ => onResult .empty .err)
                                        (fun _ => afterParallelGates))
                              | .session => afterParallelGates))))))

private theorem readLeafMetadataStage_holds (sem : MpiSemantics k) (r : Fin k)
    (kind : LeafCatalogKind) (nameMode : LeafNameMode) (val : ℕ)
    {onResult : LeafOuterSlots k → LeafReadOutcome → Prop}
    (hNonOk : ∀ slots o, (∀ m rec, o ≠ .ok m rec) → onResult slots o)
    (hOk : ∀ slots m, ValidLeafMetadata m → onResult slots (.ok m m.record)) :
    readLeafMetadataStage sem r kind nameMode val onResult := by
  have hResErr : onResult .empty .err := hNonOk .empty .err (fun _ _ h => by cases h)
  have hResAttr : ∀ o : ParallelReadOutcome, onResult .empty (leafOutcomeOfAttr o) := fun o => by
    cases o <;> exact hNonOk .empty _ (fun _ _ h => by cases h)
  unfold readLeafMetadataStage
  apply readAgreedAttrPhaseStage_holds sem r (some 1#usize) 1#usize hResAttr
  intro version _ hVerLen
  let ver := sliceHeadU64 version (hVerLen 1#usize rfl)
  have hversion : version.val = [ver] := slice_eq_one_of_length_one version (hVerLen 1#usize rfl)
  apply readAgreedAttrPhaseStage_holds sem r (some 1#usize) 1#usize hResAttr
  intro commitS _ hComLen
  let commit := sliceHeadU64 commitS (hComLen 1#usize rfl)
  apply readAgreedAttrPhaseStage_holds sem r (some 1#usize) 1#usize hResAttr
  intro rankS _ hRkLen
  let nvals := sliceHeadU64 rankS (hRkLen 1#usize rfl)
  apply readAgreedAttrPhaseStage_holds sem r (some 1#usize) 1#usize hResAttr
  intro codeS _ hCdLen
  let code := sliceHeadU64 codeS (hCdLen 1#usize rfl)
  apply readAgreedAttrPhaseStage_holds sem r (some 1#usize) 1#usize hResAttr
  intro widthS _ hWdLen
  let width := sliceHeadU64 widthS (hWdLen 1#usize rfl)
  apply readAgreedAttrPhaseStage_holds sem r (some 1#usize) 1#usize hResAttr
  intro erankS _ hErLen
  let erank := sliceHeadU64 erankS (hErLen 1#usize rfl)
  have hmv : scalar_matches version 4#u64 = ok (ver.val == 4) := by
    rw [SerialHdf5Refinement.scalar_matches_spec, hversion]; congr 1
    simp only [List.cons.injEq, and_true]
    rw [Bool.eq_iff_iff, decide_eq_true_eq, beq_iff_eq]; exact UScalar.eq_equiv ver 4#u64
  obtain ⟨sw, rw_, st, hsw, hrw, hst, _⟩ :=
    ScalarStatusRefinement.scalarStatusImpl_parallelHdf5_final code width
  refine ⟨ver.val == 4, sw, rw_, st, hmv, hsw, hrw, hst, ?_⟩
  by_cases hret : (isRetiredStatus st && (ver.val == 4)) = true
  · rw [ite_eq_left hret]
    exact hNonOk .empty (.unsupportedScalar code.val) (fun _ _ h => by cases h)
  · rw [ite_eq_right hret]
    have hAfterPar :
        ∃ cs rOk erOk combOk,
          SchemaKernel.commit_state commit = ok cs ∧
          SchemaKernel.rank_in_range nvals = ok rOk ∧
          SchemaKernel.rank_in_range erank = ok erOk ∧
          SchemaKernel.combined_rank_in_range nvals erank = ok combOk ∧
          let metaOk := (ver.val == 4) && isCompleteCommit cs &&
            decide (0 < nvals.val) && rOk && erOk && combOk && isSupportedStatus st
          ∃ wM : Fin k → Std.I32,
            (∀ s : Fin k, phase_word metaOk = ok (wM s)) ∧
            ∀ redM : Std.I32,
              [redM.val] = sem.allreduceMin (fun s => [(wM s).val]) r →
              ∃ passedM, phase_passed redM = ok passedM ∧
                (passedM = false → ∃ _ : ∃ _ : Fin k, metaOk = false, onResult .empty .err) ∧
                (passedM = true → ∃ _ : ∀ _ : Fin k, metaOk = true,
                  ∃ hn1024 : nvals.val ≤ 1024,
                  ∃ he1024 : erank.val ≤ 1024,
                    let nU := castUsizeOfLe1024 nvals hn1024
                    let erU := castUsizeOfLe1024 erank he1024
                    let afterExtra (extra : Slice Std.U64) (extraAttr : Bool) : Prop :=
                      readAgreedAttrPhaseStage sem r (some nU) nU
                        (fun o => onResult .empty (leafOutcomeOfAttr o))
                        (fun global _ _ =>
                          readAgreedAttrPhaseStage sem r none 1024#usize
                            (fun o => onResult .empty (leafOutcomeOfAttr o))
                            (fun grid _ _ =>
                              readAgreedAttrPhaseStage sem r (some nU) nU
                                (fun o => onResult .empty (leafOutcomeOfAttr o))
                                (fun perm _ _ =>
                                  ∃ ec bf comb2 vs g p,
                                    FormatKernel.element_count_u64_two global extra = ok ec ∧
                                    shape_bytes_fit ec true width = ok bf ∧
                                    SchemaKernel.combined_rank_in_range
                                      (UScalar.cast .U64 global.len)
                                      (UScalar.cast .U64 extra.len) = ok comb2 ∧
                                    FormatKernel.valid_shape global = ok vs ∧
                                    SchemaKernel.check_writer_grid grid nU = ok g ∧
                                    FormatKernel.is_permutation perm nU = ok p ∧
                                    let shapeOk := bf && comb2 && vs &&
                                      (match (generalizing := false) g with | .Ok () => true | _ => false) && p
                                    agreePhaseStage sem r (fun _ => shapeOk)
                                      (fun _ => onResult .empty .err)
                                      (fun _ =>
                                        readLeafPostShapeStage sem r kind nameMode val
                                          ver commit code width global extra grid perm extraAttr onResult))))
                    (if 0 < erank.val then
                      readAgreedAttrPhaseStage sem r (some erU) erU
                        (fun o => onResult .empty (leafOutcomeOfAttr o))
                        (fun extra _ _ => afterExtra extra true)
                    else
                      ∀ (existsQueryOk existsFlags : Fin k → Bool),
                        agreedQueryStage sem r existsQueryOk (onResult .empty .err)
                          (∃ wEx : Fin k → Std.I32,
                            (∀ s, phase_word (existsFlags s) = ok (wEx s)) ∧
                            ∀ minEx maxEx : Std.I32,
                              [minEx.val] = sem.allreduceMin (fun s => [(wEx s).val]) r →
                              [maxEx.val] = sem.allreduceMax (fun s => [(wEx s).val]) r →
                              ∃ allEx mixEx,
                                collective_state_flags minEx maxEx = ok (allEx, mixEx) ∧
                                if mixEx then onResult .empty .err
                                else
                                  agreePhaseStage sem r (fun _ => !allEx)
                                    (fun _ => onResult .empty .err)
                                    (fun _ =>
                                      ∀ noExtra : Slice Std.U64, noExtra.val = [] →
                                        afterExtra noExtra false)))) := by
      obtain ⟨cs, hcs, hcsSpec⟩ := IoDecisionsRefinement.acceptCommit_hdf5_final commit
      have hrrN := (SchemaKernelRefinement.combined_rank_in_range_iff nvals 0#u64).1
      have hrrE := (SchemaKernelRefinement.combined_rank_in_range_iff erank 0#u64).1
      have hcomb := (SchemaKernelRefinement.combined_rank_in_range_iff nvals erank).2.1
      refine ⟨cs, decide (nvals.val ≤ 1024), decide (erank.val ≤ 1024),
        decide (nvals.val + erank.val ≤ 1024), hcs, hrrN, hrrE, hcomb, ?_⟩
      apply agreePhaseStage_holds sem r _ (fun _ => hResErr)
      intro hMetaAll
      have hMeta := hMetaAll r
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hMeta
      rcases hMeta with ⟨⟨⟨⟨⟨⟨hver4, hcsC⟩, hnPos⟩, hn1024⟩, he1024⟩, hne1024⟩, hstSup⟩
      have hcommEq : commit.val = 0x434f_4d4d_4954_5445 := by
        have hcsC' : cs = .Complete := by
          cases cs with
          | Complete => rfl
          | Incomplete | Invalid => cases hcsC
        rw [hcsC'] at hcsSpec
        unfold HeaderDecisions.acceptCommit HeaderDecisions.commitState IoDecisionsRefinement.acceptOf at hcsSpec
        split_ifs at hcsSpec with h1
        exact h1
      have hscalarSup : IoFormat.scalarStatusImpl .parallelHdf5 code.val width.val = .supported :=
        (scalar_status_is_supported_iff code width sw rw_ st hsw hrw hst).mp hstSup
      refine ⟨hn1024, he1024, ?_⟩
      let nU := castUsizeOfLe1024 nvals hn1024
      let erU := castUsizeOfLe1024 erank he1024
      have hAfterExtra : ∀ (extra : Slice Std.U64) (extraAttr : Bool),
          extraAttr = !(extra.val.map (·.val)).isEmpty →
          readAgreedAttrPhaseStage sem r (some nU) nU
            (fun o => onResult .empty (leafOutcomeOfAttr o))
            (fun global _ _ =>
              readAgreedAttrPhaseStage sem r none 1024#usize
                (fun o => onResult .empty (leafOutcomeOfAttr o))
                (fun grid _ _ =>
                  readAgreedAttrPhaseStage sem r (some nU) nU
                    (fun o => onResult .empty (leafOutcomeOfAttr o))
                    (fun perm _ _ =>
                      ∃ ec bf comb2 vs g p,
                        FormatKernel.element_count_u64_two global extra = ok ec ∧
                        shape_bytes_fit ec true width = ok bf ∧
                        SchemaKernel.combined_rank_in_range
                          (UScalar.cast .U64 global.len)
                          (UScalar.cast .U64 extra.len) = ok comb2 ∧
                        FormatKernel.valid_shape global = ok vs ∧
                        SchemaKernel.check_writer_grid grid nU = ok g ∧
                        FormatKernel.is_permutation perm nU = ok p ∧
                        let shapeOk := bf && comb2 && vs &&
                          (match (generalizing := false) g with | .Ok () => true | _ => false) && p
                        agreePhaseStage sem r (fun _ => shapeOk)
                          (fun _ => onResult .empty .err)
                          (fun _ =>
                            readLeafPostShapeStage sem r kind nameMode val
                              ver commit code width global extra grid perm extraAttr onResult)))) := by
        intro extra extraAttr hexAttr
        apply readAgreedAttrPhaseStage_holds sem r (some nU) nU hResAttr
        intro global _ hGlobLen
        have hglEq : global.length = nU.val := hGlobLen nU rfl
        apply readAgreedAttrPhaseStage_holds sem r none 1024#usize hResAttr
        intro grid hGridLe _
        apply readAgreedAttrPhaseStage_holds sem r (some nU) nU hResAttr
        intro perm hPermLe _
        obtain ⟨_, ec, hec, _, hecZf⟩ := FormatKernelRefinement.element_count_u64_two_refines_spec global extra
        obtain ⟨bf, hbf⟩ : ∃ bf, shape_bytes_fit ec true width = ok bf := ⟨_, SerialHdf5Refinement.shape_bytes_fit_spec ec true width⟩
        have hcomb2 := (SchemaKernelRefinement.combined_rank_in_range_iff
          (UScalar.cast .U64 global.len) (UScalar.cast .U64 extra.len)).2.1
        obtain ⟨vs, hvs, hvsSpec⟩ := wp_spec_to_exists (FormatKernelRefinement.valid_shape_spec global)
        obtain ⟨g, hg, _, _, hgOk⟩ := SchemaKernelRefinement.check_writer_grid_refines_both_backends grid nU
        let p := IoFormat.isPermutationImpl nU.val (perm.val.map (·.val))
        have hp : FormatKernel.is_permutation perm nU = ok p :=
          FormatKernelRefinement.is_permutation_refines_spec perm nU
        refine ⟨ec, bf, _, vs, g, p, hec, hbf, hcomb2, hvs, hg, hp, ?_⟩
        apply agreePhaseStage_holds sem r _ (fun _ => hResErr)
        intro hShAll
        have hSh := hShAll r
        simp only [Bool.and_eq_true] at hSh
        rcases hSh with ⟨⟨⟨⟨hbfT, hcomb2T⟩, hvsT⟩, hgT⟩, hpT⟩
        have hcombLe : global.length + extra.length ≤ 1024 := by
          have := of_decide_eq_true hcomb2T
          rwa [cast_u64_val, cast_u64_val, Slice.len_val, Slice.len_val] at this
        have hvsProp := hvsSpec.mp hvsT
        have hgOkEq : g = .Ok () := by
          cases hg' : g with
          | Ok u => cases u; rfl
          | Err _ => rw [hg'] at hgT; cases hgT
        have hgridProp := hgOk.mp hgOkEq
        have hgridProp' : grid.val ≠ [] ∧ grid.length ≤ global.length ∧
            (∀ v ∈ grid.val.map (·.val), 0 < v) ∧
            ZeroFirstCheckedProductSpec U64.max (grid.val.map (·.val)) (some (grid.val.map (·.val)).prod) := by
          rw [hglEq]; exact hgridProp
        have hpermProp : IoFormat.isPermutationImpl global.length (perm.val.map (·.val)) = true := by
          rw [hglEq]; exact hpT
        have hwidthPos : 0 < width.val := by
          unfold IoFormat.scalarStatusImpl at hscalarSup
          cases hlk : IoFormat.supported.lookup code.val with
          | none =>
            rw [hlk] at hscalarSup
            cases hret : IoFormat.retired.lookup code.val <;> simp [hret] at hscalarSup
          | some w =>
            rw [hlk] at hscalarSup
            have hweq : width.val = w := by
              split_ifs at hscalarSup with heq
              · exact (Option.some.inj heq).symm
              · cases hret : IoFormat.retired.lookup code.val <;> simp [hret] at hscalarSup
            rw [hweq]
            unfold IoFormat.supported at hlk
            simp only [List.lookup] at hlk
            repeat (split at hlk; · (cases hlk; decide))
            cases hlk
        have hbfProp : ∃ e, ZeroFirstCheckedProductSpec U64.max ((global.val ++ extra.val).map (·.val)) (some e) ∧
            e * width.val ≤ U64.max := by
          have hbfEq := ok_inj (hbf.symm.trans (SerialHdf5Refinement.shape_bytes_fit_spec ec true width))
          rw [hbfEq] at hbfT
          cases ec with
          | none => simp [hwidthPos.ne'] at hbfT
          | some e =>
            have hne0 : width.val ≠ 0 := hwidthPos.ne'
            simp [hne0] at hbfT
            exact ⟨e.val, hecZf, hbfT⟩
        have hPermLe1024 : perm.length ≤ 1024 := by
          have := hPermLe; rw [castUsizeOfLe1024_val] at this; omega
        exact readLeafPostShapeStage_holds sem r kind nameMode val hNonOk hOk
          hGridLe hPermLe1024 hver4 hcommEq hscalarSup hcombLe hexAttr hbfProp hvsProp hgridProp' hpermProp
      dsimp only
      split_ifs with hePos
      · apply readAgreedAttrPhaseStage_holds sem r (some erU) erU hResAttr
        intro extra _ hExLen
        have hexNe : extra.val ≠ [] := by
          have hl : extra.val.length = erank.val := hExLen erU rfl
          intro he; rw [he] at hl; simp at hl; omega
        exact hAfterExtra extra true (by cases h : extra.val with | nil => exact absurd h hexNe | cons _ _ => rfl)
      · intro existsQueryOk existsFlags
        apply agreedQueryStage_holds sem r existsQueryOk hResErr
        obtain ⟨wEx, hwEx, hstEx⟩ := anyOk_final sem existsFlags r
        refine ⟨wEx, hwEx, fun minEx maxEx hminEx hmaxEx => ?_⟩
        obtain ⟨allEx, mixEx, hflEx, _, _, _⟩ := hstEx minEx maxEx hminEx hmaxEx
        refine ⟨allEx, mixEx, hflEx, ?_⟩
        split_ifs
        · exact hResErr
        · apply agreePhaseStage_holds sem r _ (fun _ => hResErr)
          intro _ noExtra hnoEx
          exact hAfterExtra noExtra false (by simp [hnoEx])
    cases kind with
    | parallel =>
      apply agreePhaseStage_holds sem r _ (fun _ => hResErr)
      intro _
      exact agreePhaseStage_holds sem r _ (fun _ => hResErr) (fun _ => hAfterPar)
    | session => exact hAfterPar

/-- **`Hdf5TreeWalk.readLeafMetadata`** (`hdf5_io.rs::read_leaf_metadata`):
staged support for both catalog modes and all three name modes. The model projection
below does not establish the returned `DatasetInfo` or the public error variants. -/
theorem readLeafMetadata_support (sem : MpiSemantics k) (r : Fin k)
    (kind : LeafCatalogKind) (nameMode : LeafNameMode) (val : ℕ) :
    let onResult : LeafOuterSlots k → LeafReadOutcome → Prop := fun _ o =>
      match o with
      | .ok md rec =>
          ValidLeafMetadata md ∧ rec = md.record ∧
          Hdf5TreeWalk.readLeafMetadata ⟨md, true, false, false, false, false, false⟩ = .ok rec
      | .aborted =>
          ∀ m, Hdf5TreeWalk.readLeafMetadata ⟨m, true, true, false, false, false, false⟩ = .aborted
      | .err | .unsupportedScalar _ | .allocationFailed _ | .native _ =>
          ∀ m, Hdf5TreeWalk.readLeafMetadata ⟨m, false, false, false, false, false, false⟩ = .err
    readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
      (fun o => onResult .empty (leafOutcomeOfAttr o))
      (fun version _ hVerLen =>
        let ver := sliceHeadU64 version (hVerLen 1#usize rfl)
        readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
          (fun o => onResult .empty (leafOutcomeOfAttr o))
          (fun commitS _ hComLen =>
            let commit := sliceHeadU64 commitS (hComLen 1#usize rfl)
            readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
              (fun o => onResult .empty (leafOutcomeOfAttr o))
              (fun rankS _ hRkLen =>
                let nvals := sliceHeadU64 rankS (hRkLen 1#usize rfl)
                readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
                  (fun o => onResult .empty (leafOutcomeOfAttr o))
                  (fun codeS _ hCdLen =>
                    let code := sliceHeadU64 codeS (hCdLen 1#usize rfl)
                    readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
                      (fun o => onResult .empty (leafOutcomeOfAttr o))
                      (fun widthS _ hWdLen =>
                        let width := sliceHeadU64 widthS (hWdLen 1#usize rfl)
                        readAgreedAttrPhaseStage sem r (some 1#usize) 1#usize
                          (fun o => onResult .empty (leafOutcomeOfAttr o))
                          (fun erankS _ hErLen =>
                            let erank := sliceHeadU64 erankS (hErLen 1#usize rfl)
                            ∃ verOk sw rw st,
                              scalar_matches version 4#u64 = ok verOk ∧
                              ScalarCodeKernel.scalar_width code = ok sw ∧
                              FormatKernel.retired_scalar_width code = ok rw ∧
                              scalar_status (ScalarStatusRefinement.widthU64 sw) (ScalarStatusRefinement.widthU64 rw) width false = ok st ∧
                              if isRetiredStatus st && verOk then
                                onResult .empty (.unsupportedScalar code.val)
                              else
                                let scalarOk := isSupportedStatus st
                                let afterParallelGates : Prop :=
                                  ∃ cs rOk erOk combOk,
                                    SchemaKernel.commit_state commit = ok cs ∧
                                    SchemaKernel.rank_in_range nvals = ok rOk ∧
                                    SchemaKernel.rank_in_range erank = ok erOk ∧
                                    SchemaKernel.combined_rank_in_range nvals erank = ok combOk ∧
                                    let metaOk := verOk && isCompleteCommit cs &&
                                      decide (0 < nvals.val) && rOk && erOk && combOk && scalarOk
                                    ∃ wM : Fin k → Std.I32,
                                      (∀ s : Fin k, phase_word metaOk = ok (wM s)) ∧
                                      ∀ redM : Std.I32,
                                        [redM.val] = sem.allreduceMin (fun s => [(wM s).val]) r →
                                        ∃ passedM, phase_passed redM = ok passedM ∧
                                          (passedM = false → ∃ _ : ∃ _ : Fin k, metaOk = false, onResult .empty .err) ∧
                                          (passedM = true → ∃ _ : ∀ _ : Fin k, metaOk = true,
                                            ∃ hn1024 : nvals.val ≤ 1024,
                                            ∃ he1024 : erank.val ≤ 1024,
                                              let nU := castUsizeOfLe1024 nvals hn1024
                                              let erU := castUsizeOfLe1024 erank he1024
                                              let afterExtra (extra : Slice Std.U64) (extraAttr : Bool) : Prop :=
                                                readAgreedAttrPhaseStage sem r (some nU) nU
                                                  (fun o => onResult .empty (leafOutcomeOfAttr o))
                                                  (fun global _ _ =>
                                                    readAgreedAttrPhaseStage sem r none 1024#usize
                                                      (fun o => onResult .empty (leafOutcomeOfAttr o))
                                                      (fun grid _ _ =>
                                                        readAgreedAttrPhaseStage sem r (some nU) nU
                                                          (fun o => onResult .empty (leafOutcomeOfAttr o))
                                                          (fun perm _ _ =>
                                                            ∃ ec bf comb2 vs g p,
                                                              FormatKernel.element_count_u64_two global extra = ok ec ∧
                                                              shape_bytes_fit ec true width = ok bf ∧
                                                              SchemaKernel.combined_rank_in_range
                                                                (UScalar.cast .U64 global.len)
                                                                (UScalar.cast .U64 extra.len) = ok comb2 ∧
                                                              FormatKernel.valid_shape global = ok vs ∧
                                                              SchemaKernel.check_writer_grid grid nU = ok g ∧
                                                              FormatKernel.is_permutation perm nU = ok p ∧
                                                              let shapeOk := bf && comb2 && vs &&
                                                                (match (generalizing := false) g with | .Ok () => true | _ => false) && p
                                                              agreePhaseStage sem r (fun _ => shapeOk)
                                                                (fun _ => onResult .empty .err)
                                                                (fun _ =>
                                                                  readLeafPostShapeStage sem r kind nameMode val
                                                                    ver commit code width global extra grid perm extraAttr onResult))))
                                              (if 0 < erank.val then
                                                readAgreedAttrPhaseStage sem r (some erU) erU
                                                  (fun o => onResult .empty (leafOutcomeOfAttr o))
                                                  (fun extra _ _ => afterExtra extra true)
                                              else
                                                ∀ (existsQueryOk existsFlags : Fin k → Bool),
                                                  agreedQueryStage sem r existsQueryOk (onResult .empty .err)
                                                    (∃ wEx : Fin k → Std.I32,
                                                      (∀ s, phase_word (existsFlags s) = ok (wEx s)) ∧
                                                      ∀ minEx maxEx : Std.I32,
                                                        [minEx.val] = sem.allreduceMin (fun s => [(wEx s).val]) r →
                                                        [maxEx.val] = sem.allreduceMax (fun s => [(wEx s).val]) r →
                                                        ∃ allEx mixEx,
                                                          collective_state_flags minEx maxEx = ok (allEx, mixEx) ∧
                                                          if mixEx then onResult .empty .err
                                                          else
                                                            agreePhaseStage sem r (fun _ => !allEx)
                                                              (fun _ => onResult .empty .err)
                                                              (fun _ =>
                                                                ∀ noExtra : Slice Std.U64, noExtra.val = [] →
                                                                  afterExtra noExtra false))))
                                match kind with
                                | .parallel =>
                                    agreePhaseStage sem r (fun _ => scalarOk) (fun _ => onResult .empty .err)
                                      (fun _ =>
                                        let ranksFit := decide (nvals.val ≤ Usize.max ∧ erank.val ≤ Usize.max)
                                        agreePhaseStage sem r (fun _ => ranksFit) (fun _ => onResult .empty .err)
                                          (fun _ => afterParallelGates))
                                | .session => afterParallelGates)))))) := by
  exact readLeafMetadataStage_holds sem r kind nameMode val
    (onResult := fun _ o =>
      match o with
      | .ok md rec =>
          ValidLeafMetadata md ∧ rec = md.record ∧
          Hdf5TreeWalk.readLeafMetadata ⟨md, true, false, false, false, false, false⟩ = .ok rec
      | .aborted =>
          ∀ m, Hdf5TreeWalk.readLeafMetadata ⟨m, true, true, false, false, false, false⟩ = .aborted
      | .err | .unsupportedScalar _ | .allocationFailed _ | .native _ =>
          ∀ m, Hdf5TreeWalk.readLeafMetadata ⟨m, false, false, false, false, false, false⟩ = .err)
    (fun _ o hno => by
      cases o with
      | ok m rec => exact absurd rfl (hno m rec)
      | aborted => intro m; rfl
      | err => intro m; rfl
      | unsupportedScalar _ => intro m; rfl
      | allocationFailed _ => intro m; rfl
      | native _ => intro m; rfl)
    (fun _ m hValid => ⟨hValid, rfl, by unfold Hdf5TreeWalk.readLeafMetadata; simp [hValid]⟩)

/-! ## 3. `Hdf5TreeWalk.enter` (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`) -/

private lemma leafBytes_le_usize_max (m : Metadata) (h : ValidLeafMetadata m) :
    (m.global.length + m.extra.length) * 8 + (m.grid.length + m.permutation.length) * 8 ≤ Usize.max := by
  have hU := usize_max_ge
  have hcomb : m.global.length + m.extra.length ≤ 1024 := h.2.2.2.2.1
  have hgr : m.grid.length ≤ m.global.length := h.2.2.2.2.2.2.2.2.2.1
  have hpm : m.permutation.length = m.global.length := by
    have hpi := h.2.2.2.2.2.2.2.2.2.2.2.2.1
    unfold IoFormat.isPermutationImpl at hpi
    simp only [Bool.and_eq_true, beq_iff_eq] at hpi
    exact hpi.1.1
  omega

private def usizeOfBound (n : ℕ) (h : n ≤ Usize.max) : Std.Usize :=
  UScalar.ofNatCore n (by
    have hlt : Usize.max < 2 ^ System.Platform.numBits := by
      rw [usize_max_eq]; exact Nat.sub_lt (Nat.two_pow_pos _) (by decide)
    change n < 2 ^ System.Platform.numBits; omega)

private lemma usizeOfBound_val (n : ℕ) (h : n ≤ Usize.max) :
    (usizeOfBound n h).val = n := rfl

private lemma enter_group_ok {lim : TreeLimits} {s : Cursor k} {v : Visit k}
    (hagree : v.agreed = true) (hhard : v.hard = true)
    (hpath : validPathImpl v.path = true) (hparent : v.path.dropLast = parentPath s)
    (hbytes : s.used + (String.intercalate "/" v.path).utf8ByteSize ≤ lim.bytes)
    (hfresh : ∀ q, v.ids q ∉ s.seen q)
    (hcap : (s.seen 0).length < lim.objects)
    (hkind : v.kind = .group)
    (hopen : ∀ q, v.opened q = .opened)
    (hchild : (s.seen 0).length + 1 + v.childCount ≤ lim.objects)
    (hcount : v.countAgreed = true) :
    Hdf5TreeWalk.enter lim s v =
      .ok { seen := fun q => v.ids q :: s.seen q
            used := s.used + (String.intercalate "/" v.path).utf8ByteSize
            entries := s.entries
            stack := (v.path, v.closeFailed) :: s.stack } := by
  unfold Hdf5TreeWalk.enter
  have h1 : (!v.agreed || !v.hard || !validPathImpl v.path || v.path.dropLast != parentPath s) = false := by
    simp [hagree, hhard, hpath, hparent]
  have h2 : ¬ (s.used + (String.intercalate "/" v.path).utf8ByteSize > lim.bytes ∨
      missingFresh s v ∨ (s.seen 0).length ≥ lim.objects) := by
    rintro (hb | ⟨q, hq⟩ | hc)
    · omega
    · exact hfresh q hq
    · omega
  have hacq : Hdf5TreeWalk.acquire v.opened = .ok () := by
    unfold Hdf5TreeWalk.acquire; simp [hopen]
  simp only [h1, Bool.false_eq_true, ↓reduceIte, h2, hkind, hacq, Hdf5TreeWalk.Result.bind]
  have h3 : v.childCount ≤ lim.objects - ((s.seen 0).length + 1) := by omega
  simp [hcount, h3]

private lemma enter_dataset_ok {lim : TreeLimits} {s : Cursor k} {v : Visit k} {m : Metadata}
    (hagree : v.agreed = true) (hhard : v.hard = true)
    (hpath : validPathImpl v.path = true) (hparent : v.path.dropLast = parentPath s)
    (hbytes : s.used + (String.intercalate "/" v.path).utf8ByteSize ≤ lim.bytes)
    (hfresh : ∀ q, v.ids q ∉ s.seen q)
    (hcap : (s.seen 0).length < lim.objects)
    (hkind : v.kind = .dataset ⟨m, true, false, false, false, false, false⟩)
    (hvalid : ValidLeafMetadata m)
    (hopen : ∀ q, v.opened q = .opened)
    (hleafBytes : s.used + (String.intercalate "/" v.path).utf8ByteSize +
      (m.global.length + m.extra.length) * 8 + (m.grid.length + m.permutation.length) * 8 ≤ lim.bytes)
    (hch0 : v.childCount = 0) (hclose : v.closeFailed = false) :
    Hdf5TreeWalk.enter lim s v =
      .ok { seen := fun q => v.ids q :: s.seen q
            used := s.used + (String.intercalate "/" v.path).utf8ByteSize +
              (m.global.length + m.extra.length) * 8 + (m.grid.length + m.permutation.length) * 8
            entries := s.entries ++ [(v.path, m.record.metadata)]
            stack := (v.path, false) :: s.stack } := by
  unfold Hdf5TreeWalk.enter
  have h1 : (!v.agreed || !v.hard || !validPathImpl v.path || v.path.dropLast != parentPath s) = false := by
    simp [hagree, hhard, hpath, hparent]
  have h2 : ¬ (s.used + (String.intercalate "/" v.path).utf8ByteSize > lim.bytes ∨
      missingFresh s v ∨ (s.seen 0).length ≥ lim.objects) := by
    rintro (hb | ⟨q, hq⟩ | hc)
    · omega
    · exact hfresh q hq
    · omega
  have hacq : Hdf5TreeWalk.acquire v.opened = .ok () := by
    unfold Hdf5TreeWalk.acquire; simp [hopen]
  have hrlm : Hdf5TreeWalk.readLeafMetadata ⟨m, true, false, false, false, false, false⟩ = .ok m.record := by
    unfold Hdf5TreeWalk.readLeafMetadata; simp [hvalid]
  simp only [h1, Bool.false_eq_true, ↓reduceIte, h2, hkind, hacq, hrlm, Hdf5TreeWalk.Result.bind]
  have hcost : s.used + (String.intercalate "/" v.path).utf8ByteSize +
      (m.record.spatialRank + m.record.extraRank) * 8 + m.record.provenanceBytes ≤ lim.bytes := by
    unfold Metadata.record; omega
  rw [ite_eq_left ⟨hcost, hch0⟩]
  simp [Hdf5TreeWalk.Result.close, hclose, Metadata.record]

/-- Pre-path stages of `Hdf5FileSession::walk` (`tree.rs:47-63`):
1. `H5Lget_name_by_idx` + `0 < len ≤ 255` (`agree_phase`);
2. `agree_session_descriptor` on component bytes (`agreeSessionKey_final`);
3. `str::from_utf8` on the agreed component (`agree_phase`);
4. build the child path from the current group's path and that component, separated by `/`
   except at the root. -/
def enterPrePathStage (sem : MpiSemantics k) (r : Fin k) (s : Cursor k)
    (onErr : Prop)
    (onPath : (pathBytes : Slice Std.U8) →
      (hUtf8 : ByteArray.IsValidUTF8 ⟨(toBytes pathBytes).toArray⟩) →
      let path : Path := (String.fromUTF8 ⟨(toBytes pathBytes).toArray⟩ hUtf8).splitOn "/"
      path.dropLast = parentPath s →
      (String.intercalate "/" path).utf8ByteSize = pathBytes.length → Prop) : Prop :=
  ∀ (nameLenRes : Fin k → Option Std.Usize),
    agreePhaseStage sem r
      (fun q => match nameLenRes q with | some n => decide (0 < n.val ∧ n.val ≤ 255) | none => false)
      (fun _ => onErr)
      (fun _ =>
        ∀ (compBytes : Fin k → Slice Std.U8),
          (∀ q, (nameLenRes q).map (·.val) = some (compBytes q).length) →
          agreeSessionDescStage sem r compBytes onErr
            (fun _ =>
              agreePhaseStage sem r (fun q => decide (ByteArray.IsValidUTF8 ⟨(toBytes (compBytes q)).toArray⟩))
                (fun _ => onErr)
                (fun _ =>
                  ∀ (pathBytes : Slice Std.U8)
                    (hUtf8 : ByteArray.IsValidUTF8 ⟨(toBytes pathBytes).toArray⟩),
                    let groupPath := String.intercalate "/" (parentPath s)
                    toBytes pathBytes = (if groupPath.isEmpty then [] else (groupPath ++ "/").toByteArray.data.toList) ++
                      toBytes (compBytes r) →
                    let path : Path := (String.fromUTF8 ⟨(toBytes pathBytes).toArray⟩ hUtf8).splitOn "/"
                    (hParent : path.dropLast = parentPath s) →
                    (hLen : (String.intercalate "/" path).utf8ByteSize = pathBytes.length) →
                    onPath pathBytes hUtf8 hParent hLen)))

private theorem enterPrePathStage_holds (sem : MpiSemantics k) (r : Fin k) (s : Cursor k)
    {onErr : Prop}
    {onPath : (pathBytes : Slice Std.U8) →
      (hUtf8 : ByteArray.IsValidUTF8 ⟨(toBytes pathBytes).toArray⟩) →
      let path : Path := (String.fromUTF8 ⟨(toBytes pathBytes).toArray⟩ hUtf8).splitOn "/"
      path.dropLast = parentPath s →
      (String.intercalate "/" path).utf8ByteSize = pathBytes.length → Prop}
    (hErr : onErr) (hPath : ∀ pb hU hP hL, onPath pb hU hP hL) :
    enterPrePathStage sem r s onErr onPath := by
  intro nameLenRes
  apply agreePhaseStage_holds sem r _ (fun _ => hErr)
  intro _ compBytes _
  apply agreeSessionDescStage_holds sem r compBytes hErr
  intro _
  apply agreePhaseStage_holds sem r _ (fun _ => hErr)
  intro _ pb hU
  dsimp only
  intro _ hP hL
  exact hPath pb hU hP hL

/-- Kind + identity stages of `Hdf5FileSession::walk` (`tree.rs:73-86`):
`agreed_link_kind(..., Group)`, optional `check_kind(..., Dataset)`, and `identity` (`agreed_query`)
binding `ids : Fin k → ObjId` only on success. -/
def enterKindIdStage (sem : MpiSemantics k) (r : Fin k) (onErr : Prop)
    (onKindId : Bool → (Fin k → ObjId) → Prop) : Prop :=
  ∀ (isGroupRes : Fin k → Option Bool),
    agreePhaseStage sem r (fun q => (isGroupRes q).isSome) (fun _ => onErr)
      (fun hGrpSome =>
        let isGrp : Fin k → Bool := fun q => (isGroupRes q).get (hGrpSome q)
        ∀ (grpByte : Fin k → Slice Std.U8),
          (∀ q, toBytes (grpByte q) = [if isGrp q then 1 else 0]) →
          agreeSessionDescStage sem r grpByte onErr
            (fun _ =>
              let afterKind : Prop :=
                ∀ (idRes : Fin k → Option ObjId),
                  agreePhaseStage sem r (fun q => (idRes q).isSome) (fun _ => onErr)
                    (fun hIdSome => onKindId (isGrp r) (fun q => (idRes q).get (hIdSome q)))
              if isGrp r then afterKind
              else
                ∀ (isDatasetRes : Fin k → Option Bool),
                  agreePhaseStage sem r (fun q => isDatasetRes q == some true)
                    (fun _ => onErr) (fun _ => afterKind)))

private theorem enterKindIdStage_holds (sem : MpiSemantics k) (r : Fin k)
    {onErr : Prop} {onKindId : Bool → (Fin k → ObjId) → Prop}
    (hErr : onErr) (hOk : ∀ isGroup ids, onKindId isGroup ids) :
    enterKindIdStage sem r onErr onKindId := by
  intro isGroupRes
  apply agreePhaseStage_holds sem r _ (fun _ => hErr)
  intro hGrpSome
  dsimp only
  intro grpByte _
  apply agreeSessionDescStage_holds sem r grpByte hErr
  intro _
  have hAfter :
      ∀ (idRes : Fin k → Option ObjId),
        agreePhaseStage sem r (fun q => (idRes q).isSome) (fun _ => onErr)
          (fun hIdSome => onKindId ((isGroupRes r).get (hGrpSome r)) (fun q => (idRes q).get (hIdSome q))) := by
    intro idRes
    exact agreePhaseStage_holds sem r _ (fun _ => hErr) (fun hIdSome => hOk _ _)
  split_ifs
  · exact hAfter
  · intro isDatasetRes
    exact agreePhaseStage_holds sem r _ (fun _ => hErr) (fun _ => hAfter)

/-- Dataset branch of `Hdf5FileSession::walk` (`tree.rs:109-138`):
`collective_handle_phase(dataset_open)` -> `readLeafMetadataStage` (`.session`, `.path`) ->
`close_hdf5_resources` **BEFORE** metadata `tree_add_bytes` -> separate `out.try_reserve(1)` exit. -/
def enterDatasetBranchStage (sem : MpiSemantics k) (maxBytes : Std.Usize)
    (s : Cursor k) (pathsU : Std.Usize) (path : Path) (ids : Fin k → ObjId) (r : Fin k)
    (onResult : Hdf5TreeWalk.Result (Cursor k) → Prop) : Prop :=
  ∀ (opened : Fin k → Handle) (val : ℕ),
    ((∃ q, opened q = .wrapperAbort) → onResult .aborted) ∧
    ((∀ q, opened q ≠ .wrapperAbort) →
      ∃ wO : Fin k → Std.I32,
        (∀ q, phase_word (opened q == .opened) = ok (wO q)) ∧
        ∀ minO maxO : Std.I32,
          [minO.val] = sem.allreduceMin (fun q => [(wO q).val]) r →
          [maxO.val] = sem.allreduceMax (fun q => [(wO q).val]) r →
          ∃ allO mixO,
            collective_state_flags minO maxO = ok (allO, mixO) ∧
            if mixO then onResult .aborted
            else if !allO then onResult .err
            else
              readLeafMetadataStage sem r .session .path val
                (fun slots leafOut =>
                  match leafOut with
                  | .aborted => onResult .aborted
                  | .err | .unsupportedScalar _ | .allocationFailed _ | .native _ =>
                      closeLeafSlotsStage sem r (onResult .aborted) (onResult .err) (walkLeafSlots slots)
                  | .ok md rec =>
                      closeLeafSlotsStage sem r (onResult .aborted)
                          (∃ leafBytesU : Std.Usize,
                            leafBytesU.val = (md.global.length + md.extra.length) * 8 +
                              (md.grid.length + md.permutation.length) * 8 ∧
                            ∃ costOpt : Option Std.Usize,
                              tree_add_bytes pathsU leafBytesU maxBytes = ok costOpt ∧
                              agreePhaseStage sem r (fun _ => costOpt.isSome)
                                (fun _ => onResult .err)
                                (fun _ =>
                                  ∀ costU : Std.Usize, costOpt = some costU →
                                    ∀ (outAllocOk : Fin k → Bool),
                                      agreePhaseStage sem r outAllocOk
                                        (fun _ => onResult .err)
                                        (fun _ =>
                                          onResult (.ok {
                                            seen := fun q => ids q :: s.seen q
                                            used := costU.val
                                            entries := s.entries ++ [(path, rec.metadata)]
                                            stack := (path, false) :: s.stack }))))
                          (walkLeafSlots slots)))

private theorem enterDatasetBranchStage_holds (sem : MpiSemantics k) (lim : TreeLimits)
    (maxBytes : Std.Usize) (hmaxBytes : maxBytes.val = lim.bytes)
    (s : Cursor k) (pathsU : Std.Usize) (path : Path) (ids : Fin k → ObjId)
    (hPathsValEq : pathsU.val = s.used + (String.intercalate "/" path).utf8ByteSize)
    (r : Fin k) {onResult : Hdf5TreeWalk.Result (Cursor k) → Prop}
    (hErr : onResult .err) (hAbort : onResult .aborted)
    (hOkDataset : ∀ (m : Metadata), ValidLeafMetadata m →
      s.used + (String.intercalate "/" path).utf8ByteSize +
        (m.global.length + m.extra.length) * 8 + (m.grid.length + m.permutation.length) * 8 ≤ lim.bytes →
      onResult (.ok {
        seen := fun q => ids q :: s.seen q
        used := s.used + (String.intercalate "/" path).utf8ByteSize +
          (m.global.length + m.extra.length) * 8 + (m.grid.length + m.permutation.length) * 8
        entries := s.entries ++ [(path, m.record.metadata)]
        stack := (path, false) :: s.stack })) :
    enterDatasetBranchStage sem maxBytes s pathsU path ids r onResult := by
  intro opened val
  obtain ⟨_, hNoWa⟩ := acquire_final sem opened r
  refine ⟨fun _ => hAbort, fun hno => ?_⟩
  obtain ⟨wO, hwO, hstO⟩ := hNoWa hno
  refine ⟨wO, hwO, fun minO maxO hminO hmaxO => ?_⟩
  obtain ⟨allO, mixO, hflO, _⟩ := hstO minO maxO hminO hmaxO
  refine ⟨allO, mixO, hflO, ?_⟩
  split_ifs
  · exact hAbort
  · exact hErr
  · apply readLeafMetadataStage_holds sem r .session .path val
    · intro slots o hnoOk
      cases o with
      | ok m rec => exact absurd rfl (hnoOk m rec)
      | aborted => exact hAbort
      | err | unsupportedScalar _ | allocationFailed _ | native _ =>
        exact closeLeafSlotsStage_holds sem r hAbort hErr (walkLeafSlots slots)
    · intro slots m hValid
      apply closeLeafSlotsStage_holds sem r hAbort _ (walkLeafSlots slots)
      have hlbLe : (m.global.length + m.extra.length) * 8 + (m.grid.length + m.permutation.length) * 8 ≤ Usize.max :=
        leafBytes_le_usize_max m hValid
      let leafBytesU := usizeOfBound _ hlbLe
      obtain ⟨costOpt, hcostOpt, hcostSome, hcostVal⟩ := tree_add_bytes_spec pathsU leafBytesU maxBytes
      refine ⟨leafBytesU, usizeOfBound_val _ hlbLe, costOpt, hcostOpt, ?_⟩
      apply agreePhaseStage_holds sem r _ (fun _ => hErr)
      intro hCostAll costU hCostEq outAllocOk
      have hCostLe : s.used + (String.intercalate "/" path).utf8ByteSize +
          (m.global.length + m.extra.length) * 8 + (m.grid.length + m.permutation.length) * 8 ≤ lim.bytes := by
        have h1 := hCostAll r
        rw [hcostSome, hPathsValEq, usizeOfBound_val, hmaxBytes] at h1
        have := of_decide_eq_true h1; omega
      have hCostValEq : costU.val = s.used + (String.intercalate "/" path).utf8ByteSize +
          (m.global.length + m.extra.length) * 8 + (m.grid.length + m.permutation.length) * 8 := by
        have := hcostVal costU hCostEq
        rw [hPathsValEq, usizeOfBound_val] at this; omega
      apply agreePhaseStage_holds sem r outAllocOk (fun _ => hErr)
      intro _
      rw [hCostValEq]
      exact hOkDataset m hValid hCostLe

/-- Staged model of one child step inside `Hdf5FileSession::walk`
(`hdf5_io/session/tree.rs:47-139`), exposing all 7 tree-walk kernels syntactically without
pre-binding path/ids/childCount or duplicating dataset/pre-path boilerplate. -/
def enterStage (sem : MpiSemantics k) (_lim : TreeLimits)
    (maxObjects maxBytes : Std.Usize) (s : Cursor k) (usedU seenLenU : Std.Usize) (r : Fin k)
    (onResult : Hdf5TreeWalk.Result (Cursor k) → Prop) : Prop :=
  enterPrePathStage sem r s (onResult .err)
    (fun pathBytes hUtf8 _hParent _hPathLen =>
      let path : Path := (String.fromUTF8 ⟨(toBytes pathBytes).toArray⟩ hUtf8).splitOn "/"
      ∃ pathOk : Bool,
        valid_hdf5_path_bytes pathBytes = ok pathOk ∧
        ∃ wP : Fin k → Std.I32,
          (∀ q : Fin k, phase_word pathOk = ok (wP q)) ∧
          ∀ redP : Std.I32,
            [redP.val] = sem.allreduceMin (fun q => [(wP q).val]) r →
            ∃ passedP, phase_passed redP = ok passedP ∧
              (passedP = false → ∃ _ : ∃ _ : Fin k, pathOk = false, onResult .err) ∧
              (passedP = true → ∃ _ : ∀ _ : Fin k, pathOk = true,
                ∃ pathsOpt : Option Std.Usize,
                  tree_add_bytes usedU pathBytes.len maxBytes = ok pathsOpt ∧
                  agreePhaseStage sem r (fun _ => pathsOpt.isSome) (fun _ => onResult .err)
                    (fun _ =>
                      ∀ pathsU : Std.Usize, pathsOpt = some pathsU →
                        enterKindIdStage sem r (onResult .err)
                          (fun isGroup ids =>
                            ∃ capOk : Bool,
                              tree_admit_object seenLenU true maxObjects = ok capOk ∧
                              if !capOk then
                                agreePhaseStage sem r (fun _ => false) (fun _ => onResult .err) (fun _ => onResult .err)
                              else
                                ∃ admitted : Fin k → Bool,
                                  (∀ q, tree_admit_object seenLenU (decide (ids q ∉ s.seen q)) maxObjects = ok (admitted q)) ∧
                                  agreePhaseStage sem r admitted (fun _ => onResult .err)
                                    (fun _ =>
                                      ∃ seenNextU : Std.Usize,
                                        seenNextU.val = seenLenU.val + 1 ∧
                                        if isGroup then
                                          ∀ (opened : Fin k → Handle) (closeFailed : Bool),
                                            ((∃ q, opened q = .wrapperAbort) → onResult .aborted) ∧
                                            ((∀ q, opened q ≠ .wrapperAbort) →
                                              ∃ wO : Fin k → Std.I32,
                                                (∀ q, phase_word (opened q == .opened) = ok (wO q)) ∧
                                                ∀ minO maxO : Std.I32,
                                                  [minO.val] = sem.allreduceMin (fun q => [(wO q).val]) r →
                                                  [maxO.val] = sem.allreduceMax (fun q => [(wO q).val]) r →
                                                  ∃ allO mixO,
                                                    collective_state_flags minO maxO = ok (allO, mixO) ∧
                                                    if mixO then onResult .aborted
                                                    else if !allO then onResult .err
                                                    else
                                                      ∀ (countRes : Fin k → Option Std.U64),
                                                        agreePhaseStage sem r (fun q => (countRes q).isSome)
                                                          (fun _ => closeGroupStage sem r (fun _ => !closeFailed)
                                                            (fun _ => onResult .aborted) (fun _ => onResult .err))
                                                          (fun hSome =>
                                                            let countU64 : Fin k → Std.U64 := fun q => (countRes q).get (hSome q)
                                                            ∀ countBytes : Fin k → Slice Std.U8,
                                                              (∀ q, toBytes (countBytes q) = (core.num.U64.to_le_bytes (countU64 q)).val.map (fun b => UInt8.ofNat b.val)) →
                                                              agreeSessionDescStage sem r countBytes
                                                                (closeGroupStage sem r (fun _ => !closeFailed)
                                                                  (fun _ => onResult .aborted) (fun _ => onResult .err))
                                                                (fun _ =>
                                                                  ∃ within : Bool,
                                                                    tree_child_count_within_bound (countU64 r) seenNextU maxObjects = ok within ∧
                                                                    agreePhaseStage sem r (fun _ => within)
                                                                      (fun _ => closeGroupStage sem r (fun _ => !closeFailed)
                                                                        (fun _ => onResult .aborted) (fun _ => onResult .err))
                                                                      (fun _ =>
                                                                        onResult (.ok {
                                                                          seen := fun q => ids q :: s.seen q
                                                                          used := pathsU.val
                                                                          entries := s.entries
                                                                          stack := (path, closeFailed) :: s.stack })))))
                                        else
                                          enterDatasetBranchStage sem maxBytes s pathsU path ids r onResult)))))

private theorem enterStage_holds (sem : MpiSemantics k) (lim : TreeLimits)
    (maxObjects maxBytes : Std.Usize)
    (hmaxObj : maxObjects.val = lim.objects) (hmaxBytes : maxBytes.val = lim.bytes)
    (s : Cursor k) (usedU seenLenU : Std.Usize)
    (hused : usedU.val = s.used) (hseenLen : ∀ q, (s.seen q).length = seenLenU.val) (r : Fin k)
    {onResult : Hdf5TreeWalk.Result (Cursor k) → Prop}
    (hErr : onResult .err) (hAbort : onResult .aborted)
    (hOkGroup : ∀ (path : Path) (ids : Fin k → ObjId) (closeFailed : Bool) (countU64 : ℕ),
      validPathImpl path = true → path.dropLast = parentPath s →
      s.used + (String.intercalate "/" path).utf8ByteSize ≤ lim.bytes →
      (∀ q, ids q ∉ s.seen q) → (s.seen 0).length < lim.objects →
      (s.seen 0).length + 1 + countU64 ≤ lim.objects →
      onResult (.ok {
        seen := fun q => ids q :: s.seen q
        used := s.used + (String.intercalate "/" path).utf8ByteSize
        entries := s.entries
        stack := (path, closeFailed) :: s.stack }))
    (hOkDataset : ∀ (path : Path) (ids : Fin k → ObjId) (m : Metadata),
      validPathImpl path = true → path.dropLast = parentPath s →
      s.used + (String.intercalate "/" path).utf8ByteSize ≤ lim.bytes →
      (∀ q, ids q ∉ s.seen q) → (s.seen 0).length < lim.objects →
      ValidLeafMetadata m →
      s.used + (String.intercalate "/" path).utf8ByteSize +
        (m.global.length + m.extra.length) * 8 + (m.grid.length + m.permutation.length) * 8 ≤ lim.bytes →
      onResult (.ok {
        seen := fun q => ids q :: s.seen q
        used := s.used + (String.intercalate "/" path).utf8ByteSize +
          (m.global.length + m.extra.length) * 8 + (m.grid.length + m.permutation.length) * 8
        entries := s.entries ++ [(path, m.record.metadata)]
        stack := (path, false) :: s.stack })) :
    enterStage sem lim maxObjects maxBytes s usedU seenLenU r onResult := by
  unfold enterStage
  apply enterPrePathStage_holds sem r s hErr
  intro pathBytes hUtf8 hParent hPathLen
  let path : Path := (String.fromUTF8 ⟨(toBytes pathBytes).toArray⟩ hUtf8).splitOn "/"
  have hvp : valid_hdf5_path_bytes pathBytes = ok (validPathImpl path) :=
    Hdf5ControlsRefinement.valid_hdf5_path_bytes_validPathImpl_final pathBytes hUtf8
  refine ⟨validPathImpl path, hvp, ?_⟩
  apply agreePhaseStage_holds sem r (fun _ => validPathImpl path) (fun _ => hErr)
  intro hPathOkAll
  have hPathOk : validPathImpl path = true := hPathOkAll r
  obtain ⟨pathsOpt, hpathsOpt, hpathsSome, hpathsVal⟩ := tree_add_bytes_spec usedU pathBytes.len maxBytes
  refine ⟨pathsOpt, hpathsOpt, ?_⟩
  apply agreePhaseStage_holds sem r _ (fun _ => hErr)
  intro hPathsAll pathsU hPathsEq
  have hPathsLe : s.used + (String.intercalate "/" path).utf8ByteSize ≤ lim.bytes := by
    have h1 := hPathsAll r
    rw [hpathsSome, hused, Slice.len_val, hmaxBytes, ← hPathLen] at h1
    exact of_decide_eq_true h1
  have hPathsValEq : pathsU.val = s.used + (String.intercalate "/" path).utf8ByteSize := by
    have := hpathsVal pathsU hPathsEq
    rw [hused, Slice.len_val, ← hPathLen] at this
    exact this
  apply enterKindIdStage_holds sem r hErr
  intro isGroup ids
  refine ⟨decide (seenLenU.val < maxObjects.val), by simpa using tree_admit_object_spec seenLenU true maxObjects, ?_⟩
  by_cases hcap : seenLenU.val < maxObjects.val
  · simp only [hcap, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    refine ⟨fun q => decide (seenLenU.val < maxObjects.val) && decide (ids q ∉ s.seen q),
      fun q => tree_admit_object_spec seenLenU _ maxObjects, ?_⟩
    apply agreePhaseStage_holds sem r _ (fun _ => hErr)
    intro hAdmAll
    have hFresh : ∀ q, ids q ∉ s.seen q := by
      intro q
      have hq := hAdmAll q
      simp only [hcap, decide_true, Bool.true_and, decide_eq_true_eq] at hq
      exact hq
    have hCap0 : (s.seen 0).length < lim.objects := by rw [hseenLen 0, ← hmaxObj]; exact hcap
    have hNextLe : seenLenU.val + 1 ≤ Usize.max := by
      have := usize_val_le_max maxObjects; omega
    let seenNextU := usizeOfBound (seenLenU.val + 1) hNextLe
    refine ⟨seenNextU, usizeOfBound_val _ hNextLe, ?_⟩
    split_ifs
    · intro opened closeFailed
      obtain ⟨_, hNoWa⟩ := acquire_final sem opened r
      refine ⟨fun _ => hAbort, fun hno => ?_⟩
      obtain ⟨wO, hwO, hstO⟩ := hNoWa hno
      refine ⟨wO, hwO, fun minO maxO hminO hmaxO => ?_⟩
      obtain ⟨allO, mixO, hflO, _⟩ := hstO minO maxO hminO hmaxO
      refine ⟨allO, mixO, hflO, ?_⟩
      split_ifs
      · exact hAbort
      · exact hErr
      · intro countRes
        apply agreePhaseStage_holds sem r (fun q => (countRes q).isSome)
        · intro _; exact closeGroupStage_holds sem r _ (fun _ => hAbort) (fun _ => hErr)
        · intro hSome countBytes _
          apply agreeSessionDescStage_holds sem r countBytes
            (closeGroupStage_holds sem r _ (fun _ => hAbort) (fun _ => hErr))
          intro _
          let c := (countRes r).get (hSome r)
          refine ⟨decide (seenNextU.val ≤ maxObjects.val ∧ c.val ≤ maxObjects.val - seenNextU.val),
            tree_child_count_within_bound_spec c seenNextU maxObjects, ?_⟩
          apply agreePhaseStage_holds sem r _
          · intro _; exact closeGroupStage_holds sem r _ (fun _ => hAbort) (fun _ => hErr)
          · intro hWithin
            have hw := of_decide_eq_true (hWithin r)
            have hChild : (s.seen 0).length + 1 + c.val ≤ lim.objects := by
              rw [hseenLen 0, ← hmaxObj]
              have hnv : seenNextU.val = seenLenU.val + 1 := usizeOfBound_val _ hNextLe
              omega
            rw [hPathsValEq]
            exact hOkGroup path ids closeFailed c.val hPathOk hParent hPathsLe hFresh hCap0 hChild
    · exact enterDatasetBranchStage_holds sem lim maxBytes hmaxBytes s pathsU path ids hPathsValEq r hErr hAbort
        (fun m hValid hlb => hOkDataset path ids m hPathOk hParent hPathsLe hFresh hCap0 hValid hlb)
  · simp only [hcap, decide_false, Bool.not_false, ↓reduceIte]
    exact agreePhaseStage_holds sem r (fun _ => false) (fun _ => hErr) (fun _ => hErr)

/-- **`Hdf5TreeWalk.enter`** (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`):
composes EVERY stage in exact Rust order (`H5Lget_name_by_idx` -> `agree_session_descriptor` ->
UTF-8 -> `valid_hdf5_path_bytes` -> `tree_add_bytes` -> `agreed_link_kind`/`check_kind` ->
`identity` -> capacity-first `tree_admit_object` before `seen.insert` -> `collective_handle_phase` ->
native `u64` `read_group_link_count` OR `read_leaf_metadata` + `close_hdf5_resources` BEFORE
metadata `tree_add_bytes` and separate `out.try_reserve(1)`).
Every reachable outcome equals `Hdf5TreeWalk.enter lim s v` for the matching `v : Visit k`. -/
theorem enter_support (sem : MpiSemantics k) (lim : TreeLimits)
    (maxObjects maxBytes : Std.Usize)
    (hmaxObj : maxObjects.val = lim.objects) (hmaxBytes : maxBytes.val = lim.bytes)
    (s : Cursor k) (usedU seenLenU : Std.Usize)
    (hused : usedU.val = s.used) (hseenLen : ∀ q, (s.seen q).length = seenLenU.val) (r : Fin k) :
    let onResult : Hdf5TreeWalk.Result (Cursor k) → Prop := fun res =>
      match res with
      | .ok t => ∃ v : Visit k, Hdf5TreeWalk.enter lim s v = .ok t
      | .err => ∀ v : Visit k, v.agreed = false → Hdf5TreeWalk.enter lim s v = .err
      | .aborted =>
          ∀ v : Visit k, v.agreed = true → v.hard = true → validPathImpl v.path = true →
            v.path.dropLast = parentPath s →
            s.used + (String.intercalate "/" v.path).utf8ByteSize ≤ lim.bytes →
            (∀ q, v.ids q ∉ s.seen q) → (s.seen 0).length < lim.objects →
            v.kind = .group → (∃ q, v.opened q = .wrapperAbort) →
            Hdf5TreeWalk.enter lim s v = .aborted
    enterPrePathStage sem r s (onResult .err)
      (fun pathBytes hUtf8 _ _ =>
        let path : Path := (String.fromUTF8 ⟨(toBytes pathBytes).toArray⟩ hUtf8).splitOn "/"
        ∃ pathOk : Bool,
          valid_hdf5_path_bytes pathBytes = ok pathOk ∧
          ∃ wP : Fin k → Std.I32,
            (∀ q : Fin k, phase_word pathOk = ok (wP q)) ∧
            ∀ redP : Std.I32,
              [redP.val] = sem.allreduceMin (fun q => [(wP q).val]) r →
              ∃ passedP, phase_passed redP = ok passedP ∧
                (passedP = false → ∃ _ : ∃ _ : Fin k, pathOk = false, onResult .err) ∧
                (passedP = true → ∃ _ : ∀ _ : Fin k, pathOk = true,
                  ∃ pathsOpt : Option Std.Usize,
                    tree_add_bytes usedU pathBytes.len maxBytes = ok pathsOpt ∧
                    agreePhaseStage sem r (fun _ => pathsOpt.isSome) (fun _ => onResult .err)
                      (fun _ =>
                        ∀ pathsU : Std.Usize, pathsOpt = some pathsU →
                          enterKindIdStage sem r (onResult .err)
                            (fun isGroup ids =>
                              ∃ capOk : Bool,
                                tree_admit_object seenLenU true maxObjects = ok capOk ∧
                                if !capOk then
                                  agreePhaseStage sem r (fun _ => false) (fun _ => onResult .err) (fun _ => onResult .err)
                                else
                                  ∃ admitted : Fin k → Bool,
                                    (∀ q, tree_admit_object seenLenU (decide (ids q ∉ s.seen q)) maxObjects = ok (admitted q)) ∧
                                    agreePhaseStage sem r admitted (fun _ => onResult .err)
                                      (fun _ =>
                                        ∃ seenNextU : Std.Usize,
                                          seenNextU.val = seenLenU.val + 1 ∧
                                          if isGroup then
                                            ∀ (opened : Fin k → Handle) (closeFailed : Bool),
                                              ((∃ q, opened q = .wrapperAbort) → onResult .aborted) ∧
                                              ((∀ q, opened q ≠ .wrapperAbort) →
                                                ∃ wO : Fin k → Std.I32,
                                                  (∀ q, phase_word (opened q == .opened) = ok (wO q)) ∧
                                                  ∀ minO maxO : Std.I32,
                                                    [minO.val] = sem.allreduceMin (fun q => [(wO q).val]) r →
                                                    [maxO.val] = sem.allreduceMax (fun q => [(wO q).val]) r →
                                                    ∃ allO mixO,
                                                      collective_state_flags minO maxO = ok (allO, mixO) ∧
                                                      if mixO then onResult .aborted
                                                      else if !allO then onResult .err
                                                      else
                                                        ∀ (countRes : Fin k → Option Std.U64),
                                                          agreePhaseStage sem r (fun q => (countRes q).isSome)
                                                            (fun _ => closeGroupStage sem r (fun _ => !closeFailed)
                                                              (fun _ => onResult .aborted) (fun _ => onResult .err))
                                                            (fun hSome =>
                                                              let countU64 : Fin k → Std.U64 := fun q => (countRes q).get (hSome q)
                                                              ∀ countBytes : Fin k → Slice Std.U8,
                                                                (∀ q, toBytes (countBytes q) = (core.num.U64.to_le_bytes (countU64 q)).val.map (fun b => UInt8.ofNat b.val)) →
                                                                agreeSessionDescStage sem r countBytes
                                                                  (closeGroupStage sem r (fun _ => !closeFailed)
                                                                    (fun _ => onResult .aborted) (fun _ => onResult .err))
                                                                  (fun _ =>
                                                                    ∃ within : Bool,
                                                                      tree_child_count_within_bound (countU64 r) seenNextU maxObjects = ok within ∧
                                                                      agreePhaseStage sem r (fun _ => within)
                                                                        (fun _ => closeGroupStage sem r (fun _ => !closeFailed)
                                                                          (fun _ => onResult .aborted) (fun _ => onResult .err))
                                                                        (fun _ =>
                                                                          onResult (.ok {
                                                                            seen := fun q => ids q :: s.seen q
                                                                            used := pathsU.val
                                                                            entries := s.entries
                                                                            stack := (path, closeFailed) :: s.stack })))))
                                          else
                                            enterDatasetBranchStage sem maxBytes s pathsU path ids r onResult))))) := by
  exact enterStage_holds sem lim maxObjects maxBytes hmaxObj hmaxBytes s usedU seenLenU hused hseenLen r
    (onResult := fun res =>
      match res with
      | .ok t => ∃ v : Visit k, Hdf5TreeWalk.enter lim s v = .ok t
      | .err => ∀ v : Visit k, v.agreed = false → Hdf5TreeWalk.enter lim s v = .err
      | .aborted =>
          ∀ v : Visit k, v.agreed = true → v.hard = true → validPathImpl v.path = true →
            v.path.dropLast = parentPath s →
            s.used + (String.intercalate "/" v.path).utf8ByteSize ≤ lim.bytes →
            (∀ q, v.ids q ∉ s.seen q) → (s.seen 0).length < lim.objects →
            v.kind = .group → (∃ q, v.opened q = .wrapperAbort) →
            Hdf5TreeWalk.enter lim s v = .aborted)
    (fun v hv => by unfold Hdf5TreeWalk.enter; simp [hv])
    (fun v h1 h2 h3 h4 h5 h6 h7 h8 ⟨q, hq⟩ => by
      unfold Hdf5TreeWalk.enter
      have ha : (!v.agreed || !v.hard || !validPathImpl v.path || v.path.dropLast != parentPath s) = false := by
        simp [h1, h2, h3, h4]
      have hb : ¬ (s.used + (String.intercalate "/" v.path).utf8ByteSize > lim.bytes ∨
          missingFresh s v ∨ (s.seen 0).length ≥ lim.objects) := by
        rintro (c1 | ⟨p, hp⟩ | c3)
        · omega
        · exact h6 p hp
        · omega
      have hacq : Hdf5TreeWalk.acquire v.opened = .aborted := (acquire_final sem v.opened r).1 ⟨q, hq⟩
      simp [ha, hb, h8, hacq, Hdf5TreeWalk.Result.bind])
    (fun path ids closeFailed countU64 hp hpar hby hfr hcap hch =>
      ⟨{ path := path, ids := ids, kind := .group, hard := true, agreed := true,
         opened := fun _ => .opened, childCount := countU64, closeFailed := closeFailed },
       enter_group_ok rfl rfl hp hpar hby hfr hcap rfl (fun _ => rfl) hch rfl⟩)
    (fun path ids m hp hpar hby hfr hcap hval hlb =>
      ⟨{ path := path, ids := ids, kind := .dataset ⟨m, true, false, false, false, false, false⟩,
         hard := true, agreed := true, opened := fun _ => .opened, childCount := 0,
         closeFailed := false },
       enter_dataset_ok rfl rfl hp hpar hby hfr hcap rfl hval (fun _ => rfl) hlb rfl rfl⟩)

/-! ## 4. `Hdf5TreeWalk.tick` (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`) -/

/-- Staged `tick` composing the full `enterStage` on `.enter` (NOT delegating via `rfl`!) and
`closeGroupStage` (`close_group`) on `.leave`. -/
def tickStage (sem : MpiSemantics k) (lim : TreeLimits)
    (maxObjects maxBytes : Std.Usize) (s : Cursor k) (usedU seenLenU : Std.Usize)
    (e : Event k) (r : Fin k) (onResult : Hdf5TreeWalk.Result (Cursor k) → Prop) : Prop :=
  match e with
  | .enter _ => enterStage sem lim maxObjects maxBytes s usedU seenLenU r onResult
  | .leave =>
      match s.stack with
      | [] => onResult .err
      | (_, failed) :: rest =>
          closeGroupStage sem r (fun _ => !failed)
            (fun _ => onResult .aborted)
            (fun _ => onResult (.ok { s with stack := rest }))

private theorem tickStage_holds (sem : MpiSemantics k) (lim : TreeLimits)
    (maxObjects maxBytes : Std.Usize)
    (hmaxObj : maxObjects.val = lim.objects) (hmaxBytes : maxBytes.val = lim.bytes)
    (s : Cursor k) (usedU seenLenU : Std.Usize)
    (hused : usedU.val = s.used) (hseenLen : ∀ q, (s.seen q).length = seenLenU.val)
    (e : Event k) (r : Fin k)
    {onResult : Hdf5TreeWalk.Result (Cursor k) → Prop}
    (hErr : onResult .err) (hAbort : onResult .aborted)
    (hOk : ∀ t, (∃ e' : Event k, Hdf5TreeWalk.tick lim s e' = .ok t) → onResult (.ok t)) :
    tickStage sem lim maxObjects maxBytes s usedU seenLenU e r onResult := by
  cases e with
  | enter _ =>
    unfold tickStage
    exact enterStage_holds sem lim maxObjects maxBytes hmaxObj hmaxBytes s usedU seenLenU hused hseenLen r hErr hAbort
      (fun path ids closeFailed countU64 hp hpar hby hfr hcap hch =>
        hOk _ ⟨.enter ⟨path, ids, .group, true, true, fun _ => .opened, countU64, closeFailed, true⟩,
          enter_group_ok rfl rfl hp hpar hby hfr hcap rfl (fun _ => rfl) hch rfl⟩)
      (fun path ids m hp hpar hby hfr hcap hval hlb =>
        hOk _ ⟨.enter ⟨path, ids, .dataset ⟨m, true, false, false, false, false, false⟩,
            true, true, fun _ => .opened, 0, false, true⟩,
          enter_dataset_ok rfl rfl hp hpar hby hfr hcap rfl hval (fun _ => rfl) hlb rfl rfl⟩)
  | leave =>
    unfold tickStage
    cases hst : s.stack with
    | nil => exact hErr
    | cons top rest =>
      rcases top with ⟨p, failed⟩
      apply closeGroupStage_holds sem r (fun _ => !failed) (fun _ => hAbort)
      intro hall
      have hfailF : failed = false := by
        have := hall r; cases failed <;> simp at this ⊢
      exact hOk { s with stack := rest } ⟨.leave, by simp [Hdf5TreeWalk.tick, hst, Hdf5TreeWalk.Result.close, hfailF]⟩

/-- **`Hdf5TreeWalk.tick`** (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`):
composes the full staged `enterStage` on `.enter` (zero `rfl` shortcut!) and `closeGroupStage` on
`.leave`. -/
theorem tick_support (sem : MpiSemantics k) (lim : TreeLimits)
    (maxObjects maxBytes : Std.Usize)
    (hmaxObj : maxObjects.val = lim.objects) (hmaxBytes : maxBytes.val = lim.bytes)
    (s : Cursor k) (usedU seenLenU : Std.Usize)
    (hused : usedU.val = s.used) (hseenLen : ∀ q, (s.seen q).length = seenLenU.val)
    (e : Event k) (r : Fin k) :
    match e with
    | .enter _ =>
        let onResult : Hdf5TreeWalk.Result (Cursor k) → Prop := fun res =>
          match res with
          | .ok t => ∃ v : Visit k, Hdf5TreeWalk.tick lim s (.enter v) = .ok t
          | .err => ∀ v : Visit k, v.agreed = false → Hdf5TreeWalk.tick lim s (.enter v) = .err
          | .aborted => True
        enterPrePathStage sem r s (onResult .err)
          (fun pathBytes hUtf8 _ _ =>
            let path : Path := (String.fromUTF8 ⟨(toBytes pathBytes).toArray⟩ hUtf8).splitOn "/"
            ∃ pathOk : Bool,
              valid_hdf5_path_bytes pathBytes = ok pathOk ∧
              ∃ wP : Fin k → Std.I32,
                (∀ q : Fin k, phase_word pathOk = ok (wP q)) ∧
                ∀ redP : Std.I32,
                  [redP.val] = sem.allreduceMin (fun q => [(wP q).val]) r →
                  ∃ passedP, phase_passed redP = ok passedP ∧
                    (passedP = false → ∃ _ : ∃ _ : Fin k, pathOk = false, onResult .err) ∧
                    (passedP = true → ∃ _ : ∀ _ : Fin k, pathOk = true,
                      ∃ pathsOpt : Option Std.Usize,
                        tree_add_bytes usedU pathBytes.len maxBytes = ok pathsOpt ∧
                        agreePhaseStage sem r (fun _ => pathsOpt.isSome) (fun _ => onResult .err)
                          (fun _ =>
                            ∀ pathsU : Std.Usize, pathsOpt = some pathsU →
                              enterKindIdStage sem r (onResult .err)
                                (fun isGroup ids =>
                                  ∃ capOk : Bool,
                                    tree_admit_object seenLenU true maxObjects = ok capOk ∧
                                    if !capOk then
                                      agreePhaseStage sem r (fun _ => false) (fun _ => onResult .err) (fun _ => onResult .err)
                                    else
                                      ∃ admitted : Fin k → Bool,
                                        (∀ q, tree_admit_object seenLenU (decide (ids q ∉ s.seen q)) maxObjects = ok (admitted q)) ∧
                                        agreePhaseStage sem r admitted (fun _ => onResult .err)
                                          (fun _ =>
                                            ∃ seenNextU : Std.Usize,
                                              seenNextU.val = seenLenU.val + 1 ∧
                                              if isGroup then
                                                ∀ (opened : Fin k → Handle) (closeFailed : Bool),
                                                  ((∃ q, opened q = .wrapperAbort) → onResult .aborted) ∧
                                                  ((∀ q, opened q ≠ .wrapperAbort) →
                                                    ∃ wO : Fin k → Std.I32,
                                                      (∀ q, phase_word (opened q == .opened) = ok (wO q)) ∧
                                                      ∀ minO maxO : Std.I32,
                                                        [minO.val] = sem.allreduceMin (fun q => [(wO q).val]) r →
                                                        [maxO.val] = sem.allreduceMax (fun q => [(wO q).val]) r →
                                                        ∃ allO mixO,
                                                          collective_state_flags minO maxO = ok (allO, mixO) ∧
                                                          if mixO then onResult .aborted
                                                          else if !allO then onResult .err
                                                          else
                                                            ∀ (countRes : Fin k → Option Std.U64),
                                                              agreePhaseStage sem r (fun q => (countRes q).isSome)
                                                                (fun _ => closeGroupStage sem r (fun _ => !closeFailed)
                                                                  (fun _ => onResult .aborted) (fun _ => onResult .err))
                                                                (fun hSome =>
                                                                  let countU64 : Fin k → Std.U64 := fun q => (countRes q).get (hSome q)
                                                                  ∀ countBytes : Fin k → Slice Std.U8,
                                                                    (∀ q, toBytes (countBytes q) = (core.num.U64.to_le_bytes (countU64 q)).val.map (fun b => UInt8.ofNat b.val)) →
                                                                    agreeSessionDescStage sem r countBytes
                                                                      (closeGroupStage sem r (fun _ => !closeFailed)
                                                                        (fun _ => onResult .aborted) (fun _ => onResult .err))
                                                                      (fun _ =>
                                                                        ∃ within : Bool,
                                                                          tree_child_count_within_bound (countU64 r) seenNextU maxObjects = ok within ∧
                                                                          agreePhaseStage sem r (fun _ => within)
                                                                            (fun _ => closeGroupStage sem r (fun _ => !closeFailed)
                                                                              (fun _ => onResult .aborted) (fun _ => onResult .err))
                                                                            (fun _ =>
                                                                              onResult (.ok {
                                                                                seen := fun q => ids q :: s.seen q
                                                                                used := pathsU.val
                                                                                entries := s.entries
                                                                                stack := (path, closeFailed) :: s.stack })))))
                                              else
                                                enterDatasetBranchStage sem maxBytes s pathsU path ids r onResult)))))
    | .leave =>
        match s.stack with
        | [] => Hdf5TreeWalk.tick lim s .leave = .err
        | (_, failed) :: rest =>
            ∃ w : Fin k → Std.I32,
              (∀ q : Fin k, phase_word (!failed) = ok (w q)) ∧
              ∀ minW maxW : Std.I32,
                [minW.val] = sem.allreduceMin (fun q => [(w q).val]) r →
                [maxW.val] = sem.allreduceMax (fun q => [(w q).val]) r →
                ∃ allOk mixed,
                  collective_state_flags minW maxW = ok (allOk, mixed) ∧
                  (allOk = false → ∃ _ : ∃ _ : Fin k, (!failed) = false, Hdf5TreeWalk.tick lim s .leave = .aborted) ∧
                  (allOk = true → ∃ _ : ∀ _ : Fin k, (!failed) = true, Hdf5TreeWalk.tick lim s .leave = .ok { s with stack := rest }) := by
  cases e with
  | enter _ =>
    exact enterStage_holds sem lim maxObjects maxBytes hmaxObj hmaxBytes s usedU seenLenU hused hseenLen r
      (onResult := fun res =>
        match res with
        | .ok t => ∃ v : Visit k, Hdf5TreeWalk.tick lim s (.enter v) = .ok t
        | .err => ∀ v : Visit k, v.agreed = false → Hdf5TreeWalk.tick lim s (.enter v) = .err
        | .aborted => True)
      (fun v' hv' => by unfold Hdf5TreeWalk.tick Hdf5TreeWalk.enter; simp [hv'])
      trivial
      (fun path ids closeFailed countU64 hp hpar hby hfr hcap hch =>
        ⟨⟨path, ids, .group, true, true, fun _ => .opened, countU64, closeFailed, true⟩,
         enter_group_ok rfl rfl hp hpar hby hfr hcap rfl (fun _ => rfl) hch rfl⟩)
      (fun path ids m hp hpar hby hfr hcap hval hlb =>
        ⟨⟨path, ids, .dataset ⟨m, true, false, false, false, false, false⟩,
          true, true, fun _ => .opened, 0, false, true⟩,
         enter_dataset_ok rfl rfl hp hpar hby hfr hcap rfl hval (fun _ => rfl) hlb rfl rfl⟩)
  | leave =>
    dsimp only
    cases hst : s.stack with
    | nil => simp [Hdf5TreeWalk.tick, hst]
    | cons top rest =>
      rcases top with ⟨p, failed⟩
      exact closeGroupStage_holds sem r (fun _ => !failed)
        (fun hex => by
          have hfailT : failed = true := by obtain ⟨q, hq⟩ := hex; cases failed <;> simp at hq ⊢
          simp [Hdf5TreeWalk.tick, hst, Hdf5TreeWalk.Result.close, hfailT])
        (fun hall => by
          have hfailF : failed = false := by have := hall r; cases failed <;> simp at this ⊢
          simp [Hdf5TreeWalk.tick, hst, Hdf5TreeWalk.Result.close, hfailF])

/-! ## 5. `Hdf5TreeWalk.unwind` (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`) -/

/-- Exact sequential frame-by-frame unwind (`tree.rs:101-106`): pops and closes each open parent
group frame in `stack` via `close_group` (`collective_state`), **stopping immediately on the first
abort** without closing remaining frames or running any fabricated aggregate MIN/MAX. -/
def unwindFramesStage (sem : MpiSemantics k) (r : Fin k)
    (onDone : Hdf5TreeWalk.Result (Cursor k) → Prop) : List (Path × Bool) → Prop
  | [] => onDone .err
  | (_, failed) :: rest =>
      closeGroupStage sem r (fun _ => !failed)
        (fun _ => onDone .aborted)
        (fun _ => unwindFramesStage sem r onDone rest)

private theorem unwindFramesStage_spec (sem : MpiSemantics k) (r : Fin k)
    (stack : List (Path × Bool))
    {onDone : Hdf5TreeWalk.Result (Cursor k) → Prop}
    (hMatch : onDone (Hdf5TreeWalk.Result.close .err (stack.any Prod.snd))) :
    unwindFramesStage sem r onDone stack := by
  induction stack with
  | nil => simpa [unwindFramesStage, Hdf5TreeWalk.Result.close] using hMatch
  | cons top rest ih =>
    rcases top with ⟨p, failed⟩
    unfold unwindFramesStage
    cases failed with
    | true =>
      apply closeGroupStage_holds sem r (fun _ => !true)
      · intro _; simpa [Hdf5TreeWalk.Result.close] using hMatch
      · intro hall; have := hall r; cases this
    | false =>
      apply closeGroupStage_holds sem r (fun _ => !false)
      · intro hex; obtain ⟨q, hq⟩ := hex; cases hq
      · intro _
        have hMatch' : onDone (Hdf5TreeWalk.Result.close .err (rest.any Prod.snd)) := by
          simpa [List.any_cons] using hMatch
        exact ih hMatch'

/-- A frame's model fault bit is a projection of its local native close results, not a wire
reduction over the stack. The native close can succeed on only a subset of ranks. -/
def nativeUnwindCursor (s : Cursor k) (frames : List (Path × (Fin k → Bool))) : Cursor k :=
  { s with stack := frames.map fun (path, closeOk) => (path, decide (∃ q, closeOk q = false)) }

/-- **`Hdf5TreeWalk.unwind`**: the frame list is in pop order. Each reached `close_group` agrees
only that frame's local close outcomes; a failure returns no continuation for later frames. -/
theorem unwind_support (sem : MpiSemantics k) (s : Cursor k) (r : Fin k)
    (frames : List (Path × (Fin k → Bool))) :
    let cursor := nativeUnwindCursor s frames
    match frames with
    | [] => Hdf5TreeWalk.unwind cursor = .err
    | (_, closeOk) :: rest =>
        ∃ w : Fin k → Std.I32,
          (∀ q, phase_word (closeOk q) = ok (w q)) ∧
          ∀ minW maxW : Std.I32,
            [minW.val] = sem.allreduceMin (fun q => [(w q).val]) r →
            [maxW.val] = sem.allreduceMax (fun q => [(w q).val]) r →
            ∃ allOk mixed,
              collective_state_flags minW maxW = ok (allOk, mixed) ∧
              (allOk = false → ∃ _ : ∃ q, closeOk q = false, Hdf5TreeWalk.unwind cursor = .aborted) ∧
              (allOk = true → ∃ _ : ∀ q, closeOk q = true,
                closeResourcesStage sem r (Hdf5TreeWalk.unwind cursor = .aborted)
                  (Hdf5TreeWalk.unwind cursor = .err) (rest.map Prod.snd)) := by
  have hFault : (nativeUnwindCursor s frames).stack.any Prod.snd = true ↔
      ∃ f ∈ frames.map Prod.snd, ∃ q, f q = false := by
    simp [nativeUnwindCursor, List.any_eq_true, List.mem_map]
    constructor
    · rintro ⟨p, f, hmem, hf⟩; exact ⟨f, ⟨p, hmem⟩, hf⟩
    · rintro ⟨f, ⟨p, hmem⟩, hf⟩; exact ⟨p, f, hmem, hf⟩
  have h := closeResourcesStage_holds sem r (frames.map Prod.snd)
    (onAbort := Hdf5TreeWalk.unwind (nativeUnwindCursor s frames) = .aborted)
    (onOk := Hdf5TreeWalk.unwind (nativeUnwindCursor s frames) = .err)
    (fun hf => by simp [Hdf5TreeWalk.unwind, Hdf5TreeWalk.Result.close, hFault.mpr hf])
    (fun hall => by
      have hn : (nativeUnwindCursor s frames).stack.any Prod.snd = false := by
        apply Bool.eq_false_iff.mpr
        intro ht
        obtain ⟨f, hmem, q, hf⟩ := hFault.mp ht
        rw [hall f hmem q] at hf; cases hf
      simp [Hdf5TreeWalk.unwind, Hdf5TreeWalk.Result.close, hn])
  cases frames with
  | nil => exact h
  | cons top rest => cases top; exact h

/-- The error already returned by a child is preserved through every successful ancestor
close. Native closes are reduced per frame, in pop order, not across the whole stack. -/
theorem unwind_final {ε : Type} (sem : MpiSemantics k) (r : Fin k) (s : Cursor k)
    (frames : List (Path × (Fin k → Bool))) (cause : ε) (observe : Option ε → Prop)
    (preserve : observe (some cause)) (abort : observe none) :
    let cursor := nativeUnwindCursor s frames
    let onAbort := observe none ∧ Hdf5TreeWalk.unwind cursor = .aborted
    let onDone := observe (some cause) ∧ Hdf5TreeWalk.unwind cursor = .err
    match frames with
    | [] => onDone
    | (_, flags) :: tail =>
      ∃ w : Fin k → Std.I32,
        (∀ q, phase_word (flags q) = ok (w q)) ∧
        ∀ mn mx : Std.I32,
          [mn.val] = sem.allreduceMin (fun q => [(w q).val]) r →
          [mx.val] = sem.allreduceMax (fun q => [(w q).val]) r →
          ∃ allOk mixed, collective_state_flags mn mx = ok (allOk, mixed) ∧
            (allOk = false → ∃ _ : ∃ q, flags q = false, onAbort) ∧
            (allOk = true → ∃ _ : ∀ q, flags q = true,
              closeResourcesStage sem r onAbort onDone (tail.map Prod.snd)) := by
  have projected : (nativeUnwindCursor s frames).stack.any Prod.snd = true ↔
      ∃ flags ∈ frames.map Prod.snd, ∃ q, flags q = false := by
    simp [nativeUnwindCursor, List.any_eq_true, List.mem_map]
    constructor
    · rintro ⟨p, f, hm, hf⟩; exact ⟨f, ⟨p, hm⟩, hf⟩
    · rintro ⟨f, ⟨p, hm⟩, hf⟩; exact ⟨p, f, hm, hf⟩
  have closes : closeResourcesStage sem r
      (observe none ∧ Hdf5TreeWalk.unwind (nativeUnwindCursor s frames) = .aborted)
      (observe (some cause) ∧ Hdf5TreeWalk.unwind (nativeUnwindCursor s frames) = .err)
      (frames.map Prod.snd) := by
    apply closeResourcesStage_holds sem r
    · intro fault
      exact ⟨abort, by simp [Hdf5TreeWalk.unwind, Hdf5TreeWalk.Result.close, projected.mpr fault]⟩
    · intro clean
      have good : (nativeUnwindCursor s frames).stack.any Prod.snd = false := by
        apply Bool.eq_false_iff.mpr
        intro bad
        obtain ⟨f, hf, q, hq⟩ := projected.mp bad
        rw [clean f hf q] at hq
        contradiction
      exact ⟨preserve, by simp [Hdf5TreeWalk.unwind, Hdf5TreeWalk.Result.close, good]⟩
  cases frames with
  | nil => exact closes
  | cons top tail => cases top; exact closes

/-! ## 6. `Hdf5TreeWalk.walkDfs` (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`) -/

/-- Inductive staged DFS walk folding `tickStage` over `es : List (Event k)` (with ZERO assumed
`Reaches`). -/
def walkDfsStage (sem : MpiSemantics k) (lim : TreeLimits)
    (maxObjects maxBytes : Std.Usize) (r : Fin k)
    (onDone : Hdf5TreeWalk.Result (Cursor k) → Prop) :
    Cursor k → Std.Usize → Std.Usize → List (Event k) → Prop
  | s, _, _, [] => onDone (.ok s)
  | s, usedU, seenLenU, e :: rest =>
      tickStage sem lim maxObjects maxBytes s usedU seenLenU e r
        (fun stepRes =>
          match stepRes with
          | .aborted => onDone .aborted
          | .err =>
              unwindFramesStage sem r
                (fun uwRes =>
                  match uwRes with
                  | .aborted => onDone .aborted
                  | .ok _ | .err => onDone .err)
                s.stack
          | .ok s' =>
              ∃ usedU' seenLenU' : Std.Usize,
                usedU'.val = s'.used ∧ (∀ q, (s'.seen q).length = seenLenU'.val) ∧
                walkDfsStage sem lim maxObjects maxBytes r onDone s' usedU' seenLenU' rest)

private theorem cursor_bounds_of_tick_ok {lim : TreeLimits} {s t : Cursor k} {e : Event k}
    (hmaxObj : lim.objects ≤ Usize.max) (hmaxBytes : lim.bytes ≤ Usize.max)
    (husedS : s.used ≤ Usize.max) (hseenS : ∀ q, (s.seen q).length = (s.seen 0).length)
    (hseenLe : (s.seen 0).length ≤ Usize.max)
    (htick : Hdf5TreeWalk.tick lim s e = .ok t) :
    t.used ≤ Usize.max ∧ (∀ q, (t.seen q).length = (t.seen 0).length) ∧ (t.seen 0).length ≤ Usize.max := by
  cases e with
  | leave =>
    unfold Hdf5TreeWalk.tick at htick
    cases hst : s.stack with
    | nil => simp [hst] at htick
    | cons top rest =>
      rcases top with ⟨p, failed⟩
      simp only [hst, Hdf5TreeWalk.Result.close] at htick
      split_ifs at htick
      cases htick
      exact ⟨husedS, hseenS, hseenLe⟩
  | enter v =>
    unfold Hdf5TreeWalk.tick Hdf5TreeWalk.enter at htick
    dsimp only at htick
    split at htick; · cases htick
    split at htick; · cases htick
    rename_i h1 h2
    have hcap : (s.seen 0).length < lim.objects := by
      by_contra hge; exact h2 (.inr (.inr (Nat.le_of_not_lt hge)))
    have hpaths : s.used + (String.intercalate "/" v.path).utf8ByteSize ≤ lim.bytes := by
      by_contra hgt; exact h2 (.inl (Nat.lt_of_not_ge hgt))
    cases hkind : v.kind <;> rw [hkind] at htick
    · cases hacq : Hdf5TreeWalk.acquire v.opened <;> simp only [hacq, Hdf5TreeWalk.Result.bind] at htick
      · split at htick
        · cases htick
          refine ⟨by dsimp only; omega, fun q => by simp [hseenS q], by simp; omega⟩
        · unfold Hdf5TreeWalk.Result.close at htick; split_ifs at htick
      · cases htick
      · cases htick
    · rename_i l
      cases hacq : Hdf5TreeWalk.acquire v.opened <;> simp only [hacq, Hdf5TreeWalk.Result.bind] at htick
      · cases hrlm : Hdf5TreeWalk.readLeafMetadata l <;> rw [hrlm] at htick
        · simp only [Hdf5TreeWalk.Result.close] at htick
          split at htick; · contradiction
          split at htick
          · rename_i hfit
            cases htick
            refine ⟨by dsimp only; omega, fun q => by simp [hseenS q], by simp; omega⟩
          · contradiction
        · unfold Hdf5TreeWalk.Result.close at htick; split_ifs at htick
        · cases htick
      · cases htick
      · cases htick
    · cases htick

private theorem walkDfsStage_holds (sem : MpiSemantics k) (lim : TreeLimits)
    (maxObjects maxBytes : Std.Usize)
    (hmaxObj : maxObjects.val = lim.objects) (hmaxBytes : maxBytes.val = lim.bytes)
    (r : Fin k) {onDone : Hdf5TreeWalk.Result (Cursor k) → Prop}
    (hErr : onDone .err) (hAbort : onDone .aborted)
    (es : List (Event k)) (s : Cursor k) (usedU seenLenU : Std.Usize)
    (hused : usedU.val = s.used) (hseenLen : ∀ q, (s.seen q).length = seenLenU.val)
    (hOk : ∀ t, (∃ es' : List (Event k), es'.length = es.length ∧ Hdf5TreeWalk.walkDfs lim s es' = .ok t) → onDone (.ok t)) :
    walkDfsStage sem lim maxObjects maxBytes r onDone s usedU seenLenU es := by
  induction es generalizing s usedU seenLenU with
  | nil => exact hOk s ⟨[], rfl, rfl⟩
  | cons e rest ih =>
    unfold walkDfsStage
    apply tickStage_holds sem lim maxObjects maxBytes hmaxObj hmaxBytes s usedU seenLenU hused hseenLen e r
    · exact unwindFramesStage_spec sem r s.stack (by unfold Hdf5TreeWalk.Result.close; split_ifs <;> assumption)
    · exact hAbort
    · intro s' ⟨e', htick⟩
      have hmoLe : lim.objects ≤ Usize.max := by rw [← hmaxObj]; exact usize_val_le_max maxObjects
      have hmbLe : lim.bytes ≤ Usize.max := by rw [← hmaxBytes]; exact usize_val_le_max maxBytes
      have husedS : s.used ≤ Usize.max := by rw [← hused]; exact usize_val_le_max usedU
      have hseenEq : ∀ q, (s.seen q).length = (s.seen 0).length := fun q => by
        rw [hseenLen q, hseenLen 0]
      have hseenLe : (s.seen 0).length ≤ Usize.max := by
        rw [hseenLen 0]; exact usize_val_le_max seenLenU
      obtain ⟨hu', hseq', hsl'⟩ := cursor_bounds_of_tick_ok hmoLe hmbLe husedS hseenEq hseenLe htick
      let usedU' := usizeOfBound s'.used hu'
      let seenLenU' := usizeOfBound (s'.seen 0).length hsl'
      refine ⟨usedU', seenLenU', usizeOfBound_val _ hu',
        fun q => by rw [hseq' q, usizeOfBound_val], ?_⟩
      exact ih s' usedU' seenLenU' (usizeOfBound_val _ hu')
        (fun q => by rw [hseq' q, usizeOfBound_val])
        (fun t ⟨es', hlen, hwalk⟩ =>
          hOk t ⟨e' :: es', by simp [hlen], by simp [Hdf5TreeWalk.walkDfs, htick, hwalk]⟩)

/-- **`Hdf5TreeWalk.walkDfs`** (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`):
folds the staged transitions and closes frames on the staged error path. Success has a
model witness on a list of equal length, not necessarily the native event list. The
error and abort results do not yet establish a model witness. -/
theorem walkDfs_support (sem : MpiSemantics k) (lim : TreeLimits)
    (maxObjects maxBytes : Std.Usize)
    (hmaxObj : maxObjects.val = lim.objects) (hmaxBytes : maxBytes.val = lim.bytes)
    (s : Cursor k) (usedU seenLenU : Std.Usize)
    (hused : usedU.val = s.used) (hseenLen : ∀ q, (s.seen q).length = seenLenU.val)
    (es : List (Event k)) (r : Fin k) :
    let onDone : Hdf5TreeWalk.Result (Cursor k) → Prop := fun res =>
      match res with
      | .ok t => ∃ es' : List (Event k), es'.length = es.length ∧ Hdf5TreeWalk.walkDfs lim s es' = .ok t
      | .err | .aborted => True
    match es with
    | [] => Hdf5TreeWalk.walkDfs lim s [] = .ok s
    | .leave :: rest =>
        match s.stack with
        | [] => unwindFramesStage sem r (fun _ => True) s.stack
        | (_, failed) :: srest =>
            ∃ w : Fin k → Std.I32,
              (∀ q : Fin k, phase_word (!failed) = ok (w q)) ∧
              ∀ minW maxW : Std.I32,
                [minW.val] = sem.allreduceMin (fun q => [(w q).val]) r →
                [maxW.val] = sem.allreduceMax (fun q => [(w q).val]) r →
                ∃ allOk mixed,
                  collective_state_flags minW maxW = ok (allOk, mixed) ∧
                  (allOk = false → ∃ _ : ∃ _ : Fin k, (!failed) = false, True) ∧
                  (allOk = true → ∃ _ : ∀ _ : Fin k, (!failed) = true,
                    ∃ usedU' seenLenU' : Std.Usize,
                      usedU'.val = s.used ∧ (∀ q, (s.seen q).length = seenLenU'.val) ∧
                      walkDfsStage sem lim maxObjects maxBytes r onDone { s with stack := srest } usedU' seenLenU' rest)
    | .enter _ :: rest =>
        let onResult : Hdf5TreeWalk.Result (Cursor k) → Prop := fun stepRes =>
          match stepRes with
          | .aborted => True
          | .err => unwindFramesStage sem r (fun _ => True) s.stack
          | .ok s' =>
              ∃ usedU' seenLenU' : Std.Usize,
                usedU'.val = s'.used ∧ (∀ q, (s'.seen q).length = seenLenU'.val) ∧
                walkDfsStage sem lim maxObjects maxBytes r onDone s' usedU' seenLenU' rest
        enterPrePathStage sem r s (onResult .err)
          (fun pathBytes hUtf8 _ _ =>
            let path : Path := (String.fromUTF8 ⟨(toBytes pathBytes).toArray⟩ hUtf8).splitOn "/"
            ∃ pathOk : Bool,
              valid_hdf5_path_bytes pathBytes = ok pathOk ∧
              ∃ wP : Fin k → Std.I32,
                (∀ q : Fin k, phase_word pathOk = ok (wP q)) ∧
                ∀ redP : Std.I32,
                  [redP.val] = sem.allreduceMin (fun q => [(wP q).val]) r →
                  ∃ passedP, phase_passed redP = ok passedP ∧
                    (passedP = false → ∃ _ : ∃ _ : Fin k, pathOk = false, onResult .err) ∧
                    (passedP = true → ∃ _ : ∀ _ : Fin k, pathOk = true,
                      ∃ pathsOpt : Option Std.Usize,
                        tree_add_bytes usedU pathBytes.len maxBytes = ok pathsOpt ∧
                        agreePhaseStage sem r (fun _ => pathsOpt.isSome) (fun _ => onResult .err)
                          (fun _ =>
                            ∀ pathsU : Std.Usize, pathsOpt = some pathsU →
                              enterKindIdStage sem r (onResult .err)
                                (fun isGroup ids =>
                                  ∃ capOk : Bool,
                                    tree_admit_object seenLenU true maxObjects = ok capOk ∧
                                    if !capOk then
                                      agreePhaseStage sem r (fun _ => false) (fun _ => onResult .err) (fun _ => onResult .err)
                                    else
                                      ∃ admitted : Fin k → Bool,
                                        (∀ q, tree_admit_object seenLenU (decide (ids q ∉ s.seen q)) maxObjects = ok (admitted q)) ∧
                                        agreePhaseStage sem r admitted (fun _ => onResult .err)
                                          (fun _ =>
                                            ∃ seenNextU : Std.Usize,
                                              seenNextU.val = seenLenU.val + 1 ∧
                                              if isGroup then
                                                ∀ (opened : Fin k → Handle) (closeFailed : Bool),
                                                  ((∃ q, opened q = .wrapperAbort) → onResult .aborted) ∧
                                                  ((∀ q, opened q ≠ .wrapperAbort) →
                                                    ∃ wO : Fin k → Std.I32,
                                                      (∀ q, phase_word (opened q == .opened) = ok (wO q)) ∧
                                                      ∀ minO maxO : Std.I32,
                                                        [minO.val] = sem.allreduceMin (fun q => [(wO q).val]) r →
                                                        [maxO.val] = sem.allreduceMax (fun q => [(wO q).val]) r →
                                                        ∃ allO mixO,
                                                          collective_state_flags minO maxO = ok (allO, mixO) ∧
                                                          if mixO then onResult .aborted
                                                          else if !allO then onResult .err
                                                          else
                                                            ∀ (countRes : Fin k → Option Std.U64),
                                                              agreePhaseStage sem r (fun q => (countRes q).isSome)
                                                                (fun _ => closeGroupStage sem r (fun _ => !closeFailed)
                                                                  (fun _ => onResult .aborted) (fun _ => onResult .err))
                                                                (fun hSome =>
                                                                  let countU64 : Fin k → Std.U64 := fun q => (countRes q).get (hSome q)
                                                                  ∀ countBytes : Fin k → Slice Std.U8,
                                                                    (∀ q, toBytes (countBytes q) = (core.num.U64.to_le_bytes (countU64 q)).val.map (fun b => UInt8.ofNat b.val)) →
                                                                    agreeSessionDescStage sem r countBytes
                                                                      (closeGroupStage sem r (fun _ => !closeFailed)
                                                                        (fun _ => onResult .aborted) (fun _ => onResult .err))
                                                                      (fun _ =>
                                                                        ∃ within : Bool,
                                                                          tree_child_count_within_bound (countU64 r) seenNextU maxObjects = ok within ∧
                                                                          agreePhaseStage sem r (fun _ => within)
                                                                            (fun _ => closeGroupStage sem r (fun _ => !closeFailed)
                                                                              (fun _ => onResult .aborted) (fun _ => onResult .err))
                                                                            (fun _ =>
                                                                              onResult (.ok {
                                                                                seen := fun q => ids q :: s.seen q
                                                                                used := pathsU.val
                                                                                entries := s.entries
                                                                                stack := (path, closeFailed) :: s.stack })))))
                                              else
                                                enterDatasetBranchStage sem maxBytes s pathsU path ids r onResult))))) := by
  cases es with
  | nil => rfl
  | cons e rest =>
    cases e with
    | leave =>
      dsimp only
      cases hst : s.stack with
      | nil => exact trivial
      | cons top srest =>
        rcases top with ⟨p, failed⟩
        exact closeGroupStage_holds sem r (fun _ => !failed) (fun _ => trivial)
          (fun hall => by
            have hfailF : failed = false := by have := hall r; cases failed <;> simp at this ⊢
            have htick : Hdf5TreeWalk.tick lim s .leave = .ok { s with stack := srest } := by
              simp [Hdf5TreeWalk.tick, hst, Hdf5TreeWalk.Result.close, hfailF]
            exact ⟨usedU, seenLenU, hused, hseenLen,
              walkDfsStage_holds sem lim maxObjects maxBytes hmaxObj hmaxBytes r
                trivial trivial rest { s with stack := srest } usedU seenLenU hused hseenLen
                (fun t ⟨es', hlen, hwalk⟩ =>
                  ⟨.leave :: es', by simp [hlen], by simp [Hdf5TreeWalk.walkDfs, htick, hwalk]⟩)⟩)
    | enter v =>
      dsimp only
      exact enterStage_holds sem lim maxObjects maxBytes hmaxObj hmaxBytes s usedU seenLenU hused hseenLen r
        (onResult := fun stepRes =>
          match stepRes with
          | .aborted => True
          | .err => unwindFramesStage sem r (fun _ => True) s.stack
          | .ok s' =>
              ∃ usedU' seenLenU' : Std.Usize,
                usedU'.val = s'.used ∧ (∀ q, (s'.seen q).length = seenLenU'.val) ∧
                walkDfsStage sem lim maxObjects maxBytes r
                  (fun res => match res with
                    | .ok t => ∃ es' : List (Event k), es'.length = (Event.enter v :: rest).length ∧ Hdf5TreeWalk.walkDfs lim s es' = .ok t
                    | .err | .aborted => True)
                  s' usedU' seenLenU' rest)
        (unwindFramesStage_spec sem r s.stack (onDone := fun _ => True) trivial)
        trivial
        (fun path ids closeFailed countU64 hp hpar hby hfr hcap hch => by
          let v' : Visit k := ⟨path, ids, .group, true, true, fun _ => .opened, countU64, closeFailed, true⟩
          have htick : Hdf5TreeWalk.tick lim s (.enter v') = .ok {
              seen := fun q => ids q :: s.seen q
              used := s.used + (String.intercalate "/" path).utf8ByteSize
              entries := s.entries
              stack := (path, closeFailed) :: s.stack } :=
            enter_group_ok rfl rfl hp hpar hby hfr hcap rfl (fun _ => rfl) hch rfl
          have hmoLe : lim.objects ≤ Usize.max := by rw [← hmaxObj]; exact usize_val_le_max maxObjects
          have hmbLe : lim.bytes ≤ Usize.max := by rw [← hmaxBytes]; exact usize_val_le_max maxBytes
          have husedS : s.used ≤ Usize.max := by rw [← hused]; exact usize_val_le_max usedU
          have hseenEq : ∀ q, (s.seen q).length = (s.seen 0).length := fun q => by rw [hseenLen q, hseenLen 0]
          have hseenLe : (s.seen 0).length ≤ Usize.max := by rw [hseenLen 0]; exact usize_val_le_max seenLenU
          obtain ⟨hu', hseq', hsl'⟩ := cursor_bounds_of_tick_ok hmoLe hmbLe husedS hseenEq hseenLe htick
          let usedU' := usizeOfBound _ hu'
          let seenLenU' := usizeOfBound _ hsl'
          exact ⟨usedU', seenLenU', usizeOfBound_val _ hu', fun q => by rw [hseq' q, usizeOfBound_val],
            walkDfsStage_holds sem lim maxObjects maxBytes hmaxObj hmaxBytes r
              trivial trivial rest _ usedU' seenLenU' (usizeOfBound_val _ hu')
              (fun q => by rw [hseq' q, usizeOfBound_val])
              (fun t ⟨es', hlen, hwalk⟩ =>
                ⟨.enter v' :: es', by simp [hlen], by simp [Hdf5TreeWalk.walkDfs, htick, hwalk]⟩)⟩)
        (fun path ids m hp hpar hby hfr hcap hval hlb => by
          let v' : Visit k := ⟨path, ids, .dataset ⟨m, true, false, false, false, false, false⟩,
            true, true, fun _ => .opened, 0, false, true⟩
          have htick : Hdf5TreeWalk.tick lim s (.enter v') = .ok {
              seen := fun q => ids q :: s.seen q
              used := s.used + (String.intercalate "/" path).utf8ByteSize +
                (m.global.length + m.extra.length) * 8 + (m.grid.length + m.permutation.length) * 8
              entries := s.entries ++ [(path, m.record.metadata)]
              stack := (path, false) :: s.stack } :=
            enter_dataset_ok rfl rfl hp hpar hby hfr hcap rfl hval (fun _ => rfl) hlb rfl rfl
          have hmoLe : lim.objects ≤ Usize.max := by rw [← hmaxObj]; exact usize_val_le_max maxObjects
          have hmbLe : lim.bytes ≤ Usize.max := by rw [← hmaxBytes]; exact usize_val_le_max maxBytes
          have husedS : s.used ≤ Usize.max := by rw [← hused]; exact usize_val_le_max usedU
          have hseenEq : ∀ q, (s.seen q).length = (s.seen 0).length := fun q => by rw [hseenLen q, hseenLen 0]
          have hseenLe : (s.seen 0).length ≤ Usize.max := by rw [hseenLen 0]; exact usize_val_le_max seenLenU
          obtain ⟨hu', hseq', hsl'⟩ := cursor_bounds_of_tick_ok hmoLe hmbLe husedS hseenEq hseenLe htick
          let usedU' := usizeOfBound _ hu'
          let seenLenU' := usizeOfBound _ hsl'
          exact ⟨usedU', seenLenU', usizeOfBound_val _ hu', fun q => by rw [hseq' q, usizeOfBound_val],
            walkDfsStage_holds sem lim maxObjects maxBytes hmaxObj hmaxBytes r
              trivial trivial rest _ usedU' seenLenU' (usizeOfBound_val _ hu')
              (fun q => by rw [hseq' q, usizeOfBound_val])
              (fun t ⟨es', hlen, hwalk⟩ =>
                ⟨.enter v' :: es', by simp [hlen], by simp [Hdf5TreeWalk.walkDfs, htick, hwalk]⟩)⟩)

/-! ## 7. `Hdf5TreeWalk.inspectTree` (`hdf5_io/session/tree.rs::Hdf5FileSession::inspect_tree`) -/

/-- **`Hdf5TreeWalk.inspectTree`** (`hdf5_io/session/tree.rs::Hdf5FileSession::inspect_tree`):
stages root `check_kind`, `acquire_final` (`group_open`), root `identity`, root native-`u64`
`read_group_link_count` (`tree_child_count_within_bound`), `walkDfsStage`, and root
`close_group` if DFS does not abort. The success witness does not yet identify the
actual native child stream. -/
theorem inspectTree_support (sem : MpiSemantics k) (lim : TreeLimits)
    (maxObjects maxBytes : Std.Usize)
    (hmaxObj : maxObjects.val = lim.objects) (hmaxBytes : maxBytes.val = lim.bytes)
    (tree : Input k) (r : Fin k) :
    let onDone : Hdf5TreeWalk.Result (Entries Path) → Prop := fun res =>
      match res with
      | .ok entries =>
          ∃ es' : List (Event k), es'.length = (forest tree.links).length ∧
            ∃ t, Hdf5TreeWalk.walkDfs lim (initial tree.root) es' = .ok t ∧ t.entries = entries
      | .err | .aborted => True
    (∀ (rootKindOk : Fin k → Bool),
      ∃ wRK : Fin k → Std.I32,
        (∀ q : Fin k, phase_word (rootKindOk q) = ok (wRK q)) ∧
        ∀ redRK : Std.I32,
          [redRK.val] = sem.allreduceMin (fun q => [(wRK q).val]) r →
          ∃ passedRK, phase_passed redRK = ok passedRK ∧
            (passedRK = false → ∃ _ : ∃ q : Fin k, rootKindOk q = false, onDone .err) ∧
            (passedRK = true → ∃ _ : ∀ q : Fin k, rootKindOk q = true,
              ((∃ q, tree.rootOpened q = .wrapperAbort) → onDone .aborted) ∧
              ((∀ q, tree.rootOpened q ≠ .wrapperAbort) →
                ∃ wR : Fin k → Std.I32,
                  (∀ q, phase_word (tree.rootOpened q == .opened) = ok (wR q)) ∧
                  ∀ minR maxR : Std.I32,
                    [minR.val] = sem.allreduceMin (fun q => [(wR q).val]) r →
                    [maxR.val] = sem.allreduceMax (fun q => [(wR q).val]) r →
                    ∃ allR mixR,
                      collective_state_flags minR maxR = ok (allR, mixR) ∧
                      if mixR then onDone .aborted
                      else if !allR then onDone .err
                      else
                        ∀ (rootIdOk : Fin k → Bool),
                          agreePhaseStage sem r rootIdOk
                            (fun _ => closeGroupStage sem r (fun _ => !tree.rootCloseFailed)
                              (fun _ => onDone .aborted) (fun _ => onDone .err))
                            (fun _ =>
                              ∀ (countRes : Fin k → Option Std.U64),
                                agreePhaseStage sem r (fun q => (countRes q).isSome)
                                  (fun _ => closeGroupStage sem r (fun _ => !tree.rootCloseFailed)
                                    (fun _ => onDone .aborted) (fun _ => onDone .err))
                                  (fun hSome =>
                                    let countU64 : Fin k → Std.U64 := fun q => (countRes q).get (hSome q)
                                    ∀ countBytes : Fin k → Slice Std.U8,
                                      (∀ q, toBytes (countBytes q) = (core.num.U64.to_le_bytes (countU64 q)).val.map (fun b => UInt8.ofNat b.val)) →
                                      agreeSessionDescStage sem r countBytes
                                        (closeGroupStage sem r (fun _ => !tree.rootCloseFailed)
                                          (fun _ => onDone .aborted) (fun _ => onDone .err))
                                        (fun _ =>
                                          ∃ within : Bool,
                                            tree_child_count_within_bound (countU64 r) 1#usize maxObjects = ok within ∧
                                            agreePhaseStage sem r (fun _ => within)
                                              (fun _ => closeGroupStage sem r (fun _ => !tree.rootCloseFailed)
                                                (fun _ => onDone .aborted) (fun _ => onDone .err))
                                              (fun _ =>
                                                walkDfsStage sem lim maxObjects maxBytes r
                                                  (fun walkRes =>
                                                    match walkRes with
                                                    | .aborted => onDone .aborted
                                                    | .err =>
                                                        closeGroupStage sem r (fun _ => !tree.rootCloseFailed)
                                                          (fun _ => onDone .aborted) (fun _ => onDone .err)
                                                    | .ok t =>
                                                        closeGroupStage sem r (fun _ => !tree.rootCloseFailed)
                                                          (fun _ => onDone .aborted) (fun _ => onDone (.ok t.entries)))
                                                  (initial tree.root) 0#usize 1#usize (forest tree.links)))))))) ∧
    (Hdf5TreeWalk.acquire tree.rootOpened = .aborted → Hdf5TreeWalk.inspectTree lim tree = .aborted) ∧
    (Hdf5TreeWalk.acquire tree.rootOpened = .err → Hdf5TreeWalk.inspectTree lim tree = .err) := by
  refine ⟨?_, ?_, ?_⟩
  · intro rootKindOk
    apply agreePhaseStage_holds sem r rootKindOk (fun _ => trivial)
    intro _
    obtain ⟨_, hNoWa⟩ := acquire_final sem tree.rootOpened r
    refine ⟨fun _ => trivial, fun hno => ?_⟩
    obtain ⟨wR, hwR, hstR⟩ := hNoWa hno
    refine ⟨wR, hwR, fun minR maxR hminR hmaxR => ?_⟩
    obtain ⟨allR, mixR, hflR, _⟩ := hstR minR maxR hminR hmaxR
    refine ⟨allR, mixR, hflR, ?_⟩
    split_ifs
    · trivial
    · trivial
    · intro rootIdOk
      apply agreePhaseStage_holds sem r rootIdOk
      · intro _; exact closeGroupStage_holds sem r _ (fun _ => trivial) (fun _ => trivial)
      · intro _ countRes
        apply agreePhaseStage_holds sem r (fun q => (countRes q).isSome)
        · intro _; exact closeGroupStage_holds sem r _ (fun _ => trivial) (fun _ => trivial)
        · intro hSome
          dsimp only
          intro countBytes _
          apply agreeSessionDescStage_holds sem r countBytes
            (closeGroupStage_holds sem r _ (fun _ => trivial) (fun _ => trivial))
          intro _
          let c := (countRes r).get (hSome r)
          refine ⟨decide ((1#usize).val ≤ maxObjects.val ∧ c.val ≤ maxObjects.val - (1#usize).val),
            tree_child_count_within_bound_spec c 1#usize maxObjects, ?_⟩
          apply agreePhaseStage_holds sem r _
          · intro _; exact closeGroupStage_holds sem r _ (fun _ => trivial) (fun _ => trivial)
          · intro _
            exact walkDfsStage_holds sem lim maxObjects maxBytes hmaxObj hmaxBytes r
              (closeGroupStage_holds sem r _ (fun _ => trivial) (fun _ => trivial))
              trivial
              (forest tree.links) (initial tree.root) 0#usize 1#usize rfl (fun _ => rfl)
              (fun t ⟨es', hlen, hwalk⟩ =>
                closeGroupStage_holds sem r _ (fun _ => trivial) (fun _ => ⟨es', hlen, t, hwalk, rfl⟩))
  · intro hab; unfold Hdf5TreeWalk.inspectTree; simp [hab, Hdf5TreeWalk.Result.bind]
  · intro herr; unfold Hdf5TreeWalk.inspectTree; simp [herr, Hdf5TreeWalk.Result.bind]

end PencilSpec.Impl.Io.Hdf5TreeWalkRefinement
