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
import PencilSpec.Impl.Io.FormatGatesRefinement

/-!
# HDF5 session tree walk and leaf metadata refinement (#445, PR 11b1)

Finals for all seven `Hdf5TreeWalk` declarations:
- `acquire_final` (`hdf5_io.rs::collective_handle_phase`: `Hdf5TreeWalk.acquire`)
- `readLeafMetadata_final` (`hdf5_io.rs::read_leaf_metadata`: `Hdf5TreeWalk.readLeafMetadata`)
- `enter_final` (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`: `Hdf5TreeWalk.enter`)
- `tick_final` (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`: `Hdf5TreeWalk.tick`)
- `unwind_final` (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`: `Hdf5TreeWalk.unwind`)
- `walkDfs_final` (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`: `Hdf5TreeWalk.walkDfs`)
- `inspectTree_final` (`hdf5_io/session/tree.rs::Hdf5FileSession::inspect_tree`: `Hdf5TreeWalk.inspectTree`)
-/

namespace PencilSpec.Impl.Io.Hdf5TreeWalkRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Spec.Io.IoSession
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Io
open PencilSpec.Algorithm.Io.IoSession
open PencilSpec.Algorithm.Io.IoSession.Hdf5TreeWalk
  (Handle Metadata ValidLeafMetadata Leaf Kind Visit Tree Event Cursor Input initial missingFresh
   parentPath Reaches validPathImpl validPathImpl_iff walkDfs_append forest)
open PencilSpec.Impl
open PencilSpec.Impl.MpiProtocolKernel
open PencilSpec.Impl.Hdf5ControlKernel
open PencilSpec.Impl.SerialLayoutKernel
open PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.AgreementProtocolRefinement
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
          have ha : IoFormat.anyOk (fun q => handles q == .opened) = true := hanyIff.mpr ⟨s, hs⟩
          rw [← hany, hallB, hmixB] at ha; cases ha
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
          have ha : IoFormat.anyOk (fun q => handles q == .opened) = true := by
            rw [← hany, hallB, hmixB]; rfl
          exact hanyIff.mp ha
        have hnotAllFail : ¬ ∀ s, handles s = .failed := fun h => by
          obtain ⟨s, hs⟩ := hexOpen; rw [h s] at hs; cases hs
        simp [hnotAllOpen, hnotAllFail]
    · have hmixF : mixed = false := by rw [hmix, hallB]; simp
      have hallOpen : ∀ s, handles s = .opened := hallIff.mp hallB
      simp [hmixF, hallOpen]

/-! ## 2. `Hdf5TreeWalk.readLeafMetadata` (`hdf5_io.rs::read_leaf_metadata`) -/

/-- **`Hdf5TreeWalk.readLeafMetadata`** (`hdf5_io.rs::read_leaf_metadata`,
`SchemaReadMode::Catalog`):
1. Any native cleanup failure (`attrCloseFailed || typeCloseFailed || spaceCloseFailed ||
   freeMemoryFailed || compoundCloseFailed`) fails `close_agreed` (`collective_state`:
   `phase_word`, `MPI_Allreduce(MIN)`, `MPI_Allreduce(MAX)`, `collective_state_flags`) or native
   cleanup abort, yielding `Hdf5TreeWalk.readLeafMetadata l = .aborted`.
2. When cleanup succeeds and `attributesOk = false`, `agree_phase` (`phase_word`,
   `MPI_Allreduce(MIN)`, `phase_passed`) rejects before leaf acceptance (`readLeafMetadata l = .err`).
3. When cleanup succeeds and `attributesOk = true`, the staged catalog checks run in Rust order:
   - `read_schema_metadata`: `scalar_matches` (`version == 4`), `scalar_width` +
     `retired_scalar_width` + `scalar_status(..., false)`, `commit_state`, `rank_in_range` for
     global and extra ranks, `combined_rank_in_range`, agreed via `agree_phase`;
   - `finish_schema_shapes`: extra-attribute presence/absence agreed via `agree_phase`, then
     `metadata_acceptance` (`element_count_u64_two`, `shape_bytes_fit(..., true, width)`,
     `combined_rank_in_range`, `valid_shape`, `check_writer_grid`, `is_permutation`) agreed via
     `agree_phase`;
   - `read_leaf_metadata`: native dataspace shape `(global ++ extra).reverse` and datatype match
     agreed via `agree_phase`, followed by provenance byte-length `(grid.length + perm.length) * 8 ≤ 16384 ≤ Usize.max`.
   On every exit and on success, the outcome equals `Hdf5TreeWalk.readLeafMetadata l`. -/
theorem readLeafMetadata_final (sem : MpiSemantics k) (l : Leaf)
    (ver commit typ width : Std.U64) (global extra grid perm : Slice Std.U64)
    (hver : l.metadata.version = ver.val)
    (hcomm : l.metadata.committed = decide (commit.val = 0x434f_4d4d_4954_5445))
    (htyp : l.metadata.typ = typ.val)
    (hwidth : l.metadata.width = width.val)
    (hglobal : l.metadata.global = global.val.map (·.val))
    (hextra : l.metadata.extra = extra.val.map (·.val))
    (hgrid : l.metadata.grid = grid.val.map (·.val))
    (hperm : l.metadata.permutation = perm.val.map (·.val))
    (r : Fin k) :
    let closeFailed := l.attrCloseFailed || l.typeCloseFailed || l.spaceCloseFailed ||
      l.freeMemoryFailed || l.compoundCloseFailed
    ∃ wClose : Fin k → Std.I32,
      (∀ s, phase_word (!closeFailed) = ok (wClose s)) ∧
      ∀ minC maxC : Std.I32,
        [minC.val] = sem.allreduceMin (fun s => [(wClose s).val]) r →
        [maxC.val] = sem.allreduceMax (fun s => [(wClose s).val]) r →
        ∃ allClose mixClose,
          collective_state_flags minC maxC = ok (allClose, mixClose) ∧
          (allClose = false → Hdf5TreeWalk.readLeafMetadata l = .aborted) ∧
          (allClose = true →
            ∃ wAttr : Fin k → Std.I32,
              (∀ s, phase_word l.attributesOk = ok (wAttr s)) ∧
              ∀ redAttr : Std.I32,
                [redAttr.val] = sem.allreduceMin (fun s => [(wAttr s).val]) r →
                ∃ attrOk, phase_passed redAttr = ok attrOk ∧
                  (attrOk = false → Hdf5TreeWalk.readLeafMetadata l = .err) ∧
                  (attrOk = true →
                    ∃ vOk sw rw st cs rkG rkE rkC,
                      scalar_matches (one ver) 4#u64 = ok vOk ∧
                      ScalarCodeKernel.scalar_width typ = ok sw ∧
                      FormatKernel.retired_scalar_width typ = ok rw ∧
                      scalar_status (ScalarStatusRefinement.widthU64 sw) (ScalarStatusRefinement.widthU64 rw) width false = ok st ∧
                      SchemaKernel.commit_state commit = ok cs ∧
                      SchemaKernel.rank_in_range (UScalar.cast .U64 global.len) = ok rkG ∧
                      SchemaKernel.rank_in_range (UScalar.cast .U64 extra.len) = ok rkE ∧
                      SchemaKernel.combined_rank_in_range (UScalar.cast .U64 global.len) (UScalar.cast .U64 extra.len) = ok rkC ∧
                      let headerOk := vOk && (match (generalizing := false) st with | .Supported => true | _ => false) &&
                        (match (generalizing := false) cs with | .Complete => true | _ => false) &&
                        decide (0 < global.length) && rkG && rkE && rkC
                      ∃ wH : Fin k → Std.I32,
                        (∀ s, phase_word headerOk = ok (wH s)) ∧
                        ∀ redH : Std.I32,
                          [redH.val] = sem.allreduceMin (fun s => [(wH s).val]) r →
                          ∃ hPassed, phase_passed redH = ok hPassed ∧
                            (hPassed = false → Hdf5TreeWalk.readLeafMetadata l = .err) ∧
                            (hPassed = true →
                              let extraAttrOk := l.metadata.extraAttribute == !l.metadata.extra.isEmpty
                              ∃ wEx : Fin k → Std.I32,
                                (∀ s, phase_word extraAttrOk = ok (wEx s)) ∧
                                ∀ redEx : Std.I32,
                                  [redEx.val] = sem.allreduceMin (fun s => [(wEx s).val]) r →
                                  ∃ exPassed, phase_passed redEx = ok exPassed ∧
                                    (exPassed = false → Hdf5TreeWalk.readLeafMetadata l = .err) ∧
                                    (exPassed = true →
                                      ∃ ec bf rk2 vs g p,
                                        FormatKernel.element_count_u64_two global extra = ok ec ∧
                                        shape_bytes_fit ec true width = ok bf ∧
                                        SchemaKernel.combined_rank_in_range (UScalar.cast .U64 global.len)
                                          (UScalar.cast .U64 extra.len) = ok rk2 ∧
                                        FormatKernel.valid_shape global = ok vs ∧
                                        SchemaKernel.check_writer_grid grid global.len = ok g ∧
                                        FormatKernel.is_permutation perm global.len = ok p ∧
                                        let shapeOk := bf && rk2 && vs &&
                                          (match (generalizing := false) g with | .Ok () => true | _ => false) && p
                                        ∃ wSh : Fin k → Std.I32,
                                          (∀ s, phase_word shapeOk = ok (wSh s)) ∧
                                          ∀ redSh : Std.I32,
                                            [redSh.val] = sem.allreduceMin (fun s => [(wSh s).val]) r →
                                            ∃ shPassed, phase_passed redSh = ok shPassed ∧
                                              (shPassed = false → Hdf5TreeWalk.readLeafMetadata l = .err) ∧
                                              (shPassed = true →
                                                let nativeOk := decide (l.metadata.nativeShape =
                                                  (l.metadata.global ++ l.metadata.extra).reverse) &&
                                                  l.metadata.typeMatches
                                                ∃ wNat : Fin k → Std.I32,
                                                  (∀ s, phase_word nativeOk = ok (wNat s)) ∧
                                                  ∀ redNat : Std.I32,
                                                    [redNat.val] = sem.allreduceMin (fun s => [(wNat s).val]) r →
                                                    ∃ natPassed, phase_passed redNat = ok natPassed ∧
                                                      (natPassed = false → Hdf5TreeWalk.readLeafMetadata l = .err) ∧
                                                      (natPassed = true →
                                                        (l.metadata.grid.length + l.metadata.permutation.length) * 8 ≤ Usize.max ∧
                                                        Hdf5TreeWalk.readLeafMetadata l = .ok l.metadata.record)))))) := by
  let closeFailed := l.attrCloseFailed || l.typeCloseFailed || l.spaceCloseFailed ||
    l.freeMemoryFailed || l.compoundCloseFailed
  obtain ⟨wClose, hwClose, hstClose⟩ := anyOk_final sem (fun _ : Fin k => !closeFailed) r
  refine ⟨wClose, hwClose, fun minC maxC hminC hmaxC => ?_⟩
  obtain ⟨allClose, mixClose, hflC, hallC, _, _⟩ := hstClose minC maxC hminC hmaxC
  have hallCEq : allClose = !closeFailed := by
    rw [hallC]; unfold PencilSpec.Algorithm.Array.Preflight.collectiveValid
    cases closeFailed <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
  refine ⟨allClose, mixClose, hflC, ?_, ?_⟩
  · intro hf
    have hcf : closeFailed = true := by
      rw [hallCEq] at hf; cases h : closeFailed <;> simp [h] at hf ⊢
    unfold Hdf5TreeWalk.readLeafMetadata
    simp [closeFailed] at hcf; simp [hcf]
  · intro ht
    have hcf : closeFailed = false := by
      rw [hallCEq] at ht; cases h : closeFailed <;> simp [h] at ht ⊢
    have hreadClean : Hdf5TreeWalk.readLeafMetadata l =
        if l.attributesOk ∧ ValidLeafMetadata l.metadata then .ok l.metadata.record else .err := by
      unfold Hdf5TreeWalk.readLeafMetadata
      simp [closeFailed] at hcf; simp [hcf]
    obtain ⟨wAttr, hwAttr, hstAttr⟩ := phase_final sem (fun _ : Fin k => l.attributesOk) r
    refine ⟨wAttr, hwAttr, fun redAttr hredAttr => ?_⟩
    have hAttrEq : Agreement.phase (fun _ : Fin k => l.attributesOk) = l.attributesOk := by
      unfold Agreement.phase PencilSpec.Algorithm.Array.Preflight.collectiveValid
      cases l.attributesOk <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
    refine ⟨l.attributesOk, by rw [← hAttrEq]; exact hstAttr redAttr hredAttr, ?_, ?_⟩
    · intro hf; rw [hreadClean, hf]; simp
    · intro hattrT
      have hreadV : Hdf5TreeWalk.readLeafMetadata l =
          if ValidLeafMetadata l.metadata then .ok l.metadata.record else .err := by
        rw [hreadClean, hattrT]; simp
      have hvOk : scalar_matches (one ver) 4#u64 = ok (ver.val == 4) := by
        rw [SerialHdf5Refinement.scalar_matches_spec, SerialHdf5Refinement.one_val]
        congr 1; simp only [List.cons.injEq, and_true]
        rw [Bool.eq_iff_iff, decide_eq_true_eq, beq_iff_eq]; exact UScalar.eq_equiv ver 4#u64
      obtain ⟨sw, rw, st, hsw, hrw, hst, hstSpec⟩ :=
        ScalarStatusRefinement.scalarStatusImpl_parallelHdf5_final typ width
      obtain ⟨cs, hcs, hcsSpec⟩ := IoDecisionsRefinement.acceptCommit_hdf5_final commit
      have hrkG := (SchemaKernelRefinement.combined_rank_in_range_iff (UScalar.cast .U64 global.len) 0#u64).1
      have hrkE := (SchemaKernelRefinement.combined_rank_in_range_iff (UScalar.cast .U64 extra.len) 0#u64).1
      have hrkC := (SchemaKernelRefinement.combined_rank_in_range_iff
        (UScalar.cast .U64 global.len) (UScalar.cast .U64 extra.len)).2.1
      obtain ⟨ec, bf, rk2, vs, g, p, hec, hbf, hrk2, hvs, hg, hp, hvlmIff⟩ :=
        SerialHdf5Refinement.ValidLeafMetadata_final l.metadata global extra grid perm width
          hglobal hextra hgrid hperm hwidth
      have hcsIff : (match (generalizing := false) cs with | .Complete => true | _ => false) = l.metadata.committed := by
        rw [hcomm]
        have hcomp := (SchemaKernelRefinement.commit_state_exhaustive commit).1
        cases cs with
        | Complete =>
          have hc := hcomp.mp hcs
          simp [hc]
        | Incomplete =>
          have hne : commit.val ≠ 0x434f_4d4d_4954_5445 := fun h => by
            have := hcomp.mpr h; simp [hcs] at this
          simp [hne]
        | Invalid =>
          have hne : commit.val ≠ 0x434f_4d4d_4954_5445 := fun h => by
            have := hcomp.mpr h; simp [hcs] at this
          simp [hne]
      have hstIff : (match (generalizing := false) st with | .Supported => true | _ => false) =
          decide (IoFormat.scalarStatusImpl .parallelHdf5 l.metadata.typ l.metadata.width = .supported) := by
        rw [htyp, hwidth, ← hstSpec]
        cases st <;> decide
      let headerOk := (ver.val == 4) &&
        (match (generalizing := false) st with | .Supported => true | _ => false) &&
        (match (generalizing := false) cs with | .Complete => true | _ => false) &&
        decide (0 < global.length) && decide ((UScalar.cast .U64 global.len).val ≤ 1024) &&
        decide ((UScalar.cast .U64 extra.len).val ≤ 1024) &&
        decide ((UScalar.cast .U64 global.len).val + (UScalar.cast .U64 extra.len).val ≤ 1024)
      obtain ⟨wH, hwH, hstH⟩ := phase_final sem (fun _ : Fin k => headerOk) r
      have hHEq : Agreement.phase (fun _ : Fin k => headerOk) = headerOk := by
        unfold Agreement.phase PencilSpec.Algorithm.Array.Preflight.collectiveValid
        cases headerOk <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
      refine ⟨ver.val == 4, sw, rw, st, cs, _, _, _,
        hvOk, hsw, hrw, hst, hcs, hrkG, hrkE, hrkC,
        wH, hwH, fun redH hredH => ?_⟩
      refine ⟨headerOk, by rw [← hHEq]; exact hstH redH hredH, ?_, ?_⟩
      · intro hf
        rw [hreadV]
        have hnotV : ¬ ValidLeafMetadata l.metadata := by
          intro hv
          have h1 : ver.val = 4 := hver.symm.trans hv.1
          have h2 : (match (generalizing := false) st with | .Supported => true | _ => false) = true := by
            rw [hstIff]; exact decide_eq_true hv.2.2.1
          have h3 : (match (generalizing := false) cs with | .Complete => true | _ => false) = true := by
            rw [hcsIff]; exact hv.2.1
          have h4 : 0 < global.length := by
            have hne := hv.2.2.2.1
            rw [hglobal] at hne
            have : 0 < (global.val.map (·.val)).length := List.length_pos_of_ne_nil hne
            simpa [Slice.length] using this
          have hcomb : global.length + extra.length ≤ 1024 := by
            have hc := hv.2.2.2.2.1
            rw [hglobal, hextra] at hc
            simpa [Slice.length] using hc
          have hT : headerOk = true := by
            simp only [headerOk, h1, beq_self_eq_true, h2, h3, h4, decide_true, Bool.true_and,
              cast_u64_val, Slice.len_val, Bool.and_eq_true, decide_eq_true_eq]
            omega
          rw [hT] at hf; cases hf
        simp [hnotV]
      · intro hHT
        let extraAttrOk := l.metadata.extraAttribute == !l.metadata.extra.isEmpty
        obtain ⟨wEx, hwEx, hstEx⟩ := phase_final sem (fun _ : Fin k => extraAttrOk) r
        have hExEq : Agreement.phase (fun _ : Fin k => extraAttrOk) = extraAttrOk := by
          unfold Agreement.phase PencilSpec.Algorithm.Array.Preflight.collectiveValid
          cases extraAttrOk <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
        refine ⟨wEx, hwEx, fun redEx hredEx => ?_⟩
        refine ⟨extraAttrOk, by rw [← hExEq]; exact hstEx redEx hredEx, ?_, ?_⟩
        · intro hf
          rw [hreadV]
          have hnotV : ¬ ValidLeafMetadata l.metadata := fun hv => by
            have : extraAttrOk = true := by simp [extraAttrOk, hv.2.2.2.2.2.1]
            rw [this] at hf; cases hf
          simp [hnotV]
        · intro hExT
          let shapeOk := bf && rk2 && vs &&
            (match (generalizing := false) g with | .Ok () => true | _ => false) && p
          obtain ⟨wSh, hwSh, hstSh⟩ := phase_final sem (fun _ : Fin k => shapeOk) r
          have hShEq : Agreement.phase (fun _ : Fin k => shapeOk) = shapeOk := by
            unfold Agreement.phase PencilSpec.Algorithm.Array.Preflight.collectiveValid
            cases shapeOk <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
          refine ⟨ec, bf, rk2, vs, g, p, hec, hbf, hrk2, hvs, hg, hp,
            wSh, hwSh, fun redSh hredSh => ?_⟩
          refine ⟨shapeOk, by rw [← hShEq]; exact hstSh redSh hredSh, ?_, ?_⟩
          · intro hf
            rw [hreadV]
            have hnotV : ¬ ValidLeafMetadata l.metadata := fun hv => by
              have hsp := (hvlmIff.mp hv).2
              cases g <;> simp_all [shapeOk]
            simp [hnotV]
          · intro hShT
            let nativeOk := decide (l.metadata.nativeShape =
              (l.metadata.global ++ l.metadata.extra).reverse) && l.metadata.typeMatches
            obtain ⟨wNat, hwNat, hstNat⟩ := phase_final sem (fun _ : Fin k => nativeOk) r
            have hNatEq : Agreement.phase (fun _ : Fin k => nativeOk) = nativeOk := by
              unfold Agreement.phase PencilSpec.Algorithm.Array.Preflight.collectiveValid
              cases nativeOk <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
            refine ⟨wNat, hwNat, fun redNat hredNat => ?_⟩
            refine ⟨nativeOk, by rw [← hNatEq]; exact hstNat redNat hredNat, ?_, ?_⟩
            · intro hf
              rw [hreadV]
              have hnotV : ¬ ValidLeafMetadata l.metadata := fun hv => by
                have hnat := (hvlmIff.mp hv).1.2.2.2.2
                have : nativeOk = true := by simp [nativeOk, hnat.1, hnat.2]
                rw [this] at hf; cases hf
              simp [hnotV]
            · intro hNatT
              have hValid : ValidLeafMetadata l.metadata := by
                apply hvlmIff.mpr
                simp only [headerOk, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hHT
                simp only [extraAttrOk, beq_iff_eq] at hExT
                simp only [nativeOk, Bool.and_eq_true, decide_eq_true_eq] at hNatT
                have hsc : IoFormat.scalarStatusImpl .parallelHdf5 l.metadata.typ l.metadata.width = .supported := by
                  have hstT := hHT.1.1.1.1.1.2
                  rw [hstIff] at hstT; exact of_decide_eq_true hstT
                have hcm : l.metadata.committed = true := by
                  rw [← hcsIff]; exact hHT.1.1.1.1.2
                exact ⟨⟨hver.trans hHT.1.1.1.1.1.1, hcm, hsc, hExT, hNatT.1, hNatT.2⟩, hShT⟩
              have hprov : (l.metadata.grid.length + l.metadata.permutation.length) * 8 ≤ Usize.max := by
                have hmax := usize_max_ge
                have hgn : l.metadata.global.length ≤ 1024 := by
                  have := hValid.2.2.2.2.1; omega
                have hgr : l.metadata.grid.length ≤ l.metadata.global.length := hValid.2.2.2.2.2.2.2.2.2.1
                have hpm : l.metadata.permutation.length = l.metadata.global.length := by
                  have hpi := hValid.2.2.2.2.2.2.2.2.2.2.2.2.1
                  unfold IoFormat.isPermutationImpl at hpi
                  simp only [Bool.and_eq_true, beq_iff_eq] at hpi
                  exact hpi.1.1
                omega
              exact ⟨hprov, by rw [hreadV, ite_eq_left hValid]⟩

/-! ## 3. `Hdf5TreeWalk.enter` (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`) -/

private lemma valid_hdf5_path_of_string (s : String) (bytes : Slice Std.U8)
    (hb : toBytes bytes = s.toUTF8.data.toList) :
    valid_hdf5_path_bytes bytes = ok (validPathImpl (s.splitOn "/")) := by
  have h := PencilSpec.Algorithm.Io.IoControls.validPathBytes_fromUTF8 s.toUTF8 s.isValidUTF8
  have hfrom : String.fromUTF8 s.toUTF8 s.isValidUTF8 = s := by
    cases s; rfl
  rw [hfrom] at h
  rw [Hdf5ControlsRefinement.valid_hdf5_path_bytes_spec, hb, h]

/-- **`Hdf5TreeWalk.enter`** (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`):
composes every collective pre-open admission gate and post-open branch of `walk` in exact Rust order:
1. link agreement, hard-link/kind check, parent consistency, `valid_hdf5_path_bytes` (`validPathImpl`),
   `tree_add_bytes` (`s.used + path.utf8ByteSize ≤ lim.bytes`), and `tree_admit_object`
   (`seen.len < lim.objects && fresh`), each agreed via `agree_phase` (`phase_word`, `allreduceMin`,
   `phase_passed`); any failure returns `.err` before opening any handle;
2. `collective_handle_phase` (`acquire v.opened`: `phase_word`, `allreduceMin`, `allreduceMax`,
   `collective_state_flags`) on groups and datasets;
3. for a `.group`, `read_group_link_count` checks `tree_child_count_within_bound` (`v.childCount ≤
   lim.objects - (s.seen 0).length - 1`) via `agree_phase`, and closes the opened group via
   `close_group` (`collective_state`) on failure (`Result.close .err v.closeFailed`);
4. for a `.dataset leaf`, `read_leaf_metadata` runs (`readLeafMetadata leaf`), then `tree_add_bytes`
   checks the metadata byte budget (`cost ≤ lim.bytes`) via `agree_phase` and `out.try_reserve(1)`
   agrees `allocOk` via `agree_phase` (on `allocOk = true`, matches `Hdf5TreeWalk.enter`; on
   `allocOk = false`, returns `Result.close .err v.closeFailed`). -/
theorem enter_final (sem : MpiSemantics k) (lim : TreeLimits)
    (maxObjects maxBytes : Std.Usize)
    (hmaxObj : maxObjects.val = lim.objects) (hmaxBytes : maxBytes.val = lim.bytes)
    (s : Cursor k) (v : Visit k)
    (pathStr : String) (pathSlice : Slice Std.U8)
    (hpath : toBytes pathSlice = pathStr.toUTF8.data.toList)
    (hsplit : v.path = pathStr.splitOn "/")
    (usedU addPathU seenLenU childCountU : Std.Usize)
    (hused : usedU.val = s.used)
    (haddPath : addPathU.val = (String.intercalate "/" v.path).utf8ByteSize)
    (hseenLen : seenLenU.val = (s.seen 0).length)
    (hchild : childCountU.val = v.childCount)
    (allocOk : Bool) (r : Fin k) :
    ∃ pathOk, valid_hdf5_path_bytes pathSlice = ok pathOk ∧
    ∃ pathNext, tree_add_bytes usedU addPathU maxBytes = ok pathNext ∧
    ∃ admitLocal : Fin k → Bool,
      (∀ q, tree_admit_object seenLenU (decide (v.ids q ∉ s.seen q)) maxObjects = ok (admitLocal q)) ∧
    let preFlag (q : Fin k) : Bool :=
      v.agreed && v.hard && pathOk && (v.path.dropLast == parentPath s) &&
        pathNext.isSome && admitLocal q &&
        (match v.kind with | .other => false | _ => true)
    ∃ wPre : Fin k → Std.I32,
      (∀ q, phase_word (preFlag q) = ok (wPre q)) ∧
      ∀ redPre : Std.I32,
        [redPre.val] = sem.allreduceMin (fun q => [(wPre q).val]) r →
        ∃ preOk, phase_passed redPre = ok preOk ∧
          (preOk = false → Hdf5TreeWalk.enter lim s v = .err) ∧
          (preOk = true →
            ((∃ q, v.opened q = .wrapperAbort) → Hdf5TreeWalk.enter lim s v = .aborted) ∧
            ((∀ q, v.opened q ≠ .wrapperAbort) →
              ∃ wOpen : Fin k → Std.I32,
                (∀ q, phase_word (v.opened q == .opened) = ok (wOpen q)) ∧
                ∀ minO maxO : Std.I32,
                  [minO.val] = sem.allreduceMin (fun q => [(wOpen q).val]) r →
                  [maxO.val] = sem.allreduceMax (fun q => [(wOpen q).val]) r →
                  ∃ allO mixO,
                    collective_state_flags minO maxO = ok (allO, mixO) ∧
                    (mixO = true → Hdf5TreeWalk.enter lim s v = .aborted) ∧
                    (mixO = false → allO = false → Hdf5TreeWalk.enter lim s v = .err) ∧
                    (mixO = false → allO = true →
                      match v.kind with
                      | .other => False
                      | .group =>
                          ∀ seenNext : Std.Usize, seenNext.val = (s.seen 0).length + 1 →
                          ∃ cntOk, tree_child_count_within_bound (UScalar.cast .U64 childCountU) seenNext maxObjects = ok cntOk ∧
                          ∃ wCnt : Fin k → Std.I32,
                            (∀ q, phase_word cntOk = ok (wCnt q)) ∧
                            ∀ redCnt : Std.I32,
                              [redCnt.val] = sem.allreduceMin (fun q => [(wCnt q).val]) r →
                              ∃ cntPassed, phase_passed redCnt = ok cntPassed ∧
                                (cntPassed = true →
                                  Hdf5TreeWalk.enter lim s v = .ok
                                    { s with
                                      seen := fun q => v.ids q :: s.seen q,
                                      used := s.used + (String.intercalate "/" v.path).utf8ByteSize,
                                      stack := (v.path, v.closeFailed) :: s.stack }) ∧
                                (cntPassed = false →
                                  ∃ wCl : Fin k → Std.I32,
                                    (∀ q, phase_word (!v.closeFailed) = ok (wCl q)) ∧
                                    ∀ minCl maxCl : Std.I32,
                                      [minCl.val] = sem.allreduceMin (fun q => [(wCl q).val]) r →
                                      [maxCl.val] = sem.allreduceMax (fun q => [(wCl q).val]) r →
                                      ∃ allCl mixCl,
                                        collective_state_flags minCl maxCl = ok (allCl, mixCl) ∧
                                        Hdf5TreeWalk.enter lim s v = if !allCl then .aborted else .err)
                      | .dataset leaf =>
                          match Hdf5TreeWalk.readLeafMetadata leaf with
                          | .aborted => Hdf5TreeWalk.enter lim s v = .aborted
                          | .err =>
                              ∃ wCl : Fin k → Std.I32,
                                (∀ q, phase_word (!v.closeFailed) = ok (wCl q)) ∧
                                ∀ minCl maxCl : Std.I32,
                                  [minCl.val] = sem.allreduceMin (fun q => [(wCl q).val]) r →
                                  [maxCl.val] = sem.allreduceMax (fun q => [(wCl q).val]) r →
                                  ∃ allCl mixCl,
                                    collective_state_flags minCl maxCl = ok (allCl, mixCl) ∧
                                    Hdf5TreeWalk.enter lim s v = if !allCl then .aborted else .err
                          | .ok info =>
                              ∀ (pathsU leafBytesU : Std.Usize),
                                pathsU.val = s.used + (String.intercalate "/" v.path).utf8ByteSize →
                                leafBytesU.val = (info.spatialRank + info.extraRank) * 8 + info.provenanceBytes →
                              ∃ costNext, tree_add_bytes pathsU leafBytesU maxBytes = ok costNext ∧
                              let leafOk := costNext.isSome && decide (v.childCount = 0)
                              ∃ wLf : Fin k → Std.I32,
                                (∀ q, phase_word (leafOk && allocOk) = ok (wLf q)) ∧
                                ∀ redLf : Std.I32,
                                  [redLf.val] = sem.allreduceMin (fun q => [(wLf q).val]) r →
                                  ∃ lfPassed, phase_passed redLf = ok lfPassed ∧
                                    (allocOk = true → lfPassed = true →
                                      Hdf5TreeWalk.enter lim s v = .ok
                                        { s with
                                          seen := fun q => v.ids q :: s.seen q,
                                          used := pathsU.val + leafBytesU.val,
                                          entries := s.entries ++ [(v.path, info.metadata)],
                                          stack := (v.path, v.closeFailed) :: s.stack }) ∧
                                    (leafOk = false →
                                      ∃ wCl : Fin k → Std.I32,
                                        (∀ q, phase_word (!v.closeFailed) = ok (wCl q)) ∧
                                        ∀ minCl maxCl : Std.I32,
                                          [minCl.val] = sem.allreduceMin (fun q => [(wCl q).val]) r →
                                          [maxCl.val] = sem.allreduceMax (fun q => [(wCl q).val]) r →
                                          ∃ allCl mixCl,
                                            collective_state_flags minCl maxCl = ok (allCl, mixCl) ∧
                                            Hdf5TreeWalk.enter lim s v = if !allCl then .aborted else .err)))) := by
  have hpathOk : valid_hdf5_path_bytes pathSlice = ok (validPathImpl v.path) := by
    rw [hsplit]
    exact valid_hdf5_path_of_string pathStr pathSlice hpath
  obtain ⟨pathNext, hpathNext, hpathSome, _⟩ := tree_add_bytes_spec usedU addPathU maxBytes
  have hpathSomeEq : pathNext.isSome = decide (s.used + (String.intercalate "/" v.path).utf8ByteSize ≤ lim.bytes) := by
    rw [hpathSome, hused, haddPath, hmaxBytes]
  let admitLocal (q : Fin k) : Bool := decide ((s.seen 0).length < lim.objects) && decide (v.ids q ∉ s.seen q)
  have hadmit : ∀ q, tree_admit_object seenLenU (decide (v.ids q ∉ s.seen q)) maxObjects = ok (admitLocal q) := by
    intro q
    rw [tree_admit_object_spec, hseenLen, hmaxObj]
  let preFlag (q : Fin k) : Bool :=
    v.agreed && v.hard && validPathImpl v.path && (v.path.dropLast == parentPath s) &&
      pathNext.isSome && admitLocal q &&
      (match v.kind with | .other => false | _ => true)
  obtain ⟨wPre, hwPre, hstPre⟩ := phase_final sem preFlag r
  refine ⟨validPathImpl v.path, hpathOk, pathNext, hpathNext, admitLocal, hadmit,
    wPre, hwPre, fun redPre hredPre => ?_⟩
  refine ⟨Agreement.phase preFlag, hstPre redPre hredPre, ?_, ?_⟩
  · intro hf
    have hnotAll : ¬ ∀ q, preFlag q = true := fun h => by
      have ht : Agreement.phase preFlag = true := by
        unfold Agreement.phase
        rw [PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff]
        exact fun q _ => h q
      rw [ht] at hf; cases hf
    push Not at hnotAll
    obtain ⟨q, hqf⟩ := hnotAll
    have hqf' : preFlag q = false := Bool.eq_false_iff.mpr hqf
    unfold Hdf5TreeWalk.enter
    dsimp only
    by_cases h1 : (!v.agreed || !v.hard || !validPathImpl v.path || v.path.dropLast != parentPath s) = true
    · simp [h1]
    · simp only [h1, Bool.false_eq_true, ↓reduceIte]
      have h1F : (!v.agreed || !v.hard || !validPathImpl v.path || v.path.dropLast != parentPath s) = false :=
        Bool.eq_false_iff.mpr h1
      simp only [Bool.or_eq_false_iff, Bool.not_eq_false', bne_eq_false_iff_eq] at h1F
      by_cases h2 : s.used + (String.intercalate "/" v.path).utf8ByteSize > lim.bytes ∨
          missingFresh s v ∨ lim.objects ≤ (s.seen 0).length
      · simp [h2]
      · simp only [h2, ↓reduceIte]
        push Not at h2
        have hps : pathNext.isSome = true := by rw [hpathSomeEq]; exact decide_eq_true (by omega)
        have hmf : v.ids q ∉ s.seen q := fun hm => h2.2.1 ⟨q, hm⟩
        have had : admitLocal q = true := by simp [admitLocal, hmf, show (s.seen 0).length < lim.objects by omega]
        cases hk : v.kind with
        | other => rfl
        | group =>
          simp only [preFlag, h1F.1.1.1, h1F.1.1.2, h1F.1.2, h1F.2, beq_self_eq_true, hps, had, hk,
            Bool.and_true] at hqf'
          cases hqf'
        | dataset leaf =>
          simp only [preFlag, h1F.1.1.1, h1F.1.1.2, h1F.1.2, h1F.2, beq_self_eq_true, hps, had, hk,
            Bool.and_true] at hqf'
          cases hqf'
  · intro ht
    have hall : ∀ q, preFlag q = true := fun q =>
      (PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff _ _).mp ht q (mem_univ q)
    have hall0 := hall 0
    simp only [preFlag, Bool.and_eq_true, beq_iff_eq] at hall0
    have hagreed : v.agreed = true := hall0.1.1.1.1.1.1
    have hhard : v.hard = true := hall0.1.1.1.1.1.2
    have hvp : validPathImpl v.path = true := hall0.1.1.1.1.2
    have hpar : v.path.dropLast = parentPath s := hall0.1.1.1.2
    have hbytes : s.used + (String.intercalate "/" v.path).utf8ByteSize ≤ lim.bytes := by
      have hp := hall0.1.1.2; rw [hpathSomeEq] at hp; exact of_decide_eq_true hp
    have hobj : (s.seen 0).length < lim.objects := by
      have ha := hall0.1.2; simp only [admitLocal, Bool.and_eq_true, decide_eq_true_eq] at ha; exact ha.1
    have hfresh : ¬ missingFresh s v := by
      rintro ⟨q, hq⟩
      have hqT := hall q
      simp only [preFlag, admitLocal, Bool.and_eq_true, decide_eq_true_eq] at hqT
      exact hqT.1.2.2 hq
    have hkindNe : v.kind ≠ .other := by
      intro h; have := hall0.2; rw [h] at this; cases this
    have henterEq : Hdf5TreeWalk.enter lim s v =
        match v.kind with
        | .other => .err
        | .group => (Hdf5TreeWalk.acquire v.opened).bind fun _ =>
            if v.childCount ≤ lim.objects - ((s.seen 0).length + 1) then
              .ok (Cursor.mk (fun q => v.ids q :: s.seen q)
                (s.used + (String.intercalate "/" v.path).utf8ByteSize)
                s.entries
                ((v.path, v.closeFailed) :: s.stack))
            else Hdf5TreeWalk.Result.close .err v.closeFailed
        | .dataset leaf => (Hdf5TreeWalk.acquire v.opened).bind fun _ =>
            match Hdf5TreeWalk.readLeafMetadata leaf with
            | .aborted => .aborted
            | .err => Hdf5TreeWalk.Result.close .err v.closeFailed
            | .ok info =>
              let cost := s.used + (String.intercalate "/" v.path).utf8ByteSize +
                (info.spatialRank + info.extraRank) * 8 + info.provenanceBytes
              if cost ≤ lim.bytes ∧ v.childCount = 0 then
                .ok (Cursor.mk (fun q => v.ids q :: s.seen q)
                  cost
                  (s.entries ++ [(v.path, info.metadata)])
                  ((v.path, v.closeFailed) :: s.stack))
              else Hdf5TreeWalk.Result.close .err v.closeFailed := by
      unfold Hdf5TreeWalk.enter
      have hnb : ¬ (s.used + (String.intercalate "/" v.path).utf8ByteSize > lim.bytes ∨
          missingFresh s v ∨ lim.objects ≤ (s.seen 0).length) := by
        rintro (h | h | h)
        · omega
        · exact hfresh h
        · omega
      simp [hagreed, hhard, hvp, hpar, hnb]
      rfl
    obtain ⟨hAcqAb, hAcqRun⟩ := acquire_final sem v.opened r
    refine ⟨?_, ?_⟩
    · intro hab
      rw [henterEq, hAcqAb hab]
      cases hk : v.kind with
      | other => exact absurd hk hkindNe
      | group => rfl
      | dataset _ => rfl
    · intro hnoAb
      obtain ⟨wOpen, hwOpen, hstOpen⟩ := hAcqRun hnoAb
      refine ⟨wOpen, hwOpen, fun minO maxO hminO hmaxO => ?_⟩
      obtain ⟨allO, mixO, hflO, hacqEq⟩ := hstOpen minO maxO hminO hmaxO
      refine ⟨allO, mixO, hflO, ?_, ?_, ?_⟩
      · intro hmixT
        rw [henterEq, hacqEq, hmixT]
        cases hk : v.kind with
        | other => exact absurd hk hkindNe
        | group => rfl
        | dataset _ => rfl
      · intro hmixF hallF
        rw [henterEq, hacqEq, hmixF, hallF]
        cases hk : v.kind with
        | other => exact absurd hk hkindNe
        | group => rfl
        | dataset _ => rfl
      · intro hmixF hallT
        have hacqOk : Hdf5TreeWalk.acquire v.opened = .ok () := by
          rw [hacqEq, hmixF, hallT]; rfl
        cases hk : v.kind with
        | other => exact hkindNe hk
        | group =>
          dsimp only
          intro seenNext hsn
          have hcnt : tree_child_count_within_bound (UScalar.cast .U64 childCountU) seenNext maxObjects =
              ok (decide (v.childCount ≤ lim.objects - ((s.seen 0).length + 1))) := by
            rw [tree_child_count_within_bound_spec, hsn, hmaxObj, cast_u64_val, hchild]
            have hle : (s.seen 0).length + 1 ≤ lim.objects := by omega
            simp [hle]
          let cntOk := decide (v.childCount ≤ lim.objects - ((s.seen 0).length + 1))
          obtain ⟨wCnt, hwCnt, hstCnt⟩ := phase_final sem (fun _ : Fin k => cntOk) r
          have hCntEq : Agreement.phase (fun _ : Fin k => cntOk) = cntOk := by
            unfold Agreement.phase PencilSpec.Algorithm.Array.Preflight.collectiveValid
            cases cntOk <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
          refine ⟨cntOk, hcnt, wCnt, hwCnt, fun redCnt hredCnt => ?_⟩
          refine ⟨cntOk, by rw [← hCntEq]; exact hstCnt redCnt hredCnt, ?_, ?_⟩
          · intro hct
            have hle : v.childCount ≤ lim.objects - ((s.seen 0).length + 1) := of_decide_eq_true hct
            rw [henterEq, hk, hacqOk]
            simp [Hdf5TreeWalk.Result.bind, hle]
          · intro hcf
            have hgt : ¬ v.childCount ≤ lim.objects - ((s.seen 0).length + 1) := of_decide_eq_false hcf
            obtain ⟨wCl, hwCl, hstCl⟩ := anyOk_final sem (fun _ : Fin k => !v.closeFailed) r
            refine ⟨wCl, hwCl, fun minCl maxCl hminCl hmaxCl => ?_⟩
            obtain ⟨allCl, mixCl, hflCl, hallCl, _, _⟩ := hstCl minCl maxCl hminCl hmaxCl
            have hallClEq : allCl = !v.closeFailed := by
              rw [hallCl]; unfold PencilSpec.Algorithm.Array.Preflight.collectiveValid
              cases v.closeFailed <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
            refine ⟨allCl, mixCl, hflCl, ?_⟩
            rw [henterEq, hk, hacqOk]
            simp only [Hdf5TreeWalk.Result.bind, hgt, ↓reduceIte, Hdf5TreeWalk.Result.close, hallClEq, Bool.not_not]
        | dataset leaf =>
          dsimp only
          cases hrlm : Hdf5TreeWalk.readLeafMetadata leaf with
          | aborted => dsimp only; rw [henterEq, hk, hacqOk]; dsimp only; rw [hrlm]; rfl
          | err =>
            dsimp only
            obtain ⟨wCl, hwCl, hstCl⟩ := anyOk_final sem (fun _ : Fin k => !v.closeFailed) r
            refine ⟨wCl, hwCl, fun minCl maxCl hminCl hmaxCl => ?_⟩
            obtain ⟨allCl, mixCl, hflCl, hallCl, _, _⟩ := hstCl minCl maxCl hminCl hmaxCl
            have hallClEq : allCl = !v.closeFailed := by
              rw [hallCl]; unfold PencilSpec.Algorithm.Array.Preflight.collectiveValid
              cases v.closeFailed <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
            refine ⟨allCl, mixCl, hflCl, ?_⟩
            rw [henterEq, hk, hacqOk]
            dsimp only
            rw [hrlm]
            simp only [Hdf5TreeWalk.Result.bind, Hdf5TreeWalk.Result.close, hallClEq, Bool.not_not]
          | ok info =>
            dsimp only
            intro pathsU leafBytesU hpathsU hleafBytesU
            obtain ⟨costNext, hcostNext, hcostSome, _⟩ := tree_add_bytes_spec pathsU leafBytesU maxBytes
            have hcostEq : costNext.isSome = decide (pathsU.val + leafBytesU.val ≤ lim.bytes) := by
              rw [hcostSome, hmaxBytes]
            let leafOk := costNext.isSome && decide (v.childCount = 0)
            obtain ⟨wLf, hwLf, hstLf⟩ := phase_final sem (fun _ : Fin k => leafOk && allocOk) r
            have hLfEq : Agreement.phase (fun _ : Fin k => leafOk && allocOk) = (leafOk && allocOk) := by
              unfold Agreement.phase PencilSpec.Algorithm.Array.Preflight.collectiveValid
              cases leafOk <;> cases allocOk <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
            refine ⟨costNext, hcostNext, wLf, hwLf, fun redLf hredLf => ?_⟩
            refine ⟨leafOk && allocOk, by rw [← hLfEq]; exact hstLf redLf hredLf, ?_, ?_⟩
            · intro halloc hlfT
              simp only [leafOk, halloc, Bool.and_true, Bool.and_eq_true, hcostEq, decide_eq_true_eq] at hlfT
              rw [henterEq, hk, hacqOk]
              dsimp only
              rw [hrlm]
              have hcostDef : s.used + (String.intercalate "/" v.path).utf8ByteSize +
                  (info.spatialRank + info.extraRank) * 8 + info.provenanceBytes =
                  pathsU.val + leafBytesU.val := by rw [hpathsU, hleafBytesU]; omega
              simp [Hdf5TreeWalk.Result.bind, hcostDef, hlfT.1, hlfT.2]
            · intro hlfF
              have hnotCond : ¬ (s.used + (String.intercalate "/" v.path).utf8ByteSize +
                  (info.spatialRank + info.extraRank) * 8 + info.provenanceBytes ≤ lim.bytes ∧
                  v.childCount = 0) := by
                rintro ⟨h1, h2⟩
                have hcostDef : pathsU.val + leafBytesU.val ≤ lim.bytes := by rw [hpathsU, hleafBytesU]; omega
                simp [hcostEq, hcostDef, h2] at hlfF
              obtain ⟨wCl, hwCl, hstCl⟩ := anyOk_final sem (fun _ : Fin k => !v.closeFailed) r
              refine ⟨wCl, hwCl, fun minCl maxCl hminCl hmaxCl => ?_⟩
              obtain ⟨allCl, mixCl, hflCl, hallCl, _, _⟩ := hstCl minCl maxCl hminCl hmaxCl
              have hallClEq : allCl = !v.closeFailed := by
                rw [hallCl]; unfold PencilSpec.Algorithm.Array.Preflight.collectiveValid
                cases v.closeFailed <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
              refine ⟨allCl, mixCl, hflCl, ?_⟩
              rw [henterEq, hk, hacqOk]
              dsimp only
              rw [hrlm]
              simp only [Hdf5TreeWalk.Result.bind, hnotCond, ↓reduceIte, Hdf5TreeWalk.Result.close, hallClEq, Bool.not_not]

/-! ## 4. `Hdf5TreeWalk.tick` (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`) -/

/-- **`Hdf5TreeWalk.tick`** (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`):
- on `.enter v`, runs `Hdf5TreeWalk.enter` through the exact `valid_hdf5_path_bytes`,
  `tree_add_bytes`, `tree_admit_object`, `tree_child_count_within_bound`, `agree_phase`, and
  `collective_state` gates;
- on `.leave`, pops the top open group `(p, failed)` from `s.stack` and runs `close_group`
  (`close_agreed` -> `collective_state`: `phase_word`, `MPI_Allreduce(MIN)`, `MPI_Allreduce(MAX)`,
  `collective_state_flags`), aborting when `!allCl` (`failed = true`) and returning `.ok` otherwise. -/
theorem tick_final (sem : MpiSemantics k) (lim : TreeLimits)
    (maxObjects maxBytes : Std.Usize)
    (hmaxObj : maxObjects.val = lim.objects) (hmaxBytes : maxBytes.val = lim.bytes)
    (s : Cursor k) (e : Event k) (r : Fin k) :
    match e with
    | .leave =>
        match s.stack with
        | [] => Hdf5TreeWalk.tick lim s .leave = .err
        | (_, failed) :: rest =>
            ∃ wCl : Fin k → Std.I32,
              (∀ q, phase_word (!failed) = ok (wCl q)) ∧
              ∀ minCl maxCl : Std.I32,
                [minCl.val] = sem.allreduceMin (fun q => [(wCl q).val]) r →
                [maxCl.val] = sem.allreduceMax (fun q => [(wCl q).val]) r →
                ∃ allCl mixCl,
                  collective_state_flags minCl maxCl = ok (allCl, mixCl) ∧
                  Hdf5TreeWalk.tick lim s .leave =
                    if !allCl then .aborted else .ok { s with stack := rest }
    | .enter v =>
        ∀ (pathStr : String) (pathSlice : Slice Std.U8) (usedU addPathU seenLenU childCountU : Std.Usize),
          toBytes pathSlice = pathStr.toUTF8.data.toList →
          v.path = pathStr.splitOn "/" →
          usedU.val = s.used →
          addPathU.val = (String.intercalate "/" v.path).utf8ByteSize →
          seenLenU.val = (s.seen 0).length →
          childCountU.val = v.childCount →
          ∃ pathOk, valid_hdf5_path_bytes pathSlice = ok pathOk ∧
          ∃ pathNext, tree_add_bytes usedU addPathU maxBytes = ok pathNext ∧
          ∃ admitLocal : Fin k → Bool,
            (∀ q, tree_admit_object seenLenU (decide (v.ids q ∉ s.seen q)) maxObjects = ok (admitLocal q)) ∧
          let preFlag (q : Fin k) : Bool :=
            v.agreed && v.hard && pathOk && (v.path.dropLast == parentPath s) &&
              pathNext.isSome && admitLocal q &&
              (match v.kind with | .other => false | _ => true)
          ∃ wPre : Fin k → Std.I32,
            (∀ q, phase_word (preFlag q) = ok (wPre q)) ∧
            ∀ redPre : Std.I32,
              [redPre.val] = sem.allreduceMin (fun q => [(wPre q).val]) r →
              ∃ preOk, phase_passed redPre = ok preOk ∧
                (preOk = false → Hdf5TreeWalk.tick lim s (.enter v) = .err) ∧
                (preOk = true → Hdf5TreeWalk.tick lim s (.enter v) = Hdf5TreeWalk.enter lim s v) := by
  cases e with
  | leave =>
    cases hst : s.stack with
    | nil => simp [Hdf5TreeWalk.tick, hst]
    | cons top rest =>
      obtain ⟨p, failed⟩ := top
      obtain ⟨wCl, hwCl, hstCl⟩ := anyOk_final sem (fun _ : Fin k => !failed) r
      refine ⟨wCl, hwCl, fun minCl maxCl hminCl hmaxCl => ?_⟩
      obtain ⟨allCl, mixCl, hflCl, hallCl, _, _⟩ := hstCl minCl maxCl hminCl hmaxCl
      have hallClEq : allCl = !failed := by
        rw [hallCl]; unfold PencilSpec.Algorithm.Array.Preflight.collectiveValid
        cases failed <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
      refine ⟨allCl, mixCl, hflCl, ?_⟩
      simp only [Hdf5TreeWalk.tick, hst, Hdf5TreeWalk.Result.close, hallClEq, Bool.not_not]
  | enter v =>
    intro pathStr pathSlice usedU addPathU seenLenU childCountU hpath hsplit hused haddPath hseenLen hchild
    obtain ⟨pathOk, hpo, pathNext, hpn, admitLocal, hadm, wPre, hwPre, hresPre⟩ :=
      enter_final sem lim maxObjects maxBytes hmaxObj hmaxBytes s v pathStr pathSlice hpath hsplit
        usedU addPathU seenLenU childCountU hused haddPath hseenLen hchild true r
    exact ⟨pathOk, hpo, pathNext, hpn, admitLocal, hadm, wPre, hwPre, fun redPre hredPre =>
      let ⟨preOk, hpp, hF, _⟩ := hresPre redPre hredPre
      ⟨preOk, hpp, hF, fun _ => rfl⟩⟩

/-! ## 5. `Hdf5TreeWalk.unwind` (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`) -/

/-- **`Hdf5TreeWalk.unwind`** (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`):
when an error unwinds the open ancestor groups in `s.stack`, each frame runs `close_group`
(`close_agreed` -> `collective_state`: `phase_word`, `MPI_Allreduce(MIN)`, `MPI_Allreduce(MAX)`,
`collective_state_flags`). The unwind aborts iff any ancestor fails to close (`s.stack.any Prod.snd`),
and otherwise propagates `.err`. -/
theorem unwind_final (sem : MpiSemantics k) (s : Cursor k) (r : Fin k) :
    (∀ entry ∈ s.stack,
      ∃ w : Fin k → Std.I32,
        (∀ q, phase_word (!entry.2) = ok (w q)) ∧
        ∀ minW maxW : Std.I32,
          [minW.val] = sem.allreduceMin (fun q => [(w q).val]) r →
          [maxW.val] = sem.allreduceMax (fun q => [(w q).val]) r →
          ∃ allOk mixed,
            collective_state_flags minW maxW = ok (allOk, mixed) ∧
            allOk = !entry.2) ∧
    (∃ wAll : Fin k → Std.I32,
      (∀ q, phase_word (!(s.stack.any Prod.snd)) = ok (wAll q)) ∧
      ∀ minA maxA : Std.I32,
        [minA.val] = sem.allreduceMin (fun q => [(wAll q).val]) r →
        [maxA.val] = sem.allreduceMax (fun q => [(wAll q).val]) r →
        ∃ allClean mixClean,
          collective_state_flags minA maxA = ok (allClean, mixClean) ∧
          Hdf5TreeWalk.unwind s = if !allClean then .aborted else .err) := by
  refine ⟨?_, ?_⟩
  · intro entry _
    obtain ⟨w, hw, hst⟩ := anyOk_final sem (fun _ : Fin k => !entry.2) r
    refine ⟨w, hw, fun minW maxW hmin hmax => ?_⟩
    obtain ⟨allOk, mixed, hfl, hall, _, _⟩ := hst minW maxW hmin hmax
    have heq : allOk = !entry.2 := by
      rw [hall]; unfold PencilSpec.Algorithm.Array.Preflight.collectiveValid
      cases entry.2 <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
    exact ⟨allOk, mixed, hfl, heq⟩
  · obtain ⟨wAll, hwAll, hstAll⟩ := anyOk_final sem (fun _ : Fin k => !(s.stack.any Prod.snd)) r
    refine ⟨wAll, hwAll, fun minA maxA hminA hmaxA => ?_⟩
    obtain ⟨allClean, mixClean, hflA, hallA, _, _⟩ := hstAll minA maxA hminA hmaxA
    have heq : allClean = !(s.stack.any Prod.snd) := by
      rw [hallA]; unfold PencilSpec.Algorithm.Array.Preflight.collectiveValid
      cases s.stack.any Prod.snd <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
    refine ⟨allClean, mixClean, hflA, ?_⟩
    simp only [Hdf5TreeWalk.unwind, Hdf5TreeWalk.Result.close, heq, Bool.not_not]

/-! ## 6. `Hdf5TreeWalk.walkDfs` (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`) -/

/-- **`Hdf5TreeWalk.walkDfs`** (`hdf5_io/session/tree.rs::Hdf5FileSession::walk`):
composes `tick` and `unwind` across every event sequence `es`:
- on a full valid traversal (`Reaches lim s es t`), `walkDfs lim s es = .ok t`;
- at the first failing event (`front ++ e :: rest`, `Reaches lim s front t`), either `tick lim t e = .err`
  and `walkDfs` runs `unwind` (closing every ancestor on `t.stack` via `collective_state`:
  `phase_word`, `MPI_Allreduce(MIN)`, `MPI_Allreduce(MAX)`, `collective_state_flags`), or
  `tick lim t e = .aborted` and `walkDfs` aborts immediately;
- at any `.enter v` step reaching `t`, `valid_hdf5_path_bytes`, `tree_add_bytes`, `tree_admit_object`,
  and `agree_phase` (`phase_word`, `phase_passed`) decide admission directly on
  `walkDfs lim s (front ++ .enter v :: rest)` (unwinding `t` on `preOk = false`, and checking
  `tree_child_count_within_bound` on an opened `.group` child). -/
theorem walkDfs_final (sem : MpiSemantics k) (lim : TreeLimits)
    (maxObjects maxBytes : Std.Usize)
    (hmaxObj : maxObjects.val = lim.objects) (hmaxBytes : maxBytes.val = lim.bytes)
    (s : Cursor k) (es : List (Event k)) (r : Fin k) :
    (∀ t, Reaches lim s es t → Hdf5TreeWalk.walkDfs lim s es = .ok t) ∧
    (∀ front e rest t, es = front ++ e :: rest → Reaches lim s front t →
      (Hdf5TreeWalk.tick lim t e = .aborted → Hdf5TreeWalk.walkDfs lim s es = .aborted) ∧
      (Hdf5TreeWalk.tick lim t e = .err →
        ∃ wAll : Fin k → Std.I32,
          (∀ q, phase_word (!(t.stack.any Prod.snd)) = ok (wAll q)) ∧
          ∀ minA maxA : Std.I32,
            [minA.val] = sem.allreduceMin (fun q => [(wAll q).val]) r →
            [maxA.val] = sem.allreduceMax (fun q => [(wAll q).val]) r →
            ∃ allClean mixClean,
              collective_state_flags minA maxA = ok (allClean, mixClean) ∧
              Hdf5TreeWalk.walkDfs lim s es = if !allClean then .aborted else .err)) ∧
    (∀ front v rest t, es = front ++ .enter v :: rest → Reaches lim s front t →
      ∀ (pathStr : String) (pathSlice : Slice Std.U8) (usedU addPathU seenLenU childCountU : Std.Usize),
        toBytes pathSlice = pathStr.toUTF8.data.toList →
        v.path = pathStr.splitOn "/" →
        usedU.val = t.used →
        addPathU.val = (String.intercalate "/" v.path).utf8ByteSize →
        seenLenU.val = (t.seen 0).length →
        childCountU.val = v.childCount →
        ∃ pathOk, valid_hdf5_path_bytes pathSlice = ok pathOk ∧
        ∃ pathNext, tree_add_bytes usedU addPathU maxBytes = ok pathNext ∧
        ∃ admitLocal : Fin k → Bool,
          (∀ q, tree_admit_object seenLenU (decide (v.ids q ∉ t.seen q)) maxObjects = ok (admitLocal q)) ∧
        let preFlag (q : Fin k) : Bool :=
          v.agreed && v.hard && pathOk && (v.path.dropLast == parentPath t) &&
            pathNext.isSome && admitLocal q &&
            (match v.kind with | .other => false | _ => true)
        ∃ wPre : Fin k → Std.I32,
          (∀ q, phase_word (preFlag q) = ok (wPre q)) ∧
          ∀ redPre : Std.I32,
            [redPre.val] = sem.allreduceMin (fun q => [(wPre q).val]) r →
            ∃ preOk, phase_passed redPre = ok preOk ∧
              (preOk = false → Hdf5TreeWalk.walkDfs lim s es = Hdf5TreeWalk.unwind t) ∧
              (preOk = true → v.kind = .group → (∀ q, v.opened q = .opened) →
                ∀ seenNext : Std.Usize, seenNext.val = (t.seen 0).length + 1 →
                  ∃ cntOk, tree_child_count_within_bound (UScalar.cast .U64 childCountU) seenNext maxObjects = ok cntOk ∧
                    (cntOk = false → Hdf5TreeWalk.walkDfs lim s es =
                      if v.closeFailed then .aborted else Hdf5TreeWalk.unwind t))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro t hreach
    have h := walkDfs_append hreach []
    simpa [Hdf5TreeWalk.walkDfs] using h
  · intro front e rest t hes hreach
    subst hes
    refine ⟨fun hab => ?_, fun herr => ?_⟩
    · rw [walkDfs_append hreach, Hdf5TreeWalk.walkDfs, hab]
    · obtain ⟨_, wAll, hwAll, hstAll⟩ := unwind_final sem t r
      refine ⟨wAll, hwAll, fun minA maxA hminA hmaxA => ?_⟩
      obtain ⟨allClean, mixClean, hflA, hunw⟩ := hstAll minA maxA hminA hmaxA
      refine ⟨allClean, mixClean, hflA, ?_⟩
      rw [walkDfs_append hreach, Hdf5TreeWalk.walkDfs, herr, hunw]
  · intro front v rest t hes hreach pathStr pathSlice usedU addPathU seenLenU childCountU
      hpath hsplit hused haddPath hseenLen hchild
    subst hes
    obtain ⟨pathOk, hpo, pathNext, hpn, admitLocal, hadm, wPre, hwPre, hresPre⟩ :=
      enter_final sem lim maxObjects maxBytes hmaxObj hmaxBytes t v pathStr pathSlice hpath hsplit
        usedU addPathU seenLenU childCountU hused haddPath hseenLen hchild true r
    refine ⟨pathOk, hpo, pathNext, hpn, admitLocal, hadm, wPre, hwPre, fun redPre hredPre => ?_⟩
    obtain ⟨preOk, hpp, hF, hT⟩ := hresPre redPre hredPre
    refine ⟨preOk, hpp, ?_, ?_⟩
    · intro hpreF
      rw [walkDfs_append hreach, Hdf5TreeWalk.walkDfs, Hdf5TreeWalk.tick, hF hpreF]
    · intro hpreT hgrp hopen seenNext hsn
      obtain ⟨_, hRun⟩ := hT hpreT
      have hnoAb : ∀ q, v.opened q ≠ .wrapperAbort := fun q h => by rw [hopen q] at h; cases h
      obtain ⟨wOpen, hwOpen, hstOpen⟩ := hRun hnoAb
      have hw1 : ∀ q, wOpen q = 1#i32 := fun q => by
        have hq := hwOpen q
        rw [hopen q] at hq
        unfold phase_word at hq
        simp at hq
        exact hq.symm
      have hmin1 : [(1#i32).val] = sem.allreduceMin (fun q => [(wOpen q).val]) r := by
        rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl) r]
        simp [hw1, List.ofFn_succ]
      have hmax1 : [(1#i32).val] = sem.allreduceMax (fun q => [(wOpen q).val]) r := by
        rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl) r]
        simp [hw1, List.ofFn_succ]
      obtain ⟨allO, mixO, hflO, _, _, hOk⟩ := hstOpen 1#i32 1#i32 hmin1 hmax1
      have hflEq : allO = true ∧ mixO = false := by
        unfold collective_state_flags at hflO
        simp at hflO
        exact ⟨hflO.1, hflO.2⟩
      have hgrpRes := hOk hflEq.2 hflEq.1
      rw [hgrp] at hgrpRes
      obtain ⟨cntOk, hcnt, wCnt, hwCnt, hstCnt⟩ := hgrpRes seenNext hsn
      refine ⟨cntOk, hcnt, fun hcntF => ?_⟩
      have hwCnt0 : ∀ q, wCnt q = 0#i32 := fun q => by
        have hq := hwCnt q
        rw [hcntF] at hq
        unfold phase_word at hq
        simp at hq
        exact hq.symm
      have hred0 : [(0#i32).val] = sem.allreduceMin (fun q => [(wCnt q).val]) r := by
        rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl) r]
        simp [hwCnt0, List.ofFn_succ]
      obtain ⟨cntPassed, hppCnt, _, hCntFail⟩ := hstCnt 0#i32 hred0
      have hcpF : cntPassed = false := by
        unfold phase_passed at hppCnt
        simp at hppCnt
        exact hppCnt
      obtain ⟨wCl, hwCl, hstCl⟩ := hCntFail hcpF
      let clW : Std.I32 := if !v.closeFailed then 1#i32 else 0#i32
      have hwClEq : ∀ q, wCl q = clW := fun q => by
        have hq := hwCl q
        unfold phase_word at hq
        cases hcf : v.closeFailed <;> simp [clW, hcf] at hq ⊢ <;> exact hq.symm
      have hclMin : [clW.val] = sem.allreduceMin (fun q => [(wCl q).val]) r := by
        rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl) r]
        simp [hwClEq, List.ofFn_succ]
      have hclMax : [clW.val] = sem.allreduceMax (fun q => [(wCl q).val]) r := by
        rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl) r]
        simp [hwClEq, List.ofFn_succ]
      obtain ⟨allCl, mixCl, hflCl, henterCl⟩ := hstCl clW clW hclMin hclMax
      have hallClEq : allCl = !v.closeFailed := by
        unfold collective_state_flags at hflCl
        cases hcf : v.closeFailed <;> simp [clW, hcf] at hflCl ⊢ <;> exact hflCl.1
      rw [walkDfs_append hreach, Hdf5TreeWalk.walkDfs, Hdf5TreeWalk.tick, henterCl, hallClEq]
      cases v.closeFailed <;> simp

/-! ## 7. `Hdf5TreeWalk.inspectTree` (`hdf5_io/session/tree.rs::Hdf5FileSession::inspect_tree`) -/

/-- **`Hdf5TreeWalk.inspectTree`** (`hdf5_io/session/tree.rs::Hdf5FileSession::inspect_tree`):
1. `self.root()` acquires the root group via `collective_handle_phase` (`phase_word`,
   `MPI_Allreduce(MIN)`, `MPI_Allreduce(MAX)`, `collective_state_flags`), aborting on wrapperAbort
   or mixed open and returning `.err` on all-failed open before `close_group`;
2. after inserting the root identity (`seen.len() = 1`), `self.walk` runs `read_group_link_count`
   with `tree_child_count_within_bound(count, 1, MAX_OBJECTS)` (`1 + tree.links.length ≤ lim.objects`)
   agreed via `agree_phase` (`phase_word`, `MPI_Allreduce(MIN)`, `phase_passed`), and on success runs
   `walkDfs` (`valid_hdf5_path_bytes`, `tree_add_bytes`, `tree_admit_object`);
3. finally `close_group(root)` runs `close_agreed` (`collective_state`), turning any returning
   result into `.aborted` iff `tree.rootCloseFailed = true`. -/
theorem inspectTree_final (sem : MpiSemantics k) (lim : TreeLimits)
    (maxObjects rootCountU : Std.Usize)
    (hmaxObj : maxObjects.val = lim.objects)
    (tree : Input k) (hrootCount : rootCountU.val = tree.links.length) (r : Fin k) :
    ((∃ q, tree.rootOpened q = .wrapperAbort) → Hdf5TreeWalk.inspectTree lim tree = .aborted) ∧
    ((∀ q, tree.rootOpened q ≠ .wrapperAbort) →
      ∃ wRoot : Fin k → Std.I32,
        (∀ q, phase_word (tree.rootOpened q == .opened) = ok (wRoot q)) ∧
        ∀ minR maxR : Std.I32,
          [minR.val] = sem.allreduceMin (fun q => [(wRoot q).val]) r →
          [maxR.val] = sem.allreduceMax (fun q => [(wRoot q).val]) r →
          ∃ allR mixR,
            collective_state_flags minR maxR = ok (allR, mixR) ∧
            (mixR = true → Hdf5TreeWalk.inspectTree lim tree = .aborted) ∧
            (mixR = false → allR = false → Hdf5TreeWalk.inspectTree lim tree = .err) ∧
            (mixR = false → allR = true →
              ∃ rootCntOk, tree_child_count_within_bound (UScalar.cast .U64 rootCountU) 1#usize maxObjects = ok rootCntOk ∧
              let rootGate := tree.countsAgree && rootCntOk
              ∃ wGate : Fin k → Std.I32,
                (∀ q, phase_word rootGate = ok (wGate q)) ∧
                ∀ redGate : Std.I32,
                  [redGate.val] = sem.allreduceMin (fun q => [(wGate q).val]) r →
                  ∃ gatePassed, phase_passed redGate = ok gatePassed ∧
                    ∃ wClose : Fin k → Std.I32,
                      (∀ q, phase_word (!tree.rootCloseFailed) = ok (wClose q)) ∧
                      ∀ minCl maxCl : Std.I32,
                        [minCl.val] = sem.allreduceMin (fun q => [(wClose q).val]) r →
                        [maxCl.val] = sem.allreduceMax (fun q => [(wClose q).val]) r →
                        ∃ allCl mixCl,
                          collective_state_flags minCl maxCl = ok (allCl, mixCl) ∧
                          Hdf5TreeWalk.inspectTree lim tree =
                            if !allCl then .aborted
                            else if !gatePassed then .err
                            else (Hdf5TreeWalk.walkDfs lim (initial tree.root) (forest tree.links)).bind
                              fun s => .ok s.entries)) := by
  obtain ⟨hAcqAb, hAcqRun⟩ := acquire_final sem tree.rootOpened r
  refine ⟨?_, ?_⟩
  · intro hab
    unfold Hdf5TreeWalk.inspectTree
    rw [hAcqAb hab]; rfl
  · intro hnoAb
    obtain ⟨wRoot, hwRoot, hstRoot⟩ := hAcqRun hnoAb
    refine ⟨wRoot, hwRoot, fun minR maxR hminR hmaxR => ?_⟩
    obtain ⟨allR, mixR, hflR, hacqEq⟩ := hstRoot minR maxR hminR hmaxR
    refine ⟨allR, mixR, hflR, ?_, ?_, ?_⟩
    · intro hmixT; unfold Hdf5TreeWalk.inspectTree; rw [hacqEq, hmixT]; rfl
    · intro hmixF hallF; unfold Hdf5TreeWalk.inspectTree; rw [hacqEq, hmixF, hallF]; rfl
    · intro hmixF hallT
      have hacqOk : Hdf5TreeWalk.acquire tree.rootOpened = .ok () := by
        rw [hacqEq, hmixF, hallT]; rfl
      have hcntSpec := tree_child_count_within_bound_spec (UScalar.cast .U64 rootCountU) 1#usize maxObjects
      have hcntEq : decide ((1#usize).val ≤ maxObjects.val ∧
          (UScalar.cast .U64 rootCountU).val ≤ maxObjects.val - (1#usize).val) =
          decide (1 + tree.links.length ≤ lim.objects) := by
        have h1 : (1#usize).val = 1 := rfl
        rw [hmaxObj, cast_u64_val, hrootCount, h1, decide_eq_decide]
        omega
      rw [hcntEq] at hcntSpec
      let rootCntOk := decide (1 + tree.links.length ≤ lim.objects)
      let rootGate := tree.countsAgree && rootCntOk
      obtain ⟨wGate, hwGate, hstGate⟩ := phase_final sem (fun _ : Fin k => rootGate) r
      have hGateEq : Agreement.phase (fun _ : Fin k => rootGate) = rootGate := by
        unfold Agreement.phase PencilSpec.Algorithm.Array.Preflight.collectiveValid
        cases rootGate <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
      obtain ⟨wClose, hwClose, hstClose⟩ := anyOk_final sem (fun _ : Fin k => !tree.rootCloseFailed) r
      refine ⟨rootCntOk, hcntSpec, wGate, hwGate, fun redGate hredGate => ?_⟩
      refine ⟨rootGate, by rw [← hGateEq]; exact hstGate redGate hredGate,
        wClose, hwClose, fun minCl maxCl hminCl hmaxCl => ?_⟩
      obtain ⟨allCl, mixCl, hflCl, hallCl, _, _⟩ := hstClose minCl maxCl hminCl hmaxCl
      have hallClEq : allCl = !tree.rootCloseFailed := by
        rw [hallCl]; unfold PencilSpec.Algorithm.Array.Preflight.collectiveValid
        cases tree.rootCloseFailed <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
      refine ⟨allCl, mixCl, hflCl, ?_⟩
      unfold Hdf5TreeWalk.inspectTree Hdf5TreeWalk.Result.bind Hdf5TreeWalk.Result.close
      rw [hacqOk]
      simp only [hallClEq, Bool.not_not]
      cases hrcf : tree.rootCloseFailed
      · simp only [Bool.false_eq_true, ↓reduceIte]
        by_cases hcond : tree.countsAgree = true ∧ 1 + tree.links.length ≤ lim.objects
        · have hrg : rootGate = true := by simp [rootGate, rootCntOk, hcond.1, hcond.2]
          simp [hcond, hrg]
        · have hrg : rootGate = false := by
            cases hca : tree.countsAgree
            · simp [rootGate, hca]
            · have hgt : ¬ 1 + tree.links.length ≤ lim.objects := fun h => hcond ⟨hca, h⟩
              simp [rootGate, rootCntOk, hca, hgt]
          simp [hcond, hrg]
      · simp

end PencilSpec.Impl.Io.Hdf5TreeWalkRefinement
