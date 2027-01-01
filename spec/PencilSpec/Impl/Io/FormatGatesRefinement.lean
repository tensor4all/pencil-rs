import Aeneas
import PencilSpec.Algorithm.MpiSemantics
import PencilSpec.Algorithm.Io.IoFormat
import PencilSpec.Algorithm.Io.HeaderDecisions
import PencilSpec.Algorithm.Io.IoControls
import PencilSpec.Impl.MpiProtocolKernel
import PencilSpec.Impl.SerialLayoutKernel
import PencilSpec.Impl.SchemaKernel
import PencilSpec.Impl.FormatKernel
import PencilSpec.Impl.Hdf5ControlKernel
import PencilSpec.Impl.RefinementCommon
import PencilSpec.Impl.Io.IoCommon
import PencilSpec.Impl.Io.IoDecisionsRefinement
import PencilSpec.Impl.Io.FormatKernelRefinement
import PencilSpec.Impl.Io.SchemaKernelRefinement
import PencilSpec.Impl.Io.MpiProtocolKernelRefinement
import PencilSpec.Impl.Io.MpiOptionsAndCatalogRefinement
import PencilSpec.Impl.Io.NamedRecordRefinement
import PencilSpec.Impl.Io.Hdf5ControlsRefinement
import PencilSpec.Impl.Io.SerialHdf5Refinement
import PencilSpec.Impl.Io.AgreementProtocolRefinement
import PencilSpec.Impl.Io.AgreementEntryRefinement
import PencilSpec.Impl.Io.CollectionsProtocolRefinement

/-!
# Parallel HDF5 attributes and format/collection gates (#445, PR 11b1)

Finals for the five format-gate and parallel-attribute declarations:
- `anyOk_final` (`mpi_io.rs::collective_state`: `IoFormat.anyOk`)
- `metadataGateImpl_final` (`hdf5_io.rs::metadata_gate`: `IoFormat.metadataGateImpl`)
- `readParallel_final` (`hdf5_io.rs::read_schema_metadata`: `HeaderDecisions.Attributes.readParallel`)
- `bytesOk_final` (`collections.rs::prepare_metadata`: `IoFormat.Checks.bytesOk`)
- `checksRun_{anonMpi,namedMpi,anonHdf5,namedHdf5}_final` (`collections.rs::{mpi_read,
  named_read_collection, hdf5_read, hdf5_named_read}`: `IoFormat.Checks.run`)
-/

namespace PencilSpec.Impl.Io.FormatGatesRefinement

open Aeneas Aeneas.Std Result
open Finset
open PencilSpec.Spec.Io.IoPersistence
open PencilSpec.Algorithm
open PencilSpec.Algorithm.Io
open PencilSpec.Algorithm.Io.HeaderDecisions
open PencilSpec.Impl
open PencilSpec.Impl.MpiProtocolKernel
open PencilSpec.Impl.SerialLayoutKernel
open PencilSpec.Impl.RefinementCommon PencilSpec.Impl.Io.IoCommon
open PencilSpec.Impl.Io.MpiProtocolKernelRefinement
open PencilSpec.Impl.Io.AgreementProtocolRefinement
open PencilSpec.Impl.Io.AgreementEntryRefinement
open PencilSpec.Impl.Io.CollectionsProtocolRefinement
open PencilSpec.Impl.Io.SerialHdf5Refinement

variable {k : ℕ} [NeZero k]

/-! ## Local helpers -/

private lemma ok_inj {α : Type} {a b : α} (h : (ok a : Result α) = ok b) : a = b := by
  have hs : (ok a : Result α) ⦃ z => z = a ⦄ := by simp [WP.spec_ok]
  rw [h] at hs
  exact (by simpa [WP.spec_ok] using hs : b = a).symm

private lemma inf'_cast (f : Fin k → ℕ) :
    univ.inf' univ_nonempty (fun s => (f s : ℤ)) = ((univ.inf' univ_nonempty f : ℕ) : ℤ) :=
  (apply_inf'_eq_inf'_comp univ_nonempty (fun n : ℕ => (n : ℤ))
    (fun a b => Nat.cast_min a b)).symm

private lemma sup'_cast (f : Fin k → ℕ) :
    univ.sup' univ_nonempty (fun s => (f s : ℤ)) = ((univ.sup' univ_nonempty f : ℕ) : ℤ) :=
  (apply_sup'_eq_sup'_comp univ_nonempty (fun n : ℕ => (n : ℤ))
    (fun a b => Nat.cast_max a b)).symm

theorem collective_state_flags_spec (minimum maximum : Std.I32) :
    collective_state_flags minimum maximum =
      ok (decide (minimum.val = 1), decide (maximum.val = 1 ∧ minimum.val = 0)) := by
  unfold collective_state_flags
  by_cases hmax : maximum = 1#i32
  · have hm : maximum.val = 1 := (IScalar.eq_equiv maximum 1#i32).1 hmax
    have h1 : (1#i32).val = 1 := by decide
    simp only [hmax, ↓reduceIte, h1, true_and]
    congr 1; apply Prod.ext
    · rw [decide_eq_decide]; exact IScalar.eq_equiv minimum 1#i32
    · rw [decide_eq_decide]; exact IScalar.eq_equiv minimum 0#i32
  · have hm : maximum.val ≠ 1 := fun h => hmax ((IScalar.eq_equiv maximum 1#i32).2 h)
    simp only [hmax, ↓reduceIte, hm, false_and, decide_false]
    congr 1; apply Prod.ext
    · rw [decide_eq_decide]; exact IScalar.eq_equiv minimum 1#i32
    · rfl

private lemma valuesEqual_fixed_iff (sem : MpiSemantics k)
    (operation : Fin k → Std.U64) (counts : Fin k → Std.Usize) (r : Fin k)
    (fixed : Fin k → Array Std.U64 5#usize)
    (hwire : ∀ s, wireU64 (fixed s).to_slice = [0x494f0000, ((operation s).val : ℤ), 4, ((counts s).val : ℤ), 1])
    (minH maxH : Slice Std.U64)
    (hminH : wireU64 minH = sem.allreduceMin (fun s => wireU64 (fixed s).to_slice) r)
    (hmaxH : wireU64 maxH = sem.allreduceMax (fun s => wireU64 (fixed s).to_slice) r) :
    ∃ headerEq, values_equal_u64 minH maxH = ok headerEq ∧
      (headerEq = true ↔ ∀ s, (operation s).val = (operation r).val ∧ (counts s).val = (counts r).val) := by
  have hlen : ∀ s, (fixed s).to_slice.length = 5 := fun s => by simp [Array.to_slice]
  have hveq := valuesEqual_final sem (fun s => (fixed s).to_slice) hlen r minH maxH hminH hmaxH
  refine ⟨decide (Agreement.valuesEqual fun s (i : Fin 5) => ((fixed s).to_slice.val[i.val]!).val), hveq, ?_⟩
  rw [decide_eq_true_eq, Agreement.valuesEqual_iff]
  have hwireGet : ∀ s (i : Fin 5), (((fixed s).to_slice.val[i.val]!).val : ℤ) =
      (wireU64 (fixed s).to_slice)[i.val]! := by
    intro s i
    have hl : (fixed s).to_slice.val.length = 5 := hlen s
    have hlt : i.val < (fixed s).to_slice.val.length := by omega
    have hltm : i.val < ((fixed s).to_slice.val.map fun x => (x.val : ℤ)).length := by simp [i.isLt]
    simp only [wireU64, List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem hlt,
      List.getElem?_eq_getElem hltm, Option.getD_some, List.getElem_map]
  constructor
  · intro h s
    have hsr := h s r
    have h1 : ((fixed s).to_slice.val[1]!).val = ((fixed r).to_slice.val[1]!).val :=
      congrFun hsr ⟨1, by decide⟩
    have h3 : ((fixed s).to_slice.val[3]!).val = ((fixed r).to_slice.val[3]!).val :=
      congrFun hsr ⟨3, by decide⟩
    have hop : ((operation s).val : ℤ) = ((operation r).val : ℤ) := by
      have ha := hwireGet s ⟨1, by decide⟩
      have hb := hwireGet r ⟨1, by decide⟩
      rw [hwire s] at ha; rw [hwire r] at hb
      simp only [List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero,
        Option.getD_some] at ha hb
      rw [← ha, ← hb]
      simp only [List.getElem!_eq_getElem?_getD] at h1
      exact_mod_cast h1
    have hct : ((counts s).val : ℤ) = ((counts r).val : ℤ) := by
      have ha := hwireGet s ⟨3, by decide⟩
      have hb := hwireGet r ⟨3, by decide⟩
      rw [hwire s] at ha; rw [hwire r] at hb
      simp only [List.getElem!_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_cons_zero,
        Option.getD_some] at ha hb
      rw [← ha, ← hb]
      simp only [List.getElem!_eq_getElem?_getD] at h3
      exact_mod_cast h3
    exact ⟨Int.ofNat.inj hop, Int.ofNat.inj hct⟩
  · intro h s q
    funext i
    have hsi : (((fixed s).to_slice.val[i.val]!).val : ℤ) = (((fixed q).to_slice.val[i.val]!).val : ℤ) := by
      rw [hwireGet s i, hwireGet q i, hwire s, hwire q, (h s).1, (h q).1, (h s).2, (h q).2]
    exact Int.ofNat.inj hsi

/-! ## 1. `IoFormat.anyOk` (`mpi_io.rs::collective_state`) -/

/-- **`IoFormat.anyOk`** (`mpi_io.rs::collective_state`): every rank sends `phase_word (ok s)` to
`MPI_Allreduce(MIN, i32, 1)` and `MPI_Allreduce(MAX, i32, 1)`, and `collective_state_flags` decodes
`(allOk, mixed)`: `allOk` is `collectiveValid`, `mixed` is `anyOk ∧ ¬allOk`, and `allOk || mixed`
is `IoFormat.anyOk ok`. -/
theorem anyOk_final (sem : MpiSemantics k) (okFlags : Fin k → Bool) (r : Fin k) :
    ∃ word : Fin k → Std.I32,
      (∀ s, phase_word (okFlags s) = ok (word s)) ∧
      ∀ minW maxW : Std.I32,
        [minW.val] = sem.allreduceMin (fun s => [(word s).val]) r →
        [maxW.val] = sem.allreduceMax (fun s => [(word s).val]) r →
        ∃ allOk mixed,
          collective_state_flags minW maxW = ok (allOk, mixed) ∧
          allOk = PencilSpec.Algorithm.Array.Preflight.collectiveValid univ_nonempty okFlags ∧
          mixed = (IoFormat.anyOk okFlags && !allOk) ∧
          (allOk || mixed) = IoFormat.anyOk okFlags := by
  choose word hword hval using fun s => phase_word_spec (okFlags s)
  refine ⟨word, hword, fun minW maxW hmin hmax => ?_⟩
  rw [sem.allreduceMin_lanes 1 _ (fun _ => rfl) r] at hmin
  rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl) r] at hmax
  simp only [List.ofFn_succ, List.ofFn_zero, List.cons.injEq, and_true] at hmin hmax
  let ind : Fin k → ℕ := fun s => PencilSpec.Algorithm.Array.Preflight.indicator (okFlags s)
  have hindLe : ∀ b : Bool, PencilSpec.Algorithm.Array.Preflight.indicator b ≤ 1 := by
    intro b; cases b <;> decide
  have hminNat : minW.val = ((univ.inf' univ_nonempty ind : ℕ) : ℤ) := by
    rw [hmin, ← inf'_cast]; simp [ind, hval]
  have hmaxNat : maxW.val = ((univ.sup' univ_nonempty ind : ℕ) : ℤ) := by
    rw [hmax, ← sup'_cast]; simp [ind, hval]
  have hminLe1 : univ.inf' univ_nonempty ind ≤ 1 :=
    le_trans (Finset.inf'_le (f := ind) (mem_univ (0 : Fin k))) (hindLe (okFlags 0))
  have hmaxLe1 : univ.sup' univ_nonempty ind ≤ 1 := by
    rw [Finset.sup'_le_iff]; intro s _; exact hindLe (okFlags s)
  have hminLeMax : univ.inf' univ_nonempty ind ≤ univ.sup' univ_nonempty ind :=
    le_trans (Finset.inf'_le (f := ind) (mem_univ (0 : Fin k)))
      (Finset.le_sup' (f := ind) (mem_univ (0 : Fin k)))
  rw [collective_state_flags_spec]
  refine ⟨_, _, rfl, ?_, ?_, ?_⟩
  · unfold PencilSpec.Algorithm.Array.Preflight.collectiveValid
    change decide (minW.val = 1) = decide (0 < univ.inf' univ_nonempty ind)
    rw [decide_eq_decide, hminNat]
    omega
  · unfold IoFormat.anyOk
    change decide (maxW.val = 1 ∧ minW.val = 0) =
      (decide (0 < univ.sup' univ_nonempty ind) && !decide (minW.val = 1))
    rw [hminNat, hmaxNat]
    generalize univ.inf' univ_nonempty ind = mn at *
    generalize univ.sup' univ_nonempty ind = mx at *
    interval_cases mn <;> interval_cases mx <;> decide
  · unfold IoFormat.anyOk
    change (decide (minW.val = 1) || decide (maxW.val = 1 ∧ minW.val = 0)) =
      decide (0 < univ.sup' univ_nonempty ind)
    rw [hminNat, hmaxNat]
    generalize univ.inf' univ_nonempty ind = mn at *
    generalize univ.sup' univ_nonempty ind = mx at *
    interval_cases mn <;> interval_cases mx <;> decide

/-! ## 2. `IoFormat.metadataGateImpl` (`hdf5_io.rs::metadata_gate`) -/

/-- **`IoFormat.metadataGateImpl`** (`hdf5_io.rs::metadata_gate`): runs `collective_state`
(`phase_word`, `MPI_Allreduce(MIN)`, `MPI_Allreduce(MAX)`, `collective_state_flags`) on the local
booleans `okFlags` and returns `none` when `allOk`, `some mismatch` when `mixed`, and
`some ((err r).getD mismatch)` when every rank failed. -/
theorem metadataGateImpl_final (sem : MpiSemantics k) {α : Type} (mismatch : α)
    (okFlags : Fin k → Bool) (err : Fin k → Option α) (r : Fin k) :
    ∃ word : Fin k → Std.I32,
      (∀ s, phase_word (okFlags s) = ok (word s)) ∧
      ∀ minW maxW : Std.I32,
        [minW.val] = sem.allreduceMin (fun s => [(word s).val]) r →
        [maxW.val] = sem.allreduceMax (fun s => [(word s).val]) r →
        ∃ allOk mixed,
          collective_state_flags minW maxW = ok (allOk, mixed) ∧
          IoFormat.metadataGateImpl mismatch okFlags err r =
            if allOk then none
            else if mixed then some mismatch
            else some ((err r).getD mismatch) := by
  obtain ⟨word, hword, hstate⟩ := anyOk_final sem okFlags r
  refine ⟨word, hword, fun minW maxW hmin hmax => ?_⟩
  obtain ⟨allOk, mixed, hflags, hall, hmix, _⟩ := hstate minW maxW hmin hmax
  refine ⟨allOk, mixed, hflags, ?_⟩
  unfold IoFormat.metadataGateImpl
  rw [← hall, hmix]
  cases allOk <;> simp

/-! ## 3. `HeaderDecisions.Attributes.readParallel` (`hdf5_io.rs::read_schema_metadata`) -/

/-- Non-ok outcomes of `hdf5_io::read_agreed_attr_phase` in `read_schema_metadata` (`Read` mode):
`sizeLimit` (`length.checked_mul(8)` overflow), `metadataMismatch` (missing attribute, wrong type,
or `attribute_length` rejection), `invalidFile` (32-bit `usize::try_from(dim)` overflow in
`attribute_length`), `allocationFailed` (`try_reserve_exact`), `collectivePrecondition` (agreement
failure on `agree_bytes` / `agree_phase`), or `hdf5` (native HDF5 call error). -/
inductive ParallelAttrError where
  | sizeLimit
  | metadataMismatch
  | invalidFile
  | allocationFailed
  | collectivePrecondition
  | hdf5
  deriving DecidableEq

/-- Public `IoError` bucket for `read_schema_metadata` (`Read` mode) when a staged attribute read
returns `ParallelAttrError`. `none` denotes an error outside `HeaderDecisions.Check` (`AllocationFailed`,
`CollectivePrecondition`, or native `Hdf5`); `some c` maps directly into `Check`. -/
def ParallelAttrError.toCheck : ParallelAttrError → Option Check
  | .sizeLimit => some (.error (.failed .sizeLimit))
  | .metadataMismatch => some (.error (.failed .metadataMismatch))
  | .invalidFile => some (.error (.failed .invalidFile))
  | .allocationFailed | .collectivePrecondition | .hdf5 => none

/-- One `read_attr` `?` gate in `read_schema_metadata`: on `.error err`, returns early without
reading later attributes or invoking later kernels; only on `.ok a` does `next a` run. -/
def parallelAttrStage {α : Type} (read : Except ParallelAttrError α)
    (next : α → Option Check) : Option Check :=
  match read with
  | .error err => err.toCheck
  | .ok a => next a

private lemma scalar_matches_one (x y : Std.U64) :
    scalar_matches (one x) y = ok (x.val == y.val) := by
  rw [SerialHdf5Refinement.scalar_matches_spec, SerialHdf5Refinement.one_val]
  congr 1
  simp only [List.cons.injEq, and_true]
  rw [Bool.eq_iff_iff, decide_eq_true_eq, beq_iff_eq]
  exact UScalar.eq_equiv x y

private def commit_complete_bool (cs : SchemaKernel.CommitStateKernel) : Bool :=
  match cs with | .Complete => true | _ => false

/-- **`HeaderDecisions.Attributes.readParallel`** (`hdf5_io.rs::read_schema_metadata`,
`SchemaReadMode::Read`): staged branch-by-branch in Rust's exact read and agreement order for both
`usize` widths:
1. `read_attr` for `Version`, `Commit`, `Rank`, `TypeCode` (each staged via `parallelAttrStage`,
   agreeing identical values across ranks via `agree_bytes` before returning);
2. `Metadata::check_retired_scalar` (`retired_scalar_width` + `check_retired_scalar`): a retired
   scalar on v4 exits immediately with `UnsupportedScalar` before reading `Width` or `ExtraRank`;
3. `read_attr` for `Width` and `ExtraRank`;
4. `expected.matches_view` (five `scalar_matches` calls in short-circuit order), `rank_in_range`
   on `erank[0]`, `accept_commit` (`commit_state` on `commit[0]`), and the first `metadata_gate`
   (`phase_word` + `MPI_Allreduce(MIN)` + `MPI_Allreduce(MAX)` + `collective_state_flags`): a
   rejection exits before `finish_schema_shapes` without binding shape attributes (and on success
   `extraRank.val = vextra.length ≤ 1024 ≤ Usize.max`, discharging `erank[0] as usize` on both
   32- and 64-bit targets);
5. `finish_schema_shapes`: if `0 < vextra.length`, `read_attr` for `ExtraShape`; else
   `attribute_absent_phase` (`metadata_gate` on `!extraExists`); then `read_attr` for
   `GlobalShape`, `WriterGrid`, `WriterPermutation`; then `metadata_acceptance`
   (`element_count_u64_two`, `shape_bytes_fit(..., false, vwidth)`, `valid_shape`, `same_extents`
   for global and extra, `check_writer_grid`, `is_permutation`) and the final `metadata_gate`.

Every branch where attribute reads succeed (and every `metadataMismatch` at a shape-attribute gate,
as `shapesOk = false`) equals `Attributes.readParallel`. -/
theorem readParallel_final (sem : MpiSemantics k) (vglobal vextra : Slice Std.Usize)
    (vcode : Std.U64) (vwidth : Std.Usize) (r : Fin k)
    (verRead : Except ParallelAttrError Std.U64) :
    (∀ err, verRead = .error err → ∀ next, parallelAttrStage verRead next = err.toCheck) ∧
    (∀ ver : Std.U64, verRead = .ok ver → ∀ version : Slice Std.U64, version.val = [ver] →
      (∀ next, parallelAttrStage verRead next = next ver) ∧
      ∀ commitRead : Except ParallelAttrError Std.U64,
        (∀ err, commitRead = .error err → ∀ next, parallelAttrStage commitRead next = err.toCheck) ∧
        (∀ commit : Std.U64, commitRead = .ok commit →
          (∀ next, parallelAttrStage commitRead next = next commit) ∧
          ∀ rankRead : Except ParallelAttrError Std.U64,
            (∀ err, rankRead = .error err → ∀ next, parallelAttrStage rankRead next = err.toCheck) ∧
            (∀ rank : Std.U64, rankRead = .ok rank →
              (∀ next, parallelAttrStage rankRead next = next rank) ∧
              ∀ codeRead : Except ParallelAttrError Std.U64,
                (∀ err, codeRead = .error err → ∀ next, parallelAttrStage codeRead next = err.toCheck) ∧
                (∀ code : Std.U64, codeRead = .ok code →
                  (∀ next, parallelAttrStage codeRead next = next code) ∧
                  ∃ rw kret,
                    FormatKernel.retired_scalar_width code = ok rw ∧
                    check_retired_scalar version rw.isSome = ok kret ∧
                    (∀ e, kret = .Err e → ∀ width extraRank shapesOk,
                      Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width, extraRank, shapesOk⟩
                        (requestedOf vglobal vextra vcode vwidth) r = .error (.unsupportedScalar code.val)) ∧
                    (∀ okv, kret = .Ok okv →
                      ∀ widthRead : Except ParallelAttrError Std.U64,
                        (∀ err, widthRead = .error err → ∀ next, parallelAttrStage widthRead next = err.toCheck) ∧
                        (∀ width : Std.U64, widthRead = .ok width →
                          (∀ next, parallelAttrStage widthRead next = next width) ∧
                          ∀ extraRankRead : Except ParallelAttrError Std.U64,
                            (∀ err, extraRankRead = .error err → ∀ next, parallelAttrStage extraRankRead next = err.toCheck) ∧
                            (∀ extraRank : Std.U64, extraRankRead = .ok extraRank →
                              (∀ next, parallelAttrStage extraRankRead next = next extraRank) ∧
                              ∃ mvVer mvRank mvCode mvWidth mvExtra erOk cs,
                                scalar_matches version 4#u64 = ok mvVer ∧
                                scalar_matches (one rank) (UScalar.cast .U64 vglobal.len) = ok mvRank ∧
                                scalar_matches (one code) vcode = ok mvCode ∧
                                scalar_matches (one width) (UScalar.cast .U64 vwidth) = ok mvWidth ∧
                                scalar_matches (one extraRank) (UScalar.cast .U64 vextra.len) = ok mvExtra ∧
                                SchemaKernel.rank_in_range extraRank = ok erOk ∧
                                SchemaKernel.commit_state commit = ok cs ∧
                                let metaOk := mvVer && mvRank && mvCode && mvWidth && mvExtra && erOk
                                let csOk := match (generalizing := false) cs with | .Complete => true | _ => false
                                let gate1Flag := metaOk && csOk
                                ∃ w1 : Fin k → Std.I32,
                                  (∀ s, phase_word gate1Flag = ok (w1 s)) ∧
                                  ∀ min1 max1 : Std.I32,
                                    [min1.val] = sem.allreduceMin (fun s => [(w1 s).val]) r →
                                    [max1.val] = sem.allreduceMax (fun s => [(w1 s).val]) r →
                                    ∃ all1 mix1,
                                      collective_state_flags min1 max1 = ok (all1, mix1) ∧
                                      (all1 = false → ∀ shapesOk,
                                        Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, shapesOk⟩
                                          (requestedOf vglobal vextra vcode vwidth) r =
                                          if !metaOk then .error (.failed .metadataMismatch)
                                          else match (generalizing := false) cs with
                                            | .Incomplete => .error (.failed .incompleteFile)
                                            | .Invalid => .error (.failed .invalidFile)
                                            | .Complete => .error (.failed .metadataMismatch)) ∧
                                      (all1 = true →
                                        extraRank.val = vextra.length ∧ extraRank.val ≤ 1024 ∧ extraRank.val ≤ Usize.max ∧
                                        let afterExtra (stored : Slice Std.U64) : Prop :=
                                          ∀ globalRead : Except ParallelAttrError (Slice Std.U64),
                                            (∀ err, globalRead = .error err →
                                              (∀ next, parallelAttrStage globalRead next = err.toCheck) ∧
                                              (err = .metadataMismatch →
                                                Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                  (requestedOf vglobal vextra vcode vwidth) r = .error (.failed .metadataMismatch))) ∧
                                            (∀ global : Slice Std.U64, globalRead = .ok global →
                                              (∀ next, parallelAttrStage globalRead next = next global) ∧
                                              ∀ gridRead : Except ParallelAttrError (Slice Std.U64),
                                                (∀ err, gridRead = .error err →
                                                  (∀ next, parallelAttrStage gridRead next = err.toCheck) ∧
                                                  (err = .metadataMismatch →
                                                    Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                      (requestedOf vglobal vextra vcode vwidth) r = .error (.failed .metadataMismatch))) ∧
                                                (∀ grid : Slice Std.U64, gridRead = .ok grid →
                                                  (∀ next, parallelAttrStage gridRead next = next grid) ∧
                                                  ∀ permRead : Except ParallelAttrError (Slice Std.U64),
                                                    (∀ err, permRead = .error err →
                                                      (∀ next, parallelAttrStage permRead next = err.toCheck) ∧
                                                      (err = .metadataMismatch →
                                                        Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                          (requestedOf vglobal vextra vcode vwidth) r = .error (.failed .metadataMismatch))) ∧
                                                    (∀ perm : Slice Std.U64, permRead = .ok perm →
                                                      (∀ next, parallelAttrStage permRead next = next perm) ∧
                                                      ∃ ec bf vs gs xs g p,
                                                        FormatKernel.element_count_u64_two global stored = ok ec ∧
                                                        shape_bytes_fit ec false (UScalar.cast .U64 vwidth) = ok bf ∧
                                                        FormatKernel.valid_shape global = ok vs ∧
                                                        SchemaKernel.same_extents global vglobal = ok gs ∧
                                                        SchemaKernel.same_extents stored vextra = ok xs ∧
                                                        SchemaKernel.check_writer_grid grid vglobal.len = ok g ∧
                                                        FormatKernel.is_permutation perm vglobal.len = ok p ∧
                                                        let shapeOk := bf && vs && gs && xs && (match (generalizing := false) g with | .Ok () => true | _ => false) && p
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
                                        if 0 < vextra.length then
                                          ∀ extraRead : Except ParallelAttrError (Slice Std.U64),
                                            (∀ err, extraRead = .error err →
                                              (∀ next, parallelAttrStage extraRead next = err.toCheck) ∧
                                              (err = .metadataMismatch →
                                                Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                  (requestedOf vglobal vextra vcode vwidth) r = .error (.failed .metadataMismatch))) ∧
                                            (∀ stored : Slice Std.U64, extraRead = .ok stored →
                                              (∀ next, parallelAttrStage extraRead next = next stored) ∧ afterExtra stored)
                                        else
                                          ∀ extraExists : Fin k → Bool,
                                            ∃ wAbs : Fin k → Std.I32,
                                              (∀ s, phase_word (!extraExists s) = ok (wAbs s)) ∧
                                              ∀ minAbs maxAbs : Std.I32,
                                                [minAbs.val] = sem.allreduceMin (fun s => [(wAbs s).val]) r →
                                                [maxAbs.val] = sem.allreduceMax (fun s => [(wAbs s).val]) r →
                                                ∃ allAbs mixAbs,
                                                  collective_state_flags minAbs maxAbs = ok (allAbs, mixAbs) ∧
                                                  (allAbs = false →
                                                    Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                                                      (requestedOf vglobal vextra vcode vwidth) r = .error (.failed .metadataMismatch)) ∧
                                                  (allAbs = true → afterExtra noExtra))))))))) := by
  have gateConst (b : Bool) (e : Option Failure) :
      IoFormat.metadataGateImpl Failure.metadataMismatch (fun _ : Fin k => b) (fun _ => e) r =
        if b then none else some (e.getD .metadataMismatch) := by
    have hsp := IoFormat.metadataGateImpl_refines_spec Failure.metadataMismatch
      (fun _ : Fin k => b) (fun _ => e)
    cases b with
    | true => exact hsp.1 (fun _ => rfl) r
    | false => exact hsp.2.2 (fun _ => rfl) r
  refine ⟨fun err h next => by rw [h]; rfl, fun ver hver version hversion => ⟨fun next => by rw [hver]; rfl, ?_⟩⟩
  intro commitRead
  refine ⟨fun err h next => by rw [h]; rfl, fun commit hcommit => ⟨fun next => by rw [hcommit]; rfl, ?_⟩⟩
  intro rankRead
  refine ⟨fun err h next => by rw [h]; rfl, fun rank hrank => ⟨fun next => by rw [hrank]; rfl, ?_⟩⟩
  intro codeRead
  refine ⟨fun err h next => by rw [h]; rfl, fun code hcode => ⟨fun next => by rw [hcode]; rfl, ?_⟩⟩
  obtain ⟨_, rw, _, hrw, _, hrwMap, _⟩ := FormatKernelRefinement.scalar_tables_refines_public.1 code
  have hretEq : rw.isSome = (IoFormat.retired.lookup code.val).isSome := by
    rw [← hrwMap]; cases rw <;> rfl
  have hchk := IoDecisionsRefinement.check_retired_scalar_eq version rw.isSome
  refine ⟨rw, _, hrw, hchk, ?_, ?_⟩
  · intro e he width extraRank shapesOk
    simp only [hversion, hretEq] at he
    have hv4 : ver.val = 4 ∧ (IoFormat.retired.lookup code.val).isSome = true := by
      split_ifs at he with hcond
      exact hcond
    unfold Attributes.readParallel require
    simp [hv4.1, hv4.2, Bind.bind, Except.bind]
  · intro okv hokv widthRead
    have hnotret : (ver.val == 4 && (IoFormat.retired.lookup code.val).isSome) = false := by
      simp only [hversion, hretEq] at hokv
      by_contra hbad
      simp only [Bool.not_eq_false, Bool.and_eq_true, beq_iff_eq] at hbad
      simp [hbad.1, hbad.2] at hokv
    refine ⟨fun err h next => by rw [h]; rfl, fun width hwidth => ⟨fun next => by rw [hwidth]; rfl, ?_⟩⟩
    intro extraRankRead
    refine ⟨fun err h next => by rw [h]; rfl, fun extraRank her => ⟨fun next => by rw [her]; rfl, ?_⟩⟩
    have hmvVer : scalar_matches version 4#u64 = ok (ver.val == 4) := by
      rw [SerialHdf5Refinement.scalar_matches_spec, hversion]
      congr 1; simp only [List.cons.injEq, and_true]
      rw [Bool.eq_iff_iff, decide_eq_true_eq, beq_iff_eq]; exact UScalar.eq_equiv ver 4#u64
    have hmvRank : scalar_matches (one rank) (UScalar.cast .U64 vglobal.len) =
        ok (rank.val == vglobal.length) := by
      rw [scalar_matches_one, cast_u64_val, Slice.len_val]
    have hmvCode : scalar_matches (one code) vcode = ok (code.val == vcode.val) :=
      scalar_matches_one code vcode
    have hmvWidth : scalar_matches (one width) (UScalar.cast .U64 vwidth) =
        ok (width.val == vwidth.val) := by
      rw [scalar_matches_one, cast_u64_val]
    have hmvExtra : scalar_matches (one extraRank) (UScalar.cast .U64 vextra.len) =
        ok (extraRank.val == vextra.length) := by
      rw [scalar_matches_one, cast_u64_val, Slice.len_val]
    have herOk : SchemaKernel.rank_in_range extraRank = ok (decide (extraRank.val ≤ 1024)) :=
      (SchemaKernelRefinement.combined_rank_in_range_iff extraRank 0#u64).1
    obtain ⟨cs, hcs, hacc⟩ := IoDecisionsRefinement.acceptCommit_hdf5_final commit
    let mvVer := ver.val == 4
    let mvRank := rank.val == vglobal.length
    let mvCode := code.val == vcode.val
    let mvWidth := width.val == vwidth.val
    let mvExtra := extraRank.val == vextra.length
    let erOk := decide (extraRank.val ≤ 1024)
    let metaOk := mvVer && mvRank && mvCode && mvWidth && mvExtra && erOk
    let csOk := match (generalizing := false) cs with | .Complete => true | _ => false
    let gate1Flag := metaOk && csOk
    have hscalars : ∀ shapesOk,
        ((Attributes.mk ver.val commit.val rank.val code.val width.val extraRank.val shapesOk).matchesView
            (requestedOf vglobal vextra vcode vwidth) && decide (extraRank.val ≤ 1024)) = metaOk := by
      intro shapesOk
      simp [Attributes.matchesView, requestedOf, metaOk, mvVer, mvRank, mvCode, mvWidth, mvExtra, erOk, Slice.length]
    have hcommitOpt :
        (match acceptCommit commit.val with
          | .error (.failed e) => some e
          | _ => none) =
        (match (generalizing := false) cs with
          | .Complete => none
          | .Incomplete => some Failure.incompleteFile
          | .Invalid => some Failure.invalidFile) := by
      rw [hacc]; cases cs <;> rfl
    have hcommitIsNone :
        (match acceptCommit commit.val with
          | .error (.failed e) => some e
          | _ => none).isNone = csOk := by
      rw [hcommitOpt]; cases cs <;> rfl
    obtain ⟨w1, hw1, hst1⟩ := anyOk_final sem (fun _ : Fin k => gate1Flag) r
    refine ⟨mvVer, mvRank, mvCode, mvWidth, mvExtra, erOk, cs,
      hmvVer, hmvRank, hmvCode, hmvWidth, hmvExtra, herOk, hcs,
      w1, hw1, fun min1 max1 hmin1 hmax1 => ?_⟩
    obtain ⟨all1, mix1, hfl1, hall1, _, _⟩ := hst1 min1 max1 hmin1 hmax1
    have hall1Eq : all1 = gate1Flag := by
      rw [hall1]
      unfold PencilSpec.Algorithm.Array.Preflight.collectiveValid
      cases gate1Flag <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
    refine ⟨all1, mix1, hfl1, ?_, ?_⟩
    · intro hf shapesOk
      have hg1 : gate1Flag = false := hall1Eq.symm.trans hf
      unfold Attributes.readParallel require
      simp only [hnotret, hscalars shapesOk, hacc, gateConst,
        Bool.not_false, ↓reduceIte, Bind.bind, Except.bind]
      cases hmo : metaOk <;> cases cs <;>
        simp_all [gate1Flag, csOk, metaOk, IoDecisionsRefinement.acceptOf]
    · intro ht
      have hg1 : gate1Flag = true := hall1Eq.symm.trans ht
      have hmo : metaOk = true := (Bool.and_eq_true _ _).mp hg1 |>.1
      have herEq : extraRank.val = vextra.length := by
        simp only [metaOk, mvExtra, Bool.and_eq_true, beq_iff_eq] at hmo
        exact hmo.1.2
      have herLe : extraRank.val ≤ 1024 := by
        simp only [metaOk, erOk, Bool.and_eq_true, decide_eq_true_eq] at hmo
        exact hmo.2
      have hmax := usize_max_ge
      have hshapesOnly : ∀ shapesOk,
          Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, shapesOk⟩
            (requestedOf vglobal vextra vcode vwidth) r =
            if shapesOk then .ok () else .error (.failed .metadataMismatch) := by
        intro shapesOk
        unfold Attributes.readParallel require
        simp only [hnotret, hscalars shapesOk, hacc, gateConst,
          Bool.not_false, ↓reduceIte, Bind.bind, Except.bind]
        cases cs <;> simp [gate1Flag, csOk, hmo, IoDecisionsRefinement.acceptOf] at hg1 ⊢
        cases shapesOk <;> rfl
      have hafter : ∀ stored : Slice Std.U64,
          ∀ globalRead : Except ParallelAttrError (Slice Std.U64),
            (∀ err, globalRead = .error err →
              (∀ next, parallelAttrStage globalRead next = err.toCheck) ∧
              (err = .metadataMismatch →
                Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                  (requestedOf vglobal vextra vcode vwidth) r = .error (.failed .metadataMismatch))) ∧
            (∀ global : Slice Std.U64, globalRead = .ok global →
              (∀ next, parallelAttrStage globalRead next = next global) ∧
              ∀ gridRead : Except ParallelAttrError (Slice Std.U64),
                (∀ err, gridRead = .error err →
                  (∀ next, parallelAttrStage gridRead next = err.toCheck) ∧
                  (err = .metadataMismatch →
                    Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                      (requestedOf vglobal vextra vcode vwidth) r = .error (.failed .metadataMismatch))) ∧
                (∀ grid : Slice Std.U64, gridRead = .ok grid →
                  (∀ next, parallelAttrStage gridRead next = next grid) ∧
                  ∀ permRead : Except ParallelAttrError (Slice Std.U64),
                    (∀ err, permRead = .error err →
                      (∀ next, parallelAttrStage permRead next = err.toCheck) ∧
                      (err = .metadataMismatch →
                        Attributes.readParallel ⟨ver.val, commit.val, rank.val, code.val, width.val, extraRank.val, false⟩
                          (requestedOf vglobal vextra vcode vwidth) r = .error (.failed .metadataMismatch))) ∧
                    (∀ perm : Slice Std.U64, permRead = .ok perm →
                      (∀ next, parallelAttrStage permRead next = next perm) ∧
                      ∃ ec bf vs gs xs g p,
                        FormatKernel.element_count_u64_two global stored = ok ec ∧
                        shape_bytes_fit ec false (UScalar.cast .U64 vwidth) = ok bf ∧
                        FormatKernel.valid_shape global = ok vs ∧
                        SchemaKernel.same_extents global vglobal = ok gs ∧
                        SchemaKernel.same_extents stored vextra = ok xs ∧
                        SchemaKernel.check_writer_grid grid vglobal.len = ok g ∧
                        FormatKernel.is_permutation perm vglobal.len = ok p ∧
                        let shapeOk := bf && vs && gs && xs && (match (generalizing := false) g with | .Ok () => true | _ => false) && p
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
        intro stored globalRead
        refine ⟨fun err h => ⟨fun next => by rw [h]; rfl, fun _ => hshapesOnly false⟩,
          fun global hglob => ⟨fun next => by rw [hglob]; rfl, fun gridRead => ?_⟩⟩
        refine ⟨fun err h => ⟨fun next => by rw [h]; rfl, fun _ => hshapesOnly false⟩,
          fun grid hgrid => ⟨fun next => by rw [hgrid]; rfl, fun permRead => ?_⟩⟩
        refine ⟨fun err h => ⟨fun next => by rw [h]; rfl, fun _ => hshapesOnly false⟩,
          fun perm hperm => ⟨fun next => by rw [hperm]; rfl, ?_⟩⟩
        obtain ⟨-, ec, hec, -, -⟩ := FormatKernelRefinement.element_count_u64_two_refines_spec global stored
        obtain ⟨vs, hvs, -⟩ := wp_spec_to_exists (FormatKernelRefinement.valid_shape_spec global)
        have hgs := (SchemaKernelRefinement.same_extents_iff global vglobal).1
        have hxs := (SchemaKernelRefinement.same_extents_iff stored vextra).1
        obtain ⟨g, hgk, -, -, -⟩ := SchemaKernelRefinement.check_writer_grid_refines_both_backends grid vglobal.len
        have hp := FormatKernelRefinement.is_permutation_refines_spec perm vglobal.len
        have hbf := SerialHdf5Refinement.shape_bytes_fit_spec ec false (UScalar.cast .U64 vwidth)
        let bf := match (generalizing := false) ec with | none => false | some _ => true
        let gs := decide (global.val.map (·.val) = vglobal.val.map (·.val))
        let xs := decide (stored.val.map (·.val) = vextra.val.map (·.val))
        let shapeOk := bf && vs && gs && xs &&
          (match (generalizing := false) g with | .Ok () => true | _ => false) &&
          IoFormat.isPermutationImpl vglobal.len.val (perm.val.map (·.val))
        obtain ⟨w2, hw2, hst2⟩ := anyOk_final sem (fun _ : Fin k => shapeOk) r
        refine ⟨ec, bf, vs, gs, xs, g, _, hec, hbf, hvs, hgs, hxs, hgk, hp, w2, hw2,
          fun min2 max2 hmin2 hmax2 => ?_⟩
        obtain ⟨all2, mix2, hfl2, hall2, _, _⟩ := hst2 min2 max2 hmin2 hmax2
        have hall2Eq : all2 = shapeOk := by
          rw [hall2]
          unfold PencilSpec.Algorithm.Array.Preflight.collectiveValid
          cases shapeOk <;> simp [PencilSpec.Algorithm.Array.Preflight.indicator]
        exact ⟨all2, mix2, hfl2, by rw [hall2Eq, hshapesOnly shapeOk]⟩
      refine ⟨herEq, herLe, by omega, ?_⟩
      dsimp only
      split_ifs with hpos
      · intro extraRead
        refine ⟨fun err h => ⟨fun next => by rw [h]; rfl, fun _ => hshapesOnly false⟩,
          fun stored hst => ⟨fun next => by rw [hst]; rfl, hafter stored⟩⟩
      · intro extraExists
        obtain ⟨wAbs, hwAbs, hstAbs⟩ := anyOk_final sem (fun s => !extraExists s) r
        refine ⟨wAbs, hwAbs, fun minAbs maxAbs hminAbs hmaxAbs => ?_⟩
        obtain ⟨allAbs, mixAbs, hflAbs, _, _, _⟩ := hstAbs minAbs maxAbs hminAbs hmaxAbs
        exact ⟨allAbs, mixAbs, hflAbs, fun _ => hshapesOnly false, fun _ => hafter noExtra⟩

/-! ## 4. `IoFormat.Checks.bytesOk` (`collections.rs::prepare_metadata`) -/

/-- **`IoFormat.Checks.bytesOk`** (`collections.rs::prepare_metadata`, `preflight = Some _`):
each rank computes `data.len().checked_mul(count)` and (when it fits `usize`) calls
`checked_local_byte_count(combined, width, MPI_LOCAL_BYTE_LIMIT)`, producing `PriorityLimit` (word
`2` via `preparation_state_word`) whenever `localElements s * count * width > PublicMpiByteLimit`;
`agree_prepared` reduces those words via `MPI_Allreduce(MAX, i32, 1)` and `preparation_outcome`:
- when `c.bytesOk = false`, `preparation_outcome` is `.PriorityLimit` (`IoError::SizeLimit`) on
  every rank regardless of other local errors;
- when `c.bytesOk = true`, every rank's `checked_mul` and `checked_local_byte_count` succeed
  (returning exact local byte counts `≤ PublicMpiByteLimit`), and when no later preflight check
  fails (`otherErr = fun _ => none`), `preparation_outcome` is `.Ok`. -/
theorem bytesOk_final (sem : MpiSemantics k) {count : Std.Usize}
    (c : IoFormat.Checks k count.val)
    (localElems : Fin k → Std.Usize) (width : Std.Usize)
    (helem : ∀ s, (localElems s).val = c.localElements s)
    (hwidth : width.val = c.width) (hwidthPos : 0 < c.width)
    (otherErr : Fin k → Option AgreementEntry.LocalError)
    (r : Fin k) :
    let localByteErr (s : Fin k) : Option AgreementEntry.LocalError :=
      if (localElems s).val * count.val ≤ Usize.max then
        if (localElems s).val * count.val * width.val ≤ PublicMpiByteLimit then otherErr s
        else some .byteLimit
      else some .byteLimit
    (∀ s (combined : Std.Usize), combined.val = (localElems s).val * count.val →
      ∃ cb, checked_local_byte_count combined width 2147483647#usize = ok cb ∧
        ((c.localElements s * count.val * c.width ≤ PublicMpiByteLimit →
            ∃ b, cb = .Ok b ∧ b.val = c.localElements s * count.val * c.width) ∧
         (PublicMpiByteLimit < c.localElements s * count.val * c.width →
            cb = .Err .LocalByteLimit))) ∧
    ∃ w : Fin k → Std.I32,
      (∀ s, preparation_state_word (preparationLocalOf (localByteErr s)) = ok (w s)) ∧
      ∀ red : Std.I32,
        [red.val] = sem.allreduceMax (fun s => [(w s).val]) r →
        ∃ outcome, preparation_outcome red = ok outcome ∧
          (c.bytesOk = false → outcome = .PriorityLimit) ∧
          (c.bytesOk = true →
            (∀ s, c.localElements s * count.val ≤ Usize.max) ∧
            ((∀ s, otherErr s = none) → outcome = .Ok)) := by
  have hmax := usize_max_ge
  have hlimVal : PublicMpiByteLimit = 2147483647 := rfl
  have hlimU : (2147483647#usize).val = 2147483647 := by scalar_tac
  refine ⟨?_, ?_⟩
  · intro s combined hcomb
    obtain ⟨cb, hcb, hspec⟩ := checked_local_byte_count_spec combined width 2147483647#usize
    rw [hlimU] at hspec
    refine ⟨cb, hcb, ?_, ?_⟩
    · intro hle
      have hprod : combined.val * width.val ≤ 2147483647 := by
        rw [hcomb, helem s, hwidth]; rw [hlimVal] at hle; exact hle
      simp only [hprod, ↓reduceIte] at hspec
      cases cb with
      | Ok b =>
        simp only [resultVal, core.result.Result.Ok.injEq] at hspec
        exact ⟨b, rfl, by rw [hspec, hcomb, helem s, hwidth]⟩
      | Err e => simp [resultVal] at hspec
    · intro hgt
      have hprod : ¬ combined.val * width.val ≤ 2147483647 := by
        rw [hcomb, helem s, hwidth]; rw [hlimVal] at hgt; omega
      simp only [hprod, ↓reduceIte] at hspec
      cases cb with
      | Ok b => simp [resultVal] at hspec
      | Err e =>
        simp only [resultVal, core.result.Result.Err.injEq] at hspec
        rw [hspec]
  · let localByteErr (s : Fin k) : Option AgreementEntry.LocalError :=
      if (localElems s).val * count.val ≤ Usize.max then
        if (localElems s).val * count.val * width.val ≤ PublicMpiByteLimit then otherErr s
        else some .byteLimit
      else some .byteLimit
    choose w hw hwVal using fun s => preparation_state_word_spec (localByteErr s)
    refine ⟨w, hw, fun red hred => ?_⟩
    rw [sem.allreduceMax_lanes 1 _ (fun _ => rfl) r] at hred
    simp only [List.ofFn_succ, List.ofFn_zero, List.cons.injEq, and_true] at hred
    have hredNat : red.val = ((univ.sup' univ_nonempty fun q => preparationStateNat (localByteErr q) : ℕ) : ℤ) := by
      rw [hred, ← sup'_cast]; simp [hwVal]
    have hprepOut := preparation_outcome_spec red
    refine ⟨_, hprepOut, ?_, ?_⟩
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
      have hsErr : localByteErr s = some .byteLimit := by
        dsimp only [localByteErr]; rw [helem s, hwidth]
        split_ifs with h1 h2
        · omega
        · rfl
        · rfl
      have hstateLe2 : ∀ x : Option AgreementEntry.LocalError, preparationStateNat x ≤ 2 := by
        intro x; cases x with
        | none => decide
        | some e => cases e with | byteLimit => decide | other _ => simp [preparationStateNat]
      have hsup2 : univ.sup' univ_nonempty (fun q => preparationStateNat (localByteErr q)) = 2 := by
        apply le_antisymm
        · rw [Finset.sup'_le_iff]; intro q _; exact hstateLe2 (localByteErr q)
        · exact le_trans (by simp [hsErr, preparationStateNat])
            (Finset.le_sup' (fun q => preparationStateNat (localByteErr q)) (mem_univ s))
      have hred2 : red.val = 2 := by rw [hredNat, hsup2]; rfl
      simp [hred2]
    · intro hgood
      have hall : ∀ s, c.localElements s * count.val * c.width ≤ PublicMpiByteLimit := by
        intro s
        have h := (PencilSpec.Algorithm.Array.Preflight.collectiveValid_iff _ _).mp hgood s (mem_univ s)
        exact of_decide_eq_true h
      have hfit : ∀ s, c.localElements s * count.val ≤ Usize.max := by
        intro s
        have h1 : c.localElements s * count.val * c.width ≤ 2147483647 := hlimVal ▸ hall s
        have h2 : c.localElements s * count.val ≤ c.localElements s * count.val * c.width :=
          Nat.le_mul_of_pos_right _ hwidthPos
        omega
      refine ⟨hfit, fun hnone => ?_⟩
      have hallNone : ∀ s, localByteErr s = none := by
        intro s
        dsimp only [localByteErr]
        rw [helem s, hwidth, ite_eq_left (hfit s), ite_eq_left (hall s), hnone s]
      have hsup0 : univ.sup' univ_nonempty (fun q => preparationStateNat (localByteErr q)) = 0 := by
        apply le_antisymm
        · rw [Finset.sup'_le_iff]; intro q _; simp [hallNone q, preparationStateNat]
        · exact Nat.zero_le _
      have hred0 : red.val = 0 := by rw [hredNat, hsup0]; rfl
      simp [hred0]

/-! ## 5. `IoFormat.Checks.run` (`collections.rs` — all four collection paths) -/

/-- **`IoFormat.Checks.run` on `.anonMpi`** (`collections.rs::mpi_read`): stages `header`
(`collection_fixed_header`, `values_equal_u64`, `collection_is_empty`), `prepare_metadata`
(`first_incompatible`, `MPI_Allreduce(MIN)`, `incompatible_index`, `checked_local_byte_count`,
`preparation_state_word`, `MPI_Allreduce(MAX)`, `preparation_outcome`), `stage_collection`
(`phase_word`, `MPI_Allreduce(MIN)`, `phase_passed`), and target options/validation/cleanup/publish
in exact Rust order. -/
theorem checksRun_anonMpi_final (sem : MpiSemantics k) {count : Std.Usize}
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
    (stageFlags : Fin k → Bool)
    (hstage : c.stagingOk = PencilSpec.Algorithm.Array.Preflight.collectiveValid univ_nonempty stageFlags) :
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
                          (∀ s (combined : Std.Usize), combined.val = (localElems s).val * count.val →
                            ∃ cb, checked_local_byte_count combined width 2147483647#usize = ok cb) ∧
                          let localErr (s : Fin k) : Option AgreementEntry.LocalError :=
                            if (localElems s).val * count.val ≤ Usize.max ∧
                               (localElems s).val * count.val * width.val ≤ PublicMpiByteLimit
                            then none else some .byteLimit
                          ∃ wB : Fin k → Std.I32,
                            (∀ s, preparation_state_word (preparationLocalOf (localErr s)) = ok (wB s)) ∧
                            ∀ redB : Std.I32,
                              [redB.val] = sem.allreduceMax (fun s => [(wB s).val]) r →
                              ∃ outB, preparation_outcome redB = ok outB ∧
                                (outB ≠ .Ok → c.run .anonMpi = (.sizeLimit, false)) ∧
                                (outB = .Ok →
                                  ∃ wS : Fin k → Std.I32,
                                    (∀ s, phase_word (stageFlags s) = ok (wS s)) ∧
                                    ∀ redS : Std.I32,
                                      [redS.val] = sem.allreduceMin (fun s => [(wS s).val]) r →
                                      ∃ stagedOk, phase_passed redS = ok stagedOk ∧
                                        c.run .anonMpi =
                                          if !stagedOk then (.staging, true)
                                          else if !c.optionsOk then (.options, true)
                                          else if !c.validationOk then (.validation, true)
                                          else if !c.cleanupOk then (.cleanup, true)
                                          else (.publish, true)))) := by
  choose fixed hfixed hwire using fun s => collection_fixed_header_spec (operation s) (counts s)
  refine ⟨fixed, hfixed, fun minH maxH hminH hmaxH => ?_⟩
  obtain ⟨headerEq, heq, heqIff⟩ := valuesEqual_fixed_iff sem operation counts r fixed hwire minH maxH hminH hmaxH
  have hhdIff : headerEq = true ↔ c.headerOk = true := by
    rw [heqIff, hheader, hcount]
  refine ⟨headerEq, heq, ?_, ?_⟩
  · intro hf
    have hcf : c.headerOk = false := by
      cases hc : c.headerOk
      · rfl
      · exact absurd (hhdIff.mpr hc) (by rw [hf]; decide)
    simp [IoFormat.Checks.run, hcf]
  · intro ht
    have hct : c.headerOk = true := hhdIff.mp ht
    refine ⟨decide (count.val = 0), collection_is_empty_spec count, ?_, ?_⟩
    · intro hemp
      have hz : count.val = 0 := of_decide_eq_true hemp
      simp [IoFormat.Checks.run, hct, hz]
    · intro hne
      have hnz : count.val ≠ 0 := of_decide_eq_false hne
      obtain ⟨bad, hbad, hinc⟩ := firstIncompatible_final sem inst members count c.compatible hcompat r
      refine ⟨bad, hbad, fun firstBad hfb => ?_⟩
      have hfbVal : firstBad.val = IoFormat.firstIncompatible c.compatible := hinc firstBad hfb
      have hfbBound : firstBad.val = 2 ^ 64 - 1 ∨ firstBad.val ≤ Usize.max := by
        rw [hfbVal]
        obtain ⟨q, _, hq⟩ := Finset.exists_mem_eq_inf' univ_nonempty (fun s => IoFormat.firstBad (c.compatible s))
        change IoFormat.firstIncompatible c.compatible = IoFormat.firstBad (c.compatible q) at hq
        rw [hq]; unfold IoFormat.firstBad
        cases hf : (List.finRange count.val).findIdx? (fun i => !(c.compatible q i)) with
        | none => left; rfl
        | some idx =>
          right
          have hlt := (List.findIdx?_eq_some_iff_getElem.mp hf).1
          rw [List.length_finRange] at hlt
          have := usize_val_le_max count
          simp only [Option.getD_some]; omega
      obtain ⟨badIdx, hbi, hbiSpec⟩ := incompatible_index_spec firstBad hfbBound
      refine ⟨badIdx, hbi, ?_⟩
      split_ifs at hbiSpec with hmaxEq
      · subst hbiSpec
        have hAllMax : IoFormat.firstIncompatible c.compatible = 2 ^ 64 - 1 := hfbVal.symm.trans hmaxEq
        obtain ⟨hcb, wB, hwB, hresB⟩ := bytesOk_final sem c localElems width helem hwidth hwidthPos
          (fun _ => none) r
        have hlocalEq : (fun s =>
            if (localElems s).val * count.val ≤ Usize.max then
              if (localElems s).val * count.val * width.val ≤ PublicMpiByteLimit then (none : Option AgreementEntry.LocalError)
              else some .byteLimit
            else some .byteLimit) =
            (fun s =>
              if (localElems s).val * count.val ≤ Usize.max ∧
                 (localElems s).val * count.val * width.val ≤ PublicMpiByteLimit
              then none else some .byteLimit) := by
          funext s; split_ifs <;> first | rfl | omega
        rw [hlocalEq] at hwB
        refine ⟨fun s combined hc => (hcb s combined hc).imp fun cb h => h.1, wB, hwB, fun redB hredB => ?_⟩
        obtain ⟨outB, houtB, hbadB, hgoodB⟩ := hresB redB hredB
        refine ⟨outB, houtB, ?_, ?_⟩
        · intro hneOk
          have hbf : c.bytesOk = false := by
            cases hb : c.bytesOk
            · rfl
            · exact absurd ((hgoodB hb).2 (fun _ => rfl)) hneOk
          simp [IoFormat.Checks.run, hct, hnz, hAllMax, hbf]
        · intro hokB
          have hbt : c.bytesOk = true := by
            cases hb : c.bytesOk
            · have := hbadB hb; rw [this] at hokB; cases hokB
            · rfl
          obtain ⟨wS, hwS, hstS⟩ := phase_final sem stageFlags r
          refine ⟨wS, hwS, fun redS hredS => ?_⟩
          refine ⟨Agreement.phase stageFlags, hstS redS hredS, ?_⟩
          have hsEq : Agreement.phase stageFlags = c.stagingOk := by rw [hstage]; rfl
          rw [hsEq]
          simp [IoFormat.Checks.run, hct, hnz, hAllMax, hbt]
      · obtain ⟨idx, rfl, hidxVal⟩ := hbiSpec
        have hidx : IoFormat.firstIncompatible c.compatible = idx.val := hfbVal.symm.trans hidxVal.symm
        have hidxNe : idx.val ≠ 18446744073709551615 := by intro h; exact hmaxEq (by omega)
        simp [IoFormat.Checks.run, hct, hnz, hidx, hidxNe]

/-- **`IoFormat.Checks.run` on `.namedMpi`** (`collections.rs::named_read_collection`): stages
`header`, `agree_name` (`valid_named_key_structure`, `valid_utf8`, `phase_word`, `phase_passed`),
`agree_options`, `prepare_metadata` (`first_incompatible`, `incompatible_index`,
`checked_local_byte_count`, `preparation_state_word`, `preparation_outcome`), `stage_collection`,
and target validation/cleanup/publish in exact Rust order. -/
theorem checksRun_namedMpi_final (sem : MpiSemantics k) {count : Std.Usize}
    (c : IoFormat.Checks k count.val)
    (operation : Fin k → Std.U64) (counts : Fin k → Std.Usize) (r : Fin k)
    (hcount : counts r = count)
    (hheader : c.headerOk = true ↔
      ∀ s, (operation s).val = (operation r).val ∧ (counts s).val = count.val)
    (nameBytes : Fin k → Slice Std.U8) (nameAgree : Bool)
    (hnameOk : c.nameOk = (nameAgree &&
      PencilSpec.Algorithm.Array.Preflight.collectiveValid univ_nonempty
        (fun s => IoSession.NamedScan.validName (toBytes (nameBytes s)))))
    {C : Type} (inst : MpiProtocolKernel.MemberCompatibility C) (members : Fin k → C)
    (hcompat : ∀ s (i : Std.Usize) (hi : i.val < count.val),
      inst.compatible (members s) i = ok (c.compatible s ⟨i.val, hi⟩))
    (localElems : Fin k → Std.Usize) (width : Std.Usize)
    (helem : ∀ s, (localElems s).val = c.localElements s)
    (hwidth : width.val = c.width) (hwidthPos : 0 < c.width)
    (stageFlags : Fin k → Bool)
    (hstage : c.stagingOk = PencilSpec.Algorithm.Array.Preflight.collectiveValid univ_nonempty stageFlags) :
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
                ∃ nameFlags : Fin k → Bool,
                  (∀ s, ∃ b, valid_named_key_structure (nameBytes s) = ok b ∧
                    if b then valid_utf8 (nameBytes s) = ok (nameFlags s) else nameFlags s = false) ∧
                  ∃ wN : Fin k → Std.I32,
                    (∀ s, phase_word (nameFlags s) = ok (wN s)) ∧
                    ∀ redN : Std.I32,
                      [redN.val] = sem.allreduceMin (fun s => [(wN s).val]) r →
                      ∃ validAll, phase_passed redN = ok validAll ∧
                        ((!(nameAgree && validAll)) = true → c.run .namedMpi = (.name, false)) ∧
                        ((nameAgree && validAll) = true →
                          (c.optionsOk = false → c.run .namedMpi = (.options, false)) ∧
                          (c.optionsOk = true →
                            ∃ bad : Fin k → Std.U64,
                              (∀ s, first_incompatible inst (members s) count = ok (bad s)) ∧
                              ∀ firstBad : Std.U64,
                                [(firstBad.val : ℤ)] = sem.allreduceMin (fun s => [((bad s).val : ℤ)]) r →
                                ∃ badIdx, incompatible_index firstBad = ok badIdx ∧
                                  match badIdx with
                                  | some idx => c.run .namedMpi = (.incompatible idx.val, false)
                                  | none =>
                                      (∀ s (combined : Std.Usize), combined.val = (localElems s).val * count.val →
                                        ∃ cb, checked_local_byte_count combined width 2147483647#usize = ok cb) ∧
                                      let localErr (s : Fin k) : Option AgreementEntry.LocalError :=
                                        if (localElems s).val * count.val ≤ Usize.max ∧
                                           (localElems s).val * count.val * width.val ≤ PublicMpiByteLimit
                                        then none else some .byteLimit
                                      ∃ wB : Fin k → Std.I32,
                                        (∀ s, preparation_state_word (preparationLocalOf (localErr s)) = ok (wB s)) ∧
                                        ∀ redB : Std.I32,
                                          [redB.val] = sem.allreduceMax (fun s => [(wB s).val]) r →
                                          ∃ outB, preparation_outcome redB = ok outB ∧
                                            (outB ≠ .Ok → c.run .namedMpi = (.sizeLimit, false)) ∧
                                            (outB = .Ok →
                                              ∃ wS : Fin k → Std.I32,
                                                (∀ s, phase_word (stageFlags s) = ok (wS s)) ∧
                                                ∀ redS : Std.I32,
                                                  [redS.val] = sem.allreduceMin (fun s => [(wS s).val]) r →
                                                  ∃ stagedOk, phase_passed redS = ok stagedOk ∧
                                                    c.run .namedMpi =
                                                      if !stagedOk then (.staging, true)
                                                      else if !c.validationOk then (.validation, true)
                                                      else if !c.cleanupOk then (.cleanup, true)
                                                      else (.publish, true)))))) := by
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
    simp [IoFormat.Checks.run, hcf]
  · intro ht
    have hct : c.headerOk = true := hhdIff.mp ht
    refine ⟨decide (count.val = 0), collection_is_empty_spec count, ?_, ?_⟩
    · intro hemp
      have hz : count.val = 0 := of_decide_eq_true hemp
      simp [IoFormat.Checks.run, hct, hz]
    · intro hne
      have hnz : count.val ≠ 0 := of_decide_eq_false hne
      let nameFlags : Fin k → Bool := fun s => IoSession.NamedScan.validName (toBytes (nameBytes s))
      have hnf : ∀ s, ∃ b, valid_named_key_structure (nameBytes s) = ok b ∧
          if b then valid_utf8 (nameBytes s) = ok (nameFlags s) else nameFlags s = false := by
        intro s
        obtain ⟨b, hb, hv⟩ := NamedRecordRefinement.validName_final (nameBytes s)
        refine ⟨b, hb, ?_⟩
        cases b
        · simpa [nameFlags] using hv
        · obtain ⟨u, hu, hequ⟩ := hv
          simpa [nameFlags, hequ] using hu
      obtain ⟨wN, hwN, hstN⟩ := phase_final sem nameFlags r
      refine ⟨nameFlags, hnf, wN, hwN, fun redN hredN => ?_⟩
      refine ⟨Agreement.phase nameFlags, hstN redN hredN, ?_, ?_⟩
      · intro hbadN
        have hnf' : c.nameOk = false := by
          rw [hnameOk]; change (nameAgree && Agreement.phase nameFlags) = false
          cases hna : nameAgree <;> cases hph : Agreement.phase nameFlags <;> simp [hna, hph] at hbadN ⊢
        simp [IoFormat.Checks.run, hct, hnz, hnf']
      · intro hgoodN
        have hnt : c.nameOk = true := by
          rw [hnameOk]; exact hgoodN
        refine ⟨fun hoptF => by simp [IoFormat.Checks.run, hct, hnz, hnt, hoptF], fun hoptT => ?_⟩
        obtain ⟨bad, hbad, hinc⟩ := firstIncompatible_final sem inst members count c.compatible hcompat r
        refine ⟨bad, hbad, fun firstBad hfb => ?_⟩
        have hfbVal : firstBad.val = IoFormat.firstIncompatible c.compatible := hinc firstBad hfb
        have hfbBound : firstBad.val = 2 ^ 64 - 1 ∨ firstBad.val ≤ Usize.max := by
          rw [hfbVal]
          obtain ⟨q, _, hq⟩ := Finset.exists_mem_eq_inf' univ_nonempty (fun s => IoFormat.firstBad (c.compatible s))
          change IoFormat.firstIncompatible c.compatible = IoFormat.firstBad (c.compatible q) at hq
          rw [hq]; unfold IoFormat.firstBad
          cases hf : (List.finRange count.val).findIdx? (fun i => !(c.compatible q i)) with
          | none => left; rfl
          | some idx =>
            right
            have hlt := (List.findIdx?_eq_some_iff_getElem.mp hf).1
            rw [List.length_finRange] at hlt
            have := usize_val_le_max count
            simp only [Option.getD_some]; omega
        obtain ⟨badIdx, hbi, hbiSpec⟩ := incompatible_index_spec firstBad hfbBound
        refine ⟨badIdx, hbi, ?_⟩
        split_ifs at hbiSpec with hmaxEq
        · subst hbiSpec
          have hAllMax : IoFormat.firstIncompatible c.compatible = 2 ^ 64 - 1 := hfbVal.symm.trans hmaxEq
          obtain ⟨hcb, wB, hwB, hresB⟩ := bytesOk_final sem c localElems width helem hwidth hwidthPos
            (fun _ => none) r
          have hlocalEq : (fun s =>
              if (localElems s).val * count.val ≤ Usize.max then
                if (localElems s).val * count.val * width.val ≤ PublicMpiByteLimit then (none : Option AgreementEntry.LocalError)
                else some .byteLimit
              else some .byteLimit) =
              (fun s =>
                if (localElems s).val * count.val ≤ Usize.max ∧
                   (localElems s).val * count.val * width.val ≤ PublicMpiByteLimit
                then none else some .byteLimit) := by
            funext s; split_ifs <;> first | rfl | omega
          rw [hlocalEq] at hwB
          refine ⟨fun s combined hc => (hcb s combined hc).imp fun cb h => h.1, wB, hwB, fun redB hredB => ?_⟩
          obtain ⟨outB, houtB, hbadB, hgoodB⟩ := hresB redB hredB
          refine ⟨outB, houtB, ?_, ?_⟩
          · intro hneOk
            have hbf : c.bytesOk = false := by
              cases hb : c.bytesOk
              · rfl
              · exact absurd ((hgoodB hb).2 (fun _ => rfl)) hneOk
            simp [IoFormat.Checks.run, hct, hnz, hnt, hoptT, hAllMax, hbf]
          · intro hokB
            have hbt : c.bytesOk = true := by
              cases hb : c.bytesOk
              · have := hbadB hb; rw [this] at hokB; cases hokB
              · rfl
            obtain ⟨wS, hwS, hstS⟩ := phase_final sem stageFlags r
            refine ⟨wS, hwS, fun redS hredS => ?_⟩
            refine ⟨Agreement.phase stageFlags, hstS redS hredS, ?_⟩
            have hsEq : Agreement.phase stageFlags = c.stagingOk := by rw [hstage]; rfl
            rw [hsEq]
            simp [IoFormat.Checks.run, hct, hnz, hnt, hoptT, hAllMax, hbt]
        · obtain ⟨idx, rfl, hidxVal⟩ := hbiSpec
          have hidx : IoFormat.firstIncompatible c.compatible = idx.val := hfbVal.symm.trans hidxVal.symm
          have hidxNe : idx.val ≠ 18446744073709551615 := by intro h; exact hmaxEq (by omega)
          simp [IoFormat.Checks.run, hct, hnz, hnt, hoptT, hidx, hidxNe]

/-- **`IoFormat.Checks.run` on `.anonHdf5`** (`collections.rs::hdf5_read`): stages `header`,
`prepare_metadata` (`preflight = None`: `first_incompatible`, `incompatible_index`, with no MPI
local-byte limit), `stage_collection` (`phase_word`, `MPI_Allreduce(MIN)`, `phase_passed`), and
target options/validation/cleanup/publish in exact Rust order. -/
theorem checksRun_anonHdf5_final (sem : MpiSemantics k) {count : Std.Usize}
    (c : IoFormat.Checks k count.val)
    (operation : Fin k → Std.U64) (counts : Fin k → Std.Usize) (r : Fin k)
    (hcount : counts r = count)
    (hheader : c.headerOk = true ↔
      ∀ s, (operation s).val = (operation r).val ∧ (counts s).val = count.val)
    {C : Type} (inst : MpiProtocolKernel.MemberCompatibility C) (members : Fin k → C)
    (hcompat : ∀ s (i : Std.Usize) (hi : i.val < count.val),
      inst.compatible (members s) i = ok (c.compatible s ⟨i.val, hi⟩))
    (stageFlags : Fin k → Bool)
    (hstage : c.stagingOk = PencilSpec.Algorithm.Array.Preflight.collectiveValid univ_nonempty stageFlags) :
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
                          ∃ wS : Fin k → Std.I32,
                            (∀ s, phase_word (stageFlags s) = ok (wS s)) ∧
                            ∀ redS : Std.I32,
                              [redS.val] = sem.allreduceMin (fun s => [(wS s).val]) r →
                              ∃ stagedOk, phase_passed redS = ok stagedOk ∧
                                c.run .anonHdf5 =
                                  if !stagedOk then (.staging, true)
                                  else if !c.optionsOk then (.options, true)
                                  else if !c.validationOk then (.validation, true)
                                  else if !c.cleanupOk then (.cleanup, true)
                                  else (.publish, true))) := by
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
    simp [IoFormat.Checks.run, hcf]
  · intro ht
    have hct : c.headerOk = true := hhdIff.mp ht
    refine ⟨decide (count.val = 0), collection_is_empty_spec count, ?_, ?_⟩
    · intro hemp
      have hz : count.val = 0 := of_decide_eq_true hemp
      simp [IoFormat.Checks.run, hct, hz]
    · intro hne
      have hnz : count.val ≠ 0 := of_decide_eq_false hne
      obtain ⟨bad, hbad, hinc⟩ := firstIncompatible_final sem inst members count c.compatible hcompat r
      refine ⟨bad, hbad, fun firstBad hfb => ?_⟩
      have hfbVal : firstBad.val = IoFormat.firstIncompatible c.compatible := hinc firstBad hfb
      have hfbBound : firstBad.val = 2 ^ 64 - 1 ∨ firstBad.val ≤ Usize.max := by
        rw [hfbVal]
        obtain ⟨q, _, hq⟩ := Finset.exists_mem_eq_inf' univ_nonempty (fun s => IoFormat.firstBad (c.compatible s))
        change IoFormat.firstIncompatible c.compatible = IoFormat.firstBad (c.compatible q) at hq
        rw [hq]; unfold IoFormat.firstBad
        cases hf : (List.finRange count.val).findIdx? (fun i => !(c.compatible q i)) with
        | none => left; rfl
        | some idx =>
          right
          have hlt := (List.findIdx?_eq_some_iff_getElem.mp hf).1
          rw [List.length_finRange] at hlt
          have := usize_val_le_max count
          simp only [Option.getD_some]; omega
      obtain ⟨badIdx, hbi, hbiSpec⟩ := incompatible_index_spec firstBad hfbBound
      refine ⟨badIdx, hbi, ?_⟩
      split_ifs at hbiSpec with hmaxEq
      · subst hbiSpec
        have hAllMax : IoFormat.firstIncompatible c.compatible = 2 ^ 64 - 1 := hfbVal.symm.trans hmaxEq
        obtain ⟨wS, hwS, hstS⟩ := phase_final sem stageFlags r
        refine ⟨wS, hwS, fun redS hredS => ?_⟩
        refine ⟨Agreement.phase stageFlags, hstS redS hredS, ?_⟩
        have hsEq : Agreement.phase stageFlags = c.stagingOk := by rw [hstage]; rfl
        rw [hsEq]
        simp [IoFormat.Checks.run, hct, hnz, hAllMax]
      · obtain ⟨idx, rfl, hidxVal⟩ := hbiSpec
        have hidx : IoFormat.firstIncompatible c.compatible = idx.val := hfbVal.symm.trans hidxVal.symm
        have hidxNe : idx.val ≠ 18446744073709551615 := by intro h; exact hmaxEq (by omega)
        simp [IoFormat.Checks.run, hct, hnz, hidx, hidxNe]

/-- **`IoFormat.Checks.run` on `.namedHdf5`** (`collections.rs::hdf5_named_read`): stages
`hdf5_named_prelude` (`header`, `agree_name`, HDF5 controls/options), `prepare_metadata`
(`preflight = None`: `first_incompatible`, `incompatible_index`), `stage_collection` (`phase_word`,
`MPI_Allreduce(MIN)`, `phase_passed`), and target validation/cleanup/publish in exact Rust order. -/
theorem checksRun_namedHdf5_final (sem : MpiSemantics k) {count : Std.Usize}
    (c : IoFormat.Checks k count.val)
    (operation : Fin k → Std.U64) (counts : Fin k → Std.Usize) (r : Fin k)
    (hcount : counts r = count)
    (hheader : c.headerOk = true ↔
      ∀ s, (operation s).val = (operation r).val ∧ (counts s).val = count.val)
    (nameBytes : Fin k → Slice Std.U8) (nameAgree : Bool)
    (hnameOk : c.nameOk = (nameAgree &&
      PencilSpec.Algorithm.Array.Preflight.collectiveValid univ_nonempty
        (fun s => IoSession.NamedScan.validName (toBytes (nameBytes s)))))
    {C : Type} (inst : MpiProtocolKernel.MemberCompatibility C) (members : Fin k → C)
    (hcompat : ∀ s (i : Std.Usize) (hi : i.val < count.val),
      inst.compatible (members s) i = ok (c.compatible s ⟨i.val, hi⟩))
    (stageFlags : Fin k → Bool)
    (hstage : c.stagingOk = PencilSpec.Algorithm.Array.Preflight.collectiveValid univ_nonempty stageFlags) :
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
                ∃ nameFlags : Fin k → Bool,
                  (∀ s, ∃ b, valid_named_key_structure (nameBytes s) = ok b ∧
                    if b then valid_utf8 (nameBytes s) = ok (nameFlags s) else nameFlags s = false) ∧
                  ∃ wN : Fin k → Std.I32,
                    (∀ s, phase_word (nameFlags s) = ok (wN s)) ∧
                    ∀ redN : Std.I32,
                      [redN.val] = sem.allreduceMin (fun s => [(wN s).val]) r →
                      ∃ validAll, phase_passed redN = ok validAll ∧
                        ((!(nameAgree && validAll)) = true → c.run .namedHdf5 = (.name, false)) ∧
                        ((nameAgree && validAll) = true →
                          (c.optionsOk = false → c.run .namedHdf5 = (.options, false)) ∧
                          (c.optionsOk = true →
                            ∃ bad : Fin k → Std.U64,
                              (∀ s, first_incompatible inst (members s) count = ok (bad s)) ∧
                              ∀ firstBad : Std.U64,
                                [(firstBad.val : ℤ)] = sem.allreduceMin (fun s => [((bad s).val : ℤ)]) r →
                                ∃ badIdx, incompatible_index firstBad = ok badIdx ∧
                                  match badIdx with
                                  | some idx => c.run .namedHdf5 = (.incompatible idx.val, false)
                                  | none =>
                                      ∃ wS : Fin k → Std.I32,
                                        (∀ s, phase_word (stageFlags s) = ok (wS s)) ∧
                                        ∀ redS : Std.I32,
                                          [redS.val] = sem.allreduceMin (fun s => [(wS s).val]) r →
                                          ∃ stagedOk, phase_passed redS = ok stagedOk ∧
                                            c.run .namedHdf5 =
                                              if !stagedOk then (.staging, true)
                                              else if !c.validationOk then (.validation, true)
                                              else if !c.cleanupOk then (.cleanup, true)
                                              else (.publish, true))))) := by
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
    simp [IoFormat.Checks.run, hcf]
  · intro ht
    have hct : c.headerOk = true := hhdIff.mp ht
    refine ⟨decide (count.val = 0), collection_is_empty_spec count, ?_, ?_⟩
    · intro hemp
      have hz : count.val = 0 := of_decide_eq_true hemp
      simp [IoFormat.Checks.run, hct, hz]
    · intro hne
      have hnz : count.val ≠ 0 := of_decide_eq_false hne
      let nameFlags : Fin k → Bool := fun s => IoSession.NamedScan.validName (toBytes (nameBytes s))
      have hnf : ∀ s, ∃ b, valid_named_key_structure (nameBytes s) = ok b ∧
          if b then valid_utf8 (nameBytes s) = ok (nameFlags s) else nameFlags s = false := by
        intro s
        obtain ⟨b, hb, hv⟩ := NamedRecordRefinement.validName_final (nameBytes s)
        refine ⟨b, hb, ?_⟩
        cases b
        · simpa [nameFlags] using hv
        · obtain ⟨u, hu, hequ⟩ := hv
          simpa [nameFlags, hequ] using hu
      obtain ⟨wN, hwN, hstN⟩ := phase_final sem nameFlags r
      refine ⟨nameFlags, hnf, wN, hwN, fun redN hredN => ?_⟩
      refine ⟨Agreement.phase nameFlags, hstN redN hredN, ?_, ?_⟩
      · intro hbadN
        have hnf' : c.nameOk = false := by
          rw [hnameOk]; change (nameAgree && Agreement.phase nameFlags) = false
          cases hna : nameAgree <;> cases hph : Agreement.phase nameFlags <;> simp [hna, hph] at hbadN ⊢
        simp [IoFormat.Checks.run, hct, hnz, hnf']
      · intro hgoodN
        have hnt : c.nameOk = true := by rw [hnameOk]; exact hgoodN
        refine ⟨fun hoptF => by simp [IoFormat.Checks.run, hct, hnz, hnt, hoptF], fun hoptT => ?_⟩
        obtain ⟨bad, hbad, hinc⟩ := firstIncompatible_final sem inst members count c.compatible hcompat r
        refine ⟨bad, hbad, fun firstBad hfb => ?_⟩
        have hfbVal : firstBad.val = IoFormat.firstIncompatible c.compatible := hinc firstBad hfb
        have hfbBound : firstBad.val = 2 ^ 64 - 1 ∨ firstBad.val ≤ Usize.max := by
          rw [hfbVal]
          obtain ⟨q, _, hq⟩ := Finset.exists_mem_eq_inf' univ_nonempty (fun s => IoFormat.firstBad (c.compatible s))
          change IoFormat.firstIncompatible c.compatible = IoFormat.firstBad (c.compatible q) at hq
          rw [hq]; unfold IoFormat.firstBad
          cases hf : (List.finRange count.val).findIdx? (fun i => !(c.compatible q i)) with
          | none => left; rfl
          | some idx =>
            right
            have hlt := (List.findIdx?_eq_some_iff_getElem.mp hf).1
            rw [List.length_finRange] at hlt
            have := usize_val_le_max count
            simp only [Option.getD_some]; omega
        obtain ⟨badIdx, hbi, hbiSpec⟩ := incompatible_index_spec firstBad hfbBound
        refine ⟨badIdx, hbi, ?_⟩
        split_ifs at hbiSpec with hmaxEq
        · subst hbiSpec
          have hAllMax : IoFormat.firstIncompatible c.compatible = 2 ^ 64 - 1 := hfbVal.symm.trans hmaxEq
          obtain ⟨wS, hwS, hstS⟩ := phase_final sem stageFlags r
          refine ⟨wS, hwS, fun redS hredS => ?_⟩
          refine ⟨Agreement.phase stageFlags, hstS redS hredS, ?_⟩
          have hsEq : Agreement.phase stageFlags = c.stagingOk := by rw [hstage]; rfl
          rw [hsEq]
          simp [IoFormat.Checks.run, hct, hnz, hnt, hoptT, hAllMax]
        · obtain ⟨idx, rfl, hidxVal⟩ := hbiSpec
          have hidx : IoFormat.firstIncompatible c.compatible = idx.val := hfbVal.symm.trans hidxVal.symm
          have hidxNe : idx.val ≠ 18446744073709551615 := by intro h; exact hmaxEq (by omega)
          simp [IoFormat.Checks.run, hct, hnz, hnt, hoptT, hidx, hidxNe]

end PencilSpec.Impl.Io.FormatGatesRefinement
